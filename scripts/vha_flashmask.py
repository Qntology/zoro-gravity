"""Shared VHA (Virtual Head Attention), FlashMask-3, 3-Phase IPO, Q8_0 Damping & QWENGYRE Primitives.

Implements the cross-verified algorithms cleanly in pure PyTorch + NumPy:
- Offline-only `VhaReparamAdapter` (Virtual-Q Subgroup Sharing with full-rank KV or GQA,
  `[out, in]` convention, KV-group-major `vh = g * hq_phys + i`, Q Premix before RoPE/`q_norm`
  with optional bias absorption, Linear Postmix without transpose, thin SVD/QR-SVD Weyl clipping
  on BOTH Premix and Postmix, F64 merge casting cleanly without F16) and zero-drift
  `PerHeadVhaAdapter` for pretrained checkpoint resume.
- `Jev8x32VhaAdapter` / `jev_8x32_vha_absorb` 8x32 Kronecker VHA factor absorption (`[256, in_dim]`)
  with joint Premix+Postmix spectral clipping, differentiable `effective_weight_bias`, and
  Partial-RoPE `SO(2)^32 x O(d - 64)` Procrustes orthogonal alignment.
- FlashMask-3 4-vector bounds Slot-1 canonicalization, exact valid-slice panel bounds (zero tail
  padding bug), 8-bound 3-way tile classifier (`SKIP`/`UNMASKED`/`PARTIAL`) with tail-partial
  OOB guard, Theorem 1 `clip_shift_max_localize`, Stage-Contiguous Perforation, Single-Pass
  Consistency (`N=356`), Counterfactual Share Question trees, Document Packing, FlexAttention
  block-index compiler, and full Appendix C.3.1 Algorithm 1 3-Phase IPO solver.
- Block-32 Q8_0 oscillation damping with GGML IEEE `f16` scale rounding (+ optional importance
  weighting), QWENGYRE token-proportion `L_r/L_i` shared-prefix tree loss (`L_i == 0 -> 0.0`),
  4-tier partial scoring (`assessable` guard on timeout), bias-free Detached-STE Tequila forward,
  `mmap` ring cursor, and zero-FP16 + holdout-seed guards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_INF = 1 << 29
DEFAULT_DEV_SEED = 20260501
HOLDOUT_SEED = 20261126


def verify_seed_allowed(seed: int, release_seal: bool = False) -> None:
    if int(seed) == HOLDOUT_SEED and not release_seal:
        raise SystemExit(
            f"Rule 7 guard: seed {HOLDOUT_SEED} is sealed holdout; pass --release-seal only for final one-shot verification"
        )


def assert_no_fp16_tensors(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    for name, tensor in state_dict.items():
        if tensor.dtype == torch.float16:
            raise ValueError(f"float16 tensor forbidden: {name}")
        if tensor.is_floating_point() and not torch.all(torch.isfinite(tensor)):
            raise ValueError(f"non-finite tensor detected: {name}")
    return state_dict


# ---------------------------------------------------------------------------
# Virtual Head Attention (VHA): Offline Training + Exact F64 Zero-Cost Absorption
# ---------------------------------------------------------------------------


@torch.no_grad()
def _clip_premix_groups_(q_premix: torch.Tensor, head_dim: int, cap: float) -> float:
    """Clips per-group/per-head Premix deviation `||P_g - I||_2 <= cap` via SVD."""
    eye = torch.eye(head_dim, dtype=torch.float32, device=q_premix.device)
    max_dev = 0.0
    for g in range(q_premix.shape[0]):
        diff = q_premix.data[g].float() - eye
        if torch.all(diff == 0):
            continue
        u, s, vh = torch.linalg.svd(diff, full_matrices=False)
        s_top = float(s[0].item()) if s.numel() > 0 else 0.0
        if s_top > cap:
            s_c = torch.clamp(s, max=cap)
            diff_c = (u * s_c.unsqueeze(0)) @ vh
            q_premix.data[g].copy_((eye + diff_c).to(q_premix.dtype))
            s_top = cap
        if s_top > max_dev:
            max_dev = s_top
    return max_dev


@torch.no_grad()
def _clip_postmix_lr_(post_a: torch.Tensor, post_b: torch.Tensor, cap: float) -> float:
    """O(H_v r^2 + r^3) thin QR-SVD Weyl clipping keeping singular values of `I + B A^T` in `[1-cap, 1+cap]`."""
    b = post_b.data.float()
    a = post_a.data.float()
    if torch.all(b == 0):
        return 0.0
    _, rb = torch.linalg.qr(b, mode="reduced")
    _, ra = torch.linalg.qr(a, mode="reduced")
    core = rb @ ra.t()
    sigma_max = float(torch.linalg.svdvals(core)[0].item())
    if sigma_max > cap:
        post_b.data.mul_(cap / (sigma_max + 1e-12))
        sigma_max = cap
    return sigma_max


class VhaReparamAdapter(nn.Module):
    """Offline VHA Premix + Postmix adapter with Weyl spectral clipping and F64 absorption.

    Supports both GQA sharing and Virtual-Q Subgroup Sharing (`H_kv = H` full-rank KV preserved;
    Q split into `h_kv` virtual groups over `h_q_phys = H // h_kv` physical Q prototypes).
    Head ordering uses KV-group-major virtual index `vh = g * h_q_phys + i`.
    """

    def __init__(
        self,
        h_q_phys: int,
        h_kv: int,
        head_dim: int,
        post_rank: int = 0,
        premix_alpha: float = 0.08,
        delta: float = 0.15,
    ) -> None:
        super().__init__()
        if h_q_phys <= 0 or h_kv <= 0 or head_dim <= 0:
            raise ValueError("h_q_phys, h_kv, head_dim must be positive")
        self.h_q_phys = int(h_q_phys)
        self.h_kv = int(h_kv)
        self.h_v = self.h_q_phys * self.h_kv
        self.head_dim = int(head_dim)
        self.post_rank = int(post_rank) if post_rank > 0 else max(1, self.h_q_phys // 2)
        self.premix_alpha = float(premix_alpha)
        self.delta = float(delta)

        eye = torch.eye(self.head_dim, dtype=torch.float32).unsqueeze(0).expand(self.h_kv, -1, -1)
        if self.premix_alpha > 0.0:
            noise = torch.randn(self.h_kv, self.head_dim, self.head_dim, dtype=torch.float32) * (
                self.premix_alpha / math.sqrt(float(self.head_dim))
            )
            self.q_premix = nn.Parameter(eye.clone() + noise)
            self.clip_premix_spectrum_(self.delta)
        else:
            self.q_premix = nn.Parameter(eye.clone())
        self.post_a = nn.Parameter(torch.randn(self.h_v, self.post_rank, dtype=torch.float32) / math.sqrt(float(self.h_v)))
        self.post_b = nn.Parameter(torch.zeros(self.h_v, self.post_rank, dtype=torch.float32))

    def expand_query_before_norm(self, q_phys: torch.Tensor) -> torch.Tensor:
        """Expands `[..., h_q_phys, head_dim]` -> `[..., h_v, head_dim]` before RoPE/q_norm."""
        if q_phys.shape[-2:] != (self.h_q_phys, self.head_dim):
            raise ValueError(f"expected tail ({self.h_q_phys}, {self.head_dim}), got {tuple(q_phys.shape[-2:])}")
        p = self.q_premix.to(dtype=q_phys.dtype, device=q_phys.device)
        q_exp = torch.einsum("...id,gde->...gie", q_phys, p)
        return q_exp.reshape(*q_phys.shape[:-2], self.h_v, self.head_dim)

    def postmix_matrix(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Returns `I_{H_v} + B A^T` in `dtype` (default float64)."""
        a = self.post_a.to(dtype)
        b = self.post_b.to(dtype)
        eye = torch.eye(self.h_v, dtype=dtype, device=a.device)
        return eye + (b @ a.t())

    def mix_heads(self, y: torch.Tensor) -> torch.Tensor:
        """Applies Linear Postmix `(I_{H_v} + B A^T)` along head axis `[..., h_v, head_dim]`."""
        if y.shape[-2:] != (self.h_v, self.head_dim):
            raise ValueError(f"expected tail ({self.h_v}, {self.head_dim}), got {tuple(y.shape[-2:])}")
        m = self.postmix_matrix(dtype=y.dtype).to(y.device)
        return torch.einsum("ij,...jd->...id", m, y)

    @torch.no_grad()
    def clip_premix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta if delta is None else float(delta)
        return _clip_premix_groups_(self.q_premix, self.head_dim, cap)

    @torch.no_grad()
    def clip_postmix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta if delta is None else float(delta)
        return _clip_postmix_lr_(self.post_a, self.post_b, cap)

    @torch.no_grad()
    def clip_spectrum_(
        self,
        delta_premix: Optional[float] = None,
        delta_postmix: Optional[float] = None,
    ) -> Tuple[float, float]:
        return (
            self.clip_premix_spectrum_(delta_premix),
            self.clip_postmix_spectrum_(delta_postmix),
        )

    @torch.no_grad()
    def merge_q_weight_out_in(
        self,
        w_q_phys: torch.Tensor,
        b_q_phys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """F64 algebraic absorption into PyTorch/Candle `[h_v * head_dim, in_dim]` weight and optional bias."""
        in_dim = w_q_phys.shape[1]
        wq = w_q_phys.to(torch.float64).reshape(self.h_q_phys, self.head_dim, in_dim)
        p = self.q_premix.to(dtype=torch.float64, device=wq.device)
        w_abs = torch.einsum("gde,idn->gien", p, wq).reshape(self.h_v * self.head_dim, in_dim)
        b_abs = None
        if b_q_phys is not None:
            bq = b_q_phys.to(torch.float64).reshape(self.h_q_phys, self.head_dim)
            b_abs = torch.einsum("gde,id->gie", p, bq).reshape(self.h_v * self.head_dim)
            b_abs = b_abs.to(b_q_phys.dtype)
        return w_abs.to(w_q_phys.dtype), b_abs

    @torch.no_grad()
    def absorb_o_weight_out_in(self, w_o_pt: torch.Tensor) -> torch.Tensor:
        """F64 algebraic Postmix absorption into `[out_dim, h_v * head_dim]` WITHOUT transpose (`out_proj.bias` untouched)."""
        out_dim, total_in = w_o_pt.shape
        if total_in != self.h_v * self.head_dim:
            raise ValueError(f"expected in_dim={self.h_v * self.head_dim}, got {total_in}")
        m = self.postmix_matrix(dtype=torch.float64).to(w_o_pt.device)
        wo = w_o_pt.to(torch.float64).reshape(out_dim, self.h_v, self.head_dim)
        w_abs = torch.einsum("oid,ij->ojd", wo, m).reshape(out_dim, total_in)
        return w_abs.to(w_o_pt.dtype)


class PerHeadVhaAdapter(nn.Module):
    """Identity-initialized per-head VHA Premix + Postmix for zero-drift pretrained checkpoint resume."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        post_rank: int = 0,
        premix_alpha: float = 0.0,
        delta: float = 0.15,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or head_dim <= 0:
            raise ValueError("num_heads and head_dim must be positive")
        self.h_v = int(num_heads)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.post_rank = int(post_rank) if post_rank > 0 else max(1, self.num_heads // 2)
        self.premix_alpha = float(premix_alpha)
        self.delta = float(delta)

        eye = torch.eye(self.head_dim, dtype=torch.float32).unsqueeze(0).expand(self.num_heads, -1, -1)
        if self.premix_alpha > 0.0:
            noise = torch.randn(self.num_heads, self.head_dim, self.head_dim, dtype=torch.float32) * (
                self.premix_alpha / math.sqrt(float(self.head_dim))
            )
            self.q_premix = nn.Parameter(eye.clone() + noise)
            self.clip_premix_spectrum_(self.delta)
        else:
            self.q_premix = nn.Parameter(eye.clone())
        self.post_a = nn.Parameter(
            torch.randn(self.num_heads, self.post_rank, dtype=torch.float32) / math.sqrt(float(self.num_heads))
        )
        self.post_b = nn.Parameter(torch.zeros(self.num_heads, self.post_rank, dtype=torch.float32))

    def expand_query_before_norm(self, q_heads: torch.Tensor) -> torch.Tensor:
        """Applies per-head Premix on `[..., num_heads, head_dim]` (exact identity at init)."""
        if q_heads.shape[-2:] != (self.num_heads, self.head_dim):
            raise ValueError(f"expected tail ({self.num_heads}, {self.head_dim}), got {tuple(q_heads.shape[-2:])}")
        p = self.q_premix.to(dtype=q_heads.dtype, device=q_heads.device)
        return torch.einsum("...hd,hde->...he", q_heads, p)

    def postmix_matrix(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        a = self.post_a.to(dtype)
        b = self.post_b.to(dtype)
        eye = torch.eye(self.num_heads, dtype=dtype, device=a.device)
        return eye + (b @ a.t())

    def mix_heads(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-2:] != (self.num_heads, self.head_dim):
            raise ValueError(f"expected tail ({self.num_heads}, {self.head_dim}), got {tuple(y.shape[-2:])}")
        m = self.postmix_matrix(dtype=y.dtype).to(y.device)
        return torch.einsum("ij,...jd->...id", m, y)

    @torch.no_grad()
    def clip_premix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta if delta is None else float(delta)
        return _clip_premix_groups_(self.q_premix, self.head_dim, cap)

    @torch.no_grad()
    def clip_postmix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta if delta is None else float(delta)
        return _clip_postmix_lr_(self.post_a, self.post_b, cap)

    @torch.no_grad()
    def clip_spectrum_(
        self,
        delta_premix: Optional[float] = None,
        delta_postmix: Optional[float] = None,
    ) -> Tuple[float, float]:
        return (
            self.clip_premix_spectrum_(delta_premix),
            self.clip_postmix_spectrum_(delta_postmix),
        )

    @torch.no_grad()
    def merge_q_weight_out_in(
        self,
        w_q: torch.Tensor,
        b_q: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        in_dim = w_q.shape[1]
        wq = w_q.to(torch.float64).reshape(self.num_heads, self.head_dim, in_dim)
        p = self.q_premix.to(dtype=torch.float64, device=wq.device)
        w_abs = torch.einsum("hde,hdn->hen", p, wq).reshape(self.num_heads * self.head_dim, in_dim)
        b_abs = None
        if b_q is not None:
            bq = b_q.to(torch.float64).reshape(self.num_heads, self.head_dim)
            b_abs = torch.einsum("hde,hd->he", p, bq).reshape(self.num_heads * self.head_dim).to(b_q.dtype)
        return w_abs.to(w_q.dtype), b_abs

    @torch.no_grad()
    def absorb_o_weight_out_in(self, w_o_pt: torch.Tensor) -> torch.Tensor:
        out_dim, total_in = w_o_pt.shape
        if total_in != self.num_heads * self.head_dim:
            raise ValueError(f"expected in_dim={self.num_heads * self.head_dim}, got {total_in}")
        m = self.postmix_matrix(dtype=torch.float64).to(w_o_pt.device)
        wo = w_o_pt.to(torch.float64).reshape(out_dim, self.num_heads, self.head_dim)
        w_abs = torch.einsum("oid,ij->ojd", wo, m).reshape(out_dim, total_in)
        return w_abs.to(w_o_pt.dtype)


@torch.no_grad()
def jev_8x32_vha_absorb(
    w_q_phys: torch.Tensor,
    premix_8: torch.Tensor,
    post_a: torch.Tensor,
    post_b: torch.Tensor,
    b_q_phys: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Absorbs 8x32 Kronecker VHA factors `((I_8 + B A^T) kron I_32) @ diag(P_1^T..P_8^T)` into `(w_q, b_q)`."""
    in_dim = w_q_phys.shape[1]
    wq = w_q_phys.to(torch.float64).reshape(8, 32, in_dim)
    p = premix_8.to(dtype=torch.float64, device=wq.device)
    q_prem = torch.einsum("gde,gdn->gen", p, wq)
    m = torch.eye(8, dtype=torch.float64, device=wq.device) + (
        post_b.to(dtype=torch.float64, device=wq.device) @ post_a.to(dtype=torch.float64, device=wq.device).t()
    )
    w_abs = torch.einsum("ij,jen->ien", m, q_prem).reshape(256, in_dim).to(w_q_phys.dtype)
    b_abs = None
    if b_q_phys is not None:
        bq = b_q_phys.to(torch.float64).reshape(8, 32)
        b_prem = torch.einsum("gde,gd->ge", p, bq)
        b_abs = torch.einsum("ij,je->ie", m, b_prem).reshape(256).to(b_q_phys.dtype)
    return w_abs, b_abs


class Jev8x32VhaAdapter(nn.Module):
    """8x32 Kronecker VHA factor adapter for `[256, ZORO_DIM]` JevHead query/key projections."""

    def __init__(self, post_rank: int = 4, premix_alpha: float = 0.04, delta: float = 0.15) -> None:
        super().__init__()
        self.delta = float(delta)
        self.delta_sub = min(0.07, math.sqrt(1.0 + self.delta) - 1.0)
        eye = torch.eye(32, dtype=torch.float32).unsqueeze(0).expand(8, -1, -1)
        if premix_alpha > 0.0:
            noise = torch.randn(8, 32, 32, dtype=torch.float32) * (premix_alpha / math.sqrt(32.0))
            self.premix_8 = nn.Parameter(eye.clone() + noise)
            self.clip_premix_spectrum_(self.delta_sub)
        else:
            self.premix_8 = nn.Parameter(eye.clone())
        self.post_a = nn.Parameter(torch.randn(8, int(post_rank), dtype=torch.float32) / math.sqrt(8.0))
        self.post_b = nn.Parameter(torch.zeros(8, int(post_rank), dtype=torch.float32))

    def forward(self, q_raw: torch.Tensor) -> torch.Tensor:
        """Transforms `[..., 256]` projected vector via `((I_8 + B A^T) kron I_32) @ diag(P_g^T) @ q_raw`."""
        if q_raw.shape[-1] != 256:
            raise ValueError(f"expected trailing dim 256, got {q_raw.shape[-1]}")
        lead = q_raw.shape[:-1]
        qr = q_raw.reshape(*lead, 8, 32)
        p = self.premix_8.to(dtype=q_raw.dtype, device=q_raw.device)
        q_prem = torch.einsum("gde,...gd->...ge", p, qr)
        m = torch.eye(8, dtype=q_raw.dtype, device=q_raw.device) + (
            self.post_b.to(dtype=q_raw.dtype, device=q_raw.device)
            @ self.post_a.to(dtype=q_raw.dtype, device=q_raw.device).t()
        )
        return torch.einsum("ij,...je->...ie", m, q_prem).reshape(*lead, 256)

    def effective_weight_bias(
        self,
        w_phys: torch.Tensor,
        b_phys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Differentiable F32 effective `(w_eff, b_eff)` for absorbed L2 anchoring during training/QAD."""
        in_dim = w_phys.shape[1]
        wq = w_phys.to(torch.float32).reshape(8, 32, in_dim)
        p = self.premix_8.to(dtype=torch.float32, device=wq.device)
        q_prem = torch.einsum("gde,gdn->gen", p, wq)
        m = torch.eye(8, dtype=torch.float32, device=wq.device) + (
            self.post_b.to(dtype=torch.float32, device=wq.device)
            @ self.post_a.to(dtype=torch.float32, device=wq.device).t()
        )
        w_eff = torch.einsum("ij,jen->ien", m, q_prem).reshape(256, in_dim)
        b_eff = None
        if b_phys is not None:
            bq = b_phys.to(torch.float32).reshape(8, 32)
            b_prem = torch.einsum("gde,gd->ge", p, bq)
            b_eff = torch.einsum("ij,je->ie", m, b_prem).reshape(256)
        return w_eff, b_eff

    @torch.no_grad()
    def clip_premix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta_sub if delta is None else float(delta)
        return _clip_premix_groups_(self.premix_8, 32, cap)

    @torch.no_grad()
    def clip_postmix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta_sub if delta is None else float(delta)
        return _clip_postmix_lr_(self.post_a, self.post_b, cap)

    @torch.no_grad()
    def clip_spectrum_(
        self,
        delta_premix: Optional[float] = None,
        delta_postmix: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Jointly clips Premix & Postmix at `<= 0.07` so coupled Kronecker singular values lie in `[0.85, 1.15]`."""
        return (
            self.clip_premix_spectrum_(delta_premix),
            self.clip_postmix_spectrum_(delta_postmix),
        )

    @torch.no_grad()
    def absorb(
        self,
        w_q_phys: torch.Tensor,
        b_q_phys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return jev_8x32_vha_absorb(w_q_phys, self.premix_8.data, self.post_a.data, self.post_b.data, b_q_phys)


@torch.no_grad()
def partial_rope_procrustes_orthogonal(
    w_k_a: torch.Tensor,
    w_k_b: torch.Tensor,
    rotary_dim: int = 64,
) -> torch.Tensor:
    """Computes `O in SO(2)^(rotary_dim/2) x O(d - rotary_dim)` aligning `w_k_b @ O` toward `w_k_a`
    for GQA-4 -> VHA GQA-2 upcycling while commuting strictly with partial RoPE."""
    d, _ = w_k_a.shape
    a = w_k_a.to(torch.float64)
    b = w_k_b.to(torch.float64)
    orth = torch.eye(d, dtype=torch.float64, device=a.device)

    half_rot = rotary_dim // 2
    for j in range(half_rot):
        u1, u2 = a[j], a[j + half_rot]
        v1, v2 = b[j], b[j + half_rot]
        num = float((v1 @ u2 - v2 @ u1).item())
        den = float((v1 @ u1 + v2 @ u2).item())
        theta = math.atan2(num, den) if (num != 0.0 or den != 0.0) else 0.0
        c, s = math.cos(theta), math.sin(theta)
        orth[j, j] = c
        orth[j, j + half_rot] = -s
        orth[j + half_rot, j] = s
        orth[j + half_rot, j + half_rot] = c

    if d > rotary_dim:
        a_nope = a[rotary_dim:]
        b_nope = b[rotary_dim:]
        u, _, vh = torch.linalg.svd(a_nope @ b_nope.t(), full_matrices=False)
        orth[rotary_dim:, rotary_dim:] = (vh.t() @ u.t()).t()
    return orth.to(w_k_a.dtype)


# ---------------------------------------------------------------------------
# FlashMask-3: 4-Vector Bounds, 3-Way Classifier, Localization & Packers
# ---------------------------------------------------------------------------


def normalize_4vec(
    lts: np.ndarray,
    lte: np.ndarray,
    uts: np.ndarray,
    ute: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Maps empty intervals (`s >= e`) to `(MASK_INF, -MASK_INF)`, merges overlaps, and canonicalizes UT-only into Slot 1."""
    lts_i = np.asarray(lts, dtype=np.int64)
    lte_i = np.asarray(lte, dtype=np.int64)
    uts_i = np.asarray(uts, dtype=np.int64)
    ute_i = np.asarray(ute, dtype=np.int64)

    v_lt = lts_i < lte_i
    v_ut = uts_i < ute_i
    overlap = v_lt & v_ut & (ute_i >= lts_i) & (lte_i >= uts_i)
    ut_only = (~v_lt) & v_ut

    s1 = np.where(
        overlap,
        np.minimum(lts_i, uts_i),
        np.where(v_lt, lts_i, np.where(ut_only, uts_i, MASK_INF)),
    )
    e1 = np.where(
        overlap,
        np.maximum(lte_i, ute_i),
        np.where(v_lt, lte_i, np.where(ut_only, ute_i, -MASK_INF)),
    )
    s2 = np.where(overlap | ut_only, MASK_INF, np.where(v_ut, uts_i, MASK_INF))
    e2 = np.where(overlap | ut_only, -MASK_INF, np.where(v_ut, ute_i, -MASK_INF))
    return s1, e1, s2, e2


def build_panel_bounds_4vec(
    lts: np.ndarray,
    lte: np.ndarray,
    uts: np.ndarray,
    ute: np.ndarray,
    k_block: int = 64,
) -> Tuple[np.ndarray, ...]:
    """Computes exact min/max 4-vector bounds strictly over valid keys per block (zero fake tail padding)."""
    s1, e1, s2, e2 = normalize_4vec(lts, lte, uts, ute)
    n_k = len(s1)
    if n_k == 0:
        empty = np.zeros(0, dtype=np.int64)
        return (empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy())

    n_blk = (n_k + k_block - 1) // k_block
    s1_min = np.empty(n_blk, dtype=np.int64)
    s1_max = np.empty(n_blk, dtype=np.int64)
    e1_min = np.empty(n_blk, dtype=np.int64)
    e1_max = np.empty(n_blk, dtype=np.int64)
    s2_min = np.empty(n_blk, dtype=np.int64)
    s2_max = np.empty(n_blk, dtype=np.int64)
    e2_min = np.empty(n_blk, dtype=np.int64)
    e2_max = np.empty(n_blk, dtype=np.int64)

    for kb in range(n_blk):
        k0 = kb * k_block
        k1 = min(n_k, k0 + k_block)
        s1_min[kb] = s1[k0:k1].min()
        s1_max[kb] = s1[k0:k1].max()
        e1_min[kb] = e1[k0:k1].min()
        e1_max[kb] = e1[k0:k1].max()
        s2_min[kb] = s2[k0:k1].min()
        s2_max[kb] = s2[k0:k1].max()
        e2_min[kb] = e2[k0:k1].min()
        e2_max[kb] = e2[k0:k1].max()

    return (s1_min, s1_max, e1_min, e1_max, s2_min, s2_max, e2_min, e2_max)


def classify_tile_3way(
    s1_min: int,
    s1_max: int,
    e1_min: int,
    e1_max: int,
    s2_min: int,
    s2_max: int,
    e2_min: int,
    e2_max: int,
    q0: int,
    q1: int,
) -> str:
    if (s1_max <= q0 and e1_min >= q1) or (s2_max <= q0 and e2_min >= q1):
        return "SKIP"
    u1 = (e1_max <= q0) or (s1_min >= q1)
    u2 = (e2_max <= q0) or (s2_min >= q1)
    return "UNMASKED" if (u1 and u2) else "PARTIAL"


def clip_shift_max_localize(vec: np.ndarray, offsets: Sequence[int], chunk_w: int) -> np.ndarray:
    """FlashMask-3 Theorem 1 zero-communication local interval remapping over discontiguous chunks."""
    v = np.asarray(vec, dtype=np.int64)
    out = np.zeros_like(v)
    for i, off in enumerate(offsets):
        loc = np.clip(v - int(off), 0, int(chunk_w))
        shifted = np.where(loc > 0, loc + i * int(chunk_w), 0)
        out = np.maximum(out, shifted)
    return out


def build_stage_perforated_4vec(n1: int, n2: int, n0: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form 4-vector mask for stage-contiguous `[Pass 1 | Pass 2 | Closed]` buffer."""
    n_open = n1 + n2
    n_tot = n_open + n0
    lts = np.zeros(n_tot, dtype=np.int32)
    lte = np.full(n_tot, n_tot, dtype=np.int32)
    uts = np.zeros(n_tot, dtype=np.int32)
    ute = np.zeros(n_tot, dtype=np.int32)
    lts[:n_open] = n_open
    return lts, lte, uts, ute


def build_single_pass_consistency_4vec(
    n_full: int = 216,
    n_p1: int = 108,
    n_p2: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass `[CanonicalFull | Pass1 | Pass2]` packed bidirectional ViT consistency 4-vector mask."""
    n_tot = n_full + n_p1 + n_p2
    lts = np.zeros(n_tot, dtype=np.int32)
    lte = np.full(n_tot, n_tot, dtype=np.int32)
    uts = np.zeros(n_tot, dtype=np.int32)
    ute = np.zeros(n_tot, dtype=np.int32)
    lts[:n_full] = n_full
    lts[n_full:] = n_tot
    uts[n_full : n_full + n_p1] = 0
    ute[n_full : n_full + n_p1] = n_full
    uts[n_full + n_p1 :] = 0
    ute[n_full + n_p1 :] = n_full + n_p1
    return lts, lte, uts, ute


def build_counterfactual_share_question_4vec(
    lv: int,
    l0: int,
    pos_branch_lens: Sequence[int],
    neg_branch_lens: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enforces `[P_vis(0..Lv) | P_txt(Lv..L0) | B+_1..m | B-_1..n]` causal prefix & branch isolation."""
    if lv > l0:
        raise ValueError("lv must be <= l0")
    branches = list(pos_branch_lens) + list(neg_branch_lens)
    s_neg = l0 + sum(pos_branch_lens)
    n_tot = s_neg + sum(neg_branch_lens)

    lts = np.zeros(n_tot, dtype=np.int32)
    lte = np.full(n_tot, n_tot, dtype=np.int32)
    uts = np.zeros(n_tot, dtype=np.int32)
    ute = np.zeros(n_tot, dtype=np.int32)

    idx_vis = np.arange(lv, dtype=np.int32)
    lts[:lv] = s_neg
    ute[:lv] = idx_vis
    idx_txt = np.arange(lv, l0, dtype=np.int32)
    lts[lv:l0] = n_tot
    ute[lv:l0] = idx_txt

    cur = l0
    for blen in branches:
        end = cur + blen
        idx_b = np.arange(cur, end, dtype=np.int32)
        lts[cur:end] = end
        ute[cur:end] = idx_b
        cur = end
    return lts, lte, uts, ute


def build_document_pack_4vec(
    lengths: Sequence[int], causal: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpadded document packing 4-vector mask `[Doc_1 | ... | Doc_M]` with zero cross-doc leak."""
    n_tot = sum(int(x) for x in lengths)
    lts = np.zeros(n_tot, dtype=np.int32)
    lte = np.full(n_tot, n_tot, dtype=np.int32)
    uts = np.zeros(n_tot, dtype=np.int32)
    ute = np.zeros(n_tot, dtype=np.int32)
    cur = 0
    for seg in lengths:
        end = cur + int(seg)
        lts[cur:end] = end
        if causal:
            ute[cur:end] = np.arange(cur, end, dtype=np.int32)
        else:
            ute[cur:end] = cur
        cur = end
    return lts, lte, uts, ute


def fourvec_to_dense_bool_mask(
    lts: np.ndarray,
    lte: np.ndarray,
    uts: np.ndarray,
    ute: np.ndarray,
    n_q: Optional[int] = None,
) -> np.ndarray:
    """Returns `[n_q, n_k]` boolean keep-mask (`True` = unmasked/attend, `False` = masked)."""
    n_k = len(lts)
    n_q_eff = n_k if n_q is None else n_q
    q_idx = np.arange(n_q_eff, dtype=np.int64)[:, None]
    lt_mask = (lts[None, :] < lte[None, :]) & (q_idx >= lts[None, :]) & (q_idx < lte[None, :])
    ut_mask = (uts[None, :] < ute[None, :]) & (q_idx >= uts[None, :]) & (q_idx < ute[None, :])
    return ~(lt_mask | ut_mask)


def compile_4vec_to_flex_blockmask(
    lts: np.ndarray,
    lte: np.ndarray,
    uts: np.ndarray,
    ute: np.ndarray,
    n_q: int,
    block_size: int = 64,
) -> Dict[str, object]:
    """Compiles 4-vector bounds into FlexAttention-compatible per-Q-block `full_kv_indices` & `kv_indices`."""
    bounds = build_panel_bounds_4vec(lts, lte, uts, ute, k_block=block_size)
    s1_min, s1_max, e1_min, e1_max, s2_min, s2_max, e2_min, e2_max = bounds
    n_k = len(lts)
    n_q_blk = (n_q + block_size - 1) // block_size
    n_k_blk = len(s1_min)

    full_kv_indices: List[List[int]] = []
    kv_indices: List[List[int]] = []
    skip_cnt = 0
    unmasked_cnt = 0
    partial_cnt = 0

    for qb in range(n_q_blk):
        q0 = qb * block_size
        q1 = min(n_q, q0 + block_size)
        full_row: List[int] = []
        part_row: List[int] = []
        for kb in range(n_k_blk):
            k0 = kb * block_size
            valid_k_len = min(n_k, k0 + block_size) - k0
            cls = classify_tile_3way(
                int(s1_min[kb]),
                int(s1_max[kb]),
                int(e1_min[kb]),
                int(e1_max[kb]),
                int(s2_min[kb]),
                int(s2_max[kb]),
                int(e2_min[kb]),
                int(e2_max[kb]),
                q0,
                q1,
            )
            # Downgrade partial-length tail key blocks from UNMASKED -> PARTIAL to prevent OOB tail leakage.
            if cls == "UNMASKED" and valid_k_len < block_size:
                cls = "PARTIAL"
            if cls == "SKIP":
                skip_cnt += 1
            elif cls == "UNMASKED":
                unmasked_cnt += 1
                full_row.append(kb)
            else:
                partial_cnt += 1
                part_row.append(kb)
        full_kv_indices.append(full_row)
        kv_indices.append(part_row)

    return {
        "full_kv_indices": full_kv_indices,
        "kv_indices": kv_indices,
        "skip_count": skip_cnt,
        "unmasked_count": unmasked_cnt,
        "partial_count": partial_cnt,
    }


def _solve_2way_exact(items: Sequence[Tuple[int, float]], cap: int) -> Tuple[List[int], List[int]]:
    k = len(items)
    if k <= 16:
        best_diff = float("inf")
        best_mask = 0
        total = sum(w for _, w in items)
        for mask in range(1 << k):
            cnt = mask.bit_count()
            if cnt > cap or (k - cnt) > cap:
                continue
            s = sum(items[idx][1] for idx in range(k) if (mask >> idx) & 1)
            diff = abs(2.0 * s - total)
            if diff < best_diff:
                best_diff = diff
                best_mask = mask
        a = [items[idx][0] for idx in range(k) if (best_mask >> idx) & 1]
        b = [items[idx][0] for idx in range(k) if not ((best_mask >> idx) & 1)]
        return a, b
    items_s = sorted(items, key=lambda x: -x[1])
    a, b = [], []
    sa, sb = 0.0, 0.0
    for idx, w in items_s:
        if len(b) >= cap or (len(a) < cap and sa <= sb):
            a.append(idx)
            sa += w
        else:
            b.append(idx)
            sb += w
    return a, b


def _feas_3way(
    items: Sequence[Tuple[int, float]],
    caps: Tuple[int, int, int],
    u: float,
) -> Optional[Tuple[List[int], List[int], List[int]]]:
    sorted_items = sorted(items, key=lambda x: -x[1])
    n = len(sorted_items)
    suffix = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + sorted_items[i][1]
    bins: List[List[int]] = [[], [], []]
    loads = [0.0, 0.0, 0.0]

    def dfs(pos: int) -> bool:
        if pos == n:
            return True
        rem = suffix[pos]
        avail_sum = sum((u - loads[b]) for b in range(3) if len(bins[b]) < caps[b])
        if avail_sum + 1e-9 < rem:
            return False
        idx, w = sorted_items[pos]
        seen_state = set()
        for b in range(3):
            if len(bins[b]) >= caps[b] or loads[b] + w > u + 1e-9:
                continue
            state = (len(bins[b]), round(loads[b], 6))
            if state in seen_state:
                continue
            seen_state.add(state)
            bins[b].append(idx)
            loads[b] += w
            if dfs(pos + 1):
                return True
            loads[b] -= w
            bins[b].pop()
        return False

    if dfs(0):
        return (list(bins[0]), list(bins[1]), list(bins[2]))
    return None


def solve_ipo_3phase(weights: Sequence[float], num_parts: int, kappa: Optional[int] = None) -> List[List[int]]:
    """FlashMask-3 Appendix C.3.1 Algorithm 1 inner 3-Phase IPO load balancer."""
    n = len(weights)
    if num_parts <= 0:
        raise ValueError("num_parts must be positive")
    cap = int(kappa) if kappa is not None else max(1, (n + num_parts - 1) // num_parts)
    if cap * num_parts < n:
        cap = (n + num_parts - 1) // num_parts

    w_floats = [float(w) for w in weights]
    all_int = all(abs(w - round(w)) < 1e-9 for w in w_floats)
    w_sum = sum(w_floats)
    w_max = max(w_floats, default=0.0)
    lb = max((float(math.ceil(w_sum / num_parts - 1e-9)) if all_int else w_sum / num_parts), w_max)

    # Phase 1: cardinality-constrained LPT
    indexed = sorted(enumerate(w_floats), key=lambda x: (-x[1], x[0]))
    buckets: List[List[int]] = [[] for _ in range(num_parts)]
    loads = [0.0] * num_parts
    for idx, w in indexed:
        valid = [b for b in range(num_parts) if len(buckets[b]) < cap]
        best_b = min(valid, key=lambda b: (loads[b], len(buckets[b]), b))
        buckets[best_b].append(idx)
        loads[best_b] += w

    if num_parts < 2 or max(loads) <= lb + 1e-9:
        return buckets

    for _outer in range(16):
        # Phase 2: scan ALL partner buckets `r != hi` for strictest makespan drop
        for _p2 in range(num_parts * num_parts):
            hi = max(range(num_parts), key=lambda b: (loads[b], b))
            if loads[hi] <= lb + 1e-9:
                break
            partners = sorted((r for r in range(num_parts) if r != hi), key=lambda r: (loads[r], r))
            best_cand = None
            best_max = loads[hi] - 1e-9
            for r in partners:
                if max(loads[r], 0.5 * (loads[hi] + loads[r])) >= best_max:
                    continue
                pair = [(i, w_floats[i]) for i in buckets[hi] + buckets[r]]
                a, b_part = _solve_2way_exact(pair, cap)
                sa = sum(w_floats[i] for i in a)
                sb = sum(w_floats[i] for i in b_part)
                cand_max = max(sa, sb)
                if cand_max < best_max:
                    best_max = cand_max
                    best_cand = (r, a, b_part, sa, sb)
            if best_cand is not None:
                r, a, b_part, sa, sb = best_cand
                buckets[hi], buckets[r] = a, b_part
                loads[hi], loads[r] = sa, sb
            else:
                break

        if max(loads) <= lb + 1e-9 or num_parts < 3 or cap > 8:
            break

        # Phase 3: FEAS3WAY over ascending-load partner pairs `(r1, r2)`
        hi = max(range(num_parts), key=lambda b: (loads[b], b))
        phi = loads[hi]
        others = sorted((r for r in range(num_parts) if r != hi), key=lambda r: (loads[r], r))
        improved_p3 = False
        for i_p in range(len(others)):
            for j_p in range(i_p + 1, len(others)):
                r1, r2 = others[i_p], others[j_p]
                tri_items = [(idx, w_floats[idx]) for idx in buckets[hi] + buckets[r1] + buckets[r2]]
                tri_sum = sum(w for _, w in tri_items)
                tri_lb = max(
                    (float(math.ceil(tri_sum / 3.0 - 1e-9)) if all_int else tri_sum / 3.0),
                    max((w for _, w in tri_items), default=0.0),
                )
                if tri_lb >= phi - 1e-9:
                    continue
                probe_u = (phi - 1.0 + 1e-9) if all_int else (phi - 1e-5)
                if probe_u < tri_lb - 1e-9:
                    continue
                res = _feas_3way(tri_items, (cap, cap, cap), probe_u)
                if res is not None:
                    best_split = res
                    lo_u, hi_u = tri_lb, (phi - 1.0 if all_int else probe_u)
                    steps_bs = int(math.ceil(math.log2(max(2.0, hi_u - lo_u + 1.0)))) + 1 if all_int else 14
                    for _ in range(steps_bs):
                        if hi_u - lo_u <= (0.5 if all_int else 1e-6):
                            break
                        mid_u = float(math.floor(0.5 * (lo_u + hi_u))) if all_int else 0.5 * (lo_u + hi_u)
                        r_mid = _feas_3way(tri_items, (cap, cap, cap), mid_u)
                        if r_mid is not None:
                            best_split = r_mid
                            hi_u = mid_u
                        else:
                            lo_u = (mid_u + 1.0) if all_int else mid_u
                    buckets[hi], buckets[r1], buckets[r2] = best_split
                    loads[hi] = sum(w_floats[x] for x in best_split[0])
                    loads[r1] = sum(w_floats[x] for x in best_split[1])
                    loads[r2] = sum(w_floats[x] for x in best_split[2])
                    improved_p3 = True
                    break
            if improved_p3:
                break
        if not improved_p3:
            break

    return buckets


# ---------------------------------------------------------------------------
# Q8_0 Block-32 Oscillation Damping, QWENGYRE Tree Loss, Tequila & Ring Buffer
# ---------------------------------------------------------------------------


def q8_0_oscillation_damping_loss(
    weight: torch.Tensor,
    prev_weight: Optional[torch.Tensor] = None,
    block_size: int = 32,
    f16_scale: bool = True,
    importance_weighted: bool = False,
) -> torch.Tensor:
    """Block-32 Q8_0 quantization-grid damping preventing half-step rounding limit-cycles.

    Matches GGML `BlockQ8_0` (`d_i = f16(max(|w_blk|) / 127.0)`) via transient f16 scale rounding
    while returning pure F32 scalars (zero FP16 weight exports).
    """
    w_flat = weight.to(torch.float32).reshape(-1)
    n = w_flat.numel()
    if n == 0:
        return torch.zeros((), dtype=torch.float32, device=weight.device)
    pad = (-n) % int(block_size)
    if pad:
        w_flat = torch.cat([w_flat, torch.zeros(pad, dtype=torch.float32, device=weight.device)])
    w_blk = w_flat.reshape(-1, int(block_size))
    scale_raw = (w_blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    if f16_scale:
        scale_raw = scale_raw.to(torch.float16).to(torch.float32).clamp_min(1e-8)
    scale = scale_raw.detach()
    q_coord = w_blk / scale
    q_snap = torch.round(q_coord).clamp(-127.0, 127.0).detach()

    err_sq = (q_coord - q_snap).pow(2)
    if importance_weighted:
        blk_rms = w_blk.pow(2).mean(dim=-1, keepdim=True).sqrt()
        w_imp = (blk_rms + w_blk.abs()).detach()
        w_imp = w_imp / w_imp.mean().clamp_min(1e-8)
        grid_loss = (w_imp * err_sq).mean()
    else:
        grid_loss = err_sq.mean()

    if prev_weight is not None:
        p_flat = prev_weight.detach().to(torch.float32).reshape(-1)
        if pad:
            p_flat = torch.cat([p_flat, torch.zeros(pad, dtype=torch.float32, device=weight.device)])
        p_blk = p_flat.reshape(-1, int(block_size))
        p_scale = (p_blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        if f16_scale:
            p_scale = p_scale.to(torch.float16).to(torch.float32).clamp_min(1e-8)
        p_snap = torch.round(p_blk / p_scale).clamp(-127.0, 127.0)
        flip_mask = (q_snap != p_snap).to(torch.float32)
        damp = ((q_coord - p_snap).pow(2) * flip_mask).mean()
        return grid_loss + 0.5 * damp
    return grid_loss


def tequila_biasfree_detached_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    w_q: torch.Tensor,
    gamma: torch.Tensor | float,
    lambda_t: float = 1e-3,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Detached-STE Tequila forward reactivation preserving `+0 B` bias-free export at `lambda_t -> 0`."""
    w_ste = w + (gamma * w_q - w).detach()
    y = F.linear(x, w_ste, bias)
    if lambda_t > 0.0:
        dead = (w_q == 0).to(w.dtype)
        y = y + float(lambda_t) * F.linear(x, w * dead, None)
    return y


def select_4tier_target(
    status: str,
    preserved_state_fidelity: float = 1.0,
    assessable: bool = True,
) -> Tuple[float, float]:
    """Maps episode outcome to `(target, loss_weight)` preserving fault/timeout/abstain separation."""
    st = status.lower()
    if st == "fault":
        return 0.0, 0.0
    if st == "timeout":
        if not assessable:
            return 0.0, 0.0
        return float(max(0.0, min(1.0, preserved_state_fidelity))), 1.0
    if st == "abstain":
        return 0.5, 1.0
    if st == "pass":
        return 1.0, 1.0
    if st == "fail":
        return 0.0, 1.0
    raise ValueError(f"unknown 4-tier episode status: {status}")


def compute_tree_normalized_loss(
    branch_losses: Sequence[torch.Tensor],
    shared_prefix_loss: Optional[torch.Tensor] = None,
    sibling_margin_loss: Optional[torch.Tensor] = None,
    lambda_cf: float = 0.25,
    branch_token_counts: Optional[Sequence[int]] = None,
    shared_prefix_tokens: int = 0,
) -> torch.Tensor:
    """QWENGYRE `L_r / L_i` token-proportion deduplicated shared-prefix tree loss (zero-safe when `L_i == 0`)."""
    if branch_token_counts is not None:
        if len(branch_token_counts) != len(branch_losses):
            raise ValueError("branch_token_counts must match branch_losses length")
        weighted_parts: List[torch.Tensor] = []
        tot_tokens = 0
        dev: Optional[torch.device] = None
        if shared_prefix_loss is not None and shared_prefix_tokens > 0:
            dev = shared_prefix_loss.device
            tot_tokens += int(shared_prefix_tokens)
            weighted_parts.append(shared_prefix_loss.reshape(()) * float(shared_prefix_tokens))
        for b_loss, b_toks in zip(branch_losses, branch_token_counts):
            if b_loss is not None and int(b_toks) > 0:
                dev = b_loss.device if dev is None else dev
                tot_tokens += int(b_toks)
                weighted_parts.append(b_loss.reshape(()) * float(b_toks))
        if tot_tokens == 0 or not weighted_parts:
            return torch.zeros((), dtype=torch.float32, device=dev)
        loss = torch.stack(weighted_parts).sum() / float(tot_tokens)
    else:
        parts = [x for x in branch_losses if x is not None]
        if shared_prefix_loss is not None:
            parts.append(shared_prefix_loss)
        if not parts:
            return torch.zeros((), dtype=torch.float32)
        loss = torch.stack([p.reshape(()) for p in parts]).sum() / float(len(parts))

    if sibling_margin_loss is not None:
        loss = loss + float(lambda_cf) * sibling_margin_loss.reshape(())
    return loss


@dataclass
class RingBufferCursor:
    """Waterlevel-controlled `mmap` ring buffer scheduler (`phi = 0.5, mu = 3 => E[d] = 1.5`)."""

    num_slots: int = 2048
    phi: float = 0.5
    mu: int = 3
    write_pos: int = 0
    step_in_burst: int = 0

    def needs_refill(self) -> bool:
        return self.step_in_burst == 0

    def step(self, batch_docs: int = 512) -> Tuple[int, int]:
        start = self.write_pos % self.num_slots
        end = (start + batch_docs) % self.num_slots
        self.write_pos = end
        self.step_in_burst = (self.step_in_burst + 1) % self.mu
        return start, end
