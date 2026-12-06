"""Shared VHA (Virtual Head Attention), FlashMask-3, 3-Phase IPO & Q8_0 Damping Primitives.

Implements the cross-verified Doc 3/4/5 algorithms cleanly in pure PyTorch + NumPy:
- Offline-only `VhaReparamAdapter` (`[out, in]` convention, KV-group-major `vh = g * hq_phys + i`,
  Q Premix with optional bias absorption, Linear Postmix without transpose, thin QR-SVD Weyl
  clipping at strict delta = 0.15, F64 merge casting cleanly without F16).
- `Jev8x32VhaAdapter` / `jev_8x32_vha_absorb` 8x32 Kronecker VHA factor absorption (`[256, in_dim]`)
  and Partial-RoPE `SO(2)^32 x O(d - 64)` Procrustes orthogonal alignment.
- FlashMask-3 4-vector bounds normalization, 8-bound 3-way tile classifier (`SKIP`/`UNMASKED`/`PARTIAL`),
  Theorem 1 `clip_shift_max_localize`, Stage-Contiguous Perforation, Single-Pass Consistency,
  Counterfactual Share Question tree masks, Document Packing, FlexAttention block-index compiler,
  and inner 3-Phase IPO solver.
- Q8_0 block-32 rounding-oscillation damping loss, QWENGYRE `1/L_i` shared-prefix tree loss,
  4-tier partial scoring, `mmap` ring cursor, and zero-FP16 + holdout-seed guards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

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


class VhaReparamAdapter(nn.Module):
    """Offline VHA Premix + Postmix adapter with Weyl spectral clipping and F64 absorption.

    Head ordering uses KV-group-major virtual index `vh = g * h_q_phys + i`
    matching Rust `let kv = head / (h / hkv);`.
    """

    def __init__(
        self,
        h_q_phys: int,
        h_kv: int,
        head_dim: int,
        post_rank: int = 0,
        premix_alpha: float = 0.1,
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
        noise = torch.randn(self.h_kv, self.head_dim, self.head_dim, dtype=torch.float32) * (
            self.premix_alpha / math.sqrt(float(self.head_dim))
        )
        self.q_premix = nn.Parameter(eye.clone() + noise)
        self.post_a = nn.Parameter(torch.randn(self.h_v, self.post_rank, dtype=torch.float32) / math.sqrt(float(self.h_v)))
        self.post_b = nn.Parameter(torch.zeros(self.h_v, self.post_rank, dtype=torch.float32))

    def expand_query_before_norm(self, q_phys: torch.Tensor) -> torch.Tensor:
        """Expands `[..., h_q_phys, head_dim]` -> `[..., h_v, head_dim]` before RoPE/q_norm."""
        if q_phys.shape[-2:] != (self.h_q_phys, self.head_dim):
            raise ValueError(f"expected tail ({self.h_q_phys}, {self.head_dim}), got {tuple(q_phys.shape[-2:])}")
        q_exp = torch.einsum("...id,gde->...gie", q_phys, self.q_premix.to(q_phys.dtype))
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
    def clip_postmix_spectrum_(self, delta: Optional[float] = None) -> float:
        """O(H_v r^2 + r^3) thin QR-SVD Weyl clipping keeping singular values of Postmix in [1-delta, 1+delta]."""
        cap = self.delta if delta is None else float(delta)
        b = self.post_b.data.float()
        a = self.post_a.data.float()
        if torch.all(b == 0):
            return 0.0
        _, rb = torch.linalg.qr(b, mode="reduced")
        _, ra = torch.linalg.qr(a, mode="reduced")
        core = rb @ ra.t()
        sigma_max = float(torch.linalg.svdvals(core)[0].item())
        if sigma_max > cap:
            self.post_b.data.mul_(cap / (sigma_max + 1e-12))
            sigma_max = cap
        return sigma_max

    @torch.no_grad()
    def merge_q_weight_out_in(
        self,
        w_q_phys: torch.Tensor,
        b_q_phys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """F64 algebraic absorption into PyTorch/Candle `[h_v * head_dim, in_dim]` weight and optional bias."""
        in_dim = w_q_phys.shape[1]
        wq = w_q_phys.to(torch.float64).reshape(self.h_q_phys, self.head_dim, in_dim)
        p = self.q_premix.to(torch.float64).to(wq.device)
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
    p = premix_8.to(torch.float64).to(wq.device)
    q_prem = torch.einsum("gde,gdn->gen", p, wq)
    m = torch.eye(8, dtype=torch.float64, device=wq.device) + (
        post_b.to(torch.float64).to(wq.device) @ post_a.to(torch.float64).to(wq.device).t()
    )
    w_abs = torch.einsum("ij,jen->ien", m, q_prem).reshape(256, in_dim).to(w_q_phys.dtype)
    b_abs = None
    if b_q_phys is not None:
        bq = b_q_phys.to(torch.float64).reshape(8, 32)
        b_prem = torch.einsum("gde,gd->ge", p, bq)
        b_abs = torch.einsum("ij,je->ie", m, b_prem).reshape(256).to(b_q_phys.dtype)
    return w_abs, b_abs


class Jev8x32VhaAdapter(nn.Module):
    """8x32 Kronecker VHA factor adapter for `[256, ZORO_DIM]` JevHead query projection."""

    def __init__(self, post_rank: int = 4, premix_alpha: float = 0.08, delta: float = 0.15) -> None:
        super().__init__()
        self.delta = float(delta)
        eye = torch.eye(32, dtype=torch.float32).unsqueeze(0).expand(8, -1, -1)
        noise = torch.randn(8, 32, 32, dtype=torch.float32) * (premix_alpha / math.sqrt(32.0))
        self.premix_8 = nn.Parameter(eye.clone() + noise)
        self.post_a = nn.Parameter(torch.randn(8, int(post_rank), dtype=torch.float32) / math.sqrt(8.0))
        self.post_b = nn.Parameter(torch.zeros(8, int(post_rank), dtype=torch.float32))

    def forward(self, q_raw: torch.Tensor) -> torch.Tensor:
        """Transforms `[..., 256]` projected query via `((I_8 + B A^T) kron I_32) @ diag(P_g^T) @ q_raw`."""
        if q_raw.shape[-1] != 256:
            raise ValueError(f"expected trailing dim 256, got {q_raw.shape[-1]}")
        lead = q_raw.shape[:-1]
        qr = q_raw.reshape(*lead, 8, 32)
        p = self.premix_8.to(q_raw.dtype)
        q_prem = torch.einsum("gde,...gd->...ge", p, qr)
        m = torch.eye(8, dtype=q_raw.dtype, device=q_raw.device) + (
            self.post_b.to(q_raw.dtype) @ self.post_a.to(q_raw.dtype).t()
        )
        return torch.einsum("ij,...je->...ie", m, q_prem).reshape(*lead, 256)

    @torch.no_grad()
    def clip_postmix_spectrum_(self, delta: Optional[float] = None) -> float:
        cap = self.delta if delta is None else float(delta)
        b = self.post_b.data.float()
        a = self.post_a.data.float()
        if torch.all(b == 0):
            return 0.0
        _, rb = torch.linalg.qr(b, mode="reduced")
        _, ra = torch.linalg.qr(a, mode="reduced")
        core = rb @ ra.t()
        sigma_max = float(torch.linalg.svdvals(core)[0].item())
        if sigma_max > cap:
            self.post_b.data.mul_(cap / (sigma_max + 1e-12))
            sigma_max = cap
        return sigma_max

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
    """Computes `O in SO(2)^(rotary_dim/2) x O(d - rotary_dim)` aligning `w_k_b @ O` toward `w_k_a`."""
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
    """Maps empty intervals (`s >= e`) to `(MASK_INF, -MASK_INF)` and merges touching/overlapping LT/UT."""
    lts_i = np.asarray(lts, dtype=np.int64)
    lte_i = np.asarray(lte, dtype=np.int64)
    uts_i = np.asarray(uts, dtype=np.int64)
    ute_i = np.asarray(ute, dtype=np.int64)

    v_lt = lts_i < lte_i
    v_ut = uts_i < ute_i
    overlap = v_lt & v_ut & (ute_i >= lts_i) & (lte_i >= uts_i)

    s1 = np.where(overlap, np.minimum(lts_i, uts_i), np.where(v_lt, lts_i, MASK_INF))
    e1 = np.where(overlap, np.maximum(lte_i, ute_i), np.where(v_lt, lte_i, -MASK_INF))
    s2 = np.where(overlap, MASK_INF, np.where(v_ut, uts_i, MASK_INF))
    e2 = np.where(overlap, -MASK_INF, np.where(v_ut, ute_i, -MASK_INF))
    return s1, e1, s2, e2


def build_panel_bounds_4vec(
    lts: np.ndarray,
    lte: np.ndarray,
    uts: np.ndarray,
    ute: np.ndarray,
    k_block: int = 64,
) -> Tuple[np.ndarray, ...]:
    s1, e1, s2, e2 = normalize_4vec(lts, lte, uts, ute)
    n_k = len(s1)
    pad = (-n_k) % k_block
    if pad:
        s1 = np.concatenate([s1, np.zeros(pad, dtype=np.int64)])
        e1 = np.concatenate([e1, np.full(pad, MASK_INF, dtype=np.int64)])
        s2 = np.concatenate([s2, np.full(pad, MASK_INF, dtype=np.int64)])
        e2 = np.concatenate([e2, np.full(pad, -MASK_INF, dtype=np.int64)])
    s1 = s1.reshape(-1, k_block)
    e1 = e1.reshape(-1, k_block)
    s2 = s2.reshape(-1, k_block)
    e2 = e2.reshape(-1, k_block)
    return (
        s1.min(axis=1),
        s1.max(axis=1),
        e1.min(axis=1),
        e1.max(axis=1),
        s2.min(axis=1),
        s2.max(axis=1),
        e2.min(axis=1),
        e2.max(axis=1),
    )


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
    """FlashMask-3 extracted inner 3-Phase IPO load balancer (Phase 1 LPT -> Phase 2 2-way -> Phase 3 FEAS3WAY)."""
    n = len(weights)
    if num_parts <= 0:
        raise ValueError("num_parts must be positive")
    cap = int(kappa) if kappa is not None else max(1, (n + num_parts - 1) // num_parts)
    if cap * num_parts < n:
        cap = (n + num_parts - 1) // num_parts

    indexed = sorted(enumerate(float(w) for w in weights), key=lambda x: (-x[1], x[0]))
    buckets: List[List[int]] = [[] for _ in range(num_parts)]
    loads = [0.0] * num_parts
    for idx, w in indexed:
        valid = [b for b in range(num_parts) if len(buckets[b]) < cap]
        best_b = min(valid, key=lambda b: (loads[b], len(buckets[b]), b))
        buckets[best_b].append(idx)
        loads[best_b] += w

    if num_parts < 2:
        return buckets

    for _ in range(num_parts * 2):
        hi = max(range(num_parts), key=lambda b: loads[b])
        lo = min(range(num_parts), key=lambda b: loads[b])
        if hi == lo or loads[hi] - loads[lo] <= 1e-9:
            break
        pair = [(i, float(weights[i])) for i in buckets[hi] + buckets[lo]]
        a, b_part = _solve_2way_exact(pair, cap)
        sa = sum(float(weights[i]) for i in a)
        sb = sum(float(weights[i]) for i in b_part)
        if max(sa, sb) + 1e-9 < max(loads[hi], loads[lo]):
            buckets[hi], buckets[lo] = a, b_part
            loads[hi], loads[lo] = sa, sb
        else:
            break

    if num_parts >= 3 and cap <= 8:
        order = sorted(range(num_parts), key=lambda b: loads[b])
        b_lo, b_mid, b_hi = order[0], order[len(order) // 2], order[-1]
        tri_items = [(i, float(weights[i])) for i in buckets[b_lo] + buckets[b_mid] + buckets[b_hi]]
        caps = (cap, cap, cap)
        hi_u = loads[b_hi]
        lo_u = max(sum(w for _, w in tri_items) / 3.0, max((w for _, w in tri_items), default=0.0))
        best_split = None
        for _ in range(18):
            mid_u = 0.5 * (lo_u + hi_u)
            res = _feas_3way(tri_items, caps, mid_u)
            if res is not None:
                best_split = res
                hi_u = mid_u
            else:
                lo_u = mid_u
        if best_split is not None:
            buckets[b_lo], buckets[b_mid], buckets[b_hi] = best_split
    return buckets


# ---------------------------------------------------------------------------
# Q8_0 Block-32 Oscillation Damping, QWENGYRE Tree Loss & 4-Tier Partial Scoring
# ---------------------------------------------------------------------------


def q8_0_oscillation_damping_loss(
    weight: torch.Tensor,
    prev_weight: Optional[torch.Tensor] = None,
    block_size: int = 32,
) -> torch.Tensor:
    """Block-32 Q8_0 quantization-grid damping preventing half-step rounding limit-cycles.

    Computes normalized squared distance from each weight to its nearest Q8_0 bucket center
    (`d_i = max(|w_blk|) / 127.0`), plus an optional step-to-step bucket-flip anchor against
    `prev_weight`. Pure F32 math with zero FP16 casts.
    """
    w_flat = weight.to(torch.float32).reshape(-1)
    n = w_flat.numel()
    if n == 0:
        return torch.zeros((), dtype=torch.float32, device=weight.device)
    pad = (-n) % int(block_size)
    if pad:
        w_flat = torch.cat([w_flat, torch.zeros(pad, dtype=torch.float32, device=weight.device)])
    w_blk = w_flat.reshape(-1, int(block_size))
    scale = (w_blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).detach()
    q_coord = w_blk / scale
    q_snap = torch.round(q_coord).clamp(-127.0, 127.0).detach()
    grid_loss = (q_coord - q_snap).pow(2).mean()
    if prev_weight is not None:
        p_flat = prev_weight.detach().to(torch.float32).reshape(-1)
        if pad:
            p_flat = torch.cat([p_flat, torch.zeros(pad, dtype=torch.float32, device=weight.device)])
        p_blk = p_flat.reshape(-1, int(block_size))
        p_scale = (p_blk.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        p_snap = torch.round(p_blk / p_scale).clamp(-127.0, 127.0)
        flip_mask = (q_snap != p_snap).to(torch.float32)
        damp = ((q_coord - p_snap).pow(2) * flip_mask).mean()
        return grid_loss + 0.5 * damp
    return grid_loss


def select_4tier_target(
    status: str,
    preserved_state_fidelity: float = 1.0,
) -> Tuple[float, float]:
    """Maps episode outcome to `(target, loss_weight)` preserving fault/timeout/abstain separation."""
    st = status.lower()
    if st == "fault":
        return 0.0, 0.0
    if st == "timeout":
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
) -> torch.Tensor:
    """QWENGYRE `1/L_i` deduplicated shared-prefix tree loss preventing complex-branch gradient inflation."""
    active = [x for x in branch_losses if x is not None]
    parts = list(active)
    if shared_prefix_loss is not None:
        parts.append(shared_prefix_loss)
    if not parts:
        raise ValueError("no active nodes in tree batch (L_i == 0)")
    l_i = float(len(parts))
    loss = torch.stack([p.reshape(()) for p in parts]).sum() / l_i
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
