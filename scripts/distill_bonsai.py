#!/usr/bin/env python3
"""
Ternary Bonsai 3-Stage Sidecar Restoration & QAD Adaptation Pipeline.

Stages implemented (all starting directly from original `bf16/` shards):
  0: 3-round alternating weighted low-rank SVD (r=8 BF16) <-> signed Block-128
     FWHT rotation <-> exact L2-optimal Q2_0_G128 coding into `*-sidecar-bf16.safetensors`.
  1: Activation-weighted g128 FP16 scale & (B) refinement against live linear inputs
     captured on GPU by `bonsai_calib --q8 --capture-inputs`.
  2: Progressive boundary-by-boundary BF16 residual highway distillation (`blk.b.bonsai_highway.{down,up}`)
     re-tracing student boundaries on ROCm before each boundary, with final-layer Top-32 KL,
     zero-centered/standard RMSNorm parity, JevHead pointer alignment (Zoro-1), confidence calibration
     (GravityOCR-KO), and balanced 12-language script margin (GravityOCR).
  3: `+0 B` QAD head adaptation (`jev_head` joint q8+bonsai probe alignment; delegating `jev_av_head`
     / `siglit_head` dual-grid retraining to existing distill scripts).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import safetensors
import safetensors.torch as st
import torch
import torch.nn.functional as F

try:
    from vha_flashmask import (
        DEFAULT_DEV_SEED,
        Jev8x32VhaAdapter,
        assert_no_fp16_tensors,
        solve_ipo_3phase,
        tequila_biasfree_detached_forward,
        verify_seed_allowed,
    )
except ImportError:  # pragma: no cover - package import fallback
    from scripts.vha_flashmask import (
        DEFAULT_DEV_SEED,
        Jev8x32VhaAdapter,
        assert_no_fp16_tensors,
        solve_ipo_3phase,
        tequila_biasfree_detached_forward,
        verify_seed_allowed,
    )


def quasar_optimal_scale(w: torch.Tensor, v_t: float = 1.0) -> torch.Tensor:
    """Computes QUASAR scale-aware balanced ternary group scale `gamma*` minimizing L2 error."""
    w_abs = w.abs().to(torch.float32)
    mask = w_abs > (0.5 * float(v_t) * w_abs.mean().clamp_min(1e-8))
    num = w_abs.where(mask, torch.zeros_like(w_abs)).sum()
    den = mask.to(torch.float32).sum().clamp_min(1.0)
    return num / den

BLOCK_ELEMS = 128
BLOCK_BYTES = 34
INV_SQRT_128 = 1.0 / math.sqrt(128.0)

MODEL_DEFAULTS = {
    "zoro-1": {
        "canon": "zoro",
        "family": "zoro",
        "plan": "zoro-bonsai",
        "boundaries": [7, 11, 15, 19, 23, 27, 31],
        "head_weight": "token_embd.weight",
    },
    "zoro": {
        "canon": "zoro",
        "family": "zoro",
        "plan": "zoro-bonsai",
        "boundaries": [7, 11, 15, 19, 23, 27, 31],
        "head_weight": "token_embd.weight",
    },
    "gocr-ko": {
        "canon": "GravityOCR-KO",
        "family": "gocr",
        "plan": "bonsai+head",
        "boundaries": [3, 7, 11, 14, 15],
        "head_weight": "output.weight",
    },
    "gocr-en": {
        "canon": "GravityOCR",
        "family": "gocr",
        "plan": "bonsai+head",
        "boundaries": [3, 7, 11, 14, 15],
        "head_weight": "output.weight",
    },
}


def hadamard_128() -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32))
    return h * INV_SQRT_128


H128 = hadamard_128()
LUT_CODE = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.float32)
SHIFTS_U8 = np.array([0, 2, 4, 6], dtype=np.uint8)
SIGN_SHIFTS = np.arange(8, dtype=np.uint8)


def unpack_sign_vec(sign_u8: torch.Tensor) -> torch.Tensor:
    arr = sign_u8.cpu().numpy()
    bits = ((arr[:, None] >> SIGN_SHIFTS[None, :]) & 1).reshape(-1)
    s = np.where(bits != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(s)


def fwht_128_signed(x: torch.Tensor, sign_vec: torch.Tensor) -> torch.Tensor:
    n_blocks = x.shape[-1] // BLOCK_ELEMS
    x_b = (x * sign_vec).reshape(-1, n_blocks, BLOCK_ELEMS)
    return (x_b @ H128).reshape(x.shape)


def inv_fwht_128_signed(x_rot: torch.Tensor, sign_vec: torch.Tensor) -> torch.Tensor:
    n_blocks = x_rot.shape[-1] // BLOCK_ELEMS
    x_b = (x_rot.reshape(-1, n_blocks, BLOCK_ELEMS) @ H128).reshape(x_rot.shape)
    return x_b * sign_vec


def decode_q2_0_g128_blocks(blocks_u8: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (q_rot_f32 [N, K], scales_f32 [N, nb], codes_i8_f32 [N, nb, 128])."""
    n = blocks_u8.shape[0]
    nb = k // BLOCK_ELEMS
    raw = blocks_u8.cpu().numpy().reshape(n, nb, BLOCK_BYTES)
    scales_np = np.frombuffer(np.ascontiguousarray(raw[:, :, :2]).tobytes(), dtype=np.float16).astype(np.float32).reshape(n, nb)
    packed = raw[:, :, 2:]
    codes2 = (packed[:, :, :, None] >> SHIFTS_U8[None, None, None, :]) & 3
    codes_f32 = LUT_CODE[codes2.reshape(n, nb, BLOCK_ELEMS)]
    q_rot = torch.from_numpy((codes_f32 * scales_np[:, :, None]).reshape(n, k))
    return q_rot, torch.from_numpy(scales_np), torch.from_numpy(codes_f32)


def pack_q2_0_g128_blocks(scales_f32: torch.Tensor, codes_i8: torch.Tensor) -> torch.Tensor:
    """Packs scales [N, nb] + codes {-1, 0, +1} [N, nb, 128] into U8 [N, nb * 34]."""
    n, nb, _ = codes_i8.shape
    c = codes_i8.cpu().numpy()
    u2 = np.where(c > 0.5, 1, np.where(c < -0.5, 2, 0)).astype(np.uint8).reshape(n, nb, 32, 4)
    packed = u2[..., 0] | (u2[..., 1] << 2) | (u2[..., 2] << 4) | (u2[..., 3] << 6)
    s_u8 = np.ascontiguousarray(scales_f32.cpu().numpy().astype(np.float16)).view(np.uint8).reshape(n, nb, 2)
    out = np.concatenate([s_u8, packed], axis=2).reshape(n, nb * BLOCK_BYTES)
    return torch.from_numpy(np.ascontiguousarray(out))


@torch.no_grad()
def encode_q2_0_g128_exact(w_rot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact L2-optimal ternary quantization per 128-element block."""
    n, k = w_rot.shape
    nb = k // BLOCK_ELEMS
    g = w_rot.reshape(n * nb, BLOCK_ELEMS)
    abs_sorted, _ = torch.sort(g.abs(), dim=1, descending=True)
    cs = torch.cumsum(abs_sorted, dim=1)
    ks = torch.arange(1, BLOCK_ELEMS + 1, dtype=torch.float32)[None, :]
    scores = (cs * cs) / ks
    best_k = torch.argmax(scores, dim=1)
    row_idx = torch.arange(n * nb, dtype=torch.long)
    scales_raw = cs[row_idx, best_k] / (best_k.to(torch.float32) + 1.0)
    scales_f16 = scales_raw.to(torch.float16).to(torch.float32)
    thr = 0.5 * scales_f16[:, None]
    codes = torch.where(
        (scales_f16[:, None] > 0.0) & (g >= thr),
        1.0,
        torch.where((scales_f16[:, None] > 0.0) & (g <= -thr), -1.0, 0.0),
    )
    scales_2d = scales_f16.reshape(n, nb)
    codes_3d = codes.reshape(n, nb, BLOCK_ELEMS)
    blocks = pack_q2_0_g128_blocks(scales_2d, codes_3d)
    q_rot = (codes_3d * scales_2d[:, :, None]).reshape(n, k)
    return blocks, q_rot, scales_2d


@torch.no_grad()
def randomized_weighted_svd(residual: torch.Tensor, col_s: torch.Tensor, rank: int, power_iters: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast top-r weighted SVD returning (A [r, K], B [N, r]) in simulated BF16."""
    n, k = residual.shape
    if rank <= 0:
        return torch.zeros((0, k), dtype=torch.float32), torch.zeros((n, 0), dtype=torch.float32)
    rw = residual * col_s[None, :]
    ov = min(rank + 8, n, k)
    gen = torch.Generator(device="cpu").manual_seed(20261202)
    q = torch.randn((k, ov), dtype=torch.float32, generator=gen)
    y = rw @ q
    q_orth, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(power_iters):
        z, _ = torch.linalg.qr(rw.t() @ q_orth, mode="reduced")
        q_orth, _ = torch.linalg.qr(rw @ z, mode="reduced")
    small = q_orth.t() @ rw  # [ov, K]
    u_s, svals, vh = torch.linalg.svd(small, full_matrices=False)
    u = q_orth @ u_s[:, :rank]
    s_top = svals[:rank]
    v_top = vh[:rank, :]
    b = (u * s_top[None, :]).to(torch.bfloat16).to(torch.float32)
    a = (v_top / col_s[None, :]).to(torch.bfloat16).to(torch.float32)
    return a, b


def atomic_save_safetensors(path: Path, tensors: Dict[str, torch.Tensor]) -> None:
    tmp = path.with_suffix(".safetensors.tmp")
    st.save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp))
    os.replace(tmp, path)


def load_imatrix(path: Optional[Path]) -> Dict[str, torch.Tensor]:
    if path is None or not path.exists():
        return {}
    raw = path.read_bytes()
    if len(raw) < 8:
        return {}
    at = 4  # skip 4-byte IMATRIX_MAGIC
    (count,) = struct.unpack_from("<I", raw, at)
    at += 4
    out: Dict[str, torch.Tensor] = {}
    for _ in range(count):
        (kl,) = struct.unpack_from("<I", raw, at)
        at += 4
        name = raw[at : at + kl].decode("utf-8")
        at += kl
        (vl,) = struct.unpack_from("<I", raw, at)
        at += 4
        vals = np.frombuffer(raw, dtype="<f4", count=vl, offset=at).copy()
        at += vl * 4
        out[name] = torch.from_numpy(vals)
    return out


class OriginalReader:
    """Lazy reader for original BF16 safetensors shards mapped from GGUF tensor names."""

    def __init__(self, bf16_dir: Path, family: str):
        self.bf16_dir = bf16_dir
        self.family = family
        self.handles: List[object] = []
        self.key_to_shard: Dict[str, int] = {}
        index = bf16_dir / "model.safetensors.index.json"
        if index.exists():
            meta = json.loads(index.read_text(encoding="utf-8"))
            shard_names = sorted(set(meta["weight_map"].values()))
        else:
            shard_names = ["model.safetensors"]
        for idx, sname in enumerate(shard_names):
            h = safetensors.safe_open(str(bf16_dir / sname), framework="pt", device="cpu")
            self.handles.append(h)
            for k in h.keys():
                self.key_to_shard[k] = idx

    def _candidates(self, gguf_name: str) -> List[str]:
        if gguf_name.startswith("model.visual."):
            return [gguf_name]
        if self.family == "gocr":
            lm = "model.language_model"
            if gguf_name == "token_embd.weight":
                return [f"{lm}.embed_tokens.weight"]
            if gguf_name == "output.weight":
                return ["lm_head.weight"]
            if gguf_name == "output_norm.weight":
                return [f"{lm}.norm.weight"]
            if gguf_name.startswith("blk."):
                parts = gguf_name.split(".")
                if len(parts) == 3 and parts[2] == "weight":
                    return []
                layer = parts[1]
                role = parts[2]
                mapping = {
                    "attn_q": "self_attn.q_proj",
                    "attn_k": "self_attn.k_proj",
                    "attn_v": "self_attn.v_proj",
                    "attn_output": "self_attn.o_proj",
                    "ffn_gate_up": "mlp.gate_up_proj",
                    "ffn_down": "mlp.down_proj",
                }
                if role in mapping:
                    return [f"{lm}.layers.{layer}.{mapping[role]}.weight"]
            return []
        else:
            if gguf_name == "token_embd.weight":
                return ["model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "lm_head.weight"]
            if gguf_name == "output.weight":
                return ["lm_head.weight", "model.language_model.embed_tokens.weight", "model.embed_tokens.weight"]
            if gguf_name.startswith("blk."):
                parts = gguf_name.split(".")
                layer = parts[1]
                role = parts[2]
                mapping = {
                    "attn_q": "self_attn.q_proj",
                    "attn_k": "self_attn.k_proj",
                    "attn_v": "self_attn.v_proj",
                    "attn_output": "self_attn.o_proj",
                    "ffn_gate": "mlp.gate_proj",
                    "ffn_up": "mlp.up_proj",
                    "ffn_down": "mlp.down_proj",
                    "attn_qkv": "linear_attn.in_proj_qkv",
                    "attn_gate": "linear_attn.in_proj_z",
                    "ssm_out": "linear_attn.out_proj",
                }
                if role in mapping:
                    p = mapping[role]
                    return [f"model.language_model.layers.{layer}.{p}.weight", f"model.layers.{layer}.{p}.weight"]
            return []

    def get(self, gguf_name: str) -> torch.Tensor:
        for cand in self._candidates(gguf_name):
            sid = self.key_to_shard.get(cand)
            if sid is not None:
                t = self.handles[sid].get_tensor(cand)
                if t.ndim > 2:
                    t = t.reshape(t.shape[0], -1)
                return t.to(torch.float32)
        raise KeyError(f"BF16 original tensor not found for {gguf_name} (tried {self._candidates(gguf_name)})")

    def gather_head_rows(self, gguf_name: str, row_ids: np.ndarray) -> torch.Tensor:
        for cand in self._candidates(gguf_name):
            sid = self.key_to_shard.get(cand)
            if sid is not None:
                if len(row_ids) > 4096:
                    full = self.handles[sid].get_tensor(cand)
                    rows = full[torch.as_tensor(row_ids, dtype=torch.long)].to(torch.float32)
                    del full
                    return rows
                slice_t = self.handles[sid].get_slice(cand)
                return slice_t[row_ids.tolist()].to(torch.float32)
        raise KeyError(f"BF16 head tensor not found for {gguf_name}")


def find_sidecar_path(model_dir: Path) -> Path:
    active = json.loads((model_dir / "active.json").read_text(encoding="utf-8"))
    sc = active.get("pyramid", {}).get("sidecar")
    if sc and (model_dir / sc).exists():
        return model_dir / sc
    cands = sorted(model_dir.glob("*-sidecar-bf16.safetensors"))
    if not cands:
        raise FileNotFoundError(f"No *-sidecar-bf16.safetensors in {model_dir}")
    return cands[0]


def sidecar_base_names(sidecar: Dict[str, torch.Tensor]) -> List[str]:
    return sorted([k[:-len(".bonsai.blocks")] for k in sidecar if k.endswith(".bonsai.blocks")])


def stage0_optimize(
    model_dir: Path,
    sidecar_path: Path,
    orig: OriginalReader,
    imatrix: Dict[str, torch.Tensor],
    rounds: int = 3,
) -> Dict[str, float]:
    t0 = time.time()
    sc = st.load_file(str(sidecar_path))
    bases = sidecar_base_names(sc)
    errs_before: List[float] = []
    errs_after: List[float] = []
    pure_ternary_errs: List[float] = []

    for idx, name in enumerate(bases):
        w = orig.get(name)
        n, k = w.shape
        sign_vec = unpack_sign_vec(sc[f"{name}.bonsai.sign"])
        has_rescue = f"{name}.bonsai.rescue_a" in sc
        rank = sc[f"{name}.bonsai.rescue_a"].shape[0] if has_rescue else 0

        im = imatrix.get(name)
        if im is not None and im.numel() == k:
            col_s = torch.sqrt(torch.clamp(im, min=0.0) + 1e-8)
        else:
            col_s = torch.ones(k, dtype=torch.float32)
        w_norm = float(torch.linalg.norm(w * col_s[None, :]).item()) + 1e-12

        # Baseline from pyramid::build Stage-0
        q_rot0, _, _ = decode_q2_0_g128_blocks(sc[f"{name}.bonsai.blocks"], k)
        w_tern0 = inv_fwht_128_signed(q_rot0, sign_vec)
        if rank > 0:
            a0 = sc[f"{name}.bonsai.rescue_a"].to(torch.float32)
            b0 = sc[f"{name}.bonsai.rescue_b"].to(torch.float32)
            w_hat0 = w_tern0 + b0 @ a0
        else:
            a0 = b0 = None
            w_hat0 = w_tern0
        err0 = float(torch.linalg.norm((w - w_hat0) * col_s[None, :]).item()) / w_norm
        errs_before.append(err0)

        # Measure pure ternary rel_err without rescue for audit contrast
        _, q_pure, _ = encode_q2_0_g128_exact(fwht_128_signed(w, sign_vec))
        pure_err = float(torch.linalg.norm((w - inv_fwht_128_signed(q_pure, sign_vec)) * col_s[None, :]).item()) / w_norm
        pure_ternary_errs.append(pure_err)

        best_err = err0
        best_blocks = sc[f"{name}.bonsai.blocks"]
        best_a = sc.get(f"{name}.bonsai.rescue_a")
        best_b = sc.get(f"{name}.bonsai.rescue_b")

        w_tern_cur = torch.zeros_like(w)
        a_cur = torch.zeros((rank, k), dtype=torch.float32) if rank > 0 else None
        b_cur = torch.zeros((n, rank), dtype=torch.float32) if rank > 0 else None
        for r_round in range(rounds):
            if rank > 0:
                target_for_lr = w if r_round == 0 else (w - w_tern_cur)
                a_cur, b_cur = randomized_weighted_svd(target_for_lr, col_s, rank)
                w_res = w - b_cur @ a_cur
            else:
                w_res = w
            blocks_r, q_rot_r, _ = encode_q2_0_g128_exact(fwht_128_signed(w_res, sign_vec))
            w_tern_cur = inv_fwht_128_signed(q_rot_r, sign_vec)
            w_hat = w_tern_cur + (b_cur @ a_cur if rank > 0 else 0.0)
            if not torch.isfinite(w_hat).all():
                raise ValueError(f"Non-finite Stage-0 weight for {name}")
            err = float(torch.linalg.norm((w - w_hat) * col_s[None, :]).item()) / w_norm
            if err < best_err:
                best_err = err
                best_blocks = blocks_r
                if rank > 0:
                    best_a = a_cur.to(torch.bfloat16)
                    best_b = b_cur.to(torch.bfloat16)

        errs_after.append(best_err)
        sc[f"{name}.bonsai.blocks"] = best_blocks
        if rank > 0 and best_a is not None and best_b is not None:
            sc[f"{name}.bonsai.rescue_a"] = best_a
            sc[f"{name}.bonsai.rescue_b"] = best_b
        if (idx + 1) % 30 == 0 or idx + 1 == len(bases):
            print(f"  [Stage 0] {idx+1}/{len(bases)} mean_pure_rel={np.mean(pure_ternary_errs):.4f} mean_init={np.mean(errs_before):.4f} mean_best={np.mean(errs_after):.4f}")

    atomic_save_safetensors(sidecar_path, sc)
    elapsed = time.time() - t0
    metrics = {
        "tensors": len(bases),
        "mean_pure_ternary_rel_err": float(np.mean(pure_ternary_errs)),
        "mean_initial_rel_err": float(np.mean(errs_before)),
        "mean_stage0_rel_err": float(np.mean(errs_after)),
        "max_stage0_rel_err": float(np.max(errs_after)),
        "all_finite": True,
        "seconds": round(elapsed, 2),
    }
    print(f"[Stage 0 done] {metrics}")
    return metrics


@torch.no_grad()
def stage1_activation_refine(
    sidecar_path: Path,
    orig: OriginalReader,
    inputs_path: Path,
) -> Dict[str, float]:
    t0 = time.time()
    sc = st.load_file(str(sidecar_path))
    inp = st.load_file(str(inputs_path))
    bases = sidecar_base_names(sc)
    refined = 0
    rel_before_all: List[float] = []
    rel_after_all: List[float] = []

    for name in bases:
        in_key = f"{name}.in"
        if in_key not in inp:
            continue
        x = inp[in_key].to(torch.float32)  # [R, K]
        if x.shape[0] < 4:
            continue
        w = orig.get(name)
        n, k = w.shape
        sign_vec = unpack_sign_vec(sc[f"{name}.bonsai.sign"])
        has_rescue = f"{name}.bonsai.rescue_a" in sc
        rank = sc[f"{name}.bonsai.rescue_a"].shape[0] if has_rescue else 0

        y_ref = x @ w.t()  # [R, N]
        y_ref_norm = float(torch.linalg.norm(y_ref).item()) + 1e-12

        q_rot, scales, codes = decode_q2_0_g128_blocks(sc[f"{name}.bonsai.blocks"], k)
        x_rot = fwht_128_signed(x, sign_vec)
        y_tern = x_rot @ q_rot.t()
        if rank > 0:
            a = sc[f"{name}.bonsai.rescue_a"].to(torch.float32)
            b = sc[f"{name}.bonsai.rescue_b"].to(torch.float32)
            y_res = (x @ a.t()) @ b.t()
        else:
            a = b = None
            y_res = torch.zeros_like(y_tern)
        mse_before = float(F.mse_loss(y_tern + y_res, y_ref).item())
        rel_before_all.append(float(torch.linalg.norm((y_tern + y_res) - y_ref).item()) / y_ref_norm)

        nb = k // BLOCK_ELEMS
        s_cur = scales.clone()
        err = y_ref - y_res - y_tern
        # Coordinate sweep optimizing per-block lossless FP16 scales in rotated activation space
        for _ in range(2):
            for g in range(nb):
                xg = x_rot[:, g * BLOCK_ELEMS : (g + 1) * BLOCK_ELEMS]  # [R, 128]
                cg = codes[:, g, :]  # [N, 128]
                pg = xg @ cg.t()  # [R, N]
                denom = (pg * pg).sum(dim=0) + 1e-8  # [N]
                delta = (err * pg).sum(dim=0) / denom
                s_old = s_cur[:, g]
                s_new = torch.where(s_old > 0.0, torch.clamp(s_old + delta, 0.25 * s_old, 4.0 * s_old), s_old)
                s_new_q = s_new.to(torch.float16).to(torch.float32)
                actual_delta = s_new_q - s_old
                err = err - pg * actual_delta[None, :]
                s_cur[:, g] = s_new_q

        q_rot_new = (codes * s_cur[:, :, None]).reshape(n, k)
        y_tern_new = x_rot @ q_rot_new.t()

        b_new = b
        if rank > 0 and a is not None and b is not None:
            z = x @ a.t()  # [R, r]
            gram = z.t() @ z + 1e-4 * torch.eye(rank, dtype=torch.float32)
            rhs = z.t() @ (y_ref - y_tern_new)  # [r, N]
            b_sol = torch.linalg.solve(gram, rhs).t().to(torch.bfloat16).to(torch.float32)
            if torch.isfinite(b_sol).all():
                y_res_new = z @ b_sol.t()
                mse_try = float(F.mse_loss(y_tern_new + y_res_new, y_ref).item())
                if mse_try <= mse_before:
                    b_new = b_sol
                    y_res = y_res_new
        mse_after = float(F.mse_loss(y_tern_new + (z @ b_new.t() if rank > 0 else 0.0), y_ref).item())
        y_after = y_tern_new + (x @ a.t() @ b_new.t() if rank > 0 else 0.0)
        rel_after = float(torch.linalg.norm(y_after - y_ref).item()) / y_ref_norm

        if mse_after < mse_before and torch.isfinite(s_cur).all():
            sc[f"{name}.bonsai.blocks"] = pack_q2_0_g128_blocks(s_cur, codes)
            if rank > 0 and b_new is not None:
                sc[f"{name}.bonsai.rescue_b"] = b_new.to(torch.bfloat16)
            rel_after_all.append(rel_after)
            refined += 1
        else:
            rel_after_all.append(rel_before_all[-1])

    atomic_save_safetensors(sidecar_path, sc)
    metrics = {
        "captured_tensors": len(rel_before_all),
        "refined_tensors": refined,
        "mean_act_rel_before": float(np.mean(rel_before_all)) if rel_before_all else 0.0,
        "mean_act_rel_after": float(np.mean(rel_after_all)) if rel_after_all else 0.0,
        "seconds": round(time.time() - t0, 2),
    }
    print(f"[Stage 1 done] {metrics}")
    return metrics


def rms_norm(x: torch.Tensor, w_eff: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w_eff[None, :]


def run_cmd(cmd: List[str], cwd: Path) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def trace_student_boundaries(
    calib_exe: Path,
    model_key: str,
    model_dir: Path,
    source_path: Path,
    out_st: Path,
    boundaries: List[int],
    extra_flags: List[str],
    cwd: Path,
) -> None:
    sub = "zoro-boundary" if model_key in ("zoro-1", "zoro") else "gocr-boundary"
    bstr = ",".join(str(b) for b in boundaries)
    cmd = [str(calib_exe), sub, str(model_dir), str(source_path), str(out_st), "--boundaries", bstr] + extra_flags
    run_cmd(cmd, cwd)


def gocr_script_weights(pred_target_ids: np.ndarray, tok_file: Path) -> Optional[torch.Tensor]:
    """Optional script-cluster balance multiplier for 12-language GravityOCR."""
    try:
        from tokenizers import Tokenizer
    except Exception:
        return None
    tok = Tokenizer.from_file(str(tok_file))

    def bucket(tid: int) -> str:
        s = tok.decode([int(tid)], skip_special_tokens=False)
        for ch in s:
            o = ord(ch)
            if 0xAC00 <= o <= 0xD7A3 or 0x3130 <= o <= 0x318F:
                return "hangul"
            if 0x3040 <= o <= 0x30FF:
                return "kana"
            if 0x4E00 <= o <= 0x9FFF:
                return "cjk"
            if 0x0600 <= o <= 0x06FF:
                return "arabic"
            if 0x0400 <= o <= 0x04FF:
                return "cyrillic"
            if 0x00C0 <= o <= 0x024F:
                return "latin_ext"
        return "ascii"

    buckets = [bucket(t) for t in pred_target_ids]
    counts = collections.Counter(buckets)
    w = np.array([1.0 / max(counts[b], 1) for b in buckets], dtype=np.float32)
    w = w / (w.mean() + 1e-8)
    return torch.from_numpy(np.clip(w, 0.25, 4.0))


def train_one_highway(
    b: int,
    x_stu: torch.Tensor,
    x_ref: torch.Tensor,
    weights: torch.Tensor,
    bn: int,
    steps: int,
    lr: float,
    is_final: bool,
    final_teacher: Optional[torch.Tensor] = None,
    output_norm_eff: Optional[torch.Tensor] = None,
    rms_eps: float = 1e-6,
    pred_mask: Optional[torch.Tensor] = None,
    top32_ids: Optional[torch.Tensor] = None,
    top32_vals: Optional[torch.Tensor] = None,
    embed_unique: Optional[torch.Tensor] = None,
    top32_local_idx: Optional[torch.Tensor] = None,
    ptr_rows: Optional[torch.Tensor] = None,
    ptr_tea_logits: Optional[torch.Tensor] = None,
    ptr_mask: Optional[torch.Tensor] = None,
    jev_params: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = None,
    teacher_top1_prob: Optional[torch.Tensor] = None,
    pred_weights: Optional[torch.Tensor] = None,
    q8_damp_lambda: float = 0.0,
    ipo_phase: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    d = x_stu.shape[1]
    w_norm = weights / (weights.mean() + 1e-8)
    _ = q8_damp_lambda  # Deprecated on BF16 highways (Q8_0 oscillation damping applies only to Q8_0 exports).
    with torch.no_grad():
        zero_mse = float(((x_stu - x_ref).pow(2).mean(dim=-1) * w_norm).mean().item())
        zero_cos = float((1.0 - F.cosine_similarity(x_stu, x_ref, dim=-1)).mean().item())

    torch.manual_seed(1000 + b)
    down = torch.nn.Parameter(torch.randn((bn, d), dtype=torch.float32) * (0.02 / math.sqrt(d)))
    up = torch.nn.Parameter(torch.zeros((d, bn), dtype=torch.float32))
    opt = torch.optim.AdamW([down, up], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n_rows = x_stu.shape[0]
    batch_rows = min(2048, n_rows)
    kl_t = 1.5
    final_loss_val = zero_mse

    ipo_buckets: List[torch.Tensor] = []
    if ipo_phase > 0 and n_rows > batch_rows and not is_final:
        n_chunks = max(4, min(64, (n_rows + batch_rows - 1) // max(1, batch_rows // 2)))
        chunk_edges = np.linspace(0, n_rows, n_chunks + 1, dtype=int)
        chunk_weights = [float(w_norm[chunk_edges[i] : chunk_edges[i + 1]].sum().item()) for i in range(n_chunks)]
        parts = solve_ipo_3phase(chunk_weights, num_parts=max(2, min(8, n_chunks)))
        for p_idx in parts:
            sel = torch.cat([torch.arange(chunk_edges[ci], chunk_edges[ci + 1], dtype=torch.long) for ci in p_idx])
            if sel.numel() > 0:
                ipo_buckets.append(sel)

    pred_indices = torch.nonzero(pred_mask > 0, as_tuple=False).squeeze(-1) if pred_mask is not None else torch.arange(n_rows)
    kl_before = None
    if is_final and output_norm_eff is not None and top32_local_idx is not None and top32_vals is not None and embed_unique is not None:
        with torch.no_grad():
            p_total = pred_indices.numel()
            eval_sub = torch.arange(min(256, p_total))
            h_eval0 = rms_norm(x_stu[pred_indices[eval_sub]], output_norm_eff, rms_eps)
            e_eval0 = embed_unique[top32_local_idx[eval_sub]]
            lg0 = torch.einsum("bd,bkd->bk", h_eval0, e_eval0)
            kl_before = float(F.kl_div(
                F.log_softmax(lg0 / kl_t, dim=-1),
                F.softmax(top32_vals[eval_sub] / kl_t, dim=-1),
                reduction="batchmean",
            ).item() * (kl_t * kl_t))

    for step in range(steps):
        opt.zero_grad()
        if ipo_buckets and not is_final:
            bkt = ipo_buckets[step % len(ipo_buckets)]
            idx = bkt[:batch_rows] if bkt.numel() > batch_rows else bkt
            xs, xr, ws = x_stu[idx], x_ref[idx], w_norm[idx]
        elif n_rows > batch_rows and not is_final:
            idx = torch.randperm(n_rows)[:batch_rows]
            xs, xr, ws = x_stu[idx], x_ref[idx], w_norm[idx]
        else:
            xs, xr, ws = x_stu, x_ref, w_norm

        h_pred = xs + (F.silu(xs @ down.t()) @ up.t())
        mse = ((h_pred - xr).pow(2).mean(dim=-1) * ws).mean()
        hub = (F.smooth_l1_loss(h_pred, xr, reduction="none", beta=0.5).mean(dim=-1) * ws).mean()
        cos_l = ((1.0 - F.cosine_similarity(h_pred, xr, dim=-1)) * ws).mean()
        loss = mse + 0.5 * hub + 0.25 * cos_l

        if is_final and output_norm_eff is not None and final_teacher is not None:
            h_normed = rms_norm(h_pred, output_norm_eff, rms_eps)
            loss = loss + 0.6 * ((h_normed - final_teacher).pow(2).mean(dim=-1) * ws).mean()

            if top32_local_idx is not None and top32_vals is not None and embed_unique is not None:
                p_total = pred_indices.numel()
                sub = torch.randperm(p_total)[: min(256, p_total)] if p_total > 256 else torch.arange(p_total)
                row_sel = pred_indices[sub]
                h_sub = h_normed[row_sel]
                e_sub = embed_unique[top32_local_idx[sub]]  # [sub, 32, d]
                stu_top32 = torch.einsum("bd,bkd->bk", h_sub, e_sub)
                tea_top32 = top32_vals[sub]
                pw = pred_weights[sub] if pred_weights is not None else torch.ones(sub.shape[0], dtype=torch.float32)
                pw = pw / (pw.mean() + 1e-8)

                kl_per = F.kl_div(
                    F.log_softmax(stu_top32 / kl_t, dim=-1),
                    F.softmax(tea_top32 / kl_t, dim=-1),
                    reduction="none",
                ).sum(dim=-1) * (kl_t * kl_t)
                loss = loss + 0.35 * (kl_per * pw).mean()
                loss = loss + 0.03 * F.mse_loss(stu_top32, tea_top32)

                if teacher_top1_prob is not None:
                    p_max_stu = F.softmax(stu_top32, dim=-1).max(dim=-1).values
                    loss = loss + 0.5 * F.smooth_l1_loss(p_max_stu, teacher_top1_prob[sub], beta=0.05)

            if jev_params is not None and ptr_rows is not None and ptr_mask is not None and ptr_tea_logits is not None:
                wq, bq, wk, bk, scale = jev_params
                q_h = h_normed[ptr_rows[:, 0]]  # [P, d]
                o_idx = torch.clamp(ptr_rows[:, 1:], min=0)
                o_h = h_normed[o_idx]  # [P, max_O, d]
                q_proj = q_h @ wq.t() + bq  # [P, 256]
                k_proj = o_h @ wk.t() + bk  # [P, max_O, 256]
                stu_lg = torch.einsum("pd,pod->po", q_proj, k_proj) * scale
                stu_masked = stu_lg.masked_fill(~ptr_mask, -1e4)
                tea_masked = ptr_tea_logits.masked_fill(~ptr_mask, -1e4)
                loss_jev_kl = F.kl_div(
                    F.log_softmax(stu_masked, dim=-1),
                    F.softmax(tea_masked, dim=-1),
                    reduction="batchmean",
                )
                valid_f = ptr_mask.to(torch.float32)
                loss_jev_mse = (((stu_lg - ptr_tea_logits) * valid_f).pow(2).sum() / valid_f.sum().clamp_min(1.0))
                loss = loss + 0.8 * loss_jev_kl + 0.25 * loss_jev_mse

        loss.backward()
        torch.nn.utils.clip_grad_norm_([down, up], 1.0)
        opt.step()
        sched.step()
        final_loss_val = float(loss.item())

    with torch.no_grad():
        down_bf16 = down.detach().to(torch.bfloat16)
        up_bf16 = up.detach().to(torch.bfloat16)
        h_eval = x_stu + (F.silu(x_stu @ down_bf16.float().t()) @ up_bf16.float().t())
        mse_after = float(((h_eval - x_ref).pow(2).mean(dim=-1) * w_norm).mean().item())
        cos_after = float((1.0 - F.cosine_similarity(h_eval, x_ref, dim=-1)).mean().item())
        kl_after = None
        if kl_before is not None and output_norm_eff is not None and top32_local_idx is not None and top32_vals is not None and embed_unique is not None:
            p_total = pred_indices.numel()
            eval_sub = torch.arange(min(256, p_total))
            h_eval1 = rms_norm(h_eval[pred_indices[eval_sub]], output_norm_eff, rms_eps)
            e_eval1 = embed_unique[top32_local_idx[eval_sub]]
            lg1 = torch.einsum("bd,bkd->bk", h_eval1, e_eval1)
            kl_after = float(F.kl_div(
                F.log_softmax(lg1 / kl_t, dim=-1),
                F.softmax(top32_vals[eval_sub] / kl_t, dim=-1),
                reduction="batchmean",
            ).item() * (kl_t * kl_t))

    if mse_after >= zero_mse or not (torch.isfinite(down_bf16).all() and torch.isfinite(up_bf16).all()):
        print(f"  [Stage 2 blk.{b}] keeping zeros (mse {zero_mse:.5f} -> {mse_after:.5f})")
        return torch.zeros((bn, d), dtype=torch.bfloat16), torch.zeros((d, bn), dtype=torch.bfloat16), {
            "layer": b,
            "mse_before": zero_mse,
            "mse_after": zero_mse,
            "cos_dist_before": zero_cos,
            "cos_dist_after": zero_cos,
            "kept": False,
        }

    stats = {
        "layer": b,
        "mse_before": round(zero_mse, 6),
        "mse_after": round(mse_after, 6),
        "cos_dist_before": round(zero_cos, 6),
        "cos_dist_after": round(cos_after, 6),
        "last_loss": round(final_loss_val, 6),
        "kept": True,
    }
    if kl_before is not None and kl_after is not None:
        stats["kl_before"] = round(kl_before, 6)
        stats["kl_after"] = round(kl_after, 6)
        print(f"  [Stage 2 blk.{b}] mse {zero_mse:.5f} -> {mse_after:.5f} | 1-cos {zero_cos:.5f} -> {cos_after:.5f} | top32_kl {kl_before:.5f} -> {kl_after:.5f}")
    else:
        print(f"  [Stage 2 blk.{b}] mse {zero_mse:.5f} -> {mse_after:.5f} | 1-cos {zero_cos:.5f} -> {cos_after:.5f}")
    return down_bf16, up_bf16, stats


def stage2_highways(
    model_key: str,
    model_dir: Path,
    sidecar_path: Path,
    orig: OriginalReader,
    calib_exe: Path,
    calib_source: Path,
    teacher_st: Path,
    work_dir: Path,
    boundaries: List[int],
    steps: int,
    lr: float,
    extra_flags: List[str],
    cwd: Path,
    balanced_langs: bool = False,
    q8_damp_lambda: float = 0.0,
    ipo_phase: int = 0,
) -> Dict[str, object]:
    t0 = time.time()
    tea = st.load_file(str(teacher_st))
    sc = st.load_file(str(sidecar_path))
    weights_flat = tea["tok_weight"].to(torch.float32)
    final_teacher = tea["final_hidden"].to(torch.float32)
    output_norm_eff = tea["output_norm_eff"].to(torch.float32)
    rms_eps = float(tea["rms_eps"].reshape(-1)[0].item())

    is_pred = tea["is_pred"] if "is_pred" in tea else None
    top32_ids_np = tea["top32_ids"].to(torch.int64).cpu().numpy() if "top32_ids" in tea else None
    top32_vals = tea["top32_vals"].to(torch.float32) if "top32_vals" in tea else None
    teacher_top1_prob = tea["teacher_top1_prob"].to(torch.float32) if "teacher_top1_prob" in tea else None

    embed_unique = None
    top32_local_idx = None
    if top32_ids_np is not None:
        uniq, inv = np.unique(top32_ids_np.reshape(-1), return_inverse=True)
        head_name = MODEL_DEFAULTS[model_key]["head_weight"]
        embed_unique = orig.gather_head_rows(head_name, uniq)
        top32_local_idx = torch.from_numpy(inv.reshape(top32_ids_np.shape)).to(torch.long)
        print(f"[Stage 2] gathered {len(uniq)} unique head rows from bf16 for exact top-32 KL")

    pred_weights = None
    if balanced_langs and "target_ids" in tea:
        target_np = tea["target_ids"].to(torch.int64).cpu().numpy()
        if is_pred is not None:
            target_np = target_np[is_pred.cpu().numpy() > 0]
        pred_weights = gocr_script_weights(target_np, model_dir / "tokenizer.json")
        if pred_weights is not None:
            print("[Stage 2] enabled balanced 12-language script weighting")

    ptr_rows = None
    ptr_tea_logits = None
    ptr_mask = None
    jev_params = None
    jev_path = model_dir / "jev_head.safetensors"
    if "ptr_rows" in tea and jev_path.exists():
        ptr_rows = tea["ptr_rows"].to(torch.long)
        ptr_mask = ptr_rows[:, 1:] >= 0
        jev_st = st.load_file(str(jev_path))
        wq = jev_st["q.weight"].to(torch.float32)
        bq = jev_st["q.bias"].to(torch.float32)
        wk = jev_st["k.weight"].to(torch.float32)
        bk = jev_st["k.bias"].to(torch.float32)
        scale = 1.0 / 32.0
        jev_params = (wq, bq, wk, bk, scale)
        with torch.no_grad():
            qt = final_teacher[ptr_rows[:, 0]]
            ot = final_teacher[torch.clamp(ptr_rows[:, 1:], min=0)]
            ptr_tea_logits = torch.einsum("pd,pod->po", qt @ wq.t() + bq, ot @ wk.t() + bk) * scale
        print(f"[Stage 2] enabled JevHead logit supervision on {ptr_rows.shape[0]} pointer prompts")

    # Ensure zero-init highways before progressive training
    for b in boundaries:
        dk = f"blk.{b}.bonsai_highway.down"
        uk = f"blk.{b}.bonsai_highway.up"
        if dk in sc and uk in sc:
            sc[dk] = torch.zeros_like(sc[dk], dtype=torch.bfloat16)
            sc[uk] = torch.zeros_like(sc[uk], dtype=torch.bfloat16)
    atomic_save_safetensors(sidecar_path, sc)

    layer_stats = []
    for idx, b in enumerate(boundaries):
        dk = f"blk.{b}.bonsai_highway.down"
        uk = f"blk.{b}.bonsai_highway.up"
        if dk not in sc or uk not in sc:
            raise KeyError(f"{dk} / {uk} missing from {sidecar_path}")
        bn = sc[dk].shape[0]
        stu_st = work_dir / f"{model_key}_student_b{b}.safetensors"
        trace_student_boundaries(calib_exe, model_key, model_dir, calib_source, stu_st, boundaries, extra_flags, cwd)
        stu = st.load_file(str(stu_st))
        x_stu = stu[f"blk.{b}.out"].to(torch.float32)
        x_ref = tea[f"blk.{b}.out"].to(torch.float32)

        is_final = idx == len(boundaries) - 1
        d_new, u_new, st_b = train_one_highway(
            b=b,
            x_stu=x_stu,
            x_ref=x_ref,
            weights=weights_flat,
            bn=bn,
            steps=steps + (100 if is_final else 0),
            lr=lr,
            is_final=is_final,
            final_teacher=final_teacher if is_final else None,
            output_norm_eff=output_norm_eff if is_final else None,
            rms_eps=rms_eps,
            pred_mask=is_pred if is_final else None,
            top32_ids=None,
            top32_vals=top32_vals if is_final else None,
            embed_unique=embed_unique if is_final else None,
            top32_local_idx=top32_local_idx if is_final else None,
            ptr_rows=ptr_rows if is_final else None,
            ptr_tea_logits=ptr_tea_logits if is_final else None,
            ptr_mask=ptr_mask if is_final else None,
            jev_params=jev_params if is_final else None,
            teacher_top1_prob=teacher_top1_prob if is_final else None,
            pred_weights=pred_weights if is_final else None,
            q8_damp_lambda=q8_damp_lambda,
            ipo_phase=ipo_phase,
        )
        sc[dk] = d_new
        sc[uk] = u_new
        atomic_save_safetensors(sidecar_path, sc)
        layer_stats.append(st_b)
        stu_st.unlink(missing_ok=True)

    return {"highways": layer_stats, "seconds": round(time.time() - t0, 2)}


def stage3_qad_jev_head(
    model_dir: Path,
    q8_ptr_st: Path,
    bonsai_ptr_st: Path,
    out_path: Path,
    steps: int = 400,
    lr: float = 2e-4,
    use_vha: bool = False,
    q8_damp_lambda: float = 0.0,
) -> Dict[str, float]:
    """Joint Q8+Bonsai QAD fine-tuning of JevHead preserving both q8 and bonsai 46/46 gate decisions."""
    q8 = st.load_file(str(q8_ptr_st))
    bo = st.load_file(str(bonsai_ptr_st))
    base_st = st.load_file(str(model_dir / "jev_head.safetensors"))

    wq0 = base_st["q.weight"].to(torch.float32)
    bq0 = base_st["q.bias"].to(torch.float32)
    wk0 = base_st["k.weight"].to(torch.float32)
    bk0 = base_st["k.bias"].to(torch.float32)
    scale = 1.0 / 32.0

    q_q8, o_q8 = q8["query"].to(torch.float32), q8["options"].to(torch.float32)
    q_bo, o_bo = bo["query"].to(torch.float32), bo["options"].to(torch.float32)
    mask = q8["opt_mask"].to(torch.bool)
    tea_logits = q8["jev_logits"].to(torch.float32)
    tea_masked = tea_logits.masked_fill(~mask, -1e4)
    tea_probs = F.softmax(tea_masked, dim=-1)
    tea_arg = tea_probs.argmax(dim=-1)

    wq = torch.nn.Parameter(wq0.clone())
    bq = torch.nn.Parameter(bq0.clone())
    wk = torch.nn.Parameter(wk0.clone())
    bk = torch.nn.Parameter(bk0.clone())
    vha_q = Jev8x32VhaAdapter() if use_vha else None
    vha_k = Jev8x32VhaAdapter() if use_vha else None
    opt_params = [wq, bq, wk, bk]
    if vha_q is not None and vha_k is not None:
        opt_params = opt_params + list(vha_q.parameters()) + list(vha_k.parameters())
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    def eval_logits(q_in: torch.Tensor, o_in: torch.Tensor) -> torch.Tensor:
        qp = q_in @ wq.t() + bq
        if vha_q is not None:
            qp = vha_q(qp)
        kp = o_in @ wk.t() + bk
        if vha_k is not None:
            kp = vha_k(kp)
        return torch.einsum("pd,pod->po", qp, kp) * scale

    _ = q8_damp_lambda  # JevHead is exported in F32 (Q8_0 oscillation damping applies only to Q8_0 exports).
    for _ in range(steps):
        opt.zero_grad()
        lg_bo_raw = eval_logits(q_bo, o_bo)
        lg_q8_raw = eval_logits(q_q8, o_q8)
        lg_bo = lg_bo_raw.masked_fill(~mask, -1e4)
        lg_q8 = lg_q8_raw.masked_fill(~mask, -1e4)
        kl_bo = F.kl_div(F.log_softmax(lg_bo, dim=-1), tea_probs, reduction="batchmean")
        kl_q8 = F.kl_div(F.log_softmax(lg_q8, dim=-1), tea_probs, reduction="batchmean")
        mse_bo = (((lg_bo_raw - tea_logits) * mask.float()).pow(2).sum() / mask.float().sum())
        mse_q8 = (((lg_q8_raw - tea_logits) * mask.float()).pow(2).sum() / mask.float().sum())
        wq_eff, _ = vha_q.effective_weight_bias(wq, None) if vha_q is not None else (wq, None)
        wk_eff, _ = vha_k.effective_weight_bias(wk, None) if vha_k is not None else (wk, None)
        reg = 1e-3 * (F.mse_loss(wq_eff, wq0) + F.mse_loss(wk_eff, wk0))
        loss = kl_bo + 0.6 * kl_q8 + 0.1 * mse_bo + 0.05 * mse_q8 + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        opt.step()
        if vha_q is not None and vha_k is not None:
            vha_q.clip_spectrum_()
            vha_k.clip_spectrum_()
        sched.step()

    with torch.no_grad():
        p_bo = F.softmax(eval_logits(q_bo, o_bo).masked_fill(~mask, -1e4), dim=-1)
        p_q8 = F.softmax(eval_logits(q_q8, o_q8).masked_fill(~mask, -1e4), dim=-1)
        bo_top1 = int((p_bo.argmax(dim=-1) == tea_arg).sum().item())
        q8_top1 = int((p_q8.argmax(dim=-1) == tea_arg).sum().item())
        tea_gate = tea_probs.max(dim=-1).values >= 0.95
        bo_gate_same = int(((p_bo.max(dim=-1).values >= 0.95) == tea_gate).sum().item())
        q8_gate_same = int(((p_q8.max(dim=-1).values >= 0.95) == tea_gate).sum().item())
        bo_max_dp = float((p_bo - tea_probs).abs().max().item())
        q8_max_dp = float((p_q8 - tea_probs).abs().max().item())
        total = int(tea_arg.numel())

    wq_out, bq_out = wq.detach(), bq.detach()
    wk_out, bk_out = wk.detach(), bk.detach()
    if vha_q is not None:
        wq_out, bq_abs = vha_q.absorb(wq_out, bq_out)
        if bq_abs is not None:
            bq_out = bq_abs
    if vha_k is not None:
        wk_out, bk_abs = vha_k.absorb(wk_out, bk_out)
        if bk_abs is not None:
            bk_out = bk_abs

    atomic_save_safetensors(
        out_path,
        assert_no_fp16_tensors(
            {
                "q.weight": wq_out,
                "q.bias": bq_out,
                "k.weight": wk_out,
                "k.bias": bk_out,
            }
        ),
    )
    res = {
        "prompts": total,
        "bonsai_top1_same": bo_top1,
        "q8_top1_same": q8_top1,
        "bonsai_gate_same": bo_gate_same,
        "q8_gate_same": q8_gate_same,
        "bonsai_max_dp": round(bo_max_dp, 5),
        "q8_max_dp": round(q8_max_dp, 5),
    }
    print(f"[Stage 3 QAD-JevHead] {res}")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Ternary Bonsai 3-stage restoration & QAD adaptation")
    p.add_argument("--model", required=True, choices=list(MODEL_DEFAULTS.keys()))
    p.add_argument("--model-dir", required=True)
    p.add_argument("--plan", default="")
    p.add_argument("--calib-exe", required=True, help="Path to compiled bonsai_calib executable")
    p.add_argument("--calib-source", default="", help="zoro_dump dir or crops dir for Stage 1/2/3")
    p.add_argument("--imatrix", default="")
    p.add_argument("--ref-tokens", default="", help="Optional ref_f32.json / ref_q8.json for GOCR")
    p.add_argument("--work-dir", default="")
    p.add_argument("--stages", nargs="+", default=["0", "1", "2"])
    p.add_argument("--stage0-rounds", type=int, default=3)
    p.add_argument("--stage2-steps", type=int, default=260)
    p.add_argument("--stage2-lr", type=float, default=3e-3)
    p.add_argument("--add-masks", action="store_true")
    p.add_argument("--ko-focal", action="store_true")
    p.add_argument("--balanced-langs", action="store_true")
    p.add_argument("--max-prompts", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--use-vha", action="store_true")
    p.add_argument("--q8-damp-lambda", type=float, default=0.0)
    p.add_argument("--ipo-phase", type=int, default=0)
    p.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    p.add_argument("--release-seal", action="store_true")
    args = p.parse_args()

    verify_seed_allowed(args.seed, args.release_seal)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = MODEL_DEFAULTS[args.model]
    model_dir = Path(args.model_dir)
    plan_name = args.plan or cfg["plan"]
    calib_exe = Path(args.calib_exe)
    cwd = calib_exe.parent
    for _ in range(4):
        if (cwd / "Cargo.toml").exists():
            break
        cwd = cwd.parent
    work_dir = Path(args.work_dir) if args.work_dir else model_dir / "bonsai_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = find_sidecar_path(model_dir)
    orig = OriginalReader(model_dir / "bf16", cfg["family"])
    im = load_imatrix(Path(args.imatrix)) if args.imatrix else {}

    report: Dict[str, object] = {
        "model": args.model,
        "plan": plan_name,
        "sidecar": str(sidecar_path),
    }

    if "0" in args.stages:
        report["stage0"] = stage0_optimize(model_dir, sidecar_path, orig, im, rounds=args.stage0_rounds)

    if any(s in args.stages for s in ("1", "2", "3")):
        if not args.calib_source:
            raise ValueError("--calib-source is required for Stage 1 / 2 / 3")
        calib_source = Path(args.calib_source)
        boundaries = cfg["boundaries"]
        teacher_st = work_dir / f"{args.model}_teacher_boundaries.safetensors"
        inputs_st = work_dir / f"{args.model}_calib_inputs.safetensors"

        extra_flags: List[str] = []
        if args.model in ("zoro-1", "zoro"):
            if args.add_masks:
                extra_flags.append("--add-masks")
            if args.max_prompts > 0:
                extra_flags += ["--max-prompts", str(args.max_prompts)]
        else:
            if args.ref_tokens:
                extra_flags += ["--ref-tokens", args.ref_tokens]
            if args.limit > 0:
                extra_flags += ["--limit", str(args.limit)]
            if args.ko_focal:
                extra_flags.append("--ko-focal")

        need_q8_dump = ("1" in args.stages and not inputs_st.exists()) or ("2" in args.stages and not teacher_st.exists())
        if need_q8_dump:
            q8_flags = list(extra_flags) + ["--q8"]
            if "1" in args.stages:
                q8_flags += ["--capture-inputs", str(inputs_st)]
            trace_student_boundaries(calib_exe, args.model, model_dir, calib_source, teacher_st, boundaries, q8_flags, cwd)

        if "1" in args.stages and inputs_st.exists():
            report["stage1"] = stage1_activation_refine(sidecar_path, orig, inputs_st)

        if "2" in args.stages:
            report["stage2"] = stage2_highways(
                model_key=args.model,
                model_dir=model_dir,
                sidecar_path=sidecar_path,
                orig=orig,
                calib_exe=calib_exe,
                calib_source=calib_source,
                teacher_st=teacher_st,
                work_dir=work_dir,
                boundaries=boundaries,
                steps=args.stage2_steps,
                lr=args.stage2_lr,
                extra_flags=extra_flags,
                cwd=cwd,
                balanced_langs=args.balanced_langs,
                q8_damp_lambda=args.q8_damp_lambda,
                ipo_phase=args.ipo_phase,
            )

        if "3" in args.stages and args.model == "zoro-1":
            ptr_file = calib_source / "pointer.jsonl" if calib_source.is_dir() else calib_source
            if ptr_file.exists() and (model_dir / "jev_head.safetensors").exists():
                q8_ptr = work_dir / "ptr_hidden_q8.safetensors"
                bo_ptr = work_dir / "ptr_hidden_bonsai.safetensors"
                if not q8_ptr.exists():
                    run_cmd([str(calib_exe), "zoro-pointer-hidden", str(model_dir), str(ptr_file), str(q8_ptr), "--q8"], cwd)
                run_cmd([str(calib_exe), "zoro-pointer-hidden", str(model_dir), str(ptr_file), str(bo_ptr)], cwd)
                bak = model_dir / "jev_head.q8.safetensors"
                if not bak.exists():
                    shutil.copy2(model_dir / "jev_head.safetensors", bak)
                qad_out = work_dir / "jev_head.qad.safetensors"
                report["stage3_jev"] = stage3_qad_jev_head(
                    model_dir,
                    q8_ptr,
                    bo_ptr,
                    qad_out,
                    use_vha=args.use_vha,
                    q8_damp_lambda=args.q8_damp_lambda,
                )
                if (
                    report["stage3_jev"]["bonsai_top1_same"] == report["stage3_jev"]["prompts"]
                    and report["stage3_jev"]["q8_top1_same"] == report["stage3_jev"]["prompts"]
                    and report["stage3_jev"]["bonsai_gate_same"] == report["stage3_jev"]["prompts"]
                    and report["stage3_jev"]["q8_gate_same"] == report["stage3_jev"]["prompts"]
                ):
                    shutil.copy2(qad_out, model_dir / "jev_head.safetensors")

    prec_path = model_dir / "precision-bonsai.json"
    prec_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[precision-bonsai] saved -> {prec_path}")


if __name__ == "__main__":
    main()
