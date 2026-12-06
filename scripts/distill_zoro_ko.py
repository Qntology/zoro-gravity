"""Pure Apache-2.0 Cross-Tokenizer Korean Colloquial + Causal-Mask Distillation
for Zoro-1 and Zoro (Qwen3.5 GDN + FullAttention top 5 layers blk.27..31).

Tracks implemented (per Zoro-1 Doc + 참고내용.txt):
  - Frozen lower trunk `blk.0..26`, `token_embd.weight`, `output_norm.weight`,
    `model.visual.*`, all norms, and all GDN decay/gate/qkv/z parameters.
  - Trainable LoRA (r=32, alpha=64) on:
      FullAttention (27, 31): attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down
      GatedDeltaNet (28, 29, 30): ssm_out, ffn_gate, ffn_up, ffn_down
  - Track 1 & 2: Two-pointer CSD (1:1 / M:1 / 1:N) + BPM 1-Step First-Token Marginalization
                 + Clipped W2S Exponential Tilting + DrOPD JS-Routed Hybrid KL
                 + Hard Structural / BPM Whitespace / Rock / Report Mask
                 + Korean Morphology Gate + AP-OPD 64-tok z-Gate Pullback
                 + Complementary Frozen Zoro-0 Anchor KL
  - Track 3 (`--stage joint`): Apache-2.0 Causal-Mask Self-Distillation (`mask_id=248077`, gamma=0.88)
  - Track 4 (`ptr.*`): Layer-32 Pointer Prompt Cosine + Norm Feature Preservation
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

# Local helper reuse from Phase 1 audit module
from audit_zoro_raon_ko import (
    is_hangul_char,
    korean_tail_span,
    token_str_to_bytes,
)

try:
    from vha_flashmask import DEFAULT_DEV_SEED, verify_seed_allowed
except ImportError:  # pragma: no cover - package import fallback
    from scripts.vha_flashmask import DEFAULT_DEV_SEED, verify_seed_allowed


def load_hf_tensors(bf16_dir: Path, prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    idx_path = bf16_dir / "model.safetensors.index.json"
    single_path = bf16_dir / "model.safetensors"
    loaded: dict[str, torch.Tensor] = {}
    if idx_path.is_file():
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        needed_shards: dict[str, list[str]] = {}
        for k, shard in wmap.items():
            if any(k.startswith(p) for p in prefixes):
                needed_shards.setdefault(shard, []).append(k)
        for shard, keys in sorted(needed_shards.items()):
            with safe_open(str(bf16_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    loaded[k] = f.get_tensor(k)
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if any(k.startswith(p) for p in prefixes):
                    loaded[k] = f.get_tensor(k)
    else:
        raise FileNotFoundError(f"No model.safetensors[.index.json] in {bf16_dir}")
    return loaded


def parse_text_config(bf16_dir: Path) -> dict[str, Any]:
    raw = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
    cfg = raw.get("text_config", raw)
    return {
        "hidden": int(cfg["hidden_size"]),
        "inter": int(cfg["intermediate_size"]),
        "n_layers": int(cfg["num_hidden_layers"]),
        "n_heads": int(cfg["num_attention_heads"]),
        "n_kv_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "rms_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "full_interval": int(cfg.get("full_attention_interval", 4)),
        "layer_types": cfg.get("layer_types"),
        "conv_k": int(cfg.get("linear_conv_kernel_dim", 4)),
        "gdn_k_heads": int(cfg.get("linear_num_key_heads", 16)),
        "gdn_v_heads": int(cfg.get("linear_num_value_heads", 32)),
        "gdn_k_dim": int(cfg.get("linear_key_head_dim", 128)),
        "gdn_v_dim": int(cfg.get("linear_value_head_dim", 128)),
        "rope_theta": float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 1e7))),
        "partial_rotary": float(cfg.get("rope_parameters", {}).get("partial_rotary_factor", 0.25)),
        "vocab_size": int(cfg.get("vocab_size", 248078)),
    }


def rms_norm(x: torch.Tensor, weight_eff: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv) * weight_eff


class LoraLinear(nn.Module):
    """Frozen linear base weight with optional trainable LoRA (r, alpha) keyed by GGUF name."""

    def __init__(self, gguf_name: str, weight: torch.Tensor, rank: int = 32, alpha: float = 64.0, trainable: bool = True):
        super().__init__()
        self.gguf_name = gguf_name
        # Keep frozen base weight in F32 on CPU for fast, bit-exact AVX2 GEMM & zero BF16 cast churn
        self.register_buffer("w", weight.detach().float().contiguous())
        out_f, in_f = self.w.shape
        self.trainable = trainable
        self.scale = alpha / float(rank)
        if trainable:
            self.lora_a = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.w)
        if self.trainable and self.lora_a is not None and self.lora_b is not None:
            h = F.linear(x, self.lora_a)
            delta = F.linear(h, self.lora_b) * self.scale
            y = y + delta
        return y


def apply_partial_rope(x: torch.Tensor, pos: torch.Tensor, rot_dim: int, theta: float) -> torch.Tensor:
    """`x`: [L, H, D], `pos`: [L] int64. Half-split RoPE on first `rot_dim` channels."""
    half = rot_dim // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = torch.pow(float(theta), -(2.0 * idx) / float(rot_dim))
    ang = pos.float().unsqueeze(1) * inv_freq.unsqueeze(0)  # [L, half]
    cos = torch.cos(ang).unsqueeze(1)  # [L, 1, half]
    sin = torch.sin(ang).unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:rot_dim]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if rot_dim == x.shape[-1]:
        return torch.cat([o1, o2], dim=-1)
    return torch.cat([o1, o2, x[..., rot_dim:]], dim=-1)


class ZoroTopLayers(nn.Module):
    """Exact differentiable PyTorch mirror of `zoro-model` layers `start_layer..n_layers` + `output_norm`."""

    def __init__(self, bf16_dir: Path, start_layer: int = 27, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.cfg = parse_text_config(bf16_dir)
        self.start_layer = start_layer
        self.n_layers = self.cfg["n_layers"]
        prefixes: list[str] = []
        raw = load_hf_tensors(
            bf16_dir,
            ("model.language_model.layers.", "model.layers.", "model.language_model.norm.", "model.norm."),
        )

        # Auto-detect HF prefix (`model.language_model.` vs `model.`)
        self.hf_prefix = "model.language_model." if f"model.language_model.layers.{start_layer}.input_layernorm.weight" in raw else "model."

        self.blocks = nn.ModuleDict()
        for i in range(start_layer, self.n_layers):
            lp = f"{self.hf_prefix}layers.{i}"
            is_full = (
                self.cfg["layer_types"][i] == "full_attention"
                if self.cfg["layer_types"]
                else ((i + 1) % self.cfg["full_interval"] == 0)
            )
            mod = nn.Module()
            mod.is_full = is_full
            mod.layer_idx = i
            mod.register_buffer("attn_norm_eff", 1.0 + raw[f"{lp}.input_layernorm.weight"].float())
            mod.register_buffer("post_norm_eff", 1.0 + raw[f"{lp}.post_attention_layernorm.weight"].float())

            if is_full:
                mod.q_proj = LoraLinear(f"blk.{i}.attn_q.weight", raw[f"{lp}.self_attn.q_proj.weight"], rank, alpha, True)
                mod.k_proj = LoraLinear(f"blk.{i}.attn_k.weight", raw[f"{lp}.self_attn.k_proj.weight"], rank, alpha, True)
                mod.v_proj = LoraLinear(f"blk.{i}.attn_v.weight", raw[f"{lp}.self_attn.v_proj.weight"], rank, alpha, True)
                mod.o_proj = LoraLinear(f"blk.{i}.attn_output.weight", raw[f"{lp}.self_attn.o_proj.weight"], rank, alpha, True)
                mod.register_buffer("q_norm_eff", 1.0 + raw[f"{lp}.self_attn.q_norm.weight"].float())
                mod.register_buffer("k_norm_eff", 1.0 + raw[f"{lp}.self_attn.k_norm.weight"].float())
            else:
                # GDN recurrent/conv parameters strictly FROZEN; only ssm_out has trainable LoRA
                mod.in_proj_qkv = LoraLinear(f"blk.{i}.attn_qkv.weight", raw[f"{lp}.linear_attn.in_proj_qkv.weight"], rank, alpha, False)
                mod.in_proj_z = LoraLinear(f"blk.{i}.attn_gate.weight", raw[f"{lp}.linear_attn.in_proj_z.weight"], rank, alpha, False)
                mod.in_proj_a = LoraLinear(f"blk.{i}.ssm_alpha.weight", raw[f"{lp}.linear_attn.in_proj_a.weight"], rank, alpha, False)
                mod.in_proj_b = LoraLinear(f"blk.{i}.ssm_beta.weight", raw[f"{lp}.linear_attn.in_proj_b.weight"], rank, alpha, False)
                mod.out_proj = LoraLinear(f"blk.{i}.ssm_out.weight", raw[f"{lp}.linear_attn.out_proj.weight"], rank, alpha, True)
                mod.register_buffer("conv_w", raw[f"{lp}.linear_attn.conv1d.weight"].float().contiguous())
                mod.register_buffer("neg_a", -torch.exp(raw[f"{lp}.linear_attn.A_log"].float()))
                mod.register_buffer("dt_bias", raw[f"{lp}.linear_attn.dt_bias"].float())
                mod.register_buffer("ssm_norm", raw[f"{lp}.linear_attn.norm.weight"].float())  # NOT zero-centered!

            mod.gate_proj = LoraLinear(f"blk.{i}.ffn_gate.weight", raw[f"{lp}.mlp.gate_proj.weight"], rank, alpha, True)
            mod.up_proj = LoraLinear(f"blk.{i}.ffn_up.weight", raw[f"{lp}.mlp.up_proj.weight"], rank, alpha, True)
            mod.down_proj = LoraLinear(f"blk.{i}.ffn_down.weight", raw[f"{lp}.mlp.down_proj.weight"], rank, alpha, True)
            self.blocks[str(i)] = mod

        norm_key = f"{self.hf_prefix}norm.weight"
        self.register_buffer("output_norm_eff", 1.0 + raw[norm_key].float())

        # Load frozen embedding table separately (`token_embd.weight` tied LM head)
        emb_raw = load_hf_tensors(bf16_dir, (f"{self.hf_prefix}embed_tokens.weight",))
        self.register_buffer("embed_w", emb_raw[f"{self.hf_prefix}embed_tokens.weight"].float().contiguous())

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def load_lora_safetensors(self, path: Path) -> None:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for mod in self.modules():
                if isinstance(mod, LoraLinear) and mod.trainable:
                    ak = f"{mod.gguf_name}.lora_a"
                    bk = f"{mod.gguf_name}.lora_b"
                    if ak in keys and bk in keys:
                        mod.lora_a.data.copy_(f.get_tensor(ak).float())
                        mod.lora_b.data.copy_(f.get_tensor(bk).float())

    def export_lora_safetensors(self, path: Path) -> dict[str, Any]:
        tensors: dict[str, torch.Tensor] = {}
        n_params = 0
        for mod in self.modules():
            if isinstance(mod, LoraLinear) and mod.trainable:
                a = mod.lora_a.detach().to(torch.bfloat16).cpu().contiguous()
                b = mod.lora_b.detach().to(torch.bfloat16).cpu().contiguous()
                s = torch.tensor([mod.scale], dtype=torch.float32)
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise ValueError(f"Non-finite LoRA weights in {mod.gguf_name}")
                tensors[f"{mod.gguf_name}.lora_a"] = a
                tensors[f"{mod.gguf_name}.lora_b"] = b
                tensors[f"{mod.gguf_name}.lora_scale"] = s
                n_params += a.numel() + b.numel()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path))
        return {"path": str(path), "tensors": len(tensors), "params": n_params}

    def _full_block_body(
        self,
        mod: nn.Module,
        x: torch.Tensor,
        pos_offset: int,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        save_boundaries: list[int] | None,
        saved_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        l_len = x.shape[0]
        nh, nkv, d = self.cfg["n_heads"], self.cfg["n_kv_heads"], self.cfg["head_dim"]
        rot_dim = int(round(d * self.cfg["partial_rotary"]))
        eps = self.cfg["rms_eps"]

        h = rms_norm(x, mod.attn_norm_eff, eps)
        qg = mod.q_proj(h).view(l_len, nh, 2 * d)
        q = rms_norm(qg[..., :d], mod.q_norm_eff, eps)
        gate = qg[..., d:].reshape(l_len, nh * d)
        k = rms_norm(mod.k_proj(h).view(l_len, nkv, d), mod.k_norm_eff, eps)
        v = mod.v_proj(h).view(l_len, nkv, d)

        pos = torch.arange(pos_offset, pos_offset + l_len, dtype=torch.long)
        q = apply_partial_rope(q, pos, rot_dim, self.cfg["rope_theta"]).transpose(0, 1)  # [nh, L, d]
        k = apply_partial_rope(k, pos, rot_dim, self.cfg["rope_theta"]).transpose(0, 1)  # [nkv, L, d]
        v = v.transpose(0, 1)  # [nkv, L, d]

        if save_boundaries:
            for tb in save_boundaries:
                if tb not in saved_kv:
                    saved_kv[tb] = (k[:, :tb, :].detach(), v[:, :tb, :].detach())

        if past_kv is not None:
            k_all = torch.cat([past_kv[0], k], dim=1)
            v_all = torch.cat([past_kv[1], v], dim=1)
            total_k = k_all.shape[1]
            q_pos = torch.arange(l_len).unsqueeze(1) + pos_offset
            k_pos = torch.arange(total_k).unsqueeze(0)
            mask = k_pos <= q_pos
        else:
            k_all, v_all = k, v
            mask = torch.tril(torch.ones((l_len, l_len), dtype=torch.bool))

        rep = nh // nkv
        k_exp = k_all.repeat_interleave(rep, dim=0)
        v_exp = v_all.repeat_interleave(rep, dim=0)
        scores = torch.matmul(q, k_exp.transpose(-1, -2)) / math.sqrt(d)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        o = torch.matmul(probs, v_exp).transpose(0, 1).contiguous().view(l_len, nh * d)
        o = o * torch.sigmoid(gate)
        x_mid = x + mod.o_proj(o)

        h_ffn = rms_norm(x_mid, mod.post_norm_eff, eps)
        ffn_out = mod.down_proj(F.silu(mod.gate_proj(h_ffn)) * mod.up_proj(h_ffn))
        return x_mid + ffn_out

    def forward_full_block(
        self,
        mod: nn.Module,
        x: torch.Tensor,
        pos_offset: int = 0,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        save_boundaries: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        saved_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if torch.is_grad_enabled():
            out = checkpoint(
                lambda x_arg: self._full_block_body(mod, x_arg, pos_offset, past_kv, save_boundaries, saved_kv),
                x,
                use_reentrant=False,
            )
        else:
            out = self._full_block_body(mod, x, pos_offset, past_kv, save_boundaries, saved_kv)
        return out, saved_kv

    @staticmethod
    def _gdn_recurrence_chunk(
        state: torch.Tensor,
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        g_c: torch.Tensor,
        b_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hv = state.shape[0]
        c_len = q_c.shape[0]
        outs: list[torch.Tensor] = []
        for ti in range(c_len):
            state = state * g_c[ti].view(hv, 1, 1)
            kt = k_c[ti]
            kv_mem = torch.bmm(kt.unsqueeze(1), state).squeeze(1)
            delta = (v_c[ti] - kv_mem) * b_c[ti].view(hv, 1)
            state = state + kt.unsqueeze(2) * delta.unsqueeze(1)
            outs.append(torch.bmm(q_c[ti].unsqueeze(1), state).squeeze(1))
        return state, torch.stack(outs, dim=0)

    def forward_gdn_block(
        self,
        mod: nn.Module,
        x: torch.Tensor,
        init_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        save_boundaries: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
        l_len = x.shape[0]
        hk, hv, dk, dv, kk = (
            self.cfg["gdn_k_heads"],
            self.cfg["gdn_v_heads"],
            self.cfg["gdn_k_dim"],
            self.cfg["gdn_v_dim"],
            self.cfg["conv_k"],
        )
        kd, vd = hk * dk, hv * dv
        conv_dim = 2 * kd + vd
        eps = self.cfg["rms_eps"]

        h = rms_norm(x, mod.attn_norm_eff, eps)
        mixed = mod.in_proj_qkv(h)  # [L, conv_dim]
        z = mod.in_proj_z(h)        # [L, vd]
        a = mod.in_proj_a(h)        # [L, hv]
        b = mod.in_proj_b(h)        # [L, hv]

        # Depthwise causal conv1d
        m_t = mixed.transpose(0, 1)  # [C, L]
        if init_state is not None:
            conv_past, state = init_state[0], init_state[1].clone()
            x_pad = torch.cat([conv_past, m_t], dim=1).unsqueeze(0)  # [1, C, (kk-1)+L]
        else:
            x_pad = F.pad(m_t.unsqueeze(0), (kk - 1, 0))
            state = torch.zeros((hv, dk, dv), dtype=torch.float32)

        x_conv = F.silu(F.conv1d(x_pad, mod.conv_w, groups=conv_dim).squeeze(0).transpose(0, 1))  # [L, C]
        q_raw, k_raw, v_all = x_conv.split([kd, kd, vd], dim=-1)
        q_h = q_raw.view(l_len, hk, dk)
        k_h = k_raw.view(l_len, hk, dk)
        q_h = (q_h * torch.rsqrt(q_h.pow(2).sum(dim=-1, keepdim=True) + 1e-6)) * (dk ** -0.5)
        k_h = k_h * torch.rsqrt(k_h.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        rep = hv // hk
        if rep > 1:
            q_h = q_h.repeat_interleave(rep, dim=1)
            k_h = k_h.repeat_interleave(rep, dim=1)
        v_h = v_all.view(l_len, hv, dv)

        g_decay = torch.exp(mod.neg_a.unsqueeze(0) * F.softplus(a + mod.dt_bias.unsqueeze(0)))  # [L, hv]
        beta = torch.sigmoid(b)  # [L, hv]

        boundary_set = {tb for tb in (save_boundaries or []) if 0 <= tb < l_len}
        saved_gdn: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # Split sequence into <=32-token chunks anchored at any save_boundaries so checkpointed chunks keep RAM <160 MB
        cuts = sorted({0, l_len, *boundary_set, *range(32, l_len, 32)})
        out_chunks: list[torch.Tensor] = []
        for s_c, e_c in zip(cuts[:-1], cuts[1:]):
            if s_c in boundary_set and s_c not in saved_gdn:
                pad_s = max(0, (kk - 1) - s_c)
                tail = m_t[:, max(0, s_c - (kk - 1)) : s_c]
                conv_st = F.pad(tail, (pad_s, 0)) if pad_s > 0 else tail
                saved_gdn[s_c] = (conv_st.detach(), state.detach())

            if torch.is_grad_enabled():
                state, o_c = checkpoint(
                    self._gdn_recurrence_chunk,
                    state,
                    q_h[s_c:e_c],
                    k_h[s_c:e_c],
                    v_h[s_c:e_c],
                    g_decay[s_c:e_c],
                    beta[s_c:e_c],
                    use_reentrant=False,
                )
            else:
                state, o_c = self._gdn_recurrence_chunk(
                    state, q_h[s_c:e_c], k_h[s_c:e_c], v_h[s_c:e_c], g_decay[s_c:e_c], beta[s_c:e_c]
                )
            out_chunks.append(o_c)

        o = torch.cat(out_chunks, dim=0)  # [L, hv, dv]
        rms_o = torch.sqrt(o.pow(2).mean(dim=-1, keepdim=True) + eps)
        z_view = z.view(l_len, hv, dv)
        y = (o / rms_o) * mod.ssm_norm.view(1, 1, dv) * F.silu(z_view)
        x_mid = x + mod.out_proj(y.reshape(l_len, vd))

        h_ffn = rms_norm(x_mid, mod.post_norm_eff, eps)
        ffn_out = mod.down_proj(F.silu(mod.gate_proj(h_ffn)) * mod.up_proj(h_ffn))
        return x_mid + ffn_out, saved_gdn

    def forward_clean(
        self,
        x_in: torch.Tensor,
        save_boundaries: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, dict[int, Any]]]:
        x = x_in.float()
        states_by_b: dict[int, dict[int, Any]] = {tb: {} for tb in (save_boundaries or [])}
        for i in range(self.start_layer, self.n_layers):
            mod = self.blocks[str(i)]
            if mod.is_full:
                x, sdict = self.forward_full_block(mod, x, pos_offset=0, past_kv=None, save_boundaries=save_boundaries)
            else:
                x, sdict = self.forward_gdn_block(mod, x, init_state=None, save_boundaries=save_boundaries)
            for tb, st in sdict.items():
                states_by_b[tb][i] = st
        return rms_norm(x, self.output_norm_eff, self.cfg["rms_eps"]), states_by_b

    def forward_draft_probe(
        self,
        mask_x_in: torch.Tensor,
        pos_offset: int,
        states_at_b: dict[int, Any],
    ) -> torch.Tensor:
        x = mask_x_in.float()
        for i in range(self.start_layer, self.n_layers):
            mod = self.blocks[str(i)]
            if mod.is_full:
                x, _ = self.forward_full_block(mod, x, pos_offset=pos_offset, past_kv=states_at_b[i], save_boundaries=None)
            else:
                x, _ = self.forward_gdn_block(mod, x, init_state=states_at_b[i], save_boundaries=None)
        return rms_norm(x, self.output_norm_eff, self.cfg["rms_eps"])


def build_token_char_offsets(
    ids: list[int],
    raw_bytes_table: list[bytes | None],
    added_strings: dict[int, str] | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """Reconstruct canonical string + exact character offsets `(start_c, end_c)` per token ID."""
    buf = bytearray()
    out_chars: list[str] = []
    pos_char = 0
    offsets: list[tuple[int, int]] = []
    for tid in ids:
        rb = raw_bytes_table[tid] if 0 <= tid < len(raw_bytes_table) else None
        if rb is None:
            if buf:
                # Flush incomplete bytes with replacement so special tags don't merge across UTF-8 tails
                dec_tail = bytes(buf).decode("utf-8", errors="replace")
                out_chars.append(dec_tail)
                pos_char += len(dec_tail)
                buf.clear()
            s_add = added_strings.get(tid, "") if added_strings else ""
            start_c = pos_char
            if s_add:
                out_chars.append(s_add)
                pos_char += len(s_add)
            offsets.append((start_c, pos_char))
            continue
        start_c = pos_char
        buf.extend(rb)
        valid_len = len(buf)
        while valid_len > 0:
            try:
                s = bytes(buf[:valid_len]).decode("utf-8")
                out_chars.append(s)
                pos_char += len(s)
                del buf[:valid_len]
                break
            except UnicodeDecodeError as e:
                valid_len = e.start
        offsets.append((start_c, pos_char))
    return offsets, "".join(out_chars)


def build_vocab_lookup(tok: Tokenizer) -> tuple[list[bytes | None], dict[str, int], dict[int, str]]:
    v = tok.get_vocab_size()
    added_dec = tok.get_added_tokens_decoder()
    added = set(added_dec.keys())
    raw_bytes: list[bytes | None] = [None] * v
    utf8_map: dict[str, int] = {}
    added_strings: dict[int, str] = {}
    stop_tokens = {"<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>", "</think>"}
    for tid, tok_obj in added_dec.items():
        content = getattr(tok_obj, "content", None) or tok.id_to_token(tid) or ""
        if content and content not in stop_tokens:
            added_strings[tid] = content
    for piece, tid in tok.get_vocab().items():
        if not (0 <= tid < v):
            continue
        if tid in added:
            continue
        rb = token_str_to_bytes(piece)
        raw_bytes[tid] = rb
        if rb is not None:
            try:
                s = rb.decode("utf-8")
                utf8_map.setdefault(s, tid)
            except UnicodeDecodeError:
                pass
    return raw_bytes, utf8_map, added_strings


def prepare_sequence_targets(
    seq_meta: dict[str, Any],
    rollout: dict[str, Any],
    tok_s: Tokenizer,
    tok_t: Tokenizer,
    s_bytes: list[bytes | None],
    t_bytes: list[bytes | None],
    s_utf8: dict[str, int],
    t_utf8: dict[str, int],
    s_added_str: dict[int, str],
    t_added_str: dict[int, str],
    p1: dict[str, Any],
    trace_sf: Any,
    raon_sf: Any,
    eps_smooth: float = 1e-4,
    tau_max: float = 4.0,
    w2s_alpha: float = 1.0,
) -> dict[str, Any]:
    """Precompute per-position candidate target IDs, W2S tilted probs, Gate G_c, and anchor weights."""
    k = rollout["id"]
    persona = rollout.get("persona", "chat")
    p_len = len(rollout["prompt_ids"])
    raw_gen_ids: list[int] = rollout["gen_ids"]
    stop_ids = {
        sid
        for sname in ("<|im_end|>", "<|endoftext|>")
        if (sid := tok_s.token_to_id(sname)) is not None
    }
    gen_ids = list(raw_gen_ids)
    while gen_ids and gen_ids[-1] in stop_ids:
        gen_ids.pop()
    g_len = len(raw_gen_ids)

    z0_ids = trace_sf.get_tensor(f"seq.{k}.z0_top_ids")[:g_len]  # [G, 32]
    z0_vals = trace_sf.get_tensor(f"seq.{k}.z0_top_vals")[:g_len]
    z0_lse = trace_sf.get_tensor(f"seq.{k}.z0_lse")[:g_len]

    # Default gates: G_c = 0 on report, tool_call, code_math -> lambda_anchor = 1.0
    g_gate = torch.zeros(g_len, dtype=torch.float32)
    beta_c = torch.ones(g_len, dtype=torch.float32)
    has_style = torch.zeros(g_len, dtype=torch.bool)
    tgt_ids = torch.tensor([x if 0 <= x else 0 for x in raw_gen_ids], dtype=torch.long)
    sft_mask = torch.zeros(g_len, dtype=torch.bool)
    is_teacher_colloq = rollout.get("source") == "teacher_colloquial" and persona == "chat"
    max_cand = 24
    # Padded per-position style targets: candidate student IDs [G, max_cand], target probs [G, max_cand], res_prob [G]
    style_cids = torch.zeros((g_len, max_cand), dtype=torch.long)
    style_probs = torch.zeros((g_len, max_cand), dtype=torch.float32)
    style_n = torch.zeros(g_len, dtype=torch.long)
    style_res_p = torch.ones(g_len, dtype=torch.float32)

    s_eff_len = len(gen_ids)
    if persona in ("chat", "tool_speech") and s_eff_len > 0 and f"raon.{k}.ans_ids" in raon_sf.keys():
        ws_set = set(p1["zoro_whitespace_ids"])
        rock_set = set(p1["zoro_rock_ids"])
        bpm_map: dict[int, int] = {int(rk): int(sv) for rk, sv in p1["bpm_first_s"].items()}

        s_offsets, clean_text = build_token_char_offsets(gen_ids, s_bytes, s_added_str)
        raon_ans_ids = raon_sf.get_tensor(f"raon.{k}.ans_ids").tolist()
        t_offsets, t_text = build_token_char_offsets(raon_ans_ids, t_bytes, t_added_str)

        # Strip optional `<think>\n\n</think>\n\n` prefix if ever present in student gen_ids
        think_end_c = 0
        if "</think>" in clean_text:
            think_end_c = clean_text.find("</think>") + len("</think>")
            while think_end_c < len(clean_text) and clean_text[think_end_c] in "\r\n":
                think_end_c += 1

        # Build valid character mask (tool_speech protects everything outside `<parameter=speech_text>...</parameter>`,
        # chat protects code blocks / pure digits / underscore codes / XML)
        valid_char = [ci >= think_end_c for ci in range(len(clean_text))]
        if persona == "tool_speech":
            valid_char = [False] * len(clean_text)
            for m in re.finditer(r"<parameter=speech_text>(.*?)</parameter>", clean_text, flags=re.DOTALL):
                for ci in range(max(think_end_c, m.start(1)), m.end(1)):
                    valid_char[ci] = True
        else:
            for pat in [r"```.*?```", r"<think>.*?</think>", r"<tool_call>.*?</tool_call>", r"\b[A-Z0-9]+_[A-Z0-9_]+\b", r"\d+(?:[.,]\d+)*"]:
                for m in re.finditer(pat, clean_text, flags=re.DOTALL):
                    for ci in range(m.start(), min(m.end(), len(clean_text))):
                        valid_char[ci] = False

        if is_teacher_colloq:
            tail_after_think = clean_text[think_end_c:]
            lead_ws = len(tail_after_think) - len(tail_after_think.lstrip())
            stripped_tail = tail_after_think.lstrip()
            opener_end_c = think_end_c
            if stripped_tail.startswith(("네, 그럼", "아, 그럼", "아, 그러시죠", "물론이죠", "그럼요")):
                cut_idx = None
                for ch_i, ch_v in enumerate(stripped_tail[:18]):
                    if ch_v in ("!", "."):
                        cut_idx = ch_i + 1
                        break
                if cut_idx is None:
                    cut_idx = min(len(stripped_tail), 12)
                while cut_idx < len(stripped_tail) and stripped_tail[cut_idx] == " ":
                    cut_idx += 1
                opener_end_c = think_end_c + lead_ws + cut_idx
            for si_tok in range(s_eff_len):
                sa_t, sb_t = s_offsets[si_tok]
                if sb_t <= opener_end_c:
                    continue
                if gen_ids[si_tok] == 158863 or clean_text[sa_t:sb_t].strip() in ("그냥", "냥", "딱", "그럼요", "그럼"):
                    continue
                if sb_t > sa_t and sb_t <= len(valid_char) and all(valid_char[ci] for ci in range(sa_t, sb_t)):
                    sft_mask[si_tok] = True

        # Identify functional particle/ending character spans
        func_spans: list[tuple[int, int]] = []
        for m in re.finditer(r"\S+", clean_text):
            rel = korean_tail_span(m.group(0))
            if rel is not None:
                func_spans.append((m.start() + rel[0], m.start() + rel[1]))

        def is_func(ca: int, cb: int) -> bool:
            return any(max(ca, fa) < min(cb, fb) for fa, fb in func_spans)

        # Preload Raon sparse tensors
        r_pos_ids = raon_sf.get_tensor(f"raon.{k}.pos_ids").tolist()
        r_pos_lp = raon_sf.get_tensor(f"raon.{k}.pos_lp").tolist()
        r_pos_nlp = raon_sf.get_tensor(f"raon.{k}.pos_neg_lp").tolist()
        r_neg_ids = raon_sf.get_tensor(f"raon.{k}.neg_ids").tolist()
        r_neg_lp = raon_sf.get_tensor(f"raon.{k}.neg_lp").tolist()
        r_neg_plp = raon_sf.get_tensor(f"raon.{k}.neg_pos_lp").tolist()

        # Align `i` starting after `think_end_c`, and notice Raon `ans_ids` ALREADY stripped `</think>`!
        t_shift = think_end_c if len(t_text) + think_end_c == len(clean_text) else 0

        # Two-pointer scan aligning student gen_ids and Raon ans_ids
        i = j = 0
        while i < s_eff_len and s_offsets[i][1] <= think_end_c:
            i += 1
        while i < s_eff_len and j < len(raon_ans_ids):
            sa, sb = s_offsets[i]
            ta, tb = t_offsets[j][0] + t_shift, t_offsets[j][1] + t_shift
            if sa < ta or sa == sb:
                i += 1
                continue
            if ta < sa or ta == tb:
                j += 1
                continue

            i2, j2 = i + 1, j + 1
            end_s, end_t = sb, tb
            while end_s != end_t:
                if end_s < end_t and i2 < s_eff_len:
                    end_s = max(end_s, s_offsets[i2][1])
                    i2 += 1
                elif end_t < end_s and j2 < len(raon_ans_ids):
                    end_t = max(end_t, t_offsets[j2][1] + t_shift)
                    j2 += 1
                else:
                    break

            if sa >= end_s or end_s > len(clean_text):
                i, j = i2, j2
                continue
            sub = clean_text[sa:end_s]
            t_sub = t_text[ta - t_shift : end_t - t_shift] if (ta >= t_shift and end_t - t_shift <= len(t_text)) else ""
            if not sub.strip() or sub != t_sub:
                i, j = i2, j2
                continue
            if any(not valid_char[ci] for ci in range(sa, end_s)):
                i, j = i2, j2
                continue

            sid0 = gen_ids[i]
            if sid0 in ws_set or sid0 in rock_set:
                i, j = i2, j2
                continue

            # Map Raon candidates at `j` into Student vocab IDs via 1:1 + BPM 1-step marginalization!
            # Dedup `seen_tids` per position `j` so union of pos & neg top-k never double-counts a token.
            q_plus: dict[int, float] = {}
            q_minus: dict[int, float] = {}
            seen_tids: set[int] = set()
            banmal_suffixes = (
                "잖아", "거든", "거야", "겠어", "좋겠어", "있어", "같아",
                "해봐", "할게", "볼게", "줄게", "맞아", "그래", "아니야", "했어",
            )
            banmal_exact = ("야", "거든", "잖아", "어.", "어!", "어?", "아.", "아!", "아?", "야.", "야!", "야?", "봐!", "봐.", "봐?")
            zoro_banmal_ids = {166793, 158996, 86576}  # '거든', '잖', '야' (safe: '거든요'=208224, '잖아요'=234638, '거예요'=[89011,202377])

            def add_raon_cand(tid: int, plp: float, mlp: float) -> None:
                if tid in seen_tids:
                    return
                seen_tids.add(tid)
                p_p = math.exp(plp)
                p_m = math.exp(mlp)
                rb = t_bytes[tid] if 0 <= tid < len(t_bytes) else None
                suid = None
                ds = None
                if rb is not None:
                    try:
                        ds = rb.decode("utf-8")
                        suid = s_utf8.get(ds)
                    except UnicodeDecodeError:
                        suid = None
                if suid is None:
                    suid = bpm_map.get(tid)
                if suid is not None and suid not in ws_set:
                    ds_s = ds.strip() if ds else ""
                    ds_base = ds_s.rstrip(".!?~…")
                    is_banmal = (
                        (suid in zoro_banmal_ids)
                        or (ds_s in banmal_exact)
                        or (bool(ds_base) and not ds_base.endswith("요") and any(ds_base.endswith(sfx) for sfx in banmal_suffixes))
                    )
                    if is_banmal:
                        p_p *= 0.05
                    elif suid == 158863 or ds_s in ("그냥", "냥", "딱"):
                        p_p *= 0.25
                    q_plus[suid] = q_plus.get(suid, 0.0) + p_p
                    q_minus[suid] = q_minus.get(suid, 0.0) + p_m

            for tid, plp, mlp in zip(r_pos_ids[j], r_pos_lp[j], r_pos_nlp[j]):
                add_raon_cand(tid, plp, mlp)
            for tid, mlp, plp in zip(r_neg_ids[j], r_neg_lp[j], r_neg_plp[j]):
                add_raon_cand(tid, plp, mlp)

            if q_plus:
                # Build Zoro-0 base probability lookup at position `i` without crushing outside-Top-32 endings
                z0_map = {
                    int(uid): math.exp(float(val) - float(z0_lse[i]))
                    for uid, val in zip(z0_ids[i].tolist(), z0_vals[i].tolist())
                }
                z0_res_i = max(1e-5, 1.0 - sum(z0_map.values()))
                n_outside = sum(1 for suid in q_plus if suid not in z0_map)
                z0_min_p = max(z0_res_i / max(n_outside + 2, 6), 5e-4)

                # Score & tilt every shared candidate
                cand_weights: list[tuple[int, float, float]] = []
                for suid, qp in q_plus.items():
                    qm = q_minus.get(suid, 0.0)
                    delta = math.log((qp + eps_smooth) / (qm + eps_smooth))
                    delta = max(-tau_max, min(tau_max, delta))
                    pz0 = z0_map.get(suid, z0_min_p)
                    w_tilted = pz0 * math.exp(w2s_alpha * delta)
                    cand_weights.append((suid, w_tilted, qp))

                cand_weights.sort(key=lambda x: x[1], reverse=True)
                cand_weights = cand_weights[:max_cand]

                # Capped residual bucket so un-covered formal tail cannot drown out tilted colloquial candidates
                sum_pz0_in = sum(z0_map.get(uid, 0.0) for uid, _, _ in cand_weights)
                res_z0 = max(1e-5, 1.0 - min(0.999, sum_pz0_in))
                sum_qp = sum(qp for _, _, qp in cand_weights)
                res_w = min(res_z0, max(0.02, 1.0 - min(0.98, sum_qp)))
                tot_w = res_w + sum(w for _, w, _ in cand_weights)

                w_morph = 1.0 if is_func(sa, end_s) else 0.15
                conf_t = max(qp for _, _, qp in cand_weights)
                span_s = i2 - i
                span_t = j2 - j
                beta_val = 1.0 if (span_s == 1 and span_t == 1) else 0.5

                # Apply to position `i` (first split token / 1:1 token)
                for c_idx, (suid, wt, _) in enumerate(cand_weights):
                    style_cids[i, c_idx] = suid
                    style_probs[i, c_idx] = wt / tot_w
                style_n[i] = len(cand_weights)
                style_res_p[i] = res_w / tot_w
                g_gate[i] = w_morph * conf_t
                beta_c[i] = beta_val
                has_style[i] = True

            i, j = i2, j2

    # Build anchor probabilities over Zoro-0 Top-32 + residual bucket for EVERY position
    z0_probs = torch.exp(z0_vals - z0_lse.unsqueeze(-1))
    z0_res_p = (1.0 - z0_probs.sum(dim=-1)).clamp(min=1e-6)
    if persona == "report":
        lam_anchor = torch.full((g_len,), 3.5, dtype=torch.float32)
    elif persona in ("tool_call", "code_math"):
        lam_anchor = torch.full((g_len,), 3.0, dtype=torch.float32)
    else:
        lam_anchor = 1.0 - 0.7 * g_gate
        if sft_mask.any():
            lam_anchor = torch.where(sft_mask, torch.minimum(lam_anchor, torch.full_like(lam_anchor, 0.25)), lam_anchor)

    has_mask = f"seq.{k}.mask_x_in" in trace_sf.keys()
    mask_pos = trace_sf.get_tensor(f"seq.{k}.mask_pos") if f"seq.{k}.mask_pos" in trace_sf.keys() else None

    return {
        "id": k,
        "persona": persona,
        "p_len": p_len,
        "g_len": g_len,
        "has_mask": has_mask,
        "tgt_ids": tgt_ids,
        "sft_mask": sft_mask,
        "z0_ids": z0_ids.long(),
        "z0_probs": z0_probs.float(),
        "z0_res_p": z0_res_p.float(),
        "style_cids": style_cids,
        "style_probs": style_probs,
        "style_n": style_n,
        "style_res_p": style_res_p,
        "g_gate": g_gate,
        "beta_c": beta_c,
        "has_style": has_style,
        "lam_anchor": lam_anchor,
        "mask_pos": mask_pos,
    }


def sparse_vocab_loss_chunk(
    h_chunk: torch.Tensor,
    embed_w: torch.Tensor,
    z0_ids: torch.Tensor,
    z0_probs: torch.Tensor,
    z0_res_p: torch.Tensor,
    lam_anchor: torch.Tensor,
    tgt_ids: torch.Tensor,
    sft_mask: torch.Tensor,
    style_cids: torch.Tensor,
    style_probs: torch.Tensor,
    style_n: torch.Tensor,
    style_res_p: torch.Tensor,
    g_gate: torch.Tensor,
    beta_c: torch.Tensor,
    has_style: torch.Tensor,
    tau_rho_js: float,
    mu_fkl: float,
    block_ap_weights: torch.Tensor,
    style_loss_mode: str = "skew_kl",
    skew_alpha: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Computes exact active-vocab logsumexp + sparse anchor KL + DistiLLM-2 Skew-KL / DrOPD + unaveraged SFT sum."""
    logits = F.linear(h_chunk, embed_w)  # [N, V]
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)  # [N, 1]
    log_p = logits - lse
    p_all = torch.exp(log_p)

    # 1. Anchor KL(P_{Zoro-0} || P_theta) with residual bucket
    a_logp = log_p.gather(1, z0_ids)
    a_p = p_all.gather(1, z0_ids)
    a_p_res = (1.0 - a_p.sum(dim=-1)).clamp(min=1e-7)
    kl_anchor = (z0_probs * (torch.log(z0_probs.clamp(min=1e-7)) - a_logp)).sum(dim=-1) + z0_res_p * (
        torch.log(z0_res_p.clamp(min=1e-7)) - torch.log(a_p_res)
    )
    loss_anchor = (lam_anchor * kl_anchor.clamp(min=0.0)).mean()

    # 1b. Masked teacher colloquial SFT NLL SUM (caller normalizes globally by seq["sft_mask"].sum())
    loss_sft_sum = logits.new_zeros(())
    if sft_mask.any():
        sft_idx = torch.nonzero(sft_mask, as_tuple=False).squeeze(-1)
        loss_sft_sum = (-log_p[sft_idx].gather(1, tgt_ids[sft_idx].unsqueeze(1)).squeeze(1)).sum()

    # 2. Style divergence over mapped union candidates + residual bucket (only where `has_style`)
    loss_style = logits.new_zeros(())
    jsd_out = None
    if has_style.any():
        idx = torch.nonzero(has_style, as_tuple=False).squeeze(-1)
        s_lp = log_p[idx].gather(1, style_cids[idx])
        s_pt = p_all[idx].gather(1, style_cids[idx])
        s_pr = style_probs[idx]
        # Mask unused padding slots
        n_pos = style_n[idx].unsqueeze(1)
        mask_k = torch.arange(style_cids.shape[1], device=logits.device).unsqueeze(0) < n_pos
        s_pt_m = torch.where(mask_k, s_pt, torch.zeros_like(s_pt))
        s_pt_res = (1.0 - s_pt_m.sum(dim=-1)).clamp(min=1e-7)
        s_pr_res = style_res_p[idx].clamp(min=1e-7)

        # JSD metric tracked for diagnostics and optional smooth routing
        m_k = 0.5 * (s_pt_m + s_pr)
        m_r = 0.5 * (s_pt_res + s_pr_res)
        kl_pm = torch.where(
            mask_k & (s_pt_m > 0),
            s_pt_m * (torch.log(s_pt_m.clamp(min=1e-7)) - torch.log(m_k.clamp(min=1e-7))),
            torch.zeros_like(s_pt_m),
        ).sum(dim=-1) + s_pt_res * (torch.log(s_pt_res) - torch.log(m_r))
        kl_qm = torch.where(
            mask_k & (s_pr > 0),
            s_pr * (torch.log(s_pr.clamp(min=1e-7)) - torch.log(m_k.clamp(min=1e-7))),
            torch.zeros_like(s_pr),
        ).sum(dim=-1) + s_pr_res * (torch.log(s_pr_res) - torch.log(m_r))
        jsd = 0.5 * (kl_pm + kl_qm)

        if style_loss_mode == "skew_kl":
            # DistiLLM-2 continuous Skew-KL (smooth support, zero gradient discontinuity)
            a_s = float(max(1e-4, min(1.0 - 1e-4, skew_alpha)))
            mix_f = (a_s * s_pr + (1.0 - a_s) * s_pt_m).clamp(min=1e-7)
            mix_f_res = (a_s * s_pr_res + (1.0 - a_s) * s_pt_res).clamp(min=1e-7)
            skew_fkl = torch.where(
                mask_k & (s_pr > 0),
                s_pr * (torch.log(s_pr.clamp(min=1e-7)) - torch.log(mix_f)),
                torch.zeros_like(s_pr),
            ).sum(dim=-1) + s_pr_res * (torch.log(s_pr_res) - torch.log(mix_f_res))

            mix_r = ((1.0 - a_s) * s_pr + a_s * s_pt_m).clamp(min=1e-7)
            mix_r_res = ((1.0 - a_s) * s_pr_res + a_s * s_pt_res).clamp(min=1e-7)
            skew_rkl = torch.where(
                mask_k & (s_pt_m > 0),
                s_pt_m * (torch.log(s_pt_m.clamp(min=1e-7)) - torch.log(mix_r)),
                torch.zeros_like(s_pt_m),
            ).sum(dim=-1) + s_pt_res * (torch.log(s_pt_res) - torch.log(mix_r_res))
            per_tok = (0.5 * (skew_fkl + skew_rkl)).clamp(min=0.0)
        else:
            rkl_vec = (s_pt_m * (torch.log(s_pt_m.clamp(min=1e-7)) - torch.log(s_pr.clamp(min=1e-7)))).sum(dim=-1)
            rkl_vec = rkl_vec + s_pt_res * (torch.log(s_pt_res) - torch.log(s_pr_res))
            fkl_vec = torch.where(
                mask_k & (s_pr > 0),
                s_pr * (torch.log(s_pr.clamp(min=1e-7)) - s_lp),
                torch.zeros_like(s_pr),
            ).sum(dim=-1) + s_pr_res * (torch.log(s_pr_res) - torch.log(s_pt_res))
            route = torch.sigmoid((jsd - tau_rho_js) / 0.02)
            per_tok = (rkl_vec + route * mu_fkl * fkl_vec).clamp(min=0.0)

        w = beta_c[idx] * g_gate[idx] * block_ap_weights[idx]
        loss_style = (w * per_tok).sum() / g_gate.numel()
        jsd_out = jsd.detach()

    return loss_style, loss_anchor, loss_sft_sum, jsd_out


@torch.no_grad()
def compute_exact_anchor_divergence_chunked(
    h_ans: torch.Tensor,
    embed_w: torch.Tensor,
    z0_ids: torch.Tensor,
    z0_probs: torch.Tensor,
    z0_res_p: torch.Tensor,
    t_chunk: int = 32,
) -> torch.Tensor:
    """Computes exact full-active-vocab anchor KL `KL(P_{Zoro-0} || P_theta)` + residual bucket (`<= 32 MiB`)."""
    g_len = h_ans.shape[0]
    a_div = torch.zeros(g_len, dtype=torch.float32, device=h_ans.device)
    for s in range(0, g_len, t_chunk):
        e = min(g_len, s + t_chunk)
        logits = F.linear(h_ans[s:e], embed_w)
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_p = logits - lse
        p_all = torch.exp(log_p)
        zp = z0_probs[s:e]
        zi = z0_ids[s:e]
        zrp = z0_res_p[s:e].clamp(min=1e-7)
        a_lp = log_p.gather(1, zi)
        a_p = p_all.gather(1, zi)
        a_p_res = (1.0 - a_p.sum(dim=-1)).clamp(min=1e-7)
        kl = (zp * (torch.log(zp.clamp(min=1e-7)) - a_lp)).sum(dim=-1) + zrp * (
            torch.log(zrp) - torch.log(a_p_res)
        )
        a_div[s:e] = kl.clamp(min=0.0)
    return a_div


def compute_dpal_renyi_speculative_loss(
    c_probs: torch.Tensor,
    c_res: torch.Tensor,
    d_lp: torch.Tensor,
    d_p: torch.Tensor,
    d_res: torch.Tensor,
    rho: float = 0.3,
    mode: str = "dpal_renyi",
) -> torch.Tensor:
    """D-PAL prefix-survival weighted Rényi-1/2 (or FKL) loss for causal speculative drafting (`[K, V_top]`)."""
    k_len = c_probs.shape[0]
    if k_len == 0:
        return d_p.new_zeros(())
    if mode == "fkl":
        per_pos = (c_probs * (torch.log(c_probs.clamp(min=1e-7)) - d_lp)).sum(dim=-1) + c_res * (
            torch.log(c_res.clamp(min=1e-7)) - torch.log(d_res.clamp(min=1e-7))
        )
        return per_pos.clamp(min=0.0).mean()

    bc = torch.sqrt((c_probs * d_p).clamp(min=0.0)).sum(dim=-1) + torch.sqrt((c_res * d_res).clamp(min=0.0))
    renyi_half = (-2.0 * torch.log(bc.clamp(min=1e-7, max=1.0))).clamp(min=0.0)
    with torch.no_grad():
        overlap = (torch.minimum(c_probs, d_p).sum(dim=-1) + torch.minimum(c_res, d_res)).clamp(0.0, 1.0)
        s = float(rho) + (1.0 - float(rho)) * overlap
        cum_s = torch.cumprod(s, dim=0)
        w = torch.flip(torch.cumsum(torch.flip(cum_s, dims=[0]), dim=0), dims=[0])
        w = w / w.sum().clamp(min=1e-8)
    return (w * renyi_half).sum()


def compute_sequence_losses_and_backward(
    model: ZoroTopLayers,
    seq: dict[str, Any],
    trace_sf: Any,
    stage: str,
    alpha_style: float,
    alpha_anchor: float,
    lam_sft_teacher: float,
    lam_noisy: float,
    gamma_decay: float,
    mu_fkl: float,
    grad_accum: int,
    jsd_history: deque[float],
    style_loss_mode: str = "skew_kl",
    skew_alpha: float = 0.1,
    draft_loss_mode: str = "dpal_renyi",
    dpal_rho: float = 0.3,
) -> dict[str, float]:
    k = seq["id"]
    p_len = seq["p_len"]
    g_len = seq["g_len"]
    save_bs: list[int] = []
    mask_k = 0
    mask_x_in = None
    mask_pos = seq["mask_pos"]
    if stage == "joint" and seq["persona"] != "report" and seq["has_mask"] and mask_pos is not None and mask_pos.numel() > 0:
        save_bs = [int(v) for v in mask_pos.tolist()]
        mask_x_in = trace_sf.get_tensor(f"seq.{k}.mask_x_in")
        mask_k = (mask_x_in.shape[0] // len(save_bs)) - 1

    x_in = trace_sf.get_tensor(f"seq.{k}.x_in")
    final_hidden, states_by_b = model.forward_clean(x_in, save_boundaries=save_bs)
    del x_in
    h_ans = final_hidden[p_len - 1 : p_len - 1 + g_len]  # [G, hidden]

    # Rolling top-20% JSD threshold & exact active-vocab LSE AP-OPD 64-tok z-gate pullback
    tau_rho_js = (
        float(torch.quantile(torch.tensor(list(jsd_history), dtype=torch.float32), 0.80))
        if len(jsd_history) >= 5
        else 0.05
    )
    block_ap = torch.ones(g_len, dtype=torch.float32)
    if g_len >= 128 and seq["has_style"].any():
        a_div = compute_exact_anchor_divergence_chunked(
            h_ans.detach(),
            model.embed_w,
            seq["z0_ids"],
            seq["z0_probs"],
            seq["z0_res_p"],
            t_chunk=32,
        )
        blk_means = [float(a_div[bs : bs + 64].mean()) for bs in range(0, g_len, 64)]
        if len(blk_means) >= 2:
            m_avg = sum(blk_means) / len(blk_means)
            m_std = math.sqrt(sum((x - m_avg) ** 2 for x in blk_means) / len(blk_means))
            for bi in range(len(blk_means) - 1):
                if blk_means[bi] - m_avg > 2.0 * max(m_std, 1e-4) and blk_means[bi + 1] > 1e-4:
                    scale_pb = max(0.25, min(1.0, blk_means[bi] / blk_means[bi + 1]))
                    block_ap[bi * 64 : min(g_len, (bi + 1) * 64)] = scale_pb

    # Exact tiled logits projection via leaf backward with global SFT token denominator (<=32 MiB)
    t_chunk = 32
    grad_h = torch.zeros_like(h_ans.detach())
    sft_total = float(seq["sft_mask"].sum().clamp_min(1).item())
    total_style = 0.0
    total_anchor = 0.0
    total_sft = 0.0
    jsd_collected: list[torch.Tensor] = []

    for s in range(0, g_len, t_chunk):
        e = min(g_len, s + t_chunk)
        frac = float(e - s) / float(g_len)
        hc = h_ans[s:e].detach().requires_grad_(True)
        l_s, l_a, l_sft_sum, jsd_c = sparse_vocab_loss_chunk(
            hc,
            model.embed_w,
            seq["z0_ids"][s:e],
            seq["z0_probs"][s:e],
            seq["z0_res_p"][s:e],
            seq["lam_anchor"][s:e],
            seq["tgt_ids"][s:e],
            seq["sft_mask"][s:e],
            seq["style_cids"][s:e],
            seq["style_probs"][s:e],
            seq["style_n"][s:e],
            seq["style_res_p"][s:e],
            seq["g_gate"][s:e],
            seq["beta_c"][s:e],
            seq["has_style"][s:e],
            tau_rho_js,
            mu_fkl,
            block_ap[s:e],
            style_loss_mode=style_loss_mode,
            skew_alpha=skew_alpha,
        )
        chunk_loss = (alpha_style * l_s + alpha_anchor * l_a) * frac + (lam_sft_teacher / sft_total) * l_sft_sum
        if chunk_loss.requires_grad:
            chunk_loss.backward()
            if hc.grad is not None:
                grad_h[s:e] = hc.grad
        total_style += frac * float(l_s.detach())
        total_anchor += frac * float(l_a.detach())
        total_sft += float(l_sft_sum.detach()) / sft_total
        if jsd_c is not None and jsd_c.numel() > 0:
            jsd_collected.append(jsd_c)

    if jsd_collected:
        jsd_history.extend(torch.cat(jsd_collected).tolist())

    # Phase 3 causal-mask self-distillation (`--stage joint`, AttnMode::Causal matching Writer::read)
    loss_noisy = h_ans.new_zeros(())
    if stage == "joint" and seq["persona"] != "report" and save_bs and mask_k > 0:
        step_size = 1 + mask_k
        for bi, tb in enumerate(save_bs):
            probe_x = mask_x_in[bi * step_size : (bi + 1) * step_size]  # [1+K, 2560]
            h_draft = model.forward_draft_probe(probe_x, pos_offset=tb, states_at_b=states_by_b[tb])
            with torch.no_grad():
                h_clean_slice = final_hidden[tb + 1 : tb + 1 + mask_k].detach()
                c_logits = F.linear(h_clean_slice, model.embed_w)
                c_lse = torch.logsumexp(c_logits, dim=-1, keepdim=True)
                c_vals, c_ids = torch.topk(c_logits, k=64, dim=-1)
                c_probs = torch.exp(c_vals - c_lse)
                c_res = (1.0 - c_probs.sum(dim=-1)).clamp(min=1e-7)

            d_logits = F.linear(h_draft[1:], model.embed_w)
            d_lse = torch.logsumexp(d_logits, dim=-1, keepdim=True)
            d_lp = d_logits - d_lse
            d_p = torch.exp(d_lp)
            dt_lp = d_lp.gather(1, c_ids)
            dt_p = d_p.gather(1, c_ids)
            d_res = (1.0 - dt_p.sum(dim=-1)).clamp(min=1e-7)
            if draft_loss_mode == "dpal_renyi":
                loss_probe = compute_dpal_renyi_speculative_loss(
                    c_probs, c_res, dt_lp, dt_p, d_res, rho=dpal_rho, mode="dpal_renyi"
                )
            else:
                weights_m = torch.tensor([gamma_decay ** m for m in range(mask_k)], dtype=torch.float32)
                weights_m = weights_m / weights_m.sum()
                fkl_m = (c_probs * (torch.log(c_probs.clamp(min=1e-7)) - dt_lp)).sum(dim=-1) + c_res * (
                    torch.log(c_res.clamp(min=1e-7)) - torch.log(d_res)
                )
                loss_probe = (weights_m * fkl_m.clamp(min=0.0)).sum()
            loss_noisy = loss_noisy + loss_probe / float(len(save_bs))

    inv_acc = 1.0 / float(grad_accum)
    noisy_val = float(loss_noisy.detach())
    if stage == "joint" and loss_noisy.requires_grad and lam_noisy > 0.0:
        aux = (lam_noisy * inv_acc) * loss_noisy
        torch.autograd.backward([h_ans, aux], [grad_h * inv_acc, torch.ones_like(aux)])
    else:
        h_ans.backward(grad_h * inv_acc)
    del mask_x_in, states_by_b, final_hidden, h_ans, grad_h

    return {
        "style": total_style,
        "anchor": total_anchor,
        "sft": total_sft,
        "noisy": noisy_val,
    }


def verify_parity(model: ZoroTopLayers, traces: list[dict[str, Any]], trace_sf: Any) -> None:
    """Strict pre-training Gate: PyTorch `blk.27..31` with zero LoRA must match traced Candle ROCm `z0`."""
    logp_diffs: list[float] = []
    top1_hits = 0
    top1_total = 0
    with torch.no_grad():
        for seq in traces[:4]:
            x_in = trace_sf.get_tensor(f"seq.{seq['id']}.x_in")
            h_final, _ = model.forward_clean(x_in)
            del x_in
            p_len, g_len = seq["p_len"], seq["g_len"]
            h_ans = h_final[p_len - 1 : p_len - 1 + g_len]
            for s in range(0, g_len, 32):
                e = min(g_len, s + 32)
                lc = F.linear(h_ans[s:e], model.embed_w)
                lsec = torch.logsumexp(lc, dim=-1)
                pred_top = lc.argmax(dim=-1)
                z0_top0 = seq["z0_ids"][s:e, 0]
                top1_hits += int((pred_top == z0_top0).sum())
                top1_total += e - s
                pt_lp0 = lc.gather(1, z0_top0.unsqueeze(-1)).squeeze(-1) - lsec
                z0_lp0 = torch.log(seq["z0_probs"][s:e, 0].clamp(min=1e-7))
                logp_diffs.append(float((pt_lp0 - z0_lp0).abs().mean()))
    mean_logp_diff = sum(logp_diffs) / max(len(logp_diffs), 1)
    agree = top1_hits / max(top1_total, 1)
    print(f"[Parity Check] Mean top-1 log-prob diff (PyTorch BF16 vs Candle ROCm): {mean_logp_diff:.5f}, top1 match={top1_hits}/{top1_total} ({agree:.1%})", flush=True)
    if mean_logp_diff > 0.25 or agree < 0.70:
        raise RuntimeError(f"PyTorch vs Candle parity check FAILED: logp_diff={mean_logp_diff}, agree={agree:.1%}")


_HYGIENE_BANMAL_RE = re.compile(
    r"(?:잖아|거든|거야|겠어|좋겠어|해봐|말해줄게|편이야|할게|볼게|아니야|맞아|그래[.!?]|좋아[.!?]|돼[.!?]|있어[.!?])(?!요)"
)
_HYGIENE_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def is_clean_rollout(r: dict[str, Any]) -> tuple[bool, str]:
    """Rejects polluted R1 rollouts containing banmal, '아이고', repetition loops, or report number extrapolation."""
    persona = r.get("persona", "chat")
    text = r.get("text", "")
    if persona in ("chat", "tool_speech"):
        if "아이고" in text:
            return False, "aigo"
        m = _HYGIENE_BANMAL_RE.search(text)
        if m:
            return False, f"banmal:{m.group(0)}"
        lines = [
            re.sub(r"^\s*[-*\d.]+\s*", "", ln).strip()
            for ln in text.splitlines()
            if len(ln.strip()) >= 12 and not ln.lstrip().startswith("<")
        ]
        if any(v >= 2 for v in Counter(lines).values()):
            return False, "dup_line"
        sents = [
            s.strip()
            for s in re.split(r"[.!?]\s+", text)
            if len(s.strip()) >= 14 and "<parameter" not in s
        ]
        if any(v >= 2 for v in Counter(sents).values()):
            return False, "dup_sent"
    elif persona == "report":
        u_nums = {x.replace(",", "") for x in _HYGIENE_NUM_RE.findall(r.get("user", ""))}
        o_nums = {x.replace(",", "") for x in _HYGIENE_NUM_RE.findall(text)}
        extra = [x for x in o_nums if x not in u_nums and x.lstrip("0") not in u_nums]
        if extra:
            return False, f"extra_report_nums:{extra}"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Korean Colloquial Cross-Tokenizer + Causal-Mask Distillation")
    ap.add_argument("--model", choices=["zoro-1", "zoro"], required=True)
    ap.add_argument("--stage", choices=["clean", "joint"], required=True)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--zoro-dir", type=Path, required=True)
    ap.add_argument("--raon-dir", type=Path, required=True)
    ap.add_argument("--phase1-json", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--trace-st", type=Path, required=True)
    ap.add_argument("--raon-scores-st", type=Path, required=True)
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--init-lora", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--w2s-alpha", type=float, default=1.5)
    ap.add_argument("--alpha-style", type=float, default=3.0)
    ap.add_argument("--alpha-anchor", type=float, default=0.45)
    ap.add_argument("--lam-sft-teacher", type=float, default=0.35)
    ap.add_argument("--lam-noisy", type=float, default=0.5)
    ap.add_argument("--lam-feat", type=float, default=1.0)
    ap.add_argument("--gamma-decay", type=float, default=0.88)
    ap.add_argument("--mu-fkl", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--release-seal", action="store_true")
    ap.add_argument("--style-loss", choices=["skew_kl", "jsd_route"], default="skew_kl")
    ap.add_argument("--skew-alpha", type=float, default=0.1)
    ap.add_argument("--draft-loss", choices=["dpal_renyi", "fkl"], default="dpal_renyi")
    ap.add_argument("--dpal-rho", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    verify_seed_allowed(args.seed, args.release_seal)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    t0 = time.time()
    p1 = json.loads(args.phase1_json.read_text(encoding="utf-8"))
    zoro_tok_dir = args.zoro_dir / "bf16" if (args.zoro_dir / "bf16" / "tokenizer.json").is_file() else args.zoro_dir
    tok_s = Tokenizer.from_file(str(zoro_tok_dir / "tokenizer.json"))
    tok_t = Tokenizer.from_file(str(args.raon_dir / "tokenizer.json"))
    s_bytes, s_utf8, s_added_str = build_vocab_lookup(tok_s)
    t_bytes, t_utf8, t_added_str = build_vocab_lookup(tok_t)

    model = ZoroTopLayers(args.bf16_dir, start_layer=27, rank=args.rank, alpha=args.lora_alpha)
    print(f"[distill] Loaded blk.27..31 ({sum(p.numel() for p in model.lora_parameters()):,} trainable LoRA params) in {time.time() - t0:.1f}s", flush=True)

    rollouts = [json.loads(l) for l in args.rollouts.read_text(encoding="utf-8").splitlines() if l.strip()]
    trace_sf = safe_open(str(args.trace_st), framework="pt", device="cpu")
    raon_sf = safe_open(str(args.raon_scores_st), framework="pt", device="cpu")

    traces: list[dict[str, Any]] = []
    skipped_dirty: list[tuple[str, str]] = []
    trace_keys = set(trace_sf.keys())
    for r in rollouts:
        k = r["id"]
        if f"seq.{k}.x_in" in trace_keys and len(r.get("gen_ids", [])) > 1:
            ok, reason = is_clean_rollout(r)
            if not ok:
                skipped_dirty.append((k, reason))
                continue
            traces.append(
                prepare_sequence_targets(
                    {}, r, tok_s, tok_t, s_bytes, t_bytes, s_utf8, t_utf8, s_added_str, t_added_str, p1, trace_sf, raon_sf, w2s_alpha=args.w2s_alpha
                )
            )
    print(f"[distill] Filtered out {len(skipped_dirty)} dirty rollouts: {skipped_dirty}", flush=True)

    ptr_items: list[dict[str, Any]] = []
    for k in trace_keys:
        if k.startswith("ptr.") and k.endswith(".x_in"):
            pid = k[len("ptr.") : -len(".x_in")]
            ptr_items.append({
                "id": pid,
                "pos": trace_sf.get_tensor(f"ptr.{pid}.pos").long(),
                "z0_final": trace_sf.get_tensor(f"ptr.{pid}.z0_final").float(),
            })

    # Active-vocab F32 slicing (matching trim.rs `ko,en` + all observed target/rollout IDs) cuts GEMM time & RAM by ~45%
    vocab_size = model.embed_w.shape[0]
    active_set: set[int] = set(tok_s.get_added_tokens_decoder().keys())
    common_syms = set("°Ωμ·—–…“”‘’•※₩￦℃℉㎡㎠㎟ℓ±×÷≤≥≠≈")
    for tid, rb in enumerate(s_bytes):
        if tid >= vocab_size:
            continue
        if rb is None:
            active_set.add(tid)
            continue
        try:
            s_tok = rb.decode("utf-8")
        except UnicodeDecodeError:
            active_set.add(tid)
            continue
        if all((ord(ch) < 0x80) or is_hangul_char(ch) or (ch in common_syms) for ch in s_tok):
            active_set.add(tid)
    for r in rollouts:
        active_set.update(int(x) for x in r.get("gen_ids", []) if 0 <= int(x) < vocab_size)
    for seq in traces:
        active_set.update(int(x) for x in seq["z0_ids"].reshape(-1).tolist() if 0 <= int(x) < vocab_size)
        if seq["has_style"].any():
            for r_idx in torch.nonzero(seq["has_style"], as_tuple=False).squeeze(-1).tolist():
                n_c = int(seq["style_n"][r_idx])
                active_set.update(int(x) for x in seq["style_cids"][r_idx, :n_c].tolist() if 0 <= int(x) < vocab_size)

    active_ids = sorted(i for i in active_set if 0 <= i < vocab_size)
    full_to_active = {fid: idx for idx, fid in enumerate(active_ids)}
    for seq in traces:
        seq["tgt_ids"] = torch.tensor([full_to_active[int(u)] for u in seq["tgt_ids"].tolist()], dtype=torch.long)
        seq["z0_ids"] = torch.tensor(
            [[full_to_active[int(u)] for u in row] for row in seq["z0_ids"].tolist()],
            dtype=torch.long,
        )
        if seq["has_style"].any():
            sc = seq["style_cids"].clone()
            for r_idx in torch.nonzero(seq["has_style"], as_tuple=False).squeeze(-1).tolist():
                n_c = int(seq["style_n"][r_idx])
                for ci in range(n_c):
                    sc[r_idx, ci] = full_to_active[int(sc[r_idx, ci])]
            seq["style_cids"] = sc

    idx_tensor = torch.tensor(active_ids, dtype=torch.long)
    model.embed_w = model.embed_w[idx_tensor].contiguous()
    del idx_tensor
    gc.collect()

    styled_cnt = sum(int(t["has_style"].sum()) for t in traces)
    tot_tok_cnt = sum(t["g_len"] for t in traces)
    print(f"[distill] Prepared {len(traces)} sequences ({tot_tok_cnt} toks, {styled_cnt} styled positions) + {len(ptr_items)} ptrs | active_vocab={len(active_ids)}/{vocab_size}", flush=True)

    # Run strict parity gate BEFORE loading any previous LoRA (zero-LoRA weights = exact Zoro-0)
    verify_parity(model, traces, trace_sf)

    if args.init_lora is not None:
        model.load_lora_safetensors(args.init_lora)
        print(f"[distill] Warm-started LoRA from {args.init_lora}", flush=True)

    opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, weight_decay=0.01)
    total_updates = max(1, (len(traces) * args.epochs) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=args.lr * 0.1)

    opt.zero_grad()
    step = 0
    accum = {"style": 0.0, "anchor": 0.0, "sft": 0.0, "noisy": 0.0, "feat": 0.0}
    n_micro = 0
    ptr_idx = 0
    jsd_history: deque[float] = deque(maxlen=2048)

    for ep in range(args.epochs):
        order = list(range(len(traces)))
        rng.shuffle(order)
        for idx in order:
            seq = traces[idx]
            m = compute_sequence_losses_and_backward(
                model,
                seq,
                trace_sf,
                args.stage,
                args.alpha_style,
                args.alpha_anchor,
                args.lam_sft_teacher,
                args.lam_noisy,
                args.gamma_decay,
                args.mu_fkl,
                args.grad_accum,
                jsd_history,
                style_loss_mode=args.style_loss,
                skew_alpha=args.skew_alpha,
                draft_loss_mode=args.draft_loss,
                dpal_rho=args.dpal_rho,
            )

            # Track 4 Pointer feature norm/cosine anchor (`zoro-1`)
            feat_val = 0.0
            if ptr_items and args.lam_feat > 0:
                pt_item = ptr_items[ptr_idx % len(ptr_items)]
                ptr_idx += 1
                px_in = trace_sf.get_tensor(f"ptr.{pt_item['id']}.x_in")
                h_p, _ = model.forward_clean(px_in)
                del px_in
                h_sel = h_p[pt_item["pos"]]
                h_z0 = pt_item["z0_final"]
                cos_loss = (1.0 - F.cosine_similarity(h_sel, h_z0, dim=-1)).mean()
                n_ratio = (h_sel.norm(dim=-1) / h_z0.norm(dim=-1).clamp(min=1e-6)) - 1.0
                loss_feat = cos_loss + 0.1 * n_ratio.pow(2).mean()
                ((args.lam_feat / float(args.grad_accum)) * loss_feat).backward()
                feat_val = float(loss_feat.detach())
                del h_p, h_sel, loss_feat

            for k_m, v_m in m.items():
                accum[k_m] += v_m
            accum["feat"] += feat_val
            n_micro += 1

            if n_micro % args.grad_accum == 0 or (ep == args.epochs - 1 and idx == order[-1]):
                torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0 or step == 1 or step == total_updates:
                    print(
                        f"[ep {ep + 1}/{args.epochs} step {step}/{total_updates}] "
                        f"style={accum['style']/n_micro:.4f} anchor={accum['anchor']/n_micro:.4f} "
                        f"sft={accum['sft']/n_micro:.4f} noisy={accum['noisy']/n_micro:.4f} "
                        f"feat={accum['feat']/n_micro:.5f} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

    stats = model.export_lora_safetensors(args.out_lora)
    print(f"[distill] Exported LoRA: {stats} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
