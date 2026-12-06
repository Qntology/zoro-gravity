"""3-Stage Synthetic Multimodal Distillation for Zoro-1 + EmbeddingGemma-2 + FISHER-small-0723.

Subcommands:
  export-fisher : Export per-row symmetric U8+scale `fisher_stem.safetensors` (~21.5 MB)
                  from original F32 `jiangab/FISHER-small-0723` and verify Rust parity.
  stage1        : Cache frozen FISHER & EmbeddingGemma-2 targets and train `AvBridge`
                  resampler + 768d/256d MRL aligner + spectral anomaly probe (`--resume`).
  stage2        : Train `AvBridge` 2560d soft-token projector against ROCm Zoro-1 oracle
                  phrase embeddings, calibrate norm watchdog `[norm_min, norm_max]`,
                  save `zoro_av_bridge.safetensors` (BF16 weights / F32 scalars; NEVER F16),
                  and verify Rust parity.
  stage3        : Train `jev_av_head.safetensors` (`[256, 2560]` Q/K, initialized from
                  `jev_head.safetensors`) on real ROCm Zoro-1 multimodal hidden states
                  and calibrate logit `scale` around `1/32` for >=0.95 confidence gating.
  eval          : Evaluate `jev_av_head` + `AvBridge` 256d probe across all 7 domains,
                  counterfactual families, forward/reversed option order agreement, and ECE.
  make-oracle-manifest : Create an oracle manifest where `facts` uses `oracle_facts`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

try:
    from vha_flashmask import (
        DEFAULT_DEV_SEED,
        Jev8x32VhaAdapter,
        PerHeadVhaAdapter,
        VhaReparamAdapter,
        assert_no_fp16_tensors,
        solve_ipo_3phase,
        verify_seed_allowed,
    )
except ImportError:  # pragma: no cover - package import fallback
    from scripts.vha_flashmask import (
        DEFAULT_DEV_SEED,
        Jev8x32VhaAdapter,
        PerHeadVhaAdapter,
        VhaReparamAdapter,
        assert_no_fp16_tensors,
        solve_ipo_3phase,
        verify_seed_allowed,
    )

DEFAULT_EG2_SNAP = (
    r"C:\Users\lp\.cache\huggingface\hub\models--google--embeddinggemma-2"
    r"\snapshots\f9972ac22e696a105c482202646979e33e4b5a1e"
)
DEFAULT_FISHER_SNAP = (
    r"C:\Users\lp\.cache\huggingface\hub\models--jiangab--FISHER-small-0723"
    r"\snapshots\1fb316962ebb863d570217b12b40fb0ec1e957c5"
)
DEFAULT_ZORO_DIR = r"C:\Users\lp\AppData\Local\blueprint\models\zoro"
DEFAULT_ZORO_REPO = r"c:\Users\lp\Documents\GitHub\zoro-gravity"
DEFAULT_ZORO_EXTRACT = r"c:\Users\lp\Documents\GitHub\zoro-gravity\target\release\examples\zoro_av_extract.exe"

FISHER_DIM = 384
BRIDGE_DIM = 512
FFN_DIM = 1024
ZORO_DIM = 2560
TEACHER_DIM = 768
PROBE_DIM = 256
NUM_QUERIES = 8
NUM_HEADS = 8
HEAD_DIM = BRIDGE_DIM // NUM_HEADS
MAX_BANDS = 64
NORM_EPS = 1e-6

BAND_WIDTH = 50
SPEC_OFFSET = 3.017344307886898
SPEC_SCALE = 2.1531635155379805 * 2.0
LOG_EPS = 1e-10
MAX_TIME_FRAMES = 1024


def assert_clean_tensors(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Enforces precision guardrail: NO float16 and all values finite."""
    out: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        if v.dtype == torch.float16:
            raise ValueError(f"Precision guardrail violation: tensor '{k}' has forbidden float16 dtype")
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"Non-finite values detected in tensor '{k}'")
        out[k] = v.detach().cpu().contiguous()
    return out


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_zoro_extract(zoro_repo: Path, exe_path: Path, args: list[str], use_rocm_env: bool = True) -> None:
    cmd_line = subprocess.list2cmdline([str(exe_path), *args])
    if use_rocm_env:
        full_cmd = f"call scripts\\rocm-env.bat && {cmd_line}"
        proc = subprocess.run(["cmd", "/c", full_cmd], cwd=str(zoro_repo))
    else:
        proc = subprocess.run([str(exe_path), *args], cwd=str(zoro_repo))
    if proc.returncode != 0:
        raise RuntimeError(f"zoro_av_extract failed (exit={proc.returncode}): {cmd_line}")


def waveform_to_log_spec(samples: np.ndarray, sr: int) -> np.ndarray:
    """Exact replica of `fisher_stem.rs:waveform_to_log_spec`."""
    mean = float(samples.astype(np.float64).mean())
    centered = (samples.astype(np.float64) - mean).astype(np.float32).astype(np.float64)
    n_fft = max(16, (25 * sr) // 1000)
    hop = max(1, (10 * sr) // 1000)
    if len(centered) < n_fft:
        centered = np.pad(centered, (0, n_fft - len(centered)))
    n_frames = 1 + (len(centered) - n_fft) // hop
    half_bins = n_fft // 2 + 1
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / n_fft))
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = centered[idx] * win[None, :]
    mags = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))
    time_frames = max(16, min(n_frames, MAX_TIME_FRAMES))
    freq_bins = max(BAND_WIDTH, half_bins)
    spec = np.zeros((time_frames, freq_bins), dtype=np.float32)
    copy_t = min(n_frames, MAX_TIME_FRAMES)
    log_v = np.log(np.abs(mags[:copy_t, :]) + LOG_EPS)
    spec[:copy_t, :half_bins] = ((log_v + SPEC_OFFSET) / SPEC_SCALE).astype(np.float32)
    return spec


def load_pytorch_fisher(fisher_snap: Path) -> nn.Module:
    pkg = types.ModuleType("fisher_pkg")
    pkg.__path__ = [str(fisher_snap)]
    sys.modules["fisher_pkg"] = pkg
    for sub in ("configuration_fisher", "base", "images", "modules", "modeling_fisher"):
        sp = importlib.util.spec_from_file_location(f"fisher_pkg.{sub}", fisher_snap / f"{sub}.py")
        assert sp is not None and sp.loader is not None
        mod = importlib.util.module_from_spec(sp)
        sys.modules[f"fisher_pkg.{sub}"] = mod
        sp.loader.exec_module(mod)

    cfg_raw = json.loads((fisher_snap / "config.json").read_text(encoding="utf-8"))
    cfg_cls = sys.modules["fisher_pkg.configuration_fisher"].FISHERConfig
    drop_keys = {"architectures", "auto_map", "model_type", "transformers_version"}
    f_cfg = cfg_cls(**{k: v for k, v in cfg_raw.items() if k not in drop_keys})
    fisher = sys.modules["fisher_pkg.modeling_fisher"].FISHER(f_cfg)

    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(fisher_snap / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k.removeprefix("model.")] = f.get_tensor(k)
    fisher.load_state_dict(sd, strict=True)
    fisher.eval()
    return fisher


@torch.no_grad()
def fisher_encode_waveform(
    fisher: nn.Module,
    samples: np.ndarray,
    sr: int,
    band_range: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(band_indices [nb], features [nb, 384])` matching `FisherStem::encode_waveform`."""
    spec = waveform_to_log_spec(samples, sr)
    num_band = spec.shape[1] // BAND_WIDTH
    x = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)  # [1, 1, T, F]
    feat = fisher.extract_features(x)  # [1, num_band * 384]
    all_bands = feat.reshape(num_band, FISHER_DIM).cpu().numpy().astype(np.float32)
    if band_range is not None:
        lo = min(int(band_range[0]), max(0, num_band - 1))
        hi = max(lo + 1, min(int(band_range[1]), num_band))
        b_idx = np.arange(lo, hi, dtype=np.int64)
    else:
        b_idx = np.arange(0, min(num_band, 128), dtype=np.int64)
    return b_idx, all_bands[b_idx]


def quantize_rowwise_u8(w: torch.Tensor, shrinkage_mse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric uint8+128 quantization matching `fisher_stem.rs:408-423` with optional KernelQuant `alpha*` shrinkage."""
    orig_shape = w.shape
    w2 = w.float().reshape(orig_shape[0], -1)
    max_abs = w2.abs().amax(dim=1).clamp(min=1e-12)
    scales = (max_abs / 127.0).to(torch.float32)
    if shrinkage_mse:
        best_s = scales.clone()
        best_err = ((torch.clamp(torch.round(w2 / scales.unsqueeze(1)), -127, 127) * scales.unsqueeze(1)) - w2).pow(2).sum(dim=1)
        for alpha in (0.97, 0.94, 0.91, 0.88, 0.85):
            cand_s = scales * alpha
            cand_q = torch.clamp(torch.round(w2 / cand_s.unsqueeze(1)), -127, 127)
            cand_err = ((cand_q * cand_s.unsqueeze(1)) - w2).pow(2).sum(dim=1)
            better = cand_err < best_err
            best_s = torch.where(better, cand_s, best_s)
            best_err = torch.where(better, cand_err, best_err)
        scales = best_s
    q = torch.clamp(torch.round(w2 / scales.unsqueeze(1)), -127, 127).to(torch.int32) + 128
    return q.to(torch.uint8).reshape(orig_shape).contiguous(), scales.contiguous()


def cmd_export_fisher(args: argparse.Namespace) -> None:
    fisher_snap = Path(args.fisher_snap)
    src_path = fisher_snap / "model.safetensors"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    q8_targets = {"model.modality_encoders.IMAGE.local_encoder.proj.weight"}
    for i in range(12):
        for leaf in ("attn.qkv.weight", "attn.proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"):
            q8_targets.add(f"model.blocks.{i}.{leaf}")

    exported: dict[str, torch.Tensor] = {}
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k in q8_targets:
                q, s = quantize_rowwise_u8(t)
                exported[k] = q
                exported[f"{k}.scale"] = s
            else:
                exported[k] = t.to(torch.float32).contiguous()

    save_file(assert_clean_tensors(exported), str(out_path))
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[export-fisher] wrote {len(exported)} tensors to {out_path} ({size_mb:.2f} MiB)")

    if args.verify_wav:
        wav_p = Path(args.verify_wav)
        samples = np.frombuffer(wav_p.read_bytes(), dtype="<f4")
        fisher = load_pytorch_fisher(fisher_snap)
        _, pt_bands = fisher_encode_waveform(fisher, samples, args.verify_sr, None)

        for label, fpath, cos_min, diff_max in [
            ("F32-orig", src_path, 0.99995, 2e-4),
            ("U8-quant", out_path, 0.999, 1e-2),
        ]:
            tmp_json = out_path.parent / f"parity_{label}.json"
            run_zoro_extract(
                Path(args.zoro_repo),
                Path(args.zoro_extract),
                [
                    "parity",
                    "--fisher",
                    str(fpath),
                    "--wav",
                    str(wav_p),
                    "--sr",
                    str(args.verify_sr),
                    "--out",
                    str(tmp_json),
                ],
                use_rocm_env=True,
            )
            rj = json.loads(tmp_json.read_text(encoding="utf-8"))
            rs_bands = np.array([b["vec"] for b in rj["bands"]], dtype=np.float32)
            diff = float(np.abs(pt_bands - rs_bands).max())
            cos = np.sum(pt_bands * rs_bands, axis=1) / (
                np.linalg.norm(pt_bands, axis=1) * np.linalg.norm(rs_bands, axis=1) + 1e-12
            )
            min_cos = float(cos.min())
            print(
                f"  [parity {label}] max_abs_diff={diff:.6e}, min_cos={min_cos:.6f}, rust_fisher_ms={rj['fisher_ms']:.2f}"
            )
            if min_cos < cos_min or diff > diff_max:
                raise RuntimeError(
                    f"FISHER {label} parity failed: diff={diff} (limit {diff_max}), min_cos={min_cos} (limit {cos_min})"
                )


class AvBridgeModule(nn.Module):
    """PyTorch exact mirror of `zoro-model/src/av_bridge.rs` with Virtual-Q Subgroup Sharing VHA."""

    def __init__(
        self,
        num_queries: int = NUM_QUERIES,
        use_vha: bool = False,
        vha_delta: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.h_q_phys = NUM_HEADS // 2
        self.g_q = 2
        self.vha: VhaReparamAdapter | PerHeadVhaAdapter | None = (
            VhaReparamAdapter(h_q_phys=self.h_q_phys, h_kv=self.g_q, head_dim=HEAD_DIM, post_rank=2, delta=vha_delta)
            if use_vha
            else None
        )
        self.queries = nn.Parameter(torch.randn(num_queries, BRIDGE_DIM) * 0.02)
        self.in_proj = nn.Linear(FISHER_DIM, BRIDGE_DIM)
        self.in_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        self.band_pos_embed = nn.Parameter(torch.randn(MAX_BANDS, BRIDGE_DIM) * 0.02)
        self.slot_embed = nn.Parameter(torch.randn(2, BRIDGE_DIM) * 0.02)

        self.q_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        self.kv_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        if use_vha:
            self.q_proj_phys: nn.Linear | None = nn.Linear(BRIDGE_DIM, self.h_q_phys * HEAD_DIM)
            self.q_proj: nn.Linear | None = None
        else:
            self.q_proj_phys = None
            self.q_proj = nn.Linear(BRIDGE_DIM, BRIDGE_DIM)
        # Keep K/V full rank `[512, 512]` (zero KV collapse).
        self.k_proj = nn.Linear(BRIDGE_DIM, BRIDGE_DIM)
        self.v_proj = nn.Linear(BRIDGE_DIM, BRIDGE_DIM)
        self.o_proj = nn.Linear(BRIDGE_DIM, BRIDGE_DIM)

        self.ffn_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        self.ffn_fc1 = nn.Linear(BRIDGE_DIM, FFN_DIM)
        self.ffn_fc2 = nn.Linear(FFN_DIM, BRIDGE_DIM)

        self.align_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        self.align_fc1 = nn.Linear(BRIDGE_DIM, TEACHER_DIM)
        self.align_fc2 = nn.Linear(TEACHER_DIM, TEACHER_DIM)

        self.probe_w = nn.Parameter(torch.zeros(PROBE_DIM))
        self.probe_b = nn.Parameter(torch.zeros(1))
        self.register_buffer("normal_proto_256", F.normalize(torch.ones(PROBE_DIM), p=2, dim=0))

        self.proj_norm = nn.LayerNorm(BRIDGE_DIM, eps=NORM_EPS)
        self.proj_fc1 = nn.Linear(BRIDGE_DIM, FFN_DIM)
        self.proj_fc2 = nn.Linear(FFN_DIM, ZORO_DIM)
        self.out_rms_weight = nn.Parameter(torch.ones(ZORO_DIM) * 0.03)
        self.register_buffer("norm_min", torch.tensor([0.05], dtype=torch.float32))
        self.register_buffer("norm_max", torch.tensor([50.0], dtype=torch.float32))

    def encode_bands_batch(
        self,
        feats: torch.Tensor,  # [B, nb, 384]
        band_idx: torch.Tensor,  # [B, nb]
        slot_idx: int = 0,
        key_mask: torch.Tensor | None = None,  # [B, nb] bool, True = valid
    ) -> dict[str, torch.Tensor]:
        B, nb, _ = feats.shape
        b_clamped = band_idx.clamp(min=0, max=MAX_BANDS - 1)
        proj = self.in_proj(feats) + self.band_pos_embed[b_clamped] + self.slot_embed[slot_idx].view(1, 1, BRIDGE_DIM)
        kv_raw = self.in_norm(proj)

        qn = self.q_norm(self.queries).unsqueeze(0).expand(B, -1, -1)  # [B, ka, 512]
        kn = self.kv_norm(kv_raw)  # [B, nb, 512]

        if isinstance(self.vha, VhaReparamAdapter) and self.q_proj_phys is not None:
            q_phys = self.q_proj_phys(qn).view(B, self.num_queries, self.h_q_phys, HEAD_DIM)
            q_heads = self.vha.expand_query_before_norm(q_phys)
        else:
            assert self.q_proj is not None
            q_heads = self.q_proj(qn).view(B, self.num_queries, NUM_HEADS, HEAD_DIM)
            if self.vha is not None:
                q_heads = self.vha.expand_query_before_norm(q_heads)
        q = q_heads.transpose(1, 2)
        k = self.k_proj(kn).view(B, nb, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(kn).view(B, nb, NUM_HEADS, HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(HEAD_DIM)  # [B, 8, ka, nb]
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.view(B, 1, 1, nb), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx_heads = torch.matmul(attn, v).transpose(1, 2).contiguous()
        if self.vha is not None:
            ctx_heads = self.vha.mix_heads(ctx_heads)
        ctx = ctx_heads.reshape(B, self.num_queries, BRIDGE_DIM)

        z = self.queries.unsqueeze(0) + self.o_proj(ctx)
        z = z + self.ffn_fc2(F.gelu(self.ffn_fc1(self.ffn_norm(z)), approximate="none"))

        pooled = z.mean(dim=1)  # [B, 512]
        align_in = self.align_norm(pooled)
        align_raw = self.align_fc2(F.gelu(self.align_fc1(align_in), approximate="none"))
        emb_768 = F.normalize(align_raw, p=2, dim=-1)
        emb_256 = F.normalize(align_raw[:, :PROBE_DIM], p=2, dim=-1)
        anomaly_logit = (emb_256 * self.probe_w.unsqueeze(0)).sum(dim=-1) + self.probe_b.squeeze(0)
        spectral_residual = 1.0 - (emb_256 * self.normal_proto_256.unsqueeze(0)).sum(dim=-1)

        praw = self.proj_fc2(F.gelu(self.proj_fc1(self.proj_norm(z)), approximate="none"))
        rms = torch.sqrt((praw * praw).mean(dim=-1, keepdim=True) + NORM_EPS)
        soft_tokens = (praw / rms) * self.out_rms_weight.view(1, 1, ZORO_DIM)

        return {
            "z": z,
            "emb_768": emb_768,
            "emb_256": emb_256,
            "anomaly_logit": anomaly_logit,
            "spectral_residual": spectral_residual,
            "soft_tokens": soft_tokens,
        }

    @torch.no_grad()
    def enable_vha_from_pretrained(self, vha_delta: float = 0.15) -> "AvBridgeModule":
        """Attaches zero-drift per-head VHA adapter onto full-rank `q_proj` after `from_safetensors`."""
        if self.q_proj is None:
            raise RuntimeError("enable_vha_from_pretrained requires initialized full q_proj")
        self.vha = PerHeadVhaAdapter(
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            post_rank=max(1, NUM_HEADS // 2),
            premix_alpha=0.0,
            delta=vha_delta,
        )
        return self

    @torch.no_grad()
    def absorb_vha_inplace(self) -> "AvBridgeModule":
        """Folds offline VHA Premix/Postmix factors into `q_proj` & `o_proj` in F64 with zero inference overhead."""
        if self.vha is None:
            return self
        if self.q_proj_phys is not None:
            w_q_abs, b_q_abs = self.vha.merge_q_weight_out_in(self.q_proj_phys.weight.data, self.q_proj_phys.bias.data)
            self.q_proj = nn.Linear(BRIDGE_DIM, BRIDGE_DIM).to(w_q_abs.device)
            self.q_proj.weight.data.copy_(w_q_abs)
            if b_q_abs is not None:
                self.q_proj.bias.data.copy_(b_q_abs)
            self.q_proj_phys = None
        else:
            assert self.q_proj is not None
            w_q_abs, b_q_abs = self.vha.merge_q_weight_out_in(self.q_proj.weight.data, self.q_proj.bias.data)
            self.q_proj.weight.data.copy_(w_q_abs)
            if b_q_abs is not None:
                self.q_proj.bias.data.copy_(b_q_abs)
        w_o_abs = self.vha.absorb_o_weight_out_in(self.o_proj.weight.data)
        self.o_proj.weight.data.copy_(w_o_abs)
        self.vha = None
        return self

    def export_safetensors_dict(self, linear_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        if linear_dtype == torch.float16:
            raise ValueError("linear_dtype cannot be float16")
        linear_weights = {
            "in_proj.weight",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "ffn_fc1.weight",
            "ffn_fc2.weight",
            "align_fc1.weight",
            "align_fc2.weight",
            "proj_fc1.weight",
            "proj_fc2.weight",
        }
        absorbed_overrides: dict[str, torch.Tensor] = {}
        if self.vha is not None:
            with torch.no_grad():
                q_src = self.q_proj_phys if self.q_proj_phys is not None else self.q_proj
                assert q_src is not None
                wq_a, bq_a = self.vha.merge_q_weight_out_in(q_src.weight.data, q_src.bias.data)
                wo_a = self.vha.absorb_o_weight_out_in(self.o_proj.weight.data)
                absorbed_overrides["q_proj.weight"] = wq_a
                if bq_a is not None:
                    absorbed_overrides["q_proj.bias"] = bq_a
                absorbed_overrides["o_proj.weight"] = wo_a
        sd = self.state_dict()
        out: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(("vha.", "q_proj_phys.")):
                continue
            src = absorbed_overrides.get(k, v)
            out_key = "probe.weight" if k == "probe_w" else ("probe.bias" if k == "probe_b" else k)
            if out_key in linear_weights:
                out[out_key] = src.detach().cpu().to(linear_dtype).contiguous()
            else:
                out[out_key] = src.detach().cpu().to(torch.float32).contiguous()
        for qk in ("q_proj.weight", "q_proj.bias"):
            if qk not in out and qk in absorbed_overrides:
                t = absorbed_overrides[qk].detach().cpu()
                out[qk] = (t.to(linear_dtype) if qk in linear_weights else t.to(torch.float32)).contiguous()
        return assert_no_fp16_tensors(assert_clean_tensors(out))

    @classmethod
    def from_safetensors(cls, path: Path) -> "AvBridgeModule":
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.dtype == torch.float16:
                    raise ValueError(f"float16 forbidden in {k}")
                tensors["probe_w" if k == "probe.weight" else ("probe_b" if k == "probe.bias" else k)] = t.float()
        ka = tensors["queries"].shape[0]
        m = cls(num_queries=ka)
        m.load_state_dict(tensors, strict=True)
        return m


def collate_fisher_batch(
    rows: list[dict[str, Any]],
    fisher_cache: dict[str, torch.Tensor],
    use_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads variable band counts `[B, max_nb, 384]` + `band_idx` + `valid_mask`."""
    feats_list: list[torch.Tensor] = []
    idx_list: list[torch.Tensor] = []
    suffix = "ref" if use_ref else "cur"
    bsuffix = "ref_bands" if use_ref else "bands"
    for r in rows:
        sid = r["id"]
        fk = f"{sid}.{suffix}" if f"{sid}.{suffix}" in fisher_cache else f"{sid}.cur"
        bk = f"{sid}.{bsuffix}" if f"{sid}.{bsuffix}" in fisher_cache else f"{sid}.bands"
        feats_list.append(fisher_cache[fk].float())
        idx_list.append(fisher_cache[bk].long())
    max_nb = max(x.shape[0] for x in feats_list)
    B = len(rows)
    feats = torch.zeros(B, max_nb, FISHER_DIM, dtype=torch.float32)
    bidx = torch.zeros(B, max_nb, dtype=torch.long)
    mask = torch.zeros(B, max_nb, dtype=torch.bool)
    for i, (ft, bi) in enumerate(zip(feats_list, idx_list)):
        nb = ft.shape[0]
        feats[i, :nb] = ft
        bidx[i, :nb] = bi
        mask[i, :nb] = True
    return feats, bidx, mask


def cache_fisher_and_eg2(
    manifests: list[Path],
    cache_dir: Path,
    fisher_snap: Path,
    eg2_snap: Path,
    eg2_soft_tokens: int,
    eg2_dtype: str,
    eg2_threads: int,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for mp in manifests:
        rows.extend(read_manifest(mp))

    fisher_cache_path = cache_dir / "fisher_cache.safetensors"
    eg2_cache_path = cache_dir / "eg2_cache.safetensors"

    fisher_tensors: dict[str, torch.Tensor] = {}
    if fisher_cache_path.exists():
        with safe_open(str(fisher_cache_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                fisher_tensors[k] = f.get_tensor(k)

    missing_fisher = [r for r in rows if f"{r['id']}.cur" not in fisher_tensors]
    if missing_fisher:
        print(f"[stage1] Extracting frozen FISHER features for {len(missing_fisher)} waveforms...")
        fisher = load_pytorch_fisher(fisher_snap)
        t0 = time.perf_counter()
        for r in missing_fisher:
            sid = r["id"]
            sr = int(r.get("sample_rate", 100_000))
            br = r.get("band_range")
            wav = np.frombuffer(Path(r["wav_path"]).read_bytes(), dtype="<f4")
            b_idx, feats = fisher_encode_waveform(fisher, wav, sr, br)
            fisher_tensors[f"{sid}.cur"] = torch.from_numpy(feats)
            fisher_tensors[f"{sid}.bands"] = torch.from_numpy(b_idx)
            if r.get("ref_wav_path"):
                rw = np.frombuffer(Path(r["ref_wav_path"]).read_bytes(), dtype="<f4")
                rb_idx, rfeats = fisher_encode_waveform(fisher, rw, sr, br)
                fisher_tensors[f"{sid}.ref"] = torch.from_numpy(rfeats)
                fisher_tensors[f"{sid}.ref_bands"] = torch.from_numpy(rb_idx)
        save_file(assert_clean_tensors(fisher_tensors), str(fisher_cache_path))
        print(f"[stage1] Cached FISHER features in {time.perf_counter()-t0:.1f}s -> {fisher_cache_path}")

    eg2_tensors: dict[str, torch.Tensor] = {}
    if eg2_cache_path.exists():
        with safe_open(str(eg2_cache_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                eg2_tensors[k] = f.get_tensor(k)

    # Extract frozen EmbeddingGemma-2 teacher targets for all train+val+test rows if missing.
    missing_eg2 = [r for r in rows if f"{r['id']}.emb_768" not in eg2_tensors]
    if missing_eg2:
        from transformers import AutoModel, AutoProcessor

        dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16}
        if eg2_dtype not in dtype_map:
            raise ValueError(f"Forbidden EG2 dtype: {eg2_dtype} (only float32/bfloat16)")
        dt = dtype_map[eg2_dtype]
        torch.set_num_threads(eg2_threads)
        print(
            f"[stage1] Extracting frozen EmbeddingGemma-2 ({eg2_dtype}, soft_tokens={eg2_soft_tokens}) "
            f"teacher targets for {len(missing_eg2)} samples..."
        )
        processor = AutoProcessor.from_pretrained(str(eg2_snap), local_files_only=True)
        model = AutoModel.from_pretrained(str(eg2_snap), local_files_only=True, dtype=dt)
        model.eval()

        t_start = time.perf_counter()
        for idx, r in enumerate(missing_eg2, 1):
            sid = r["id"]
            img = Image.open(r["image_path"]).convert("RGB")
            aud16 = np.frombuffer(Path(r["aud16_path"]).read_bytes(), dtype="<f4").copy()
            text = f"<|image|><|audio|>{r['eg2_prefix']} {r['symptom_phrase']}"
            inp = processor(
                text=text,
                images=[img],
                audio=[aud16],
                images_kwargs={"max_soft_tokens": eg2_soft_tokens},
                return_tensors="pt",
            )
            casted = {
                k: (v.to(dtype=dt) if hasattr(v, "is_floating_point") and v.is_floating_point() else v)
                for k, v in inp.items()
            }
            with torch.no_grad():
                out = model(**casted)
            lhs = out.last_hidden_state.float()
            mask = casted["attention_mask"].unsqueeze(-1).float()
            pooled = (lhs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            e768 = F.normalize(pooled, p=2, dim=-1).squeeze(0).float()
            e256 = F.normalize(pooled[:, :PROBE_DIM], p=2, dim=-1).squeeze(0).float()
            if not (torch.isfinite(e768).all() and torch.isfinite(e256).all()):
                raise RuntimeError(f"Non-finite EG2 output on {sid}")
            eg2_tensors[f"{sid}.emb_768"] = e768
            eg2_tensors[f"{sid}.emb_256"] = e256
            if idx % 50 == 0 or idx == len(missing_eg2):
                elapsed = time.perf_counter() - t_start
                rate = elapsed / idx
                eta = rate * (len(missing_eg2) - idx)
                print(f"  [eg2] {idx}/{len(missing_eg2)} ({rate:.2f}s/smp, ETA {eta:.0f}s)", flush=True)
                save_file(assert_clean_tensors(eg2_tensors), str(eg2_cache_path))
        del model

    return rows, fisher_tensors, eg2_tensors


def compute_normal_proto(bridge: AvBridgeModule, train_rows: list[dict[str, Any]], fisher_cache: dict[str, torch.Tensor]) -> torch.Tensor:
    normal_rows = [r for r in train_rows if int(r["label_anomaly"]) == 0]
    with torch.no_grad():
        feats, bidx, mask = collate_fisher_batch(normal_rows, fisher_cache)
        out = bridge.encode_bands_batch(feats, bidx, slot_idx=0, key_mask=mask)
        proto = F.normalize(out["emb_256"].mean(dim=0), p=2, dim=0)
    return proto


def eval_stage1_probe(bridge: AvBridgeModule, rows: list[dict[str, Any]], fisher_cache: dict[str, torch.Tensor], eg2_cache: dict[str, torch.Tensor]) -> dict[str, float]:
    bridge.eval()
    with torch.no_grad():
        feats, bidx, mask = collate_fisher_batch(rows, fisher_cache)
        out = bridge.encode_bands_batch(feats, bidx, slot_idx=0, key_mask=mask)
        y768 = torch.stack([eg2_cache[f"{r['id']}.emb_768"] for r in rows])
        y256 = torch.stack([eg2_cache[f"{r['id']}.emb_256"] for r in rows])
        cos768 = float((out["emb_768"] * y768).sum(dim=-1).mean().item())
        cos256 = float((out["emb_256"] * y256).sum(dim=-1).mean().item())
        probs = torch.sigmoid(out["anomaly_logit"]).numpy()
        resids = out["spectral_residual"].numpy()
        labels = np.array([int(r["label_anomaly"]) for r in rows], dtype=np.int64)
        acc = float(((probs >= 0.5).astype(np.int64) == labels).mean())
        anom_res = float(resids[labels == 1].mean()) if (labels == 1).any() else 0.0
        norm_res = float(resids[labels == 0].mean()) if (labels == 0).any() else 0.0
        # Exact ROC AUC
        pos_scores = probs[labels == 1]
        neg_scores = probs[labels == 0]
        auroc = float(((pos_scores[:, None] > neg_scores[None, :]) + 0.5 * (pos_scores[:, None] == neg_scores[None, :])).mean()) if len(pos_scores) and len(neg_scores) else 0.0
    return {
        "cos768": cos768,
        "cos256": cos256,
        "anom_acc": acc,
        "anom_auroc": auroc,
        "norm_residual": norm_res,
        "anom_residual": anom_res,
        "residual_gap": anom_res - norm_res,
    }


def cmd_stage1(args: argparse.Namespace) -> None:
    verify_seed_allowed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifests = [Path(m) for m in args.manifests]
    rows, fisher_cache, eg2_cache = cache_fisher_and_eg2(
        manifests,
        Path(args.cache_dir),
        Path(args.fisher_snap),
        Path(args.eg2_snap),
        args.eg2_soft_tokens,
        args.eg2_dtype,
        args.eg2_threads,
    )
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    arch_list = sorted({r["archetype"] for r in rows})
    arch_to_id = {a: i for i, a in enumerate(arch_list)}
    prev_map = {r["id"]: r for r in train_rows}

    verify_seed_allowed(getattr(args, "seed", DEFAULT_DEV_SEED), bool(getattr(args, "release_seal", False)))
    use_vha = bool(getattr(args, "use_vha", False))
    vha_delta = float(getattr(args, "vha_delta", 0.15))
    if args.resume:
        bridge = AvBridgeModule.from_safetensors(Path(args.resume))
        if use_vha:
            bridge.enable_vha_from_pretrained(vha_delta=vha_delta)
        print(f"[stage1] Resumed AvBridge from {args.resume}")
    else:
        bridge = AvBridgeModule(num_queries=NUM_QUERIES, use_vha=use_vha, vha_delta=vha_delta)

    # Trainable Stage 1 parameters (resampler + aligner + anomaly probe)
    s1_params = [
        p
        for n, p in bridge.named_parameters()
        if not n.startswith(("proj_", "out_rms_weight"))
    ]
    opt = torch.optim.AdamW(s1_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = -1e9
    best_sd: dict[str, torch.Tensor] | None = None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        bridge.train()
        perm = np.random.permutation(len(train_rows))
        tot_loss = 0.0
        n_batches = 0
        for start in range(0, len(train_rows), args.batch_size):
            batch = [train_rows[i] for i in perm[start : start + args.batch_size]]
            feats, bidx, mask = collate_fisher_batch(batch, fisher_cache)

            # Augmentation: band dropout (only when nb > 2) & light Gaussian feature noise
            with torch.no_grad():
                drop = (torch.rand_like(mask.float()) > 0.10)
                for row_i in range(mask.shape[0]):
                    cand = mask[row_i] & drop[row_i]
                    if cand.sum().item() >= 2:
                        mask[row_i] = cand
                feats = feats + torch.randn_like(feats) * 0.015

            out = bridge.encode_bands_batch(feats, bidx, slot_idx=0, key_mask=mask)
            y768 = torch.stack([eg2_cache[f"{r['id']}.emb_768"] for r in batch])
            y256 = torch.stack([eg2_cache[f"{r['id']}.emb_256"] for r in batch])
            labels = torch.tensor([float(r["label_anomaly"]) for r in batch], dtype=torch.float32)
            a_ids = torch.tensor([arch_to_id[r["archetype"]] for r in batch], dtype=torch.long)

            loss_768 = (1.0 - (out["emb_768"] * y768).sum(dim=-1)).mean() + 0.5 * F.mse_loss(out["emb_768"], y768)
            loss_256 = (1.0 - (out["emb_256"] * y256).sum(dim=-1)).mean() + 0.5 * F.mse_loss(out["emb_256"], y256)
            loss_bce = F.binary_cross_entropy_with_logits(out["anomaly_logit"], labels)

            # Supervised contrastive loss over emb_256 so counterfactual twins separate cleanly
            sim = torch.matmul(out["emb_256"], out["emb_256"].T) / 0.12
            same = (a_ids[:, None] == a_ids[None, :]).float()
            eye = torch.eye(len(batch))
            pos_mask = same * (1.0 - eye)
            neg_mask = 1.0 - eye
            if pos_mask.sum() > 0:
                exp_sim = torch.exp(sim - sim.max(dim=-1, keepdim=True).values.detach()) * neg_mask
                log_prob = sim - torch.log(exp_sim.sum(dim=-1, keepdim=True).clamp(min=1e-9)) - sim.max(dim=-1, keepdim=True).values.detach()
                # stable InfoNCE log_softmax
                logits_masked = sim.masked_fill(eye.bool(), -1e9)
                log_sm = F.log_softmax(logits_masked, dim=-1)
                valid_rows = pos_mask.sum(dim=-1) > 0
                loss_supcon = -((log_sm * pos_mask).sum(dim=-1)[valid_rows] / pos_mask.sum(dim=-1)[valid_rows]).mean()
            else:
                loss_supcon = torch.tensor(0.0)

            # Temporal trajectory alignment for chained samples (`prev_id` in same train split)
            loss_delta = torch.tensor(0.0)
            delta_pairs = [(i, r["prev_id"]) for i, r in enumerate(batch) if r.get("prev_id") and r["prev_id"] in prev_map]
            if delta_pairs:
                idxs = [p[0] for p in delta_pairs]
                prows = [prev_map[p[1]] for p in delta_pairs]
                pfeats, pbidx, pmask = collate_fisher_batch(prows, fisher_cache)
                pout = bridge.encode_bands_batch(pfeats, pbidx, slot_idx=0, key_mask=pmask)
                cur_slots = bridge.encode_bands_batch(feats[idxs], bidx[idxs], slot_idx=1, key_mask=mask[idxs])
                pred_d = F.normalize(cur_slots["emb_768"] - pout["emb_768"], p=2, dim=-1)
                py768 = torch.stack([eg2_cache[f"{r['id']}.emb_768"] for r in prows])
                targ_d = F.normalize(y768[idxs] - py768, p=2, dim=-1)
                loss_delta = (1.0 - (pred_d * targ_d).sum(dim=-1)).mean()

            loss = 1.2 * loss_768 + 1.0 * loss_256 + 1.5 * loss_bce + 0.6 * loss_supcon + 0.3 * loss_delta
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 2.0)
            opt.step()
            if bridge.vha is not None:
                bridge.vha.clip_spectrum_()
            tot_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            bridge.normal_proto_256.copy_(compute_normal_proto(bridge, train_rows, fisher_cache))
            vm = eval_stage1_probe(bridge, val_rows, fisher_cache, eg2_cache)
            score = vm["anom_auroc"] + vm["cos256"] + 0.5 * vm["residual_gap"]
            print(
                f"  [s1 ep {epoch:03d}] loss={tot_loss/max(1,n_batches):.4f} "
                f"val_cos768={vm['cos768']:.4f} cos256={vm['cos256']:.4f} "
                f"acc={vm['anom_acc']:.4f} auroc={vm['anom_auroc']:.4f} "
                f"res_gap={vm['residual_gap']:.4f}"
            )
            if score >= best_score:
                best_score = score
                best_sd = {k: v.clone() for k, v in bridge.state_dict().items()}

    if best_sd is not None:
        bridge.load_state_dict(best_sd)
    bridge.normal_proto_256.copy_(compute_normal_proto(bridge, train_rows, fisher_cache))
    save_file(bridge.export_safetensors_dict(linear_dtype=torch.float32), str(out_path))
    print(f"[stage1] Saved Stage-1 checkpoint to {out_path}")


def load_oracle_or_student_caches(paths: list[Path]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for p in paths:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def cmd_stage2(args: argparse.Namespace) -> None:
    verify_seed_allowed(args.seed, bool(getattr(args, "release_seal", False)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifests = [Path(m) for m in args.manifests]
    rows: list[dict[str, Any]] = []
    for mp in manifests:
        rows.extend(read_manifest(mp))

    fisher_cache = load_oracle_or_student_caches([Path(p) for p in args.fisher_caches])
    eg2_cache = load_oracle_or_student_caches([Path(p) for p in args.eg2_caches])
    oracle_cache = load_oracle_or_student_caches([Path(p) for p in args.oracle_caches])

    bridge = AvBridgeModule.from_safetensors(Path(args.stage1_ckpt))
    if getattr(args, "use_vha", False):
        bridge.enable_vha_from_pretrained(vha_delta=float(getattr(args, "vha_delta", 0.15)))
    rms_mean = float(oracle_cache["token_embd_rms_mean"].float().mean().item())
    norm_mean = float(oracle_cache["token_embd_norm_mean"].float().mean().item())
    if not args.resume_proj:
        with torch.no_grad():
            bridge.out_rms_weight.fill_(rms_mean)

    train_rows = [r for r in rows if r["split"] == "train" and f"{r['id']}.phrase_emb" in oracle_cache]
    val_rows = [r for r in rows if r["split"] == "val" and f"{r['id']}.phrase_emb" in oracle_cache]
    arch_list = sorted({r["archetype"] for r in rows})
    arch_to_id = {a: i for i, a in enumerate(arch_list)}

    proj_params = [p for n, p in bridge.named_parameters() if n.startswith(("proj_", "out_rms_weight"))]
    stem_params = [p for n, p in bridge.named_parameters() if not n.startswith(("proj_", "out_rms_weight"))]
    opt = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": args.lr},
            {"params": stem_params, "lr": args.lr * 0.1},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val = 1e9
    best_sd: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        bridge.train()
        perm = np.random.permutation(len(train_rows))
        tot = 0.0
        nb_steps = 0
        for start in range(0, len(train_rows), args.batch_size):
            batch = [train_rows[i] for i in perm[start : start + args.batch_size]]
            feats, bidx, mask = collate_fisher_batch(batch, fisher_cache)
            out = bridge.encode_bands_batch(feats, bidx, slot_idx=0, key_mask=mask)

            soft = out["soft_tokens"]  # [B, 8, 2560]
            soft_pool = soft.mean(dim=1)  # [B, 2560]
            phrase = torch.stack([oracle_cache[f"{r['id']}.phrase_emb"].float() for r in batch])
            y768 = torch.stack([eg2_cache[f"{r['id']}.emb_768"].float() for r in batch])
            y256 = torch.stack([eg2_cache[f"{r['id']}.emb_256"].float() for r in batch])
            labels = torch.tensor([float(r["label_anomaly"]) for r in batch], dtype=torch.float32)
            a_ids = torch.tensor([arch_to_id[r["archetype"]] for r in batch], dtype=torch.long)

            sp_norm = F.normalize(soft_pool, p=2, dim=-1)
            ph_norm = F.normalize(phrase, p=2, dim=-1)
            loss_cos = (1.0 - (sp_norm * ph_norm).sum(dim=-1)).mean()
            loss_mse = F.mse_loss(soft_pool, phrase)
            tok_norms = soft.norm(dim=-1)  # [B, 8]
            loss_norm = ((tok_norms - norm_mean) ** 2).mean()

            # Token diversity across the K_a queries so slots don't collapse to identical vectors
            sn_q = F.normalize(soft, p=2, dim=-1)  # [B, 8, 2560]
            gram = torch.matmul(sn_q, sn_q.transpose(-1, -2))
            eye_q = torch.eye(NUM_QUERIES).unsqueeze(0)
            loss_div = ((gram * (1.0 - eye_q)) ** 2).mean()

            # Supervised contrastive loss on pooled 2560d soft tokens so Zoro-1 sees sharp archetype separation
            logits_arch = torch.matmul(sp_norm, sp_norm.T) / 0.12
            same = (a_ids[:, None] == a_ids[None, :]).float()
            eye_b = torch.eye(len(batch))
            pos_mask = same * (1.0 - eye_b)
            if pos_mask.sum() > 0:
                log_sm = F.log_softmax(logits_arch.masked_fill(eye_b.bool(), -1e9), dim=-1)
                valid_rows = pos_mask.sum(dim=-1) > 0
                loss_arch = -((log_sm * pos_mask).sum(dim=-1)[valid_rows] / pos_mask.sum(dim=-1)[valid_rows]).mean()
            else:
                loss_arch = torch.tensor(0.0)

            # Retain Stage 1 teacher alignment + probe accuracy
            loss_s1 = (
                (1.0 - (out["emb_768"] * y768).sum(dim=-1)).mean()
                + (1.0 - (out["emb_256"] * y256).sum(dim=-1)).mean()
                + F.binary_cross_entropy_with_logits(out["anomaly_logit"], labels)
            )

            loss = 1.5 * loss_cos + 0.5 * loss_mse + 0.2 * loss_norm + 0.2 * loss_div + 0.8 * loss_arch + 0.4 * loss_s1
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 2.0)
            opt.step()
            if bridge.vha is not None:
                bridge.vha.clip_spectrum_()
            tot += float(loss.item())
            nb_steps += 1

        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            bridge.eval()
            with torch.no_grad():
                vfeats, vbidx, vmask = collate_fisher_batch(val_rows, fisher_cache)
                vout = bridge.encode_bands_batch(vfeats, vbidx, slot_idx=0, key_mask=vmask)
                vsoft = vout["soft_tokens"].mean(dim=1)
                vph = torch.stack([oracle_cache[f"{r['id']}.phrase_emb"].float() for r in val_rows])
                vcos = float((F.normalize(vsoft, p=2, dim=-1) * F.normalize(vph, p=2, dim=-1)).sum(dim=-1).mean().item())
                vmse = float(F.mse_loss(vsoft, vph).item())
                vtn = vout["soft_tokens"].norm(dim=-1)
                val_obj = (1.0 - vcos) + 0.3 * vmse
                print(
                    f"  [s2 ep {epoch:03d}] train_loss={tot/max(1,nb_steps):.4f} "
                    f"val_phrase_cos={vcos:.4f} val_mse={vmse:.4f} "
                    f"tok_norm=[{float(vtn.min()):.3f}, {float(vtn.max()):.3f}] (target {norm_mean:.3f})"
                )
                if val_obj <= best_val:
                    best_val = val_obj
                    best_sd = {k: v.clone() for k, v in bridge.state_dict().items()}

    if best_sd is not None:
        bridge.load_state_dict(best_sd)
    bridge.normal_proto_256.copy_(compute_normal_proto(bridge, train_rows, fisher_cache))

    # Calibrate norm watchdog bounds from train+val distribution AFTER BF16 weight simulation.
    bf16_sd = bridge.export_safetensors_dict(linear_dtype=torch.bfloat16)
    tmp_path = Path(args.out).with_suffix(".tmp.safetensors")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(bf16_sd, str(tmp_path))
    bridge_bf16 = AvBridgeModule.from_safetensors(tmp_path)
    tmp_path.unlink(missing_ok=True)
    bridge_bf16.eval()

    with torch.no_grad():
        all_tv = train_rows + val_rows
        tv_feats, tv_bidx, tv_mask = collate_fisher_batch(all_tv, fisher_cache)
        tv_out = bridge_bf16.encode_bands_batch(tv_feats, tv_bidx, slot_idx=0, key_mask=tv_mask)
        norms = tv_out["soft_tokens"].norm(dim=-1)
        min_n = float(norms.min().item())
        max_n = float(norms.max().item())
        nmin = max(0.05, min_n * 0.5)
        nmax = max(nmin + 1.0, max_n * 2.0)
        bridge.norm_min.fill_(nmin)
        bridge.norm_max.fill_(nmax)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(bridge.export_safetensors_dict(linear_dtype=torch.bfloat16), str(out_path))
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[stage2] Saved {out_path} ({size_mb:.2f} MiB, BF16 linears / F32 norms), "
        f"watchdog norm=[{nmin:.4f}, {nmax:.4f}] (observed [{min_n:.4f}, {max_n:.4f}])"
    )

    if args.verify_wav and args.verify_fisher:
        verify_bridge_rust_parity(
            Path(args.zoro_repo),
            Path(args.zoro_extract),
            Path(args.verify_fisher),
            out_path,
            Path(args.verify_wav),
            args.verify_sr,
            Path(args.fisher_snap),
        )


@torch.no_grad()
def verify_bridge_rust_parity(
    zoro_repo: Path,
    zoro_extract: Path,
    fisher_path: Path,
    bridge_path: Path,
    wav_path: Path,
    sr: int,
    fisher_snap: Path,
) -> None:
    tmp_json = bridge_path.parent / "parity_bridge.json"
    run_zoro_extract(
        zoro_repo,
        zoro_extract,
        [
            "parity",
            "--fisher",
            str(fisher_path),
            "--bridge",
            str(bridge_path),
            "--wav",
            str(wav_path),
            "--sr",
            str(sr),
            "--out",
            str(tmp_json),
        ],
        use_rocm_env=True,
    )
    rj = json.loads(tmp_json.read_text(encoding="utf-8"))
    rs_bands = torch.tensor([b["vec"] for b in rj["bands"]], dtype=torch.float32).unsqueeze(0)
    rs_bidx = torch.tensor([b["band"] for b in rj["bands"]], dtype=torch.long).unsqueeze(0)
    bridge = AvBridgeModule.from_safetensors(bridge_path)
    bridge.eval()
    pt_out = bridge.encode_bands_batch(rs_bands, rs_bidx, slot_idx=0)
    pt_toks = pt_out["soft_tokens"].squeeze(0).reshape(-1).numpy()
    rs_toks = np.array(rj["bridge"]["soft_tokens"], dtype=np.float32)
    diff = float(np.abs(pt_toks - rs_toks).max())
    pt_e = pt_out["emb_256"].squeeze(0).numpy()
    rs_e = np.array(rj["bridge"]["emb_256"], dtype=np.float32)
    ediff = float(np.abs(pt_e - rs_e).max())
    cos = float(np.dot(pt_toks, rs_toks) / (np.linalg.norm(pt_toks) * np.linalg.norm(rs_toks) + 1e-12))
    print(
        f"  [bridge parity] soft_tok max_abs_diff={diff:.6e} (cos={cos:.6f}), "
        f"emb256_diff={ediff:.6e}, bridge_ms={rj['bridge']['bridge_ms']:.2f}"
    )
    if diff > 2e-2 or cos < 0.999:
        raise RuntimeError(f"AvBridge Rust parity failed: diff={diff}, cos={cos}")


class JevAvHead(nn.Module):
    def __init__(self, init_path: Path, use_vha: bool = False, vha_delta: float = 0.15) -> None:
        super().__init__()
        with safe_open(str(init_path), framework="pt", device="cpu") as f:
            qw = f.get_tensor("q.weight").float()
            qb = f.get_tensor("q.bias").float()
            kw = f.get_tensor("k.weight").float()
            kb = f.get_tensor("k.bias").float()
            sc = float(f.get_tensor("scale").float().reshape(-1)[0].item()) if "scale" in f.keys() else (1.0 / 32.0)
        self.q_weight = nn.Parameter(qw.clone())
        self.q_bias = nn.Parameter(qb.clone())
        self.k_weight = nn.Parameter(kw.clone())
        self.k_bias = nn.Parameter(kb.clone())
        self.scale = sc
        self.vha: Jev8x32VhaAdapter | None = Jev8x32VhaAdapter(delta=vha_delta) if use_vha else None
        self.vha_k: Jev8x32VhaAdapter | None = Jev8x32VhaAdapter(delta=vha_delta) if use_vha else None

        self.register_buffer("init_qw", qw.clone())
        self.register_buffer("init_qb", qb.clone())
        self.register_buffer("init_kw", kw.clone())
        self.register_buffer("init_kb", kb.clone())

    def forward_logits(self, h_q: torch.Tensor, e_i: torch.Tensor, scale: float | None = None) -> torch.Tensor:
        q = F.linear(h_q, self.q_weight, self.q_bias)  # [256] or [B, 256]
        if self.vha is not None:
            q = self.vha(q)
        k = F.linear(e_i, self.k_weight, self.k_bias)  # [M, 256] or [B, M, 256]
        if self.vha_k is not None:
            k = self.vha_k(k)
        sc = self.scale if scale is None else scale
        if q.dim() == 1:
            return torch.matmul(k, q) * sc
        return torch.einsum("bmd,bd->bm", k, q) * sc

    def effective_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable F32 effective `(q_w, q_b, k_w, k_b)` for L2 anchoring against init weights."""
        if self.vha is not None:
            wq_e, bq_o = self.vha.effective_weight_bias(self.q_weight, self.q_bias)
            bq_e = self.q_bias if bq_o is None else bq_o
        else:
            wq_e, bq_e = self.q_weight, self.q_bias
        if self.vha_k is not None:
            wk_e, bk_o = self.vha_k.effective_weight_bias(self.k_weight, self.k_bias)
            bk_e = self.k_bias if bk_o is None else bk_o
        else:
            wk_e, bk_e = self.k_weight, self.k_bias
        return wq_e, bq_e, wk_e, bk_e

    @torch.no_grad()
    def absorb_vha_inplace(self) -> "JevAvHead":
        """Folds offline 8x32 Kronecker VHA factors into BOTH `(q_weight, q_bias)` and `(k_weight, k_bias)` in F64."""
        if self.vha is not None:
            wq_abs, bq_abs = self.vha.absorb(self.q_weight.data, self.q_bias.data)
            self.q_weight.data.copy_(wq_abs)
            if bq_abs is not None:
                self.q_bias.data.copy_(bq_abs)
            self.vha = None
        if self.vha_k is not None:
            wk_abs, bk_abs = self.vha_k.absorb(self.k_weight.data, self.k_bias.data)
            self.k_weight.data.copy_(wk_abs)
            if bk_abs is not None:
                self.k_bias.data.copy_(bk_abs)
            self.vha_k = None
        return self

    def export_dict(self) -> dict[str, torch.Tensor]:
        qw = self.q_weight.data.float()
        qb = self.q_bias.data.float()
        kw = self.k_weight.data.float()
        kb = self.k_bias.data.float()
        if self.vha is not None:
            qw, qb_opt = self.vha.absorb(qw, qb)
            if qb_opt is not None:
                qb = qb_opt
        if self.vha_k is not None:
            kw, kb_opt = self.vha_k.absorb(kw, kb)
            if kb_opt is not None:
                kb = kb_opt
        return assert_no_fp16_tensors(
            assert_clean_tensors(
                {
                    "q.weight": qw,
                    "q.bias": qb,
                    "k.weight": kw,
                    "k.bias": kb,
                    "scale": torch.tensor([self.scale], dtype=torch.float32),
                }
            )
        )


def calibrate_scale_3axis_scrc(
    axis_raw_logits: list[list[torch.Tensor]],
    axis_targets: list[list[int]],
    delta_alpha: float = 0.05,
) -> float:
    """Calibrates scalar logit scale under 3-axis conjunction SCRC (`min_axis p_axis[0] >= 1 - delta_alpha`)."""
    best_scale = 1.0 / 32.0
    best_obj = 1e9
    for cand in np.linspace(0.015, 0.08, 66):
        cand_f = float(cand)
        confs: list[float] = []
        oks: list[float] = []
        nll_sum = 0.0
        n_ep = 0
        for ep_axes, ep_targs in zip(axis_raw_logits, axis_targets):
            if len(ep_axes) < 3 or len(ep_targs) < 3:
                continue
            p_axes = []
            ok_all = True
            for raw, t in zip(ep_axes[:3], ep_targs[:3]):
                sc = raw * cand_f
                nll_sum += float(F.cross_entropy(sc.unsqueeze(0), torch.tensor([int(t)])).item())
                pr = torch.softmax(sc, dim=-1).cpu().numpy()
                p_axes.append(float(pr.max()))
                if int(pr.argmax()) != int(t):
                    ok_all = False
            confs.append(min(p_axes))
            oks.append(1.0 if ok_all else 0.0)
            n_ep += 1
        if n_ep == 0:
            return best_scale
        confs_a = np.array(confs, dtype=np.float64)
        oks_a = np.array(oks, dtype=np.float64)
        ece, hi_acc, hi_n = compute_ece(confs_a, oks_a)
        target_cov = 1.0 - float(delta_alpha)
        penalty = max(0.0, target_cov - hi_acc) * 6.0 if hi_n >= 3 else 0.0
        obj = (nll_sum / max(1, 3 * n_ep)) + 2.5 * ece + penalty
        if obj < best_obj:
            best_obj = obj
            best_scale = cand_f
    return best_scale


def compute_ece(confs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, float, int]:
    """Returns `(overall_ece, high_conf_acc_ge95, high_conf_count)`."""
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (confs >= lo) & (confs <= hi if hi == 1.0 else confs < hi)
        if m.any():
            ece += float(m.mean()) * float(abs(correct[m].mean() - confs[m].mean()))
    hi_mask = confs >= 0.95
    hi_acc = float(correct[hi_mask].mean()) if hi_mask.any() else 1.0
    return float(ece), hi_acc, int(hi_mask.sum())


def collate_option_batch(
    batch: list[dict[str, Any]],
    student: dict[str, torch.Tensor],
    oracle: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads variable option counts `M` into `[B, max_M, 2560]` with `opt_mask [B, max_M]`."""
    hq = torch.stack([student[f"{r['id']}.h_q"].float() for r in batch])
    ei_list = [student[f"{r['id']}.e_i"].float() for r in batch]
    B = len(batch)
    max_m = max(x.shape[0] for x in ei_list)
    ei = torch.zeros(B, max_m, ZORO_DIM, dtype=torch.float32)
    opt_mask = torch.zeros(B, max_m, dtype=torch.bool)
    olog = torch.zeros(B, max_m, dtype=torch.float32)
    has_oracle = torch.zeros(B, dtype=torch.bool)
    for i, (r, ex) in enumerate(zip(batch, ei_list)):
        m = ex.shape[0]
        ei[i, :m] = ex
        opt_mask[i, :m] = True
        ok_key = f"{r['id']}.logits"
        if ok_key in oracle:
            ol = oracle[ok_key].float()
            olog[i, : ol.shape[0]] = ol
            has_oracle[i] = True
    targ = torch.tensor([int(r["correct_idx"]) for r in batch], dtype=torch.long)
    return hq, ei, opt_mask, targ, olog, has_oracle


def cmd_stage3(args: argparse.Namespace) -> None:
    verify_seed_allowed(args.seed, bool(getattr(args, "release_seal", False)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifests = [Path(m) for m in args.manifests]
    rows: list[dict[str, Any]] = []
    for mp in manifests:
        rows.extend(read_manifest(mp))

    student = load_oracle_or_student_caches([Path(p) for p in args.student_caches])
    oracle = load_oracle_or_student_caches([Path(p) for p in args.oracle_caches])

    init_path = Path(args.init_head) if args.init_head else Path(args.zoro_dir) / "jev_head.safetensors"
    head = JevAvHead(
        init_path,
        use_vha=bool(getattr(args, "use_vha", False)),
        vha_delta=float(getattr(args, "vha_delta", 0.15)),
    )

    train_rows = [r for r in rows if r["split"] == "train" and f"{r['id']}.h_q" in student]
    val_rows = [r for r in rows if r["split"] == "val" and f"{r['id']}.h_q" in student]

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = -1e9
    best_sd: dict[str, torch.Tensor] | None = None
    ipo_buckets: list[list[int]] = []
    if int(getattr(args, "ipo_phase", 0)) > 0 and train_rows:
        opt_weights = [float(len(r.get("options", []))) or 1.0 for r in train_rows]
        n_parts = max(1, (len(train_rows) + args.batch_size - 1) // max(1, args.batch_size))
        ipo_buckets = solve_ipo_3phase(opt_weights, num_parts=n_parts, kappa=args.batch_size)

    for epoch in range(1, args.epochs + 1):
        head.train()
        if ipo_buckets:
            b_perm = np.random.permutation(len(ipo_buckets))
            batches = [[train_rows[i] for i in ipo_buckets[bi]] for bi in b_perm if ipo_buckets[bi]]
        else:
            perm = np.random.permutation(len(train_rows))
            batches = [[train_rows[i] for i in perm[start : start + args.batch_size]] for start in range(0, len(train_rows), args.batch_size)]
        decay = max(0.25, 1.0 - 0.75 * (epoch - 1) / max(1, args.epochs - 1))
        tot_loss = 0.0
        nb = 0
        for batch in batches:
            hq, ei, opt_mask, targ, olog, has_oracle = collate_option_batch(batch, student, oracle)
            B, max_m, _ = ei.shape

            logits = head.forward_logits(hq, ei).masked_fill(~opt_mask, -1e9)
            loss_ce = F.cross_entropy(logits, targ)

            # Margin ranking: true option beats runner-up real option by >= 2.0
            true_l = logits.gather(1, targ.unsqueeze(1)).squeeze(1)
            mask_true = F.one_hot(targ, num_classes=max_m).bool()
            other_max = logits.masked_fill(mask_true | (~opt_mask), -1e9).max(dim=1).values
            loss_margin = F.relu(2.0 - (true_l - other_max)).mean()

            # Decaying KL from oracle logits over valid options per sample
            kl_terms = []
            for i in range(B):
                if has_oracle[i]:
                    m = int(opt_mask[i].sum().item())
                    kl_terms.append(
                        F.kl_div(
                            F.log_softmax(logits[i, :m] / 1.5, dim=-1),
                            F.softmax(olog[i, :m] / 1.5, dim=-1),
                            reduction="sum",
                        )
                    )
            loss_kl = torch.stack(kl_terms).mean() if kl_terms else torch.tensor(0.0)

            # Batched Forward / Reversed order consistency + direct reversed supervision
            rev_idxs = [i for i, r in enumerate(batch) if f"{r['id']}.h_q_rev" in student]
            if rev_idxs:
                hq_r = torch.stack([student[f"{batch[i]['id']}.h_q_rev"].float() for i in rev_idxs])
                ei_r_list = [student[f"{batch[i]['id']}.e_i_rev"].float() for i in rev_idxs]
                max_mr = max(x.shape[0] for x in ei_r_list)
                ei_r = torch.zeros(len(rev_idxs), max_mr, ZORO_DIM, dtype=torch.float32)
                mask_r = torch.zeros(len(rev_idxs), max_mr, dtype=torch.bool)
                t_rev_l = []
                for bi_r, (orig_i, ex_r) in enumerate(zip(rev_idxs, ei_r_list)):
                    m_i = int(opt_mask[orig_i].sum().item())
                    ei_r[bi_r, : ex_r.shape[0]] = ex_r
                    mask_r[bi_r, :m_i] = True
                    t_rev_l.append(m_i - 1 - int(targ[orig_i].item()))
                targ_r = torch.tensor(t_rev_l, dtype=torch.long)
                logits_r = head.forward_logits(hq_r, ei_r).masked_fill(~mask_r, -1e9)
                loss_ce_rev = F.cross_entropy(logits_r, targ_r)
                true_r = logits_r.gather(1, targ_r.unsqueeze(1)).squeeze(1)
                mask_true_r = F.one_hot(targ_r, num_classes=max_mr).bool()
                other_max_r = logits_r.masked_fill(mask_true_r | (~mask_r), -1e9).max(dim=1).values
                loss_margin_rev = F.relu(2.0 - (true_r - other_max_r)).mean()

                kl_rev_terms = []
                sym_terms = []
                for bi_r, orig_i in enumerate(rev_idxs):
                    m_i = int(opt_mask[orig_i].sum().item())
                    l_r_slice = logits_r[bi_r, :m_i]
                    l_f_slice = logits[orig_i, :m_i]
                    if has_oracle[orig_i]:
                        ol_rev = torch.flip(olog[orig_i, :m_i], dims=[0])
                        kl_rev_terms.append(
                            F.kl_div(
                                F.log_softmax(l_r_slice / 1.5, dim=-1),
                                F.softmax(ol_rev / 1.5, dim=-1),
                                reduction="sum",
                            )
                        )
                    sym_terms.append(F.mse_loss(l_f_slice, torch.flip(l_r_slice, dims=[0])))
                loss_kl_rev = torch.stack(kl_rev_terms).mean() if kl_rev_terms else torch.tensor(0.0)
                loss_sym = torch.stack(sym_terms).mean()
            else:
                loss_ce_rev = torch.tensor(0.0)
                loss_margin_rev = torch.tensor(0.0)
                loss_kl_rev = torch.tensor(0.0)
                loss_sym = torch.tensor(0.0)

            # L2 anchor on EFFECTIVE absorbed parameters so Q/K projections stay grounded
            wq_eff, bq_eff, wk_eff, bk_eff = head.effective_params()
            loss_anchor = 5e-3 * (
                F.mse_loss(wq_eff, head.init_qw)
                + F.mse_loss(wk_eff, head.init_kw)
                + F.mse_loss(bq_eff, head.init_qb)
                + F.mse_loss(bk_eff, head.init_kb)
            )

            loss = (
                loss_ce
                + loss_ce_rev
                + 0.6 * (loss_margin + loss_margin_rev)
                + 0.35 * decay * (loss_kl + loss_kl_rev)
                + 0.5 * loss_sym
                + loss_anchor
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            if head.vha is not None:
                head.vha.clip_spectrum_()
            if head.vha_k is not None:
                head.vha_k.clip_spectrum_()
            tot_loss += float(loss.item())
            nb += 1

        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            metrics = evaluate_head_split(head, val_rows, student)
            score = 0.5 * (metrics["acc"] + metrics["acc_rev"]) - 0.5 * metrics["ece"] + 0.35 * metrics["rev_agree"]
            print(
                f"  [s3 ep {epoch:03d}] loss={tot_loss/max(1,nb):.4f} "
                f"val_acc={metrics['acc']:.4f} acc_rev={metrics['acc_rev']:.4f} "
                f"rev_agree={metrics['rev_agree']:.4f} ece={metrics['ece']:.4f} "
                f"hi95_acc={metrics['hi95_acc']:.4f} ({metrics['hi95_n']})"
            )
            if score >= best_score:
                best_score = score
                best_sd = {k: v.clone() for k, v in head.state_dict().items()}

    if best_sd is not None:
        head.load_state_dict(best_sd)

    # Calibrate scale jointly across BOTH forward and reversed val predictions
    head.eval()
    with torch.no_grad():
        val_raw_logits: list[torch.Tensor] = []
        val_targets: list[int] = []
        for r in val_rows:
            sid = r["id"]
            if f"{sid}.h_q" not in student:
                continue
            m = len(r["options"])
            t = int(r["correct_idx"])
            val_raw_logits.append(head.forward_logits(student[f"{sid}.h_q"].float(), student[f"{sid}.e_i"].float(), scale=1.0))
            val_targets.append(t)
            if f"{sid}.h_q_rev" in student:
                val_raw_logits.append(head.forward_logits(student[f"{sid}.h_q_rev"].float(), student[f"{sid}.e_i_rev"].float(), scale=1.0))
                val_targets.append(m - 1 - t)

        if bool(getattr(args, "scrc_3axis", False)) and len(val_raw_logits) >= 3:
            n_grp = len(val_raw_logits) // 3
            axis_raw = [val_raw_logits[i * 3 : (i + 1) * 3] for i in range(n_grp)]
            axis_tgs = [val_targets[i * 3 : (i + 1) * 3] for i in range(n_grp)]
            head.scale = calibrate_scale_3axis_scrc(axis_raw, axis_tgs, delta_alpha=0.05)
        else:
            best_scale = 1.0 / 32.0
            best_cal_obj = 1e9
            for cand in np.linspace(0.015, 0.08, 66):
                cand_f = float(cand)
                nll_sum = 0.0
                confs = []
                correct = []
                for raw, t in zip(val_raw_logits, val_targets):
                    sc = raw * cand_f
                    nll_sum += float(F.cross_entropy(sc.unsqueeze(0), torch.tensor([t])).item())
                    pr = torch.softmax(sc, dim=-1).numpy()
                    confs.append(float(pr.max()))
                    correct.append(float(int(pr.argmax()) == t))
                nll = nll_sum / max(1, len(val_raw_logits))
                ece, hi_acc, hi_n = compute_ece(np.array(confs, dtype=np.float64), np.array(correct, dtype=np.float64))
                penalty = max(0.0, 0.95 - hi_acc) * 5.0 if hi_n >= 5 else 0.0
                obj = nll + 2.5 * ece + penalty
                if obj < best_cal_obj:
                    best_cal_obj = obj
                    best_scale = cand_f
            head.scale = best_scale

    final_val = evaluate_head_split(head, val_rows, student)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(head.export_dict(), str(out_path))
    print(
        f"[stage3] Saved calibrated {out_path} (scale={head.scale:.6f}, default=0.031250) | "
        f"val_acc={final_val['acc']:.4f} acc_rev={final_val['acc_rev']:.4f} "
        f"rev_agree={final_val['rev_agree']:.4f} ece={final_val['ece']:.4f} "
        f"hi95_acc={final_val['hi95_acc']:.4f} ({final_val['hi95_n']})"
    )


@torch.no_grad()
def evaluate_head_split(head: JevAvHead, rows: list[dict[str, Any]], student: dict[str, torch.Tensor]) -> dict[str, Any]:
    head.eval()
    confs_list: list[float] = []
    correct_list: list[float] = []
    by_dom: dict[str, list[int]] = defaultdict(list)
    by_fam: dict[str, list[int]] = defaultdict(list)
    rev_match = 0
    rev_ok_count = 0
    rev_total = 0

    for r in rows:
        sid = r["id"]
        if f"{sid}.h_q" not in student:
            continue
        hq = student[f"{sid}.h_q"].float()
        ei = student[f"{sid}.e_i"].float()
        logits = head.forward_logits(hq, ei)
        probs = torch.softmax(logits, dim=-1).numpy()
        pred = int(probs.argmax())
        targ = int(r["correct_idx"])
        ok = int(pred == targ)
        confs_list.append(float(probs.max()))
        correct_list.append(float(ok))
        by_dom[r["domain"]].append(ok)
        by_fam[r["family"]].append(ok)

        if f"{sid}.h_q_rev" in student:
            hq_r = student[f"{sid}.h_q_rev"].float()
            ei_r = student[f"{sid}.e_i_rev"].float()
            l_rev = head.forward_logits(hq_r, ei_r)
            pred_rev = int(l_rev.argmax().item())
            m = len(r["options"])
            mapped_pred = m - 1 - pred_rev
            rev_total += 1
            if mapped_pred == targ:
                rev_ok_count += 1
            if mapped_pred == pred and mapped_pred == targ:
                rev_match += 1

    confs_arr = np.array(confs_list, dtype=np.float64)
    correct_arr = np.array(correct_list, dtype=np.float64)
    acc = float(correct_arr.mean())
    ece, hi95_acc, hi95_n = compute_ece(confs_arr, correct_arr)
    return {
        "count": len(correct_list),
        "acc": acc,
        "acc_rev": float(rev_ok_count / rev_total) if rev_total else acc,
        "ece": ece,
        "hi95_acc": hi95_acc,
        "hi95_n": hi95_n,
        "rev_agree": float(rev_match / rev_total) if rev_total else 1.0,
        "rev_total": rev_total,
        "by_domain": {k: float(np.mean(v)) for k, v in sorted(by_dom.items())},
        "by_family": {k: float(np.mean(v)) for k, v in sorted(by_fam.items())},
    }


def cmd_eval(args: argparse.Namespace) -> None:
    rows = [r for mp in args.manifests for r in read_manifest(Path(mp)) if r["split"] == args.split]
    student = load_oracle_or_student_caches([Path(p) for p in args.student_caches])
    fisher_cache = load_oracle_or_student_caches([Path(p) for p in args.fisher_caches])
    eg2_cache = load_oracle_or_student_caches([Path(p) for p in args.eg2_caches])

    head = JevAvHead(Path(args.av_head))
    bridge = AvBridgeModule.from_safetensors(Path(args.bridge))

    head_metrics = evaluate_head_split(head, rows, student)
    probe_metrics = eval_stage1_probe(bridge, rows, fisher_cache, eg2_cache)

    report = {
        "split": args.split,
        "scale": head.scale,
        "norm_watchdog": [float(bridge.norm_min.item()), float(bridge.norm_max.item())],
        "head": head_metrics,
        "probe": probe_metrics,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval split={args.split}] Wrote {out_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_make_oracle_manifest(args: argparse.Namespace) -> None:
    rows = read_manifest(Path(args.manifest))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            o = dict(r)
            if "oracle_facts" in r:
                o["facts"] = r["oracle_facts"]
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"[make-oracle-manifest] wrote {len(rows)} oracle rows to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ef = sub.add_parser("export-fisher")
    ef.add_argument("--fisher-snap", default=DEFAULT_FISHER_SNAP)
    ef.add_argument("--out", required=True)
    ef.add_argument("--verify-wav", default="")
    ef.add_argument("--verify-sr", type=int, default=100_000)
    ef.add_argument("--zoro-repo", default=DEFAULT_ZORO_REPO)
    ef.add_argument("--zoro-extract", default=DEFAULT_ZORO_EXTRACT)

    mom = sub.add_parser("make-oracle-manifest")
    mom.add_argument("--manifest", required=True)
    mom.add_argument("--out", required=True)

    s1 = sub.add_parser("stage1")
    s1.add_argument("--manifests", nargs="+", required=True)
    s1.add_argument("--cache-dir", required=True)
    s1.add_argument("--fisher-snap", default=DEFAULT_FISHER_SNAP)
    s1.add_argument("--eg2-snap", default=DEFAULT_EG2_SNAP)
    s1.add_argument("--eg2-soft-tokens", type=int, default=70)
    s1.add_argument("--eg2-dtype", default="float32", choices=["float32", "bfloat16"])
    s1.add_argument("--eg2-threads", type=int, default=8)
    s1.add_argument("--resume", default="")
    s1.add_argument("--epochs", type=int, default=80)
    s1.add_argument("--batch-size", type=int, default=32)
    s1.add_argument("--lr", type=float, default=4e-4)
    s1.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    s1.add_argument("--release-seal", action="store_true")
    s1.add_argument("--use-vha", action="store_true")
    s1.add_argument("--vha-delta", type=float, default=0.15)
    s1.add_argument("--ipo-phase", type=int, default=0)
    s1.add_argument("--out", required=True)

    s2 = sub.add_parser("stage2")
    s2.add_argument("--manifests", nargs="+", required=True)
    s2.add_argument("--fisher-caches", nargs="+", required=True)
    s2.add_argument("--eg2-caches", nargs="+", required=True)
    s2.add_argument("--oracle-caches", nargs="+", required=True)
    s2.add_argument("--stage1-ckpt", required=True)
    s2.add_argument("--resume-proj", action="store_true")
    s2.add_argument("--epochs", type=int, default=100)
    s2.add_argument("--batch-size", type=int, default=32)
    s2.add_argument("--lr", type=float, default=4e-4)
    s2.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    s2.add_argument("--release-seal", action="store_true")
    s2.add_argument("--use-vha", action="store_true")
    s2.add_argument("--vha-delta", type=float, default=0.15)
    s2.add_argument("--ipo-phase", type=int, default=0)
    s2.add_argument("--out", required=True)
    s2.add_argument("--verify-wav", default="")
    s2.add_argument("--verify-sr", type=int, default=100_000)
    s2.add_argument("--verify-fisher", default="")
    s2.add_argument("--fisher-snap", default=DEFAULT_FISHER_SNAP)
    s2.add_argument("--zoro-repo", default=DEFAULT_ZORO_REPO)
    s2.add_argument("--zoro-extract", default=DEFAULT_ZORO_EXTRACT)

    s3 = sub.add_parser("stage3")
    s3.add_argument("--manifests", nargs="+", required=True)
    s3.add_argument("--student-caches", nargs="+", required=True)
    s3.add_argument("--oracle-caches", nargs="+", required=True)
    s3.add_argument("--zoro-dir", default=DEFAULT_ZORO_DIR)
    s3.add_argument("--init-head", default="")
    s3.add_argument("--epochs", type=int, default=120)
    s3.add_argument("--batch-size", type=int, default=32)
    s3.add_argument("--lr", type=float, default=3e-4)
    s3.add_argument("--seed", type=int, default=DEFAULT_DEV_SEED)
    s3.add_argument("--release-seal", action="store_true")
    s3.add_argument("--scrc-3axis", action="store_true")
    s3.add_argument("--use-vha", action="store_true")
    s3.add_argument("--vha-delta", type=float, default=0.15)
    s3.add_argument("--ipo-phase", type=int, default=0)
    s3.add_argument("--out", required=True)

    ev = sub.add_parser("eval")
    ev.add_argument("--manifests", nargs="+", required=True)
    ev.add_argument("--split", default="test")
    ev.add_argument("--student-caches", nargs="+", required=True)
    ev.add_argument("--fisher-caches", nargs="+", required=True)
    ev.add_argument("--eg2-caches", nargs="+", required=True)
    ev.add_argument("--bridge", required=True)
    ev.add_argument("--av-head", required=True)
    ev.add_argument("--out", required=True)

    args = p.parse_args()
    if args.cmd == "export-fisher":
        cmd_export_fisher(args)
    elif args.cmd == "make-oracle-manifest":
        cmd_make_oracle_manifest(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)
    elif args.cmd == "stage3":
        cmd_stage3(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
