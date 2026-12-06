"""Unit and lossless-absorption parity tests for Zoro-Gravity VHA, FlashMask-3, and Q8_0 damping."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from distill_bonsai import stage3_qad_jev_head, train_one_highway  # noqa: E402,F401
from distill_gocr_siglit import PySiglitHead  # noqa: E402
from distill_zoro_av import AvBridgeModule, JevAvHead, ZORO_DIM  # noqa: E402
from vha_flashmask import (  # noqa: E402
    VhaReparamAdapter,
    assert_no_fp16_tensors,
    build_counterfactual_share_question_4vec,
    build_panel_bounds_4vec,
    classify_tile_3way,
    clip_shift_max_localize,
    compute_tree_normalized_loss,
    fourvec_to_dense_bool_mask,
    partial_rope_procrustes_orthogonal,
    q8_0_oscillation_damping_loss,
    select_4tier_target,
    solve_ipo_3phase,
    verify_seed_allowed,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).to(torch.float64)
    bf = b.reshape(-1).to(torch.float64)
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-12))


def test_vha_weyl_spectral_bound_and_rope_procrustes() -> None:
    torch.manual_seed(20260501)
    vha = VhaReparamAdapter(h_q_phys=8, h_kv=1, head_dim=64, delta=0.15)
    with torch.no_grad():
        vha.post_b.normal_(mean=0.0, std=1.2)
    sigma = vha.clip_postmix_spectrum_(0.15)
    assert sigma <= 0.15 + 1e-6, f"clipped sigma={sigma}"
    with torch.no_grad():
        sv = torch.linalg.svdvals(vha.postmix_matrix(dtype=torch.float64))
    assert float(sv.min()) >= 0.85 - 1e-4, f"sv.min={float(sv.min())}"
    assert float(sv.max()) <= 1.15 + 1e-4, f"sv.max={float(sv.max())}"

    w_a = torch.randn(256, 512)
    w_b = torch.randn(256, 512)
    orth = partial_rope_procrustes_orthogonal(w_a, w_b, rotary_dim=64).to(torch.float64)
    err_orth = float((orth.t() @ orth - torch.eye(256, dtype=torch.float64)).abs().max().item())
    assert err_orth < 1e-5, f"orthogonality error={err_orth}"
    # Verify SO(2)^32 block off-diagonals stay zero
    off = orth[:64, 64:].abs().max().item() + orth[64:, :64].abs().max().item()
    assert off < 1e-12, f"partial RoPE cross-block leak={off}"


def test_av_bridge_vha_lossless_absorption() -> None:
    torch.manual_seed(20260501)
    bridge = AvBridgeModule(num_queries=8, use_vha=True, vha_delta=0.15)
    bridge.eval()
    with torch.no_grad():
        bridge.vha.post_b.normal_(std=0.25)
        bridge.vha.clip_postmix_spectrum_(0.15)

    feats = torch.randn(3, 12, 384)
    band_idx = torch.arange(12).unsqueeze(0).expand(3, -1)
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[0, 9:] = False

    with torch.no_grad():
        before = bridge.encode_bands_batch(feats, band_idx, slot_idx=0, key_mask=mask)
        exported_f32 = bridge.export_safetensors_dict(linear_dtype=torch.float32)
        exported_bf16 = bridge.export_safetensors_dict(linear_dtype=torch.bfloat16)
        assert not any(k.startswith("vha.") for k in exported_bf16), "exported dict must drop vha.* keys"
        assert_no_fp16_tensors(exported_f32)
        assert_no_fp16_tensors(exported_bf16)

        bridge.absorb_vha_inplace()
        assert bridge.vha is None
        after = bridge.encode_bands_batch(feats, band_idx, slot_idx=0, key_mask=mask)

    for key in ("z", "emb_768", "soft_tokens"):
        diff = float((before[key] - after[key]).abs().max().item())
        cos = _cosine(before[key], after[key])
        assert diff <= 1e-5, f"AvBridge {key} max_abs={diff}"
        assert cos >= 0.999999, f"AvBridge {key} cos={cos}"


def test_jev_av_head_vha_lossless_absorption() -> None:
    torch.manual_seed(20260501)
    with tempfile.TemporaryDirectory() as td:
        init_p = Path(td) / "jev_init.safetensors"
        save_file(
            {
                "q.weight": torch.randn(256, ZORO_DIM) * 0.05,
                "q.bias": torch.randn(256) * 0.02,
                "k.weight": torch.randn(256, ZORO_DIM) * 0.05,
                "k.bias": torch.randn(256) * 0.02,
                "scale": torch.tensor([1.0 / 32.0], dtype=torch.float32),
            },
            str(init_p),
        )
        head = JevAvHead(init_p, use_vha=True, vha_delta=0.15)
        head.eval()
        with torch.no_grad():
            head.vha.post_b.normal_(std=0.25)
            head.vha.clip_postmix_spectrum_(0.15)

        hq = torch.randn(4, ZORO_DIM)
        ei = torch.randn(4, 6, ZORO_DIM)
        with torch.no_grad():
            before = head.forward_logits(hq, ei)
            exported = head.export_dict()
            assert set(exported.keys()) == {"q.weight", "q.bias", "k.weight", "k.bias", "scale"}
            assert_no_fp16_tensors(exported)

            head.absorb_vha_inplace()
            assert head.vha is None
            after = head.forward_logits(hq, ei)

        diff = float((before - after).abs().max().item())
        cos = _cosine(before, after)
        assert diff <= 1e-5, f"JevAvHead max_abs={diff}"
        assert cos >= 0.999999, f"JevAvHead cos={cos}"


def test_gocr_siglit_vha_lossless_absorption_patches_and_pooled() -> None:
    torch.manual_seed(20260501)
    model = PySiglitHead(in_dim=1024, text_in_dim=1536, dim=384, num_heads=8, mlp_dim=768, use_vha=True, vha_delta=0.15)
    model.eval()
    with torch.no_grad():
        model.vha.post_b.normal_(std=0.25)
        model.vha.clip_postmix_spectrum_(0.15)

    raw_patches = torch.randn(49, 1024)
    with torch.no_grad():
        p_before, g_before = model.forward_vision(raw_patches, 7, 7)
        state = model.export_state()
        assert not any("vha" in k for k in state), "SigLiT export_state must drop vha keys"
        assert_no_fp16_tensors(state)

        model.absorb_vha_inplace()
        assert model.vha is None
        p_after, g_after = model.forward_vision(raw_patches, 7, 7)

    for label, a, b in [("patches", p_before, p_after), ("pooled", g_before, g_after)]:
        diff = float((a - b).abs().max().item())
        cos = _cosine(a, b)
        assert diff <= 1e-5, f"PySiglitHead {label} max_abs={diff}"
        assert cos >= 0.999999, f"PySiglitHead {label} cos={cos}"


def test_flashmask3_ipo_qwengyre_q8_and_seed_guard() -> None:
    lts, lte, uts, ute = build_counterfactual_share_question_4vec(20, 32, [16, 16], [16, 16])
    dense = fourvec_to_dense_bool_mask(lts, lte, uts, ute)
    bounds = build_panel_bounds_4vec(lts, lte, uts, ute, k_block=16)
    s1_min, s1_max, e1_min, e1_max, s2_min, s2_max, e2_min, e2_max = bounds
    for qb in range(len(lts) // 16):
        q0, q1 = qb * 16, (qb + 1) * 16
        for kb in range(len(s1_min)):
            k0, k1 = kb * 16, (kb + 1) * 16
            cls = classify_tile_3way(
                int(s1_min[kb]), int(s1_max[kb]), int(e1_min[kb]), int(e1_max[kb]),
                int(s2_min[kb]), int(s2_max[kb]), int(e2_min[kb]), int(e2_max[kb]),
                q0, q1,
            )
            tile = dense[q0:q1, k0:k1]
            if cls == "SKIP":
                assert not tile.any()
            elif cls == "UNMASKED":
                assert tile.all()

    loc = clip_shift_max_localize(np.array([0, 12, 30, 50]), offsets=[8, 24], chunk_w=8)
    assert loc.tolist() == [0, 4, 14, 16]

    buckets = solve_ipo_3phase([10.0, 9.0, 8.0, 5.0, 4.0, 3.0], num_parts=3, kappa=2)
    assert sorted(i for b in buckets for i in b) == [0, 1, 2, 3, 4, 5]
    assert all(len(b) <= 2 for b in buckets)

    assert select_4tier_target("fault") == (0.0, 0.0)
    assert select_4tier_target("abstain") == (0.5, 1.0)
    assert select_4tier_target("timeout", 0.72) == (0.72, 1.0)
    tree_l = compute_tree_normalized_loss([torch.tensor(2.0), torch.tensor(4.0)], shared_prefix_loss=torch.tensor(3.0))
    assert abs(float(tree_l.item()) - 3.0) < 1e-6

    w = torch.randn(4, 64, requires_grad=True)
    prev = w.detach().clone() + 0.02
    qloss = q8_0_oscillation_damping_loss(w, prev_weight=prev, block_size=32)
    assert torch.isfinite(qloss) and float(qloss.item()) >= 0.0
    qloss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and float(w.grad.abs().sum()) > 0.0

    verify_seed_allowed(20260501)
    try:
        verify_seed_allowed(20261126)
        raise AssertionError("holdout seed guard did not trigger")
    except SystemExit:
        pass


if __name__ == "__main__":
    test_vha_weyl_spectral_bound_and_rope_procrustes()
    test_av_bridge_vha_lossless_absorption()
    test_jev_av_head_vha_lossless_absorption()
    test_gocr_siglit_vha_lossless_absorption_patches_and_pooled()
    test_flashmask3_ipo_qwengyre_q8_and_seed_guard()
    print("[ZORO-VHA-FLASHMASK3] ALL TESTS PASSED")
