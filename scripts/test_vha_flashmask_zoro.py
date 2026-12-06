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

from distill_bonsai import quasar_optimal_scale, stage3_qad_jev_head, train_one_highway  # noqa: E402,F401
from distill_gocr_siglit import PySiglitHead, load_teacher_page_targets  # noqa: E402
from distill_zoro_av import (  # noqa: E402
    AvBridgeModule,
    JevAvHead,
    ZORO_DIM,
    calibrate_scale_3axis_scrc,
    quantize_rowwise_u8,
)
from distill_zoro_ko import (  # noqa: E402
    compute_dpal_renyi_speculative_loss,
    compute_exact_anchor_divergence_chunked,
    sparse_vocab_loss_chunk,
)
from vha_flashmask import (  # noqa: E402
    Jev8x32VhaAdapter,
    VhaReparamAdapter,
    assert_no_fp16_tensors,
    build_counterfactual_share_question_4vec,
    build_panel_bounds_4vec,
    build_single_pass_consistency_4vec,
    classify_tile_3way,
    clip_shift_max_localize,
    compile_4vec_to_flex_blockmask,
    compute_tree_normalized_loss,
    fourvec_to_dense_bool_mask,
    partial_rope_procrustes_orthogonal,
    q8_0_oscillation_damping_loss,
    select_4tier_target,
    solve_ipo_3phase,
    tequila_biasfree_detached_forward,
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
    # Full-rank KV preserved (`[512, 512]`), Virtual-Q subgroup sharing on Q (`h_q_phys=4, g_q=2`)
    assert bridge.k_proj.weight.shape == (512, 512) and bridge.v_proj.weight.shape == (512, 512)
    assert bridge.q_proj_phys is not None and bridge.q_proj_phys.weight.shape == (256, 512)
    bridge.eval()
    with torch.no_grad():
        bridge.vha.post_b.normal_(std=0.25)
        bridge.vha.q_premix.add_(0.08 * torch.randn_like(bridge.vha.q_premix))
        s_pre, s_post = bridge.vha.clip_spectrum_(0.15, 0.15)
        assert s_pre <= 0.15 + 1e-6 and s_post <= 0.15 + 1e-6

    feats = torch.randn(3, 12, 384)
    band_idx = torch.arange(12).unsqueeze(0).expand(3, -1)
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[0, 9:] = False

    with torch.no_grad():
        before = bridge.encode_bands_batch(feats, band_idx, slot_idx=0, key_mask=mask)
        exported_f32 = bridge.export_safetensors_dict(linear_dtype=torch.float32)
        exported_bf16 = bridge.export_safetensors_dict(linear_dtype=torch.bfloat16)
        assert not any(k.startswith(("vha.", "q_proj_phys.")) for k in exported_bf16), "exported dict must drop vha.* & q_proj_phys.*"
        assert "q_proj.weight" in exported_bf16 and exported_bf16["q_proj.weight"].shape == (512, 512)
        assert_no_fp16_tensors(exported_f32)
        assert_no_fp16_tensors(exported_bf16)

        bridge.absorb_vha_inplace()
        assert bridge.vha is None and bridge.q_proj is not None
        after = bridge.encode_bands_batch(feats, band_idx, slot_idx=0, key_mask=mask)

    for key in ("z", "emb_768", "soft_tokens"):
        diff = float((before[key] - after[key]).abs().max().item())
        cos = _cosine(before[key], after[key])
        assert diff <= 1e-5, f"AvBridge {key} max_abs={diff}"
        assert cos >= 0.999999, f"AvBridge {key} cos={cos}"

    # Verify zero-drift pretrained resume via enable_vha_from_pretrained
    bridge.enable_vha_from_pretrained(vha_delta=0.15)
    with torch.no_grad():
        resumed = bridge.encode_bands_batch(feats, band_idx, slot_idx=0, key_mask=mask)
    assert float((after["z"] - resumed["z"]).abs().max().item()) < 1e-5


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
        assert head.vha is not None and head.vha_k is not None
        head.eval()
        with torch.no_grad():
            head.vha.post_b.normal_(std=0.25)
            head.vha_k.post_b.normal_(std=0.25)
            head.vha.premix_8.add_(0.08 * torch.randn_like(head.vha.premix_8))
            head.vha_k.premix_8.add_(0.08 * torch.randn_like(head.vha_k.premix_8))
            sp_q, st_q = head.vha.clip_spectrum_()
            sp_k, st_k = head.vha_k.clip_spectrum_()
            assert sp_q <= 0.07 + 1e-6 and st_q <= 0.07 + 1e-6
            assert sp_k <= 0.07 + 1e-6 and st_k <= 0.07 + 1e-6
        wq_e, bq_e, wk_e, bk_e = head.effective_params()
        assert wq_e.requires_grad and wk_e.requires_grad

        hq = torch.randn(4, ZORO_DIM)
        ei = torch.randn(4, 6, ZORO_DIM)
        with torch.no_grad():
            before = head.forward_logits(hq, ei)
            exported = head.export_dict()
            assert set(exported.keys()) == {"q.weight", "q.bias", "k.weight", "k.bias", "scale"}
            assert_no_fp16_tensors(exported)

            head.absorb_vha_inplace()
            assert head.vha is None and head.vha_k is None
            after = head.forward_logits(hq, ei)

        diff = float((before - after).abs().max().item())
        cos = _cosine(before, after)
        assert diff <= 1e-5, f"JevAvHead symmetric Q+K max_abs={diff}"
        assert cos >= 0.999999, f"JevAvHead symmetric Q+K cos={cos}"


def test_gocr_siglit_vha_lossless_absorption_patches_and_pooled() -> None:
    torch.manual_seed(20260501)
    model = PySiglitHead(in_dim=1024, text_in_dim=1536, dim=384, num_heads=8, mlp_dim=768, use_vha=True, vha_delta=0.15)
    assert model.vision_map_q_phys_weight is not None and model.vision_map_q_phys_weight.shape == (192, 384)
    assert model.vision_map_in_proj_weight.shape == (3 * 384, 384)
    model.eval()
    with torch.no_grad():
        model.vha.post_b.normal_(std=0.25)
        model.vha.q_premix.add_(0.08 * torch.randn_like(model.vha.q_premix))
        model.vha.clip_spectrum_(0.15, 0.15)

    raw_patches = torch.randn(49, 1024)
    with torch.no_grad():
        p_before, g_before = model.forward_vision(raw_patches, 7, 7)
        state = model.export_state()
        assert not any("vha" in k for k in state), "SigLiT export_state must drop vha keys"
        assert_no_fp16_tensors(state)

        model.absorb_vha_inplace()
        assert model.vha is None and model.vision_map_q_phys_weight is None
        p_after, g_after = model.forward_vision(raw_patches, 7, 7)

    for label, a, b in [("patches", p_before, p_after), ("pooled", g_before, g_after)]:
        diff = float((a - b).abs().max().item())
        cos = _cosine(a, b)
        assert diff <= 1e-5, f"PySiglitHead {label} max_abs={diff}"
        assert cos >= 0.999999, f"PySiglitHead {label} cos={cos}"

    # Verify apply_exported_state clears active VHA (fixes emit_parity double-application bug) & zero-drift resume
    fresh = PySiglitHead(in_dim=1024, text_in_dim=1536, dim=384, num_heads=8, mlp_dim=768, use_vha=True)
    fresh.apply_exported_state(state)
    assert fresh.vha is None and fresh.vision_map_q_phys_weight is None
    fresh.enable_vha_from_pretrained()
    fresh.eval()
    with torch.no_grad():
        p_res, g_res = fresh.forward_vision(raw_patches, 7, 7)
    assert float((p_after - p_res).abs().max().item()) < 2e-2  # BF16 state tolerance on export

    # Zero-FP16 host teacher target check + area downsampling check
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "tea.bin"
        r0, c0, d0 = 4, 4, 8
        import struct
        arr = np.random.default_rng(20260501).normal(size=(r0 * c0 * d0 + d0,)).astype("<f4")
        tp.write_bytes(struct.pack("<III", r0, c0, d0) + arr.tobytes())
        tg, tpool, tmean = load_teacher_page_targets(str(tp), 2, 2)
        assert tg.dtype == torch.bfloat16 and tpool.dtype == torch.bfloat16 and tmean.dtype == torch.bfloat16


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

    # N=356 tail SKIP recovery & OOB tail guard
    sa, sb, sc, sd = build_single_pass_consistency_4vec(216, 108, 32)
    c356 = compile_4vec_to_flex_blockmask(sa, sb, sc, sd, n_q=356, block_size=64)
    assert c356["skip_count"] == 12
    assert all(5 not in r for r in c356["full_kv_indices"])

    loc = clip_shift_max_localize(np.array([0, 12, 30, 50]), offsets=[8, 24], chunk_w=8)
    assert loc.tolist() == [0, 4, 14, 16]

    buckets = solve_ipo_3phase([10.0, 9.0, 8.0, 5.0, 4.0, 3.0], num_parts=3, kappa=2)
    assert sorted(i for b in buckets for i in b) == [0, 1, 2, 3, 4, 5]
    assert all(len(b) <= 2 for b in buckets)
    w_opt = [10, 9, 8, 7, 6, 5, 4, 3, 2]
    b_opt = solve_ipo_3phase(w_opt, num_parts=3, kappa=3)
    assert max(sum(w_opt[i] for i in bkt) for bkt in b_opt) == 18

    assert select_4tier_target("fault") == (0.0, 0.0)
    assert select_4tier_target("abstain") == (0.5, 1.0)
    assert select_4tier_target("timeout", 0.72) == (0.72, 1.0)
    assert select_4tier_target("timeout", 0.72, assessable=False) == (0.0, 0.0)
    tree_l = compute_tree_normalized_loss(
        [torch.tensor(2.0), torch.tensor(6.0)],
        shared_prefix_loss=torch.tensor(4.0),
        branch_token_counts=[10, 20],
        shared_prefix_tokens=10,
    )
    assert abs(float(tree_l.item()) - 4.5) < 1e-6
    assert float(compute_tree_normalized_loss([], branch_token_counts=[], shared_prefix_tokens=0).item()) == 0.0

    w = torch.randn(4, 64, requires_grad=True)
    prev = w.detach().clone() + 0.02
    qloss = q8_0_oscillation_damping_loss(w, prev_weight=prev, block_size=32, f16_scale=True, importance_weighted=True)
    assert torch.isfinite(qloss) and float(qloss.item()) >= 0.0
    qloss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and float(w.grad.abs().sum()) > 0.0

    # Tequila bias-free reactivated forward + QUASAR optimal scale + KernelQuant shrinkage + 3-axis SCRC
    x_tq = torch.randn(3, 16)
    w_tq = torch.randn(8, 16, requires_grad=True)
    wq_tq = torch.sign(w_tq.detach())
    y_tq = tequila_biasfree_detached_forward(x_tq, w_tq, wq_tq, quasar_optimal_scale(w_tq), lambda_t=0.05)
    y_tq.sum().backward()
    assert w_tq.grad is not None and float(w_tq.grad.abs().sum().item()) > 0.0
    qu8, su8 = quantize_rowwise_u8(torch.randn(8, 32), shrinkage_mse=True)
    assert qu8.dtype == torch.uint8 and su8.shape == (8,)
    s_scrc = calibrate_scale_3axis_scrc(
        [[torch.tensor([4.0, 0.1]), torch.tensor([3.5, 0.2]), torch.tensor([4.2, 0.0])]] * 4,
        [[0, 0, 0]] * 4,
    )
    assert 0.015 <= s_scrc <= 0.08

    # distill_zoro_ko: exact active-vocab AP-OPD, continuous Skew-KL & causal D-PAL Renyi-1/2
    h_k = torch.randn(16, 32)
    ew_k = torch.randn(40, 32)
    z0i = torch.arange(8).unsqueeze(0).expand(16, -1)
    z0p = torch.full((16, 8), 0.1)
    adiv = compute_exact_anchor_divergence_chunked(h_k, ew_k, z0i, z0p, torch.full((16,), 0.2), t_chunk=4)
    assert adiv.shape == (16,) and torch.all(torch.isfinite(adiv)) and torch.all(adiv >= 0.0)
    cp = torch.full((4, 8), 0.1)
    dp = torch.full((4, 8), 0.11, requires_grad=True)
    loss_dp = compute_dpal_renyi_speculative_loss(cp, torch.full((4,), 0.2), torch.log(dp), dp, torch.full((4,), 0.12), rho=0.3)
    assert torch.isfinite(loss_dp) and float(loss_dp.item()) >= 0.0
    loss_dp.backward()
    assert dp.grad is not None and torch.isfinite(dp.grad).all()
    ls_c, la_c, lsft_sum, jsd_c = sparse_vocab_loss_chunk(
        h_k[:4].requires_grad_(True),
        ew_k,
        z0i[:4],
        z0p[:4],
        torch.full((4,), 0.2),
        torch.ones(4),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([True, True, False, True]),
        torch.arange(4).unsqueeze(0).expand(4, -1),
        torch.full((4, 4), 0.2),
        torch.full((4,), 4, dtype=torch.long),
        torch.full((4,), 0.2),
        torch.ones(4),
        torch.ones(4),
        torch.tensor([True, True, True, True]),
        0.05,
        1.0,
        torch.ones(4),
        style_loss_mode="skew_kl",
    )
    assert torch.isfinite(ls_c) and torch.isfinite(la_c) and float(lsft_sum.item()) > 0.0 and jsd_c is not None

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
