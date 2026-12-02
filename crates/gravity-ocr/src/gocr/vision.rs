//! gocr 비전 인코더: 패치 → 언어 디코더 차원의 이미지 토큰 `[병합 토큰 수, 1536]`.
//!
//! 패치 임베딩 → 블록 24개 (RMSNorm · 전체 주의 · SwiGLU) → 정규화 → 2×2 다운샘플 → 병합기.
//! 가중치는 `model.visual.*` 입니다. 합성곱 두 개(패치 임베딩 · 다운샘플)는 입력이 겹치지 않아서 선형 변환과 같으므로,
//! 올릴 때 펼쳐 두고 행렬곱으로 계산합니다 (`prepare`).
//! 위치 정보는 위치 임베딩 표 없이 2차원 RoPE 로만 줍니다.
//! 격자가 같은 이미지는 한 번에 계산합니다. 주의만 이미지 안에서 일어나므로 나머지 층은 행을 이어 붙여도 같고, 주의는 묶음을 헤드처럼 다룹니다.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

use super::config::GocrConfig;
use super::image::PreparedImage;
use zoro_runtime::attention::{
    full_attention, layer_norm, residual_rms_norm_inplace, rms_norm, silu_mul, Rope, ATTN_QUERY_CHUNK,
};
use zoro_runtime::residency::{Loaded, Prepare};
use zoro_runtime::verify;
use zoro_runtime::vision_prune::{plan_1hop_halo_with_hint, scatter_groups, PruneMode};

const P: &str = "model.visual";

/// 올릴 때 한 번 하는 변환: 합성곱 가중치를 선형 가중치 모양으로 펼칩니다.
///
/// - 패치 임베딩 `[D, 3×2, 14, 14]` (GGUF 가 시간축과 채널을 합친 모양): 이미지는 같은 프레임 두 장이므로 시간축을 더해 `[D, 3×14×14]`
/// - 다운샘플 `[1536, 1024, 2, 2]`: `[1536, 1024×4]`
pub const PREPARE: Prepare = Prepare { touches: reshapes, apply: prepare };

fn reshapes(name: &str) -> bool {
    matches!(name, "model.visual.patch_embed.proj.weight" | "model.visual.downsample.weight")
        || (name.starts_with("model.visual.")
            && (name.ends_with(".bias") || name.ends_with("norm.weight") || name.ends_with("norm1.weight") || name.ends_with("norm2.weight")))
}

fn prepare(name: &str, t: Tensor) -> candle_core::Result<Tensor> {
    if name == "model.visual.patch_embed.proj.weight" {
        let (d, ct, h, w) = t.dims4()?;
        let w5 = t.reshape((d, 3, ct / 3, h, w))?;
        candle_nn::fold_conv3d_temporal_weight(&w5)?.reshape((d, 3 * h * w))
    } else if name == "model.visual.downsample.weight" && t.rank() == 4 {
        // 피라미드 파일(`ai::pyramid`)은 이미 [출력, 입력 × 2 × 2] 로 펴서 양자화해 둡니다.
        let (o, c, h, w) = t.dims4()?;
        t.reshape((o, c * h * w))
    } else if t.rank() == 1 && t.dtype() != DType::F32 {
        // 1차원 정규화·편향 가중치는 올릴 때 한 번만 F32 로 변환해 층마다 캐스팅 비용을 제거합니다.
        t.to_dtype(DType::F32)
    } else {
        Ok(t)
    }
}

/// 가중치가 BF16 이어도(ROCm) 활성값은 F32 로 다룹니다. 행렬곱만 가중치의 dtype 으로 합니다.
/// 피라미드 파일의 양자화 가중치(Q8_0 · K 형식)는 양자화 곱입니다 ([`Loaded::linear`]).
fn linear(w: &Loaded, name: &str, x: &Tensor) -> Result<Tensor> {
    if x.dtype() == DType::F32 {
        w.linear(&format!("{P}.{name}.weight"), x)
    } else {
        w.linear(&format!("{P}.{name}.weight"), &x.to_dtype(DType::F32)?)
    }
}

fn linear_bias(w: &Loaded, name: &str, x: &Tensor) -> Result<Tensor> {
    let b = w.dense(&format!("{P}.{name}.bias"))?;
    let y = linear(w, name, x)?;
    if b.dtype() == DType::F32 {
        Ok(y.broadcast_add(b)?)
    } else {
        Ok(y.broadcast_add(&b.to_dtype(DType::F32)?)?)
    }
}

fn norm(w: &Loaded, name: &str, x: &Tensor, eps: f32) -> Result<Tensor> {
    let weight = w.dense(&format!("{P}.{name}.weight"))?;
    if weight.dtype() == DType::F32 {
        rms_norm(x, weight, eps)
    } else {
        rms_norm(x, &weight.to_dtype(DType::F32)?, eps)
    }
}

/// 패치의 2차원 RoPE 정보 (기존 `Rope` 표 + 융합 `vis_ops` 용 `(patch_yx [n, 2] U32, inv_freq [d/4] F32)`).
#[derive(Clone)]
struct VisionRope {
    rope: Rope,
    patch_yx: Tensor,
    inv_freq: Tensor,
}

fn clear_rope_caches() {
    if let Ok(mut g) = ropecache().lock() {
        g.clear();
    }
}

fn ropecache() -> &'static std::sync::Mutex<std::collections::HashMap<(usize, usize, usize, usize, String), VisionRope>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(usize, usize, usize, usize, String), VisionRope>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        zoro_runtime::residency::register_settle_hook(clear_rope_caches);
        std::sync::Mutex::new(std::collections::HashMap::new())
    })
}

fn vision_rope_parts(cfg: &GocrConfig, grid_h: usize, grid_w: usize, device: &Device) -> Result<VisionRope> {
    let key = (grid_h, grid_w, cfg.v_merge, cfg.v_head_dim(), format!("{:?}", device.location()));
    if let Ok(guard) = ropecache().lock() {
        if let Some(cached) = guard.get(&key) {
            return Ok(cached.clone());
        }
    }
    let half = cfg.v_head_dim() / 2; // 축 하나당 half/2 주파수
    let inv: Vec<f64> = (0..half / 2).map(|i| 10000f64.powf(-(2.0 * i as f64) / half as f64)).collect();
    let inv_f32: Vec<f32> = inv.iter().map(|&f| f as f32).collect();
    let n = grid_h * grid_w;
    let m = cfg.v_merge;
    let (mut cos, mut sin) = (Vec::with_capacity(n * half), Vec::with_capacity(n * half));
    let mut yx = Vec::with_capacity(n * 2);
    for mr in 0..grid_h / m {
        for mc in 0..grid_w / m {
            for i in 0..m {
                for j in 0..m {
                    let py = (mr * m + i) as u32;
                    let px = (mc * m + j) as u32;
                    yx.push(py);
                    yx.push(px);
                    for pos in [py as usize, px as usize] {
                        for f in &inv {
                            let a = pos as f64 * f;
                            cos.push(a.cos() as f32);
                            sin.push(a.sin() as f32);
                        }
                    }
                }
            }
        }
    }
    let rope = Rope::from_tables(Tensor::from_vec(cos, (n, half), device)?, Tensor::from_vec(sin, (n, half), device)?)?;
    let patch_yx = Tensor::from_vec(yx, (n, 2), device)?;
    let inv_freq = Tensor::from_vec(inv_f32, half / 2, device)?;
    let entry = VisionRope { rope, patch_yx, inv_freq };
    if let Ok(mut guard) = ropecache().lock() {
        if guard.len() >= 32 {
            guard.clear();
        }
        guard.insert(key, entry.clone());
    }
    Ok(entry)
}

fn dense_f32<'a>(w: &'a Loaded, name: &str) -> Result<std::borrow::Cow<'a, Tensor>> {
    let t = w.dense(&format!("{P}.{name}"))?;
    if t.dtype() == DType::F32 {
        Ok(std::borrow::Cow::Borrowed(t))
    } else {
        Ok(std::borrow::Cow::Owned(t.to_dtype(DType::F32)?))
    }
}

/// `h`: `[B·N, C]`. 이미지가 섞이지 않도록 `[B·H, N, D]` 로 주의를 계산합니다.
fn attention(cfg: &GocrConfig, w: &Loaded, b: &str, h: &Tensor, rope: &VisionRope, batch: usize) -> Result<Tensor> {
    let (total, _) = h.dims2()?;
    let n = total / batch;
    let (nh, d) = (cfg.v_heads, cfg.v_head_dim());
    if !h.device().is_cpu() && verify::vis_ops_trusted(h.device()) {
        let qkv_raw = linear(w, &format!("{b}.attn.qkv"), h)?;
        let qkv_b = w.dense(&format!("{P}.{b}.attn.qkv.bias"))?;
        let qnw = dense_f32(w, &format!("{b}.attn.q_norm.weight"))?;
        let knw = dense_f32(w, &format!("{b}.attn.k_norm.weight"))?;
        let yx_batch;
        let yx_ref = if batch == 1 {
            &rope.patch_yx
        } else {
            yx_batch = rope.patch_yx.repeat((batch, 1))?;
            &yx_batch
        };
        let (q, k, v) = candle_core::vis_ops::fused_vis_qkv_2d_rope(
            &qkv_raw,
            Some(qkv_b),
            Some(qnw.as_ref()),
            Some(knw.as_ref()),
            yx_ref,
            &rope.inv_freq,
            nh,
            d,
            d,
            false,
            false,
            cfg.v_rms_eps,
        )?;
        let (q, k, v) = if batch == 1 {
            (q, k, v)
        } else {
            let reorg = |t: Tensor| -> Result<Tensor> {
                Ok(t.reshape((nh, batch, n, d))?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((batch * nh, n, d))?)
            };
            (reorg(q)?, reorg(k)?, reorg(v)?)
        };
        let o = full_attention(&q, &k, &v, 1.0 / (d as f64).sqrt(), ATTN_QUERY_CHUNK)?;
        let o = o.reshape((batch, nh, n, d))?.transpose(1, 2)?.contiguous()?.reshape((total, nh * d))?;
        return linear_bias(w, &format!("{b}.attn.proj"), &o);
    }
    let qkv = linear_bias(w, &format!("{b}.attn.qkv"), h)?
        .reshape((batch, n, 3, nh, d))?
        .permute((2, 0, 3, 1, 4))?
        .contiguous()?
        .reshape((3, batch * nh, n, d))?;
    let (q, k, v) = (qkv.narrow(0, 0, 1)?.squeeze(0)?, qkv.narrow(0, 1, 1)?.squeeze(0)?, qkv.narrow(0, 2, 1)?.squeeze(0)?);
    let q = rope.rope.apply(&norm(w, &format!("{b}.attn.q_norm"), &q, cfg.v_rms_eps)?)?;
    let k = rope.rope.apply(&norm(w, &format!("{b}.attn.k_norm"), &k, cfg.v_rms_eps)?)?;
    let o = full_attention(&q, &k, &v.contiguous()?, 1.0 / (d as f64).sqrt(), ATTN_QUERY_CHUNK)?;
    let o = o.reshape((batch, nh, n, d))?.transpose(1, 2)?.contiguous()?.reshape((total, nh * d))?;
    linear_bias(w, &format!("{b}.attn.proj"), &o)
}

/// 24개 비전 블록과 끝 `post_layernorm` 을 교차 층 `residual_rms_norm_inplace` 퓨전(`minion` v8)으로 통과합니다.
fn encode_blocks(cfg: &GocrConfig, w: &Loaded, mut x: Tensor, rope: &VisionRope, batch: usize) -> Result<Tensor> {
    if cfg.v_depth == 0 {
        return norm(w, "post_layernorm", &x, cfg.v_rms_eps);
    }
    let mut h = norm(w, "blocks.0.norm1", &x, cfg.v_rms_eps)?;
    for i in 0..cfg.v_depth {
        let b = format!("blocks.{i}");
        let attn_out = attention(cfg, w, &b, &h, rope, batch)?;
        let n2_w = w.dense(&format!("{P}.{b}.norm2.weight"))?;
        let n2_w = if n2_w.dtype() == DType::F32 { n2_w.clone() } else { n2_w.to_dtype(DType::F32)? };
        let (x_mid, h_mlp) = residual_rms_norm_inplace(x, &attn_out, &n2_w, cfg.v_rms_eps)?;
        let gate = linear_bias(w, &format!("{b}.mlp.gate_proj"), &h_mlp)?;
        let up = linear_bias(w, &format!("{b}.mlp.up_proj"), &h_mlp)?;
        let down = linear_bias(w, &format!("{b}.mlp.down_proj"), &silu_mul(&gate, &up)?)?;
        let next_w_name = if i + 1 < cfg.v_depth {
            format!("{P}.blocks.{}.norm1.weight", i + 1)
        } else {
            format!("{P}.post_layernorm.weight")
        };
        let next_w = w.dense(&next_w_name)?;
        let next_w = if next_w.dtype() == DType::F32 { next_w.clone() } else { next_w.to_dtype(DType::F32)? };
        let (x_next, h_next) = residual_rms_norm_inplace(x_mid, &down, &next_w, cfg.v_rms_eps)?;
        x = x_next;
        h = h_next;
    }
    Ok(h)
}

fn merger_norm(w: &Loaded, x: &Tensor) -> Result<Tensor> {
    let wr = w.dense(&format!("{P}.merger.post_projection_norm.weight"))?;
    let br = w.dense(&format!("{P}.merger.post_projection_norm.bias"))?;
    let weight = if wr.dtype() == DType::F32 { wr.clone() } else { wr.to_dtype(DType::F32)? };
    let bias = if br.dtype() == DType::F32 { br.clone() } else { br.to_dtype(DType::F32)? };
    if !x.device().is_cpu() && verify::vis_ops_trusted(x.device()) {
        return Ok(candle_core::vis_ops::fused_res_layernorm_ls(
            x, None, None, Some(&weight), Some(&bias), 1e-5, DType::F32,
        )?.1);
    }
    layer_norm(x, &weight, &bias, 1e-5)
}

/// CogViT 24개 블록 + `post_layernorm` 까지만 통과한 14×14 패치 특징 `[B * grid_h * grid_w, v_hidden]` F32 (pruning 없음).
/// 패치 순서는 CogViT 내부의 2×2 병합 블록 순서입니다 ([`unshuffle_merge_grid`] 로 행 우선 2D 격자로 되돌립니다).
pub fn encode_post_norm_batch(cfg: &GocrConfig, w: &Loaded, imgs: &[&PreparedImage], device: &Device) -> Result<Tensor> {
    let first = imgs.first().context("이미지가 없습니다")?;
    if imgs.iter().any(|i| (i.grid_h, i.grid_w) != (first.grid_h, first.grid_w)) {
        bail!("묶음 안의 격자가 다릅니다");
    }
    let batch = imgs.len();
    let n = batch * first.n_patches();
    let x = if batch == 1 {
        Tensor::from_slice(&first.patches, (n, cfg.patch_len()), device)?
    } else {
        let patches: Vec<f32> = imgs.iter().flat_map(|i| i.patches.iter().copied()).collect();
        Tensor::from_vec(patches, (n, cfg.patch_len()), device)?
    };
    let rope = vision_rope_parts(cfg, first.grid_h, first.grid_w, device)?;
    let x = linear_bias(w, "patch_embed.proj", &x)?;
    encode_blocks(cfg, w, x, &rope, batch)
}

/// 2×2 병합 블록 순서 `[B * grid_h * grid_w, C]` 를 행 우선 2D 격자 `[B, grid_h * grid_w, C]` 로 되돌립니다.
pub fn unshuffle_merge_grid(x: &Tensor, batch: usize, grid_h: usize, grid_w: usize, merge: usize) -> Result<Tensor> {
    let (_, hidden) = x.dims2()?;
    let (mr, mc) = (grid_h / merge, grid_w / merge);
    Ok(x.reshape((batch, mr, mc, merge, merge, hidden))?
        .permute((0, 1, 3, 2, 4, 5))?
        .contiguous()?
        .reshape((batch, grid_h * grid_w, hidden))?)
}

/// 비전 인코더 프루닝 출력: 병합 토큰 `[K, 1536]` 과 `Halo1HopDrop` 일 때의 원본 2D 병합 좌표 `(행, 열)`.
pub struct EncodedVision {
    pub tokens: Tensor,
    pub kept_coords: Option<Vec<(u32, u32)>>,
}

fn run_vision_pipeline(cfg: &GocrConfig, w: &Loaded, x: Tensor, rope: &VisionRope, batch: usize, n_eff: usize) -> Result<Tensor> {
    let x = linear_bias(w, "patch_embed.proj", &x)?;
    let x = encode_blocks(cfg, w, x, rope, batch)?;
    // 2×2 패치 → 병합 토큰 하나: [M, 4, C] → [M, C, 4] 로 펴서 펼친 다운샘플 가중치와 맞춥니다.
    let mm = cfg.v_merge * cfg.v_merge;
    let m = n_eff / mm;
    let x = x.reshape((m, mm, cfg.v_hidden))?.transpose(1, 2)?.contiguous()?.reshape((m, mm * cfg.v_hidden))?;
    let x = linear_bias(w, "downsample", &x)?;
    // 병합기
    let h = linear(w, "merger.proj", &x)?;
    let h = merger_norm(w, &h)?;
    let h = if !h.device().is_cpu() && verify::vis_ops_trusted(h.device()) {
        candle_core::vis_ops::fused_bias_gelu(&h, None, candle_core::vis_ops::GeluMode::ExactErf)?
    } else {
        h.gelu_erf()?
    };
    let h_f32 = if h.dtype() == DType::F32 { h } else { h.to_dtype(DType::F32)? };
    let act = w.fused_gate_up_silu(
        &format!("{P}.merger.gate_proj.weight"),
        &format!("{P}.merger.up_proj.weight"),
        &h_f32,
    )?;
    linear(w, "merger.down_proj", &act)
}

fn prepare_pruned_input(
    cfg: &GocrConfig,
    img: &PreparedImage,
    plan: &zoro_runtime::vision_prune::PrunedGrid,
    device: &Device,
) -> Result<(Tensor, VisionRope, usize)> {
    let plen = cfg.patch_len();
    let n_kept = plan.kept_patch_indices.len();
    let mut kept_px = Vec::with_capacity(n_kept * plen);
    for &pidx in &plan.kept_patch_indices {
        let off = pidx as usize * plen;
        kept_px.extend_from_slice(&img.patches[off..off + plen]);
    }
    let full = vision_rope_parts(cfg, img.grid_h, img.grid_w, device)?;
    let idx_t = Tensor::from_slice(&plan.kept_patch_indices, (n_kept,), device)?;
    let cos = full.rope.cos().index_select(&idx_t, 0)?;
    let sin = full.rope.sin().index_select(&idx_t, 0)?;
    let patch_yx = full.patch_yx.index_select(&idx_t, 0)?;
    Ok((
        Tensor::from_vec(kept_px, (n_kept, plen), device)?,
        VisionRope {
            rope: Rope::from_tables(cos, sin)?,
            patch_yx,
            inv_freq: full.inv_freq,
        },
        n_kept,
    ))
}

/// 프루닝 모드(`Off | Halo1HopScatter | Halo1HopDrop`)와 선택적 전경 힌트로 이미지 한 장을 인코딩합니다.
pub fn encode_with_prune(
    cfg: &GocrConfig,
    w: &Loaded,
    img: &PreparedImage,
    mode: PruneMode,
    fg_hint: Option<&[bool]>,
    device: &Device,
) -> Result<EncodedVision> {
    let prune = if mode != PruneMode::Off {
        plan_1hop_halo_with_hint(&img.patches, img.grid_h, img.grid_w, cfg.v_merge, cfg.patch_len(), 0.05, fg_hint)
    } else {
        None
    };
    let (x, rope, n_eff) = if let Some(ref plan) = prune {
        prepare_pruned_input(cfg, img, plan, device)?
    } else {
        let n = img.n_patches();
        (
            Tensor::from_slice(&img.patches, (n, cfg.patch_len()), device)?,
            vision_rope_parts(cfg, img.grid_h, img.grid_w, device)?,
            n,
        )
    };
    let merged = run_vision_pipeline(cfg, w, x, &rope, 1, n_eff)?;
    match (prune, mode) {
        (Some(ref plan), PruneMode::Halo1HopDrop) => {
            let wm = img.grid_w / cfg.v_merge;
            Ok(EncodedVision { tokens: merged, kept_coords: Some(plan.kept_coords(wm)) })
        }
        (Some(ref plan), _) => Ok(EncodedVision { tokens: scatter_groups(&merged, plan, device)?, kept_coords: None }),
        (None, _) => Ok(EncodedVision { tokens: merged, kept_coords: None }),
    }
}

/// 이미지 한 장을 이미지 토큰으로 바꿉니다. 결과는 `[병합 토큰 수, 1536]` F32 이고 `w` 의 장치에 있습니다.
pub fn encode(cfg: &GocrConfig, w: &Loaded, img: &PreparedImage, device: &Device) -> Result<Tensor> {
    let mode = match PruneMode::from_env() {
        PruneMode::Off => PruneMode::Off,
        _ => PruneMode::Halo1HopScatter,
    };
    Ok(encode_with_prune(cfg, w, img, mode, None, device)?.tokens)
}

/// 격자가 같은 이미지들을 한 번에 이미지 토큰으로 바꿉니다. 결과는 이미지 순서대로 이어 붙인 `[B × 병합 토큰 수, 1536]` 입니다.
pub fn encode_batch(cfg: &GocrConfig, w: &Loaded, imgs: &[&PreparedImage], device: &Device) -> Result<Tensor> {
    let first = imgs.first().context("이미지가 없습니다")?;
    if imgs.iter().any(|i| (i.grid_h, i.grid_w) != (first.grid_h, first.grid_w)) {
        bail!("묶음 안의 격자가 다릅니다");
    }
    let batch = imgs.len();
    if batch == 1 {
        return encode(cfg, w, first, device);
    }
    let n = batch * first.n_patches();
    let patches: Vec<f32> = imgs.iter().flat_map(|i| i.patches.iter().copied()).collect();
    let x = Tensor::from_vec(patches, (n, cfg.patch_len()), device)?;
    let rope = vision_rope_parts(cfg, first.grid_h, first.grid_w, device)?;
    run_vision_pipeline(cfg, w, x, &rope, batch, n)
}

#[doc(hidden)]
pub fn check_vision_matches_cpu() -> Result<()> {
    use zoro_runtime::accel;
    use zoro_runtime::residency::{Budget, Group, ModelId, ModelSpec, Phase, Residency};
    use zoro_runtime::verify::{det_normal, rel_err};
    use zoro_runtime::weights::testing::{write_gguf, TempDir};
    use zoro_runtime::weights::WeightFile;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;
    use std::sync::Arc;

    let c = GocrConfig {
        n_layers: 1, hidden: 16, ffn: 32, vocab: 100, n_heads: 4, n_kv_heads: 2, head_dim: 8,
        rms_eps: 1e-5, rope_theta: 10000.0, rope_sections: [2, 1, 1],
        v_depth: 1, v_hidden: 32, v_ffn: 64, v_heads: 2, v_patch: 2, v_merge: 2, v_out: 16, v_rms_eps: 1e-5,
        image_token: 90, image_start: 91, image_end: 92, eos: vec![99],
    };
    let (d, out, ffn, m, head) = (32usize, 16usize, 64usize, 24usize, 16usize);
    let mut list: Vec<(String, Vec<usize>)> = vec![
        ("patch_embed.proj.weight".into(), vec![d, 6, 2, 2]),
        ("patch_embed.proj.bias".into(), vec![d]),
        ("post_layernorm.weight".into(), vec![d]),
        ("downsample.weight".into(), vec![out, d, 2, 2]),
        ("downsample.bias".into(), vec![out]),
        ("merger.proj.weight".into(), vec![out, out]),
        ("merger.post_projection_norm.weight".into(), vec![out]),
        ("merger.post_projection_norm.bias".into(), vec![out]),
        ("merger.gate_proj.weight".into(), vec![m, out]),
        ("merger.up_proj.weight".into(), vec![m, out]),
        ("merger.down_proj.weight".into(), vec![out, m]),
    ];
    for (name, shape) in [
        ("norm1.weight", vec![d]), ("norm2.weight", vec![d]),
        ("attn.qkv.weight", vec![3 * d, d]), ("attn.qkv.bias", vec![3 * d]),
        ("attn.q_norm.weight", vec![head]), ("attn.k_norm.weight", vec![head]),
        ("attn.proj.weight", vec![d, d]), ("attn.proj.bias", vec![d]),
        ("mlp.gate_proj.weight", vec![ffn, d]), ("mlp.gate_proj.bias", vec![ffn]),
        ("mlp.up_proj.weight", vec![ffn, d]), ("mlp.up_proj.bias", vec![ffn]),
        ("mlp.down_proj.weight", vec![d, ffn]), ("mlp.down_proj.bias", vec![d]),
    ] {
        list.push((format!("blocks.0.{name}"), shape));
    }
    let tensors: Vec<(String, Tensor, GgmlDType)> = list
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape))| {
            let n = shape.iter().product();
            let v: Vec<f32> = det_normal(n, 200 + i as u64).into_iter().map(|x| x * 0.3).collect();
            (format!("model.visual.{name}"), Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), GgmlDType::F32)
        })
        .collect();
    let dir = TempDir::new("gocr-gpu");
    let path = dir.0.join("gocr-vision.gguf");
    write_gguf(&path, &[("general.architecture", Value::String("gocr".into())), ("gocr.block_count", Value::U32(0))], &tensors)?;
    let spec = ModelSpec::new(ModelId::Gocr, Arc::new(WeightFile::open(&path)?)).with_prepare(PREPARE);

    let device = accel::test_gpu();
    let images: Vec<PreparedImage> = (0..3).map(|s| PreparedImage { patches: det_normal(4 * 6 * 12, 40 + s), grid_h: 4, grid_w: 6 }).collect();
    let refs: Vec<&PreparedImage> = images.iter().collect();
    let on = |d: &Device| -> Result<Tensor> {
        let mut res = Residency::new(d.clone(), Budget::unlimited());
        let h = res.enter(&spec, &Phase::new("비전", [Group::Vision]))?;
        Ok(encode_batch(&c, &h[0], &refs, d)?.to_device(&Device::Cpu)?)
    };
    let err = rel_err(&on(&device)?, &on(&Device::Cpu)?)?;
    assert!(err < 1e-3, "{err}");

    // Vulkan `dense_linear` 회귀 검증: 8 < M < 96 (`M=40`, `W=[512, 512]`, FLOPs >= 4M) BF16 · F32 정밀도 확인
    {
        use zoro_runtime::residency::dense_linear;
        let x_c = Tensor::from_vec(det_normal(40 * 512, 601), (40, 512), &Device::Cpu)?;
        let w_c = Tensor::from_vec(det_normal(512 * 512, 602), (512, 512), &Device::Cpu)?;
        let want = x_c.matmul(&w_c.t()?)?;
        let x_g = x_c.to_device(&device)?;
        let got_f32 = dense_linear(&x_g, &w_c.to_device(&device)?)?.to_device(&Device::Cpu)?;
        let e32 = rel_err(&got_f32, &want)?;
        assert!(e32 < 1e-3, "dense_linear M=40 F32 rel_err={e32}");
        let w_bf16_c = w_c.to_dtype(DType::BF16)?;
        let want_bf16 = if device.is_vulkan() {
            x_c.matmul(&w_bf16_c.to_dtype(DType::F32)?.t()?)?
        } else {
            x_c.to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
                .matmul(&w_bf16_c.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
        };
        let got_bf16 = dense_linear(&x_g, &w_bf16_c.to_device(&device)?)?.to_device(&Device::Cpu)?;
        let e16 = rel_err(&got_bf16, &want_bf16)?;
        assert!(e16 < 1e-3, "dense_linear M=40 BF16 rel_err={e16}");
    }

    println!("[DEVICE-CHECK] {} gocr 비전: CPU 대비 상대오차 {err:.1e}", accel::backend_name(&device));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gocr::{GocrInput, GocrVision, VisionFeatures};
    use crate::ocr::{PhaseCtx, VisionEncoder};
    use zoro_runtime::residency::{Budget, Group, ModelId, ModelSpec, Phase, Residency};
    use zoro_runtime::verify::det_normal;
    use zoro_runtime::weights::testing::{write_gguf, TempDir};
    use zoro_runtime::weights::WeightFile;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;
    use std::sync::Arc;

    fn cfg() -> GocrConfig {
        GocrConfig {
            n_layers: 1,
            hidden: 16,
            ffn: 32,
            vocab: 100,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            rope_sections: [2, 1, 1],
            v_depth: 1,
            v_hidden: 32,
            v_ffn: 64,
            v_heads: 2,
            v_patch: 2,
            v_merge: 2,
            v_out: 16,
            v_rms_eps: 1e-5,
            image_token: 90,
            image_start: 91,
            image_end: 92,
            eos: vec![99],
        }
    }

    /// `cfg()` 크기의 작은 비전 가중치 파일
    fn tiny_spec(dir: &TempDir) -> ModelSpec {
        let (d, out, ffn, m, head) = (32usize, 16usize, 64usize, 24usize, 16usize);
        let mut list: Vec<(String, Vec<usize>)> = vec![
            ("patch_embed.proj.weight".into(), vec![d, 6, 2, 2]),
            ("patch_embed.proj.bias".into(), vec![d]),
            ("post_layernorm.weight".into(), vec![d]),
            ("downsample.weight".into(), vec![out, d, 2, 2]),
            ("downsample.bias".into(), vec![out]),
            ("merger.proj.weight".into(), vec![out, out]),
            ("merger.post_projection_norm.weight".into(), vec![out]),
            ("merger.post_projection_norm.bias".into(), vec![out]),
            ("merger.gate_proj.weight".into(), vec![m, out]),
            ("merger.up_proj.weight".into(), vec![m, out]),
            ("merger.down_proj.weight".into(), vec![out, m]),
        ];
        let b = "blocks.0";
        for (name, shape) in [
            ("norm1.weight", vec![d]),
            ("norm2.weight", vec![d]),
            ("attn.qkv.weight", vec![3 * d, d]),
            ("attn.qkv.bias", vec![3 * d]),
            ("attn.q_norm.weight", vec![head]),
            ("attn.k_norm.weight", vec![head]),
            ("attn.proj.weight", vec![d, d]),
            ("attn.proj.bias", vec![d]),
            ("mlp.gate_proj.weight", vec![ffn, d]),
            ("mlp.gate_proj.bias", vec![ffn]),
            ("mlp.up_proj.weight", vec![ffn, d]),
            ("mlp.up_proj.bias", vec![ffn]),
            ("mlp.down_proj.weight", vec![d, ffn]),
            ("mlp.down_proj.bias", vec![d]),
        ] {
            list.push((format!("{b}.{name}"), shape));
        }
        let tensors: Vec<(String, Tensor, GgmlDType)> = list
            .into_iter()
            .enumerate()
            .map(|(i, (name, shape))| {
                let n = shape.iter().product();
                let v: Vec<f32> = det_normal(n, 200 + i as u64).into_iter().map(|x| x * 0.3).collect();
                (format!("model.visual.{name}"), Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), GgmlDType::F32)
            })
            .collect();
        let path = dir.0.join("gocr-vision.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("gocr".into())), ("gocr.block_count", Value::U32(0))], &tensors).unwrap();
        ModelSpec::new(ModelId::Gocr, Arc::new(WeightFile::open(&path).unwrap())).with_prepare(PREPARE)
    }

    fn image(seed: u64, grid_h: usize, grid_w: usize) -> PreparedImage {
        PreparedImage { patches: det_normal(grid_h * grid_w * 12, seed), grid_h, grid_w }
    }

    fn close(a: &Tensor, b: &Tensor) -> Result<()> {
        let (a, b) = (a.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?);
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-4, "[{i}] {x} != {y}");
        }
        Ok(())
    }

    #[test]
    fn images_read_together_match_images_read_one_by_one() -> Result<()> {
        let dir = TempDir::new("gocr-batch");
        let spec = tiny_spec(&dir);
        let c = cfg();
        let shared = Residency::shared(Device::Cpu, Budget::unlimited());
        let mut res = shared.lock().unwrap();
        let h = res.enter(&spec, &Phase::new("비전", [Group::Vision]))?;
        let images: Vec<PreparedImage> = (0..3).map(|s| image(40 + s, 4, 6)).collect();
        let refs: Vec<&PreparedImage> = images.iter().collect();
        let together = encode_batch(&c, &h[0], &refs, &Device::Cpu)?;
        assert_eq!(together.dims(), &[18, 16], "이미지마다 병합 토큰 6개");
        for (i, img) in images.iter().enumerate() {
            close(&together.narrow(0, i * 6, 6)?, &encode(&c, &h[0], img, &Device::Cpu)?)?;
        }
        let a = encode(&c, &h[0], &images[0], &Device::Cpu)?;
        let b = encode(&c, &h[0], &images[1], &Device::Cpu)?;
        assert!((a - b)?.abs()?.max_all()?.to_scalar::<f32>()? > 1e-3, "서로 다른 이미지는 결과가 달라야 합니다");
        assert!(encode_batch(&c, &h[0], &[&images[0], &image(9, 4, 4)], &Device::Cpu).is_err(), "격자가 다르면 묶지 않습니다");
        assert!(encode_batch(&c, &h[0], &[], &Device::Cpu).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "GPU 가 필요합니다"]
    fn device_vision_matches_the_cpu() -> Result<()> {
        super::check_vision_matches_cpu()
    }

    #[test]
    fn grouping_by_grid_keeps_the_input_order() -> Result<()> {
        let dir = TempDir::new("gocr-order");
        let spec = tiny_spec(&dir);
        let shared = Residency::shared(Device::Cpu, Budget::unlimited());
        let mut res = shared.lock().unwrap();
        let h = res.enter(&spec, &Phase::new("비전", [Group::Vision]))?;
        let grids = [(4, 6), (4, 4), (4, 6), (2, 2), (4, 4)];
        let inputs: Vec<GocrInput> = grids.iter().enumerate().map(|(i, &(gh, gw))| GocrInput::new(image(60 + i as u64, gh, gw), format!("{i}"))).collect();
        let ctx = PhaseCtx { residency: &res };
        let batched = GocrVision { cfg: Arc::new(cfg()), batching: true }.encode_many(&ctx, &h[0], &inputs)?;
        let single = GocrVision { cfg: Arc::new(cfg()), batching: false }.encode_many(&ctx, &h[0], &inputs)?;
        assert_eq!(batched.len(), inputs.len());
        for (i, (a, b)) in batched.iter().zip(&single).enumerate() {
            let VisionFeatures { tokens, rows, cols, prompt, .. } = a;
            assert_eq!((*rows, *cols), (grids[i].0 / 2, grids[i].1 / 2));
            assert_eq!(prompt, &format!("{i}"));
            close(tokens, &b.tokens)?;
        }
        Ok(())
    }

    #[test]
    fn conv_weights_are_flattened_like_a_linear_layer() -> Result<()> {
        // 시간축 합: 채널 c 의 두 프레임 가중치를 더한 값이어야 합니다.
        let (d, h, w) = (2usize, 2usize, 2usize);
        let raw = det_normal(d * 6 * h * w, 3);
        let t = Tensor::from_vec(raw.clone(), (d, 6, h, w), &Device::Cpu)?;
        let out = prepare("model.visual.patch_embed.proj.weight", t)?;
        assert_eq!(out.dims(), &[d, 3 * h * w]);
        let v = out.flatten_all()?.to_vec1::<f32>()?;
        for dd in 0..d {
            for c in 0..3 {
                for p in 0..h * w {
                    let a = raw[(dd * 6 + c * 2) * h * w + p];
                    let b = raw[(dd * 6 + c * 2 + 1) * h * w + p];
                    assert!((v[(dd * 3 + c) * h * w + p] - (a + b)).abs() < 1e-5);
                }
            }
        }
        let t = Tensor::zeros((4, 3, 2, 2), DType::F32, &Device::Cpu)?;
        assert_eq!(prepare("model.visual.downsample.weight", t)?.dims(), &[4, 12]);
        let t = Tensor::zeros((4, 3), DType::F32, &Device::Cpu)?;
        assert_eq!(prepare("model.visual.blocks.0.attn.proj.weight", t)?.dims(), &[4, 3], "다른 가중치는 그대로");
        Ok(())
    }

    #[test]
    fn rope_tables_use_row_then_column_positions() -> Result<()> {
        let c = cfg();
        // 패치 4×2, 병합 2: 병합 행 2 × 병합 열 1
        let rope = vision_rope_parts(&c, 4, 2, &Device::Cpu)?.rope;
        let x = Tensor::ones((1, 8, c.v_head_dim() * 4), DType::F32, &Device::Cpu);
        assert!(x.is_ok());
        // v_head_dim 16: half 8, 축당 주파수 4. 첫 패치(0,0)는 모든 각이 0 이라 항등
        let id = Tensor::from_vec(det_normal(8 * 16, 5), (1, 8, 16), &Device::Cpu)?;
        let out = rope.apply(&id)?;
        let (a, b) = (out.flatten_all()?.to_vec1::<f32>()?, id.flatten_all()?.to_vec1::<f32>()?);
        for i in 0..16 {
            assert!((a[i] - b[i]).abs() < 1e-6, "위치 (0,0) 은 회전하지 않습니다");
        }
        // 두 번째 패치 (0,1): 행 주파수(앞 4개)는 각 0, 열 주파수(뒤 4개)는 각이 있음
        assert!((a[16] - b[16]).abs() < 1e-6, "행 축 주파수는 행 0 에서 회전하지 않습니다");
        assert!(a[16..32].iter().zip(&b[16..32]).any(|(p, q)| (p - q).abs() > 1e-3), "열 축은 회전합니다");
        Ok(())
    }

    #[test]
    fn unshuffle_recovers_row_major_coordinates() -> Result<()> {
        let (gh, gw, m) = (4usize, 6usize, 2usize);
        let mut vals = Vec::with_capacity(gh * gw);
        for mr in 0..gh / m {
            for mc in 0..gw / m {
                for i in 0..m {
                    for j in 0..m {
                        let r = mr * m + i;
                        let c = mc * m + j;
                        vals.push((r * 100 + c) as f32);
                    }
                }
            }
        }
        let x = Tensor::from_vec(vals, (gh * gw, 1), &Device::Cpu)?;
        let row_major = unshuffle_merge_grid(&x, 1, gh, gw, m)?.flatten_all()?.to_vec1::<f32>()?;
        let expected: Vec<f32> = (0..gh).flat_map(|r| (0..gw).map(move |c| (r * 100 + c) as f32)).collect();
        assert_eq!(row_major, expected);
        Ok(())
    }
}
