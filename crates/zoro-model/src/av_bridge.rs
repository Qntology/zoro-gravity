//! `zoro_av_bridge`: converts variable-length `FISHER-small-0723` sub-band representations `[n_bands, 384]`
//! into Zoro-1 soft audio tokens `[K_a, 2560]` and a 256-d MRL early anomaly residual probe (`physics_mode`).
//!
//! Trained in `bfloat16`/`float32` only (never `float16`). Enforces an output Euclidean-norm + finiteness
//! watchdog (`validate_soft_tokens`) so sensor dropouts or numerical anomalies fall back to text-only cleanly.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

use zoro_cpu_kernels::{dot_f32_simd, gemm_bias, layer_norm, rms_norm, Blocking, Epilogue, PackedW};

pub const FISHER_DIM: usize = 384;
pub const BRIDGE_DIM: usize = 512;
pub const FFN_DIM: usize = 1024;
pub const ZORO_DIM: usize = 2560;
pub const TEACHER_DIM: usize = 768;
pub const PROBE_DIM: usize = 256;
pub const NUM_QUERIES: usize = 8;
pub const NUM_HEADS: usize = 8;
pub const HEAD_DIM: usize = BRIDGE_DIM / NUM_HEADS; // 64
pub const MAX_BANDS: usize = 64;
pub const NORM_EPS: f32 = 1e-6;

#[inline(always)]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.0614054 * t - 1.4531520) * t + 1.4214137) * t - 0.28449674) * t + 0.25482960) * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline(always)]
fn gelu_erf_inplace(x: &mut [f32]) {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erf_f32(*v * INV_SQRT_2));
    }
}

fn l2_normalize(v: &[f32]) -> Result<Vec<f32>> {
    if v.iter().any(|x| !x.is_finite()) {
        bail!("임베딩 벡터에 비유한 값이 있습니다");
    }
    let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        bail!("임베딩 L2 노름이 0 에 가깝습니다");
    }
    let inv = (1.0 / norm) as f32;
    Ok(v.iter().map(|x| x * inv).collect())
}

/// Output of [`AvBridge::encode_bands`].
#[derive(Debug, Clone, PartialEq)]
pub struct BridgeOutput {
    /// Row-major soft audio tokens `[num_tokens, 2560]` on CPU, verified by the Euclidean-norm watchdog.
    pub soft_tokens: Vec<f32>,
    pub num_tokens: usize,
    /// Full 768-d L2-normalized teacher-aligned trajectory vector.
    pub emb_768: Vec<f32>,
    /// MRL 256-d L2-normalized vector (`emb_768[..256]` re-normalized).
    pub emb_256: Vec<f32>,
    /// Trained binary early anomaly probability (`0.0 ..= 1.0`).
    pub anomaly_score: f32,
    /// Cosine residual from learned normal acoustic prototype (`1.0 - dot(emb_256, normal_proto_256)`).
    pub spectral_residual: f32,
    /// Minimum and maximum token L2 norms observed in `soft_tokens`.
    pub token_norm_range: (f32, f32),
}

/// CPU-resident multimodal acoustic bridge & 256-d MRL residual probe (`zoro_av_bridge.safetensors`).
pub struct AvBridge {
    num_queries: usize,
    in_proj_w: PackedW,
    in_proj_b: Vec<f32>,
    in_norm_w: Vec<f32>,
    in_norm_b: Vec<f32>,
    band_pos_embed: Vec<f32>, // [MAX_BANDS, 512]
    slot_embed: Vec<f32>,     // [2, 512]
    queries: Vec<f32>,        // [K_a, 512]
    q_norm_w: Vec<f32>,
    q_norm_b: Vec<f32>,
    kv_norm_w: Vec<f32>,
    kv_norm_b: Vec<f32>,
    q_proj_w: PackedW,
    q_proj_b: Vec<f32>,
    k_proj_w: PackedW,
    k_proj_b: Vec<f32>,
    v_proj_w: PackedW,
    v_proj_b: Vec<f32>,
    o_proj_w: PackedW,
    o_proj_b: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    ffn_norm_b: Vec<f32>,
    ffn_fc1_w: PackedW,
    ffn_fc1_b: Vec<f32>,
    ffn_fc2_w: PackedW,
    ffn_fc2_b: Vec<f32>,
    align_norm_w: Vec<f32>,
    align_norm_b: Vec<f32>,
    align_fc1_w: PackedW,
    align_fc1_b: Vec<f32>,
    align_fc2_w: PackedW,
    align_fc2_b: Vec<f32>,
    probe_w: Vec<f32>,
    probe_b: f32,
    normal_proto_256: Vec<f32>,
    proj_norm_w: Vec<f32>,
    proj_norm_b: Vec<f32>,
    proj_fc1_w: PackedW,
    proj_fc1_b: Vec<f32>,
    proj_fc2_w: PackedW,
    proj_fc2_b: Vec<f32>,
    out_rms_w: Vec<f32>,
    pub norm_min: f32,
    pub norm_max: f32,
    pub anomaly_threshold: f32,
}

fn load_f32_vec(tensors: &HashMap<String, Tensor>, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let t = tensors.get(name).with_context(|| format!("av_bridge 텐서가 없습니다: {name}"))?;
    if t.dtype() == DType::F16 {
        bail!("정밀도 가드레일 위반: {name} 은 float16 일 수 없습니다 (BF16/F32 만 허용)");
    }
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if v.len() != expected_len {
        bail!("{name} 길이 {} != 예상 {expected_len}", v.len());
    }
    if v.iter().any(|x| !x.is_finite()) {
        bail!("{name} 에 NaN 또는 무한대가 있습니다");
    }
    Ok(v)
}

fn load_packed_linear(tensors: &HashMap<String, Tensor>, prefix: &str, out_dim: usize, in_dim: usize) -> Result<(PackedW, Vec<f32>)> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let wt = tensors.get(&w_name).with_context(|| format!("av_bridge 텐서가 없습니다: {w_name}"))?;
    if wt.dtype() == DType::F16 {
        bail!("정밀도 가드레일 위반: {w_name} 은 float16 일 수 없습니다 (BF16/F32 만 허용)");
    }
    if wt.dims() != [out_dim, in_dim] {
        bail!("{w_name} 모양 {:?} != [{out_dim}, {in_dim}]", wt.dims());
    }
    let w = wt.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if w.iter().any(|x| !x.is_finite()) {
        bail!("{w_name} 에 NaN 또는 무한대가 있습니다");
    }
    let b = load_f32_vec(tensors, &b_name, out_dim)?;
    Ok((PackedW::pack_padded(&w, out_dim, in_dim), b))
}

fn load_scalar_or(tensors: &HashMap<String, Tensor>, name: &str, default: f32) -> Result<f32> {
    match tensors.get(name) {
        Some(t) => {
            if t.dtype() == DType::F16 {
                bail!("정밀도 가드레일 위반: {name} 은 float16 일 수 없습니다 (BF16/F32 만 허용)");
            }
            let f = t.to_dtype(DType::F32)?;
            let x = if f.dims().is_empty() {
                f.to_scalar::<f32>()?
            } else {
                let v = f.flatten_all()?.to_vec1::<f32>()?;
                *v.first().with_context(|| format!("{name} 스칼라가 비었습니다"))?
            };
            if !x.is_finite() {
                bail!("{name} 값이 비유한합니다: {x}");
            }
            Ok(x)
        }
        None => Ok(default),
    }
}

impl AvBridge {
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("av_bridge 를 읽을 수 없습니다: {}", path.display()))?;
        Self::from_tensors(&tensors)
    }

    pub fn from_tensors(tensors: &HashMap<String, Tensor>) -> Result<Self> {
        let q_tensor = tensors.get("queries").context("av_bridge 텐서가 없습니다: queries")?;
        let dims = q_tensor.dims();
        if dims.len() != 2 || dims[1] != BRIDGE_DIM || dims[0] == 0 {
            bail!("queries 모양 {dims:?} != [K_a, {BRIDGE_DIM}]");
        }
        let num_queries = dims[0];
        let queries = load_f32_vec(tensors, "queries", num_queries * BRIDGE_DIM)?;

        let (in_proj_w, in_proj_b) = load_packed_linear(tensors, "in_proj", BRIDGE_DIM, FISHER_DIM)?;
        let in_norm_w = load_f32_vec(tensors, "in_norm.weight", BRIDGE_DIM)?;
        let in_norm_b = load_f32_vec(tensors, "in_norm.bias", BRIDGE_DIM)?;
        let band_pos_embed = load_f32_vec(tensors, "band_pos_embed", MAX_BANDS * BRIDGE_DIM)?;
        let slot_embed = load_f32_vec(tensors, "slot_embed", 2 * BRIDGE_DIM)?;

        let q_norm_w = load_f32_vec(tensors, "q_norm.weight", BRIDGE_DIM)?;
        let q_norm_b = load_f32_vec(tensors, "q_norm.bias", BRIDGE_DIM)?;
        let kv_norm_w = load_f32_vec(tensors, "kv_norm.weight", BRIDGE_DIM)?;
        let kv_norm_b = load_f32_vec(tensors, "kv_norm.bias", BRIDGE_DIM)?;
        let (q_proj_w, q_proj_b) = load_packed_linear(tensors, "q_proj", BRIDGE_DIM, BRIDGE_DIM)?;
        let (k_proj_w, k_proj_b) = load_packed_linear(tensors, "k_proj", BRIDGE_DIM, BRIDGE_DIM)?;
        let (v_proj_w, v_proj_b) = load_packed_linear(tensors, "v_proj", BRIDGE_DIM, BRIDGE_DIM)?;
        let (o_proj_w, o_proj_b) = load_packed_linear(tensors, "o_proj", BRIDGE_DIM, BRIDGE_DIM)?;

        let ffn_norm_w = load_f32_vec(tensors, "ffn_norm.weight", BRIDGE_DIM)?;
        let ffn_norm_b = load_f32_vec(tensors, "ffn_norm.bias", BRIDGE_DIM)?;
        let (ffn_fc1_w, ffn_fc1_b) = load_packed_linear(tensors, "ffn_fc1", FFN_DIM, BRIDGE_DIM)?;
        let (ffn_fc2_w, ffn_fc2_b) = load_packed_linear(tensors, "ffn_fc2", BRIDGE_DIM, FFN_DIM)?;

        let align_norm_w = load_f32_vec(tensors, "align_norm.weight", BRIDGE_DIM)?;
        let align_norm_b = load_f32_vec(tensors, "align_norm.bias", BRIDGE_DIM)?;
        let (align_fc1_w, align_fc1_b) = load_packed_linear(tensors, "align_fc1", TEACHER_DIM, BRIDGE_DIM)?;
        let (align_fc2_w, align_fc2_b) = load_packed_linear(tensors, "align_fc2", TEACHER_DIM, TEACHER_DIM)?;
        let probe_w = load_f32_vec(tensors, "probe.weight", PROBE_DIM)?;
        let probe_b = load_scalar_or(tensors, "probe.bias", 0.0)?;
        let normal_proto_256 = l2_normalize(&load_f32_vec(tensors, "normal_proto_256", PROBE_DIM)?)?;

        let proj_norm_w = load_f32_vec(tensors, "proj_norm.weight", BRIDGE_DIM)?;
        let proj_norm_b = load_f32_vec(tensors, "proj_norm.bias", BRIDGE_DIM)?;
        let (proj_fc1_w, proj_fc1_b) = load_packed_linear(tensors, "proj_fc1", FFN_DIM, BRIDGE_DIM)?;
        let (proj_fc2_w, proj_fc2_b) = load_packed_linear(tensors, "proj_fc2", ZORO_DIM, FFN_DIM)?;
        let out_rms_w = load_f32_vec(tensors, "out_rms_weight", ZORO_DIM)?;

        let norm_min = load_scalar_or(tensors, "norm_min", 0.05)?;
        let norm_max = load_scalar_or(tensors, "norm_max", 50.0)?;
        let anomaly_threshold = load_scalar_or(tensors, "anomaly_threshold", 0.65)?;
        if norm_min <= 0.0 || norm_max <= norm_min {
            bail!("잘못된 노름 워치독 범위: [{norm_min}, {norm_max}]");
        }

        Ok(Self {
            num_queries,
            in_proj_w,
            in_proj_b,
            in_norm_w,
            in_norm_b,
            band_pos_embed,
            slot_embed,
            queries,
            q_norm_w,
            q_norm_b,
            kv_norm_w,
            kv_norm_b,
            q_proj_w,
            q_proj_b,
            k_proj_w,
            k_proj_b,
            v_proj_w,
            v_proj_b,
            o_proj_w,
            o_proj_b,
            ffn_norm_w,
            ffn_norm_b,
            ffn_fc1_w,
            ffn_fc1_b,
            ffn_fc2_w,
            ffn_fc2_b,
            align_norm_w,
            align_norm_b,
            align_fc1_w,
            align_fc1_b,
            align_fc2_w,
            align_fc2_b,
            probe_w,
            probe_b,
            normal_proto_256,
            proj_norm_w,
            proj_norm_b,
            proj_fc1_w,
            proj_fc1_b,
            proj_fc2_w,
            proj_fc2_b,
            out_rms_w,
            norm_min,
            norm_max,
            anomaly_threshold,
        })
    }

    pub fn num_queries(&self) -> usize {
        self.num_queries
    }

    /// Validates soft tokens `[n_tokens, ZORO_DIM]` against NaN/Inf and Euclidean-norm bounds `[norm_min, norm_max]`.
    pub fn validate_soft_tokens(&self, tokens: &[f32], n_tokens: usize) -> Result<(f32, f32)> {
        if tokens.len() != n_tokens * ZORO_DIM || n_tokens == 0 {
            bail!("소프트 토큰 길이 {} != {n_tokens}×{ZORO_DIM}", tokens.len());
        }
        let mut min_n = f32::INFINITY;
        let mut max_n = 0.0f32;
        for (i, row) in tokens.chunks_exact(ZORO_DIM).enumerate() {
            if row.iter().any(|v| !v.is_finite()) {
                bail!("오디오 소프트 토큰 {i} 에 비유한 값이 있어 텍스트 전용으로 폴백합니다");
            }
            let l2 = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt() as f32;
            if l2 < self.norm_min || l2 > self.norm_max {
                bail!(
                    "오디오 소프트 토큰 {i} L2 노름 {l2:.4} 이 허용 구간 [{:.4}, {:.4}] 밖입니다",
                    self.norm_min,
                    self.norm_max
                );
            }
            min_n = min_n.min(l2);
            max_n = max_n.max(l2);
        }
        Ok((min_n, max_n))
    }

    /// Encodes `(band_idx, [384])` features for `slot_idx` (`0` single/baseline, `1` current/downstream).
    pub fn encode_bands(&self, bands: &[(usize, Vec<f32>)], slot_idx: usize) -> Result<BridgeOutput> {
        if bands.is_empty() {
            bail!("FISHER 서브밴드 특징이 비어 있습니다");
        }
        if slot_idx > 1 {
            bail!("slot_idx 는 0 또는 1 이어야 합니다: {slot_idx}");
        }
        let nb = bands.len();
        let mut flat_in = Vec::with_capacity(nb * FISHER_DIM);
        for (idx, vec) in bands {
            if vec.len() != FISHER_DIM {
                bail!("밴드 {idx} 차원 {} != {FISHER_DIM}", vec.len());
            }
            if vec.iter().any(|v| !v.is_finite()) {
                bail!("밴드 {idx} 에 비유한 값이 있습니다");
            }
            flat_in.extend_from_slice(vec);
        }

        let blk = Blocking::default();
        let mut projected = vec![0.0f32; nb * BRIDGE_DIM];
        gemm_bias(&flat_in, nb, &self.in_proj_w, Some(&self.in_proj_b), &mut projected, blk, Epilogue::Store, 1);

        let slot = &self.slot_embed[slot_idx * BRIDGE_DIM..(slot_idx + 1) * BRIDGE_DIM];
        for (row_i, (band_idx, _)) in bands.iter().enumerate() {
            let b = (*band_idx).min(MAX_BANDS - 1);
            let bpos = &self.band_pos_embed[b * BRIDGE_DIM..(b + 1) * BRIDGE_DIM];
            let dst = &mut projected[row_i * BRIDGE_DIM..(row_i + 1) * BRIDGE_DIM];
            for j in 0..BRIDGE_DIM {
                dst[j] += bpos[j] + slot[j];
            }
        }
        let mut kv_raw = vec![0.0f32; nb * BRIDGE_DIM];
        layer_norm(&projected, BRIDGE_DIM, &self.in_norm_w, Some(&self.in_norm_b), NORM_EPS, &mut kv_raw);

        let ka = self.num_queries;
        let mut qn = vec![0.0f32; ka * BRIDGE_DIM];
        let mut kn = vec![0.0f32; nb * BRIDGE_DIM];
        layer_norm(&self.queries, BRIDGE_DIM, &self.q_norm_w, Some(&self.q_norm_b), NORM_EPS, &mut qn);
        layer_norm(&kv_raw, BRIDGE_DIM, &self.kv_norm_w, Some(&self.kv_norm_b), NORM_EPS, &mut kn);

        let mut q = vec![0.0f32; ka * BRIDGE_DIM];
        let mut k = vec![0.0f32; nb * BRIDGE_DIM];
        let mut v = vec![0.0f32; nb * BRIDGE_DIM];
        gemm_bias(&qn, ka, &self.q_proj_w, Some(&self.q_proj_b), &mut q, blk, Epilogue::Store, 1);
        gemm_bias(&kn, nb, &self.k_proj_w, Some(&self.k_proj_b), &mut k, blk, Epilogue::Store, 1);
        gemm_bias(&kn, nb, &self.v_proj_w, Some(&self.v_proj_b), &mut v, blk, Epilogue::Store, 1);

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let mut ctx = vec![0.0f32; ka * BRIDGE_DIM];
        let mut scores = vec![0.0f32; nb];
        for qi in 0..ka {
            let out_row = &mut ctx[qi * BRIDGE_DIM..(qi + 1) * BRIDGE_DIM];
            for h in 0..NUM_HEADS {
                let qh = &q[qi * BRIDGE_DIM + h * HEAD_DIM..qi * BRIDGE_DIM + (h + 1) * HEAD_DIM];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..nb {
                    let kh = &k[ki * BRIDGE_DIM + h * HEAD_DIM..ki * BRIDGE_DIM + (h + 1) * HEAD_DIM];
                    let s = dot_f32_simd(qh, kh) * scale;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f32;
                for ki in 0..nb {
                    let p = (scores[ki] - mx).exp();
                    scores[ki] = p;
                    sum += p;
                }
                let inv = 1.0 / sum;
                let dst = &mut out_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                for ki in 0..nb {
                    let p = scores[ki] * inv;
                    let vh = &v[ki * BRIDGE_DIM + h * HEAD_DIM..ki * BRIDGE_DIM + (h + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        dst[d] = p.mul_add(vh[d], dst[d]);
                    }
                }
            }
        }

        let mut attn_o = vec![0.0f32; ka * BRIDGE_DIM];
        gemm_bias(&ctx, ka, &self.o_proj_w, Some(&self.o_proj_b), &mut attn_o, blk, Epilogue::Store, 1);
        let mut z = vec![0.0f32; ka * BRIDGE_DIM];
        for j in 0..z.len() {
            z[j] = self.queries[j] + attn_o[j];
        }

        let mut ffn_in = vec![0.0f32; ka * BRIDGE_DIM];
        layer_norm(&z, BRIDGE_DIM, &self.ffn_norm_w, Some(&self.ffn_norm_b), NORM_EPS, &mut ffn_in);
        let mut ffn_hid = vec![0.0f32; ka * FFN_DIM];
        let mut ffn_out = vec![0.0f32; ka * BRIDGE_DIM];
        gemm_bias(&ffn_in, ka, &self.ffn_fc1_w, Some(&self.ffn_fc1_b), &mut ffn_hid, blk, Epilogue::Store, 1);
        gelu_erf_inplace(&mut ffn_hid);
        gemm_bias(&ffn_hid, ka, &self.ffn_fc2_w, Some(&self.ffn_fc2_b), &mut ffn_out, blk, Epilogue::Store, 1);
        for j in 0..z.len() {
            z[j] += ffn_out[j];
        }

        // Mean pool for 768d / MRL 256d probe.
        let mut pooled = vec![0.0f32; BRIDGE_DIM];
        for qi in 0..ka {
            for j in 0..BRIDGE_DIM {
                pooled[j] += z[qi * BRIDGE_DIM + j];
            }
        }
        let inv_ka = 1.0 / (ka as f32);
        for j in 0..BRIDGE_DIM {
            pooled[j] *= inv_ka;
        }
        let mut align_in = vec![0.0f32; BRIDGE_DIM];
        layer_norm(&pooled, BRIDGE_DIM, &self.align_norm_w, Some(&self.align_norm_b), NORM_EPS, &mut align_in);
        let mut align_h = vec![0.0f32; TEACHER_DIM];
        let mut align_raw = vec![0.0f32; TEACHER_DIM];
        gemm_bias(&align_in, 1, &self.align_fc1_w, Some(&self.align_fc1_b), &mut align_h, blk, Epilogue::Store, 1);
        gelu_erf_inplace(&mut align_h);
        gemm_bias(&align_h, 1, &self.align_fc2_w, Some(&self.align_fc2_b), &mut align_raw, blk, Epilogue::Store, 1);

        let emb_768 = l2_normalize(&align_raw)?;
        let emb_256 = l2_normalize(&align_raw[..PROBE_DIM])?;
        let logit = dot_f32_simd(&self.probe_w, &emb_256) + self.probe_b;
        let anomaly_score = 1.0 / (1.0 + (-logit).exp());
        let spectral_residual = 1.0 - dot_f32_simd(&emb_256, &self.normal_proto_256);

        // Soft tokens [K_a, 2560].
        let mut pnorm = vec![0.0f32; ka * BRIDGE_DIM];
        layer_norm(&z, BRIDGE_DIM, &self.proj_norm_w, Some(&self.proj_norm_b), NORM_EPS, &mut pnorm);
        let mut phid = vec![0.0f32; ka * FFN_DIM];
        let mut praw = vec![0.0f32; ka * ZORO_DIM];
        gemm_bias(&pnorm, ka, &self.proj_fc1_w, Some(&self.proj_fc1_b), &mut phid, blk, Epilogue::Store, 1);
        gelu_erf_inplace(&mut phid);
        gemm_bias(&phid, ka, &self.proj_fc2_w, Some(&self.proj_fc2_b), &mut praw, blk, Epilogue::Store, 1);

        let mut soft_tokens = vec![0.0f32; ka * ZORO_DIM];
        rms_norm(&praw, ZORO_DIM, &self.out_rms_w, NORM_EPS, &mut soft_tokens);
        let token_norm_range = self.validate_soft_tokens(&soft_tokens, ka)?;

        Ok(BridgeOutput {
            soft_tokens,
            num_tokens: ka,
            emb_768,
            emb_256,
            anomaly_score,
            spectral_residual,
            token_norm_range,
        })
    }

    /// Encodes a paired comparison `(reference_bands [slot 0], current_bands [slot 1])` into `[2*K_a, 2560]`.
    pub fn encode_pair(&self, reference: &[(usize, Vec<f32>)], current: &[(usize, Vec<f32>)]) -> Result<BridgeOutput> {
        let a = self.encode_bands(reference, 0)?;
        let b = self.encode_bands(current, 1)?;
        let mut combined = Vec::with_capacity(a.soft_tokens.len() + b.soft_tokens.len());
        combined.extend_from_slice(&a.soft_tokens);
        combined.extend_from_slice(&b.soft_tokens);
        let n_tokens = a.num_tokens + b.num_tokens;
        let token_norm_range = self.validate_soft_tokens(&combined, n_tokens)?;
        Ok(BridgeOutput {
            soft_tokens: combined,
            num_tokens: n_tokens,
            emb_768: b.emb_768,
            emb_256: b.emb_256,
            anomaly_score: b.anomaly_score,
            spectral_residual: b.spectral_residual,
            token_norm_range,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_bridge_tensors(out_scale: f32) -> HashMap<String, Tensor> {
        use zoro_runtime::verify::det_normal;
        let mut m = HashMap::new();
        let mut put = |name: &str, v: Vec<f32>, dims: Vec<usize>| {
            m.insert(name.to_string(), Tensor::from_vec(v, dims, &Device::Cpu).unwrap());
        };
        let ones = |n: usize| vec![1.0f32; n];
        let zeros = |n: usize| vec![0.0f32; n];
        let det = |n: usize, seed: u64, scale: f32| det_normal(n, seed).into_iter().map(|x| x * scale).collect::<Vec<_>>();

        put("queries", det(NUM_QUERIES * BRIDGE_DIM, 1, 0.2), vec![NUM_QUERIES, BRIDGE_DIM]);
        put("in_proj.weight", det(BRIDGE_DIM * FISHER_DIM, 2, 0.05), vec![BRIDGE_DIM, FISHER_DIM]);
        put("in_proj.bias", zeros(BRIDGE_DIM), vec![BRIDGE_DIM]);
        put("in_norm.weight", ones(BRIDGE_DIM), vec![BRIDGE_DIM]);
        put("in_norm.bias", zeros(BRIDGE_DIM), vec![BRIDGE_DIM]);
        put("band_pos_embed", det(MAX_BANDS * BRIDGE_DIM, 3, 0.05), vec![MAX_BANDS, BRIDGE_DIM]);
        put("slot_embed", det(2 * BRIDGE_DIM, 4, 0.05), vec![2, BRIDGE_DIM]);

        for n in ["q_norm", "kv_norm", "ffn_norm", "align_norm", "proj_norm"] {
            put(&format!("{n}.weight"), ones(BRIDGE_DIM), vec![BRIDGE_DIM]);
            put(&format!("{n}.bias"), zeros(BRIDGE_DIM), vec![BRIDGE_DIM]);
        }
        for (i, n) in ["q_proj", "k_proj", "v_proj", "o_proj"].into_iter().enumerate() {
            put(&format!("{n}.weight"), det(BRIDGE_DIM * BRIDGE_DIM, 10 + i as u64, 0.04), vec![BRIDGE_DIM, BRIDGE_DIM]);
            put(&format!("{n}.bias"), zeros(BRIDGE_DIM), vec![BRIDGE_DIM]);
        }
        put("ffn_fc1.weight", det(FFN_DIM * BRIDGE_DIM, 20, 0.04), vec![FFN_DIM, BRIDGE_DIM]);
        put("ffn_fc1.bias", zeros(FFN_DIM), vec![FFN_DIM]);
        put("ffn_fc2.weight", det(BRIDGE_DIM * FFN_DIM, 21, 0.04), vec![BRIDGE_DIM, FFN_DIM]);
        put("ffn_fc2.bias", zeros(BRIDGE_DIM), vec![BRIDGE_DIM]);

        put("align_fc1.weight", det(TEACHER_DIM * BRIDGE_DIM, 30, 0.04), vec![TEACHER_DIM, BRIDGE_DIM]);
        put("align_fc1.bias", zeros(TEACHER_DIM), vec![TEACHER_DIM]);
        put("align_fc2.weight", det(TEACHER_DIM * TEACHER_DIM, 31, 0.04), vec![TEACHER_DIM, TEACHER_DIM]);
        put("align_fc2.bias", zeros(TEACHER_DIM), vec![TEACHER_DIM]);
        put("probe.weight", det(PROBE_DIM, 32, 0.1), vec![PROBE_DIM]);
        put("probe.bias", vec![0.0], vec![1]);
        put("normal_proto_256", det(PROBE_DIM, 33, 0.1), vec![PROBE_DIM]);

        put("proj_fc1.weight", det(FFN_DIM * BRIDGE_DIM, 40, 0.04), vec![FFN_DIM, BRIDGE_DIM]);
        put("proj_fc1.bias", zeros(FFN_DIM), vec![FFN_DIM]);
        put("proj_fc2.weight", det(ZORO_DIM * FFN_DIM, 41, 0.04), vec![ZORO_DIM, FFN_DIM]);
        put("proj_fc2.bias", zeros(ZORO_DIM), vec![ZORO_DIM]);
        put("out_rms_weight", vec![out_scale; ZORO_DIM], vec![ZORO_DIM]);
        put("norm_min", vec![0.2], vec![1]);
        put("norm_max", vec![10.0], vec![1]);
        put("anomaly_threshold", vec![0.65], vec![1]);
        m
    }

    #[test]
    fn bridge_produces_mrl_unit_vectors_and_watchdog_guards_norms() -> Result<()> {
        let bridge = AvBridge::from_tensors(&tiny_bridge_tensors(0.02))?;
        let bands = vec![(0, vec![0.1f32; FISHER_DIM]), (14, vec![0.3f32; FISHER_DIM])];
        let out = bridge.encode_bands(&bands, 0)?;
        assert_eq!(out.num_tokens, NUM_QUERIES);
        assert_eq!(out.soft_tokens.len(), NUM_QUERIES * ZORO_DIM);
        let norm256: f32 = out.emb_256.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm256 - 1.0).abs() < 1e-5, "{norm256}");
        let expected_norm = (ZORO_DIM as f32).sqrt() * 0.02; // ~ 1.012
        assert!((out.token_norm_range.0 - expected_norm).abs() < 1e-2, "{:?}", out.token_norm_range);

        let pair = bridge.encode_pair(&bands, &bands)?;
        assert_eq!(pair.num_tokens, 2 * NUM_QUERIES);

        // Norm too high triggers watchdog
        let bad_hi = AvBridge::from_tensors(&tiny_bridge_tensors(1.0))?;
        assert!(bad_hi.encode_bands(&bands, 0).is_err());

        // Rejects F16 tensor
        let mut f16_t = tiny_bridge_tensors(0.02);
        f16_t.insert("probe.weight".into(), Tensor::zeros(PROBE_DIM, DType::BF16, &Device::Cpu)?);
        assert!(AvBridge::from_tensors(&f16_t).is_ok());
        f16_t.insert("probe.weight".into(), Tensor::zeros(PROBE_DIM, DType::F16, &Device::Cpu)?);
        assert!(AvBridge::from_tensors(&f16_t).is_err());
        Ok(())
    }
}
