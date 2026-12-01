//! Pure-Rust CPU implementation of `jiangab/FISHER-small-0723` (`embed_dim=384`, `depth=12`, `num_heads=6`, `band_width=50`).
//!
//! Computes uncentered STFT log-magnitude spectrograms per sub-band (2 kHz width at 100 kHz / STFT n_fft=25*sr/1000)
//! and encodes each 50-bin frequency sub-band into a 384-d representation (`384 = 12 * 32` aligned with `zoro-cpu-kernels::PackedW`).
//! Used as a non-generative CPU signal sidecar under `models/zoro/fisher_stem.safetensors`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use zoro_cpu_kernels::{dot_f32_simd, gemm_bias, layer_norm, Blocking, Epilogue, PackedW};

pub const EMBED_DIM: usize = 384;
pub const DEPTH: usize = 12;
pub const NUM_HEADS: usize = 6;
pub const HEAD_DIM: usize = 64;
pub const MLP_DIM: usize = 1536;
pub const BAND_WIDTH: usize = 50;
pub const PATCH_SIZE: usize = 16;
pub const NORM_EPS: f32 = 1e-6;
pub const MAX_LENGTH: usize = 128;
pub const MAX_FREQ: usize = 50;
pub const MAX_TIME_FRAMES: usize = 1024;
pub const MAX_SUBBANDS: usize = 128;

const LOG_EPS: f64 = 1e-10;
const SPEC_OFFSET: f64 = 3.017344307886898;
const SPEC_SCALE: f64 = 2.1531635155379805 * 2.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubbandEnergySummary {
    pub sample_rate: u32,
    pub duration_ms: u32,
    pub num_bands: usize,
    pub rms: f32,
    pub peak_freq_hz: f32,
    pub band_0_2khz: f32,
    pub band_2_8khz: f32,
    pub band_8_20khz: f32,
    pub band_20_50khz: f32,
    pub ultrasound_ratio: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogSpec {
    /// Row-major normalized log-magnitude spectrogram `[time_frames, freq_bins]`.
    pub data: Vec<f32>,
    pub time_frames: usize,
    pub freq_bins: usize,
    pub summary: SubbandEnergySummary,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FisherOutput {
    /// `(true_band_index, [384] CLS feature)` pairs.
    pub band_features: Vec<(usize, Vec<f32>)>,
    pub time_frames: usize,
    pub freq_bins: usize,
    pub summary: SubbandEnergySummary,
    pub sha256: String,
}

pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn sha256_hex_f32(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &s in samples {
        hasher.update(s.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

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

/// Iterative in-place radix-2 Cooley-Tukey complex FFT (`inverse == false` uses exp(-i*2*pi*k*n/M)).
fn fft_radix2_inplace(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = (ang.cos(), ang.sin());
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let mut w = (1.0f64, 0.0f64);
            for k in 0..half {
                let u = buf[start + k];
                let t0 = buf[start + k + half];
                let v = (t0.0 * w.0 - t0.1 * w.1, t0.0 * w.1 + t0.1 * w.0);
                buf[start + k] = (u.0 + v.0, u.1 + v.1);
                buf[start + k + half] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

struct BluesteinDft {
    n: usize,
    m: usize,
    chirp_conj: Vec<(f64, f64)>,
    b_fft: Vec<(f64, f64)>,
    window: Vec<f64>,
}

impl BluesteinDft {
    fn new(n: usize) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let mut chirp_conj = Vec::with_capacity(n);
        let mut b = vec![(0.0f64, 0.0f64); m];
        for k in 0..n {
            // Compute phase modulo 2*n to keep precision high for large k^2.
            let kk = ((k as u64) * (k as u64)) % (2 * (n as u64));
            let angle = PI * (kk as f64) / (n as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            chirp_conj.push((cos_a, -sin_a));
            b[k] = (cos_a, sin_a);
            if k > 0 {
                b[m - k] = (cos_a, sin_a);
            }
        }
        fft_radix2_inplace(&mut b, false);
        let window: Vec<f64> = (0..n).map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / (n as f64)).cos())).collect();
        Self { n, m, chirp_conj, b_fft: b, window }
    }

    /// Transforms two real windowed frames `(f0, f1)` simultaneously into magnitudes for `0..=n/2`.
    fn stft_pair_mags(&self, f0: &[f32], f1: Option<&[f32]>, out0: &mut [f64], mut out1: Option<&mut [f64]>) {
        let n = self.n;
        let m = self.m;
        let half_bins = n / 2 + 1;
        let mut a = vec![(0.0f64, 0.0f64); m];
        match f1 {
            Some(s1) => {
                for i in 0..n {
                    let x0 = (f0[i] as f64) * self.window[i];
                    let x1 = (s1[i] as f64) * self.window[i];
                    let w = self.chirp_conj[i];
                    // Multiply (x0 + i*x1) by w
                    a[i] = (x0 * w.0 - x1 * w.1, x0 * w.1 + x1 * w.0);
                }
            }
            None => {
                for i in 0..n {
                    let x0 = (f0[i] as f64) * self.window[i];
                    let w = self.chirp_conj[i];
                    a[i] = (x0 * w.0, x0 * w.1);
                }
            }
        }
        fft_radix2_inplace(&mut a, false);
        for i in 0..m {
            let av = a[i];
            let bv = self.b_fft[i];
            a[i] = (av.0 * bv.0 - av.1 * bv.1, av.0 * bv.1 + av.1 * bv.0);
        }
        fft_radix2_inplace(&mut a, true);

        // Recover Z[k] = X0[k] + i*X1[k] for k in 0..n (all needed bins for Hermitian unpacking)
        if f1.is_some() {
            let mut z = Vec::with_capacity(n);
            for k in 0..n {
                let c = a[k];
                let w = self.chirp_conj[k];
                z.push((c.0 * w.0 - c.1 * w.1, c.0 * w.1 + c.1 * w.0));
            }
            out0[0] = z[0].0.abs();
            if let Some(o1) = out1.as_deref_mut() {
                o1[0] = z[0].1.abs();
            }
            for k in 1..half_bins {
                let zp = z[k];
                let zn = z[n - k];
                // X0[k] = 0.5 * (Z[k] + conj(Z[n-k]))
                let x0_re = 0.5 * (zp.0 + zn.0);
                let x0_im = 0.5 * (zp.1 - zn.1);
                out0[k] = x0_re.hypot(x0_im);
                if let Some(o1) = out1.as_deref_mut() {
                    // X1[k] = 0.5 * (-i) * (Z[k] - conj(Z[n-k])) = (0.5*(zp.im + zn.im), 0.5*(zn.re - zp.re))
                    let x1_re = 0.5 * (zp.1 + zn.1);
                    let x1_im = 0.5 * (zn.0 - zp.0);
                    o1[k] = x1_re.hypot(x1_im);
                }
            }
        } else {
            for k in 0..half_bins {
                let c = a[k];
                let w = self.chirp_conj[k];
                let re = c.0 * w.0 - c.1 * w.1;
                let im = c.0 * w.1 + c.1 * w.0;
                out0[k] = re.hypot(im);
            }
        }
    }
}

/// Converts a raw waveform (`samples`, `sample_rate` in Hz) to the normalized log-STFT spectrogram expected by FISHER-small-0723.
pub fn waveform_to_log_spec(samples: &[f32], sample_rate: u32) -> Result<LogSpec> {
    if samples.is_empty() {
        bail!("오디오 파형이 비어 있습니다");
    }
    if sample_rate < 1_000 {
        bail!("지원하지 않는 샘플레이트입니다: {sample_rate} Hz");
    }
    if samples.iter().any(|v| !v.is_finite()) {
        bail!("오디오 파형에 NaN 또는 무한대가 포함되어 있습니다");
    }
    let sha256 = sha256_hex_f32(samples);
    let duration_ms = ((samples.len() as f64 / sample_rate as f64) * 1000.0).round() as u32;

    let mean = samples.iter().map(|&v| v as f64).sum::<f64>() / (samples.len() as f64);
    let mut centered: Vec<f32> = samples.iter().map(|&v| ((v as f64) - mean) as f32).collect();
    let rms = (centered.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (centered.len() as f64)).sqrt() as f32;

    let n_fft = ((25 * sample_rate as usize) / 1000).max(16);
    let hop_length = ((10 * sample_rate as usize) / 1000).max(1);
    if centered.len() < n_fft {
        centered.resize(n_fft, 0.0);
    }
    let n_frames_raw = 1 + (centered.len() - n_fft) / hop_length;
    let half_bins = n_fft / 2 + 1;
    let dft = BluesteinDft::new(n_fft);

    let mut mags = vec![0.0f64; n_frames_raw * half_bins];
    let n_pairs = n_frames_raw.div_ceil(2);
    let pair_rows: Vec<(usize, Vec<f64>, Option<Vec<f64>>)> = (0..n_pairs)
        .into_par_iter()
        .map(|p| {
            let t0 = 2 * p;
            let s0 = &centered[t0 * hop_length..t0 * hop_length + n_fft];
            let mut o0 = vec![0.0f64; half_bins];
            let mut o1 = if t0 + 1 < n_frames_raw { Some(vec![0.0f64; half_bins]) } else { None };
            let s1 = (t0 + 1 < n_frames_raw).then(|| &centered[(t0 + 1) * hop_length..(t0 + 1) * hop_length + n_fft]);
            dft.stft_pair_mags(s0, s1, &mut o0, o1.as_deref_mut());
            (t0, o0, o1)
        })
        .collect();
    for (t0, o0, o1) in pair_rows {
        mags[t0 * half_bins..(t0 + 1) * half_bins].copy_from_slice(&o0);
        if let Some(v1) = o1 {
            mags[(t0 + 1) * half_bins..(t0 + 2) * half_bins].copy_from_slice(&v1);
        }
    }

    // Spectral summary over the mean power per frequency bin.
    let mut mean_power = vec![0.0f64; half_bins];
    for t in 0..n_frames_raw {
        let row = &mags[t * half_bins..(t + 1) * half_bins];
        for (k, &m) in row.iter().enumerate() {
            mean_power[k] += m * m;
        }
    }
    let inv_t = 1.0 / (n_frames_raw.max(1) as f64);
    for p in &mut mean_power {
        *p *= inv_t;
    }
    let hz_per_bin = (sample_rate as f64) / (n_fft as f64);
    let (mut e0_2, mut e2_8, mut e8_20, mut e20_50) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut peak_bin = 0usize;
    let mut peak_val = -1.0f64;
    for (k, &p) in mean_power.iter().enumerate() {
        let hz = (k as f64) * hz_per_bin;
        if k > 0 && p > peak_val {
            peak_val = p;
            peak_bin = k;
        }
        if hz < 2000.0 {
            e0_2 += p;
        } else if hz < 8000.0 {
            e2_8 += p;
        } else if hz < 20000.0 {
            e8_20 += p;
        } else if hz <= 50000.0 {
            e20_50 += p;
        }
    }
    let total_e = (e0_2 + e2_8 + e8_20 + e20_50).max(1e-12);
    let time_frames = n_frames_raw.min(MAX_TIME_FRAMES).max(PATCH_SIZE);
    let freq_bins = half_bins.max(BAND_WIDTH);
    let mut data = vec![0.0f32; time_frames * freq_bins];
    let copy_t = n_frames_raw.min(MAX_TIME_FRAMES);
    for t in 0..copy_t {
        let src = &mags[t * half_bins..(t + 1) * half_bins];
        let dst = &mut data[t * freq_bins..t * freq_bins + half_bins];
        for k in 0..half_bins {
            let log_v = (src[k].abs() + LOG_EPS).ln();
            dst[k] = ((log_v + SPEC_OFFSET) / SPEC_SCALE) as f32;
        }
    }

    let num_bands = freq_bins / BAND_WIDTH;
    let summary = SubbandEnergySummary {
        sample_rate,
        duration_ms,
        num_bands,
        rms,
        peak_freq_hz: ((peak_bin as f64) * hz_per_bin) as f32,
        band_0_2khz: (e0_2 / total_e) as f32,
        band_2_8khz: (e2_8 / total_e) as f32,
        band_8_20khz: (e8_20 / total_e) as f32,
        band_20_50khz: (e20_50 / total_e) as f32,
        ultrasound_ratio: ((e8_20 + e20_50) / total_e) as f32,
    };
    Ok(LogSpec { data, time_frames, freq_bins, summary, sha256 })
}

struct BlockWeights {
    qkv_w: PackedW,
    qkv_b: Vec<f32>,
    proj_w: PackedW,
    proj_b: Vec<f32>,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    fc1_w: PackedW,
    fc1_b: Vec<f32>,
    fc2_w: PackedW,
    fc2_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
}

/// CPU-resident `jiangab/FISHER-small-0723` ViT sub-band signal stem.
pub struct FisherStem {
    patch_w: PackedW,
    patch_b: Vec<f32>,
    extra_token: Vec<f32>,
    ctx_norm_w: Vec<f32>,
    ctx_norm_b: Vec<f32>,
    pos_embed: Vec<f32>,
    blocks: Vec<BlockWeights>,
}

fn load_vec_f32(tensors: &HashMap<String, Tensor>, name: &str, expected: usize) -> Result<Vec<f32>> {
    let t = tensors.get(name).with_context(|| format!("FISHER 텐서가 없습니다: {name}"))?;
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if v.len() != expected {
        bail!("{name} 길이 {} != 예상 {expected}", v.len());
    }
    if v.iter().any(|x| !x.is_finite()) {
        bail!("{name} 에 비유한 값이 있습니다");
    }
    Ok(v)
}

fn load_linear_f32(tensors: &HashMap<String, Tensor>, name: &str, out_dim: usize, in_dim: usize) -> Result<PackedW> {
    let t = tensors.get(name).with_context(|| format!("FISHER 텐서가 없습니다: {name}"))?;
    let total = t.elem_count();
    if total != out_dim * in_dim {
        bail!("{name} 원소 수 {total} != {out_dim}×{in_dim}");
    }
    let scale_name = format!("{name}.scale");
    let w_f32 = if let Some(scale_t) = tensors.get(&scale_name) {
        let scales = scale_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        if scales.len() != out_dim {
            bail!("{scale_name} 길이 {} != {out_dim}", scales.len());
        }
        let q = t.flatten_all()?.to_vec1::<u8>()?;
        let mut out = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            let s = scales[r];
            let dst = &mut out[r * in_dim..(r + 1) * in_dim];
            let src = &q[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                dst[c] = ((src[c] as i32) - 128) as f32 * s;
            }
        }
        out
    } else {
        t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
    };
    if w_f32.iter().any(|x| !x.is_finite()) {
        bail!("{name} 에 비유한 값이 있습니다");
    }
    Ok(PackedW::pack(&w_f32, out_dim, in_dim))
}

/// Exact replica of `modules.py:get_2d_sincos_pos_embed_flexible(384, (128, 50), cls_token=False)`.
fn build_2d_sincos_pos_embed() -> Vec<f32> {
    let total = MAX_LENGTH * MAX_FREQ;
    let quarter = EMBED_DIM / 4; // 96
    let half = EMBED_DIM / 2; // 192
    let mut omega = Vec::with_capacity(quarter);
    for i in 0..quarter {
        let exp = (i as f32) / (quarter as f32);
        omega.push(1.0f32 / 10000.0f32.powf(exp));
    }
    let mut emb = vec![0.0f32; total * EMBED_DIM];
    for h in 0..MAX_LENGTH {
        let hf = h as f32;
        for w in 0..MAX_FREQ {
            let wf = w as f32;
            let row = &mut emb[(h * MAX_FREQ + w) * EMBED_DIM..(h * MAX_FREQ + w + 1) * EMBED_DIM];
            for i in 0..quarter {
                let aw = wf * omega[i];
                row[i] = aw.sin();
                row[quarter + i] = aw.cos();
                let ah = hf * omega[i];
                row[half + i] = ah.sin();
                row[half + quarter + i] = ah.cos();
            }
        }
    }
    emb
}

impl FisherStem {
    /// Loads `fisher_stem.safetensors` (either original F32 or per-row U8+scale ~21.5 MB) into CPU `PackedW` panels.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("FISHER 스템을 읽을 수 없습니다: {}", path.display()))?;
        Self::from_tensors(&tensors)
    }

    pub fn from_tensors(tensors: &HashMap<String, Tensor>) -> Result<Self> {
        let patch_dim = PATCH_SIZE * PATCH_SIZE;
        let patch_w = load_linear_f32(tensors, "model.modality_encoders.IMAGE.local_encoder.proj.weight", EMBED_DIM, patch_dim)?;
        let patch_b = load_vec_f32(tensors, "model.modality_encoders.IMAGE.local_encoder.proj.bias", EMBED_DIM)?;
        let extra_token = load_vec_f32(tensors, "model.modality_encoders.IMAGE.extra_tokens", EMBED_DIM)?;
        let ctx_norm_w = load_vec_f32(tensors, "model.modality_encoders.IMAGE.context_encoder.norm.weight", EMBED_DIM)?;
        let ctx_norm_b = load_vec_f32(tensors, "model.modality_encoders.IMAGE.context_encoder.norm.bias", EMBED_DIM)?;
        let mut blocks = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            let p = |s: &str| format!("model.blocks.{i}.{s}");
            blocks.push(BlockWeights {
                qkv_w: load_linear_f32(tensors, &p("attn.qkv.weight"), 3 * EMBED_DIM, EMBED_DIM)?,
                qkv_b: load_vec_f32(tensors, &p("attn.qkv.bias"), 3 * EMBED_DIM)?,
                proj_w: load_linear_f32(tensors, &p("attn.proj.weight"), EMBED_DIM, EMBED_DIM)?,
                proj_b: load_vec_f32(tensors, &p("attn.proj.bias"), EMBED_DIM)?,
                norm1_w: load_vec_f32(tensors, &p("norm1.weight"), EMBED_DIM)?,
                norm1_b: load_vec_f32(tensors, &p("norm1.bias"), EMBED_DIM)?,
                fc1_w: load_linear_f32(tensors, &p("mlp.fc1.weight"), MLP_DIM, EMBED_DIM)?,
                fc1_b: load_vec_f32(tensors, &p("mlp.fc1.bias"), MLP_DIM)?,
                fc2_w: load_linear_f32(tensors, &p("mlp.fc2.weight"), EMBED_DIM, MLP_DIM)?,
                fc2_b: load_vec_f32(tensors, &p("mlp.fc2.bias"), EMBED_DIM)?,
                norm2_w: load_vec_f32(tensors, &p("norm2.weight"), EMBED_DIM)?,
                norm2_b: load_vec_f32(tensors, &p("norm2.bias"), EMBED_DIM)?,
            });
        }
        Ok(Self {
            patch_w,
            patch_b,
            extra_token,
            ctx_norm_w,
            ctx_norm_b,
            pos_embed: build_2d_sincos_pos_embed(),
            blocks,
        })
    }

    /// Encodes a raw mono waveform into `(true_band_idx, [384])` features, optionally restricting to `[lo..hi)` sub-bands.
    pub fn encode_waveform(&self, samples: &[f32], sample_rate: u32, band_range: Option<(usize, usize)>) -> Result<FisherOutput> {
        let spec = waveform_to_log_spec(samples, sample_rate)?;
        let band_features = self.encode_spec(&spec.data, spec.time_frames, spec.freq_bins, band_range)?;
        Ok(FisherOutput {
            band_features,
            time_frames: spec.time_frames,
            freq_bins: spec.freq_bins,
            summary: spec.summary,
            sha256: spec.sha256,
        })
    }

    /// Encodes a precomputed normalized log-spectrogram `[time_frames, freq_bins]` into `(true_band_idx, [384])` vectors.
    pub fn encode_spec(&self, spec: &[f32], time_frames: usize, freq_bins: usize, band_range: Option<(usize, usize)>) -> Result<Vec<(usize, Vec<f32>)>> {
        if spec.len() != time_frames * freq_bins {
            bail!("스펙트로그램 크기 {} != {time_frames}×{freq_bins}", spec.len());
        }
        let num_band = freq_bins / BAND_WIDTH;
        if num_band == 0 {
            bail!("주파수 빈 수 {freq_bins} < {BAND_WIDTH}");
        }
        let tp = time_frames / PATCH_SIZE;
        let fp = BAND_WIDTH / PATCH_SIZE; // 50 / 16 = 3
        if tp == 0 || fp == 0 {
            bail!("시간 프레임 수 {time_frames} 가 패치 크기 {PATCH_SIZE} 보다 작습니다");
        }
        let l = tp * fp;
        let max_l = MAX_LENGTH * MAX_FREQ;
        if l > max_l {
            bail!("패치 길이 {l} > 최대 {max_l}");
        }

        let (b_start, b_end) = match band_range {
            Some((lo, hi)) => {
                let lo = lo.min(num_band.saturating_sub(1));
                let hi = hi.clamp(lo + 1, num_band);
                (lo, hi)
            }
            None => (0, num_band.min(MAX_SUBBANDS)),
        };
        let bands: Vec<usize> = (b_start..b_end).collect();
        let nb = bands.len();
        let patch_dim = PATCH_SIZE * PATCH_SIZE;
        let mut patches = vec![0.0f32; nb * l * patch_dim];
        for (bi, &band) in bands.iter().enumerate() {
            let f0 = band * BAND_WIDTH;
            for tr in 0..tp {
                for fc in 0..fp {
                    let pidx = bi * l + tr * fp + fc;
                    let dst = &mut patches[pidx * patch_dim..(pidx + 1) * patch_dim];
                    let r0 = tr * PATCH_SIZE;
                    let c0 = f0 + fc * PATCH_SIZE;
                    for dy in 0..PATCH_SIZE {
                        let row = &spec[(r0 + dy) * freq_bins + c0..(r0 + dy) * freq_bins + c0 + PATCH_SIZE];
                        dst[dy * PATCH_SIZE..(dy + 1) * PATCH_SIZE].copy_from_slice(row);
                    }
                }
            }
        }

        let threads = rayon::current_num_threads().clamp(1, 4);
        let blk = Blocking::default();
        let mut patch_emb = vec![0.0f32; nb * l * EMBED_DIM];
        gemm_bias(&patches, nb * l, &self.patch_w, Some(&self.patch_b), &mut patch_emb, blk, Epilogue::Store, threads);

        let seq = 1 + l;
        let total_rows = nb * seq;
        let mut seq_buf = vec![0.0f32; total_rows * EMBED_DIM];
        for bi in 0..nb {
            let base = bi * seq * EMBED_DIM;
            seq_buf[base..base + EMBED_DIM].copy_from_slice(&self.extra_token);
            for li in 0..l {
                let dst = &mut seq_buf[base + (1 + li) * EMBED_DIM..base + (2 + li) * EMBED_DIM];
                let src = &patch_emb[(bi * l + li) * EMBED_DIM..(bi * l + li + 1) * EMBED_DIM];
                let pos = &self.pos_embed[li * EMBED_DIM..(li + 1) * EMBED_DIM];
                for j in 0..EMBED_DIM {
                    dst[j] = src[j] + pos[j];
                }
            }
        }

        let mut x = vec![0.0f32; total_rows * EMBED_DIM];
        layer_norm(&seq_buf, EMBED_DIM, &self.ctx_norm_w, Some(&self.ctx_norm_b), NORM_EPS, &mut x);

        let mut qkv = vec![0.0f32; total_rows * 3 * EMBED_DIM];
        let mut attn_raw = vec![0.0f32; total_rows * EMBED_DIM];
        let mut attn_proj = vec![0.0f32; total_rows * EMBED_DIM];
        let mut r = vec![0.0f32; total_rows * EMBED_DIM];
        let mut mlp_hid = vec![0.0f32; total_rows * MLP_DIM];
        let mut mlp_out = vec![0.0f32; total_rows * EMBED_DIM];
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

        for b in &self.blocks {
            gemm_bias(&x, total_rows, &b.qkv_w, Some(&b.qkv_b), &mut qkv, blk, Epilogue::Store, threads);
            attn_raw.par_chunks_mut(seq * EMBED_DIM).enumerate().for_each(|(bi, out_b)| {
                let qkv_b = &qkv[bi * seq * 3 * EMBED_DIM..(bi + 1) * seq * 3 * EMBED_DIM];
                let mut scores = vec![0.0f32; seq];
                for i in 0..seq {
                    let row_out = &mut out_b[i * EMBED_DIM..(i + 1) * EMBED_DIM];
                    row_out.fill(0.0);
                    for h in 0..NUM_HEADS {
                        let q = &qkv_b[i * 3 * EMBED_DIM + h * HEAD_DIM..i * 3 * EMBED_DIM + (h + 1) * HEAD_DIM];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..seq {
                            let k = &qkv_b[j * 3 * EMBED_DIM + EMBED_DIM + h * HEAD_DIM..j * 3 * EMBED_DIM + EMBED_DIM + (h + 1) * HEAD_DIM];
                            let s = dot_f32_simd(q, k) * scale;
                            scores[j] = s;
                            mx = mx.max(s);
                        }
                        let mut sum = 0.0f32;
                        for j in 0..seq {
                            let p = (scores[j] - mx).exp();
                            scores[j] = p;
                            sum += p;
                        }
                        let inv = 1.0 / sum;
                        let dst = &mut row_out[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        for j in 0..seq {
                            let p = scores[j] * inv;
                            let v = &qkv_b[j * 3 * EMBED_DIM + 2 * EMBED_DIM + h * HEAD_DIM..j * 3 * EMBED_DIM + 2 * EMBED_DIM + (h + 1) * HEAD_DIM];
                            for d in 0..HEAD_DIM {
                                dst[d] = p.mul_add(v[d], dst[d]);
                            }
                        }
                    }
                }
            });
            gemm_bias(&attn_raw, total_rows, &b.proj_w, Some(&b.proj_b), &mut attn_proj, blk, Epilogue::Store, threads);
            for j in 0..x.len() {
                seq_buf[j] = x[j] + attn_proj[j];
            }
            layer_norm(&seq_buf, EMBED_DIM, &b.norm1_w, Some(&b.norm1_b), NORM_EPS, &mut r);
            gemm_bias(&r, total_rows, &b.fc1_w, Some(&b.fc1_b), &mut mlp_hid, blk, Epilogue::Store, threads);
            gelu_erf_inplace(&mut mlp_hid);
            gemm_bias(&mlp_hid, total_rows, &b.fc2_w, Some(&b.fc2_b), &mut mlp_out, blk, Epilogue::Store, threads);
            for j in 0..r.len() {
                seq_buf[j] = r[j] + mlp_out[j];
            }
            layer_norm(&seq_buf, EMBED_DIM, &b.norm2_w, Some(&b.norm2_b), NORM_EPS, &mut x);
        }

        let mut out = Vec::with_capacity(nb);
        for (bi, &band) in bands.iter().enumerate() {
            let cls = &x[bi * seq * EMBED_DIM..bi * seq * EMBED_DIM + EMBED_DIM];
            if cls.iter().any(|v| !v.is_finite()) {
                bail!("FISHER 밴드 {band} 출력에 비유한 값이 있습니다");
            }
            out.push((band, cls.to_vec()));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft_frame_mag(frame: &[f32], window: &[f64]) -> Vec<f64> {
        let n = frame.len();
        let half = n / 2 + 1;
        let mut out = Vec::with_capacity(half);
        for k in 0..half {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            let base = -2.0 * PI * (k as f64) / (n as f64);
            for (i, (&s, &w)) in frame.iter().zip(window).enumerate() {
                let a = base * (i as f64);
                let x = (s as f64) * w;
                re += x * a.cos();
                im += x * a.sin();
            }
            out.push(re.hypot(im));
        }
        out
    }

    #[test]
    fn bluestein_stft_matches_naive_dft_and_detects_ultrasound_peak() -> Result<()> {
        // Non-power-of-2 STFT size (`sr=16000 -> n_fft=400`) matches naive DFT closely.
        let n_fft = 400usize;
        let dft = BluesteinDft::new(n_fft);
        let f0: Vec<f32> = (0..n_fft).map(|i| ((2.0 * PI * 3200.0 * (i as f64) / 16000.0).sin() * 0.7) as f32).collect();
        let f1: Vec<f32> = (0..n_fft).map(|i| ((2.0 * PI * 910.0 * (i as f64) / 16000.0).cos() * 0.5) as f32).collect();
        let mut got0 = vec![0.0f64; n_fft / 2 + 1];
        let mut got1 = vec![0.0f64; n_fft / 2 + 1];
        dft.stft_pair_mags(&f0, Some(&f1), &mut got0, Some(&mut got1));
        let want0 = naive_dft_frame_mag(&f0, &dft.window);
        let want1 = naive_dft_frame_mag(&f1, &dft.window);
        let max_err0 = got0.iter().zip(&want0).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let max_err1 = got1.iter().zip(&want1).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err0 < 1e-8 && max_err1 < 1e-8, "err0={max_err0} err1={max_err1}");

        // 0.5 s @ 100 kHz with 28 kHz ultrasonic burst -> 25 subbands & dominant ultrasound energy.
        let sr = 100_000u32;
        let wav: Vec<f32> = (0..50_000)
            .map(|i| (2.0 * PI * 28_000.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let spec = waveform_to_log_spec(&wav, sr)?;
        assert_eq!(spec.summary.num_bands, 25);
        assert_eq!(spec.time_frames, 48);
        assert!((spec.summary.peak_freq_hz - 28_000.0).abs() < 100.0, "{}", spec.summary.peak_freq_hz);
        assert!(spec.summary.ultrasound_ratio > 0.99, "{:?}", spec.summary);
        Ok(())
    }

    #[test]
    fn erf_matches_expected_gelu_values() {
        assert!((erf_f32(0.0)).abs() < 1e-6);
        assert!((erf_f32(1.0) - 0.8427008).abs() < 1e-6);
        assert!((erf_f32(-1.5) + 0.96610516).abs() < 1e-6);
    }

    fn tiny_fisher_tensors(quantized: bool) -> HashMap<String, Tensor> {
        use zoro_runtime::verify::det_normal;
        let mut m = HashMap::new();
        let mut put = |name: String, v: Vec<f32>, dims: Vec<usize>, is_weight: bool| {
            if quantized && is_weight && dims.len() == 2 {
                let (rows, cols) = (dims[0], dims[1]);
                let mut q = vec![128u8; rows * cols];
                let mut scales = vec![0.0f32; rows];
                for r in 0..rows {
                    let row = &v[r * cols..(r + 1) * cols];
                    let mx = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-8);
                    let s = mx / 127.0;
                    scales[r] = s;
                    for c in 0..cols {
                        q[r * cols + c] = (row[c] / s).round().clamp(-127.0, 127.0) as i32 as u8;
                        // Store unsigned offset +128
                        q[r * cols + c] = ((row[c] / s).round().clamp(-127.0, 127.0) as i32 + 128) as u8;
                    }
                }
                m.insert(format!("{name}.scale"), Tensor::from_vec(scales, rows, &Device::Cpu).unwrap());
                m.insert(name, Tensor::from_vec(q, dims, &Device::Cpu).unwrap());
            } else {
                m.insert(name, Tensor::from_vec(v, dims, &Device::Cpu).unwrap());
            }
        };
        let vec_det = |n: usize, seed: u64, scale: f32| det_normal(n, seed).into_iter().map(|x| x * scale).collect::<Vec<_>>();
        let ones = |n: usize| vec![1.0f32; n];
        let zeros = |n: usize| vec![0.0f32; n];
        put("model.modality_encoders.IMAGE.local_encoder.proj.weight".into(), vec_det(EMBED_DIM * 256, 1, 0.05), vec![EMBED_DIM, 256], true);
        put("model.modality_encoders.IMAGE.local_encoder.proj.bias".into(), zeros(EMBED_DIM), vec![EMBED_DIM], false);
        put("model.modality_encoders.IMAGE.extra_tokens".into(), vec_det(EMBED_DIM, 2, 0.1), vec![EMBED_DIM], false);
        put("model.modality_encoders.IMAGE.context_encoder.norm.weight".into(), ones(EMBED_DIM), vec![EMBED_DIM], false);
        put("model.modality_encoders.IMAGE.context_encoder.norm.bias".into(), zeros(EMBED_DIM), vec![EMBED_DIM], false);
        for i in 0..DEPTH {
            let p = |s: &str| format!("model.blocks.{i}.{s}");
            put(p("attn.qkv.weight"), vec_det(3 * EMBED_DIM * EMBED_DIM, 100 + i as u64, 0.03), vec![3 * EMBED_DIM, EMBED_DIM], true);
            put(p("attn.qkv.bias"), zeros(3 * EMBED_DIM), vec![3 * EMBED_DIM], false);
            put(p("attn.proj.weight"), vec_det(EMBED_DIM * EMBED_DIM, 200 + i as u64, 0.03), vec![EMBED_DIM, EMBED_DIM], true);
            put(p("attn.proj.bias"), zeros(EMBED_DIM), vec![EMBED_DIM], false);
            put(p("norm1.weight"), ones(EMBED_DIM), vec![EMBED_DIM], false);
            put(p("norm1.bias"), zeros(EMBED_DIM), vec![EMBED_DIM], false);
            put(p("mlp.fc1.weight"), vec_det(MLP_DIM * EMBED_DIM, 300 + i as u64, 0.03), vec![MLP_DIM, EMBED_DIM], true);
            put(p("mlp.fc1.bias"), zeros(MLP_DIM), vec![MLP_DIM], false);
            put(p("mlp.fc2.weight"), vec_det(EMBED_DIM * MLP_DIM, 400 + i as u64, 0.03), vec![EMBED_DIM, MLP_DIM], true);
            put(p("mlp.fc2.bias"), zeros(EMBED_DIM), vec![EMBED_DIM], false);
            put(p("norm2.weight"), ones(EMBED_DIM), vec![EMBED_DIM], false);
            put(p("norm2.bias"), zeros(EMBED_DIM), vec![EMBED_DIM], false);
        }
        m
    }

    #[test]
    fn synthetic_fisher_stem_runs_f32_and_q8_and_band_slices() -> Result<()> {
        let f32_stem = FisherStem::from_tensors(&tiny_fisher_tensors(false))?;
        let q8_stem = FisherStem::from_tensors(&tiny_fisher_tensors(true))?;
        let sr = 100_000u32;
        let wav_low: Vec<f32> = (0..50_000).map(|i| (2.0 * PI * 400.0 * (i as f64) / (sr as f64)).sin() as f32).collect();
        let wav_high: Vec<f32> = (0..50_000).map(|i| (2.0 * PI * 28_000.0 * (i as f64) / (sr as f64)).sin() as f32).collect();

        let out_f32 = f32_stem.encode_waveform(&wav_high, sr, None)?;
        let out_q8 = q8_stem.encode_waveform(&wav_high, sr, None)?;
        assert_eq!(out_f32.band_features.len(), 25);
        assert_eq!(out_f32.band_features[0].1.len(), EMBED_DIM);
        let diff: f32 = out_f32.band_features[14]
            .1
            .iter()
            .zip(&out_q8.band_features[14].1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff < 0.15, "q8 diff={diff}");

        let sliced = f32_stem.encode_waveform(&wav_high, sr, Some((12, 16)))?;
        assert_eq!(sliced.band_features.iter().map(|x| x.0).collect::<Vec<_>>(), vec![12, 13, 14, 15]);
        let max_slice_err = sliced.band_features[2]
            .1
            .iter()
            .zip(&out_f32.band_features[14].1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_slice_err < 1e-6, "{max_slice_err}");

        let out_low = f32_stem.encode_waveform(&wav_low, sr, None)?;
        assert_ne!(out_low.sha256, out_f32.sha256);
        assert!(out_low.band_features[0].1 != out_f32.band_features[0].1);
        Ok(())
    }
}
