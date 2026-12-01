//! 주의 층에서 함께 쓰는 연산: RMSNorm · RoPE · 인과 주의 · KV 캐시. zoro 와 gocr 가 함께 씁니다. 모두 F32 입니다.
//!
//! 장치 전용 커널은 처음 쓰기 전에 CPU 기준과 비교해 맞을 때만 쓰고, 틀리거나 없으면 같은 식의 텐서 연산으로 계산합니다 (`ai::verify`).

use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::{Device, Tensor, D};
use candle_nn::ops::softmax_last_dim;

use crate::kv_turbo::KvCodec;
use crate::verify;

/// 질의를 이 크기로 잘라서 주의를 계산해 점수 행렬 `[헤드, 질의, 키]` 의 크기를 묶어 둡니다.
pub const ATTN_QUERY_CHUNK: usize = 512;
/// 마스크에 쓰는 매우 작은 값. softmax 에서 0 이 되고, 점수에 더해도 무한대가 되지 않는 값입니다.
pub const MASKED: f32 = -1e30;

// ---------------------------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------------------------

/// `x / sqrt(mean(x²) + eps) * w` (마지막 차원). `w` 는 이미 `1+w` 등으로 준비된 값입니다.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    if fused_rms_trusted(x.device()) {
        return Ok(candle_nn::ops::rms_norm(&x, w, eps)?);
    }
    rms_norm_composed(&x, w, eps)
}

fn rms_norm_composed(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps as f64)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?.broadcast_mul(w)?)
}

fn fused_rms_trusted(device: &Device) -> bool {
    verify::trusted(device, "rms_norm", 1e-4, || {
        let x = Tensor::from_vec(verify::det_normal(4 * 256, 11), (4, 256), &Device::Cpu)?;
        let w = Tensor::from_vec(verify::det_normal(256, 12), 256, &Device::Cpu)?;
        let want = rms_norm_composed(&x, &w, 1e-6)?;
        let got = candle_nn::ops::rms_norm(&x.to_device(device)?, &w.to_device(device)?, 1e-6)?;
        verify::rel_err(&got.to_device(&Device::Cpu)?, &want)
    })
}

// ---------------------------------------------------------------------------------------------
// Pack C Fused Decoder Ops (Residual + RMSNorm, SwiGLU silu_mul)
// ---------------------------------------------------------------------------------------------

/// Pack C 융합 `residual = x + delta`, `normed = rms_norm(residual, w, eps)` (가능하면 인플레이스).
pub fn residual_rms_norm_inplace(x: Tensor, delta: &Tensor, w: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    if !x.device().is_cpu() && verify::decoder_ops_trusted(x.device()) {
        return Ok(candle_core::decoder_ops::residual_rmsnorm_inplace(x, Some(delta), w, eps, false)?);
    }
    let res = (x + delta)?;
    let normed = rms_norm(&res, w, eps)?;
    Ok((res, normed))
}

/// Pack C 융합 `silu(gate) * up` (분할 뷰 zero-copy 지원).
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if !gate.device().is_cpu() && verify::decoder_ops_trusted(gate.device()) {
        return Ok(candle_core::decoder_ops::silu_mul(gate, up)?);
    }
    Ok((candle_nn::ops::silu(gate)? * up)?)
}

// ---------------------------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------------------------

/// `(x − 평균) / sqrt(분산 + eps) × w + b` (마지막 차원)
pub fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    if x.device().is_cpu() && x.dtype() == candle_core::DType::F32 && w.dtype() == candle_core::DType::F32 && b.dtype() == candle_core::DType::F32 {
        let dims = x.dims().to_vec();
        if let Some(&h) = dims.last() {
            if h > 0 && w.dims() == [h] && b.dims() == [h] {
                let xc = x.contiguous()?;
                let wc = w.contiguous()?;
                let bc = b.contiguous()?;
                let xs = xc.flatten_all()?.to_vec1::<f32>()?;
                let ws = wc.to_vec1::<f32>()?;
                let bs = bc.to_vec1::<f32>()?;
                let mut out = vec![0f32; xs.len()];
                zoro_cpu_kernels::layer_norm(&xs, h, &ws, Some(&bs), eps as f32, &mut out);
                return Ok(Tensor::from_vec(out, dims, x.device())?);
            }
        }
    }
    if !x.device().is_cpu() && verify::layer_norm_trusted(x.device()) {
        return Ok(candle_nn::ops::layer_norm(&x.contiguous()?, w, b, eps as f32)?);
    }
    let mean = x.mean_keepdim(D::Minus1)?;
    let c = x.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(c.broadcast_div(&(var + eps)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

// ---------------------------------------------------------------------------------------------
// RoPE (앞쪽 rope_dim 차원만 회전, 나머지는 그대로)
// ---------------------------------------------------------------------------------------------

/// 위치별 cos / sin 표. 텍스트만 다루므로 세 위치축(시간·높이·너비)이 같아서 일반 RoPE 와 같습니다.
#[derive(Clone)]
pub struct Rope {
    cos: Tensor,
    sin: Tensor,
    rot: usize,
}

impl Rope {
    pub fn new(t: usize, rope_dim: usize, theta: f64, device: &Device) -> Result<Self> {
        Self::span(0, t, rope_dim, theta, device)
    }

    /// 위치 `start..start+t` 의 표. 이어서 읽을 때 씁니다.
    pub fn span(start: usize, t: usize, rope_dim: usize, theta: f64, device: &Device) -> Result<Self> {
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
            bail!("회전 차원은 양의 짝수여야 합니다: {rope_dim}");
        }
        let half = rope_dim / 2;
        let inv_freq: Vec<f64> = (0..half).map(|i| theta.powf(-(2.0 * i as f64) / rope_dim as f64)).collect();
        let mut cos = Vec::with_capacity(t * half);
        let mut sin = Vec::with_capacity(t * half);
        for pos in start..start + t {
            let p = pos as f64;
            for &inv in &inv_freq {
                let angle = p * inv;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (t, half), device)?,
            sin: Tensor::from_vec(sin, (t, half), device)?,
            rot: rope_dim,
        })
    }

    /// 이미 계산한 cos / sin 표 `[토큰, rot/2]` 로 만듭니다 (위치가 1차원이 아닌 비전 패치용).
    pub fn from_tables(cos: Tensor, sin: Tensor) -> Result<Self> {
        let (_, half) = cos.dims2()?;
        Ok(Self { cos, sin, rot: 2 * half })
    }

    pub fn cos(&self) -> &Tensor {
        &self.cos
    }

    pub fn sin(&self) -> &Tensor {
        &self.sin
    }

    /// `x`: `[헤드, 토큰, head_dim]`. 앞 `rot` 차원을 반으로 나눠 `(x1, x2) → (x1 cos − x2 sin, x2 cos + x1 sin)`.
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, d) = x.dims3()?;
        if self.rot > d {
            bail!("회전 차원 {} 가 head_dim {d} 보다 큽니다", self.rot);
        }
        // 🌟 [SPD-06] GPU 에서는 융합 rotary_emb::rope 커널 1회 발사로 8개 텐서 연산을 대체합니다.
        if !x.device().is_cpu() && fused_rope_trusted(x.device()) {
            let rot_in = if self.rot == d {
                x.contiguous()?
            } else {
                x.narrow(2, 0, self.rot)?.contiguous()?
            };
            let rot_out = candle_nn::rotary_emb::rope(
                &rot_in.unsqueeze(0)?,
                &self.cos.contiguous()?,
                &self.sin.contiguous()?,
            )?
            .squeeze(0)?;
            return if self.rot == d {
                Ok(rot_out)
            } else {
                let pass = x.narrow(2, self.rot, d - self.rot)?;
                Ok(Tensor::cat(&[&rot_out, &pass], 2)?)
            };
        }
        let half = self.rot / 2;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let (cos, sin) = (self.cos.unsqueeze(0)?, self.sin.unsqueeze(0)?);
        let o1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let o2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
        if self.rot == d {
            Ok(Tensor::cat(&[&o1, &o2], 2)?)
        } else {
            let pass = x.narrow(2, self.rot, d - self.rot)?;
            Ok(Tensor::cat(&[&o1, &o2, &pass], 2)?)
        }
    }
}

fn fused_rope_trusted(device: &Device) -> bool {
    verify::trusted(device, "rope", 1e-4, || {
        let (h, t, d) = (2usize, 8usize, 32usize);
        let x = Tensor::from_vec(verify::det_normal(h * t * d, 41), (h, t, d), &Device::Cpu)?;
        let cos = Tensor::from_vec(verify::det_normal(t * (d / 2), 42), (t, d / 2), &Device::Cpu)?;
        let sin = Tensor::from_vec(verify::det_normal(t * (d / 2), 43), (t, d / 2), &Device::Cpu)?;
        let half = d / 2;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let (c, s) = (cos.unsqueeze(0)?, sin.unsqueeze(0)?);
        let o1 = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
        let o2 = (x2.broadcast_mul(&c)? + x1.broadcast_mul(&s)?)?;
        let want = Tensor::cat(&[&o1, &o2], 2)?;
        let got = candle_nn::rotary_emb::rope(
            &x.to_device(device)?.unsqueeze(0)?,
            &cos.to_device(device)?,
            &sin.to_device(device)?,
        )?
        .squeeze(0)?;
        verify::rel_err(&got.to_device(&Device::Cpu)?, &want)
    })
}

fn fused_rope_i_trusted(device: &Device) -> bool {
    verify::trusted(device, "rope_i", 1e-4, || {
        let (h, t, d) = (2usize, 8usize, 32usize);
        let x = Tensor::from_vec(verify::det_normal(h * t * d, 44), (h, t, d), &Device::Cpu)?;
        let cos = Tensor::from_vec(verify::det_normal(t * (d / 2), 45), (t, d / 2), &Device::Cpu)?;
        let sin = Tensor::from_vec(verify::det_normal(t * (d / 2), 46), (t, d / 2), &Device::Cpu)?;
        let pairs = x.reshape((h, t, d / 2, 2))?;
        let a = pairs.narrow(3, 0, 1)?.squeeze(3)?;
        let b = pairs.narrow(3, 1, 1)?.squeeze(3)?;
        let (c, s) = (cos.unsqueeze(0)?, sin.unsqueeze(0)?);
        let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
        let rb = (b.broadcast_mul(&c)? + a.broadcast_mul(&s)?)?;
        let want = Tensor::stack(&[ra, rb], 3)?.reshape((h, t, d))?;
        let got = candle_nn::rotary_emb::rope_i(
            &x.to_device(device)?.unsqueeze(0)?,
            &cos.to_device(device)?,
            &sin.to_device(device)?,
        )?
        .squeeze(0)?;
        verify::rel_err(&got.to_device(&Device::Cpu)?, &want)
    })
}

/// 인접 쌍 회전(`gocr` mRoPE): GPU 에서는 융합 `rope_i` 커널 1회 발사로 처리합니다.
pub fn rotate_pairs(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    if !x.device().is_cpu() && fused_rope_i_trusted(x.device()) {
        return Ok(candle_nn::rotary_emb::rope_i(
            &x.contiguous()?.unsqueeze(0)?,
            &cos.contiguous()?,
            &sin.contiguous()?,
        )?
        .squeeze(0)?);
    }
    let (h, n, d) = x.dims3()?;
    let pairs = x.reshape((h, n, d / 2, 2))?;
    let a = pairs.narrow(3, 0, 1)?.squeeze(3)?;
    let b = pairs.narrow(3, 1, 1)?.squeeze(3)?;
    let (c, s) = (cos.unsqueeze(0)?, sin.unsqueeze(0)?);
    let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
    let rb = (b.broadcast_mul(&c)? + a.broadcast_mul(&s)?)?;
    Ok(Tensor::stack(&[ra, rb], 3)?.reshape((h, n, d))?)
}

// ---------------------------------------------------------------------------------------------
// 인과 주의 (GQA)
// ---------------------------------------------------------------------------------------------

/// 질의 구간별 인과 마스크. 구간 `[s, s+len)` 의 마스크는 `[len, s+len]` 이고 (i, j) 는 `j ≤ s+i` 일 때 0, 아니면 매우 작은 값입니다.
pub struct Causal {
    masks: Vec<Tensor>,
}

impl Causal {
    pub fn new(t: usize, chunk: usize, device: &Device) -> Result<Self> {
        if chunk == 0 {
            bail!("질의 구간 크기가 0 입니다");
        }
        let mut masks = Vec::new();
        let mut s = 0;
        while s < t {
            let len = chunk.min(t - s);
            let end = s + len;
            let mut m = vec![0f32; len * end];
            for i in 0..len {
                for j in (s + i + 1)..end {
                    m[i * end + j] = MASKED;
                }
            }
            masks.push(Tensor::from_vec(m, (len, end), device)?);
            s = end;
        }
        Ok(Self { masks })
    }
}

/// `[Hkv, T, D] → [Hkv·rep, T, D]` (질의 헤드 h 는 KV 헤드 h / rep 을 읽음)
fn repeat_kv(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (h, t, d) = x.dims3()?;
    Ok(x.unsqueeze(1)?.expand((h, rep, t, d))?.reshape((h * rep, t, d))?)
}

/// 장치에서 주어진 `head_dim` 으로 `candle_nn::flash_attn` (비인과) 을 써도 되는지 검증합니다.
fn flash_attn_dim_trusted(device: &Device, head_dim: usize) -> bool {
    if device.is_cpu() || head_dim == 0 || head_dim > 256 {
        return false;
    }
    let op = format!("flash_attn_d{head_dim}");
    verify::trusted(device, &op, 5e-3, || {
        let (b, h, n, d) = (1usize, 2usize, 32usize, head_dim);
        let q = Tensor::from_vec(verify::det_normal(b * h * n * d, 31 + d as u64), (b, h, n, d), &Device::Cpu)?;
        let k = Tensor::from_vec(verify::det_normal(b * h * n * d, 32 + d as u64), (b, h, n, d), &Device::Cpu)?;
        let v = Tensor::from_vec(verify::det_normal(b * h * n * d, 33 + d as u64), (b, h, n, d), &Device::Cpu)?;
        let scale = 1.0f32 / (d as f32).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale as f64)?;
        let want = softmax_last_dim(&scores)?.matmul(&v)?;
        let cfg = candle_nn::flash_attn::FlashAttnConfig::new(scale);
        let got = candle_nn::flash_attn::flash_attn_bhsd(
            &q.to_device(device)?,
            &k.to_device(device)?,
            &v.to_device(device)?,
            &cfg,
        )?;
        verify::rel_err(&got.to_device(&Device::Cpu)?, &want)
    })
}

/// 마스크 없는 전체 주의 `softmax(q kᵀ · scale) v` (이미지 패치끼리). `q`·`k`·`v`: `[H, N, D]`. 질의를 `chunk` 개씩 나눠 계산합니다.
pub fn full_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, chunk: usize) -> Result<Tensor> {
    let (h, n, d) = q.dims3()?;
    let (hk, nk, dk) = k.dims3()?;
    if chunk == 0 {
        bail!("질의 구간 크기가 0 입니다");
    }
    // Pack D CPU 스트리밍 어텐션 (64-key 패널, N×N 점수 행렬 미할당, SigLIP2 head_dim=72 포함)
    if q.device().is_cpu()
        && h == hk
        && d == dk
        && q.dtype() == candle_core::DType::F32
        && k.dtype() == candle_core::DType::F32
        && v.dtype() == candle_core::DType::F32
        && d > 0
        && n > 0
        && nk > 0
    {
        // `stream_attention_f32` 는 [seq, heads, head_dim] (SHD) 레이아웃을 받습니다.
        let qc = q.transpose(0, 1)?.contiguous()?;
        let kc = k.transpose(0, 1)?.contiguous()?;
        let vc = v.transpose(0, 1)?.contiguous()?;
        let qs = qc.flatten_all()?.to_vec1::<f32>()?;
        let ks = kc.flatten_all()?.to_vec1::<f32>()?;
        let vs = vc.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0f32; n * h * d];
        let cfg = zoro_cpu_kernels::CpuStreamAttnCfg {
            num_heads: h,
            num_kv_heads: hk,
            head_dim: d,
            scale: scale as f32,
            causal: false,
            past_offset: 0,
        };
        zoro_cpu_kernels::stream_attention_f32(&qs, &ks, &vs, n, nk, &cfg, &mut out);
        return Ok(Tensor::from_vec(out, (n, h, d), q.device())?.transpose(0, 1)?.contiguous()?);
    }
    // GPU FlashAttention (head_dim 별 자가 검증 통과 시)
    if !q.device().is_cpu() && h == hk && d == dk && flash_attn_dim_trusted(q.device(), d) {
        let cfg = candle_nn::flash_attn::FlashAttnConfig::new(scale as f32);
        let q4 = q.unsqueeze(0)?.contiguous()?;
        let k4 = k.unsqueeze(0)?.contiguous()?;
        let v4 = v.unsqueeze(0)?.contiguous()?;
        if let Ok(out) = candle_nn::flash_attn::flash_attn_bhsd(&q4, &k4, &v4, &cfg) {
            return Ok(out.squeeze(0)?);
        }
    }
    let kt = k.transpose(1, 2)?.contiguous()?;
    let mut outs = Vec::with_capacity(n.div_ceil(chunk));
    let mut s = 0;
    while s < n {
        let len = chunk.min(n - s);
        let scores = (q.narrow(1, s, len)?.contiguous()?.matmul(&kt)? * scale)?;
        outs.push(softmax_last_dim(&scores)?.matmul(v)?);
        s += len;
    }
    Ok(if outs.len() == 1 { outs.remove(0) } else { Tensor::cat(&outs, 1)? })
}

/// 장치에서 주어진 `head_dim` 으로 인과 `candle_nn::flash_attn` (프리필 · 디코드 · 장문맥 split-KV 1x4096)을 써도 되는지 검증합니다.
fn flash_attn_causal_trusted(device: &Device, head_dim: usize) -> bool {
    if device.is_cpu() || head_dim == 0 || head_dim > 256 {
        return false;
    }
    let op = format!("flash_attn_causal_d{head_dim}");
    verify::trusted(device, &op, 5e-3, || {
        use candle_nn::flash_attn::{flash_attn_bhsd, flash_attn_unfused, FlashAttnConfig};
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let cfg = FlashAttnConfig::new(scale).causal();
        let cases: [(usize, usize, usize, usize, u64); 3] = [
            (4, 2, 32, 32, 1),
            (4, 2, 1, 300, 2),
            (4, 2, 1, 4096, 3),
        ];
        let mut worst = 0f32;
        for (hq, hkv, lq, lk, seed) in cases {
            let q = Tensor::from_vec(verify::det_normal(hq * lq * head_dim, 0xFA00 + seed * 10 + head_dim as u64), (1, hq, lq, head_dim), &Device::Cpu)?;
            let k = Tensor::from_vec(verify::det_normal(hkv * lk * head_dim, 0xFA01 + seed * 10 + head_dim as u64), (1, hkv, lk, head_dim), &Device::Cpu)?;
            let v = Tensor::from_vec(verify::det_normal(hkv * lk * head_dim, 0xFA02 + seed * 10 + head_dim as u64), (1, hkv, lk, head_dim), &Device::Cpu)?;
            let want = flash_attn_unfused(
                &q.transpose(1, 2)?.contiguous()?,
                &k.transpose(1, 2)?.contiguous()?,
                &v.transpose(1, 2)?.contiguous()?,
                &cfg,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let got = flash_attn_bhsd(
                &q.to_device(device)?,
                &k.to_device(device)?,
                &v.to_device(device)?,
                &cfg.clone().fused(true),
            )?
            .to_device(&Device::Cpu)?;
            worst = worst.max(verify::rel_err(&got, &want)?);
        }
        Ok(worst)
    })
}

/// 장치에서 주어진 `head_dim` 으로 비인과 2-블록 `flash_attn_blocks` (`AttnMode::Block`, GQA 포함) 를 써도 되는지 검증합니다.
fn flash_attn_noncausal_blocks_trusted(device: &Device, head_dim: usize) -> bool {
    if device.is_cpu() || head_dim == 0 || head_dim > 256 {
        return false;
    }
    let op = format!("flash_attn_block_d{head_dim}");
    verify::trusted(device, &op, 5e-3, || {
        use candle_nn::flash_attn::{flash_attn_bhsd, flash_attn_blocks, FlashAttnConfig};
        use candle_nn::turbo_quant::KvBlockRef;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let cfg = FlashAttnConfig::new(scale).fused(true);
        let (hq, hkv) = (4usize, 2usize);
        let past = 24usize;
        let cap = 64usize;
        let n_new = 16usize;
        let tt = past + n_new;
        let q = Tensor::from_vec(verify::det_normal(hq * tt * head_dim, 0xFB00 + head_dim as u64), (hq, tt, head_dim), &Device::Cpu)?;
        let k = Tensor::from_vec(verify::det_normal(hkv * tt * head_dim, 0xFB01 + head_dim as u64), (hkv, tt, head_dim), &Device::Cpu)?;
        let v = Tensor::from_vec(verify::det_normal(hkv * tt * head_dim, 0xFB02 + head_dim as u64), (hkv, tt, head_dim), &Device::Cpu)?;

        // 1) 과거 캐시 없이 비인과 GQA (`flash_attn_bhsd`)
        let q0 = q.narrow(1, 0, n_new)?.contiguous()?;
        let k0 = k.narrow(1, 0, n_new)?.contiguous()?;
        let v0 = v.narrow(1, 0, n_new)?.contiguous()?;
        let m0 = StepMask::new(AttnMode::Block, n_new, hq / hkv, &Device::Cpu)?;
        let want0 = attend(&q0, &k0.transpose(1, 2)?.contiguous()?, &v0, &[], &m0, scale as f64)?;
        let got0 = flash_attn_bhsd(
            &q0.to_device(device)?.unsqueeze(0)?,
            &k0.to_device(device)?.unsqueeze(0)?,
            &v0.to_device(device)?.unsqueeze(0)?,
            &cfg,
        )?
        .squeeze(0)?
        .to_device(&Device::Cpu)?;
        let mut worst = verify::rel_err(&got0, &want0)?;

        // 2) 사전할당 과거 버퍼(`past=24, cap=64`) + 새 블록(`n_new=16`) 2-블록 비인과 GQA (`flash_attn_blocks`)
        let q1 = q.narrow(1, past, n_new)?.contiguous()?;
        let pk_past = k.narrow(1, 0, past)?.contiguous()?;
        let pv_past = v.narrow(1, 0, past)?.contiguous()?;
        let k1 = k.narrow(1, past, n_new)?.contiguous()?;
        let v1 = v.narrow(1, past, n_new)?.contiguous()?;
        let want1 = attend(
            &q1,
            &k1.transpose(1, 2)?.contiguous()?,
            &v1,
            &[(&pk_past.transpose(1, 2)?.contiguous()?, &pv_past)],
            &m0,
            scale as f64,
        )?;
        let pk_cap = Tensor::zeros((hkv, cap, head_dim), candle_core::DType::F32, device)?;
        let pv_cap = Tensor::zeros((hkv, cap, head_dim), candle_core::DType::F32, device)?;
        pk_cap.slice_set(&pk_past.to_device(device)?, 1, 0)?;
        pv_cap.slice_set(&pv_past.to_device(device)?, 1, 0)?;
        let q1_4 = q1.to_device(device)?.unsqueeze(0)?;
        let pk4 = pk_cap.unsqueeze(0)?;
        let pv4 = pv_cap.unsqueeze(0)?;
        let kn4 = k1.to_device(device)?.unsqueeze(0)?;
        let vn4 = v1.to_device(device)?.unsqueeze(0)?;
        let blocks = [
            KvBlockRef { k: &pk4, v: &pv4, rows: past },
            KvBlockRef { k: &kn4, v: &vn4, rows: n_new },
        ];
        let got1 = flash_attn_blocks(&q1_4, &blocks, &cfg)?.squeeze(0)?.to_device(&Device::Cpu)?;
        worst = worst.max(verify::rel_err(&got1, &want1)?);
        Ok(worst)
    })
}

/// `softmax(q kᵀ · scale + 마스크) v`. `q`: `[H, T, D]`, `k`·`v`: `[Hkv, T, D]`, 결과 `[H, T, D]`.
pub fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, causal: &Causal) -> Result<Tensor> {
    let (h, t, d) = q.dims3()?;
    let hkv = k.dim(0)?;
    if hkv == 0 || !h.is_multiple_of(hkv) {
        bail!("질의 헤드 {h} 는 KV 헤드 {hkv} 의 배수여야 합니다");
    }
    // 🌟 [SPD-07] GPU 에서는 인과 FlashAttention 으로 repeat_kv · [H, chunk, T] 점수 행렬 할당을 제거합니다.
    if !q.device().is_cpu() && flash_attn_causal_trusted(q.device(), d) {
        let cfg = candle_nn::flash_attn::FlashAttnConfig::new(scale as f32).causal().fused(true);
        let q4 = q.unsqueeze(0)?.contiguous()?;
        let k4 = k.unsqueeze(0)?.contiguous()?;
        let v4 = v.unsqueeze(0)?.contiguous()?;
        if let Ok(out) = candle_nn::flash_attn::flash_attn_bhsd(&q4, &k4, &v4, &cfg) {
            return Ok(out.squeeze(0)?);
        }
    }
    let k = repeat_kv(k, h / hkv)?;
    let v = repeat_kv(v, h / hkv)?;
    let kt = k.transpose(1, 2)?.contiguous()?; // [H, D, T]
    let mut outs = Vec::with_capacity(causal.masks.len());
    let mut s = 0;
    for mask in &causal.masks {
        let len = mask.dim(0)?;
        let end = s + len;
        let qc = q.narrow(1, s, len)?.contiguous()?;
        let kc = kt.narrow(2, 0, end)?.contiguous()?;
        let vc = v.narrow(1, 0, end)?.contiguous()?;
        let scores = (qc.matmul(&kc)? * scale)?.broadcast_add(mask)?;
        outs.push(softmax_last_dim(&scores)?.matmul(&vc)?);
        s = end;
    }
    if s != t {
        bail!("마스크가 토큰 {t}개를 모두 덮지 못했습니다 ({s}개)");
    }
    Ok(if outs.len() == 1 { outs.remove(0) } else { Tensor::cat(&outs, 1)? })
}

// ---------------------------------------------------------------------------------------------
// KV 캐시 (이어서 읽기)
// ---------------------------------------------------------------------------------------------
//
// 프리필 구간(`base`)과 뒤에 붙는 구간(`tail`)으로 나눕니다. 토큰마다 전체 캐시를 복사하지 않으려는 것입니다.
// 키를 헤드 수만큼 반복하지 않고 질의를 KV 헤드별로 모아 곱해서(GQA) 메모리와 시간을 아낍니다.
// 코덱이 있으면 두 구간 모두 FP8 압축 행으로 보관합니다 (`ai::kv_turbo`).

/// `tail` 이 이만큼 쌓이면 `base` 로 합칩니다.
pub const TAIL_LIMIT: usize = 128;

/// 새 토큰끼리 서로를 어떻게 보는가
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMode {
    /// 왼쪽 토큰만 봄 (자기회귀)
    Causal,
    /// 같은 묶음의 토큰을 모두 봄 (블록 디퓨전 초안)
    Block,
}

/// 새 토큰끼리 가리는 마스크. 층마다 값이 같아서 순전파마다 한 번만 만들되, `flash_attn_blocks` 를 쓸 때는
/// H2D 업로드를 건너뛰도록 실제 폴백 `attend()` 에서만 지연 생성합니다.
pub struct StepMask {
    mode: AttnMode,
    n: usize,
    rep: usize,
    device: Device,
    chunks: std::sync::Mutex<Option<Vec<Option<Tensor>>>>,
}

impl StepMask {
    /// 새 토큰 `n` 개. `rep` 는 KV 헤드 하나를 읽는 질의 헤드 수입니다.
    pub fn new(mode: AttnMode, n: usize, rep: usize, device: &Device) -> Result<Self> {
        Ok(Self { mode, n, rep, device: device.clone(), chunks: std::sync::Mutex::new(None) })
    }

    fn get_chunks(&self) -> Result<Vec<Option<Tensor>>> {
        let mut guard = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.as_ref() {
            return Ok(existing.clone());
        }
        let mut chunks = Vec::new();
        let mut s = 0;
        while self.mode == AttnMode::Causal && s < self.n {
            let len = ATTN_QUERY_CHUNK.min(self.n - s);
            let visible = s + len;
            chunks.push(if visible > 1 {
                let mut m = vec![0f32; self.rep * len * visible];
                for r in 0..self.rep {
                    for i in 0..len {
                        let row = (r * len + i) * visible;
                        for j in (s + i + 1)..visible {
                            m[row + j] = MASKED;
                        }
                    }
                }
                Some(Tensor::from_vec(m, (self.rep * len, visible), &self.device)?)
            } else {
                None
            });
            s = visible;
        }
        *guard = Some(chunks.clone());
        Ok(chunks)
    }
}

#[derive(Default)]
pub struct LayerCache {
    /// `[Hkv, D, T]` (비압축 전치 키 — CPU/레거시 경로).
    base_kt: Option<Tensor>,
    /// `[Hkv, T, D]` (비압축 값 — CPU/레거시 경로).
    base_v: Option<Tensor>,
    tail_kt: Option<Tensor>,
    tail_v: Option<Tensor>,
    /// 🌟 [SPD-07] CUDA/ROCm 비압축 원본 KV 사전할당 버퍼 `[Hkv, cap, D]` (토큰당 `Tensor::cat` 제거 + `flash_attn_blocks` 직접 소비).
    plain_k: Option<Tensor>,
    plain_v: Option<Tensor>,
    plain_len: usize,
    /// 압축 코덱 용량 예약 버퍼 `[Hkv, cap, words]` (토큰당 `Tensor::cat` 없이 `slice_set` 으로 제자리 기록).
    packed_k: Option<Tensor>,
    packed_v: Option<Tensor>,
    packed_len: usize,
    /// 초기 계획 토큰 용량 (KV-PLAN `tokens` 를 최초 할당에 반영해 256→512→1024 재할당·복사 방지, P4-F13/P4-O02).
    planned_cap: usize,
    codec: Option<Arc<KvCodec>>,
    /// `attend()` 에서 방금 패킹한 `(kt.id(), v.id(), k_new, v_new)` 을 캐시해 바로 뒤따르는
    /// `commit()` -> `push()` 의 중복 FP8/TQ 양자화를 제거합니다.
    last_packed: std::sync::Mutex<Option<(candle_core::TensorId, candle_core::TensorId, Tensor, Tensor)>>,
}

impl LayerCache {
    pub fn new(codec: Option<Arc<KvCodec>>) -> Self {
        Self { codec, ..Self::default() }
    }

    pub fn with_capacity(codec: Option<Arc<KvCodec>>, planned_tokens: usize) -> Self {
        Self {
            codec,
            planned_cap: planned_tokens,
            ..Self::default()
        }
    }

    pub fn push(&mut self, kt: &Tensor, v: &Tensor) -> Result<()> {
        // 실측 감시가 압축을 끈 층은 아직 비어 있으므로 원본으로 이어 갑니다.
        if self.codec.as_ref().is_some_and(|c| c.broken()) && self.packed_len == 0 && self.plain_len == 0 && self.segments().is_empty() {
            self.codec = None;
        }
        if let Some(c) = &self.codec {
            let cached = self
                .last_packed
                .get_mut()
                .ok()
                .and_then(Option::take)
                .filter(|(kid, vid, _, _)| *kid == kt.id() && *vid == v.id());
            let (k_new, v_new) = match cached {
                Some((_, _, kn, vn)) => (kn, vn),
                None => (c.pack_k(&kt.transpose(1, 2)?.contiguous()?)?, c.pack_v(v)?),
            };
            let (hkv, add, kw) = k_new.dims3()?;
            let vw = v_new.dim(2)?;
            let new_len = self.packed_len + add;
            let cap = self.packed_k.as_ref().map_or(Ok(0), |t| t.dim(1))?;
            if new_len > cap {
                let next_cap = new_len.max(self.planned_cap).max((cap * 2).max(256));
                let new_k = Tensor::zeros((hkv, next_cap, kw), k_new.dtype(), k_new.device())?;
                let new_v = Tensor::zeros((hkv, next_cap, vw), v_new.dtype(), v_new.device())?;
                if self.packed_len > 0 {
                    if let (Some(ok), Some(ov)) = (&self.packed_k, &self.packed_v) {
                        let old_k = ok.narrow(1, 0, self.packed_len)?.contiguous()?;
                        let old_v = ov.narrow(1, 0, self.packed_len)?.contiguous()?;
                        new_k.slice_set(&old_k, 1, 0)?;
                        new_v.slice_set(&old_v, 1, 0)?;
                    }
                }
                self.packed_k = Some(new_k);
                self.packed_v = Some(new_v);
            }
            if let (Some(bk), Some(bv)) = (&mut self.packed_k, &mut self.packed_v) {
                bk.slice_set(&k_new.contiguous()?, 1, self.packed_len)?;
                bv.slice_set(&v_new.contiguous()?, 1, self.packed_len)?;
            }
            self.packed_len = new_len;
            return Ok(());
        }
        // 🌟 [SPD-07] CUDA/ROCm 비압축 KV 는 사전할당 `[Hkv, cap, D]` 버퍼에 제자리 기록합니다.
        let dev = v.device();
        if (dev.is_cuda() || dev.is_rocm()) && !super::fused_attention::enabled() && self.base_v.is_none() && self.tail_v.is_none() {
            let k_htd = kt.transpose(1, 2)?.contiguous()?;
            let v_htd = v.contiguous()?;
            let (hkv, add, d) = v_htd.dims3()?;
            let new_len = self.plain_len + add;
            let cap = self.plain_k.as_ref().map_or(Ok(0), |t| t.dim(1))?;
            if new_len > cap {
                let next_cap = new_len.max(self.planned_cap).max((cap * 2).max(256));
                let new_k = Tensor::zeros((hkv, next_cap, d), k_htd.dtype(), dev)?;
                let new_v = Tensor::zeros((hkv, next_cap, d), v_htd.dtype(), dev)?;
                if self.plain_len > 0 {
                    if let (Some(ok), Some(ov)) = (&self.plain_k, &self.plain_v) {
                        let old_k = ok.narrow(1, 0, self.plain_len)?.contiguous()?;
                        let old_v = ov.narrow(1, 0, self.plain_len)?.contiguous()?;
                        new_k.slice_set(&old_k, 1, 0)?;
                        new_v.slice_set(&old_v, 1, 0)?;
                    }
                }
                self.plain_k = Some(new_k);
                self.plain_v = Some(new_v);
            }
            if let (Some(bk), Some(bv)) = (&mut self.plain_k, &mut self.plain_v) {
                bk.slice_set(&k_htd, 1, self.plain_len)?;
                bv.slice_set(&v_htd, 1, self.plain_len)?;
            }
            self.plain_len = new_len;
            return Ok(());
        }
        self.tail_kt = Some(match self.tail_kt.take() {
            Some(t) => Tensor::cat(&[&t, kt], 2)?,
            None => kt.clone(),
        });
        self.tail_v = Some(match self.tail_v.take() {
            Some(t) => Tensor::cat(&[&t, v], 1)?,
            None => v.clone(),
        });
        let tail_len = self.tail_v.as_ref().map_or(Ok(0), |t| t.dim(1))?;
        if tail_len >= TAIL_LIMIT || self.base_v.is_none() {
            let (tk, tv) = (self.tail_kt.take(), self.tail_v.take());
            if let (Some(tk), Some(tv)) = (tk, tv) {
                self.base_kt = Some(match self.base_kt.take() {
                    Some(b) => Tensor::cat(&[&b, &tk], 2)?,
                    None => tk,
                });
                self.base_v = Some(match self.base_v.take() {
                    Some(b) => Tensor::cat(&[&b, &tv], 1)?,
                    None => tv,
                });
            }
        }
        Ok(())
    }

    pub fn segments(&self) -> Vec<(&Tensor, &Tensor)> {
        let mut out = Vec::with_capacity(2);
        if let (Some(k), Some(v)) = (&self.base_kt, &self.base_v) {
            out.push((k, v));
        }
        if let (Some(k), Some(v)) = (&self.tail_kt, &self.tail_v) {
            out.push((k, v));
        }
        out
    }

    /// 캐시가 차지하는 논리 바이트 수 (실제 저장된 토큰 기준)
    pub fn stored_bytes(&self) -> usize {
        if self.packed_len > 0 {
            if let (Some(k), Some(v)) = (&self.packed_k, &self.packed_v) {
                let (hkv, _, kw) = k.dims3().unwrap_or((0, 0, 0));
                let vw = v.dim(2).unwrap_or(0);
                return hkv * self.packed_len * (kw * k.dtype().size_in_bytes() + vw * v.dtype().size_in_bytes());
            }
        }
        if self.plain_len > 0 {
            if let (Some(k), Some(v)) = (&self.plain_k, &self.plain_v) {
                let (hkv, _, d) = k.dims3().unwrap_or((0, 0, 0));
                return hkv * self.plain_len * d * (k.dtype().size_in_bytes() + v.dtype().size_in_bytes());
            }
        }
        let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        self.segments().iter().map(|(k, v)| bytes(k) + bytes(v)).sum()
    }

    /// 새 토큰의 질의 `q` `[H, n, D]` 로 캐시와 새 키 · 값을 읽어 `[H, n, D]` 를 돌려줍니다.
    ///
    /// 압축 캐시는 logis-center `turbo_kv_step` 과 같이 나눕니다. 이력이 없으면 원본으로, 새 토큰이 4개 이하(단일 디코드 ·
    /// 투기적 검증)면 용량 예약 압축 블록(`KvBlockRef`) 위에서 바로, 더 길면 이력만 풀어서 계산합니다.
    pub fn attend(&self, q: &Tensor, kt: &Tensor, v: &Tensor, mask: &StepMask, scale: f64) -> Result<Tensor> {
        let Some(codec) = &self.codec else {
            let dev = q.device();
            let (_, n, d) = q.dims3()?;
            // 🌟 [SPD-07] CUDA/ROCm 원본 KV: `flash_attn_blocks` 로 사전할당 과거 버퍼 + 새 토큰을 복사 없이 단일 융합 커널로 계산합니다.
            let can_flash = !dev.is_cpu()
                && !super::fused_attention::enabled()
                && ((mask.mode == AttnMode::Causal && flash_attn_causal_trusted(dev, d))
                    || (mask.mode == AttnMode::Block && flash_attn_noncausal_blocks_trusted(dev, d)))
                && self.base_v.is_none()
                && self.tail_v.is_none();
            if can_flash {
                use candle_nn::flash_attn::{flash_attn_bhsd, flash_attn_blocks, FlashAttnConfig};
                use candle_nn::turbo_quant::KvBlockRef;
                let mut cfg = FlashAttnConfig::new(scale as f32).fused(true);
                if mask.mode == AttnMode::Causal {
                    cfg = cfg.causal();
                }
                let q4 = q.unsqueeze(0)?.contiguous()?;
                let k_new = kt.transpose(1, 2)?.contiguous()?.unsqueeze(0)?;
                let v_new = v.contiguous()?.unsqueeze(0)?;
                let flash_res = if self.plain_len > 0 {
                    if let (Some(pk), Some(pv)) = (&self.plain_k, &self.plain_v) {
                        let pk4 = pk.unsqueeze(0)?;
                        let pv4 = pv.unsqueeze(0)?;
                        let blocks = [
                            KvBlockRef { k: &pk4, v: &pv4, rows: self.plain_len },
                            KvBlockRef { k: &k_new, v: &v_new, rows: n },
                        ];
                        flash_attn_blocks(&q4, &blocks, &cfg)
                    } else {
                        flash_attn_bhsd(&q4, &k_new, &v_new, &cfg)
                    }
                } else {
                    flash_attn_bhsd(&q4, &k_new, &v_new, &cfg)
                };
                if let Ok(out) = flash_res {
                    return Ok(out.squeeze(0)?);
                }
            }
            if self.plain_len > 0 {
                if let (Some(pk), Some(pv)) = (&self.plain_k, &self.plain_v) {
                    let pk_kt = pk.narrow(1, 0, self.plain_len)?.transpose(1, 2)?.contiguous()?;
                    let pv_act = pv.narrow(1, 0, self.plain_len)?.contiguous()?;
                    return attend(q, kt, v, &[(&pk_kt, &pv_act)], mask, scale);
                }
            }
            let past = self.segments();
            // 디코딩 패스(새 토큰 몇 개)는 커널 하나로 (ROCm, 자가 검증 통과 시). 아니면 행렬곱 경로.
            if let Some(out) = super::fused_attention::attend(q, kt, v, &past, mask.mode == AttnMode::Causal, scale)? {
                return Ok(out);
            }
            return attend(q, kt, v, &past, mask, scale);
        };
        if self.packed_len == 0 {
            let out = attend(q, kt, v, &[], mask, scale)?;
            codec.watch(q, kt, v, &out, scale)?;
            return Ok(out);
        }
        let (Some(pk), Some(pv)) = (&self.packed_k, &self.packed_v) else {
            return attend(q, kt, v, &[], mask, scale);
        };
        let q_len = q.dim(1)?;
        let direct_fp8_prefill = codec.is_fp8() && (q.device().is_cuda() || q.device().is_rocm() || q.device().is_vulkan());
        if (q_len <= 4 || direct_fp8_prefill) && mask.mode == AttnMode::Causal && codec.fused() {
            let (k_new, v_new) = (codec.pack_k(&kt.transpose(1, 2)?.contiguous()?)?, codec.pack_v(v)?);
            let new_rows = k_new.dim(1)?;
            let out = codec.attend_blocks(q, &[(pk, pv, self.packed_len), (&k_new, &v_new, new_rows)], scale)?;
            if let Ok(mut slot) = self.last_packed.lock() {
                *slot = Some((kt.id(), v.id(), k_new, v_new));
            }
            return Ok(out);
        }
        let k_active = pk.narrow(1, 0, self.packed_len)?;
        let v_active = pv.narrow(1, 0, self.packed_len)?;
        let plain_k = codec.unpack_k(&k_active)?.transpose(1, 2)?.contiguous()?;
        let plain_v = codec.unpack_v(&v_active)?;
        attend(q, kt, v, &[(&plain_k, &plain_v)], mask, scale)
    }
}

/// 새 토큰의 질의 `q` `[H, n, D]` 로 캐시와 새 키 · 값을 읽어 `[H, n, D]` 를 돌려줍니다.
pub fn attend(q: &Tensor, kt: &Tensor, v: &Tensor, past: &[(&Tensor, &Tensor)], mask: &StepMask, scale: f64) -> Result<Tensor> {
    let (h, n, d) = q.dims3()?;
    let hkv = kt.dim(0)?;
    let rep = h / hkv;
    let mask_chunks = mask.get_chunks()?;
    let mut outs = Vec::with_capacity(n.div_ceil(ATTN_QUERY_CHUNK));
    let mut s = 0;
    while s < n {
        let len = ATTN_QUERY_CHUNK.min(n - s);
        let visible = match mask.mode {
            AttnMode::Causal => s + len,
            AttnMode::Block => n,
        };
        // 같은 KV 헤드를 읽는 질의 헤드를 한 줄로 모읍니다: [Hkv, rep × len, D]
        let qc = q.narrow(1, s, len)?.contiguous()?.reshape((hkv, rep * len, d))?;
        let mut parts = Vec::with_capacity(past.len() + 1);
        for (pk, _) in past {
            parts.push(qc.matmul(pk)?);
        }
        let kc = if visible == n { kt.clone() } else { kt.narrow(2, 0, visible)?.contiguous()? };
        let mut new_scores = qc.matmul(&kc)?;
        if let Some(m) = mask_chunks.get(outs.len()).and_then(|m| m.as_ref()) {
            new_scores = new_scores.broadcast_add(m)?;
        }
        parts.push(new_scores);
        let scores = if parts.len() == 1 { parts.remove(0) } else { Tensor::cat(&parts, 2)? };
        let p = softmax_last_dim(&(scores * scale)?)?;
        // 값을 구간별로 곱해 더합니다 (캐시를 합치지 않습니다).
        let mut off = 0;
        let mut acc: Option<Tensor> = None;
        for (_, pv) in past {
            let l = pv.dim(1)?;
            let o = p.narrow(2, off, l)?.contiguous()?.matmul(pv)?;
            acc = Some(match acc {
                Some(a) => (a + o)?,
                None => o,
            });
            off += l;
        }
        let vc = if visible == n { v.clone() } else { v.narrow(1, 0, visible)?.contiguous()? };
        let o = p.narrow(2, off, visible)?.contiguous()?.matmul(&vc)?;
        let acc = match acc {
            Some(a) => (a + o)?,
            None => o,
        };
        outs.push(acc.reshape((h, len, d))?);
        s += len;
    }
    Ok(if outs.len() == 1 { outs.remove(0) } else { Tensor::cat(&outs, 1)? })
}

/// 로짓에서 확률이 큰 토큰 셋과 그 확률 (소프트맥스는 전체 행). 모자라면 `(u32::MAX, 0.0)`.
/// OCR 디코딩이 1위 말고도 모델이 '본' 대안 글자를 남길 때 씁니다 (원장 교집합 교정의 시각 근거).
pub fn top3(logits: &[f32]) -> [(u32, f32); 3] {
    let mut best = [(u32::MAX, f32::MIN); 3];
    for (i, &l) in logits.iter().enumerate() {
        if l > best[2].1 {
            best[2] = (i as u32, l);
            if best[2].1 > best[1].1 {
                best.swap(1, 2);
                if best[1].1 > best[0].1 {
                    best.swap(0, 1);
                }
            }
        }
    }
    let max = best[0].1;
    let z: f32 = logits.iter().map(|l| (l - max).exp()).sum();
    best.map(|(t, l)| if t == u32::MAX { (t, 0.0) } else { (t, (l - max).exp() / z) })
}

/// 로짓에서 가장 큰 토큰과 그 확률
pub fn top1(logits: &[f32]) -> (u32, f32) {
    let (mut best, mut max) = (0usize, f32::MIN);
    for (i, &l) in logits.iter().enumerate() {
        if l > max {
            (best, max) = (i, l);
        }
    }
    let z: f32 = logits.iter().map(|l| (l - max).exp()).sum();
    (best as u32, 1.0 / z)
}

/// 주의 연산 · K-quant GPU 검증 공용 실행기.
#[doc(hidden)]
pub fn check_basic_ops() -> Result<()> {
    use crate::accel;
    use crate::verify::{det_normal, rel_err};
    use crate::weights::testing::{write_gguf, TempDir};
    use crate::weights::WeightFile;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::{GgmlDType, QMatMul};
    use candle_core::Module;

    let t = |data: Vec<f32>, shape: &[usize]| Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap();
    let device = accel::test_gpu();
    let (h, n, d) = (2usize, 6usize, 8usize);
    let q = t(det_normal(h * n * d, 31), &[h, n, d]);
    let kt = t(det_normal(h * d * n, 32), &[h, d, n]);
    let a = t(det_normal(n * d, 33), &[n, d]);
    let w = t(det_normal(d * n, 34), &[d, n]);
    let on = |x: &Tensor| x.to_device(&device);
    let mut wrong = Vec::new();
    let mut within = |name: &str, tol: f32, got: Tensor, want: Tensor| -> Result<()> {
        let err = rel_err(&got.to_device(&Device::Cpu)?, &want)?;
        println!("[DEVICE-OP] {name}: {err:.1e}");
        if err > tol {
            wrong.push(format!("{name} {err:.1e}"));
        }
        Ok(())
    };
    let mut compare = |name: &str, got: Tensor, want: Tensor| within(name, 1e-3, got, want);
    compare("복사", on(&q)?, q.clone())?;
    compare("스칼라 곱", (on(&q)? * 2.0)?, (&q * 2.0)?)?;
    compare("전치", on(&q)?.transpose(1, 2)?.contiguous()?, q.transpose(1, 2)?.contiguous()?)?;
    compare("자르기", on(&q)?.narrow(1, 2, 3)?.contiguous()?, q.narrow(1, 2, 3)?.contiguous()?)?;
    compare("이어 붙이기", Tensor::cat(&[&on(&q)?, &on(&q)?], 2)?, Tensor::cat(&[&q, &q], 2)?)?;
    compare("평균", on(&q)?.mean_keepdim(D::Minus1)?, q.mean_keepdim(D::Minus1)?)?;
    compare("제곱근", on(&q)?.sqr()?.sqrt()?, q.sqr()?.sqrt()?)?;
    compare("행렬곱 2차원", on(&a)?.matmul(&on(&w)?)?, a.matmul(&w)?)?;
    compare("행렬곱 3차원", on(&q)?.matmul(&on(&kt)?)?, q.matmul(&kt)?)?;
    compare("softmax", softmax_last_dim(&on(&q)?)?, softmax_last_dim(&q)?)?;
    compare("silu", candle_nn::ops::silu(&on(&q)?)?, candle_nn::ops::silu(&q)?)?;
    let norm = t(det_normal(d, 35), &[d]);
    compare("rms_norm", candle_nn::ops::rms_norm(&on(&a)?, &on(&norm)?, 1e-6)?, rms_norm_composed(&a, &norm, 1e-6)?)?;

    let dir = TempDir::new("attn-gpu");
    let path = dir.0.join("quants.gguf");
    let w256 = t(det_normal(16 * 256, 36), &[16, 256]);
    let qtypes = [
        ("q8_0", GgmlDType::Q8_0, 1e-2f32),
        ("q4_0", GgmlDType::Q4_0, 2e-2f32),
        ("q4k", GgmlDType::Q4K, 2e-2f32),
        ("q5k", GgmlDType::Q5K, 2e-2f32),
        ("q6k", GgmlDType::Q6K, 2e-2f32),
    ];
    let entries: Vec<(String, Tensor, GgmlDType)> = qtypes
        .iter()
        .map(|(name, dt, _)| ((*name).to_string(), w256.clone(), *dt))
        .collect();
    write_gguf(&path, &[("general.architecture", Value::String("zoro".into()))], &entries)?;
    let file = WeightFile::open(&path)?;
    let x = t(det_normal(n * 256, 37), &[n, 256]);
    let row = x.narrow(0, 0, 1)?.contiguous()?;
    for (name, _, tol) in qtypes {
        let on_gpu = QMatMul::from_qtensor(file.read_qtensor(name, &device)?)?;
        let on_cpu = QMatMul::from_qtensor(file.read_qtensor(name, &Device::Cpu)?)?;
        #[cfg(feature = "vulkan")]
        let vk_exec0 = if device.is_vulkan() {
            candle_core::vulkan_backend::shaders::native_exec_count()
        } else {
            0
        };
        within(&format!("{name} 정확한 곱"), 1e-3, on_gpu.forward_exact(&on(&x)?)?, on_cpu.forward_exact(&x)?)?;
        within(&format!("{name} 곱 여러 행"), tol, on_gpu.forward(&on(&x)?)?, on_cpu.forward_exact(&x)?)?;
        within(&format!("{name} 곱 한 행"), tol, on_gpu.forward(&on(&row)?)?, on_cpu.forward_exact(&row)?)?;
        #[cfg(feature = "vulkan")]
        if let Ok(vd) = device.as_vulkan_device() {
            if !vd.is_cpu_device() && candle_core::vulkan_backend::shaders::native_enabled(vd) {
                let delta = candle_core::vulkan_backend::shaders::native_exec_count() - vk_exec0;
                assert!(delta > 0, "{name}: Vulkan GpuQuant 네이티브 셰이더 디스패치가 0 입니다 (P5-F07)");
            }
        }
    }
    assert!(crate::verify::decoder_ops_trusted(&device), "decoder_ops 자가 검증 통과");
    assert!(crate::verify::lm_head_argmax_trusted(&device), "lm_head_argmax_cs 자가 검증 통과");
    assert!(crate::verify::lm_head_dense_argmax_trusted(&device), "lm_head_dense_argmax_cs 자가 검증 통과");
    if device.is_rocm() || device.is_cuda() {
        assert!(
            crate::verify::lm_head_quant_argmax_trusted(&device),
            "{} fused_quant_argmax_cs(M=12) 자가 검증 통과",
            accel::backend_name(&device)
        );
    }

    assert!(wrong.is_empty(), "틀린 연산: {wrong:?}");
    println!("[DEVICE-CHECK] {} 기본 연산: 모두 허용 오차 안", accel::backend_name(&device));
    Ok(())
}

/// `flash_attn_blocks` KV + `causal_attention` + 융합 RoPE 검증 공용 실행기.
#[doc(hidden)]
pub fn check_flash_kv_and_fused_rope() -> Result<()> {
    use crate::accel;
    use crate::verify::{det_normal, rel_err};

    let t = |data: Vec<f32>, shape: &[usize]| Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap();
    let dev = accel::test_gpu();
    let cpu = Device::Cpu;
    let (h, tt, d) = (4usize, 17usize, 64usize);
    let x = t(det_normal(h * tt * d, 301), &[h, tt, d]);
    let rope_cpu = Rope::span(5, tt, 32, 10000.0, &cpu)?;
    let rope_gpu = Rope::span(5, tt, 32, 10000.0, &dev)?;
    let r_want = rope_cpu.apply(&x)?;
    let r_got = rope_gpu.apply(&x.to_device(&dev)?)?.to_device(&cpu)?;
    assert!(rel_err(&r_got, &r_want)? < 1e-5, "partial fused RoPE mismatch");

    let cos = t(det_normal(tt * (d / 2), 302), &[tt, d / 2]);
    let sin = t(det_normal(tt * (d / 2), 303), &[tt, d / 2]);
    let p_want = rotate_pairs(&x, &cos, &sin)?;
    let p_got = rotate_pairs(&x.to_device(&dev)?, &cos.to_device(&dev)?, &sin.to_device(&dev)?)?.to_device(&cpu)?;
    assert!(rel_err(&p_got, &p_want)? < 1e-5, "fused rotate_pairs mismatch");

    let (hq, hkv, d_attn, len) = (8usize, 2usize, 128usize, 48usize);
    let scale = 1.0 / (d_attn as f64).sqrt();
    let q = t(det_normal(hq * len * d_attn, 310), &[hq, len, d_attn]);
    let k = t(det_normal(hkv * len * d_attn, 311), &[hkv, len, d_attn]);
    let v = t(det_normal(hkv * len * d_attn, 312), &[hkv, len, d_attn]);
    let ca_want = causal_attention(&q, &k, &v, scale, &Causal::new(len, 16, &cpu)?)?;
    let ca_got = causal_attention(&q.to_device(&dev)?, &k.to_device(&dev)?, &v.to_device(&dev)?, scale, &Causal::new(len, 16, &dev)?)?.to_device(&cpu)?;
    assert!(rel_err(&ca_got, &ca_want)? < 1e-3, "causal_attention CUDA FlashAttn mismatch");

    let kt = k.transpose(1, 2)?.contiguous()?;
    let cut = |ten: &Tensor, dim: usize, s: usize, l: usize| ten.narrow(dim, s, l).unwrap().contiguous().unwrap();
    let mut lc_cpu = LayerCache::new(None);
    let mut lc_gpu = LayerCache::with_capacity(None, len + 16);
    let prefill = 32usize;
    lc_cpu.push(&cut(&kt, 2, 0, prefill), &cut(&v, 1, 0, prefill))?;
    lc_gpu.push(&cut(&kt, 2, 0, prefill).to_device(&dev)?, &cut(&v, 1, 0, prefill).to_device(&dev)?)?;
    assert_eq!(lc_gpu.stored_bytes(), lc_cpu.stored_bytes());

    for (step_off, step_n) in [(prefill, 1usize), (prefill + 1, 4usize)] {
        let m_cpu = StepMask::new(AttnMode::Causal, step_n, hq / hkv, &cpu)?;
        let m_gpu = StepMask::new(AttnMode::Causal, step_n, hq / hkv, &dev)?;
        let q_s = cut(&q, 1, step_off, step_n);
        let kt_s = cut(&kt, 2, step_off, step_n);
        let v_s = cut(&v, 1, step_off, step_n);
        let want = lc_cpu.attend(&q_s, &kt_s, &v_s, &m_cpu, scale)?;
        let got = lc_gpu
            .attend(&q_s.to_device(&dev)?, &kt_s.to_device(&dev)?, &v_s.to_device(&dev)?, &m_gpu, scale)?
            .to_device(&cpu)?;
        let err = rel_err(&got, &want)?;
        assert!(err < 1e-3, "LayerCache flash_attn_blocks step n={step_n}: rel_err={err:.2e}");
        lc_cpu.push(&kt_s, &v_s)?;
        lc_gpu.push(&kt_s.to_device(&dev)?, &v_s.to_device(&dev)?)?;
        assert_eq!(lc_gpu.stored_bytes(), lc_cpu.stored_bytes());
    }
    // 비인과 블록 초안(`AttnMode::Block`, n=8) 2-블록 `flash_attn_blocks` 도 CPU 와 일치해야 합니다.
    {
        let blk_off = prefill + 5;
        let blk_n = 8usize;
        let m_cpu = StepMask::new(AttnMode::Block, blk_n, hq / hkv, &cpu)?;
        let m_gpu = StepMask::new(AttnMode::Block, blk_n, hq / hkv, &dev)?;
        let q_s = cut(&q, 1, blk_off, blk_n);
        let kt_s = cut(&kt, 2, blk_off, blk_n);
        let v_s = cut(&v, 1, blk_off, blk_n);
        let want = lc_cpu.attend(&q_s, &kt_s, &v_s, &m_cpu, scale)?;
        let got = lc_gpu
            .attend(&q_s.to_device(&dev)?, &kt_s.to_device(&dev)?, &v_s.to_device(&dev)?, &m_gpu, scale)?
            .to_device(&cpu)?;
        let err = rel_err(&got, &want)?;
        assert!(err < 1e-3, "LayerCache noncausal AttnMode::Block step n={blk_n}: rel_err={err:.2e}");
    }
    println!("[DEVICE-CHECK] {} flash_attn_blocks KV + causal_attention + fused RoPE OK", accel::backend_name(&dev));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{det_normal, rel_err};

    fn naive_attention(q: &[f32], k: &[f32], v: &[f32], h: usize, hkv: usize, tt: usize, d: usize, scale: f32) -> Vec<f32> {
        let mut out = vec![0f32; h * tt * d];
        for head in 0..h {
            let kv = head / (h / hkv);
            for i in 0..tt {
                let mut sc: Vec<f32> = (0..=i)
                    .map(|j| (0..d).map(|x| q[(head * tt + i) * d + x] * k[(kv * tt + j) * d + x]).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                sc.iter_mut().for_each(|s| *s = (*s - m).exp());
                let z: f32 = sc.iter().sum();
                for x in 0..d {
                    out[(head * tt + i) * d + x] = sc.iter().enumerate().map(|(j, p)| p / z * v[(kv * tt + j) * d + x]).sum();
                }
            }
        }
        out
    }

    fn t(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap()
    }

    fn flat(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// 주의 층이 쓰는 연산을 하나씩 GPU 에서 돌려 CPU 와 비교합니다. 모델 시험이 실패할 때 어느 연산이 틀렸는지 `[DEVICE-OP]` 줄이 알려 줍니다.
    #[test]
    #[ignore = "GPU 가 필요합니다"]
    fn device_basic_ops_match_the_cpu() -> Result<()> {
        super::check_basic_ops()
    }

    #[test]
    fn rms_norm_matches_the_formula_and_both_paths_agree() -> Result<()> {
        let x = t(det_normal(3 * 8, 1), &[3, 8]);
        let w = t(det_normal(8, 2), &[8]);
        let got = flat(&rms_norm(&x, &w, 1e-6)?);
        let xs = flat(&x);
        let ws = flat(&w);
        for r in 0..3 {
            let row = &xs[r * 8..(r + 1) * 8];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / 8.0 + 1e-6).sqrt();
            for c in 0..8 {
                assert!((got[r * 8 + c] - row[c] * inv * ws[c]).abs() < 1e-5);
            }
        }
        let composed = rms_norm_composed(&x, &w, 1e-6)?;
        assert!(rel_err(&rms_norm(&x, &w, 1e-6)?, &composed)? < 1e-6);
        Ok(())
    }

    #[test]
    fn rope_rotates_the_front_and_keeps_the_tail() -> Result<()> {
        let (h, tt, d, rot) = (2usize, 5usize, 12usize, 8usize);
        let x = t(det_normal(h * tt * d, 3), &[h, tt, d]);
        let got = flat(&Rope::new(tt, rot, 10000.0, &Device::Cpu)?.apply(&x)?);
        let xs = flat(&x);
        for head in 0..h {
            for pos in 0..tt {
                let base = (head * tt + pos) * d;
                for i in 0..rot / 2 {
                    let ang = pos as f64 * 10000f64.powf(-(2.0 * i as f64) / rot as f64);
                    let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                    let (x1, x2) = (xs[base + i], xs[base + rot / 2 + i]);
                    assert!((got[base + i] - (x1 * c - x2 * s)).abs() < 1e-5, "앞 절반 {head}/{pos}/{i}");
                    assert!((got[base + rot / 2 + i] - (x2 * c + x1 * s)).abs() < 1e-5, "뒤 절반 {head}/{pos}/{i}");
                }
                for i in rot..d {
                    assert_eq!(got[base + i], xs[base + i], "회전하지 않는 꼬리");
                }
            }
        }
        // 위치 0 은 항등
        for i in 0..d {
            assert!((got[i] - xs[i]).abs() < 1e-6);
        }
        assert!(Rope::new(4, 7, 1e4, &Device::Cpu).is_err());
        assert!(Rope::new(4, 16, 1e4, &Device::Cpu)?.apply(&x).is_err(), "회전 차원이 head_dim 보다 큼");
        Ok(())
    }

    #[test]
    fn attention_matches_the_naive_loops_for_every_chunking() -> Result<()> {
        let (h, hkv, tt, d) = (4usize, 2usize, 7usize, 6usize);
        let q = t(det_normal(h * tt * d, 4), &[h, tt, d]);
        let k = t(det_normal(hkv * tt * d, 5), &[hkv, tt, d]);
        let v = t(det_normal(hkv * tt * d, 6), &[hkv, tt, d]);
        let scale = 1.0 / (d as f32).sqrt();
        let want = naive_attention(&flat(&q), &flat(&k), &flat(&v), h, hkv, tt, d, scale);
        for chunk in [1usize, 3, 7, 512] {
            let causal = Causal::new(tt, chunk, &Device::Cpu)?;
            let got = causal_attention(&q, &k, &v, scale as f64, &causal)?;
            assert_eq!(got.dims(), &[h, tt, d]);
            let err = rel_err(&got, &t(want.clone(), &[h, tt, d]))?;
            assert!(err < 1e-5, "구간 {chunk}: {err}");
        }
        let bad_kv = t(det_normal(3 * tt * d, 7), &[3, tt, d]);
        assert!(causal_attention(&q, &bad_kv, &v, 1.0, &Causal::new(tt, 4, &Device::Cpu)?).is_err());
        assert!(Causal::new(4, 0, &Device::Cpu).is_err());
        Ok(())
    }

    #[test]
    fn a_token_never_sees_the_future() -> Result<()> {
        // 마지막 토큰의 K·V 를 바꿔도 앞쪽 토큰의 출력은 같아야 합니다.
        let (h, tt, d) = (2usize, 6usize, 4usize);
        let q = t(det_normal(h * tt * d, 8), &[h, tt, d]);
        let k = t(det_normal(h * tt * d, 9), &[h, tt, d]);
        let v = t(det_normal(h * tt * d, 10), &[h, tt, d]);
        let mut k2 = flat(&k);
        let mut v2 = flat(&v);
        for head in 0..h {
            for x in 0..d {
                k2[(head * tt + tt - 1) * d + x] += 5.0;
                v2[(head * tt + tt - 1) * d + x] -= 7.0;
            }
        }
        let causal = Causal::new(tt, 4, &Device::Cpu)?;
        let a = causal_attention(&q, &k, &v, 0.5, &causal)?;
        let b = causal_attention(&q, &t(k2, &[h, tt, d]), &t(v2, &[h, tt, d]), 0.5, &causal)?;
        let diff = (a.narrow(1, 0, tt - 1)? - b.narrow(1, 0, tt - 1)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        let last = (a.narrow(1, tt - 1, 1)? - b.narrow(1, tt - 1, 1)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(last > 1e-3, "마지막 토큰은 자기 자신의 K·V 에 반응해야 합니다");
        Ok(())
    }

    /// 앞 `past` 토큰을 캐시에 넣고 뒤 `n` 토큰을 읽습니다. 코덱이 없으면 원본 기준값입니다.
    fn read_after(codec: Option<Arc<KvCodec>>, past: usize, n: usize, mode: AttnMode) -> Result<(Tensor, usize)> {
        let (h, hkv, d, tt) = (8usize, 4usize, 16usize, past + n);
        let q = t(det_normal(h * tt * d, 21), &[h, tt, d]);
        let k = t(det_normal(hkv * tt * d, 22), &[hkv, tt, d]);
        let v = t(det_normal(hkv * tt * d, 23), &[hkv, tt, d]);
        let kt = k.transpose(1, 2)?.contiguous()?;
        let cut = |x: &Tensor, dim: usize, s: usize, l: usize| x.narrow(dim, s, l).unwrap().contiguous().unwrap();
        let mut lc = LayerCache::new(codec);
        lc.push(&cut(&kt, 2, 0, past / 2), &cut(&v, 1, 0, past / 2))?;
        lc.push(&cut(&kt, 2, past / 2, past - past / 2), &cut(&v, 1, past / 2, past - past / 2))?;
        let mask = StepMask::new(mode, n, h / hkv, &Device::Cpu)?;
        let out = lc.attend(&cut(&q, 1, past, n), &cut(&kt, 2, past, n), &cut(&v, 1, past, n), &mask, 0.25)?;
        Ok((out, lc.stored_bytes()))
    }

    #[test]
    fn a_compressed_cache_stays_close_to_the_exact_one_and_is_smaller() -> Result<()> {
        // 새 토큰 하나 (압축 행 위에서 바로), 여러 토큰 (이력만 풀어서), 블록 초안을 모두 지납니다.
        for (n, mode) in [(1usize, AttnMode::Causal), (3, AttnMode::Causal), (3, AttnMode::Block)] {
            let (exact, plain_bytes) = read_after(None, 30, n, mode)?;
            let codec = Arc::new(KvCodec::new(16, &Device::Cpu)?);
            let (got, packed_bytes) = read_after(Some(codec), 30, n, mode)?;
            assert_eq!(got.dims(), exact.dims());
            let err = rel_err(&got, &exact)?;
            assert!(err < 0.1, "{n}토큰 {mode:?}: 원본 대비 상대오차 {err}");
            // 벡터 하나가 16 + 8 바이트입니다 (F32 는 64 바이트).
            assert_eq!(packed_bytes * 64, plain_bytes * 24);
        }
        Ok(())
    }

    #[test]
    fn a_compressed_cache_keeps_merging_past_the_tail_limit() -> Result<()> {
        let codec = Arc::new(KvCodec::new(16, &Device::Cpu)?);
        let (exact, _) = read_after(None, TAIL_LIMIT * 2 + 7, 1, AttnMode::Causal)?;
        let (got, _) = read_after(Some(codec), TAIL_LIMIT * 2 + 7, 1, AttnMode::Causal)?;
        assert!(rel_err(&got, &exact)? < 0.1);
        Ok(())
    }

    /// 🌟 CUDA 실기 검증: 사전할당 BHSD 원본 KV + `flash_attn_blocks`, 인과 `causal_attention`,
    /// 융합 `Rope::apply` · `rotate_pairs`, 장문맥 split-KV (`1x4096`) 자가 검증.
    #[test]
    #[ignore = "GPU 장치(CUDA)가 필요합니다"]
    fn device_cuda_flash_kv_and_fused_rope_match_cpu() -> Result<()> {
        super::check_flash_kv_and_fused_rope()
    }
}
