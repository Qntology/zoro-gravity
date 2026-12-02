//! GLM-SigLiT 헤드: 동결된 GravityOCR-KO CogViT 14×14 패치 특징 (`post_layernorm`, 1024차원)과
//! 공유 토큰 임베딩(`token_embd.weight`, 1536차원)을 같은 L2 정규화 검색 공간(`dim=256`)으로 투영합니다.
//!
//! - 비전: 2D 정규화 좌표 보강 + Shared Dense MAP Head (전역 풀링 벡터와 패치별 위치 벡터를 동일 `v_proj -> out_proj -> MLP` 로 공유)
//! - 텍스트: 양방향 1D-Conv(k=3) + Attention Pooling + 선형 투영 (별도 텍스트 인코더 타워 없음)
//! - 손실: 다중 양성 Pairwise Sigmoid Loss (`logit_scale`, `logit_bias`)

use std::collections::HashMap;
use std::fs::File;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use rayon::prelude::*;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, DeviceLocation, Tensor, D};
use candle_nn::ops::softmax_last_dim;

use zoro_runtime::attention::{full_attention, layer_norm, ATTN_QUERY_CHUNK};
use zoro_runtime::verify;
use crate::siglip2::PatchGrid;

/// 모델 폴더(`models/gocr/`) 안의 GLM-SigLiT 헤드 가중치 파일 이름
pub const SIGLIT_HEAD_FILE: &str = "siglit_head.safetensors";
/// 페이지 스캔 기본 패치 상한 (14×14 격자, 2×2 병합 배수)
pub const DEFAULT_SCAN_PATCHES: usize = 384;
/// 심볼 크롭 스캔 패치 상한
pub const SYMBOL_SCAN_PATCHES: usize = 64;

const LN_EPS: f64 = 1e-6;

#[derive(Debug, Clone, PartialEq)]
pub struct SiglitConfig {
    pub in_dim: usize,
    pub text_in_dim: usize,
    pub dim: usize,
    pub num_heads: usize,
    pub mlp_dim: usize,
    pub default_max_patches: usize,
    pub use_pos_2d: bool,
}

impl Default for SiglitConfig {
    fn default() -> Self {
        Self {
            in_dim: 1024,
            text_in_dim: 1536,
            dim: 256,
            num_heads: 8,
            mlp_dim: 512,
            default_max_patches: DEFAULT_SCAN_PATCHES,
            use_pos_2d: true,
        }
    }
}

struct SiglitGpu {
    loc: DeviceLocation,
    pos_proj_w_t: Tensor,
    pos_proj_b: Tensor,
    pos_scale: Tensor,
    in_norm_w: Tensor,
    in_norm_b: Tensor,
    in_proj_w_t: Tensor,
    in_proj_b: Tensor,
    map_probe: Tensor,
    map_q_w_t: Tensor,
    map_q_b: Tensor,
    map_k_w_t: Tensor,
    map_k_b: Tensor,
    map_v_w_t: Tensor,
    map_v_b: Tensor,
    map_out_w_t: Tensor,
    map_out_b: Tensor,
    map_ln_w: Tensor,
    map_ln_b: Tensor,
    map_fc1_w_t: Tensor,
    map_fc1_b: Tensor,
    map_fc2_w_t: Tensor,
    map_fc2_b: Tensor,
    /// 9 slices `[1, 1, 1, d]` for 3x3 depthwise residual conv + bias `[1, 1, 1, d]`.
    spatial_conv_taps: Option<(Vec<Tensor>, Tensor)>,
    ctx_proj_w_t: Option<Tensor>,
    ctx_proj_b: Option<Tensor>,
    ctx_gate: Option<Tensor>,
    coord_cache: Mutex<HashMap<(usize, usize), Tensor>>,
}

type GpuCacheSlot = Arc<Mutex<Option<Arc<SiglitGpu>>>>;

fn gpu_registry() -> &'static Mutex<Vec<Weak<Mutex<Option<Arc<SiglitGpu>>>>>> {
    static REG: OnceLock<Mutex<Vec<Weak<Mutex<Option<Arc<SiglitGpu>>>>>>> = OnceLock::new();
    REG.get_or_init(|| {
        zoro_runtime::residency::register_settle_hook(clear_gpu_caches);
        Mutex::new(Vec::new())
    })
}

pub fn clear_gpu_caches() {
    let mut reg = gpu_registry().lock().unwrap_or_else(|p| p.into_inner());
    reg.retain(|w| {
        if let Some(arc) = w.upgrade() {
            *arc.lock().unwrap_or_else(|p| p.into_inner()) = None;
            true
        } else {
            false
        }
    });
}

pub struct SiglitHead {
    cfg: SiglitConfig,
    // Vision 2D normalized coordinate injection
    pos_proj_w_t: Tensor,
    pos_proj_b: Tensor,
    pos_scale: Tensor,
    // Vision input norm + projection
    in_norm_w: Tensor,
    in_norm_b: Tensor,
    in_proj_w_t: Tensor,
    in_proj_b: Tensor,
    // Shared Dense MAP Head
    map_probe: Tensor,
    map_q_w_t: Tensor,
    map_q_b: Tensor,
    map_k_w_t: Tensor,
    map_k_b: Tensor,
    map_v_w_t: Tensor,
    map_v_b: Tensor,
    map_out_w_t: Tensor,
    map_out_b: Tensor,
    map_ln_w: Tensor,
    map_ln_b: Tensor,
    map_fc1_w_t: Tensor,
    map_fc1_b: Tensor,
    map_fc2_w_t: Tensor,
    map_fc2_b: Tensor,
    // Shared-embedding lightweight text head
    text_in_w_t: Tensor,
    text_in_b: Tensor,
    text_conv_w: Tensor,
    text_conv_b: Tensor,
    text_norm_w: Tensor,
    text_norm_b: Tensor,
    text_pool_w_t: Tensor,
    text_pool_b: Tensor,
    text_out_w_t: Tensor,
    text_out_b: Tensor,
    // Pairwise Sigmoid calibration
    logit_scale: f32,
    logit_bias: f32,
    // V4.0 optional depthwise 3x3 spatial residual conv ([9, d] row-major) & gated context residual
    spatial_conv_kd: Option<(Vec<f32>, Vec<f32>)>,
    ctx_proj_w_t: Option<Tensor>,
    ctx_proj_b: Option<Tensor>,
    ctx_gate: Option<Tensor>,
    gpu_cache: GpuCacheSlot,
}

fn read_safetensors_metadata(path: &Path) -> Result<HashMap<String, String>> {
    let mut f = File::open(path).with_context(|| format!("siglit 헤드를 열 수 없습니다: {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 16 * 1024 * 1024 {
        bail!("safetensors 머리말 크기가 비정상입니다: {header_len}");
    }
    let mut hdr = vec![0u8; header_len];
    f.read_exact(&mut hdr)?;
    let parsed: serde_json::Value = serde_json::from_slice(&hdr)?;
    let mut out = HashMap::new();
    if let Some(obj) = parsed.get("__metadata__").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(out)
}

fn check_dims(t: &Tensor, name: &str, expected: &[usize]) -> Result<()> {
    if t.dims() != expected {
        bail!("{name} 모양이 {:?} 여야 하는데 {:?} 입니다", expected, t.dims());
    }
    Ok(())
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

impl SiglitHead {
    pub fn from_file(path: &Path) -> Result<Self> {
        let meta = read_safetensors_metadata(path)?;
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("siglit 헤드를 읽을 수 없습니다: {}", path.display()))?;
        let mut cfg = SiglitConfig::default();
        if let Some(t) = tensors.get("vision.in_proj.weight") {
            let dims = t.dims();
            if dims.len() == 2 {
                cfg.dim = dims[0];
                cfg.in_dim = dims[1];
            }
        }
        if let Some(t) = tensors.get("text.in_proj.weight") {
            let dims = t.dims();
            if dims.len() == 2 {
                cfg.text_in_dim = dims[1];
            }
        }
        if let Some(t) = tensors.get("vision.map.mlp.fc1.weight") {
            let dims = t.dims();
            if dims.len() == 2 {
                cfg.mlp_dim = dims[0];
            }
        }
        let parse_usize = |k: &str, dst: &mut usize| {
            if let Some(v) = meta.get(k).and_then(|s| s.parse::<usize>().ok()) {
                *dst = v;
            }
        };
        parse_usize("in_dim", &mut cfg.in_dim);
        parse_usize("text_in_dim", &mut cfg.text_in_dim);
        parse_usize("dim", &mut cfg.dim);
        parse_usize("num_heads", &mut cfg.num_heads);
        parse_usize("mlp_dim", &mut cfg.mlp_dim);
        parse_usize("default_max_patches", &mut cfg.default_max_patches);
        if let Some(v) = meta.get("use_pos_2d") {
            cfg.use_pos_2d = v == "true" || v == "1";
        }
        Self::from_tensors(cfg, tensors)
    }

    pub fn from_tensors(cfg: SiglitConfig, tensors: HashMap<String, Tensor>) -> Result<Self> {
        if cfg.num_heads == 0 || !cfg.dim.is_multiple_of(cfg.num_heads) {
            bail!("SiglitConfig: dim {} 은 num_heads {} 의 배수여야 합니다", cfg.dim, cfg.num_heads);
        }
        let get = |name: &str, expected: &[usize]| -> Result<Tensor> {
            let t = tensors
                .get(name)
                .with_context(|| format!("siglit_head 에 {name} 텐서가 없습니다"))?
                .to_dtype(DType::F32)?;
            check_dims(&t, name, expected)?;
            Ok(t)
        };
        let (ci, ti, d, m) = (cfg.in_dim, cfg.text_in_dim, cfg.dim, cfg.mlp_dim);
        let in_proj_w = get("vision.map.in_proj_weight", &[3 * d, d])?;
        let in_proj_b = get("vision.map.in_proj_bias", &[3 * d])?;
        let map_q_w_t = in_proj_w.narrow(0, 0, d)?.t()?.contiguous()?;
        let map_k_w_t = in_proj_w.narrow(0, d, d)?.t()?.contiguous()?;
        let map_v_w_t = in_proj_w.narrow(0, 2 * d, d)?.t()?.contiguous()?;
        let map_q_b = in_proj_b.narrow(0, 0, d)?.contiguous()?;
        let map_k_b = in_proj_b.narrow(0, d, d)?.contiguous()?;
        let map_v_b = in_proj_b.narrow(0, 2 * d, d)?.contiguous()?;

        let logit_scale = get("logit_scale", &[1])?.to_vec1::<f32>()?[0];
        let logit_bias = get("logit_bias", &[1])?.to_vec1::<f32>()?[0];
        let spatial_conv_kd = match (
            tensors.get("vision.spatial_conv.weight"),
            tensors.get("vision.spatial_conv.bias"),
        ) {
            (Some(wt), Some(bt)) => {
                let wt = wt.to_dtype(DType::F32)?;
                let bt = bt.to_dtype(DType::F32)?;
                let w_flat = if wt.dims() == [d, 1, 3, 3] {
                    wt.reshape((d, 9))?
                } else {
                    check_dims(&wt, "vision.spatial_conv.weight", &[d, 9])?;
                    wt
                };
                check_dims(&bt, "vision.spatial_conv.bias", &[d])?;
                let w_kd = w_flat.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                let b_v = bt.flatten_all()?.to_vec1::<f32>()?;
                Some((w_kd, b_v))
            }
            _ => None,
        };
        let (ctx_proj_w_t, ctx_proj_b, ctx_gate) = match (
            tensors.get("vision.ctx_proj.weight"),
            tensors.get("vision.ctx_proj.bias"),
            tensors.get("vision.ctx_gate"),
        ) {
            (Some(w), Some(b), Some(g)) => {
                let w = w.to_dtype(DType::F32)?;
                let b = b.to_dtype(DType::F32)?;
                let g = g.to_dtype(DType::F32)?;
                check_dims(&w, "vision.ctx_proj.weight", &[d, d])?;
                check_dims(&b, "vision.ctx_proj.bias", &[d])?;
                check_dims(&g, "vision.ctx_gate", &[d])?;
                (Some(w.t()?.contiguous()?), Some(b), Some(g))
            }
            _ => (None, None, None),
        };

        let gpu_cache: GpuCacheSlot = Arc::new(Mutex::new(None));
        gpu_registry()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Arc::downgrade(&gpu_cache));

        Ok(Self {
            pos_proj_w_t: get("vision.pos_proj.weight", &[ci, 4])?.t()?.contiguous()?,
            pos_proj_b: get("vision.pos_proj.bias", &[ci])?,
            pos_scale: get("vision.pos_scale", &[1])?,
            in_norm_w: get("vision.in_norm.weight", &[ci])?,
            in_norm_b: get("vision.in_norm.bias", &[ci])?,
            in_proj_w_t: get("vision.in_proj.weight", &[d, ci])?.t()?.contiguous()?,
            in_proj_b: get("vision.in_proj.bias", &[d])?,
            map_probe: get("vision.map.probe", &[1, 1, d])?,
            map_q_w_t,
            map_q_b,
            map_k_w_t,
            map_k_b,
            map_v_w_t,
            map_v_b,
            map_out_w_t: get("vision.map.out_proj.weight", &[d, d])?.t()?.contiguous()?,
            map_out_b: get("vision.map.out_proj.bias", &[d])?,
            map_ln_w: get("vision.map.layernorm.weight", &[d])?,
            map_ln_b: get("vision.map.layernorm.bias", &[d])?,
            map_fc1_w_t: get("vision.map.mlp.fc1.weight", &[m, d])?.t()?.contiguous()?,
            map_fc1_b: get("vision.map.mlp.fc1.bias", &[m])?,
            map_fc2_w_t: get("vision.map.mlp.fc2.weight", &[d, m])?.t()?.contiguous()?,
            map_fc2_b: get("vision.map.mlp.fc2.bias", &[d])?,
            text_in_w_t: get("text.in_proj.weight", &[d, ti])?.t()?.contiguous()?,
            text_in_b: get("text.in_proj.bias", &[d])?,
            text_conv_w: get("text.conv.weight", &[d, d, 3])?,
            text_conv_b: get("text.conv.bias", &[d])?,
            text_norm_w: get("text.norm.weight", &[d])?,
            text_norm_b: get("text.norm.bias", &[d])?,
            text_pool_w_t: get("text.pool.weight", &[1, d])?.t()?.contiguous()?,
            text_pool_b: get("text.pool.bias", &[1])?,
            text_out_w_t: get("text.out_proj.weight", &[d, d])?.t()?.contiguous()?,
            text_out_b: get("text.out_proj.bias", &[d])?,
            cfg,
            logit_scale,
            logit_bias,
            spatial_conv_kd,
            ctx_proj_w_t,
            ctx_proj_b,
            ctx_gate,
            gpu_cache,
        })
    }

fn cached_coord_grid(rows: usize, cols: usize) -> Result<Tensor> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), Tensor>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(t) = guard.get(&(rows, cols)) {
            return Ok(t.clone());
        }
    }
    let n = rows * cols;
    let mut coords = Vec::with_capacity(n * 4);
    for r in 0..rows {
        let yn = 2.0 * ((r as f32 + 0.5) / rows as f32) - 1.0;
        for c in 0..cols {
            let xn = 2.0 * ((c as f32 + 0.5) / cols as f32) - 1.0;
            coords.extend_from_slice(&[yn, xn, yn * yn, xn * xn]);
        }
    }
    let coord_t = Tensor::from_vec(coords, (n, 4), &Device::Cpu)?;
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert((rows, cols), coord_t.clone());
    }
    Ok(coord_t)
}

fn apply_spatial_conv_residual(h0: &[f32], rows: usize, cols: usize, d: usize, w_kd: &[f32], bias: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols * d);
    out.extend_from_slice(h0);
    for p in out.chunks_exact_mut(d) {
        for (dst, &b) in p.iter_mut().zip(bias) {
            *dst += b;
        }
    }
    for r in 0..rows {
        for c in 0..cols {
            let dst = &mut out[(r * cols + c) * d..(r * cols + c + 1) * d];
            for dr in -1isize..=1 {
                let nr = r as isize + dr;
                if nr < 0 || nr >= rows as isize {
                    continue;
                }
                for dc in -1isize..=1 {
                    let nc = c as isize + dc;
                    if nc < 0 || nc >= cols as isize {
                        continue;
                    }
                    let k = ((dr + 1) * 3 + (dc + 1)) as usize;
                    let w = &w_kd[k * d..(k + 1) * d];
                    let src = &h0[(nr as usize * cols + nc as usize) * d..][..d];
                    for ((y, &x), &wk) in dst.iter_mut().zip(src).zip(w) {
                        *y += x * wk;
                    }
                }
            }
        }
    }
    out
}

    pub fn config(&self) -> &SiglitConfig {
        &self.cfg
    }

    pub fn logit_params(&self) -> (f32, f32) {
        (self.logit_scale, self.logit_bias)
    }

    fn map_mlp(&self, x: &Tensor) -> Result<Tensor> {
        let h = x.matmul(&self.map_fc1_w_t)?.broadcast_add(&self.map_fc1_b)?.gelu_erf()?;
        Ok(h.matmul(&self.map_fc2_w_t)?.broadcast_add(&self.map_fc2_b)?)
    }

    /// 행 우선 2D CogViT 특징 `[rows * cols, in_dim]` 을 L2 정규화된 패치 격자 및 전역 풀링 벡터로 투영합니다.
    pub fn project_grid(&self, raw_row_major: &[f32], rows: usize, cols: usize, width: u32, height: u32) -> Result<PatchGrid> {
        let n = rows * cols;
        if n == 0 || raw_row_major.len() != n * self.cfg.in_dim {
            bail!(
                "패치 특징 길이가 맞지 않습니다: {} != {}×{}×{}",
                raw_row_major.len(),
                rows,
                cols,
                self.cfg.in_dim
            );
        }
        let d = self.cfg.dim;
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let dev = &Device::Cpu;
        let mut x = Tensor::from_slice(raw_row_major, (n, self.cfg.in_dim), dev)?;
        if self.cfg.use_pos_2d {
            let coord_t = Self::cached_coord_grid(rows, cols)?;
            let pos = coord_t
                .matmul(&self.pos_proj_w_t)?
                .broadcast_add(&self.pos_proj_b)?
                .broadcast_mul(&self.pos_scale)?;
            x = (x + pos)?;
        }
        let mut h0 = layer_norm(&x, &self.in_norm_w, &self.in_norm_b, LN_EPS)?
            .matmul(&self.in_proj_w_t)?
            .broadcast_add(&self.in_proj_b)?;
        if let Some((w_kd, bias)) = &self.spatial_conv_kd {
            let h0_vec = h0.flatten_all()?.to_vec1::<f32>()?;
            let mixed = Self::apply_spatial_conv_residual(&h0_vec, rows, cols, d, w_kd, bias);
            h0 = Tensor::from_vec(mixed, (n, d), dev)?;
        }

        // Dense patch branch (attention weight 결합 건너뛰기: v -> out_proj -> residual MLP)
        let v_all = h0.matmul(&self.map_v_w_t)?.broadcast_add(&self.map_v_b)?;
        let vp = v_all.matmul(&self.map_out_w_t)?.broadcast_add(&self.map_out_b)?;
        let patches_t = (&vp + self.map_mlp(&layer_norm(&vp, &self.map_ln_w, &self.map_ln_b, LN_EPS)?)?)?;

        // Pooled global branch (probe query -> MHA -> out_proj -> residual MLP)
        let q = self
            .map_probe
            .reshape((1, d))?
            .matmul(&self.map_q_w_t)?
            .broadcast_add(&self.map_q_b)?
            .reshape((1, 1, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((nh, 1, hd))?;
        let k = h0
            .matmul(&self.map_k_w_t)?
            .broadcast_add(&self.map_k_b)?
            .reshape((1, n, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((nh, n, hd))?;
        let v = v_all
            .reshape((1, n, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((nh, n, hd))?;
        let attn = full_attention(&q, &k, &v, 1.0 / (hd as f64).sqrt(), ATTN_QUERY_CHUNK)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((1, d))?;
        let vg = attn.matmul(&self.map_out_w_t)?.broadcast_add(&self.map_out_b)?;
        let pooled_t = (&vg + self.map_mlp(&layer_norm(&vg, &self.map_ln_w, &self.map_ln_b, LN_EPS)?)?)?.squeeze(0)?;

        let patches_t = if let (Some(cw), Some(cb), Some(cg)) = (&self.ctx_proj_w_t, &self.ctx_proj_b, &self.ctx_gate) {
            let ctx = pooled_t
                .unsqueeze(0)?
                .matmul(cw)?
                .broadcast_add(cb)?
                .tanh()?
                .broadcast_mul(&cg.unsqueeze(0)?)?;
            patches_t.broadcast_add(&ctx)?
        } else {
            patches_t
        };

        let mut patches = patches_t.flatten_all()?.to_vec1::<f32>()?;
        patches.chunks_mut(d).for_each(l2_normalize);
        let mut pooled = pooled_t.to_vec1::<f32>()?;
        l2_normalize(&mut pooled);

        Ok(PatchGrid { rows, cols, dim: d, patches, pooled, width, height })
    }

    /// 여러 원시 격자를 병렬로 투영합니다 (`rayon::par_iter`).
    pub fn project_grids_batch(&self, items: &[(&[f32], usize, usize, u32, u32)]) -> Result<Vec<PatchGrid>> {
        items
            .par_iter()
            .map(|&(raw, rows, cols, w, h)| self.project_grid(raw, rows, cols, w, h))
            .collect()
    }

    fn ensure_gpu(&self, device: &Device) -> Result<Arc<SiglitGpu>> {
        let loc = device.location();
        let mut guard = self.gpu_cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(cached) = guard.as_ref() {
            if cached.loc == loc {
                return Ok(Arc::clone(cached));
            }
        }
        let d = self.cfg.dim;
        let to_dev = |t: &Tensor| t.to_device(device);
        let spatial_conv_taps = match &self.spatial_conv_kd {
            Some((w_kd, bias)) => {
                let mut taps = Vec::with_capacity(9);
                for k in 0..9 {
                    taps.push(Tensor::from_slice(&w_kd[k * d..(k + 1) * d], (1, 1, 1, d), device)?);
                }
                let b_t = Tensor::from_slice(bias, (1, 1, 1, d), device)?;
                Some((taps, b_t))
            }
            None => None,
        };
        let entry = Arc::new(SiglitGpu {
            loc,
            pos_proj_w_t: to_dev(&self.pos_proj_w_t)?,
            pos_proj_b: to_dev(&self.pos_proj_b)?,
            pos_scale: to_dev(&self.pos_scale)?,
            in_norm_w: to_dev(&self.in_norm_w)?,
            in_norm_b: to_dev(&self.in_norm_b)?,
            in_proj_w_t: to_dev(&self.in_proj_w_t)?,
            in_proj_b: to_dev(&self.in_proj_b)?,
            map_probe: to_dev(&self.map_probe)?,
            map_q_w_t: to_dev(&self.map_q_w_t)?,
            map_q_b: to_dev(&self.map_q_b)?,
            map_k_w_t: to_dev(&self.map_k_w_t)?,
            map_k_b: to_dev(&self.map_k_b)?,
            map_v_w_t: to_dev(&self.map_v_w_t)?,
            map_v_b: to_dev(&self.map_v_b)?,
            map_out_w_t: to_dev(&self.map_out_w_t)?,
            map_out_b: to_dev(&self.map_out_b)?,
            map_ln_w: to_dev(&self.map_ln_w)?,
            map_ln_b: to_dev(&self.map_ln_b)?,
            map_fc1_w_t: to_dev(&self.map_fc1_w_t)?,
            map_fc1_b: to_dev(&self.map_fc1_b)?,
            map_fc2_w_t: to_dev(&self.map_fc2_w_t)?,
            map_fc2_b: to_dev(&self.map_fc2_b)?,
            spatial_conv_taps,
            ctx_proj_w_t: self.ctx_proj_w_t.as_ref().map(to_dev).transpose()?,
            ctx_proj_b: self.ctx_proj_b.as_ref().map(to_dev).transpose()?,
            ctx_gate: self.ctx_gate.as_ref().map(to_dev).transpose()?,
            coord_cache: Mutex::new(HashMap::new()),
        });
        *guard = Some(Arc::clone(&entry));
        Ok(entry)
    }

    /// CogViT GPU 출력 `[B, rows * cols, in_dim]` F32 를 호스트 왕복 없이 장치에서 직접
    /// 투영 · 3×3 공간 합성곱 · L2 정규화한 뒤 4배 작은 `[B, rows*cols, dim]` + `[B, dim]` 만 다운로드합니다.
    pub fn project_grids_gpu(
        &self,
        post_unshuffled: &Tensor,
        rows: usize,
        cols: usize,
        dims_wh: &[(u32, u32)],
    ) -> Result<Vec<PatchGrid>> {
        let (batch, n, in_dim) = post_unshuffled.dims3()?;
        if batch != dims_wh.len() || n != rows * cols || in_dim != self.cfg.in_dim {
            bail!(
                "project_grids_gpu: 입력 {:?} != [{}, {}×{}, {}]",
                post_unshuffled.dims(),
                dims_wh.len(),
                rows,
                cols,
                self.cfg.in_dim
            );
        }
        if batch == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let dev = post_unshuffled.device();
        if dev.is_cpu() {
            let flat = post_unshuffled.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let each = n * in_dim;
            let items: Vec<(&[f32], usize, usize, u32, u32)> = dims_wh
                .iter()
                .enumerate()
                .map(|(j, &(w, h))| (&flat[j * each..(j + 1) * each], rows, cols, w, h))
                .collect();
            return self.project_grids_batch(&items);
        }

        let g = self.ensure_gpu(dev)?;
        let d = self.cfg.dim;
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let mut x = if post_unshuffled.dtype() == DType::F32 {
            post_unshuffled.clone()
        } else {
            post_unshuffled.to_dtype(DType::F32)?
        };
        if self.cfg.use_pos_2d {
            let pos = {
                let mut cc = g.coord_cache.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(t) = cc.get(&(rows, cols)) {
                    t.clone()
                } else {
                    let coord_dev = Self::cached_coord_grid(rows, cols)?.to_device(dev)?;
                    let pos = coord_dev
                        .matmul(&g.pos_proj_w_t)?
                        .broadcast_add(&g.pos_proj_b)?
                        .broadcast_mul(&g.pos_scale)?
                        .unsqueeze(0)?;
                    if cc.len() >= 32 {
                        cc.clear();
                    }
                    cc.insert((rows, cols), pos.clone());
                    pos
                }
            };
            x = x.broadcast_add(&pos)?;
        }
        let use_vis = verify::vis_ops_trusted(dev);
        let x2 = x.reshape((batch * n, in_dim))?;
        let x_norm = if use_vis {
            candle_core::vis_ops::fused_res_layernorm_ls(
                &x2, None, None, Some(&g.in_norm_w), Some(&g.in_norm_b), LN_EPS as f32, DType::F32,
            )?.1
        } else {
            layer_norm(&x2, &g.in_norm_w, &g.in_norm_b, LN_EPS)?
        };
        let mut h0 = x_norm.matmul(&g.in_proj_w_t)?.broadcast_add(&g.in_proj_b)?;
        if let Some((taps, bias)) = &g.spatial_conv_taps {
            let h4 = h0.reshape((batch, rows, cols, d))?;
            let padded = h4.pad_with_zeros(1, 1, 1)?.pad_with_zeros(2, 1, 1)?;
            let mut acc = h4.broadcast_add(bias)?;
            for (k, tap) in taps.iter().enumerate() {
                let (dr, dc) = (k / 3, k % 3);
                let sl = padded.narrow(1, dr, rows)?.narrow(2, dc, cols)?;
                acc = (acc + sl.broadcast_mul(tap)?)?;
            }
            h0 = acc.reshape((batch * n, d))?;
        }

        let map_mlp_gpu = |inp: &Tensor| -> Result<Tensor> {
            let fc1_raw = inp.matmul(&g.map_fc1_w_t)?;
            let act = if use_vis {
                candle_core::vis_ops::fused_bias_gelu(
                    &fc1_raw,
                    Some(&g.map_fc1_b),
                    candle_core::vis_ops::GeluMode::ExactErf,
                )?
            } else {
                fc1_raw.broadcast_add(&g.map_fc1_b)?.gelu_erf()?
            };
            Ok(act.matmul(&g.map_fc2_w_t)?.broadcast_add(&g.map_fc2_b)?)
        };
        let map_ln_gpu = |inp: &Tensor| -> Result<Tensor> {
            if use_vis {
                Ok(candle_core::vis_ops::fused_res_layernorm_ls(
                    inp, None, None, Some(&g.map_ln_w), Some(&g.map_ln_b), LN_EPS as f32, DType::F32,
                )?.1)
            } else {
                layer_norm(inp, &g.map_ln_w, &g.map_ln_b, LN_EPS)
            }
        };

        // Dense patch branch `[B * n, d]`
        let v_all = h0.matmul(&g.map_v_w_t)?.broadcast_add(&g.map_v_b)?;
        let vp = v_all.matmul(&g.map_out_w_t)?.broadcast_add(&g.map_out_b)?;
        let patches_t = (&vp + map_mlp_gpu(&map_ln_gpu(&vp)?)?)?.reshape((batch, n, d))?;

        // Pooled global branch `[B, d]`
        let q = g
            .map_probe
            .reshape((1, d))?
            .matmul(&g.map_q_w_t)?
            .broadcast_add(&g.map_q_b)?
            .reshape((1, 1, nh, hd))?
            .transpose(1, 2)?
            .broadcast_as((batch, nh, 1, hd))?
            .contiguous()?
            .reshape((batch * nh, 1, hd))?;
        let k = h0
            .matmul(&g.map_k_w_t)?
            .broadcast_add(&g.map_k_b)?
            .reshape((batch, n, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch * nh, n, hd))?;
        let v = v_all
            .reshape((batch, n, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch * nh, n, hd))?;
        let attn = full_attention(&q, &k, &v, 1.0 / (hd as f64).sqrt(), ATTN_QUERY_CHUNK)?
            .reshape((batch, nh, 1, hd))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, d))?;
        let vg = attn.matmul(&g.map_out_w_t)?.broadcast_add(&g.map_out_b)?;
        let pooled_t = (&vg + map_mlp_gpu(&map_ln_gpu(&vg)?)?)?;

        let patches_t = if let (Some(cw), Some(cb), Some(cg)) = (&g.ctx_proj_w_t, &g.ctx_proj_b, &g.ctx_gate) {
            let ctx = pooled_t
                .matmul(cw)?
                .broadcast_add(cb)?
                .tanh()?
                .broadcast_mul(&cg.unsqueeze(0)?)?
                .unsqueeze(1)?;
            patches_t.broadcast_add(&ctx)?
        } else {
            patches_t
        };

        // L2 normalize on GPU so download is `[B, n, dim]` + `[B, dim]` ready for scoring.
        let p_norm = patches_t.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-8f32, f32::MAX)?;
        let patches_u = patches_t.broadcast_div(&p_norm)?;
        let q_norm = pooled_t.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-8f32, f32::MAX)?;
        let pooled_u = pooled_t.broadcast_div(&q_norm)?;

        let p_host = patches_u.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let q_host = pooled_u.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let each_p = n * d;
        Ok(dims_wh
            .iter()
            .enumerate()
            .map(|(j, &(width, height))| PatchGrid {
                rows,
                cols,
                dim: d,
                patches: p_host[j * each_p..(j + 1) * each_p].to_vec(),
                pooled: q_host[j * d..(j + 1) * d].to_vec(),
                width,
                height,
            })
            .collect())
    }

    /// 공유 토큰 임베딩 `[L, text_in_dim]` 을 L2 정규화된 `[dim]` 쿼리 벡터로 변환합니다.
    pub fn encode_text_embeds(&self, embeds: &Tensor) -> Result<Vec<f32>> {
        let (l, c) = embeds.dims2()?;
        if l == 0 || c != self.cfg.text_in_dim {
            bail!("텍스트 임베딩 모양이 [L, {}] 여야 하는데 [{l}, {c}] 입니다", self.cfg.text_in_dim);
        }
        let x = if embeds.dtype() == DType::F32 && embeds.device().is_cpu() {
            embeds.clone()
        } else {
            embeds.to_device(&Device::Cpu)?.to_dtype(DType::F32)?
        };
        let h = x.matmul(&self.text_in_w_t)?.broadcast_add(&self.text_in_b)?.gelu_erf()?;
        let h_ncl = h.t()?.unsqueeze(0)?.contiguous()?;
        let conv = h_ncl
            .conv1d(&self.text_conv_w, 1, 1, 1, 1)?
            .squeeze(0)?
            .t()?
            .broadcast_add(&self.text_conv_b)?
            .gelu_erf()?;
        let h = layer_norm(&(h + conv)?, &self.text_norm_w, &self.text_norm_b, LN_EPS)?;
        let scores = h.matmul(&self.text_pool_w_t)?.broadcast_add(&self.text_pool_b)?.squeeze(1)?;
        let weights = softmax_last_dim(&scores.unsqueeze(0)?)?.squeeze(0)?.unsqueeze(1)?;
        let pooled = h.broadcast_mul(&weights)?.sum(0)?.unsqueeze(0)?;
        let mut out = pooled
            .matmul(&self.text_out_w_t)?
            .broadcast_add(&self.text_out_b)?
            .squeeze(0)?
            .to_vec1::<f32>()?;
        l2_normalize(&mut out);
        Ok(out)
    }

    /// 각 패치와 정규화된 텍스트 쿼리 벡터 간의 Sigmoid 확률 `sigmoid(exp(scale) * dot + bias)`.
    pub fn patch_probabilities(&self, grid: &PatchGrid, query: &[f32]) -> Result<Vec<f32>> {
        if grid.dim != self.cfg.dim || query.len() != self.cfg.dim {
            bail!("차원 불일치: grid={}, query={}, head={}", grid.dim, query.len(), self.cfg.dim);
        }
        let t = self.logit_scale.exp();
        let b = self.logit_bias;
        Ok((0..grid.len())
            .map(|i| {
                let p = grid.patch(i);
                let dot: f32 = p.iter().zip(query).map(|(x, y)| x * y).sum();
                let z = t * dot + b;
                1.0 / (1.0 + (-z).exp())
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoro_runtime::verify::det_normal;
    use zoro_runtime::weights::testing::TempDir;

    fn synthetic_tensors(cfg: &SiglitConfig) -> HashMap<String, Tensor> {
        let mut m = HashMap::new();
        let mut seed = 1000u64;
        let mut make = |shape: &[usize], gain: f32| -> Tensor {
            seed += 1;
            let n: usize = shape.iter().product();
            let v: Vec<f32> = det_normal(n, seed).into_iter().map(|x| x * gain).collect();
            Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
        };
        let (ci, ti, d, mlp) = (cfg.in_dim, cfg.text_in_dim, cfg.dim, cfg.mlp_dim);
        m.insert("vision.pos_proj.weight".into(), make(&[ci, 4], 0.1));
        m.insert("vision.pos_proj.bias".into(), make(&[ci], 0.01));
        m.insert("vision.pos_scale".into(), Tensor::from_vec(vec![0.2f32], &[1], &Device::Cpu).unwrap());
        m.insert("vision.in_norm.weight".into(), Tensor::ones(&[ci], DType::F32, &Device::Cpu).unwrap());
        m.insert("vision.in_norm.bias".into(), Tensor::zeros(&[ci], DType::F32, &Device::Cpu).unwrap());
        m.insert("vision.in_proj.weight".into(), make(&[d, ci], 0.1));
        m.insert("vision.in_proj.bias".into(), make(&[d], 0.01));
        m.insert("vision.map.probe".into(), make(&[1, 1, d], 0.1));
        m.insert("vision.map.in_proj_weight".into(), make(&[3 * d, d], 0.1));
        m.insert("vision.map.in_proj_bias".into(), make(&[3 * d], 0.01));
        m.insert("vision.map.out_proj.weight".into(), make(&[d, d], 0.1));
        m.insert("vision.map.out_proj.bias".into(), make(&[d], 0.01));
        m.insert("vision.map.layernorm.weight".into(), Tensor::ones(&[d], DType::F32, &Device::Cpu).unwrap());
        m.insert("vision.map.layernorm.bias".into(), Tensor::zeros(&[d], DType::F32, &Device::Cpu).unwrap());
        m.insert("vision.map.mlp.fc1.weight".into(), make(&[mlp, d], 0.1));
        m.insert("vision.map.mlp.fc1.bias".into(), make(&[mlp], 0.01));
        m.insert("vision.map.mlp.fc2.weight".into(), make(&[d, mlp], 0.1));
        m.insert("vision.map.mlp.fc2.bias".into(), make(&[d], 0.01));
        m.insert("text.in_proj.weight".into(), make(&[d, ti], 0.1));
        m.insert("text.in_proj.bias".into(), make(&[d], 0.01));
        m.insert("text.conv.weight".into(), make(&[d, d, 3], 0.05));
        m.insert("text.conv.bias".into(), make(&[d], 0.01));
        m.insert("text.norm.weight".into(), Tensor::ones(&[d], DType::F32, &Device::Cpu).unwrap());
        m.insert("text.norm.bias".into(), Tensor::zeros(&[d], DType::F32, &Device::Cpu).unwrap());
        m.insert("text.pool.weight".into(), make(&[1, d], 0.1));
        m.insert("text.pool.bias".into(), make(&[1], 0.01));
        m.insert("text.out_proj.weight".into(), make(&[d, d], 0.1));
        m.insert("text.out_proj.bias".into(), make(&[d], 0.01));
        m.insert("logit_scale".into(), Tensor::from_vec(vec![10f32.ln()], &[1], &Device::Cpu).unwrap());
        m.insert("logit_bias".into(), Tensor::from_vec(vec![-10.0f32], &[1], &Device::Cpu).unwrap());
        m
    }

    #[test]
    fn project_grid_and_text_embeds_produce_unit_vectors_and_round_trip() -> Result<()> {
        let cfg = SiglitConfig {
            in_dim: 16,
            text_in_dim: 24,
            dim: 8,
            num_heads: 2,
            mlp_dim: 16,
            default_max_patches: 64,
            use_pos_2d: true,
        };
        let tensors = synthetic_tensors(&cfg);
        let dir = TempDir::new("siglit");
        let path = dir.0.join("siglit_head.safetensors");
        candle_core::safetensors::save(&tensors, &path)?;

        let head = SiglitHead::from_file(&path)?;
        assert_eq!(head.config().in_dim, 16);
        assert_eq!(head.config().text_in_dim, 24);
        assert_eq!(head.config().dim, 8);

        let raw = det_normal(6 * 16, 42);
        let grid = head.project_grid(&raw, 2, 3, 420, 280)?;
        assert_eq!((grid.rows, grid.cols, grid.dim), (2, 3, 8));
        for i in 0..grid.len() {
            let n: f32 = grid.patch(i).iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-5, "patch {i} norm={n}");
        }
        let pn: f32 = grid.pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((pn - 1.0).abs() < 1e-5, "pooled norm={pn}");

        let e1 = Tensor::from_vec(det_normal(3 * 24, 1), (3, 24), &Device::Cpu)?;
        let e2 = Tensor::from_vec(det_normal(1 * 24, 2), (1, 24), &Device::Cpu)?;
        let q1 = head.encode_text_embeds(&e1)?;
        let q2 = head.encode_text_embeds(&e2)?;
        assert!((q1.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);
        assert!((q2.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < 1e-5);
        assert!(q1.iter().zip(&q2).any(|(a, b)| (a - b).abs() > 1e-3));

        let probs = head.patch_probabilities(&grid, &q1)?;
        assert_eq!(probs.len(), 6);
        assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));

        // V4 optional spatial_conv + ctx_proj/ctx_gate tensors
        let mut v4 = synthetic_tensors(&cfg);
        v4.insert("vision.spatial_conv.weight".into(), Tensor::zeros(&[cfg.dim, 1, 3, 3], DType::F32, &Device::Cpu)?);
        v4.insert("vision.spatial_conv.bias".into(), Tensor::zeros(&[cfg.dim], DType::F32, &Device::Cpu)?);
        v4.insert("vision.ctx_proj.weight".into(), Tensor::zeros(&[cfg.dim, cfg.dim], DType::F32, &Device::Cpu)?);
        v4.insert("vision.ctx_proj.bias".into(), Tensor::zeros(&[cfg.dim], DType::F32, &Device::Cpu)?);
        v4.insert("vision.ctx_gate".into(), Tensor::zeros(&[cfg.dim], DType::F32, &Device::Cpu)?);
        let head_v4 = SiglitHead::from_tensors(cfg, v4)?;
        let batch = head_v4.project_grids_batch(&[(&raw, 2, 3, 420, 280), (&raw, 2, 3, 420, 280)])?;
        assert_eq!(batch.len(), 2);
        let max_diff = batch[0]
            .patches
            .iter()
            .zip(&grid.patches)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "zero-init V4 head should match V3.2: diff={max_diff}");
        Ok(())
    }
}
