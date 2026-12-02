//! Ternary Bonsai (`Q2_0_G128` symmetric `{-1, 0, +1}` + lossless `FP16` scale + signed Block-128 Hadamard),
//! `NVFP4`/`NVFP8` linear companion weights, and `BF16` / `NVFP8` Sidecar Restoration.
//!
//! Supported companion sidecar entries in a single mmap'd `.safetensors`:
//! 1. Ternary Bonsai (`Q2_0_G128`, delegated to `candle_core::quantized::BonsaiQ2Weight` across CUDA/ROCm/Vulkan/CPU):
//!    - `<weight>.bonsai.blocks`: `U8` `[N, (K / 128) * 34]`
//!    - `<weight>.bonsai.sign`: `U8` `[K / 8]`
//!    - `<weight>.bonsai.rescue_a` (`[r, K]`) & `rescue_b` (`[N, r]`): dense `BF16`/`F16`/`F32` or `NVFP8` (`.weight_packed` + `.weight_scale_2`)
//! 2. Dense boundary highway adapters (`blk.{i}.bonsai_highway.{down,up}`):
//!    - Dense `BF16`/`F16`/`F32` or `NVFP8` (`.weight_packed` + `.weight_scale_2`)
//! 3. Companion planar `NVFP4` / `NVFP8` linear weights (ModelOpt / compressed-tensors naming):
//!    - `<weight>.weight_packed`: `U8` / `F8_E4M3` (`[N, K/2]` for NVFP4, `[N, K]` for NVFP8)
//!    - `<weight>.weight_scale`: optional `F8_E4M3` / `U8` `[N, K/16]` (present iff NVFP4)
//!    - `<weight>.weight_scale_2`: `F32` `[N]`

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::bonsai::{
    encode_q2_0_g128_row_exact, fwht_128_signed_cpu, BonsaiQ2Weight, BONSAI_BLOCK_BYTES,
    BONSAI_BLOCK_ELEMS,
};
use candle_core::quantized::{
    decode_nvfp8_rows, encode_nvfp8_rows, NvfpFormat, NvfpPlanarLayout, NvfpWeight,
};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::accel;
use super::residency::{dense_linear, Group};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StDtype {
    U8,
    F8E4M3,
    BF16,
    F16,
    F32,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "U8" => Some(Self::U8),
            "F8_E4M3" => Some(Self::F8E4M3),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::U8 => "U8",
            Self::F8E4M3 => "F8_E4M3",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    fn size(self) -> usize {
        match self {
            Self::U8 | Self::F8E4M3 => 1,
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
struct StEntry {
    dtype: StDtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

/// Which `Group` owns a tensor name (GGUF base tensor, NVFP linear weight, or sidecar highway tensor).
pub fn belongs_to_group(name: &str, group: Group) -> bool {
    match group {
        Group::Blocks { start, end } => {
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some((idx_str, _)) = rest.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<u32>() {
                        return (start..end).contains(&idx);
                    }
                }
            }
            false
        }
        Group::Vision => name.starts_with("model.visual.") || name.starts_with("vision_model."),
        Group::Output => name == "output.weight" || name == "output_norm.weight",
        Group::Embedding => name == "token_embd.weight",
        Group::Head => false,
        Group::Text => name.starts_with("text_model."),
    }
}

/// Highway adapter loaded either as a dense tensor or a planar NVFP8 weight.
pub enum HighwayWeight {
    Dense(Tensor),
    Nvfp(NvfpWeight),
}

enum RescueLinear {
    Dense(Tensor),
    Nvfp(NvfpWeight),
}

impl RescueLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(w) => dense_linear(x, w),
            Self::Nvfp(nw) => Ok(nw.forward(x)?),
        }
    }
}

/// Mmap'd companion `.safetensors` containing `Q2_0_G128` Bonsai weights, `BF16`/`NVFP8` rescue & highways,
/// and optional `NVFP4`/`NVFP8` quantized linear layers.
pub struct BonsaiSidecar {
    path: PathBuf,
    map: Mmap,
    entries: HashMap<String, StEntry>,
    bonsai_dims: HashMap<String, [usize; 2]>,
    bonsai_bases: Vec<String>,
    highway_names: Vec<String>,
    nvfp_dims: HashMap<String, ([usize; 2], NvfpFormat)>,
    nvfp_bases: Vec<String>,
}

impl std::fmt::Debug for BonsaiSidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BonsaiSidecar")
            .field("path", &self.path)
            .field("bonsai_weights", &self.bonsai_bases.len())
            .field("nvfp_weights", &self.nvfp_bases.len())
            .field("highways", &self.highway_names.len())
            .finish()
    }
}

impl BonsaiSidecar {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Bonsai/NVFP sidecar 를 열 수 없습니다: {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Bonsai/NVFP sidecar mmap 실패: {}", path.display()))?;
        if map.len() < 8 {
            bail!("{}: safetensors 파일이 너무 짧습니다", path.display());
        }
        let header_len = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let start = 8usize
            .checked_add(header_len)
            .filter(|&s| s <= map.len())
            .ok_or_else(|| anyhow!("{}: 잘못된 safetensors 머리말 길이", path.display()))?;
        let head: serde_json::Value = serde_json::from_slice(&map[8..start])?;
        let obj = head
            .as_object()
            .ok_or_else(|| anyhow!("{}: safetensors 머리말이 JSON 객체가 아닙니다", path.display()))?;

        let mut entries = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dt_str = v["dtype"].as_str().unwrap_or("?");
            let dtype = StDtype::parse(dt_str)
                .ok_or_else(|| anyhow!("{}: 지원하지 않는 sidecar dtype {dt_str} ({name})", path.display()))?;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: shape 없음"))?
                .iter()
                .map(|d| d.as_u64().map(|x| x as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| anyhow!("{name}: shape 가 정수가 아님"))?;
            let off = v["data_offsets"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: data_offsets 없음"))?;
            let b = off
                .first()
                .and_then(|x| x.as_u64())
                .ok_or_else(|| anyhow!("{name}: begin 없음"))? as usize;
            let e = off
                .get(1)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| anyhow!("{name}: end 없음"))? as usize;
            let elems: usize = shape.iter().product();
            let begin = start + b;
            let end = start + e;
            if b > e || end > map.len() || e - b != elems * dtype.size() {
                bail!("{name}: sidecar 데이터 범위 오류");
            }
            entries.insert(name.clone(), StEntry { dtype, shape, begin, end });
        }

        let mut bonsai_bases = Vec::new();
        let mut bonsai_dims = HashMap::new();
        let mut highway_set = BTreeSet::new();
        let mut nvfp_bases = Vec::new();
        let mut nvfp_dims = HashMap::new();

        for name in entries.keys() {
            if let Some(base) = name.strip_suffix(".bonsai.blocks") {
                let eb = &entries[name];
                if eb.dtype != StDtype::U8
                    || eb.shape.len() != 2
                    || !eb.shape[1].is_multiple_of(BONSAI_BLOCK_BYTES)
                {
                    bail!("{name}: blocks 형식/모양이 잘못되었습니다 ({:?}, {:?})", eb.dtype, eb.shape);
                }
                let n = eb.shape[0];
                let k = (eb.shape[1] / BONSAI_BLOCK_BYTES) * BONSAI_BLOCK_ELEMS;
                let sign_key = format!("{base}.bonsai.sign");
                let es = entries
                    .get(&sign_key)
                    .ok_or_else(|| anyhow!("{sign_key} 텐서가 sidecar 에 없습니다"))?;
                if es.dtype != StDtype::U8 || es.shape != [k / 8] {
                    bail!("{sign_key}: 모양 {:?} != [{}]", es.shape, k / 8);
                }
                let check_rescue = |suffix: &str| -> Result<Option<[usize; 2]>> {
                    let raw_key = format!("{base}.bonsai.{suffix}");
                    let wp_key = format!("{raw_key}.weight_packed");
                    if let Some(er) = entries.get(&raw_key) {
                        if er.shape.len() != 2 {
                            bail!("{raw_key}: 2차원이어야 합니다 ({:?})", er.shape);
                        }
                        return Ok(Some([er.shape[0], er.shape[1]]));
                    }
                    if let Some(ew) = entries.get(&wp_key) {
                        if ew.shape.len() != 2 || !matches!(ew.dtype, StDtype::U8 | StDtype::F8E4M3) {
                            bail!("{wp_key}: NVFP8 rescue 형식/모양 오류");
                        }
                        let s2 = entries
                            .get(&format!("{raw_key}.weight_scale_2"))
                            .ok_or_else(|| anyhow!("{raw_key}.weight_scale_2 없음"))?;
                        if s2.dtype != StDtype::F32 || s2.shape != [ew.shape[0]] {
                            bail!("{raw_key}.weight_scale_2 모양/형식 오류");
                        }
                        return Ok(Some([ew.shape[0], ew.shape[1]]));
                    }
                    Ok(None)
                };
                match (check_rescue("rescue_a")?, check_rescue("rescue_b")?) {
                    (Some(ra), Some(rb)) => {
                        if ra[0] != rb[1] || ra[1] != k || rb[0] != n {
                            bail!("{base}: rescue 모양 불일치 A={ra:?}, B={rb:?}, [N,K]=[{n},{k}]");
                        }
                    }
                    (None, None) => {}
                    _ => bail!("{base}: rescue_a 와 rescue_b 가 짝을 이루어야 합니다"),
                }
                bonsai_bases.push(base.to_string());
                bonsai_dims.insert(base.to_string(), [n, k]);
            } else if name.ends_with(".bonsai_highway.down") || name.ends_with(".bonsai_highway.up") {
                let eh = &entries[name];
                if eh.shape.len() != 2 {
                    bail!("{name}: highway 는 2차원이어야 합니다 ({:?})", eh.shape);
                }
                highway_set.insert(name.clone());
            } else if let Some(hname) = name
                .strip_suffix(".weight_packed")
                .filter(|b| b.ends_with(".bonsai_highway.down") || b.ends_with(".bonsai_highway.up"))
            {
                let ew = &entries[name];
                let s2 = entries
                    .get(&format!("{hname}.weight_scale_2"))
                    .ok_or_else(|| anyhow!("{hname}.weight_scale_2 없음"))?;
                if ew.shape.len() != 2 || s2.dtype != StDtype::F32 || s2.shape != [ew.shape[0]] {
                    bail!("{name}: highway NVFP8 형식/모양 오류");
                }
                highway_set.insert(hname.to_string());
            } else if let Some(base) = name.strip_suffix(".weight_packed") {
                if base.contains(".bonsai.rescue_") {
                    continue;
                }
                let ew = &entries[name];
                if ew.shape.len() != 2 || !matches!(ew.dtype, StDtype::U8 | StDtype::F8E4M3) {
                    bail!("{name}: weight_packed 는 U8/F8_E4M3 2D 여야 합니다 ({:?}, {:?})", ew.dtype, ew.shape);
                }
                let rows = ew.shape[0];
                let s2 = entries
                    .get(&format!("{base}.weight_scale_2"))
                    .ok_or_else(|| anyhow!("{base}.weight_scale_2 텐서가 sidecar 에 없습니다"))?;
                if s2.dtype != StDtype::F32 || (s2.shape != [rows] && s2.shape != [1]) {
                    bail!("{base}.weight_scale_2 모양/형식 오류 ({:?}, {:?})", s2.dtype, s2.shape);
                }
                let (cols, fmt) = if let Some(bs) = entries.get(&format!("{base}.weight_scale")) {
                    let cols = ew.shape[1] * 2;
                    if !matches!(bs.dtype, StDtype::U8 | StDtype::F8E4M3)
                        || bs.shape != [rows, cols / 16]
                    {
                        bail!("{base}.weight_scale 모양/형식 오류 ({:?}, {:?})", bs.dtype, bs.shape);
                    }
                    NvfpPlanarLayout::nvfp4(rows, cols)?;
                    (cols, NvfpFormat::Nvfp4)
                } else {
                    let cols = ew.shape[1];
                    NvfpPlanarLayout::nvfp8(rows, cols)?;
                    (cols, NvfpFormat::Nvfp8)
                };
                nvfp_bases.push(base.to_string());
                nvfp_dims.insert(base.to_string(), ([rows, cols], fmt));
            }
        }
        bonsai_bases.sort();
        nvfp_bases.sort();
        let highway_names: Vec<String> = highway_set.into_iter().collect();

        Ok(Self {
            path: path.to_path_buf(),
            map,
            entries,
            bonsai_dims,
            bonsai_bases,
            highway_names,
            nvfp_dims,
            nvfp_bases,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn has_bonsai(&self, name: &str) -> bool {
        self.bonsai_dims.contains_key(name)
    }

    pub fn has_nvfp(&self, name: &str) -> bool {
        self.nvfp_dims.contains_key(name)
    }

    pub fn logical_dims(&self, name: &str) -> Option<Vec<usize>> {
        self.bonsai_dims
            .get(name)
            .map(|&[n, k]| vec![n, k])
            .or_else(|| self.nvfp_dims.get(name).map(|&(dims, _)| vec![dims[0], dims[1]]))
    }

    pub fn nvfp_format(&self, name: &str) -> Option<NvfpFormat> {
        self.nvfp_dims.get(name).map(|&(_, f)| f)
    }

    pub fn bonsai_bases(&self) -> &[String] {
        &self.bonsai_bases
    }

    pub fn nvfp_bases(&self) -> &[String] {
        &self.nvfp_bases
    }

    pub fn bonsai_bases_in(&self, group: Group) -> Vec<String> {
        self.bonsai_bases
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    pub fn nvfp_bases_in(&self, group: Group) -> Vec<String> {
        self.nvfp_bases
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    pub fn highway_names_in(&self, group: Group) -> Vec<String> {
        self.highway_names
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    fn read_f32_vec(&self, entry: &StEntry) -> Result<Vec<f32>> {
        let slice = &self.map[entry.begin..entry.end];
        Ok(match entry.dtype {
            StDtype::F32 => slice
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            StDtype::BF16 => slice
                .chunks_exact(2)
                .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect(),
            StDtype::F16 => slice
                .chunks_exact(2)
                .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect(),
            other => bail!("F32 로 읽을 수 없는 sidecar dtype: {other:?}"),
        })
    }

    /// `(device_bytes, heap_bytes)` accounted by all sidecar entries belonging to `group`.
    pub fn group_bytes(&self, group: Group, device: &Device) -> Result<(u64, u64)> {
        let mut dev_b = 0u64;
        let mut heap_b = 0u64;
        let dense_dt = accel::dense_dtype(device);
        let on_gpu_heap = !device.is_cpu() && !device.is_vulkan();

        for base in &self.bonsai_bases {
            if !belongs_to_group(base, group) {
                continue;
            }
            let blk = &self.entries[&format!("{base}.bonsai.blocks")];
            let sgn = &self.entries[&format!("{base}.bonsai.sign")];
            let bbytes = (blk.end - blk.begin) as u64 + (sgn.end - sgn.begin) as u64;
            dev_b += bbytes;
            if on_gpu_heap {
                heap_b += bbytes;
            }
            for suffix in ["rescue_a", "rescue_b"] {
                let raw_key = format!("{base}.bonsai.{suffix}");
                if let Some(e) = self.entries.get(&raw_key) {
                    let elems: usize = e.shape.iter().product();
                    let rb = (elems * dense_dt.size_in_bytes()) as u64;
                    dev_b += rb;
                    if !device.is_cpu() && !device.is_vulkan() {
                        heap_b += rb;
                    }
                } else if let Some(ew) = self.entries.get(&format!("{raw_key}.weight_packed")) {
                    let [rows, cols] = [ew.shape[0], ew.shape[1]];
                    let rb = if cols.is_multiple_of(8) {
                        NvfpPlanarLayout::nvfp8(rows, cols)?.total_bytes as u64
                    } else {
                        (rows * cols * dense_dt.size_in_bytes()) as u64
                    };
                    dev_b += rb;
                    if !device.is_cpu() && !device.is_vulkan() {
                        heap_b += rb;
                    }
                }
            }
        }

        for base in &self.nvfp_bases {
            if !belongs_to_group(base, group) {
                continue;
            }
            let ([rows, cols], fmt) = self.nvfp_dims[base];
            let nb = NvfpPlanarLayout::new(fmt, rows, cols)?.total_bytes as u64;
            dev_b += nb;
            if on_gpu_heap {
                heap_b += nb;
            }
        }

        for hname in &self.highway_names {
            if !belongs_to_group(hname, group) {
                continue;
            }
            let hb = if let Some(e) = self.entries.get(hname) {
                let elems: usize = e.shape.iter().product();
                (elems * dense_dt.size_in_bytes()) as u64
            } else {
                let ew = &self.entries[&format!("{hname}.weight_packed")];
                let [rows, cols] = [ew.shape[0], ew.shape[1]];
                if cols.is_multiple_of(8) {
                    NvfpPlanarLayout::nvfp8(rows, cols)?.total_bytes as u64
                } else {
                    (rows * cols * dense_dt.size_in_bytes()) as u64
                }
            };
            dev_b += hb;
            if !device.is_cpu() && !device.is_vulkan() {
                heap_b += hb;
            }
        }

        Ok((dev_b, heap_b))
    }

    fn load_tensor_entry(&self, entry: &StEntry, target_dtype: DType, device: &Device) -> Result<Tensor> {
        let slice = &self.map[entry.begin..entry.end];
        let t = match entry.dtype {
            StDtype::U8 | StDtype::F8E4M3 => Tensor::from_slice(slice, entry.shape.clone(), device)?,
            StDtype::BF16 => {
                let (head, body, tail) = unsafe { slice.align_to::<bf16>() };
                if !head.is_empty() || !tail.is_empty() {
                    let v: Vec<bf16> = slice
                        .chunks_exact(2)
                        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect();
                    Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
                } else {
                    Tensor::from_slice(body, entry.shape.clone(), &Device::Cpu)?
                }
            }
            StDtype::F16 => {
                let v: Vec<f16> = slice
                    .chunks_exact(2)
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
            }
            StDtype::F32 => {
                let v: Vec<f32> = slice
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
            }
        };
        if matches!(entry.dtype, StDtype::U8 | StDtype::F8E4M3) {
            return Ok(t);
        }
        let t = if t.dtype() != target_dtype { t.to_dtype(target_dtype)? } else { t };
        Ok(if t.device().same_device(device) { t } else { t.to_device(device)? })
    }

    fn load_nvfp_raw_prefix(&self, prefix: &str, device: &Device) -> Result<HighwayWeight> {
        let ew = &self.entries[&format!("{prefix}.weight_packed")];
        let es2 = &self.entries[&format!("{prefix}.weight_scale_2")];
        let qdata = &self.map[ew.begin..ew.end];
        let rscale = self.read_f32_vec(es2)?;
        let rows = ew.shape[0];
        if let Some(ebs) = self.entries.get(&format!("{prefix}.weight_scale")) {
            let cols = ew.shape[1] * 2;
            let bscale = &self.map[ebs.begin..ebs.end];
            let nw = NvfpWeight::from_safetensors_parts(
                qdata,
                Some(bscale),
                &rscale,
                rows,
                cols,
                NvfpFormat::Nvfp4,
                device,
            )?;
            Ok(HighwayWeight::Nvfp(nw))
        } else {
            let cols = ew.shape[1];
            if cols.is_multiple_of(8) {
                let nw = NvfpWeight::from_safetensors_parts(
                    qdata,
                    None,
                    &rscale,
                    rows,
                    cols,
                    NvfpFormat::Nvfp8,
                    device,
                )?;
                Ok(HighwayWeight::Nvfp(nw))
            } else {
                let expanded_rscale = if rscale.len() == 1 {
                    vec![rscale[0]; rows]
                } else {
                    rscale
                };
                let vals = decode_nvfp8_rows(qdata, &expanded_rscale, rows, cols)?;
                let target_dt = accel::dense_dtype(device);
                let t = Tensor::from_vec(vals, (rows, cols), &Device::Cpu)?
                    .to_dtype(target_dt)?
                    .to_device(device)?;
                Ok(HighwayWeight::Dense(t))
            }
        }
    }

    pub fn load_nvfp(&self, base: &str, device: &Device) -> Result<NvfpWeight> {
        if !self.nvfp_dims.contains_key(base) {
            bail!("{base}: sidecar 에 NVFP 가중치가 없습니다");
        }
        match self.load_nvfp_raw_prefix(base, device)? {
            HighwayWeight::Nvfp(w) => Ok(w),
            HighwayWeight::Dense(_) => bail!("{base}: NVFP 가중치 열 align 오류"),
        }
    }

    pub fn load_bonsai(&self, base: &str, device: &Device) -> Result<BonsaiWeight> {
        let &[n, k] = self
            .bonsai_dims
            .get(base)
            .ok_or_else(|| anyhow!("{base}: sidecar 에 Bonsai 가중치가 없습니다"))?;
        let eb = &self.entries[&format!("{base}.bonsai.blocks")];
        let es = &self.entries[&format!("{base}.bonsai.sign")];
        let q2 = BonsaiQ2Weight::from_raw(
            &self.map[eb.begin..eb.end],
            &self.map[es.begin..es.end],
            n,
            k,
            device,
        )?;

        let rescue_dt = DType::F32;
        let load_rescue = |suffix: &str| -> Result<Option<RescueLinear>> {
            let raw_key = format!("{base}.bonsai.{suffix}");
            if let Some(e) = self.entries.get(&raw_key) {
                return Ok(Some(RescueLinear::Dense(
                    self.load_tensor_entry(e, rescue_dt, device)?,
                )));
            }
            if self.entries.contains_key(&format!("{raw_key}.weight_packed")) {
                return Ok(Some(match self.load_nvfp_raw_prefix(&raw_key, device)? {
                    HighwayWeight::Nvfp(nw) => RescueLinear::Nvfp(nw),
                    HighwayWeight::Dense(t) => RescueLinear::Dense(
                        if t.dtype() == DType::F32 { t } else { t.to_dtype(DType::F32)? },
                    ),
                }));
            }
            Ok(None)
        };
        let rescue_a = load_rescue("rescue_a")?;
        let rescue_b = load_rescue("rescue_b")?;

        Ok(BonsaiWeight { q2, rescue_a, rescue_b })
    }

    pub fn load_highway_weight(&self, name: &str, device: &Device) -> Result<HighwayWeight> {
        if let Some(e) = self.entries.get(name) {
            return Ok(HighwayWeight::Dense(
                self.load_tensor_entry(e, DType::F32, device)?,
            ));
        }
        if self.entries.contains_key(&format!("{name}.weight_packed")) {
            return Ok(match self.load_nvfp_raw_prefix(name, device)? {
                HighwayWeight::Nvfp(nw) => HighwayWeight::Nvfp(nw),
                HighwayWeight::Dense(t) => HighwayWeight::Dense(
                    if t.dtype() == DType::F32 { t } else { t.to_dtype(DType::F32)? },
                ),
            });
        }
        bail!("{name}: sidecar 에 highway 텐서가 없습니다")
    }

    pub fn load_highway(&self, name: &str, device: &Device) -> Result<Tensor> {
        match self.load_highway_weight(name, device)? {
            HighwayWeight::Dense(t) => Ok(t),
            HighwayWeight::Nvfp(nw) => Ok(nw.dequantize_to(DType::F32)?),
        }
    }
}

/// Runtime weight combining `Q2_0_G128` signed-Hadamard ternary blocks (`candle_core::quantized::BonsaiQ2Weight`)
/// with optional pre-rotation `F32` (loaded from `BF16` or `NVFP8`) low-rank rescue.
pub struct BonsaiWeight {
    q2: BonsaiQ2Weight,
    rescue_a: Option<RescueLinear>,
    rescue_b: Option<RescueLinear>,
}

impl BonsaiWeight {
    pub fn dims(&self) -> (usize, usize) {
        self.q2.dims()
    }

    pub fn from_host(
        n: usize,
        k: usize,
        blocks: Vec<u8>,
        sign: Vec<u8>,
        rescue_a: Option<Tensor>,
        rescue_b: Option<Tensor>,
        device: &Device,
    ) -> Result<Self> {
        let cast = |t: Option<Tensor>| -> Result<Option<RescueLinear>> {
            t.map(|x| {
                let x = if x.dtype() == DType::F32 { x } else { x.to_dtype(DType::F32)? };
                Ok(RescueLinear::Dense(x))
            })
            .transpose()
        };
        let (rescue_a, rescue_b) = (cast(rescue_a)?, cast(rescue_b)?);
        let q2 = BonsaiQ2Weight::from_raw(&blocks, &sign, n, k, device)?;
        Ok(Self { q2, rescue_a, rescue_b })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dt = x.dtype();
        let (_n, k) = self.q2.dims();
        let y = self.q2.forward(x)?;
        if let (Some(a), Some(b)) = (&self.rescue_a, &self.rescue_b) {
            let flat_in = x.reshape(((), k))?;
            let m = flat_in.dim(0)?;
            if m == 0 {
                return Ok(y);
            }
            let z = a.forward(&flat_in)?;
            let r_out = b.forward(&z)?.reshape(y.dims())?;
            let r_out = if r_out.dtype() == orig_dt {
                r_out
            } else {
                r_out.to_dtype(orig_dt)?
            };
            return Ok((y + r_out)?);
        }
        Ok(y)
    }

    /// Computes fused dual-projection SwiGLU `silu(gate(x)) * up(x)`.
    /// When neither weight uses a low-rank rescue adapter and `M <= 8` on GPU, runs single-FWHT
    /// single-pass `BonsaiQ2Weight::forward_pair_silu`.
    pub fn forward_pair_silu(gate: &Self, up: &Self, x: &Tensor) -> Result<Tensor> {
        if gate.rescue_a.is_none() && up.rescue_a.is_none() {
            return Ok(BonsaiQ2Weight::forward_pair_silu(&gate.q2, &up.q2, x)?);
        }
        let g = gate.forward(x)?;
        let u = up.forward(x)?;
        crate::attention::silu_mul(&g, &u)
    }
}

/// Statistics returned by [`compress_sidecar_bf16_to_nvfp8`].
#[derive(Debug, Clone)]
pub struct SidecarCompressStats {
    pub entries_total: usize,
    pub bf16_tensors_compressed: usize,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub bf16_src_bytes: u64,
    pub nvfp8_dst_bytes: u64,
    pub max_rel_err: f32,
}

/// Converts all entries of an existing Bonsai sidecar (`*-sidecar-bf16.safetensors` or already compressed)
/// into `(name, dtype, shape, bytes)` where any float 2D rescue/highway tensors are compressed to `NVFP8`
/// while `.bonsai.blocks` and `.bonsai.sign` are copied verbatim. Returns `(entries, bf16_count, bf16_bytes, nvfp8_bytes, max_rel_err)`.
pub fn export_sidecar_entries_nvfp8(
    src_path: &Path,
) -> Result<(Vec<(String, String, Vec<usize>, Vec<u8>)>, usize, u64, u64, f32)> {
    let sc = BonsaiSidecar::open(src_path)?;
    let mut keys: Vec<String> = sc.entries.keys().cloned().collect();
    keys.sort();

    let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(keys.len() * 2);
    let mut compressed = 0usize;
    let mut bf16_src_bytes = 0u64;
    let mut nvfp8_dst_bytes = 0u64;
    let mut max_rel_err = 0.0f32;

    for name in &keys {
        let e = &sc.entries[name];
        let is_float = matches!(e.dtype, StDtype::BF16 | StDtype::F16 | StDtype::F32);
        if is_float && e.shape.len() == 2 {
            let [rows, cols] = [e.shape[0], e.shape[1]];
            let orig = sc.read_f32_vec(e)?;
            let enc = encode_nvfp8_rows(&orig, cols, None)?;
            let back = decode_nvfp8_rows(&enc.qdata, &enc.rscale, rows, cols)?;
            let err = super::kquant::rel(&back, &orig);
            max_rel_err = max_rel_err.max(err);

            let mut rscale_bytes = Vec::with_capacity(rows * 4);
            for &s in &enc.rscale {
                rscale_bytes.extend_from_slice(&s.to_le_bytes());
            }
            bf16_src_bytes += (e.end - e.begin) as u64;
            nvfp8_dst_bytes += (enc.qdata.len() + rscale_bytes.len()) as u64;
            compressed += 1;

            owned.push((format!("{name}.weight_packed"), "F8_E4M3".into(), vec![rows, cols], enc.qdata));
            owned.push((format!("{name}.weight_scale_2"), "F32".into(), vec![rows], rscale_bytes));
        } else {
            owned.push((
                name.clone(),
                e.dtype.as_str().into(),
                e.shape.clone(),
                sc.map[e.begin..e.end].to_vec(),
            ));
        }
    }
    Ok((owned, compressed, bf16_src_bytes, nvfp8_dst_bytes, max_rel_err))
}

/// Compresses all `BF16` / `F16` / `F32` rescue and boundary highway tensors inside `src_path` (`*-sidecar-bf16.safetensors`)
/// to importance-weighted `NVFP8` (`<name>.weight_packed` `F8_E4M3` + `<name>.weight_scale_2` `F32`), while copying all
/// `Q2_0_G128` ternary `.bonsai.blocks` and `.bonsai.sign` entries bit-for-bit untouched.
pub fn compress_sidecar_bf16_to_nvfp8(src_path: &Path, dst_path: &Path) -> Result<SidecarCompressStats> {
    let src_bytes = fs::metadata(src_path)?.len();
    let (owned, compressed, bf16_src_bytes, nvfp8_dst_bytes, max_rel_err) =
        export_sidecar_entries_nvfp8(src_path)?;

    let raw: Vec<RawStEntry<'_>> = owned
        .iter()
        .map(|(n, dt, sh, b)| RawStEntry {
            name: n.as_str(),
            dtype: dt.as_str(),
            shape: sh.clone(),
            bytes: b.as_slice(),
        })
        .collect();
    let dst_bytes = write_safetensors_raw(dst_path, &raw)?;
    Ok(SidecarCompressStats {
        entries_total: raw.len(),
        bf16_tensors_compressed: compressed,
        src_bytes,
        dst_bytes,
        bf16_src_bytes,
        nvfp8_dst_bytes,
        max_rel_err,
    })
}

/// Raw entry for [`write_safetensors_raw`].
pub struct RawStEntry<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

/// Header descriptor for [`write_safetensors_streaming`].
#[derive(Debug, Clone)]
pub struct StreamingStHeader {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub byte_len: usize,
}

struct CountingWriter<'a, W: Write> {
    inner: &'a mut W,
    written: usize,
}

impl<W: Write> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_st_header_and_open<W: FnMut(&mut BufWriter<File>) -> Result<()>>(
    path: &Path,
    meta_specs: &[(&str, &str, &[usize], usize)],
    mut write_payload: W,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, dtype, shape, byte_len) in meta_specs {
        let next = offset + byte_len;
        if header
            .insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, next],
                }),
            )
            .is_some()
        {
            bail!("duplicate safetensors entry: {name}");
        }
        offset = next;
    }
    let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let pad = (8 - (hbytes.len() % 8)) % 8;

    let tmp = path.with_extension("safetensors.tmp");
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
        w.write_all(&((hbytes.len() + pad) as u64).to_le_bytes())?;
        w.write_all(&hbytes)?;
        if pad > 0 {
            w.write_all(&vec![b' '; pad])?;
        }
        write_payload(&mut w)?;
        w.flush()?;
    }
    if path.exists() {
        let bak = path.with_extension("safetensors.bak");
        let _ = fs::remove_file(&bak);
        fs::rename(path, &bak)?;
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::rename(&bak, path);
            return Err(err.into());
        }
        let _ = fs::remove_file(&bak);
    } else {
        fs::rename(&tmp, path)?;
    }
    Ok(fs::metadata(path)?.len())
}

/// Write raw safetensors atomically (supporting `U8`, `F8_E4M3`, `BF16`, `F16`, `F32`).
pub fn write_safetensors_raw(path: &Path, entries: &[RawStEntry<'_>]) -> Result<u64> {
    let mut ordered: Vec<&RawStEntry<'_>> = entries.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(b.name));
    let specs: Vec<(&str, &str, &[usize], usize)> = ordered
        .iter()
        .map(|e| (e.name, e.dtype, e.shape.as_slice(), e.bytes.len()))
        .collect();
    write_st_header_and_open(path, &specs, |w| {
        for e in &ordered {
            w.write_all(e.bytes)?;
        }
        Ok(())
    })
}

/// Write safetensors atomically while streaming one tensor payload at a time (keeps peak RAM minimal on 8 GB hosts).
pub fn write_safetensors_streaming<F>(
    path: &Path,
    entries: &[StreamingStHeader],
    mut produce: F,
) -> Result<u64>
where
    F: FnMut(&str, &mut dyn Write) -> Result<()>,
{
    let mut ordered: Vec<&StreamingStHeader> = entries.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(&b.name));
    let specs: Vec<(&str, &str, &[usize], usize)> = ordered
        .iter()
        .map(|e| (e.name.as_str(), e.dtype.as_str(), e.shape.as_slice(), e.byte_len))
        .collect();
    write_st_header_and_open(path, &specs, |w| {
        for e in &ordered {
            let mut cw = CountingWriter { inner: w, written: 0 };
            produce(&e.name, &mut cw)?;
            if cw.written != e.byte_len {
                bail!(
                    "safetensors streaming size mismatch for {}: wrote {} bytes, expected {}",
                    e.name,
                    cw.written,
                    e.byte_len
                );
            }
        }
        Ok(())
    })
}

/// Pure-Rust Stage-0 Bonsai encoder output for one matrix `[N, K]`.
pub struct EncodedBonsai {
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    pub blocks: Vec<u8>,
    pub sign: Vec<u8>,
    pub rescue_a_bf16: Vec<u8>,
    pub rescue_b_bf16: Vec<u8>,
}

/// Deterministic seeded Rademacher sign bits `s in {-1, +1}^K` stored LSB-first in `[K / 8]`.
pub fn deterministic_sign_bits(name: &str, k: usize) -> Vec<u8> {
    let mut out = vec![0u8; k / 8];
    let mut chunk_idx = 0u64;
    let mut pos = 0usize;
    while pos < out.len() {
        let mut h = Sha256::new();
        h.update(b"bonsai-hadamard-sign-v1:");
        h.update(name.as_bytes());
        h.update(chunk_idx.to_le_bytes());
        let dig = h.finalize();
        let take = (out.len() - pos).min(32);
        out[pos..pos + take].copy_from_slice(&dig[..take]);
        pos += take;
        chunk_idx += 1;
    }
    out
}

/// Pure-Rust Stage-0 Bonsai encoding: optional importance-weighted rank-`r` residual extraction ->
/// signed Block-128 Hadamard rotation -> exact L2-optimal `Q2_0_G128` encoding.
pub fn encode_matrix_stage0(
    w: &[f32],
    n: usize,
    k: usize,
    name: &str,
    imatrix: Option<&[f32]>,
    rank: usize,
) -> Result<EncodedBonsai> {
    if !k.is_multiple_of(BONSAI_BLOCK_ELEMS) {
        bail!("{name}: K={k} 는 128의 배수여야 Bonsai 양자화가 가능합니다");
    }
    if w.len() != n * k {
        bail!("{name}: 원소 {} != {n}×{k}", w.len());
    }
    let sign = deterministic_sign_bits(name, k);

    let (w_res, a_mat, b_mat) = if rank > 0 {
        let col_scale: Vec<f32> = match imatrix {
            Some(im) if im.len() == k => im.iter().map(|v| (v.max(0.0) + 1e-8).sqrt()).collect(),
            _ => vec![1.0f32; k],
        };
        let (a_mat, b_mat) = low_rank_weighted_approx(w, n, k, &col_scale, rank);
        let mut res = w.to_vec();
        res.par_chunks_exact_mut(k).enumerate().for_each(|(i, row)| {
            for r_idx in 0..rank {
                let bval = b_mat[i * rank + r_idx];
                let arow = &a_mat[r_idx * k..(r_idx + 1) * k];
                for j in 0..k {
                    row[j] -= bval * arow[j];
                }
            }
        });
        (res, a_mat, b_mat)
    } else {
        (w.to_vec(), Vec::new(), Vec::new())
    };

    let mut w_rot = vec![0.0f32; n * k];
    fwht_128_signed_cpu(&w_res, &sign, n, k, &mut w_rot);

    let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
    let mut blocks = vec![0u8; n * row_bytes];
    blocks
        .par_chunks_exact_mut(row_bytes)
        .zip(w_rot.par_chunks_exact(k))
        .for_each(|(dst, src)| {
            encode_q2_0_g128_row_exact(src, k, dst);
        });

    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    };

    Ok(EncodedBonsai {
        n,
        k,
        rank,
        blocks,
        sign,
        rescue_a_bf16: to_bf16_bytes(&a_mat),
        rescue_b_bf16: to_bf16_bytes(&b_mat),
    })
}

fn low_rank_weighted_approx(
    w: &[f32],
    n: usize,
    k: usize,
    col_scale: &[f32],
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut w_scaled = w.to_vec();
    w_scaled.par_chunks_exact_mut(k).for_each(|row| {
        for (wj, &s) in row.iter_mut().zip(col_scale.iter()) {
            *wj *= s;
        }
    });

    let mut a_all = vec![0.0f32; rank * k];
    let mut b_all = vec![0.0f32; n * rank];
    let mut v = vec![0.0f32; k];
    let mut u = vec![0.0f32; n];

    for c in 0..rank {
        for j in 0..k {
            v[j] = (((j * 31 + c * 17) % 11) as f32 - 5.0) * 0.1;
        }
        let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        v.iter_mut().for_each(|x| *x /= vn);

        for _ in 0..12 {
            u.par_iter_mut().enumerate().for_each(|(i, ui)| {
                let row = &w_scaled[i * k..(i + 1) * k];
                *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            });
            let un: f32 = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            u.iter_mut().for_each(|x| *x /= un);

            let partial: Vec<Vec<f32>> = w_scaled
                .par_chunks(k * 64)
                .enumerate()
                .map(|(chunk_i, rows)| {
                    let row0 = chunk_i * 64;
                    let mut acc = vec![0.0f32; k];
                    for (local_i, r) in rows.chunks_exact(k).enumerate() {
                        let weight = u[row0 + local_i];
                        for (aj, &rj) in acc.iter_mut().zip(r.iter()) {
                            *aj += weight * rj;
                        }
                    }
                    acc
                })
                .collect();
            v.fill(0.0);
            for p in partial {
                for (vj, pj) in v.iter_mut().zip(p.iter()) {
                    *vj += *pj;
                }
            }
            let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            v.iter_mut().for_each(|x| *x /= vn);
        }

        u.par_iter_mut().enumerate().for_each(|(i, ui)| {
            let row = &w_scaled[i * k..(i + 1) * k];
            *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        });
        w_scaled.par_chunks_exact_mut(k).enumerate().for_each(|(i, row)| {
            let ui = u[i];
            for j in 0..k {
                row[j] -= ui * v[j];
            }
        });
        let a_dst = &mut a_all[c * k..(c + 1) * k];
        for j in 0..k {
            a_dst[j] = v[j] / col_scale[j].max(1e-8);
        }
        for i in 0..n {
            b_all[i * rank + c] = u[i];
        }
    }
    (a_all, b_all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{det_normal, rel_err};
    use crate::weights::testing::TempDir;
    use candle_core::quantized::encode_nvfp4_rows;

    #[test]
    fn stage0_roundtrip_and_sidecar_mmap_forward() -> Result<()> {
        let (n, k, r) = (64usize, 256usize, 8usize);
        let mut w = det_normal(n * k, 701);
        for i in 0..n {
            w[i * k] += (i as f32 - 32.0) * 0.5;
            w[i * k + 17] -= (i as f32 * 0.3).sin() * 6.0;
        }
        let enc_no_rescue = encode_matrix_stage0(&w, n, k, "blk.4.ffn_gate.weight", None, 0)?;
        let enc_rescue = encode_matrix_stage0(&w, n, k, "blk.4.ffn_gate.weight", None, r)?;

        let dir = TempDir::new("bonsai-sc");
        let path = dir.0.join("test-sidecar-bf16.safetensors");
        let nb = k / BONSAI_BLOCK_ELEMS;
        let hw_d = vec![0u8; 32 * k * 2];
        let hw_u = vec![0u8; k * 32 * 2];
        write_safetensors_raw(
            &path,
            &[
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.blocks",
                    dtype: "U8",
                    shape: vec![n, nb * BONSAI_BLOCK_BYTES],
                    bytes: &enc_rescue.blocks,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.sign",
                    dtype: "U8",
                    shape: vec![k / 8],
                    bytes: &enc_rescue.sign,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_a",
                    dtype: "BF16",
                    shape: vec![r, k],
                    bytes: &enc_rescue.rescue_a_bf16,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_b",
                    dtype: "BF16",
                    shape: vec![n, r],
                    bytes: &enc_rescue.rescue_b_bf16,
                },
                RawStEntry {
                    name: "blk.3.bonsai_highway.down",
                    dtype: "BF16",
                    shape: vec![32, k],
                    bytes: &hw_d,
                },
                RawStEntry {
                    name: "blk.3.bonsai_highway.up",
                    dtype: "BF16",
                    shape: vec![k, 32],
                    bytes: &hw_u,
                },
            ],
        )?;

        let sc = BonsaiSidecar::open(&path)?;
        assert!(sc.has_bonsai("blk.4.ffn_gate.weight"));
        assert_eq!(sc.logical_dims("blk.4.ffn_gate.weight"), Some(vec![n, k]));
        assert_eq!(sc.bonsai_bases_in(Group::blocks(4..5)), vec!["blk.4.ffn_gate.weight"]);
        assert_eq!(
            sc.highway_names_in(Group::blocks(0..4)),
            vec!["blk.3.bonsai_highway.down", "blk.3.bonsai_highway.up"]
        );

        let bw_no = BonsaiWeight::from_host(
            n,
            k,
            enc_no_rescue.blocks,
            enc_no_rescue.sign,
            None,
            None,
            &Device::Cpu,
        )?;
        let bw_yes = sc.load_bonsai("blk.4.ffn_gate.weight", &Device::Cpu)?;
        let x = Tensor::from_vec(det_normal(5 * k, 702), (5, k), &Device::Cpu)?;
        let wt = Tensor::from_vec(w, (n, k), &Device::Cpu)?;
        let exact = x.matmul(&wt.t()?)?;
        let y_no = bw_no.forward(&x)?;
        let y_yes = bw_yes.forward(&x)?;
        let err_no = rel_err(&y_no, &exact)?;
        let err_yes = rel_err(&y_yes, &exact)?;
        assert!(err_yes < err_no * 0.85, "with={err_yes:.4} vs without={err_no:.4}");
        assert!(err_yes < 0.35, "err_yes={err_yes:.4}");

        // Compress BF16 rescue & highways to NVFP8 and verify BonsaiWeight & highways still match.
        let nv_path = dir.0.join("test-sidecar-nvfp8.safetensors");
        let stats = compress_sidecar_bf16_to_nvfp8(&path, &nv_path)?;
        assert_eq!(stats.bf16_tensors_compressed, 4);
        assert!(stats.nvfp8_dst_bytes < stats.bf16_src_bytes * 65 / 100);
        let sc_nv = BonsaiSidecar::open(&nv_path)?;
        let bw_nv = sc_nv.load_bonsai("blk.4.ffn_gate.weight", &Device::Cpu)?;
        let y_nv = bw_nv.forward(&x)?;
        assert!(rel_err(&y_nv, &y_yes)? < 0.02);

        // Also test standalone NVFP4/NVFP8 linear weight loading in BonsaiSidecar.
        let nv_w = det_normal(n * k, 709);
        let enc_fp4 = encode_nvfp4_rows(&nv_w, k, None)?;
        let mut rscale_b = Vec::with_capacity(n * 4);
        for s in &enc_fp4.rscale {
            rscale_b.extend_from_slice(&s.to_le_bytes());
        }
        let fp4_path = dir.0.join("nvfp4.safetensors");
        write_safetensors_raw(
            &fp4_path,
            &[
                RawStEntry {
                    name: "blk.8.ffn_gate.weight.weight_packed",
                    dtype: "U8",
                    shape: vec![n, k / 2],
                    bytes: &enc_fp4.qdata,
                },
                RawStEntry {
                    name: "blk.8.ffn_gate.weight.weight_scale",
                    dtype: "F8_E4M3",
                    shape: vec![n, k / 16],
                    bytes: enc_fp4.bscale.as_deref().unwrap(),
                },
                RawStEntry {
                    name: "blk.8.ffn_gate.weight.weight_scale_2",
                    dtype: "F32",
                    shape: vec![n],
                    bytes: &rscale_b,
                },
            ],
        )?;
        let sc_fp4 = BonsaiSidecar::open(&fp4_path)?;
        assert!(sc_fp4.has_nvfp("blk.8.ffn_gate.weight"));
        assert_eq!(sc_fp4.nvfp_format("blk.8.ffn_gate.weight"), Some(NvfpFormat::Nvfp4));
        let nw = sc_fp4.load_nvfp("blk.8.ffn_gate.weight", &Device::Cpu)?;
        let y_fp4 = nw.forward(&x)?;
        let exact_fp4 = x.matmul(&Tensor::from_vec(nv_w, (n, k), &Device::Cpu)?.t()?)?;
        assert!(rel_err(&y_fp4, &exact_fp4)? < 0.18);
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    #[ignore = "ROCm GPU 가 필요합니다"]
    fn rocm_bonsai_kernel_matches_cpu_scalar_reference() -> Result<()> {
        let device = accel::test_gpu();
        let (m, n, k) = (5usize, 130usize, 512usize);
        let x_vec = det_normal(m * k, 11);
        let w_vec = det_normal(n * k, 22);
        let sign_vec: Vec<u8> = (0..k / 8).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let mut w_rot = vec![0.0f32; n * k];
        fwht_128_signed_cpu(&w_vec, &sign_vec, n, k, &mut w_rot);
        let row_bytes = (k / BONSAI_BLOCK_ELEMS) * BONSAI_BLOCK_BYTES;
        let mut blocks_vec = vec![0u8; n * row_bytes];
        for r in 0..n {
            encode_q2_0_g128_row_exact(&w_rot[r * k..(r + 1) * k], k, &mut blocks_vec[r * row_bytes..(r + 1) * row_bytes]);
        }
        let mut x_rot_cpu = vec![0.0f32; m * k];
        fwht_128_signed_cpu(&x_vec, &sign_vec, m, k, &mut x_rot_cpu);
        let mut want_vec = vec![0.0f32; m * n];
        q2_0_g128_matmul_scalar(&x_rot_cpu, &blocks_vec, m, n, k, &mut want_vec);
        let want = Tensor::from_vec(want_vec, (m, n), &Device::Cpu)?;
        let bw = BonsaiWeight::from_host(n, k, blocks_vec, sign_vec, None, None, &device)?;
        let got = bw.forward(&Tensor::from_vec(x_vec, (m, k), &device)?)?.to_device(&Device::Cpu)?;
        let err = rel_err(&got, &want)?;
        assert!(err < 1e-3, "ROCm bonsai rel_err={err}");
        println!("[DEVICE-CHECK] {} Bonsai Q2_0_G128: CPU 스칼라 대비 상대오차 {err:.2e}", accel::backend_name(&device));
        Ok(())
    }
}
