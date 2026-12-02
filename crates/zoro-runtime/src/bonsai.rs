//! Ternary Bonsai (`Q2_0_G128` symmetric `{-1, 0, +1}` + lossless `FP16` scale + signed Block-128 Hadamard)
//! and `BF16` Sidecar Restoration (`*-sidecar-bf16.safetensors`).
//!
//! Companion sidecar layout:
//! - `<weight>.bonsai.blocks`: `U8` `[N, (K / 128) * 34]`
//! - `<weight>.bonsai.sign`: `U8` `[K / 8]`
//! - `<weight>.bonsai.rescue_a`: `BF16` `[r, K]` (optional pre-rotation low-rank rescue)
//! - `<weight>.bonsai.rescue_b`: `BF16` `[N, r]` (optional pre-rotation low-rank rescue)
//! - `blk.{i}.bonsai_highway.down`: `BF16` `[bottleneck, d]` (optional boundary highway adapter)
//! - `blk.{i}.bonsai_highway.up`: `BF16` `[d, bottleneck]`

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use zoro_cpu_kernels::bonsai::{
    encode_q2_0_g128_row_exact, fwht_128_signed, q2_0_g128_matmul, BLOCK_BYTES, BLOCK_ELEMS,
};

use super::accel;
use super::residency::{dense_linear, Group};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StDtype {
    U8,
    BF16,
    F16,
    F32,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "U8" => Some(Self::U8),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    fn size(self) -> usize {
        match self {
            Self::U8 => 1,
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

/// Which `Group` owns a tensor name (GGUF base tensor or sidecar highway tensor).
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

/// Mmap'd `*-sidecar-bf16.safetensors` containing `Q2_0_G128` Bonsai weights + `BF16` rescue & highways.
pub struct BonsaiSidecar {
    path: PathBuf,
    map: Mmap,
    entries: HashMap<String, StEntry>,
    /// Logical dims `[N, K]` for each ternarized weight name.
    bonsai_dims: HashMap<String, [usize; 2]>,
    bonsai_bases: Vec<String>,
    highway_names: Vec<String>,
}

impl std::fmt::Debug for BonsaiSidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BonsaiSidecar")
            .field("path", &self.path)
            .field("bonsai_weights", &self.bonsai_bases.len())
            .field("highways", &self.highway_names.len())
            .finish()
    }
}

impl BonsaiSidecar {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Bonsai sidecar 를 열 수 없습니다: {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("Bonsai sidecar mmap 실패: {}", path.display()))?;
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
            let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: data_offsets 없음"))?;
            let b = off.first().and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("{name}: begin 없음"))? as usize;
            let e = off.get(1).and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("{name}: end 없음"))? as usize;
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
        let mut highway_names = Vec::new();

        for name in entries.keys() {
            if let Some(base) = name.strip_suffix(".bonsai.blocks") {
                let eb = &entries[name];
                if eb.dtype != StDtype::U8 || eb.shape.len() != 2 || !eb.shape[1].is_multiple_of(BLOCK_BYTES) {
                    bail!("{name}: blocks 형식/모양이 잘못되었습니다 ({:?}, {:?})", eb.dtype, eb.shape);
                }
                let n = eb.shape[0];
                let k = (eb.shape[1] / BLOCK_BYTES) * BLOCK_ELEMS;
                let sign_key = format!("{base}.bonsai.sign");
                let es = entries
                    .get(&sign_key)
                    .ok_or_else(|| anyhow!("{sign_key} 텐서가 sidecar 에 없습니다"))?;
                if es.dtype != StDtype::U8 || es.shape != [k / 8] {
                    bail!("{sign_key}: 모양 {:?} != [{}]", es.shape, k / 8);
                }
                let ra_key = format!("{base}.bonsai.rescue_a");
                let rb_key = format!("{base}.bonsai.rescue_b");
                match (entries.get(&ra_key), entries.get(&rb_key)) {
                    (Some(ra), Some(rb)) => {
                        if ra.shape.len() != 2 || rb.shape.len() != 2 || ra.shape[0] != rb.shape[1] || ra.shape[1] != k || rb.shape[0] != n {
                            bail!("{base}: rescue 모양 불일치 A={:?}, B={:?}, [N,K]=[{n},{k}]", ra.shape, rb.shape);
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
                highway_names.push(name.clone());
            }
        }
        bonsai_bases.sort();
        highway_names.sort();

        Ok(Self { path: path.to_path_buf(), map, entries, bonsai_dims, bonsai_bases, highway_names })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn has_bonsai(&self, name: &str) -> bool {
        self.bonsai_dims.contains_key(name)
    }

    pub fn logical_dims(&self, name: &str) -> Option<Vec<usize>> {
        self.bonsai_dims.get(name).map(|&[n, k]| vec![n, k])
    }

    pub fn bonsai_bases(&self) -> &[String] {
        &self.bonsai_bases
    }

    pub fn bonsai_bases_in(&self, group: Group) -> Vec<String> {
        self.bonsai_bases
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

    /// `(device_bytes, heap_bytes)` accounted by sidecar entries belonging to `group`.
    pub fn group_bytes(&self, group: Group, device: &Device) -> Result<(u64, u64)> {
        let mut dev_b = 0u64;
        let mut heap_b = 0u64;
        let dense_dt = accel::dense_dtype(device);
        let on_rocm_or_cuda = device.is_rocm() || device.is_cuda();

        for base in &self.bonsai_bases {
            if !belongs_to_group(base, group) {
                continue;
            }
            let blk = &self.entries[&format!("{base}.bonsai.blocks")];
            let sgn = &self.entries[&format!("{base}.bonsai.sign")];
            let bbytes = (blk.end - blk.begin) as u64 + (sgn.end - sgn.begin) as u64;
            dev_b += bbytes;
            if on_rocm_or_cuda {
                heap_b += bbytes;
            }
            for suffix in ["rescue_a", "rescue_b"] {
                if let Some(e) = self.entries.get(&format!("{base}.bonsai.{suffix}")) {
                    let elems: usize = e.shape.iter().product();
                    let rb = (elems * dense_dt.size_in_bytes()) as u64;
                    dev_b += rb;
                    if !device.is_cpu() && !device.is_vulkan() {
                        heap_b += rb;
                    }
                }
            }
        }

        for hname in &self.highway_names {
            if !belongs_to_group(hname, group) {
                continue;
            }
            let e = &self.entries[hname];
            let elems: usize = e.shape.iter().product();
            let hb = (elems * dense_dt.size_in_bytes()) as u64;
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
            StDtype::U8 => Tensor::from_slice(slice, entry.shape.clone(), device)?,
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
        if entry.dtype == StDtype::U8 {
            return Ok(t);
        }
        let t = if t.dtype() != target_dtype { t.to_dtype(target_dtype)? } else { t };
        Ok(if t.device().same_device(device) { t } else { t.to_device(device)? })
    }

    pub fn load_bonsai(&self, base: &str, device: &Device) -> Result<BonsaiWeight> {
        let &[n, k] = self
            .bonsai_dims
            .get(base)
            .ok_or_else(|| anyhow!("{base}: sidecar 에 Bonsai 가중치가 없습니다"))?;
        let eb = &self.entries[&format!("{base}.bonsai.blocks")];
        let es = &self.entries[&format!("{base}.bonsai.sign")];

        let rescue_dt = accel::dense_dtype(device);
        let rescue_a = self
            .entries
            .get(&format!("{base}.bonsai.rescue_a"))
            .map(|e| self.load_tensor_entry(e, rescue_dt, device))
            .transpose()?;
        let rescue_b = self
            .entries
            .get(&format!("{base}.bonsai.rescue_b"))
            .map(|e| self.load_tensor_entry(e, rescue_dt, device))
            .transpose()?;

        #[cfg(feature = "rocm")]
        if device.is_rocm() {
            let blocks = self.load_tensor_entry(eb, DType::U8, device)?;
            let sign = self.load_tensor_entry(es, DType::U8, device)?;
            return Ok(BonsaiWeight {
                n,
                k,
                storage: BonsaiStorage::Rocm { blocks, sign },
                rescue_a,
                rescue_b,
            });
        }

        let blocks = Arc::new(self.map[eb.begin..eb.end].to_vec());
        let sign = Arc::new(self.map[es.begin..es.end].to_vec());
        Ok(BonsaiWeight {
            n,
            k,
            storage: BonsaiStorage::Host { blocks, sign },
            rescue_a,
            rescue_b,
        })
    }

    pub fn load_highway(&self, name: &str, device: &Device) -> Result<Tensor> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow!("{name}: sidecar 에 highway 텐서가 없습니다"))?;
        self.load_tensor_entry(e, accel::dense_dtype(device), device)
    }
}

enum BonsaiStorage {
    Host { blocks: Arc<Vec<u8>>, sign: Arc<Vec<u8>> },
    #[cfg(feature = "rocm")]
    Rocm { blocks: Tensor, sign: Tensor },
}

/// Runtime weight combining `Q2_0_G128` signed-Hadamard ternary blocks with optional pre-rotation `BF16` low-rank rescue.
pub struct BonsaiWeight {
    n: usize,
    k: usize,
    storage: BonsaiStorage,
    rescue_a: Option<Tensor>,
    rescue_b: Option<Tensor>,
}

impl BonsaiWeight {
    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.k)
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
        let dt = accel::dense_dtype(device);
        let cast = |t: Option<Tensor>| -> Result<Option<Tensor>> {
            t.map(|x| Ok(if x.dtype() == dt { x } else { x.to_dtype(dt)? }))
                .transpose()
        };
        let (rescue_a, rescue_b) = (cast(rescue_a)?, cast(rescue_b)?);
        #[cfg(feature = "rocm")]
        if device.is_rocm() {
            let nb = k / BLOCK_ELEMS;
            let blocks_t = Tensor::from_vec(blocks, (n, nb * BLOCK_BYTES), device)?;
            let sign_t = Tensor::from_vec(sign, k / 8, device)?;
            return Ok(Self {
                n,
                k,
                storage: BonsaiStorage::Rocm { blocks: blocks_t, sign: sign_t },
                rescue_a,
                rescue_b,
            });
        }
        let _ = device;
        Ok(Self {
            n,
            k,
            storage: BonsaiStorage::Host {
                blocks: Arc::new(blocks),
                sign: Arc::new(sign),
            },
            rescue_a,
            rescue_b,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut dims = x.dims().to_vec();
        let last = dims.last_mut().ok_or_else(|| anyhow!("스칼라에는 Bonsai 변환을 할 수 없습니다"))?;
        if *last != self.k {
            bail!("Bonsai 입력 열 {} != 가중치 K {}", *last, self.k);
        }
        *last = self.n;
        let orig_dt = x.dtype();
        let flat_in = x.reshape(((), self.k))?;
        let m = flat_in.dim(0)?;
        if m == 0 {
            return Ok(Tensor::zeros(dims, orig_dt, x.device())?);
        }
        let flat_f32 = if flat_in.dtype() == DType::F32 && flat_in.is_contiguous() {
            flat_in.clone()
        } else {
            flat_in.to_dtype(DType::F32)?.contiguous()?
        };

        let mut y = match &self.storage {
            #[cfg(feature = "rocm")]
            BonsaiStorage::Rocm { blocks, sign } => {
                if let Some(gpu_y) = rocm::forward(&flat_f32, blocks, sign, self.n, self.k)? {
                    gpu_y
                } else {
                    let bv = blocks.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
                    let sv = sign.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
                    self.forward_cpu(&flat_f32, &bv, &sv)?
                }
            }
            BonsaiStorage::Host { blocks, sign } => self.forward_cpu(&flat_f32, blocks, sign)?,
        };

        if let (Some(a), Some(b)) = (&self.rescue_a, &self.rescue_b) {
            let z = dense_linear(&flat_in, a)?;
            let r_out = dense_linear(&z, b)?;
            let r_f32 = if r_out.dtype() == DType::F32 {
                r_out
            } else {
                r_out.to_dtype(DType::F32)?
            };
            y = (y + r_f32)?;
        }

        let y = if orig_dt != DType::F32 {
            y.to_dtype(orig_dt)?
        } else {
            y
        };
        Ok(y.reshape(dims)?)
    }

    fn forward_cpu(&self, flat_f32: &Tensor, blocks: &[u8], sign: &[u8]) -> Result<Tensor> {
        let m = flat_f32.dim(0)?;
        let x_cpu = if flat_f32.device().is_cpu() {
            flat_f32.flatten_all()?.to_vec1::<f32>()?
        } else {
            flat_f32.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?
        };
        let mut x_rot = vec![0.0f32; m * self.k];
        fwht_128_signed(&x_cpu, sign, m, self.k, &mut x_rot);
        let mut out = vec![0.0f32; m * self.n];
        q2_0_g128_matmul(&x_rot, blocks, m, self.n, self.k, &mut out);
        Ok(Tensor::from_vec(out, (m, self.n), flat_f32.device())?)
    }
}

/// Raw entry for [`write_safetensors_raw`].
pub struct RawStEntry<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

/// Write raw safetensors atomically (supporting `U8`, `BF16`, `F16`, `F32`).
pub fn write_safetensors_raw(path: &Path, entries: &[RawStEntry<'_>]) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut ordered: Vec<&RawStEntry<'_>> = entries.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(b.name));

    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for e in &ordered {
        let next = offset + e.bytes.len();
        header.insert(
            e.name.to_string(),
            serde_json::json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, next],
            }),
        );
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
        for e in ordered {
            w.write_all(e.bytes)?;
        }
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
    if !k.is_multiple_of(BLOCK_ELEMS) {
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
        // Fast power-iteration top-r SVD on importance-weighted rows of W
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
    fwht_128_signed(&w_res, &sign, n, k, &mut w_rot);

    let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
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

fn low_rank_weighted_approx(w: &[f32], n: usize, k: usize, col_scale: &[f32], rank: usize) -> (Vec<f32>, Vec<f32>) {
    // Extracts `rank` rank-1 components sequentially by power iteration on weighted matrix W_w = W * diag(col_scale).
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
        // Deterministic normalized init for vector v
        for j in 0..k {
            v[j] = (((j * 31 + c * 17) % 11) as f32 - 5.0) * 0.1;
        }
        let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        v.iter_mut().for_each(|x| *x /= vn);

        for _ in 0..12 {
            // u = W_s * v
            u.par_iter_mut().enumerate().for_each(|(i, ui)| {
                let row = &w_scaled[i * k..(i + 1) * k];
                *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            });
            let un: f32 = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            u.iter_mut().for_each(|x| *x /= un);

            // v = W_s^T * u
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

        // sigma = u^T * W_s * v
        u.par_iter_mut().enumerate().for_each(|(i, ui)| {
            let row = &w_scaled[i * k..(i + 1) * k];
            *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        });
        // Deflate W_s -= u (v^T) where u already carries sigma!
        w_scaled.par_chunks_exact_mut(k).enumerate().for_each(|(i, row)| {
            let ui = u[i];
            for j in 0..k {
                row[j] -= ui * v[j];
            }
        });
        // Store unscaled A_c = v / col_scale, B[:, c] = u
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

#[cfg(feature = "rocm")]
mod rocm {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use anyhow::{anyhow, bail, Result};
    use candle_core::rocm_backend::hip_runtime::module::HipModule;
    use candle_core::{DType, Device, Storage, Tensor};
    use zoro_cpu_kernels::bonsai::{encode_q2_0_g128_row_exact, fwht_128_signed, q2_0_g128_matmul_scalar, BLOCK_BYTES, BLOCK_ELEMS};

    use crate::verify;

    const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bonsai.co"));
    const KERNEL_FWHT: &str = "bp_fwht128_signed";
    const KERNEL_MATMUL: &str = "bp_bonsai_q2_0_g128";
    const TOL: f32 = 1e-3;

    fn module() -> Option<&'static HipModule> {
        static M: OnceLock<Option<HipModule>> = OnceLock::new();
        M.get_or_init(|| {
            if IMAGE.is_empty() {
                return None;
            }
            match HipModule::load_data(IMAGE) {
                Ok(m) if m.get_function(KERNEL_FWHT).is_ok() && m.get_function(KERNEL_MATMUL).is_ok() => Some(m),
                Ok(_) => None,
                Err(e) => {
                    eprintln!("{} Bonsai HIP 커널 적재 실패 → CPU 폴백 ({e})", crate::env::tag("BONSAI"));
                    None
                }
            }
        })
        .as_ref()
    }

    fn ptr_bytes(t: &Tensor, elem_bytes: usize) -> Result<*mut c_void> {
        let (st, layout) = t.storage_and_layout();
        match &*st {
            Storage::Rocm(s) => Ok(unsafe { (s.device_ptr() as *mut u8).add(layout.start_offset() * elem_bytes) } as *mut c_void),
            _ => bail!("ROCm 장치의 텐서가 아닙니다"),
        }
    }

    fn launch(module: &HipModule, x_f32: &Tensor, blocks: &Tensor, sign: &Tensor, n: usize, k: usize) -> Result<Tensor> {
        let m = x_f32.dim(0)?;
        let device = x_f32.device();
        let x_rot = Tensor::zeros((m, k), DType::F32, device)?;
        let y = Tensor::zeros((m, n), DType::F32, device)?;

        let mut xp = ptr_bytes(x_f32, 4)?;
        let mut sp = ptr_bytes(sign, 1)?;
        let mut xrp = ptr_bytes(&x_rot, 4)?;
        let (mut mm, mut nn, mut kk) = (m as i32, n as i32, k as i32);

        let a = |p: &mut *mut c_void| p as *mut *mut c_void as *mut c_void;
        let i = |p: &mut i32| p as *mut i32 as *mut c_void;
        let mut fwht_args: [*mut c_void; 5] = [a(&mut xp), a(&mut sp), a(&mut xrp), i(&mut mm), i(&mut kk)];
        let f_fwht = module.get_function(KERNEL_FWHT).map_err(|e| anyhow!("{e}"))?;
        unsafe { HipModule::launch(f_fwht, ((k / 128) as u32, m as u32, 1), (64, 1, 1), 0, &mut fwht_args) }
            .map_err(|e| anyhow!("{e}"))?;

        let mut bp = ptr_bytes(blocks, 1)?;
        let mut yp = ptr_bytes(&y, 4)?;
        let mut mm_args: [*mut c_void; 6] = [a(&mut xrp), a(&mut bp), a(&mut yp), i(&mut mm), i(&mut nn), i(&mut kk)];
        let f_mm = module.get_function(KERNEL_MATMUL).map_err(|e| anyhow!("{e}"))?;
        let gx = n.div_ceil(4) as u32;
        let gy = m.div_ceil(4) as u32;
        unsafe { HipModule::launch(f_mm, (gx, gy, 1), (128, 1, 1), 0, &mut mm_args) }.map_err(|e| anyhow!("{e}"))?;
        Ok(y)
    }

    pub fn probe_error(device: &Device) -> Result<Option<f32>> {
        let Some(mod_hip) = module() else { return Ok(None) };
        let mut worst = 0f32;
        for &(m, n, k, seed) in &[(1usize, 64usize, 256usize, 11u64), (5, 130, 512, 22), (17, 256, 384, 33)] {
            let x_vec = verify::det_normal(m * k, seed);
            let w_vec = verify::det_normal(n * k, seed + 100);
            let sign_vec: Vec<u8> = (0..k / 8).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
            let mut w_rot = vec![0.0f32; n * k];
            fwht_128_signed(&w_vec, &sign_vec, n, k, &mut w_rot);
            let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
            let mut blocks_vec = vec![0u8; n * row_bytes];
            for r in 0..n {
                encode_q2_0_g128_row_exact(&w_rot[r * k..(r + 1) * k], k, &mut blocks_vec[r * row_bytes..(r + 1) * row_bytes]);
            }
            let mut x_rot_cpu = vec![0.0f32; m * k];
            fwht_128_signed(&x_vec, &sign_vec, m, k, &mut x_rot_cpu);
            let mut want_vec = vec![0.0f32; m * n];
            q2_0_g128_matmul_scalar(&x_rot_cpu, &blocks_vec, m, n, k, &mut want_vec);
            let want = Tensor::from_vec(want_vec, (m, n), &Device::Cpu)?;

            let gx = Tensor::from_vec(x_vec, (m, k), device)?;
            let gb = Tensor::from_vec(blocks_vec, (n, row_bytes), device)?;
            let gs = Tensor::from_vec(sign_vec, k / 8, device)?;
            let got = launch(mod_hip, &gx, &gb, &gs, n, k)?.to_device(&Device::Cpu)?;
            worst = worst.max(verify::rel_err(&got, &want)?);
        }
        Ok(Some(worst))
    }

    pub fn forward(x_f32: &Tensor, blocks: &Tensor, sign: &Tensor, n: usize, k: usize) -> Result<Option<Tensor>> {
        let device = x_f32.device();
        if !device.is_rocm() || !k.is_multiple_of(BLOCK_ELEMS) {
            return Ok(None);
        }
        let Some(mod_hip) = module() else { return Ok(None) };
        if !verify::trusted(device, "bonsai_q2_0_g128", TOL, || {
            probe_error(device)?.ok_or_else(|| anyhow!("bonsai.co 이미지가 비었습니다"))
        }) {
            return Ok(None);
        }
        Ok(Some(launch(mod_hip, x_f32, blocks, sign, n, k)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{det_normal, rel_err};
    use crate::weights::testing::TempDir;

    #[test]
    fn stage0_roundtrip_and_sidecar_mmap_forward() -> Result<()> {
        let (n, k, r) = (64usize, 256usize, 8usize);
        let mut w = det_normal(n * k, 701);
        // Inject strong rank-2 structure + outliers to test pre-rotation rescue
        for i in 0..n {
            w[i * k] += (i as f32 - 32.0) * 0.5;
            w[i * k + 17] -= (i as f32 * 0.3).sin() * 6.0;
        }
        let enc_no_rescue = encode_matrix_stage0(&w, n, k, "blk.4.ffn_gate.weight", None, 0)?;
        let enc_rescue = encode_matrix_stage0(&w, n, k, "blk.4.ffn_gate.weight", None, r)?;

        let dir = TempDir::new("bonsai-sc");
        let path = dir.0.join("test-sidecar-bf16.safetensors");
        let nb = k / BLOCK_ELEMS;
        let hw_d = vec![0u8; 32 * k * 2];
        let hw_u = vec![0u8; k * 32 * 2];
        write_safetensors_raw(
            &path,
            &[
                RawStEntry { name: "blk.4.ffn_gate.weight.bonsai.blocks", dtype: "U8", shape: vec![n, nb * BLOCK_BYTES], bytes: &enc_rescue.blocks },
                RawStEntry { name: "blk.4.ffn_gate.weight.bonsai.sign", dtype: "U8", shape: vec![k / 8], bytes: &enc_rescue.sign },
                RawStEntry { name: "blk.4.ffn_gate.weight.bonsai.rescue_a", dtype: "BF16", shape: vec![r, k], bytes: &enc_rescue.rescue_a_bf16 },
                RawStEntry { name: "blk.4.ffn_gate.weight.bonsai.rescue_b", dtype: "BF16", shape: vec![n, r], bytes: &enc_rescue.rescue_b_bf16 },
                RawStEntry { name: "blk.3.bonsai_highway.down", dtype: "BF16", shape: vec![32, k], bytes: &hw_d },
                RawStEntry { name: "blk.3.bonsai_highway.up", dtype: "BF16", shape: vec![k, 32], bytes: &hw_u },
            ],
        )?;

        let sc = BonsaiSidecar::open(&path)?;
        assert!(sc.has_bonsai("blk.4.ffn_gate.weight"));
        assert_eq!(sc.logical_dims("blk.4.ffn_gate.weight"), Some(vec![n, k]));
        assert_eq!(sc.bonsai_bases_in(Group::blocks(4..5)), vec!["blk.4.ffn_gate.weight"]);
        assert_eq!(sc.highway_names_in(Group::blocks(0..4)), vec!["blk.3.bonsai_highway.down", "blk.3.bonsai_highway.up"]);

        let bw_no = BonsaiWeight::from_host(n, k, enc_no_rescue.blocks, enc_no_rescue.sign, None, None, &Device::Cpu)?;
        let bw_yes = sc.load_bonsai("blk.4.ffn_gate.weight", &Device::Cpu)?;
        let x = Tensor::from_vec(det_normal(5 * k, 702), (5, k), &Device::Cpu)?;
        let wt = Tensor::from_vec(w, (n, k), &Device::Cpu)?;
        let exact = x.matmul(&wt.t()?)?;
        let y_no = bw_no.forward(&x)?;
        let y_yes = bw_yes.forward(&x)?;
        let err_no = rel_err(&y_no, &exact)?;
        let err_yes = rel_err(&y_yes, &exact)?;
        assert!(err_yes < err_no * 0.85, "rescue should substantially reduce error: with={err_yes:.4} vs without={err_no:.4}");
        assert!(err_yes < 0.35, "err_yes={err_yes:.4}");

        // Structured low-rank + residual matrix (realistic outlier-heavy linear layer): Stage-0 r=4 rescue cuts error below 0.12
        let u = det_normal(n * 4, 801);
        let v = det_normal(4 * k, 802);
        let mut ws = det_normal(n * k, 803);
        for val in &mut ws {
            *val *= 0.15;
        }
        for i in 0..n {
            for j in 0..k {
                for r_idx in 0..4 {
                    ws[i * k + j] += u[i * 4 + r_idx] * v[r_idx * k + j];
                }
            }
        }
        let enc_s_no = encode_matrix_stage0(&ws, n, k, "blk.5.ffn_down.weight", None, 0)?;
        let enc_s_yes = encode_matrix_stage0(&ws, n, k, "blk.5.ffn_down.weight", None, 4)?;
        let ra = {
            let bf: Vec<bf16> = enc_s_yes.rescue_a_bf16.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect();
            Tensor::from_vec(bf, (4, k), &Device::Cpu)?
        };
        let rb = {
            let bf: Vec<bf16> = enc_s_yes.rescue_b_bf16.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect();
            Tensor::from_vec(bf, (n, 4), &Device::Cpu)?
        };
        let bw_s_no = BonsaiWeight::from_host(n, k, enc_s_no.blocks, enc_s_no.sign, None, None, &Device::Cpu)?;
        let bw_s_yes = BonsaiWeight::from_host(n, k, enc_s_yes.blocks, enc_s_yes.sign, Some(ra), Some(rb), &Device::Cpu)?;
        let exact_s = x.matmul(&Tensor::from_vec(ws, (n, k), &Device::Cpu)?.t()?)?;
        let e_no = rel_err(&bw_s_no.forward(&x)?, &exact_s)?;
        let e_yes = rel_err(&bw_s_yes.forward(&x)?, &exact_s)?;
        assert!(e_yes < 0.12 && e_yes < e_no * 0.5, "structured rescue mismatch: yes={e_yes:.4}, no={e_no:.4}");
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    #[ignore = "ROCm GPU 가 필요합니다"]
    fn rocm_bonsai_kernel_matches_cpu_scalar_reference() -> Result<()> {
        let device = accel::test_gpu();
        let err = rocm::probe_error(&device)?.expect("bonsai.co 커널 이미지");
        assert!(err < 1e-3, "ROCm bonsai rel_err={err}");
        println!("[DEVICE-CHECK] {} Bonsai Q2_0_G128: CPU 스칼라 대비 상대오차 {err:.2e}", accel::backend_name(&device));
        Ok(())
    }
}
