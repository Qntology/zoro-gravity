//! LoRA 어댑터 사이드카 (`*.lora_a`, `*.lora_b`, `*.lora_scale`) 로더 및 스트리밍 병합 · 런타임 오버레이.
//!
//! - 동결 경계(비전 타워 · `token_embd.weight` · `output.weight` · `output_norm.weight` ·
//!   GDN 순환 감쇠/게이트 파라미터 `ssm_a`/`ssm_dt.bias`/`ssm_conv1d`/`ssm_norm` · 정규화)에는
//!   어댑터 적용을 명시적으로 거부합니다.
//! - 스트리밍 변환(`original.rs`, `prepare.rs`, `pyramid.rs`) 시 F32 청크 단위로 `W + scale * B @ A` 를
//!   직접 가산해 9 GB BF16 사본 없이 단일 패스로 GGUF · 피라미드 · Bonsai · NVFP 를 생성합니다.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;

use super::bonsai::belongs_to_group;
use super::residency::Group;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StDtype {
    BF16,
    F16,
    F32,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    fn size(self) -> usize {
        match self {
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

#[derive(Debug, Clone)]
struct LoraMeta {
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
}

/// 동결 대상 파라미터 여부. 문체 증류 중 비전 · 임베딩/출력 헤드 · 출력 정규화 · GDN 순환 감쇠/게이트 ·
/// 층 정규화 가중치는 절대 변경하지 않습니다.
pub fn is_frozen_target(gguf_name: &str) -> bool {
    gguf_name.starts_with("model.visual.")
        || gguf_name.starts_with("vision_model.")
        || matches!(
            gguf_name,
            "token_embd.weight" | "output.weight" | "output_norm.weight"
        )
        || gguf_name.ends_with(".ssm_a")
        || gguf_name.ends_with(".ssm_dt.bias")
        || gguf_name.ends_with(".ssm_conv1d.weight")
        || gguf_name.ends_with(".ssm_norm.weight")
        || gguf_name.ends_with(".ssm_alpha.weight")
        || gguf_name.ends_with(".ssm_beta.weight")
        || gguf_name.ends_with(".attn_norm.weight")
        || gguf_name.ends_with(".post_attention_norm.weight")
        || gguf_name.ends_with(".attn_q_norm.weight")
        || gguf_name.ends_with(".attn_k_norm.weight")
}

/// Mmap 기반 LoRA 어댑터 오버레이 (`*.lora_a` `[r, K]`, `*.lora_b` `[N, r]`, 선택 `*.lora_scale`).
pub struct LoraOverlay {
    path: PathBuf,
    map: Mmap,
    entries: HashMap<String, StEntry>,
    targets: HashMap<String, LoraMeta>,
    bases: Vec<String>,
}

impl std::fmt::Debug for LoraOverlay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraOverlay")
            .field("path", &self.path)
            .field("targets", &self.bases.len())
            .finish()
    }
}

impl LoraOverlay {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("LoRA 파일을 열 수 없습니다: {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("LoRA mmap 실패: {}", path.display()))?;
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
        let mut base_set = BTreeSet::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dt_str = v["dtype"].as_str().unwrap_or("?");
            let dtype = StDtype::parse(dt_str)
                .ok_or_else(|| anyhow!("{}: 지원하지 않는 LoRA dtype {dt_str} ({name})", path.display()))?;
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
                bail!("{name}: LoRA 데이터 범위 오류");
            }
            if let Some(base) = name
                .strip_suffix(".lora_a")
                .or_else(|| name.strip_suffix(".lora_b"))
                .or_else(|| name.strip_suffix(".lora_scale"))
            {
                if is_frozen_target(base) {
                    bail!("동결 대상 가중치에는 LoRA를 적용할 수 없습니다: {base}");
                }
                base_set.insert(base.to_string());
            } else {
                bail!("{}: 알 수 없는 LoRA 텐서 접미어 {name}", path.display());
            }
            entries.insert(name.clone(), StEntry { dtype, shape, begin, end });
        }

        let mut targets = HashMap::new();
        let mut bases = Vec::with_capacity(base_set.len());
        for base in base_set {
            let a_key = format!("{base}.lora_a");
            let b_key = format!("{base}.lora_b");
            let ea = entries
                .get(&a_key)
                .ok_or_else(|| anyhow!("{a_key} 가 LoRA 파일에 없습니다"))?;
            let eb = entries
                .get(&b_key)
                .ok_or_else(|| anyhow!("{b_key} 가 LoRA 파일에 없습니다"))?;
            if ea.shape.len() != 2 || eb.shape.len() != 2 {
                bail!("{base}: lora_a/lora_b 는 2차원이어야 합니다 ({:?}, {:?})", ea.shape, eb.shape);
            }
            let rank = ea.shape[0];
            let cols = ea.shape[1];
            let rows = eb.shape[0];
            if rank == 0 || cols == 0 || rows == 0 || eb.shape[1] != rank {
                bail!(
                    "{base}: LoRA 모양 불일치 A={:?}, B={:?}",
                    ea.shape,
                    eb.shape
                );
            }
            let s_key = format!("{base}.lora_scale");
            let scale = if let Some(es) = entries.get(&s_key) {
                let vals = decode_entry(&map, es)?;
                if vals.len() != 1 || !vals[0].is_finite() {
                    bail!("{s_key}: 잘못된 스케일 값");
                }
                vals[0]
            } else {
                1.0f32
            };
            targets.insert(base.clone(), LoraMeta { rows, cols, rank, scale });
            bases.push(base);
        }

        Ok(Self {
            path: path.to_path_buf(),
            map,
            entries,
            targets,
            bases,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn base_names(&self) -> &[String] {
        &self.bases
    }

    pub fn has(&self, gguf_name: &str) -> bool {
        self.targets.contains_key(gguf_name)
    }

    /// `(rows, cols, rank)` 반환
    pub fn dims(&self, gguf_name: &str) -> Option<(usize, usize, usize)> {
        self.targets
            .get(gguf_name)
            .map(|m| (m.rows, m.cols, m.rank))
    }

    pub fn targets_in(&self, group: Group) -> Vec<String> {
        self.bases
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    pub fn group_bytes(&self, group: Group, _device: &Device) -> u64 {
        let mut total = 0u64;
        for base in &self.bases {
            if !belongs_to_group(base, group) {
                continue;
            }
            if let Some(m) = self.targets.get(base) {
                let elems = (m.rank * m.cols + m.rows * m.rank) as u64;
                total += elems * 4;
            }
        }
        total
    }

    /// 연속 행 `[start_row, start_row + rows)` 에 `scale * B[start_row..start_row+rows, :] @ A` 를 더합니다.
    pub fn apply_rows_f32(
        &self,
        gguf_name: &str,
        start_row: usize,
        rows: usize,
        cols: usize,
        dst: &mut [f32],
    ) -> Result<bool> {
        let Some(meta) = self.targets.get(gguf_name) else {
            return Ok(false);
        };
        if cols != meta.cols {
            bail!(
                "{gguf_name}: LoRA 열 수 {} != 대상 열 수 {cols}",
                meta.cols
            );
        }
        if start_row.saturating_add(rows) > meta.rows {
            bail!(
                "{gguf_name}: LoRA 행 {start_row}..{} > {}",
                start_row.saturating_add(rows),
                meta.rows
            );
        }
        if dst.len() != rows * cols {
            bail!(
                "{gguf_name}: 출력 버퍼 길이 {} != {}",
                dst.len(),
                rows * cols
            );
        }
        if rows == 0 {
            return Ok(true);
        }
        let a = decode_entry(&self.map, &self.entries[&format!("{gguf_name}.lora_a")])?;
        let eb = &self.entries[&format!("{gguf_name}.lora_b")];
        let b = decode_slice(&self.map, eb, start_row * meta.rank, rows * meta.rank)?;
        let rank = meta.rank;
        let scale = meta.scale;
        if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
            bail!("{gguf_name}: LoRA 가중치에 NaN/Inf 가 포함되어 있습니다");
        }
        if rows >= 128 {
            dst.par_chunks_mut(cols)
                .enumerate()
                .for_each(|(r, out_row)| {
                    let br = &b[r * rank..(r + 1) * rank];
                    for k in 0..rank {
                        let w = scale * br[k];
                        let ak = &a[k * cols..(k + 1) * cols];
                        for (d, &av) in out_row.iter_mut().zip(ak) {
                            *d += w * av;
                        }
                    }
                });
        } else {
            for (r, out_row) in dst.chunks_mut(cols).enumerate() {
                let br = &b[r * rank..(r + 1) * rank];
                for k in 0..rank {
                    let w = scale * br[k];
                    let ak = &a[k * cols..(k + 1) * cols];
                    for (d, &av) in out_row.iter_mut().zip(ak) {
                        *d += w * av;
                    }
                }
            }
        }
        Ok(true)
    }

    /// 임의 행 인덱스 `ids` 에 `scale * B[ids, :] @ A` 를 더합니다.
    pub fn apply_gather_f32(
        &self,
        gguf_name: &str,
        ids: &[u32],
        cols: usize,
        dst: &mut [f32],
    ) -> Result<bool> {
        let Some(meta) = self.targets.get(gguf_name) else {
            return Ok(false);
        };
        if cols != meta.cols {
            bail!(
                "{gguf_name}: LoRA 열 수 {} != 대상 열 수 {cols}",
                meta.cols
            );
        }
        if dst.len() != ids.len() * cols {
            bail!(
                "{gguf_name}: 출력 버퍼 길이 {} != {}",
                dst.len(),
                ids.len() * cols
            );
        }
        if ids.is_empty() {
            return Ok(true);
        }
        let a = decode_entry(&self.map, &self.entries[&format!("{gguf_name}.lora_a")])?;
        let eb = &self.entries[&format!("{gguf_name}.lora_b")];
        let rank = meta.rank;
        let scale = meta.scale;
        for (idx, &row_id) in ids.iter().enumerate() {
            let r = row_id as usize;
            if r >= meta.rows {
                bail!("{gguf_name}: LoRA 행 번호 {r} 이 범위({})를 넘습니다", meta.rows);
            }
            let br = decode_slice(&self.map, eb, r * rank, rank)?;
            let out_row = &mut dst[idx * cols..(idx + 1) * cols];
            for k in 0..rank {
                let w = scale * br[k];
                let ak = &a[k * cols..(k + 1) * cols];
                for (d, &av) in out_row.iter_mut().zip(ak) {
                    *d += w * av;
                }
            }
        }
        Ok(true)
    }

    /// 런타임 추론용 `(lora_a [r, K], lora_b [N, r], scale)` 텐서를 `device` 의 F32 로 적재합니다.
    pub fn load_pair(&self, gguf_name: &str, device: &Device) -> Result<Option<(Tensor, Tensor, f32)>> {
        let Some(meta) = self.targets.get(gguf_name) else {
            return Ok(None);
        };
        let a_vals = decode_entry(&self.map, &self.entries[&format!("{gguf_name}.lora_a")])?;
        let b_vals = decode_entry(&self.map, &self.entries[&format!("{gguf_name}.lora_b")])?;
        if !a_vals.iter().all(|v| v.is_finite()) || !b_vals.iter().all(|v| v.is_finite()) {
            bail!("{gguf_name}: LoRA 가중치에 NaN/Inf 가 포함되어 있습니다");
        }
        let a_t = Tensor::from_vec(a_vals, (meta.rank, meta.cols), &Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_device(device)?;
        let b_t = Tensor::from_vec(b_vals, (meta.rows, meta.rank), &Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_device(device)?;
        Ok(Some((a_t, b_t, meta.scale)))
    }
}

fn decode_entry(map: &Mmap, e: &StEntry) -> Result<Vec<f32>> {
    let raw = &map[e.begin..e.end];
    Ok(match e.dtype {
        StDtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        StDtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        StDtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    })
}

fn decode_slice(map: &Mmap, e: &StEntry, start_elem: usize, elem_count: usize) -> Result<Vec<f32>> {
    let sz = e.dtype.size();
    let byte_start = e.begin + start_elem * sz;
    let byte_end = byte_start + elem_count * sz;
    if byte_end > e.end {
        bail!("LoRA 슬라이스 범위 초과");
    }
    let raw = &map[byte_start..byte_end];
    Ok(match e.dtype {
        StDtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        StDtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        StDtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    })
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::Path;

    pub fn write_lora_st(path: &Path, items: &[(&str, Vec<usize>, Vec<f32>, &str)]) {
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals, dtype) in items {
            let b = data.len();
            match *dtype {
                "BF16" => data.extend(vals.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())),
                "F32" => data.extend(vals.iter().flat_map(|v| v.to_le_bytes())),
                other => panic!("unsupported test dtype {other}"),
            }
            head.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [b, data.len()],
                }),
            );
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(head)).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        std::fs::write(path, out).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::testing::write_lora_st;
    use super::*;
    use crate::weights::testing::TempDir;

    #[test]
    fn lora_applies_rows_and_gather_exactly() -> Result<()> {
        let dir = TempDir::new("lora-exact");
        let path = dir.0.join("adapter.safetensors");
        // N=4, K=6, r=2, scale=0.5
        let a = vec![1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 0.5, 1.5, -1.0, 0.0, 2.0, -0.5];
        let b = vec![1.0, 2.0, -1.0, 0.5, 0.25, -0.5, 2.0, 1.0];
        write_lora_st(
            &path,
            &[
                ("blk.31.ffn_down.weight.lora_a", vec![2, 6], a.clone(), "F32"),
                ("blk.31.ffn_down.weight.lora_b", vec![4, 2], b.clone(), "F32"),
                ("blk.31.ffn_down.weight.lora_scale", vec![1], vec![0.5], "F32"),
            ],
        );
        let lora = LoraOverlay::open(&path)?;
        assert!(lora.has("blk.31.ffn_down.weight"));
        assert_eq!(lora.dims("blk.31.ffn_down.weight"), Some((4, 6, 2)));
        assert_eq!(
            lora.targets_in(Group::blocks(28..32)),
            vec!["blk.31.ffn_down.weight".to_string()]
        );

        let base = vec![0.25f32; 24];
        let mut full = base.clone();
        assert!(lora.apply_rows_f32("blk.31.ffn_down.weight", 0, 4, 6, &mut full)?);
        let mut mid = base[6..18].to_vec();
        assert!(lora.apply_rows_f32("blk.31.ffn_down.weight", 1, 2, 6, &mut mid)?);
        assert_eq!(mid, full[6..18]);

        let mut gathered = vec![0.25f32; 12];
        assert!(lora.apply_gather_f32("blk.31.ffn_down.weight", &[3, 1], 6, &mut gathered)?);
        assert_eq!(&gathered[..6], &full[18..24]);
        assert_eq!(&gathered[6..12], &full[6..12]);

        let (ta, tb, sc) = lora.load_pair("blk.31.ffn_down.weight", &Device::Cpu)?.unwrap();
        assert_eq!(sc, 0.5);
        let merged_t = (Tensor::from_vec(base, (4, 6), &Device::Cpu)? + (tb.matmul(&ta)? * (sc as f64))?)?;
        let got = merged_t.flatten_all()?.to_vec1::<f32>()?;
        for (x, y) in got.iter().zip(&full) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
        Ok(())
    }

    #[test]
    fn lora_rejects_frozen_targets() {
        let dir = TempDir::new("lora-frozen");
        for (idx, bad) in [
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.ssm_a",
            "blk.3.attn_norm.weight",
            "model.visual.patch_embed.proj.weight",
        ]
        .iter()
        .enumerate()
        {
            let p = dir.0.join(format!("bad_{idx}.safetensors"));
            write_lora_st(
                &p,
                &[
                    (&format!("{bad}.lora_a"), vec![2, 4], vec![0.1; 8], "BF16"),
                    (&format!("{bad}.lora_b"), vec![4, 2], vec![0.1; 8], "BF16"),
                ],
            );
            let err = LoraOverlay::open(&p).expect_err("동결 대상은 거부해야 함");
            assert!(err.to_string().contains("동결 대상"), "{bad}: {err}");
        }
    }
}
