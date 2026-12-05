//! 원본 Hugging Face safetensors(`bf16/`)에서 로컬 스트리밍 변환으로 런타임 GGUF · mmproj · 헤드를 만듭니다.
//!
//! - `logis-center` 의 `lang_gguf` 와 같은 구조: 전체 가중치를 RAM 에 올리지 않고 `memmap2` 로 필요한 텐서·행 묶음만 읽어
//!   GGUF v3 파일에 바로 씁니다 (7.35 GB RAM 에서도 8.5 GB `Zoro-1` 을 ~150 MB 미만의 메모리로 변환).
//! - 정규화 · `A_log`(`ssm_a`) 는 HF 원본 F32 값 그대로 저장합니다 (`zoro/model.rs::prepare` 가 적재 시 변환).
//! - 완료되면 `active.json` 과 `READY.json` 을 원자적으로 써서, 이후 `*_KEEP_SAFETENSORS=0` 으로 `bf16/*.safetensors` 를
//!   지워도 준비 상태가 유지됩니다.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};

use super::gguf_model::load_active;

pub const DIR: &str = "bf16";
pub const RECIPE: &str = "orig-q8/1";
pub const READY_JSON: &str = "READY.json";
pub const KEEP_SAFETENSORS_ENV: &str = "ZOROGRAVITY_KEEP_SAFETENSORS";

const CHUNK_ELEMS: usize = 1 << 22;
const ALIGN: u64 = 32;
const META_BLOCK_SIZE: &str = "zorogravity.block_diffusion.size";
const META_MASK_ID: &str = "zorogravity.block_diffusion.mask_id";

const BUNDLED_ASSETS: &[&str] = &["siglit_head.safetensors", "crop_probe.bin", "symbol_dict.bin"];

static PREPARE_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyManifest {
    pub recipe: String,
    pub model: String,
    pub architecture: String,
    pub gguf_file: String,
    pub gguf_bytes: u64,
    pub mmproj_file: String,
    pub mmproj_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    Zoro,
    GravityOcr,
    GravityOcrKo,
}

impl Arch {
    fn model_name(self) -> &'static str {
        match self {
            Self::Zoro => "zoro",
            Self::GravityOcr => "GravityOCR",
            Self::GravityOcrKo => "GravityOCR-KO",
        }
    }

    fn arch_str(self) -> &'static str {
        self.model_name()
    }

    fn gguf_file(self) -> String {
        format!("{}-q8.gguf", self.model_name())
    }

    fn mmproj_file(self) -> String {
        format!("mmproj-{}-bf16.gguf", self.model_name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    Linear,
    Small,
    Vision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StDtype {
    BF16,
    F16,
    F32,
}

impl StDtype {
    fn size(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

struct StEntry {
    shard: usize,
    dtype: StDtype,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

struct StBundle {
    shards: Vec<memmap2::Mmap>,
    entries: HashMap<String, StEntry>,
    lora: Option<std::sync::Arc<super::lora::LoraOverlay>>,
}

impl StBundle {
    fn open(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.exists() {
            let v: Json = serde_json::from_str(&fs::read_to_string(&index).with_context(|| format!("{} 를 읽을 수 없습니다", index.display()))?)?;
            let map = v["weight_map"]
                .as_object()
                .ok_or_else(|| anyhow!("{}: weight_map 이 없습니다", index.display()))?;
            let mut names: Vec<&str> = map.values().filter_map(|x| x.as_str()).collect();
            names.sort();
            names.dedup();
            if names.is_empty() {
                bail!("{}: weight_map 이 비었습니다", index.display());
            }
            for n in &names {
                if n.contains(['/', '\\']) || n.contains("..") || !n.ends_with(".safetensors") {
                    bail!("{}: 잘못된 샤드 파일명 {n:?}", index.display());
                }
            }
            names.iter().map(|n| dir.join(n)).collect()
        } else {
            let single = dir.join("model.safetensors");
            if !single.is_file() {
                bail!("{} 에 model.safetensors 도 색인도 없습니다", dir.display());
            }
            vec![single]
        };
        let mut shards = Vec::with_capacity(files.len());
        let mut entries = HashMap::new();
        for (k, path) in files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("{} 를 열 수 없습니다", path.display()))?;
            let map = unsafe { memmap2::Mmap::map(&f) }.with_context(|| format!("{} 를 매핑할 수 없습니다", path.display()))?;
            for (name, e) in parse_st_header(&map, k).with_context(|| format!("{} 헤더", path.display()))? {
                if entries.insert(name.clone(), e).is_some() {
                    bail!("중복 텐서: {name}");
                }
            }
            shards.push(map);
        }
        let mut lora = None;
        if let Some(lora_path) = super::env::var("MERGE_LORA").filter(|s| !s.trim().is_empty()) {
            lora = Some(std::sync::Arc::new(super::lora::LoraOverlay::open(Path::new(&lora_path))?));
        }
        Ok(Self { shards, entries, lora })
    }

    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.entries.keys().cloned().collect();
        v.sort();
        v
    }

    fn raw(&self, e: &StEntry) -> &[u8] {
        &self.shards[e.shard][e.begin..e.end]
    }
}

fn parse_st_header(map: &[u8], shard: usize) -> Result<Vec<(String, StEntry)>> {
    if map.len() < 8 {
        bail!("safetensors 파일이 너무 짧습니다");
    }
    let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
    let start = 8usize.checked_add(n).filter(|&s| s <= map.len()).ok_or_else(|| anyhow!("헤더 길이 {n} 오류"))?;
    let head: Json = serde_json::from_slice(&map[8..start])?;
    let obj = head.as_object().ok_or_else(|| anyhow!("헤더가 JSON 객체가 아닙니다"))?;
    let mut out = Vec::with_capacity(obj.len());
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match v["dtype"].as_str() {
            Some("BF16") => StDtype::BF16,
            Some("F16") => StDtype::F16,
            Some("F32") => StDtype::F32,
            other => bail!("{name}: 지원하지 않는 dtype {other:?}"),
        };
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .ok_or_else(|| anyhow!("{name}: shape 없음"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| anyhow!("{name}: shape 가 정수가 아님"))?;
        let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: data_offsets 없음"))?;
        let (b, e) = match (off.first().and_then(|x| x.as_u64()), off.get(1).and_then(|x| x.as_u64())) {
            (Some(b), Some(e)) => (b as usize, e as usize),
            _ => bail!("{name}: data_offsets 오류"),
        };
        let elems: usize = shape.iter().product();
        let (begin, end) = (start + b, start + e);
        if b > e || end > map.len() || e - b != elems * dtype.size() {
            bail!("{name}: 범위 {b}..{e} 가 모양 {shape:?} · 파일 크기와 다릅니다");
        }
        out.push((name.clone(), StEntry { shard, dtype, shape, begin, end }));
    }
    Ok(out)
}

fn arch_of(name: &str, config: &Json) -> Result<Arch> {
    match config["model_type"].as_str() {
        Some("qwen3_5") | Some("qwen3_5_text") => Ok(Arch::Zoro),
        Some("glm_ocr") => Ok(if name == "GravityOCR" { Arch::GravityOcr } else { Arch::GravityOcrKo }),
        other => bail!("지원하지 않는 model_type: {other:?}"),
    }
}

fn map_name(arch: Arch, hf: &str) -> Result<(String, Keep)> {
    if hf.starts_with("model.visual.") {
        return Ok((hf.to_string(), Keep::Vision));
    }
    let top = match hf {
        "model.language_model.embed_tokens.weight" => Some(("token_embd.weight", Keep::Linear)),
        "model.language_model.norm.weight" => Some(("output_norm.weight", Keep::Small)),
        "model.embed_tokens.weight" if arch == Arch::Zoro => Some(("token_embd.weight", Keep::Linear)),
        "model.norm.weight" if arch == Arch::Zoro => Some(("output_norm.weight", Keep::Small)),
        "lm_head.weight" => Some(("output.weight", Keep::Linear)),
        _ => None,
    };
    if let Some((n, k)) = top {
        return Ok((n.to_string(), k));
    }
    if let Some(rest) = hf
        .strip_prefix("model.language_model.layers.")
        .or_else(|| (arch == Arch::Zoro).then(|| hf.strip_prefix("model.layers.")).flatten())
    {
        let (idx, suffix) = rest.split_once('.').ok_or_else(|| anyhow!("레이어 번호 파싱 실패: {hf}"))?;
        let mapped = match arch {
            Arch::Zoro => zoro_layer(suffix),
            Arch::GravityOcr | Arch::GravityOcrKo => gocr_layer(suffix),
        };
        let (n, k) = mapped.ok_or_else(|| anyhow!("매핑되지 않은 텐서: {hf}"))?;
        return Ok((format!("blk.{idx}.{n}"), k));
    }
    bail!("매핑되지 않은 텐서: {hf}")
}

fn zoro_layer(s: &str) -> Option<(&'static str, Keep)> {
    use Keep::*;
    Some(match s {
        "input_layernorm.weight" => ("attn_norm.weight", Small),
        "post_attention_layernorm.weight" => ("post_attention_norm.weight", Small),
        "linear_attn.in_proj_qkv.weight" => ("attn_qkv.weight", Linear),
        "linear_attn.in_proj_z.weight" => ("attn_gate.weight", Linear),
        "linear_attn.in_proj_b.weight" => ("ssm_beta.weight", Small),
        "linear_attn.in_proj_a.weight" => ("ssm_alpha.weight", Small),
        "linear_attn.out_proj.weight" => ("ssm_out.weight", Linear),
        "linear_attn.conv1d.weight" => ("ssm_conv1d.weight", Small),
        "linear_attn.dt_bias" => ("ssm_dt.bias", Small),
        "linear_attn.A_log" => ("ssm_a", Small),
        "linear_attn.norm.weight" => ("ssm_norm.weight", Small),
        "self_attn.q_proj.weight" => ("attn_q.weight", Linear),
        "self_attn.k_proj.weight" => ("attn_k.weight", Linear),
        "self_attn.v_proj.weight" => ("attn_v.weight", Linear),
        "self_attn.o_proj.weight" => ("attn_output.weight", Linear),
        "self_attn.q_norm.weight" => ("attn_q_norm.weight", Small),
        "self_attn.k_norm.weight" => ("attn_k_norm.weight", Small),
        "mlp.gate_proj.weight" => ("ffn_gate.weight", Linear),
        "mlp.up_proj.weight" => ("ffn_up.weight", Linear),
        "mlp.down_proj.weight" => ("ffn_down.weight", Linear),
        _ => return None,
    })
}

fn gocr_layer(s: &str) -> Option<(&'static str, Keep)> {
    use Keep::*;
    Some(match s {
        "input_layernorm.weight" => ("attn_norm.weight", Small),
        "self_attn.q_proj.weight" => ("attn_q.weight", Linear),
        "self_attn.k_proj.weight" => ("attn_k.weight", Linear),
        "self_attn.v_proj.weight" => ("attn_v.weight", Linear),
        "self_attn.o_proj.weight" => ("attn_output.weight", Linear),
        "post_self_attn_layernorm.weight" => ("post_attn_norm.weight", Small),
        "post_attention_layernorm.weight" => ("ffn_norm.weight", Small),
        "mlp.gate_up_proj.weight" => ("ffn_gate_up.weight", Linear),
        "mlp.down_proj.weight" => ("ffn_down.weight", Linear),
        "post_mlp_layernorm.weight" => ("post_ffn_norm.weight", Small),
        _ => return None,
    })
}

fn cfg_u32(obj: &Json, key: &str) -> Result<u32> {
    obj[key].as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("config 에 {key} 가 없습니다"))
}

fn cfg_f32(obj: &Json, key: &str) -> Result<f32> {
    obj[key].as_f64().map(|v| v as f32).ok_or_else(|| anyhow!("config 에 {key} 가 없습니다"))
}

fn i32_array(v: &Json) -> candle_core::quantized::gguf_file::Value {
    let items = v
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|x| candle_core::quantized::gguf_file::Value::I32(x as i32)).collect())
        .unwrap_or_default();
    candle_core::quantized::gguf_file::Value::Array(items)
}

fn main_metadata(
    arch: Arch,
    config: &Json,
    bf16_dir: &Path,
    has_vision: bool,
    quant_label: &str,
) -> Result<Vec<(String, candle_core::quantized::gguf_file::Value)>> {
    use candle_core::quantized::gguf_file::Value as V;
    let t = if config["text_config"].is_object() { &config["text_config"] } else { config };
    let rp = &t["rope_parameters"];
    let name = arch.arch_str();
    let source = config["architectures"][0].as_str().unwrap_or("unknown");
    let mut m: Vec<(String, V)> = Vec::new();
    m.push(("general.architecture".into(), V::String(name.into())));
    m.push(("general.name".into(), V::String(format!("zorogravity-{}-{}", name.to_ascii_lowercase(), quant_label.to_ascii_lowercase()))));
    m.push(("general.alignment".into(), V::U32(ALIGN as u32)));
    m.push((format!("{name}.block_count"), V::U32(cfg_u32(t, "num_hidden_layers")?)));
    m.push((format!("{name}.embedding_length"), V::U32(cfg_u32(t, "hidden_size")?)));
    m.push((format!("{name}.feed_forward_length"), V::U32(cfg_u32(t, "intermediate_size")?)));
    m.push((format!("{name}.context_length"), V::U32(cfg_u32(t, "max_position_embeddings")?)));
    m.push((format!("{name}.vocab_size"), V::U32(cfg_u32(t, "vocab_size")?)));
    m.push((format!("{name}.attention.head_count"), V::U32(cfg_u32(t, "num_attention_heads")?)));
    m.push((format!("{name}.attention.head_count_kv"), V::U32(cfg_u32(t, "num_key_value_heads")?)));
    let head_dim = cfg_u32(t, "head_dim")?;
    m.push((format!("{name}.attention.key_length"), V::U32(head_dim)));
    m.push((format!("{name}.attention.layer_norm_rms_epsilon"), V::F32(cfg_f32(t, "rms_norm_eps")?)));
    let partial = rp["partial_rotary_factor"].as_f64().unwrap_or(1.0);
    m.push((format!("{name}.rope.dimension_count"), V::U32((head_dim as f64 * partial).round() as u32)));
    m.push((format!("{name}.rope.freq_base"), V::F32(cfg_f32(rp, "rope_theta")?)));
    m.push((format!("{name}.rope.dimension_sections"), i32_array(&rp["mrope_section"])));
    if arch == Arch::Zoro {
        m.push((format!("{name}.full_attention_interval"), V::U32(cfg_u32(t, "full_attention_interval")?)));
        m.push((format!("{name}.ssm.conv_kernel"), V::U32(cfg_u32(t, "linear_conv_kernel_dim")?)));
        m.push((format!("{name}.ssm.state_size"), V::U32(cfg_u32(t, "linear_key_head_dim")?)));
        m.push((format!("{name}.ssm.group_count"), V::U32(cfg_u32(t, "linear_num_key_heads")?)));
        m.push((format!("{name}.ssm.time_step_rank"), V::U32(cfg_u32(t, "linear_num_value_heads")?)));
        let inner = cfg_u32(t, "linear_value_head_dim")? * cfg_u32(t, "linear_num_value_heads")?;
        m.push((format!("{name}.ssm.inner_size"), V::U32(inner)));
    }
    m.push(("zorogravity.quant".into(), V::String(quant_label.into())));
    if has_vision {
        m.push(("zorogravity.mmproj".into(), V::String(arch.mmproj_file())));
    }
    m.push(("zorogravity.source_architecture".into(), V::String(source.into())));
    m.push(("zorogravity.source_config_json".into(), V::String(serde_json::to_string(config)?)));
    let bd = bf16_dir.join("block_diffusion.json");
    if bd.exists() {
        let j: Json = serde_json::from_str(&fs::read_to_string(&bd).with_context(|| format!("{} 를 읽을 수 없습니다", bd.display()))?)?;
        m.push((META_BLOCK_SIZE.into(), V::U32(cfg_u32(&j, "bd_size")?)));
        m.push((META_MASK_ID.into(), V::U32(cfg_u32(&j, "mask_id")?)));
    }
    Ok(m)
}

fn mmproj_metadata(arch: Arch, config: &Json, reshaped: Vec<String>) -> Result<Vec<(String, candle_core::quantized::gguf_file::Value)>> {
    use candle_core::quantized::gguf_file::Value as V;
    let name = arch.arch_str();
    let v = &config["vision_config"];
    let depth = cfg_u32(v, "depth").or_else(|_| cfg_u32(v, "num_hidden_layers"))?;
    let heads = cfg_u32(v, "num_heads").or_else(|_| cfg_u32(v, "num_attention_heads"))?;
    let mut m: Vec<(String, V)> = vec![
        ("general.architecture".into(), V::String(name.into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.name".into(), V::String(format!("zorogravity-{}-mmproj-bf16", name.to_ascii_lowercase()))),
        ("general.alignment".into(), V::U32(ALIGN as u32)),
        (format!("{name}.vision.block_count"), V::U32(depth)),
        (format!("{name}.vision.embedding_length"), V::U32(cfg_u32(v, "hidden_size")?)),
        (format!("{name}.vision.feed_forward_length"), V::U32(cfg_u32(v, "intermediate_size")?)),
        (format!("{name}.vision.attention.head_count"), V::U32(heads)),
    ];
    for (key, field) in [
        ("patch_size", "patch_size"),
        ("spatial_merge_size", "spatial_merge_size"),
        ("temporal_patch_size", "temporal_patch_size"),
        ("projection_dim", "out_hidden_size"),
    ] {
        if let Ok(value) = cfg_u32(v, field) {
            m.push((format!("{name}.vision.{key}"), V::U32(value)));
        }
    }
    m.push(("zorogravity.vision_dtype".into(), V::String("bf16".into())));
    m.push(("zorogravity.source_architecture".into(), V::String(config["architectures"][0].as_str().unwrap_or("unknown").into())));
    m.push(("zorogravity.source_config_json".into(), V::String(serde_json::to_string(config)?)));
    if !reshaped.is_empty() {
        m.push(("zorogravity.reshaped_tensors".into(), V::Array(reshaped.into_iter().map(V::String).collect())));
    }
    Ok(m)
}

struct PlannedTensor {
    gguf_name: String,
    src_name: String,
    dims: Vec<usize>,
    dtype: GgmlDType,
}

impl PlannedTensor {
    fn bytes(&self) -> u64 {
        let n: usize = self.dims.iter().product();
        (n / self.dtype.block_size() * self.dtype.type_size()) as u64
    }
}

struct Counting<W: Write> {
    inner: W,
    at: u64,
}

impl<W: Write> Write for Counting<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.at += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_str(w: &mut impl Write, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn value_type(v: &candle_core::quantized::gguf_file::Value) -> u32 {
    use candle_core::quantized::gguf_file::Value;
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn write_value(w: &mut impl Write, v: &candle_core::quantized::gguf_file::Value) -> Result<()> {
    use candle_core::quantized::gguf_file::Value;
    match v {
        Value::U8(x) => w.write_all(&[*x])?,
        Value::I8(x) => w.write_all(&x.to_le_bytes())?,
        Value::U16(x) => w.write_all(&x.to_le_bytes())?,
        Value::I16(x) => w.write_all(&x.to_le_bytes())?,
        Value::U32(x) => w.write_all(&x.to_le_bytes())?,
        Value::I32(x) => w.write_all(&x.to_le_bytes())?,
        Value::U64(x) => w.write_all(&x.to_le_bytes())?,
        Value::I64(x) => w.write_all(&x.to_le_bytes())?,
        Value::F32(x) => w.write_all(&x.to_le_bytes())?,
        Value::F64(x) => w.write_all(&x.to_le_bytes())?,
        Value::Bool(x) => w.write_all(&[*x as u8])?,
        Value::String(s) => write_str(w, s)?,
        Value::Array(items) => {
            let t = items.first().map(value_type).unwrap_or(4);
            if items.iter().any(|i| value_type(i) != t) {
                bail!("GGUF 배열 원소 형식이 섞여 있습니다");
            }
            w.write_all(&t.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for i in items {
                write_value(w, i)?;
            }
        }
    }
    Ok(())
}

fn ggml_type_id(dtype: GgmlDType) -> Result<u32> {
    Ok(match dtype {
        GgmlDType::F32 => 0,
        GgmlDType::F16 => 1,
        GgmlDType::Q8_0 => 8,
        GgmlDType::Q4K => 12,
        GgmlDType::Q5K => 13,
        GgmlDType::Q6K => 14,
        GgmlDType::BF16 => 30,
        other => bail!("지원하지 않는 GGUF 형식: {other:?}"),
    })
}

fn pad(w: &mut Counting<impl Write>) -> Result<()> {
    let n = (ALIGN - w.at % ALIGN) % ALIGN;
    if n > 0 {
        w.write_all(&vec![0u8; n as usize])?;
    }
    Ok(())
}

fn replace_file_atomically(tmp: &Path, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    match fs::rename(tmp, path) {
        Ok(()) => Ok(()),
        Err(_) if path.exists() => {
            let bak = path.with_extension("tmp.bak");
            let _ = fs::remove_file(&bak);
            fs::rename(path, &bak).with_context(|| format!("{} 를 바꿀 수 없습니다 (사용 중일 수 있습니다)", path.display()))?;
            match fs::rename(tmp, path) {
                Ok(()) => {
                    let _ = fs::remove_file(&bak);
                    Ok(())
                }
                Err(e) => {
                    let _ = fs::rename(&bak, path);
                    Err(e).with_context(|| format!("{} 교체 실패", path.display()))
                }
            }
        }
        Err(e) => Err(e).with_context(|| format!("{} 로 옮기지 못했습니다", path.display())),
    }
}

fn copy_atomically(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_file_name(format!("{}.tmp", dst.file_name().and_then(|s| s.to_str()).unwrap_or("file")));
    fs::copy(src, &tmp).with_context(|| format!("복사 실패: {} -> {}", src.display(), tmp.display()))?;
    replace_file_atomically(&tmp, dst)
}

fn decode_to_f32(dtype: StDtype, raw: &[u8]) -> Vec<f32> {
    match dtype {
        StDtype::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        StDtype::F16 => raw.chunks_exact(2).map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()).collect(),
        StDtype::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
    }
}

struct TensorAudit {
    dtype: GgmlDType,
    bytes: u64,
    rel_err: Option<f32>,
    all_finite: bool,
}

fn quantize_rows(
    rows_f32: Vec<f32>,
    rows: usize,
    cols: usize,
    dtype: GgmlDType,
    weights: Option<&[f32]>,
) -> Result<Vec<u8>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    let threads = rayon::current_num_threads().clamp(1, 8);
    let rows_per_band = rows.div_ceil(threads).max(1);
    let bands: Vec<&[f32]> = rows_f32.chunks(rows_per_band * cols).collect();
    let encoded: Vec<Result<Vec<u8>>> = bands
        .into_par_iter()
        .map(|slice| {
            let n = slice.len() / cols;
            if dtype == GgmlDType::Q8_0 && weights.is_none() {
                let t = Tensor::from_slice(slice, (n, cols), &Device::Cpu)?;
                let q = QTensor::quantize(&t, GgmlDType::Q8_0)?;
                Ok(q.data()?.into_owned())
            } else {
                crate::kquant::encode(slice, cols, dtype, weights)
            }
        })
        .collect();
    let mut out = Vec::with_capacity(rows * (cols / dtype.block_size()) * dtype.type_size());
    for part in encoded {
        out.extend_from_slice(&part?);
    }
    Ok(out)
}

fn stream_tensor_into(
    st: &StBundle,
    pt: &PlannedTensor,
    w: &mut Counting<BufWriter<File>>,
    importance: Option<&[f32]>,
    audit_precision: bool,
) -> Result<(u64, TensorAudit)> {
    let e = st.entries.get(&pt.src_name).ok_or_else(|| anyhow!("원본 텐서 없음: {}", pt.src_name))?;
    let raw = st.raw(e);
    let total_elems: usize = pt.dims.iter().product();
    let start_at = w.at;
    let mut rel_err = None;
    let mut all_finite = true;
    match pt.dtype {
        GgmlDType::BF16 => {
            if e.dtype == StDtype::BF16 {
                w.write_all(raw)?;
            } else {
                let elem_bytes = e.dtype.size();
                for chunk in raw.chunks(CHUNK_ELEMS * elem_bytes) {
                    let f = decode_to_f32(e.dtype, chunk);
                    let mut bytes = Vec::with_capacity(f.len() * 2);
                    for v in f {
                        bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                    w.write_all(&bytes)?;
                }
            }
        }
        GgmlDType::F32 => {
            if e.dtype == StDtype::F32 {
                w.write_all(raw)?;
            } else {
                let elem_bytes = e.dtype.size();
                for chunk in raw.chunks(CHUNK_ELEMS * elem_bytes) {
                    let f = decode_to_f32(e.dtype, chunk);
                    let mut bytes = Vec::with_capacity(f.len() * 4);
                    for v in f {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    w.write_all(&bytes)?;
                }
            }
        }
        GgmlDType::Q8_0 | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => {
            let cols = *pt.dims.last().unwrap_or(&1);
            let bs = pt.dtype.block_size();
            if cols == 0 || !cols.is_multiple_of(bs) || !total_elems.is_multiple_of(cols) {
                bail!("{}: {:?} 열 수 {cols} 오류 ({:?})", pt.gguf_name, pt.dtype, pt.dims);
            }
            let rows = total_elems / cols;
            let row_src_bytes = cols * e.dtype.size();
            let row_q_bytes = (cols / bs) * pt.dtype.type_size();
            let col_w = importance.filter(|imp| imp.len() == cols);
            let sample_rows: Vec<usize> = if audit_precision && rows > 0 {
                let mut ids: Vec<usize> = (0..8).map(|k| k * (rows - 1) / 7).collect();
                ids.dedup();
                ids
            } else {
                Vec::new()
            };
            let mut orig_sample = Vec::with_capacity(sample_rows.len() * cols);
            let mut q_sample = Vec::with_capacity(sample_rows.len() * row_q_bytes);
            let mut sample_cursor = 0usize;

            let chunk_rows = (CHUNK_ELEMS / cols).max(1);
            let mut r0 = 0usize;
            while r0 < rows {
                let n = chunk_rows.min(rows - r0);
                let slice = &raw[r0 * row_src_bytes..(r0 + n) * row_src_bytes];
                let mut f = decode_to_f32(e.dtype, slice);
                if let Some(lora) = &st.lora {
                    lora.apply_rows_f32(&pt.gguf_name, r0, n, cols, &mut f)?;
                }
                if audit_precision && f.iter().any(|v| !v.is_finite()) {
                    all_finite = false;
                }
                let need_samples = sample_cursor < sample_rows.len() && sample_rows[sample_cursor] < r0 + n;
                let mut chunk_samples: Vec<(usize, Vec<f32>)> = Vec::new();
                if need_samples {
                    while sample_cursor < sample_rows.len() && sample_rows[sample_cursor] < r0 + n {
                        let local_r = sample_rows[sample_cursor] - r0;
                        chunk_samples.push((local_r, f[local_r * cols..(local_r + 1) * cols].to_vec()));
                        sample_cursor += 1;
                    }
                }
                let qbytes = quantize_rows(f, n, cols, pt.dtype, col_w)?;
                if !chunk_samples.is_empty() {
                    for (local_r, orig_row) in chunk_samples {
                        orig_sample.extend_from_slice(&orig_row);
                        q_sample.extend_from_slice(&qbytes[local_r * row_q_bytes..(local_r + 1) * row_q_bytes]);
                    }
                }
                w.write_all(&qbytes)?;
                r0 += n;
            }
            if !sample_rows.is_empty() {
                let deq = crate::kquant::decode(pt.dtype, &q_sample, sample_rows.len(), cols)?;
                if deq.iter().any(|v| !v.is_finite()) {
                    all_finite = false;
                }
                let r = crate::kquant::rel(&deq, &orig_sample);
                if !r.is_finite() {
                    all_finite = false;
                }
                rel_err = Some(r);
            }
        }
        other => bail!("{}: 지원하지 않는 출력 형식 {other:?}", pt.gguf_name),
    }
    let wrote = w.at - start_at;
    if wrote != pt.bytes() {
        bail!("{}: 기록 {} 바이트 != 예상 {} 바이트", pt.gguf_name, wrote, pt.bytes());
    }
    pad(w)?;
    Ok((wrote, TensorAudit { dtype: pt.dtype, bytes: wrote, rel_err, all_finite }))
}

fn write_streaming_gguf(
    st: &StBundle,
    path: &Path,
    meta: &[(String, candle_core::quantized::gguf_file::Value)],
    tensors: &[PlannedTensor],
    imatrix: Option<&super::pyramid::Imatrix>,
    audit_precision: bool,
    done_acc: &mut u64,
    total_all: u64,
    progress: &mut dyn FnMut(u64, u64, &str),
) -> Result<(u64, Vec<TensorAudit>)> {
    let tmp = path.with_extension("gguf.part");
    let result = (|| -> Result<(u64, Vec<TensorAudit>)> {
        let file = File::create(&tmp).with_context(|| format!("{} 를 만들 수 없습니다", tmp.display()))?;
        let mut w = Counting { inner: BufWriter::with_capacity(8 << 20, file), at: 0 };
        w.write_all(b"GGUF")?;
        w.write_all(&3u32.to_le_bytes())?;
        w.write_all(&(tensors.len() as u64).to_le_bytes())?;
        w.write_all(&(meta.len() as u64).to_le_bytes())?;
        for (k, v) in meta {
            write_str(&mut w, k)?;
            w.write_all(&value_type(v).to_le_bytes())?;
            write_value(&mut w, v)?;
        }
        let mut offset = 0u64;
        for t in tensors {
            write_str(&mut w, &t.gguf_name)?;
            w.write_all(&(t.dims.len() as u32).to_le_bytes())?;
            for d in t.dims.iter().rev() {
                w.write_all(&(*d as u64).to_le_bytes())?;
            }
            w.write_all(&ggml_type_id(t.dtype)?.to_le_bytes())?;
            w.write_all(&offset.to_le_bytes())?;
            offset = (offset + t.bytes()).div_ceil(ALIGN) * ALIGN;
        }
        pad(&mut w)?;
        let mut audits = Vec::with_capacity(tensors.len());
        for t in tensors {
            let imp = imatrix.and_then(|m| m.get(&t.gguf_name)).map(Vec::as_slice);
            let (wrote, audit) = stream_tensor_into(st, t, &mut w, imp, audit_precision)?;
            audits.push(audit);
            *done_acc += wrote;
            progress(*done_acc, total_all, &t.gguf_name);
        }
        w.flush()?;
        let total_file_bytes = w.at;
        let inner = w.inner.into_inner().map_err(|e| anyhow!("{e}"))?;
        inner.sync_all()?;
        Ok((total_file_bytes, audits))
    })();
    match result {
        Ok(res) => {
            replace_file_atomically(&tmp, path)?;
            Ok(res)
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// `bf16/decision_head.pt` 를 `jev_head.safetensors` (F32) 로 변환합니다.
pub fn convert_jev_head(pt: &Path, out: &Path) -> Result<()> {
    let reader = candle_core::pickle::PthTensors::new(pt, Some("head"))
        .with_context(|| format!("torch 파일을 읽을 수 없습니다: {}", pt.display()))?;
    let mut names: Vec<&String> = reader.tensor_infos().keys().collect();
    names.sort();
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for name in names {
        let t = reader.get(name)?.ok_or_else(|| anyhow!("텐서를 읽을 수 없습니다: {name}"))?;
        tensors.insert(name.clone(), t.to_dtype(DType::F32)?);
    }
    let tmp = out.with_extension("safetensors.tmp");
    candle_core::safetensors::save(&tensors, &tmp)?;
    replace_file_atomically(&tmp, out)
}

static BUNDLED_ASSETS_DIR: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// 앱 · 런타임 초기화 시 `assets/GravityOCR-KO` 폴더를 명시적으로 지정합니다.
pub fn set_bundled_assets_dir(dir: PathBuf) {
    *BUNDLED_ASSETS_DIR.write().unwrap_or_else(|e| e.into_inner()) = Some(dir);
}

fn bundled_assets_dir() -> Option<PathBuf> {
    if let Some(dir) = BUNDLED_ASSETS_DIR.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        if dir.is_dir() {
            return Some(dir.clone());
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("assets").join("GravityOCR-KO"));
            candidates.push(dir.join("resources").join("assets").join("GravityOCR-KO"));
            for anc in dir.ancestors().take(5) {
                candidates.push(anc.join("assets").join("GravityOCR-KO"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(5) {
            candidates.push(anc.join("assets").join("GravityOCR-KO"));
        }
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().take(5) {
        candidates.push(anc.join("assets").join("GravityOCR-KO"));
    }
    candidates.push(PathBuf::from("assets").join("GravityOCR-KO"));
    candidates.into_iter().find(|p| p.is_dir())
}

/// 저장소/앱 번들에 포함된 `assets/GravityOCR-KO/<file>` 경로를 찾습니다.
pub fn find_bundled_asset(file: &str) -> Option<PathBuf> {
    bundled_assets_dir().map(|d| d.join(file)).filter(|p| p.is_file())
}

fn install_bundled_assets(model_dir: &Path) -> Result<()> {
    let Some(src_dir) = bundled_assets_dir() else { return Ok(()) };
    for name in BUNDLED_ASSETS {
        let src = src_dir.join(name);
        let dst = model_dir.join(name);
        if src.is_file() && !dst.is_file() {
            copy_atomically(&src, &dst)?;
        }
    }
    Ok(())
}

/// `bf16/` 원본 유무
pub fn has_originals(model_dir: &Path) -> bool {
    let b = model_dir.join(DIR);
    b.join("config.json").is_file()
        && (b.join("model.safetensors").is_file() || b.join("model.safetensors.index.json").is_file())
}

/// 런타임 GGUF 변환이 끝났는지 (`READY.json` + 실제 파일 크기 + active.json 검사).
/// `*_KEEP_SAFETENSORS=0` 으로 원본 safetensors 를 지워도 true 를 유지합니다.
pub fn is_ready(model_dir: &Path, name: &str) -> bool {
    let raw = match fs::read_to_string(model_dir.join(READY_JSON)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let Ok(m) = serde_json::from_str::<ReadyManifest>(&raw) else { return false };
    let canon = if name == "gocr" { "GravityOCR-KO" } else { name };
    if m.recipe != RECIPE || m.model != canon {
        return false;
    }
    let gguf_ok = fs::metadata(model_dir.join(&m.gguf_file)).is_ok_and(|x| x.len() == m.gguf_bytes && x.len() > 0);
    let mm_ok = m.mmproj_file.is_empty()
        || fs::metadata(model_dir.join(&m.mmproj_file)).is_ok_and(|x| x.len() == m.mmproj_bytes && x.len() > 0);
    let tok_ok = fs::metadata(model_dir.join("tokenizer.json")).is_ok_and(|x| x.len() > 0);
    let jev_ok = canon != "zoro"
        || m.mmproj_file.is_empty()
        || fs::metadata(model_dir.join("jev_head.safetensors")).is_ok_and(|x| x.len() > 0);
    gguf_ok && mm_ok && tok_ok && jev_ok && load_active(model_dir).is_ok()
}

fn keep_safetensors() -> bool {
    crate::env::var("KEEP_SAFETENSORS").map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

fn delete_bf16_shards(bf16_dir: &Path) {
    if let Ok(rd) = fs::read_dir(bf16_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

struct PlannedBundle {
    arch: Arch,
    config: Json,
    st: StBundle,
    main_tensors: Vec<PlannedTensor>,
    vision_tensors: Vec<PlannedTensor>,
    reshaped: Vec<String>,
    by_type: BTreeMap<String, usize>,
    by_type_bytes: BTreeMap<String, u64>,
}

fn plan_bundle_with(
    bf16: &Path,
    name: &str,
    linear_dtype: GgmlDType,
    linear_rule: Option<super::pyramid::Rule>,
) -> Result<PlannedBundle> {
    let config_text = fs::read_to_string(bf16.join("config.json")).context("bf16/config.json 을 읽을 수 없습니다")?;
    let config: Json = serde_json::from_str(&config_text)?;
    let arch = arch_of(name, &config)?;
    let st = StBundle::open(bf16)?;

    let mut main_tensors: Vec<PlannedTensor> = Vec::new();
    let mut vision_tensors: Vec<PlannedTensor> = Vec::new();
    let mut reshaped: Vec<String> = Vec::new();
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_type_bytes: BTreeMap<String, u64> = BTreeMap::new();

    for hf_name in st.names() {
        let e = &st.entries[&hf_name];
        let (gguf_name, keep) = map_name(arch, &hf_name)?;
        let mut dims = e.shape.clone();
        if dims.len() > 4 {
            let orig: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
            reshaped.push(format!("{hf_name}:{}", orig.join("x")));
            while dims.len() > 4 {
                let merged = dims.remove(1) * dims.remove(1);
                dims.insert(1, merged);
            }
        }
        let dtype = match keep {
            Keep::Vision => GgmlDType::BF16,
            Keep::Small => GgmlDType::F32,
            Keep::Linear => {
                if dims.len() != 2 || dims[0] < 64 {
                    GgmlDType::F32
                } else {
                    let wanted = linear_rule.and_then(|rule| rule(&gguf_name)).unwrap_or(linear_dtype);
                    if dims[1].is_multiple_of(wanted.block_size()) {
                        wanted
                    } else if dims[1].is_multiple_of(linear_dtype.block_size()) {
                        linear_dtype
                    } else if dims[1].is_multiple_of(32) {
                        GgmlDType::Q8_0
                    } else {
                        GgmlDType::BF16
                    }
                }
            }
        };
        let pt = PlannedTensor { gguf_name, src_name: hf_name, dims, dtype };
        if keep == Keep::Vision {
            vision_tensors.push(pt);
        } else {
            let key = format!("{dtype:?}");
            *by_type.entry(key.clone()).or_default() += 1;
            *by_type_bytes.entry(key).or_default() += pt.bytes();
            main_tensors.push(pt);
        }
    }
    main_tensors.sort_by(|a, b| a.gguf_name.cmp(&b.gguf_name));
    vision_tensors.sort_by(|a, b| a.gguf_name.cmp(&b.gguf_name));
    Ok(PlannedBundle { arch, config, st, main_tensors, vision_tensors, reshaped, by_type, by_type_bytes })
}

/// 원본 BF16 safetensors 디렉토리(`bf16_dir`)를 지정한 양자화 형식(`Q8_0`, `Q4K` 등)의 GGUF 파일로 스트리밍 변환합니다.
pub fn export_gguf_variant(
    bf16_dir: &Path,
    model_name: &str,
    out_gguf: &Path,
    linear_dtype: GgmlDType,
    progress: &mut dyn FnMut(u64, u64, &str),
) -> Result<(u64, Json)> {
    export_gguf_variant_with_lora(bf16_dir, model_name, out_gguf, linear_dtype, None, progress)
}

/// 원본 BF16 safetensors 디렉토리(`bf16_dir`)와 선택적 LoRA 오버레이를 단일 패스 스트리밍으로 GGUF 에 병합 · 양자화합니다.
pub fn export_gguf_variant_with_lora(
    bf16_dir: &Path,
    model_name: &str,
    out_gguf: &Path,
    linear_dtype: GgmlDType,
    lora: Option<std::sync::Arc<super::lora::LoraOverlay>>,
    progress: &mut dyn FnMut(u64, u64, &str),
) -> Result<(u64, Json)> {
    let mut plan = plan_bundle_with(bf16_dir, model_name, linear_dtype, None)?;
    if let Some(l) = lora {
        plan.st.lora = Some(l);
    }
    let has_vision = !plan.vision_tensors.is_empty();
    let qlabel = format!("{linear_dtype:?}");
    let main_meta = main_metadata(plan.arch, &plan.config, bf16_dir, has_vision, &qlabel)?;
    let total_bytes: u64 = plan.main_tensors.iter().map(PlannedTensor::bytes).sum();
    let mut done_acc = 0u64;
    progress(0, total_bytes.max(1), "GGUF 변환 중");
    let (gguf_bytes, _) = write_streaming_gguf(&plan.st, out_gguf, &main_meta, &plan.main_tensors, None, false, &mut done_acc, total_bytes, progress)?;
    let stats = json!({
        "model": plan.arch.model_name(),
        "architecture": plan.arch.arch_str(),
        "quant": qlabel,
        "tensors": plan.main_tensors.len(),
        "vision_tensors": plan.vision_tensors.len(),
        "gguf_bytes": gguf_bytes,
        "by_type": plan.by_type,
        "by_type_bytes": plan.by_type_bytes,
    });
    progress(total_bytes.max(1), total_bytes.max(1), "GGUF 변환 완료");
    Ok((gguf_bytes, stats))
}

/// 원본 BF16 safetensors 디렉토리(`bf16_dir`)에서 피라미드 양자화 배분(`pyr`)대로 단일 패스 스트리밍 GGUF 를 생성하고,
/// 텐서별 BF16 대비 표본 상대오차와 유한성 검증 통계를 함께 돌려줍니다 (재양자화 없음).
pub fn export_gguf_pyramid(
    bf16_dir: &Path,
    model_name: &str,
    out_gguf: &Path,
    pyr: &super::pyramid::Plan,
    imatrix: Option<&super::pyramid::Imatrix>,
    progress: &mut dyn FnMut(u64, u64, &str),
) -> Result<(u64, Json)> {
    export_gguf_pyramid_with_lora(bf16_dir, model_name, out_gguf, pyr, imatrix, None, progress)
}

/// 원본 BF16 + 선택적 LoRA 오버레이에서 피라미드 GGUF 를 단일 패스 스트리밍 생성합니다.
pub fn export_gguf_pyramid_with_lora(
    bf16_dir: &Path,
    model_name: &str,
    out_gguf: &Path,
    pyr: &super::pyramid::Plan,
    imatrix: Option<&super::pyramid::Imatrix>,
    lora: Option<std::sync::Arc<super::lora::LoraOverlay>>,
    progress: &mut dyn FnMut(u64, u64, &str),
) -> Result<(u64, Json)> {
    use candle_core::quantized::gguf_file::Value as V;
    if pyr.head.is_some() {
        bail!("{}: zoro 계열 피라미드 내보내기는 파일 행 자르기(head plan)를 쓰지 않습니다", pyr.name);
    }
    let mut plan = plan_bundle_with(bf16_dir, model_name, GgmlDType::Q8_0, Some(pyr.text))?;
    if let Some(l) = lora {
        plan.st.lora = Some(l);
    }
    let has_vision = !plan.vision_tensors.is_empty();
    let qlabel = format!("pyramid:{}", pyr.name);
    let mut main_meta = main_metadata(plan.arch, &plan.config, bf16_dir, has_vision, &qlabel)?;
    main_meta.push((super::pyramid::META_PLAN.into(), V::String(pyr.name.into())));
    main_meta.push((super::pyramid::META_SOURCE.into(), V::String("bf16".into())));
    main_meta.push((super::pyramid::META_RECIPE.into(), V::U32(super::pyramid::RECIPE)));
    main_meta.push(("blueprint.pyramid.imatrix".into(), V::U32(imatrix.map_or(0, |m| m.len() as u32))));

    let total_bytes: u64 = plan.main_tensors.iter().map(PlannedTensor::bytes).sum();
    let mut done_acc = 0u64;
    progress(0, total_bytes.max(1), "피라미드 GGUF 변환 중");
    let (gguf_bytes, audits) =
        write_streaming_gguf(&plan.st, out_gguf, &main_meta, &plan.main_tensors, imatrix, true, &mut done_acc, total_bytes, progress)?;

    let mut per_dtype: BTreeMap<String, (usize, u64, f32, f64, usize)> = BTreeMap::new();
    let (mut max_err, mut sum_err, mut err_n, mut all_finite) = (0f32, 0f64, 0usize, true);
    for a in &audits {
        all_finite &= a.all_finite;
        let e = per_dtype.entry(format!("{:?}", a.dtype)).or_insert((0, 0, 0.0, 0.0, 0));
        e.0 += 1;
        e.1 += a.bytes;
        if let Some(r) = a.rel_err {
            e.2 = e.2.max(r);
            e.3 += r as f64;
            e.4 += 1;
            max_err = max_err.max(r);
            sum_err += r as f64;
            err_n += 1;
        }
    }
    let by_dtype_rel_err: BTreeMap<String, Json> = per_dtype
        .into_iter()
        .map(|(k, (count, bytes, max_r, sum_r, rn))| {
            (
                k,
                json!({
                    "count": count,
                    "bytes": bytes,
                    "max_weight_rel_err": (rn > 0).then_some(max_r),
                    "mean_weight_rel_err": (rn > 0).then_some(sum_r / rn as f64),
                }),
            )
        })
        .collect();

    let stats = json!({
        "model": plan.arch.model_name(),
        "architecture": plan.arch.arch_str(),
        "quant": qlabel,
        "plan": pyr.name,
        "recipe": super::pyramid::RECIPE,
        "source": "bf16",
        "imatrix_tensors": imatrix.map_or(0, |m| m.len()),
        "tensors": plan.main_tensors.len(),
        "vision_tensors": plan.vision_tensors.len(),
        "gguf_bytes": gguf_bytes,
        "by_type": plan.by_type,
        "by_type_bytes": plan.by_type_bytes,
        "by_dtype_rel_err": by_dtype_rel_err,
        "max_weight_rel_err": max_err,
        "mean_weight_rel_err": sum_err / err_n.max(1) as f64,
        "all_finite": all_finite,
    });
    progress(total_bytes.max(1), total_bytes.max(1), "피라미드 GGUF 변환 완료");
    Ok((gguf_bytes, stats))
}

/// `model_dir/bf16/` 의 원본 HF safetensors 에서 런타임 GGUF · mmproj · 부속 파일을 스트리밍 생성합니다.
pub fn prepare_model(model_dir: &Path, name: &str, progress: &mut dyn FnMut(u64, u64, &str)) -> Result<()> {
    let _guard = PREPARE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if is_ready(model_dir, name) {
        if matches!(name, "GravityOCR" | "GravityOCR-KO" | "gocr") {
            install_bundled_assets(model_dir)?;
        }
        return Ok(());
    }
    let bf16 = model_dir.join(DIR);
    if !has_originals(model_dir) {
        bail!("{} 에 원본 BF16 ({}/) 이 없습니다", model_dir.display(), DIR);
    }
    let plan = plan_bundle_with(&bf16, name, GgmlDType::Q8_0, None)?;
    let arch = plan.arch;
    let has_vision = !plan.vision_tensors.is_empty();

    let main_meta = main_metadata(arch, &plan.config, &bf16, has_vision, "Q8_0")?;
    let total_bytes: u64 = plan.main_tensors.iter().map(PlannedTensor::bytes).sum::<u64>()
        + plan.vision_tensors.iter().map(PlannedTensor::bytes).sum::<u64>();
    let mut done_acc = 0u64;
    progress(0, total_bytes.max(1), "준비 중");

    let gguf_file = arch.gguf_file();
    let gguf_path = model_dir.join(&gguf_file);
    let (gguf_bytes, _) = write_streaming_gguf(&plan.st, &gguf_path, &main_meta, &plan.main_tensors, None, false, &mut done_acc, total_bytes, progress)?;

    let (mmproj_file, mmproj_bytes) = if has_vision {
        let mf = arch.mmproj_file();
        let vision_meta = mmproj_metadata(arch, &plan.config, plan.reshaped)?;
        let (mb, _) = write_streaming_gguf(&plan.st, &model_dir.join(&mf), &vision_meta, &plan.vision_tensors, None, false, &mut done_acc, total_bytes, progress)?;
        (mf, mb)
    } else {
        (String::new(), 0u64)
    };

    let tok_src = bf16.join("tokenizer.json");
    if tok_src.is_file() {
        copy_atomically(&tok_src, &model_dir.join("tokenizer.json"))?;
    }
    let bd_src = bf16.join("block_diffusion.json");
    if bd_src.is_file() {
        copy_atomically(&bd_src, &model_dir.join("block_diffusion.json"))?;
    }
    if arch == Arch::Zoro {
        let pt = bf16.join("decision_head.pt");
        if pt.is_file() {
            convert_jev_head(&pt, &model_dir.join("jev_head.safetensors"))?;
        }
    } else {
        install_bundled_assets(model_dir)?;
    }

    let record = json!({
        "model": arch.model_name(),
        "active": "q8",
        "file": gguf_file,
        "mmproj": (!mmproj_file.is_empty()).then_some(mmproj_file.as_str()),
        "reason": "원본 BF16에서 로컬 Q8_0 GGUF로 변환했습니다",
        "q8_pass": true,
        "by_type": plan.by_type,
    });
    let active_tmp = model_dir.join("active.json.tmp");
    fs::write(&active_tmp, serde_json::to_string_pretty(&record)?)?;
    replace_file_atomically(&active_tmp, &model_dir.join("active.json"))?;

    let manifest = ReadyManifest {
        recipe: RECIPE.into(),
        model: arch.model_name().into(),
        architecture: arch.arch_str().into(),
        gguf_file,
        gguf_bytes,
        mmproj_file,
        mmproj_bytes,
    };
    let ready_tmp = model_dir.join("READY.json.tmp");
    fs::write(&ready_tmp, serde_json::to_string_pretty(&manifest)?)?;
    replace_file_atomically(&ready_tmp, &model_dir.join(READY_JSON))?;

    if !keep_safetensors() && is_ready(model_dir, arch.model_name()) {
        delete_bf16_shards(&bf16);
    }
    progress(total_bytes, total_bytes.max(1), "GGUF 변환 완료");
    Ok(())
}

/// 모델 루트의 모든 필수 모델(`GravityOCR-KO`, `zoro`)이 원본만 있고 GGUF 가 없으면 변환합니다.
pub fn ensure_all(models_dir: &Path, log: &mut dyn FnMut(&str)) -> Result<()> {
    for name in ["GravityOCR-KO", "GravityOCR", "zoro"] {
        let dir = models_dir.join(name);
        if is_ready(&dir, name) {
            if matches!(name, "GravityOCR" | "GravityOCR-KO") {
                install_bundled_assets(&dir)?;
            }
            continue;
        }
        if has_originals(&dir) {
            log(&format!("[변환] {name}: 원본 BF16 에서 로컬 Q8_0 GGUF 를 만듭니다..."));
            let mut last_pct = u64::MAX;
            prepare_model(&dir, name, &mut |done, total, _item| {
                let pct = ((done * 100) / total.max(1)).min(100);
                if pct / 10 != last_pct / 10 || pct == 100 {
                    last_pct = pct;
                    log(&format!("[변환] {name}: {pct}%"));
                }
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::testing::TempDir;
    use crate::weights::WeightFile;

    fn make_gocr_bf16(dir: &Path) -> Result<()> {
        let bf16 = dir.join(DIR);
        fs::create_dir_all(&bf16)?;
        let cfg = json!({
            "architectures": ["GlmOcrForConditionalGeneration"],
            "model_type": "glm_ocr",
            "eos_token_id": 2,
            "image_token_id": 3,
            "image_start_token_id": 4,
            "image_end_token_id": 5,
            "text_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 64,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "eos_token_id": [2],
                "rope_parameters": { "mrope_section": [2, 3, 3], "partial_rotary_factor": 1.0, "rope_theta": 10000.0 }
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "out_hidden_size": 32,
                "rms_norm_eps": 1e-5
            }
        });
        fs::write(bf16.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        fs::write(bf16.join("tokenizer.json"), r#"{"version":"1.0","model":{"vocab":{"a":0}}}"#)?;
        fs::write(bf16.join("block_diffusion.json"), r#"{"bd_size":4,"mask_id":10}"#)?;

        let mut st: HashMap<String, Tensor> = HashMap::new();
        let make = |rows: usize, cols: usize, scale: f32| -> Tensor {
            let v: Vec<f32> = (0..rows * cols).map(|i| ((i % 17) as f32 - 8.0) * scale).collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
        };
        let make1 = |n: usize, val: f32| -> Tensor { Tensor::from_vec(vec![val; n], n, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap() };
        st.insert("model.language_model.embed_tokens.weight".into(), make(64, 32, 0.02));
        st.insert("model.language_model.norm.weight".into(), make1(32, 1.0));
        st.insert("lm_head.weight".into(), make(64, 32, 0.02));
        st.insert("model.language_model.layers.0.input_layernorm.weight".into(), make1(32, 1.0));
        st.insert("model.language_model.layers.0.self_attn.q_proj.weight".into(), make(64, 32, 0.03));
        let pe = Tensor::from_vec((0..32 * 3 * 2 * 2 * 2).map(|i| (i % 11) as f32 * 0.01).collect::<Vec<_>>(), &[32, 3, 2, 2, 2], &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        st.insert("model.visual.patch_embed.proj.weight".into(), pe);
        st.insert("model.visual.blocks.0.attn.qkv.weight".into(), make(96, 32, 0.02));
        candle_core::safetensors::save(&st, bf16.join("model.safetensors"))?;
        Ok(())
    }

    #[test]
    fn streams_bf16_safetensors_to_gravity_ocr_gguf_and_survives_shard_cleanup() -> Result<()> {
        let dir = TempDir::new("prep-gocr");
        let mut ticks = 0usize;
        prepare_model(&dir.0, "GravityOCR-KO", &mut |_, _, _| ticks += 1).expect_err("bf16 없으면 에러");
        make_gocr_bf16(&dir.0)?;
        prepare_model(&dir.0, "GravityOCR-KO", &mut |_, _, _| ticks += 1)?;
        assert!(ticks > 0);
        assert!(is_ready(&dir.0, "GravityOCR-KO"));
        let active = load_active(&dir.0)?;
        assert_eq!(active.model, "GravityOCR-KO");
        assert_eq!(active.architecture, "GravityOCR-KO");
        assert_eq!(active.path, dir.0.join("GravityOCR-KO-q8.gguf"));
        assert_eq!(active.mmproj, Some(dir.0.join("mmproj-GravityOCR-KO-bf16.gguf")));

        let main = WeightFile::open(&active.path)?;
        assert_eq!(main.info("blk.0.attn_q.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(main.info("blk.0.attn_norm.weight")?.dtype, GgmlDType::F32);
        assert_eq!(main.meta_usize("zorogravity.block_diffusion.size")?, 4);

        let mm = WeightFile::open(active.mmproj.as_ref().unwrap())?;
        assert_eq!(mm.info("model.visual.patch_embed.proj.weight")?.dims, vec![32, 6, 2, 2]);
        assert_eq!(mm.info("model.visual.patch_embed.proj.weight")?.dtype, GgmlDType::BF16);

        let w = main.read_dense("blk.0.attn_q.weight", &Device::Cpu, DType::F32)?;
        assert_eq!(w.dims(), &[64, 32]);

        delete_bf16_shards(&dir.0.join(DIR));
        assert!(is_ready(&dir.0, "GravityOCR-KO"));
        Ok(())
    }

    #[test]
    fn streams_text_only_zoro_qwen3_5_text_q8_and_q4k() -> Result<()> {
        let dir = TempDir::new("prep-zoro-text");
        let bf16 = dir.0.join(DIR);
        fs::create_dir_all(&bf16)?;
        let cfg = json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 64,
            "rope_parameters": { "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000.0 }
        });
        fs::write(bf16.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        fs::write(bf16.join("tokenizer.json"), r#"{"version":"1.0","model":{"vocab":{"a":0}}}"#)?;
        fs::write(bf16.join("block_diffusion.json"), r#"{"bd_size":8,"mask_id":248077}"#)?;

        let mut st: HashMap<String, Tensor> = HashMap::new();
        let make = |rows: usize, cols: usize| -> Tensor {
            let v: Vec<f32> = (0..rows * cols).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
        };
        let make1 = |n: usize, val: f32| -> Tensor { Tensor::from_vec(vec![val; n], n, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap() };
        st.insert("model.embed_tokens.weight".into(), make(256, 256));
        st.insert("model.norm.weight".into(), make1(256, 1.0));
        st.insert("lm_head.weight".into(), make(256, 256));
        st.insert("model.layers.0.input_layernorm.weight".into(), make1(256, 1.0));
        st.insert("model.layers.0.linear_attn.A_log".into(), make1(4, -2.0));
        st.insert("model.layers.0.linear_attn.in_proj_qkv.weight".into(), make(512, 256));
        st.insert("model.layers.0.mlp.down_proj.weight".into(), make(256, 512));
        candle_core::safetensors::save(&st, bf16.join("model.safetensors"))?;

        prepare_model(&dir.0, "zoro", &mut |_, _, _| {})?;
        assert!(is_ready(&dir.0, "zoro"));
        let active = load_active(&dir.0)?;
        assert_eq!(active.mmproj, None);
        let q8 = WeightFile::open(&active.path)?;
        assert_eq!(q8.info("token_embd.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(q8.info("blk.0.ssm_a")?.dtype, GgmlDType::F32);

        let q4_path = dir.0.join("zoro-q4.gguf");
        let (bytes, stats) = export_gguf_variant(&bf16, "zoro", &q4_path, GgmlDType::Q4K, &mut |_, _, _| {})?;
        assert!(bytes > 0 && stats["quant"] == "Q4K");
        let q4 = WeightFile::open(&q4_path)?;
        assert_eq!(q4.info("blk.0.attn_qkv.weight")?.dtype, GgmlDType::Q4K);
        assert_eq!(q4.read_dense("blk.0.attn_qkv.weight", &Device::Cpu, DType::F32)?.dims(), &[512, 256]);
        Ok(())
    }

    #[test]
    fn streams_text_only_zoro_pyramid_with_precision_stats() -> Result<()> {
        let dir = TempDir::new("prep-zoro-pyr");
        let bf16 = dir.0.join(DIR);
        fs::create_dir_all(&bf16)?;
        let cfg = json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 12,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 64,
            "rope_parameters": { "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000.0 }
        });
        fs::write(bf16.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        fs::write(bf16.join("tokenizer.json"), r#"{"version":"1.0","model":{"vocab":{"a":0}}}"#)?;
        fs::write(bf16.join("block_diffusion.json"), r#"{"bd_size":8,"mask_id":248077}"#)?;

        let mut st: HashMap<String, Tensor> = HashMap::new();
        let make = |rows: usize, cols: usize| -> Tensor {
            let v: Vec<f32> = (0..rows * cols).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
        };
        let make1 = |n: usize, val: f32| -> Tensor { Tensor::from_vec(vec![val; n], n, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap() };
        st.insert("model.embed_tokens.weight".into(), make(256, 256));
        st.insert("model.norm.weight".into(), make1(256, 1.0));
        st.insert("lm_head.weight".into(), make(256, 256));
        st.insert("model.layers.0.input_layernorm.weight".into(), make1(256, 1.0));
        st.insert("model.layers.0.linear_attn.A_log".into(), make1(4, -2.0));
        st.insert("model.layers.0.mlp.down_proj.weight".into(), make(256, 512));
        st.insert("model.layers.10.linear_attn.in_proj_qkv.weight".into(), make(512, 256));
        st.insert("model.layers.10.mlp.gate_proj.weight".into(), make(512, 256));
        st.insert("model.layers.10.mlp.down_proj.weight".into(), make(256, 512));
        candle_core::safetensors::save(&st, bf16.join("model.safetensors"))?;

        let plan = crate::pyramid::zoro_plan("zoro-safe").unwrap();
        let pyr_path = dir.0.join("zoro-pyramid.gguf");
        let (bytes, stats) = export_gguf_pyramid(&bf16, "zoro", &pyr_path, &plan, None, &mut |_, _, _| {})?;
        assert!(bytes > 0);
        assert_eq!(stats["plan"], "zoro-safe");
        assert_eq!(stats["quant"], "pyramid:zoro-safe");
        assert_eq!(stats["all_finite"], true);
        let max_err = stats["max_weight_rel_err"].as_f64().unwrap();
        assert!(max_err > 0.0 && max_err < 0.05, "unexpected max_weight_rel_err={max_err}");

        let f = WeightFile::open(&pyr_path)?;
        assert_eq!(f.meta_str(crate::pyramid::META_PLAN)?, "zoro-safe");
        assert_eq!(f.meta_str(crate::pyramid::META_SOURCE)?, "bf16");
        assert_eq!(f.info("token_embd.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(f.info("output.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(f.info("blk.0.ffn_down.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(f.info("blk.10.attn_qkv.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(f.info("blk.10.ffn_gate.weight")?.dtype, GgmlDType::Q6K);
        assert_eq!(f.info("blk.10.ffn_down.weight")?.dtype, GgmlDType::Q8_0);
        assert_eq!(f.info("blk.0.ssm_a")?.dtype, GgmlDType::F32);
        assert_eq!(f.read_dense("blk.10.ffn_gate.weight", &Device::Cpu, DType::F32)?.dims(), &[512, 256]);
        Ok(())
    }

    #[test]
    fn export_with_lora_merges_only_targeted_linear_weights() -> Result<()> {
        let dir = TempDir::new("prep-zoro-lora");
        let bf16 = dir.0.join(DIR);
        fs::create_dir_all(&bf16)?;
        let cfg = json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 64,
            "rope_parameters": { "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000.0 }
        });
        fs::write(bf16.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        let mut st: HashMap<String, Tensor> = HashMap::new();
        st.insert("model.embed_tokens.weight".into(), Tensor::zeros((256, 256), DType::BF16, &Device::Cpu)?);
        st.insert("model.norm.weight".into(), Tensor::ones(256, DType::BF16, &Device::Cpu)?);
        st.insert("model.layers.0.mlp.down_proj.weight".into(), Tensor::zeros((256, 512), DType::BF16, &Device::Cpu)?);
        st.insert("model.layers.0.linear_attn.in_proj_qkv.weight".into(), Tensor::ones((512, 256), DType::BF16, &Device::Cpu)?);
        candle_core::safetensors::save(&st, bf16.join("model.safetensors"))?;

        let lora_path = dir.0.join("lora.safetensors");
        crate::lora::testing::write_lora_st(
            &lora_path,
            &[
                ("blk.0.ffn_down.weight.lora_a", vec![2, 512], vec![0.25; 1024], "F32"),
                ("blk.0.ffn_down.weight.lora_b", vec![256, 2], vec![0.5; 512], "F32"),
            ],
        );
        let lora = std::sync::Arc::new(crate::lora::LoraOverlay::open(&lora_path)?);
        let out_q8 = dir.0.join("merged-q8.gguf");
        export_gguf_variant_with_lora(&bf16, "zoro", &out_q8, GgmlDType::Q8_0, Some(lora), &mut |_, _, _| {})?;

        let f = WeightFile::open(&out_q8)?;
        let down = f.read_dense("blk.0.ffn_down.weight", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        // Each element: 0 + sum_{k=0..2} 0.5 * 0.25 = 0.25
        for &v in down.iter().take(64) {
            assert!((v - 0.25).abs() < 0.01, "expected ~0.25, got {v}");
        }
        let qkv = f.read_dense("blk.0.attn_qkv.weight", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for &v in qkv.iter().take(64) {
            assert!((v - 1.0).abs() < 0.02, "untouched weight changed: {v}");
        }
        Ok(())
    }
}
