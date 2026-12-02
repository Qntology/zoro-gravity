//! 선택된 양자화 모델 열기 (모델 폴더의 `<모델>/active.json` → GGUF).
//!
//! 텐서 데이터는 읽지 않고, 파일 머리(메타데이터)만 읽어 구조가 맞는지 확인합니다.
//! 이 함수는 엔진이 쓸 파일 경로와 구조 값을 정하는 입구이고, 가중치는 `ai::residency` 가 단계별로 올립니다.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::gguf_file::{Content, Value};

use super::weights::WeightFile;

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveModel {
    /// 모델 폴더 이름 (예: `zoro`, `gocr`, `siglip2`)
    pub model: String,
    /// 선택된 양자화 (`q4` 또는 `q8`)
    pub quant: String,
    /// 선택된 GGUF 파일
    pub path: PathBuf,
    /// 비전 타워를 따로 둔 파일 (`mmproj-*.gguf`). 없으면 비전 타워도 `path` 에 있습니다.
    pub mmproj: Option<PathBuf>,
    /// Ternary Bonsai `Q2_0_G128` + `BF16` 구제 · 경계 하이웨이 보조 파일 (`*-sidecar-bf16.safetensors`).
    pub sidecar: Option<PathBuf>,
    /// GGUF 의 `general.architecture` (`zoro`, `gocr`, `siglip2`)
    pub architecture: String,
    pub block_count: u32,
    pub embedding_length: u32,
    pub vocab_size: u32,
}

impl ActiveModel {
    /// 비전 타워 파일을 엽니다. 매핑만 하고 텐서는 비전 단계에서 읽습니다.
    pub fn open_mmproj(&self) -> Result<Option<Arc<WeightFile>>> {
        self.mmproj.as_deref().map(|path| Ok(Arc::new(WeightFile::open(path)?))).transpose()
    }

    /// Ternary Bonsai 사이드카 파일을 엽니다. 없으면 `Ok(None)`.
    pub fn open_sidecar(&self) -> Result<Option<Arc<super::bonsai::BonsaiSidecar>>> {
        self.sidecar
            .as_deref()
            .map(super::bonsai::BonsaiSidecar::open)
            .transpose()
            .map(|o| o.map(Arc::new))
    }
}

/// `model_dir/active.json` 이 가리키는 GGUF 를 열고 구조 값을 읽습니다 (q8 파일).
pub fn load_active(model_dir: &Path) -> Result<ActiveModel> {
    load_record(model_dir, false)
}

/// NVIDIA NV 티어 옵트인 오버라이드 (`nvfp8` | `nvfp4` | `hopper` | `ada` | `blackwell` | `off`).
/// 미설정(또는 `off`/`auto`) 시 실기 FP8/FP4 MMA 검증 전까지 기본 K-피라미드(`pyramid`)를 유지합니다.
pub const NV_TIER_ENV: &str = "ZOROGRAVITY_NV_TIER";

/// [`load_active`] 와 같되, `ZOROGRAVITY_PYRAMID` 및 명시적 옵트인(`ZOROGRAVITY_NV_TIER`)에 따라 K-피라미드 또는 NVIDIA `NVFP8`/`NVFP4` 모델을 엽니다
/// (`ZOROGRAVITY_PYRAMID=0` 이면 늘 q8).
pub fn load_active_on(model_dir: &Path, device: &candle_core::Device) -> Result<ActiveModel> {
    let want_pyramid = super::pyramid::wanted(device);
    let nv_pref = std::env::var(NV_TIER_ENV)
        .ok()
        .or_else(|| std::env::var("BLUEPRINT_NV_TIER").ok())
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());
    load_record_with(model_dir, want_pyramid, device, nv_pref.as_deref())
}

fn load_record(model_dir: &Path, pyramid: bool) -> Result<ActiveModel> {
    load_record_with(model_dir, pyramid, &candle_core::Device::Cpu, Some("off"))
}

fn load_record_with(
    model_dir: &Path,
    pyramid: bool,
    _device: &candle_core::Device,
    nv_override: Option<&str>,
) -> Result<ActiveModel> {
    let record_path = model_dir.join("active.json");
    let record: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&record_path)
            .with_context(|| format!("선택 기록을 읽을 수 없습니다: {}. 앱을 실행하면 모델을 내려받습니다", record_path.display()))?,
    )?;
    let mut file = record["file"]
        .as_str()
        .ok_or_else(|| anyhow!("active.json 에 file 이 없습니다"))?
        .to_string();
    let mut quant = record["active"]
        .as_str()
        .ok_or_else(|| anyhow!("active.json 에 active 가 없습니다"))?
        .to_string();
    let model = record["model"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| model_dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
    let mut mmproj_file = record["mmproj"].as_str().map(str::to_string);
    let mut sidecar_file: Option<String> = None;

    let mut matched_nv = false;
    // 실기 FP8/FP4 MMA 커널 검증 전까지는 기본값을 `pyramid` 로 유지하고, NVIDIA NV 티어는 명시적 옵트인일 때만 선택합니다.
    let explicit_tier = match nv_override {
        Some("off") | Some("auto") | None => None,
        Some("nvfp8") | Some("hopper") | Some("ada") => Some(("nvfp8", nv_override)),
        Some("nvfp4") | Some("blackwell") => Some(("nvfp4", nv_override)),
        Some(other) => Some((other, None)),
    };
    if pyramid {
        if let Some((canon_tier, alias)) = explicit_tier {
            let candidates = match alias {
                Some(a) if a != canon_tier => [canon_tier, a],
                _ => [canon_tier, canon_tier],
            };
            for tier_key in candidates {
                let nv = &record["nvidia"][tier_key];
                if let Some(nf) = nv["file"].as_str().filter(|f| model_dir.join(f).exists()) {
                    let sc_name = nv["sidecar"]
                        .as_str()
                        .or_else(|| nv["sidecar_nvfp8"].as_str());
                    let sc_ok = match sc_name {
                        Some(sc) => model_dir.join(sc).exists(),
                        None => true,
                    };
                    let mm_ok = match nv["mmproj"].as_str() {
                        Some(m) => model_dir.join(m).exists(),
                        None => true,
                    };
                    if sc_ok && mm_ok {
                        file = nf.to_string();
                        if nv["mmproj"].is_string() {
                            mmproj_file = nv["mmproj"].as_str().map(str::to_string);
                        }
                        sidecar_file = sc_name.map(str::to_string);
                        quant = format!("nvidia:{tier_key}:{}", nv["plan"].as_str().unwrap_or(tier_key));
                        matched_nv = true;
                        break;
                    }
                }
            }
        }
    }

    if !matched_nv {
        let p = &record["pyramid"];
        // 레시피 4 (기존 피라미드) · 5 (Ternary Bonsai) · 6 (NVIDIA NVFP4/NVFP8 옵트인 지원) 파일을 엽니다.
        let recipe_ok = matches!(p["recipe"].as_u64(), Some(4 | 5 | 6))
            && p["recipe"].as_u64().is_some_and(|r| r <= super::pyramid::RECIPE as u64);
        let picked_sc = p["sidecar"].as_str();
        let sidecar_ok = match picked_sc {
            Some(sc) => model_dir.join(sc).exists(),
            None => true,
        };
        if let Some(pf) = p["file"].as_str().filter(|f| pyramid && recipe_ok && sidecar_ok && model_dir.join(f).exists()) {
            // 비전 파일은 피라미드 쪽이 있으면 그것, 없으면(비전을 그대로 둔 배분) 원래 것
            let vision = p["mmproj"].as_str().map(str::to_string).filter(|m| model_dir.join(m).exists());
            if p["mmproj"].is_null() || vision.is_some() {
                file = pf.to_string();
                mmproj_file = vision.or(mmproj_file);
                sidecar_file = picked_sc.map(str::to_string);
                quant = format!("pyramid:{}", p["plan"].as_str().unwrap_or("?"));
            }
        }
    }
    let quant = quant.as_str();
    let file = file.as_str();

    let path = model_dir.join(file);
    let mmproj = mmproj_file.map(|f| model_dir.join(f)).filter(|p| p.exists());
    let sidecar = sidecar_file.map(|f| model_dir.join(f)).filter(|p| p.exists());
    let mut reader = BufReader::new(
        File::open(&path).with_context(|| format!("GGUF 를 열 수 없습니다: {}", path.display()))?,
    );
    let content = Content::read(&mut reader)?;
    let architecture = get_str(&content.metadata, "general.architecture")?;
    let block_count = get_u32(&content.metadata, &format!("{architecture}.block_count"))?;
    let embedding_length = get_u32(&content.metadata, &format!("{architecture}.embedding_length"))?;
    let vocab_size = get_u32(&content.metadata, &format!("{architecture}.vocab_size"))?;
    if !matches!(architecture.as_str(), "zoro" | "GravityOCR" | "GravityOCR-KO" | "gocr" | "siglip2") {
        bail!("이 엔진이 아직 다루지 않는 구조입니다: {architecture}");
    }
    Ok(ActiveModel {
        model,
        quant: quant.to_string(),
        path,
        mmproj,
        sidecar,
        architecture,
        block_count,
        embedding_length,
        vocab_size,
    })
}

fn get_str(meta: &HashMap<String, Value>, key: &str) -> Result<String> {
    match meta.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        _ => bail!("GGUF 메타데이터 {key} (문자열) 가 없습니다"),
    }
}

fn get_u32(meta: &HashMap<String, Value>, key: &str) -> Result<u32> {
    match meta.get(key) {
        Some(Value::U32(v)) => Ok(*v),
        _ => bail!("GGUF 메타데이터 {key} (u32) 가 없습니다"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    #[test]
    fn reads_the_active_gguf_structure() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("blueprint-active-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let meta = [
            ("general.architecture", Value::String("zoro".into())),
            ("zoro.block_count", Value::U32(32)),
            ("zoro.embedding_length", Value::U32(2560)),
            ("zoro.vocab_size", Value::U32(248078)),
        ];
        let meta_refs: Vec<(&str, &Value)> = meta.iter().map(|(k, v)| (*k, v)).collect();
        let t = QTensor::quantize(&Tensor::zeros((2, 256), candle_core::DType::F32, &Device::Cpu)?, GgmlDType::F32)?;
        let mut f = File::create(dir.join("tiny-q8.gguf"))?;
        gguf_file::write(&mut f, &meta_refs, &[("token_embd.weight", &t)])?;
        drop(f);
        std::fs::write(
            dir.join("active.json"),
            r#"{"model":"tiny","active":"q8","file":"tiny-q8.gguf","mmproj":"mmproj-tiny-bf16.gguf","reason":"test"}"#,
        )?;

        let m = load_active(&dir)?;
        assert_eq!(m.architecture, "zoro");
        assert_eq!(m.quant, "q8");
        assert_eq!((m.block_count, m.embedding_length, m.vocab_size), (32, 2560, 248078));
        assert_eq!(m.mmproj, None, "파일이 없으면 판단은 그대로 돕니다");
        std::fs::write(dir.join("mmproj-tiny-bf16.gguf"), b"")?;
        assert_eq!(load_active(&dir)?.mmproj, Some(dir.join("mmproj-tiny-bf16.gguf")));

        // Verify default stays on pyramid even when nvidia tiers exist, and opt-in selects nvfp8 / nvfp4 (with alias support)
        let mut pyr_f = File::create(dir.join("tiny-pyramid.gguf"))?;
        gguf_file::write(&mut pyr_f, &meta_refs, &[("token_embd.weight", &t)])?;
        drop(pyr_f);
        let mut nv8_f = File::create(dir.join("tiny-nvfp8.gguf"))?;
        gguf_file::write(&mut nv8_f, &meta_refs, &[("token_embd.weight", &t)])?;
        drop(nv8_f);
        std::fs::write(dir.join("tiny-nvfp8.safetensors"), b"{}")?;
        let mut nv4_f = File::create(dir.join("tiny-nvfp4.gguf"))?;
        gguf_file::write(&mut nv4_f, &meta_refs, &[("token_embd.weight", &t)])?;
        drop(nv4_f);
        std::fs::write(dir.join("tiny-nvfp4.safetensors"), b"{}")?;
        std::fs::write(
            dir.join("active.json"),
            serde_json::json!({
                "model": "tiny",
                "active": "q8",
                "file": "tiny-q8.gguf",
                "mmproj": "mmproj-tiny-bf16.gguf",
                "pyramid": {
                    "plan": "zoro-safe",
                    "file": "tiny-pyramid.gguf",
                    "recipe": 6
                },
                "nvidia": {
                    "nvfp8": {
                        "plan": "zoro-nvfp8",
                        "file": "tiny-nvfp8.gguf",
                        "sidecar": "tiny-nvfp8.safetensors",
                        "mmproj": "mmproj-tiny-bf16.gguf"
                    },
                    "nvfp4": {
                        "plan": "zoro-nvfp4",
                        "file": "tiny-nvfp4.gguf",
                        "sidecar": "tiny-nvfp4.safetensors",
                        "mmproj": "mmproj-tiny-bf16.gguf"
                    }
                }
            })
            .to_string(),
        )?;
        let def = load_record_with(&dir, true, &Device::Cpu, None)?;
        assert_eq!(def.quant, "pyramid:zoro-safe");
        let n8 = load_record_with(&dir, true, &Device::Cpu, Some("hopper"))?;
        assert_eq!(n8.quant, "nvidia:nvfp8:zoro-nvfp8");
        assert_eq!(n8.sidecar, Some(dir.join("tiny-nvfp8.safetensors")));
        let n4 = load_record_with(&dir, true, &Device::Cpu, Some("nvfp4"))?;
        assert_eq!(n4.quant, "nvidia:nvfp4:zoro-nvfp4");
        assert_eq!(n4.sidecar, Some(dir.join("tiny-nvfp4.safetensors")));
        let n4_alias = load_record_with(&dir, true, &Device::Cpu, Some("blackwell"))?;
        assert_eq!(n4_alias.quant, "nvidia:nvfp4:zoro-nvfp4");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// 실제 모델 파일이 있을 때 확인합니다. `cargo test -- --ignored` 로 실행하세요.
    #[test]
    #[ignore]
    fn real_active_models_open() -> Result<()> {
        let zoro = load_active(&zorogravity_models::model_dir("zoro"))?;
        assert_eq!((zoro.architecture.as_str(), zoro.block_count, zoro.embedding_length), ("zoro", 32, 2560));
        let gocr = load_active(&zorogravity_models::model_dir("GravityOCR-KO"))?;
        assert!(matches!(gocr.architecture.as_str(), "GravityOCR-KO" | "gocr"));
        assert_eq!((gocr.block_count, gocr.embedding_length), (16, 1536));
        Ok(())
    }
}
