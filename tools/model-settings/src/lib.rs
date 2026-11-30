//! 모델 폴더 · 모델 목록 · 상태 · 삭제. logis-center 의 `utils/paths.rs`, `check_model_status`, `delete_all_models` 와 같은 방식입니다.
//!
//! - 공식 Hugging Face 원본(`trillionlabs/Zoro-1`, `trillionlabs/GravityOCR-KO`)을 `<모델>/bf16/` 에 먼저 내려받고,
//!   앱/런타임이 처음 쓸 때 또는 다운로드 직후 로컬에서 Q8_0 GGUF · BF16 mmproj 로 스트리밍 변환합니다 (`ai::prepare`).
//! - SigLIP 2 대신 `GravityOCR-KO` CogViT 14×14 격자에 증류한 경량 GLM-SigLiT 헤드(`siglit_head.safetensors`) 를 함께 씁니다.
//!
//! | OS | 위치 |
//! | --- | --- |
//! | Windows | `%LOCALAPPDATA%\zorogravity\models` |
//! | macOS | `~/Library/Application Support/zorogravity/models` |
//! | Linux | `$XDG_DATA_HOME/zorogravity/models` (없으면 `~/.local/share/zorogravity/models`) |

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

#[cfg(feature = "download")]
mod download;
#[cfg(feature = "download")]
pub use download::{download, Progress, MIRROR_ENV};

pub const APP_DIR: &str = "zorogravity";
pub const MODELS_DIR_ENV: &str = "ZOROGRAVITY_MODELS_DIR";
pub const ZORO_MODEL: &str = "zoro";
pub const GRAVITY_OCR_MODEL: &str = "GravityOCR-KO";
pub const GRAVITY_OCR_BASE_MODEL: &str = "GravityOCR";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub name: &'static str,
    pub bytes: u64,
}

const fn file(name: &'static str, bytes: u64) -> ModelFile {
    ModelFile { name, bytes }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelEntry {
    pub name: &'static str,
    pub label: &'static str,
    pub license: &'static str,
    pub repo: Option<&'static str>,
    pub files: &'static [ModelFile],
}

impl ModelEntry {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }
}

pub const CATALOG: [ModelEntry; 3] = [
    ModelEntry {
        name: ZORO_MODEL,
        label: "Zoro-1 판단 · 글쓰기",
        license: "Apache-2.0",
        repo: Some("trillionlabs/Zoro-1"),
        files: &[
            file("bf16/model-00000.safetensors", 528_545_176),
            file("bf16/model-00001.safetensors", 138_516_184),
            file("bf16/model-00002.safetensors", 1_270_159_488),
            file("bf16/model-00003.safetensors", 535_990_248),
            file("bf16/model-00004.safetensors", 535_192_320),
            file("bf16/model-00005.safetensors", 519_861_888),
            file("bf16/model-00006.safetensors", 504_134_672),
            file("bf16/model-00007.safetensors", 535_192_288),
            file("bf16/model-00008.safetensors", 498_951_056),
            file("bf16/model-00009.safetensors", 525_045_544),
            file("bf16/model-00010.safetensors", 451_698_984),
            file("bf16/model-00011.safetensors", 535_192_344),
            file("bf16/model-00012.safetensors", 519_861_920),
            file("bf16/model-00013.safetensors", 504_134_704),
            file("bf16/model-00014.safetensors", 535_192_344),
            file("bf16/model-00015.safetensors", 498_951_056),
            file("bf16/model-00016.safetensors", 440_759_416),
            file("bf16/model.safetensors.index.json", 56_758),
            file("bf16/decision_head.pt", 5_247_335),
            file("bf16/config.json", 2_876),
            file("bf16/tokenizer.json", 19_989_510),
            file("bf16/tokenizer_config.json", 1_172),
            file("bf16/block_diffusion.json", 34),
            file("bf16/generation_config.json", 134),
            file("bf16/preprocessor_config.json", 443),
            file("bf16/temperature.json", 30),
            file("bf16/chat_template.jinja", 7_816),
        ],
    },
    ModelEntry {
        name: GRAVITY_OCR_MODEL,
        label: "GravityOCR-KO 문서 인식 · 크롭",
        license: "MIT",
        repo: Some("trillionlabs/GravityOCR-KO"),
        files: &[
            file("bf16/model.safetensors", 2_214_202_856),
            file("bf16/config.json", 1_746),
            file("bf16/processor_config.json", 1_334),
            file("bf16/tokenizer.json", 6_838_959),
            file("bf16/tokenizer_config.json", 448),
            file("bf16/block_diffusion.json", 237),
            file("bf16/generation_config.json", 172),
            file("bf16/chat_template.jinja", 4_606),
        ],
    },
    ModelEntry {
        name: GRAVITY_OCR_BASE_MODEL,
        label: "GravityOCR 다국어 기반 OCR (선택 · Qntology/GravityOCR-gguf)",
        license: "MIT",
        repo: Some("trillionlabs/GravityOCR"),
        files: &[
            file("bf16/model.safetensors", 2_214_202_856),
            file("bf16/config.json", 1_769),
            file("bf16/processor_config.json", 1_334),
            file("bf16/tokenizer.json", 6_838_959),
            file("bf16/tokenizer_config.json", 369),
            file("bf16/block_diffusion.json", 237),
            file("bf16/generation_config.json", 173),
            file("bf16/chat_template.jinja", 4_606),
        ],
    },
];

pub fn canonical_name(name: &str) -> &str {
    if name == "gocr" {
        GRAVITY_OCR_MODEL
    } else {
        name
    }
}

pub fn entry(name: &str) -> Option<&'static ModelEntry> {
    let canon = canonical_name(name);
    CATALOG.iter().find(|e| e.name == canon)
}

pub fn app_dir() -> PathBuf {
    match dirs::data_local_dir() {
        Some(dir) => dir.join(APP_DIR),
        None => PathBuf::from("zorogravity-data"),
    }
}

pub fn models_dir() -> PathBuf {
    match std::env::var_os(MODELS_DIR_ENV) {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => app_dir().join("models"),
    }
}

pub fn model_dir(name: &str) -> PathBuf {
    models_dir().join(canonical_name(name))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    pub entry: &'static ModelEntry,
    pub installed: bool,
    pub bytes_on_disk: u64,
}

fn has_file(dir: &Path, name: &str) -> bool {
    fs::metadata(dir.join(name)).is_ok_and(|m| m.len() > 0)
}

/// 원본 BF16 파일(`bf16/`)이 모두 내려받아졌는지
pub fn originals_present(dir: &Path, entry: &ModelEntry) -> bool {
    entry.files.iter().all(|f| has_file(dir, f.name))
}

/// 로컬 가공 결과(GGUF · mmproj · tokenizer · active.json)가 모두 준비되어 실행 가능한지
pub fn runtime_ready(dir: &Path, entry: &ModelEntry) -> bool {
    let Ok(raw) = fs::read_to_string(dir.join("active.json")) else {
        return false;
    };
    let Ok(rec) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(file) = rec["file"].as_str() else {
        return false;
    };
    if !has_file(dir, file) || !has_file(dir, "tokenizer.json") {
        return false;
    }
    if let Some(mm) = rec["mmproj"].as_str() {
        if !has_file(dir, mm) {
            return false;
        }
    }
    if entry.name == ZORO_MODEL && !has_file(dir, "jev_head.safetensors") {
        return false;
    }
    true
}

fn installed(dir: &Path, entry: &ModelEntry) -> bool {
    runtime_ready(dir, entry)
}

fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok().map(|m| (e.path(), m)))
        .map(|(p, m)| if m.is_dir() { dir_bytes(&p) } else { m.len() })
        .sum()
}

pub fn status() -> Vec<ModelStatus> {
    CATALOG
        .iter()
        .map(|entry| {
            let dir = model_dir(entry.name);
            ModelStatus {
                entry,
                installed: installed(&dir, entry),
                bytes_on_disk: dir_bytes(&dir),
            }
        })
        .collect()
}

pub fn delete_model(name: &str) -> Result<()> {
    let Some(entry) = entry(name) else { bail!("모르는 모델입니다: {name}") };
    let dir = model_dir(entry.name);
    if dir.exists() {
        fs::remove_dir_all(&dir).with_context(|| format!("모델 폴더를 지울 수 없습니다: {}", dir.display()))?;
    }
    Ok(())
}

pub fn delete_all() -> Result<()> {
    CATALOG.iter().try_for_each(|e| delete_model(e.name))
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard};

    static ENV: Mutex<()> = Mutex::new(());

    pub struct TempModels {
        pub dir: PathBuf,
        _guard: MutexGuard<'static, ()>,
    }

    impl TempModels {
        pub fn new(tag: &str) -> Self {
            let guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
            let dir = std::env::temp_dir().join(format!("zorogravity-models-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::env::set_var(super::MODELS_DIR_ENV, &dir);
            Self { dir, _guard: guard }
        }

        pub fn path(&self) -> &Path {
            &self.dir
        }
    }

    impl Drop for TempModels {
        fn drop(&mut self) {
            std::env::remove_var(super::MODELS_DIR_ENV);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::TempModels;
    use super::*;

    fn fill_runtime(dir: &Path, name: &str) {
        fs::create_dir_all(dir).unwrap();
        let file = format!("{name}-q8.gguf");
        let mm = format!("mmproj-{name}-bf16.gguf");
        fs::write(dir.join(&file), b"gguf").unwrap();
        fs::write(dir.join(&mm), b"mmproj").unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        if name == ZORO_MODEL {
            fs::write(dir.join("jev_head.safetensors"), b"head").unwrap();
        }
        fs::write(
            dir.join("active.json"),
            serde_json::json!({ "model": name, "active": "q8", "file": file, "mmproj": mm }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn models_live_in_the_os_app_data_folder() {
        let dir = app_dir();
        assert_eq!(dir.file_name().unwrap(), APP_DIR);
        if let Some(base) = dirs::data_local_dir() {
            assert!(dir.starts_with(base));
        }
        #[cfg(windows)]
        assert!(dir.to_string_lossy().to_ascii_lowercase().contains("appdata"));
        #[cfg(target_os = "macos")]
        assert!(dir.to_string_lossy().contains("Application Support"));
    }

    #[test]
    fn the_environment_can_move_the_models_folder() {
        let t = TempModels::new("env");
        assert_eq!(models_dir(), t.path());
        assert_eq!(model_dir("zoro"), t.path().join("zoro"));
        assert_eq!(model_dir("GravityOCR-KO"), t.path().join("GravityOCR-KO"));
        assert_eq!(model_dir("gocr"), t.path().join("GravityOCR-KO"));
    }

    #[test]
    fn the_catalog_uses_upstream_originals_and_has_no_siglip2() {
        assert_eq!(entry("zoro").unwrap().repo, Some("trillionlabs/Zoro-1"));
        assert_eq!(entry("GravityOCR-KO").unwrap().repo, Some("trillionlabs/GravityOCR-KO"));
        assert_eq!(entry("GravityOCR").unwrap().repo, Some("trillionlabs/GravityOCR"));
        assert_eq!(entry("gocr").unwrap().name, GRAVITY_OCR_MODEL);
        assert_eq!(model_dir("GravityOCR"), models_dir().join("GravityOCR"));
        assert!(entry("siglip2").is_none());
        assert!(entry("없음").is_none());
        for e in CATALOG.iter() {
            assert!(e.files.iter().all(|f| f.name.starts_with("bf16/")), "{}", e.name);
            assert!(e.total_bytes() > 1_000_000_000);
        }
    }

    #[test]
    fn a_model_counts_as_installed_when_runtime_artifacts_are_ready() {
        let t = TempModels::new("status");
        let zoro = t.path().join("zoro");
        fs::create_dir_all(zoro.join("bf16")).unwrap();
        fs::write(zoro.join("bf16/config.json"), b"x").unwrap();
        assert!(!status()[0].installed);
        assert_eq!(status()[0].bytes_on_disk, 1);
        fill_runtime(&zoro, "zoro");
        assert!(status()[0].installed);

        let gocr = t.path().join(GRAVITY_OCR_MODEL);
        assert!(!status()[1].installed);
        fill_runtime(&gocr, GRAVITY_OCR_MODEL);
        assert!(status()[1].installed);
    }

    #[test]
    fn deleting_removes_only_known_model_folders() {
        let t = TempModels::new("delete");
        fs::create_dir_all(t.path().join("zoro")).unwrap();
        fs::write(t.path().join("zoro/a.gguf"), b"1").unwrap();
        fs::create_dir_all(t.path().join(GRAVITY_OCR_MODEL)).unwrap();
        fs::write(t.path().join(format!("{GRAVITY_OCR_MODEL}/b.gguf")), b"2").unwrap();
        fs::create_dir_all(t.path().join("my-notes")).unwrap();
        fs::write(t.path().join("my-notes/keep.txt"), b"3").unwrap();
        assert!(delete_model("..").is_err());
        assert!(delete_model("my-notes").is_err());
        delete_model("zoro").unwrap();
        assert!(!t.path().join("zoro").exists());
        assert!(t.path().join(GRAVITY_OCR_MODEL).exists());
        delete_model("zoro").unwrap();
        delete_all().unwrap();
        assert!(!t.path().join(GRAVITY_OCR_MODEL).exists());
        assert!(t.path().join("my-notes/keep.txt").exists());
    }
}
