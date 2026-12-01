//! GravityOCR / GravityOCR-KO 문서 OCR · CogViT+GLM-SigLiT 크롭 계획 라이브러리 (`gravity-ocr`).

pub mod gocr;
pub mod ocr;
pub mod siglip2;

use std::path::{Path, PathBuf};

/// OCR 모델 폴더 선택: `<PREFIX>_OCR_MODEL` (`GravityOCR` | `GravityOCR-KO` | `gocr`) 우선,
/// 없으면 `GravityOCR-KO` → `gocr` → `GravityOCR`.
pub fn resolve_ocr_dir(models_dir: &Path) -> PathBuf {
    if let Some(pref) = zoro_runtime::env::var("OCR_MODEL") {
        let p = pref.trim();
        if !p.is_empty() {
            let cand = models_dir.join(p);
            if cand.exists() {
                return cand;
            }
            if p.eq_ignore_ascii_case("GravityOCR-KO") {
                let alias = models_dir.join("gocr");
                if alias.exists() {
                    return alias;
                }
            }
        }
    }
    for name in ["GravityOCR-KO", "gocr", "GravityOCR"] {
        let cand = models_dir.join(name);
        if cand.exists() {
            return cand;
        }
    }
    models_dir.join("GravityOCR-KO")
}

/// 하위 호환 크레이트 별칭 (`blueprint_core::ai::device_*` 브리지 시험용)
#[doc(hidden)]
pub mod device_checks {
    use anyhow::Result;

    pub fn gocr_decoder_matches_cpu() -> Result<()> {
        crate::gocr::text::check_decoder_matches_cpu()
    }

    pub fn gocr_vision_matches_cpu() -> Result<()> {
        crate::gocr::vision::check_vision_matches_cpu()
    }

    pub fn siglip2_towers_match_cpu() -> Result<()> {
        crate::siglip2::check_towers_match_cpu()
    }
}
