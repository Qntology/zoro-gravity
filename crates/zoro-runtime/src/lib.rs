//! 공용 GPU/GGUF/양자화 런타임 (`zoro-runtime`).
//!
//! `zoro-gravity` 와 `blueprint-sandbox` 가 함께 쓰는 장치 선택 · 커널 자가 검증 · 가중치 상주 관리 ·
//! 주의 연산 · 추측 디코딩 · 토크나이저 · 출력 투영 잘라 내기 · 피라미드 양자화 런타임입니다.

pub mod accel;
pub mod attention;
pub mod bonsai;
pub mod env;
pub mod fused_attention;
pub mod gguf_model;
pub mod head;
pub mod kquant;
pub mod kv_turbo;
pub mod lora;
pub mod original;
pub mod prepare;
pub mod pyramid;
pub mod residency;
pub mod speculative;
pub mod tokenizer;
pub mod trace;
pub mod trim;
pub mod verify;
pub mod vision_prune;
pub mod weights;

/// 하위 호환 크레이트 별칭 (`blueprint_core::ai::device_*` 브리지 시험용)
#[doc(hidden)]
pub mod device_checks {
    use anyhow::Result;

    #[cfg(feature = "metal")]
    pub fn metal_is_refused() {
        crate::accel::check_metal_is_refused();
    }

    pub fn basic_ops() -> Result<()> {
        crate::attention::check_basic_ops()
    }

    pub fn flash_kv_and_fused_rope() -> Result<()> {
        crate::attention::check_flash_kv_and_fused_rope()
    }

    pub fn kv_fp8() -> Result<()> {
        crate::kv_turbo::check_fp8_matches_cpu()
    }

    pub fn residency_loading() -> Result<()> {
        crate::residency::check_loading_and_release()
    }
}
