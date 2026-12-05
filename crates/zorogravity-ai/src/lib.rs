//! ZORO-GRAVITY 통합 AI 엔진 파사드 (`zorogravity-ai`).
//!
//! `zoro-cpu-kernels`, `zoro-runtime`, `zoro-model`, `gravity-ocr` 네 라이브러리를
//! 하나의 진입점으로 재노출합니다.

pub use gravity_ocr;
pub use zoro_cpu_kernels;
pub use zoro_model;
pub use zoro_runtime;

pub use zoro_cpu_kernels as cpu_kernels;

pub use zoro_runtime::{
    accel, attention, bonsai, env, fused_attention, gguf_model, head, kquant, kv_turbo, lora, original, prepare, pyramid, residency,
    speculative, tokenizer, trace, trim, verify, vision_prune, weights,
};

pub use zoro_model::{av_bridge, fisher_stem, jev_head, pointer, writer, zoro};

pub use gravity_ocr::{gocr, ocr, resolve_ocr_dir, siglip2};

/// 하위 호환 장치 검증 브리지 (`blueprint-core` 등에서 동일 검증 재사용)
#[doc(hidden)]
pub mod device_checks {
    pub use gravity_ocr::device_checks as ocr;
    pub use zoro_model::device_checks as model;
    pub use zoro_runtime::device_checks as runtime;
}
