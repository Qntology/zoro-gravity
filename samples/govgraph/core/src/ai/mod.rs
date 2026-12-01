//! ZORO-GRAVITY 샘플 앱(GovGraph 민원 심사) 의 AI 연결 층.
//!
//! 공용 엔진(`zoro-model` · `gravity-ocr` · `zoro-runtime`)은 루트의 `crates/` 에서 가져오고,
//! 여기서는 민원 도메인 포인터(`pointer`) · 서류 판독기(`document`) · 런타임 초기화(`runtime`)만 연결합니다.

pub use zorogravity_ai::{
    accel, attention, bonsai, cpu_kernels, env, fused_attention, gguf_model, gocr, head, jev_head, kquant, kv_turbo,
    ocr, original, prepare, pyramid, residency, resolve_ocr_dir, siglip2, speculative, tokenizer, trace, trim, verify,
    vision_prune, weights, writer, zoro,
};

pub mod document;
pub mod pointer;
pub mod runtime;

/// 모델 폴더 위치 (`%LOCALAPPDATA%\zorogravity\models` 등). `zorogravity-models` 크레이트입니다.
pub use zorogravity_models as model_store;
