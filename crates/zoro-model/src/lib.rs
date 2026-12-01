//! Zoro-1 텍스트 · 멀티모달 백본, 신호 스템(FISHER), AV 브리지 및 JEV 포인터 판단 라이브러리 (`zoro-model`).

pub mod av_bridge;
pub mod fisher_stem;
pub mod jev_head;
pub mod pointer;
pub mod writer;
pub mod zoro;

/// 하위 호환 크레이트 별칭 (`blueprint_core::ai::device_*` 브리지 시험용)
#[doc(hidden)]
pub mod device_checks {
    pub fn text_matches_scalar_reference() {
        crate::zoro::model::check_text_matches_scalar_reference();
    }
}
