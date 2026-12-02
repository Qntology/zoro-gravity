//! 포인터 판단 프로토콜 (도메인 독립 계층): 판단 질문을 프롬프트로 만들고, 백본의 은닉 상태를 `jev_head` 로 점수화합니다.
//!
//! 프롬프트는 명세 Part 6 의 표준 JSON (`zoro_jev_head_options` 배열) 을 그대로 쓰고, 채팅 턴 안에 넣습니다.
//! - 질의 h: 프롬프트 맨 끝(어시스턴트 턴이 열린 직후) 바이트를 덮는 토큰의 은닉 상태
//! - 선택지 e_i: 옵션 배열의 i 번째 코드를 닫는 따옴표를 덮는 토큰의 은닉 상태. 코드를 다 읽은 다음 토큰입니다.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::json;

use crate::jev_head::{JevHead, HIDDEN};
use zoro_runtime::trace;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointerPrompt {
    pub text: String,
    /// 질의 위치: 이 바이트를 덮는 토큰
    pub query_byte: usize,
    /// 선택지 i 의 위치: 이 바이트를 덮는 토큰 (코드를 닫는 따옴표)
    pub option_bytes: Vec<usize>,
}

fn json_string(s: &str) -> String {
    // 문자열 하나를 직렬화하는 일은 실패하지 않습니다.
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

impl PointerPrompt {
    /// 시스템 지시문 · 제목 · 사실 · 선택지 코드 배열로 포인터 프롬프트를 렌더링합니다.
    pub fn render_raw(system_prompt: &str, title: &str, facts: &[(&str, &str)], option_codes: &[&str]) -> Self {
        let mut text = String::new();
        text.push_str("<|im_start|>system\n");
        text.push_str(system_prompt);
        text.push_str("<|im_end|>\n<|im_start|>user\n");
        text.push_str("{\n  \"task\": ");
        text.push_str(&json_string(title));
        text.push_str(",\n  \"facts\": {");
        for (i, (k, v)) in facts.iter().enumerate() {
            if i > 0 {
                text.push_str(", ");
            }
            text.push_str(&json_string(k));
            text.push_str(": ");
            text.push_str(&json_string(v));
        }
        text.push_str("},\n  \"zoro_jev_head_options\": [");
        let mut option_bytes = Vec::with_capacity(option_codes.len());
        for (i, code) in option_codes.iter().enumerate() {
            if i > 0 {
                text.push_str(", ");
            }
            text.push('"');
            // 코드는 ASCII([A-Z0-9_]) 라서 이스케이프가 필요 없습니다.
            text.push_str(code);
            option_bytes.push(text.len());
            text.push('"');
        }
        text.push_str("]\n}<|im_end|>\n<|im_start|>assistant\n");
        let query_byte = text.len() - 1;
        Self { text, query_byte, option_bytes }
    }

    /// 사용자 턴(`<|im_start|>user\n`) 직후 바이트 위치. 멀티모달 소프트 토큰은 이 위치에 삽입하고,
    /// 뒤쪽 `query_byte` · `option_bytes` 토큰 인덱스를 확장된 길이만큼 이동합니다.
    pub fn user_prefix_byte(&self) -> Result<usize> {
        const MARKER: &str = "<|im_start|>user\n";
        let at = self.text.find(MARKER).context("포인터 프롬프트에 user 턴 표지가 없습니다")? + MARKER.len();
        if self.query_byte < at || self.option_bytes.iter().any(|&b| b < at) {
            bail!("포인터 위치가 user 턴 앞에 있습니다");
        }
        Ok(at)
    }
}

/// 포인터 판단에 함께 넣을 현장 음향 · 진동 파형 입력 (`fisher_stem` → `zoro_av_bridge`)
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSlotInput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// 특정 주파수 서브밴드 범위 `[lo, hi)` (예: 초음파 8~50 kHz `(4, 25)`). `None` 이면 전 대역.
    pub band_range: Option<(usize, usize)>,
    /// 시계열 쌍비교용 기준 창(예: 상류 설비 또는 직전 구간). 있으면 `slot 0` (기준) + `slot 1` (현재) 로 이어 넣습니다.
    pub reference_samples: Option<Vec<f32>>,
}

/// 포인터 판단에 함께 넣을 현장 이미지(게이지 · 열화상 · 스케일로그램 · 도면 크롭, `Zoro-1 mmproj`)
#[derive(Debug, Clone, PartialEq)]
pub struct VisionSlotInput {
    pub image: image::RgbImage,
    pub max_pixels: usize,
}

/// 포인터 판단용 멀티모달 보조 입력
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultimodalInput {
    pub vision: Option<VisionSlotInput>,
    pub audio: Option<AudioSlotInput>,
}

impl MultimodalInput {
    pub fn is_empty(&self) -> bool {
        self.vision.is_none() && self.audio.is_none()
    }
}

/// 백본이 돌려주는 은닉 상태 (최종 정규화 뒤, 각 2560 차원)
#[derive(Debug, Clone, PartialEq)]
pub struct PointerHidden {
    /// 질의 위치의 은닉 상태 (길이 2560)
    pub query: Vec<f32>,
    /// 선택지 위치의 은닉 상태 (행 우선, 길이 선택지 수 × 2560)
    pub options: Vec<f32>,
}

/// 프롬프트를 읽어 지정한 위치의 은닉 상태를 돌려주는 백본.
pub trait Backbone: Send + Sync {
    fn encode(&self, prompt: &PointerPrompt) -> Result<PointerHidden>;

    /// 비전 · 오디오 소프트 토큰을 포함한 멀티모달 포인터 인코딩.
    /// 반환의 `bool` 은 실제로 멀티모달 소프트 토큰을 주입했는지 여부이며, 사이드카 부재·워치독 폴백 시 `false` 로 텍스트 전용 결과를 냅니다.
    fn encode_multimodal(&self, prompt: &PointerPrompt, _mm: &MultimodalInput) -> Result<(PointerHidden, bool)> {
        Ok((self.encode(prompt)?, false))
    }
}

/// 백본 + `jev_head` (+ 선택적 합성 증류 멀티모달 `jev_av_head`) 로 만든 포인터 판단 모델
pub struct PointerModel {
    backbone: Box<dyn Backbone>,
    head: JevHead,
    av_head: Option<JevHead>,
}

impl PointerModel {
    pub fn new(backbone: Box<dyn Backbone>, head: JevHead) -> Self {
        Self { backbone, head, av_head: None }
    }

    pub fn with_av_head(mut self, head: JevHead) -> Self {
        self.av_head = Some(head);
        self
    }

    pub fn has_av_head(&self) -> bool {
        self.av_head.is_some()
    }

    /// 이미 렌더링된 포인터 프롬프트와 선택지 수만으로 확률을 계산합니다 (추적 기록 없음).
    pub fn score_prompt(&self, prompt: &PointerPrompt) -> Result<Vec<f32>> {
        if prompt.option_bytes.is_empty() {
            bail!("선택지가 없습니다");
        }
        let hidden = self.backbone.encode(prompt)?;
        if hidden.query.len() != HIDDEN {
            bail!("질의 은닉 상태 길이 {} != {HIDDEN}", hidden.query.len());
        }
        let expected = prompt.option_bytes.len() * HIDDEN;
        if hidden.options.len() != expected {
            bail!("선택지 은닉 상태 길이 {} != {expected}", hidden.options.len());
        }
        self.head.probabilities(&hidden.query, &hidden.options)
    }

    /// 멀티모달 입력이 있을 때 오디오·비전 소프트 토큰을 주입해 확률을 계산하고, 실제 멀티모달 사용 여부를 함께 돌려줍니다.
    pub fn score_prompt_multimodal(&self, prompt: &PointerPrompt, mm: &MultimodalInput) -> Result<(Vec<f32>, bool)> {
        if mm.is_empty() {
            return Ok((self.score_prompt(prompt)?, false));
        }
        if prompt.option_bytes.is_empty() {
            bail!("선택지가 없습니다");
        }
        let (hidden, used_mm) = self.backbone.encode_multimodal(prompt, mm)?;
        if hidden.query.len() != HIDDEN {
            bail!("질의 은닉 상태 길이 {} != {HIDDEN}", hidden.query.len());
        }
        let expected = prompt.option_bytes.len() * HIDDEN;
        if hidden.options.len() != expected {
            bail!("선택지 은닉 상태 길이 {} != {expected}", hidden.options.len());
        }
        let head = if used_mm { self.av_head.as_ref().unwrap_or(&self.head) } else { &self.head };
        Ok((head.probabilities(&hidden.query, &hidden.options)?, used_mm))
    }

    /// 도메인 판단 작업의 확률 분포를 계산하고 `trace::record` 에 남깁니다.
    pub fn probabilities_raw(&self, system_prompt: &str, title: &str, facts: &[(&str, &str)], option_codes: &[&str]) -> Result<Vec<f32>> {
        if option_codes.is_empty() {
            bail!("선택지가 없습니다");
        }
        let t = Instant::now();
        let prompt = PointerPrompt::render_raw(system_prompt, title, facts, option_codes);
        let probabilities = self.score_prompt(&prompt)?;
        if trace::enabled() {
            let facts_json: Vec<_> = facts.iter().map(|(k, v)| json!([k, v])).collect();
            trace::record(
                "zoro",
                "판단",
                t.elapsed().as_secs_f64() * 1e3,
                json!({ "task": title, "facts": facts_json, "options": option_codes, "probabilities": probabilities }),
            );
        }
        Ok(probabilities)
    }

    /// 멀티모달(오디오 · 비전) 보조 근거와 함께 포인터 확률 분포를 계산합니다.
    pub fn probabilities_multimodal(
        &self,
        system_prompt: &str,
        title: &str,
        facts: &[(&str, &str)],
        option_codes: &[&str],
        mm: &MultimodalInput,
    ) -> Result<(Vec<f32>, bool)> {
        if mm.is_empty() {
            return Ok((self.probabilities_raw(system_prompt, title, facts, option_codes)?, false));
        }
        if option_codes.is_empty() {
            bail!("선택지가 없습니다");
        }
        let t = Instant::now();
        let prompt = PointerPrompt::render_raw(system_prompt, title, facts, option_codes);
        let (probabilities, used_mm) = self.score_prompt_multimodal(&prompt, mm)?;
        if trace::enabled() {
            let facts_json: Vec<_> = facts.iter().map(|(k, v)| json!([k, v])).collect();
            trace::record(
                "zoro",
                if used_mm { "판단(AV)" } else { "판단(폴백)" },
                t.elapsed().as_secs_f64() * 1e3,
                json!({ "task": title, "facts": facts_json, "options": option_codes, "probabilities": probabilities, "multimodal": used_mm }),
            );
        }
        Ok((probabilities, used_mm))
    }
}
