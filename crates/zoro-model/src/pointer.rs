//! 포인터 판단 프로토콜 (도메인 독립 계층): 판단 질문을 프롬프트로 만들고, 백본의 은닉 상태를 `jev_head` 로 점수화합니다.
//!
//! 프롬프트는 명세 Part 6 의 표준 JSON (`zoro_jev_head_options` 배열) 을 그대로 쓰고, 채팅 턴 안에 넣습니다.
//! - 질의 h: 프롬프트 맨 끝(어시스턴트 턴이 열린 직후) 바이트를 덮는 토큰의 은닉 상태
//! - 선택지 e_i: 옵션 배열의 i 번째 코드를 닫는 따옴표를 덮는 토큰의 은닉 상태. 코드를 다 읽은 다음 토큰입니다.

use std::time::Instant;

use anyhow::{bail, Result};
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
}

/// 백본 + `jev_head` 로 만든 포인터 판단 모델
pub struct PointerModel {
    backbone: Box<dyn Backbone>,
    head: JevHead,
}

impl PointerModel {
    pub fn new(backbone: Box<dyn Backbone>, head: JevHead) -> Self {
        Self { backbone, head }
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
}
