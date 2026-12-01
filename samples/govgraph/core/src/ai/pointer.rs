//! 민원 심사 포인터 판단 프로토콜.
//!
//! 프로토콜 타입(`PointerPrompt`, `PointerHidden`, `Backbone`, `PointerModel`)은 공용 `zoro_model::pointer` 에서 가져오고,
//! 여기서는 GovGraph 민원 심사용 [`SYSTEM_PROMPT`] 와 [`DecisionModel`] 구현만 둡니다.

use anyhow::Result;

use crate::decision::{DecisionModel, DecisionTask};

pub use zorogravity_ai::pointer::{Backbone, PointerHidden, PointerModel, PointerPrompt};

/// 시스템 지시문. 형식이 바뀌면 점수의 의미가 달라지므로 이곳 한 군데에만 둡니다.
pub const SYSTEM_PROMPT: &str = "행정 민원 심사 보조입니다. 사실을 보고 zoro_jev_head_options 중 하나를 고르세요.";

/// [`DecisionTask`] 를 GovGraph 포인터 프롬프트로 렌더링합니다.
pub fn render(task: &DecisionTask) -> PointerPrompt {
    let facts: Vec<(&str, &str)> = task.facts.iter().map(|f| (f.key.as_str(), f.value.as_str())).collect();
    let codes: Vec<&str> = task.options.iter().map(|o| o.code()).collect();
    PointerPrompt::render_raw(SYSTEM_PROMPT, &task.title, &facts, &codes)
}

impl DecisionModel for PointerModel {
    fn probabilities(&self, task: &DecisionTask) -> Result<Vec<f32>> {
        let facts: Vec<(&str, &str)> = task.facts.iter().map(|f| (f.key.as_str(), f.value.as_str())).collect();
        let codes: Vec<&str> = task.options.iter().map(|o| o.code()).collect();
        self.probabilities_raw(SYSTEM_PROMPT, &task.title, &facts, &codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::jev_head::{JevHead, HIDDEN, QK_DIM};
    use crate::decision::Fact;
    use crate::verdict::Verdict;
    use candle_core::{DType, Device, Tensor};

    fn task() -> DecisionTask {
        DecisionTask {
            title: "임차 요건 심사".into(),
            facts: vec![
                Fact::new("가까운 연결 경로", "있음 (1홉)"),
                Fact::new("메모", "따옴표 \" 와 줄바꿈\n포함"),
            ],
            options: vec![
                Verdict::G3EligibleNormal,
                Verdict::G3EligibleHomonymClear,
                Verdict::G3ViolationHighRisk,
            ],
        }
    }

    fn aligned_head() -> Result<JevHead> {
        let mut w = vec![0f32; QK_DIM * HIDDEN];
        for i in 0..QK_DIM {
            w[i * HIDDEN + i] = 1.0;
        }
        let proj = Tensor::from_vec(w, (QK_DIM, HIDDEN), &Device::Cpu)?;
        let zeros = Tensor::zeros(QK_DIM, DType::F32, &Device::Cpu)?;
        JevHead::from_tensors(proj.clone(), zeros.clone(), proj, zeros)
    }

    struct Scripted {
        prefer: usize,
    }

    impl Backbone for Scripted {
        fn encode(&self, prompt: &PointerPrompt) -> Result<PointerHidden> {
            let n = prompt.option_bytes.len();
            let mut query = vec![0f32; HIDDEN];
            query[3] = 8.0;
            let mut options = vec![0f32; n * HIDDEN];
            for i in 0..n {
                options[i * HIDDEN + if i == self.prefer { 3 } else { 10 }] = 8.0;
            }
            Ok(PointerHidden { query, options })
        }
    }

    struct WrongSize;

    impl Backbone for WrongSize {
        fn encode(&self, _prompt: &PointerPrompt) -> Result<PointerHidden> {
            Ok(PointerHidden { query: vec![0.0; HIDDEN], options: vec![0.0; HIDDEN] })
        }
    }

    #[test]
    fn option_positions_point_at_the_quote_closing_each_code() {
        let t = task();
        let p = render(&t);
        assert!(p.text.starts_with("<|im_start|>system\n"));
        assert!(p.text.ends_with("<|im_start|>assistant\n"));
        assert_eq!(p.query_byte, p.text.len() - 1);
        assert_eq!(p.option_bytes.len(), t.options.len());
        for (i, option) in t.options.iter().enumerate() {
            let end = p.option_bytes[i];
            assert!(p.text[..end].ends_with(option.code()), "선택지 {i}: {}", option.code());
            assert_eq!(&p.text[end..end + 1], "\"", "코드 바로 뒤의 닫는 따옴표를 가리켜야 합니다");
        }
        assert!(p.option_bytes.windows(2).all(|w| w[0] < w[1]), "선택지는 프롬프트 순서대로");
    }

    #[test]
    fn the_embedded_json_is_valid_and_keeps_facts_and_options() {
        let t = task();
        let p = render(&t);
        let start = p.text.find("<|im_start|>user\n").unwrap() + "<|im_start|>user\n".len();
        let end = p.text.find("<|im_end|>\n<|im_start|>assistant").unwrap();
        let json: serde_json::Value = serde_json::from_str(&p.text[start..end]).expect("JSON 이어야 합니다");
        assert_eq!(json["task"], "임차 요건 심사");
        assert_eq!(json["facts"]["메모"], "따옴표 \" 와 줄바꿈\n포함");
        let options: Vec<&str> = json["zoro_jev_head_options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(options, t.options.iter().map(|v| v.code()).collect::<Vec<_>>());
    }

    #[test]
    fn a_pointer_model_returns_probabilities_in_option_order() -> Result<()> {
        let t = task();
        for prefer in 0..t.options.len() {
            let model = PointerModel::new(Box::new(Scripted { prefer }), aligned_head()?);
            let p = model.probabilities(&t)?;
            assert_eq!(p.len(), t.options.len());
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let best = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
            assert_eq!(best, Some(prefer), "{p:?}");
        }
        Ok(())
    }

    #[test]
    fn wrong_sized_hidden_states_and_empty_options_are_errors() -> Result<()> {
        let model = PointerModel::new(Box::new(WrongSize), aligned_head()?);
        assert!(model.probabilities(&task()).is_err());
        let mut empty = task();
        empty.options.clear();
        assert!(model.probabilities(&empty).is_err());
        Ok(())
    }
}
