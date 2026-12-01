//! 모델 글쓰기 추상화 (`TextWriter`) 및 문장 완결 절단 도우미.

use anyhow::Result;

/// 지시문과 입력을 받아 글을 쓰는 모델
pub trait TextWriter: Send + Sync {
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Result<String>;
}

/// 끝맺지 못한 글을 마지막으로 완성된 문장까지만 남깁니다. 숫자 안의 소수점에서는 끊지 않습니다.
pub fn through_last_sentence(text: &str) -> &str {
    let b = text.as_bytes();
    let end = (0..b.len())
        .rev()
        .find(|&i| matches!(b[i], b'.' | b'!' | b'?' | b'\n') && !(b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)));
    end.map_or("", |i| text[..=i].trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_off_text_keeps_only_finished_sentences() {
        assert_eq!(through_last_sentence("요건을 충족합니다. 계약 월세 500,000"), "요건을 충족합니다.");
        assert_eq!(through_last_sentence("비율은 3.5"), "");
        assert_eq!(through_last_sentence("요지: 소음\n요구: 방음"), "요지: 소음");
        assert_eq!(through_last_sentence("완성되지 못한 글"), "");
        assert_eq!(through_last_sentence(""), "");
    }
}
