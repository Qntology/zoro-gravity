//! OCR 출력 후정규화 및 HTML 표 파서 (`minion` v4 `postfix.py` · `tables.py` 이식).
//!
//! - 수식(`is_formula`): `\mathrm{...}` 안에 한글·CJK·가나·키릴 문자가 들어 있으면 `pdflatex` 렌더링이 깨지므로 `\text{...}` 로 치환합니다.
//! - 표(`is_table`): HTML 셀(`<td>`/`<th>`) 안에 `$` 가 아직 없을 때만 `±`, `↓`, `×10-k`, `)↑`, 그리스 문자를 인라인 LaTeX 로 정규화합니다.
//! - `html_table_rows`: HTML 표 태그(`<table>`, `<tr>`, `<td>`, `<th>`)를 행×칸 2차원 문자열 벡터로 변환합니다 (빈 칸도 열 위치를 보존).

use std::env;

fn needs_text_macro(c: char) -> bool {
    matches!(
        c as u32,
        0x0400..=0x052F // Cyrillic
            | 0x1100..=0x11FF // Hangul Jamo
            | 0x3040..=0x30FF // Hiragana & Katakana
            | 0x3130..=0x318F // Hangul Compat Jamo
            | 0x4E00..=0x9FFF // CJK Unified
            | 0xAC00..=0xD7AF // Hangul Syllables
    )
}

fn fix_formula(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find("\\mathrm") {
        out.push_str(&rest[..idx]);
        let after_kw = &rest[idx + "\\mathrm".len()..];
        let trimmed = after_kw.trim_start();
        if let Some(body_start) = trimmed.strip_prefix('{') {
            if let Some(close) = body_start.find('}') {
                let body = &body_start[..close];
                if body.chars().any(needs_text_macro) {
                    out.push_str("\\text{");
                } else {
                    out.push_str("\\mathrm{");
                }
                out.push_str(body);
                out.push('}');
                rest = &body_start[close + 1..];
                continue;
            }
        }
        out.push_str("\\mathrm");
        rest = after_kw;
    }
    out.push_str(rest);
    out
}

fn greek_latex(c: char) -> Option<&'static str> {
    Some(match c {
        'α' => r"\alpha",
        'β' => r"\beta",
        'γ' => r"\gamma",
        'δ' => r"\delta",
        'ε' => r"\epsilon",
        'ζ' => r"\zeta",
        'η' => r"\eta",
        'θ' => r"\theta",
        'κ' => r"\kappa",
        'λ' => r"\lambda",
        'μ' => r"\mu",
        'ν' => r"\nu",
        'ξ' => r"\xi",
        'π' => r"\pi",
        'ρ' => r"\rho",
        'σ' => r"\sigma",
        'τ' => r"\tau",
        'φ' => r"\phi",
        'χ' => r"\chi",
        'ψ' => r"\psi",
        'ω' => r"\omega",
        'Γ' => r"\Gamma",
        'Δ' => r"\Delta",
        'Θ' => r"\Theta",
        'Λ' => r"\Lambda",
        'Σ' => r"\Sigma",
        'Φ' => r"\Phi",
        'Ψ' => r"\Psi",
        'Ω' => r"\Omega",
        _ => return None,
    })
}

fn replace_sci_unicode(input: &str) -> String {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0usize;
    let mut last_byte = 0usize;
    while i < chars.len() {
        let (b_start, c) = chars[i];
        if c.is_ascii_digit() {
            let mut j = i + 1;
            while j < chars.len() && chars[j].1.is_ascii_digit() {
                j += 1;
            }
            if j + 1 < chars.len() && chars[j].1 == '.' && chars[j + 1].1.is_ascii_digit() {
                j += 1;
                while j < chars.len() && chars[j].1.is_ascii_digit() {
                    j += 1;
                }
            }
            let mant_end = if j < chars.len() { chars[j].0 } else { input.len() };
            let mut k = j;
            while k < chars.len() && chars[k].1.is_whitespace() {
                k += 1;
            }
            if k < chars.len() && chars[k].1 == '×' {
                k += 1;
                while k < chars.len() && chars[k].1.is_whitespace() {
                    k += 1;
                }
                if k + 1 < chars.len() && chars[k].1 == '1' && chars[k + 1].1 == '0' {
                    k += 2;
                    while k < chars.len() && chars[k].1.is_whitespace() {
                        k += 1;
                    }
                    if k < chars.len() && matches!(chars[k].1, '-' | '−') {
                        k += 1;
                        while k < chars.len() && chars[k].1.is_whitespace() {
                            k += 1;
                        }
                        if k < chars.len() && chars[k].1.is_ascii_digit() {
                            let exp_start = chars[k].0;
                            while k < chars.len() && chars[k].1.is_ascii_digit() {
                                k += 1;
                            }
                            let exp_end = if k < chars.len() { chars[k].0 } else { input.len() };
                            out.push_str(&input[last_byte..b_start]);
                            out.push('$');
                            out.push_str(&input[b_start..mant_end]);
                            out.push_str(r" \times 10^{-");
                            out.push_str(&input[exp_start..exp_end]);
                            out.push_str("}$");
                            last_byte = exp_end;
                            i = k;
                            continue;
                        }
                    }
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out.push_str(&input[last_byte..]);
    out
}

fn replace_token_around(input: &str, needle: char, repl: &str, trim_after: bool) -> String {
    if !input.contains(needle) {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 16);
    let mut rest = input;
    while let Some(pos) = rest.find(needle) {
        let before = rest[..pos].trim_end();
        out.push_str(before);
        out.push_str(repl);
        let after = &rest[pos + needle.len_utf8()..];
        rest = if trim_after { after.trim_start() } else { after };
    }
    out.push_str(rest);
    out
}

fn replace_paren_up(input: &str) -> String {
    if !input.contains('↑') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 12);
    let mut rest = input;
    while let Some(pos) = rest.find('↑') {
        let before_trimmed = rest[..pos].trim_end();
        if before_trimmed.ends_with(')') {
            out.push_str(before_trimmed);
            out.push_str(" $\\uparrow$");
        } else {
            out.push_str(&rest[..pos]);
            out.push('↑');
        }
        rest = &rest[pos + '↑'.len_utf8()..];
    }
    out.push_str(rest);
    out
}

fn replace_greek(input: &str) -> String {
    let mut has_greek = false;
    for c in input.chars() {
        if greek_latex(c).is_some() {
            has_greek = true;
            break;
        }
    }
    if !has_greek {
        return input.to_string();
    }
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        let (_, c) = chars[i];
        if let Some(macro_name) = greek_latex(c) {
            let mut j = i + 1;
            let mut sub = String::new();
            while j < chars.len() && chars[j].1.is_ascii_digit() {
                sub.push(chars[j].1);
                j += 1;
            }
            out.push('$');
            out.push_str(macro_name);
            if !sub.is_empty() {
                out.push('_');
                out.push_str(&sub);
            }
            out.push('$');
            i = j;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

fn fix_cell(cell: &str) -> String {
    if cell.contains('$') {
        return cell.to_string();
    }
    let mut t = replace_token_around(cell, '±', " $\\pm$ ", true);
    if t.contains('↓') {
        t = replace_token_around(&t, '↓', " $\\downarrow$", false);
    }
    if t.contains('×') {
        t = replace_sci_unicode(&t);
    }
    if t.contains('↑') {
        t = replace_paren_up(&t);
    }
    t = replace_greek(&t);
    if t != cell {
        t.trim().to_string()
    } else {
        cell.to_string()
    }
}

fn fix_table(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    if !lower.contains("<t") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    while pos < s.len() {
        let rest_lower = &lower[pos..];
        let next_td = rest_lower.find("<td");
        let next_th = rest_lower.find("<th");
        let rel = match (next_td, next_th) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        let open_start = pos + rel;
        let is_th = rest_lower[rel..].starts_with("<th");
        let after_lt = &rest_lower[rel..];
        let Some(gt_rel) = after_lt.find('>') else { break };
        let body_start = open_start + gt_rel + 1;
        let close_pat = if is_th { "</th>" } else { "</td>" };
        let Some(close_rel) = lower[body_start..].find(close_pat) else {
            out.push_str(&s[pos..body_start]);
            pos = body_start;
            continue;
        };
        let close_start = body_start + close_rel;
        let close_end = close_start + close_pat.len();
        out.push_str(&s[pos..body_start]);
        out.push_str(&fix_cell(&s[body_start..close_start]));
        out.push_str(&s[close_start..close_end]);
        pos = close_end;
    }
    out.push_str(&s[pos..]);
    out
}

/// OCR 출력 문자열에 수식/표 후정규화를 적용합니다 (`BLUEPRINT_POSTFIX=0` 으로 끌 수 있음).
pub fn fix_ocr_output(text: &str, is_formula: bool, is_table: bool) -> String {
    if text.is_empty()
        || zoro_runtime::env::var("POSTFIX").is_some_and(|v| v == "0") || env::var("ZORO_POSTFIX").is_ok_and(|v| v == "0")
    {
        return text.to_string();
    }
    if is_formula {
        return fix_formula(text);
    }
    if is_table {
        return fix_table(text);
    }
    text.to_string()
}

/// HTML 표 태그(`<table>`, `<tr>`, `<td>`, `<th>`)를 행×칸 벡터로 파싱합니다.
pub fn html_table_rows(text: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut buf = String::new();
    let mut in_table = false;

    let push_cell = |buf: &mut String, row: &mut Vec<String>, force: bool| {
        let cell: String = buf.split_whitespace().collect::<Vec<_>>().join(" ");
        buf.clear();
        if !cell.is_empty() || force {
            row.push(cell);
        }
    };
    let push_row = |row: &mut Vec<String>, rows: &mut Vec<Vec<String>>| {
        if !row.is_empty() {
            rows.push(std::mem::take(row));
        }
    };

    let bytes = text.as_bytes();
    let mut at = 0usize;
    let mut scan = 0usize;
    while scan < bytes.len() {
        if bytes[scan] != b'<' {
            scan += 1;
            continue;
        }
        let Some(gt_rel) = text[scan..].find('>') else {
            break;
        };
        let tag_end = scan + gt_rel + 1;
        let inner = text[scan + 1..scan + gt_rel].trim();
        let (closing, rest) = if let Some(r) = inner.strip_prefix('/') {
            (true, r.trim_start())
        } else {
            (false, inner)
        };
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase();
        if name.is_empty() {
            scan += 1;
            continue;
        }

        let chunk = &text[at..scan];
        at = tag_end;
        scan = tag_end;
        if in_table {
            buf.push_str(chunk);
        } else {
            for (i, line) in chunk.split('\n').enumerate() {
                if i > 0 {
                    push_cell(&mut buf, &mut row, false);
                    push_row(&mut row, &mut rows);
                }
                buf.push_str(line);
            }
        }
        if matches!(name.as_str(), "td" | "th") {
            in_table = true;
            if closing {
                push_cell(&mut buf, &mut row, true);
            } else {
                push_cell(&mut buf, &mut row, false);
            }
        } else if matches!(name.as_str(), "table" | "tr" | "tbody" | "thead") {
            push_cell(&mut buf, &mut row, false);
            push_row(&mut row, &mut rows);
            in_table = !(closing && name == "table");
        }
    }

    for (i, line) in text[at..].split('\n').enumerate() {
        if i > 0 {
            push_cell(&mut buf, &mut row, false);
            push_row(&mut row, &mut rows);
        }
        buf.push_str(line);
    }
    push_cell(&mut buf, &mut row, false);
    push_row(&mut row, &mut rows);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formula_rewrites_non_latin_mathrm_only() {
        let s = r"y = \mathrm{합계} + \mathrm{ABC} + \mathrm {Давление}";
        let fixed = fix_ocr_output(s, true, false);
        assert_eq!(fixed, r"y = \text{합계} + \mathrm{ABC} + \text{Давление}");
    }

    #[test]
    fn table_normalizes_symbols_without_touching_existing_latex() {
        let s = "<table><tr><td>90.4 ± 1.0</td><td>5×10-5</td><td>Loss↓</td><td>Acc (%)↑</td><td>α1</td><td>$x ± y$</td></tr></table>";
        let fixed = fix_ocr_output(s, false, true);
        assert_eq!(
            fixed,
            r"<table><tr><td>90.4 $\pm$ 1.0</td><td>$5 \times 10^{-5}$</td><td>Loss $\downarrow$</td><td>Acc (%) $\uparrow$</td><td>$\alpha_1$</td><td>$x ± y$</td></tr></table>"
        );
    }

    #[test]
    fn html_table_rows_preserves_empty_cells() {
        let html = "<table><tr><th>항목</th><th>값</th><th>비고</th></tr><tr><td>수수료</td><td></td><td>면제</td></tr></table>";
        let rows = html_table_rows(html);
        assert_eq!(rows, vec![vec!["항목", "값", "비고"], vec!["수수료", "", "면제"]]);
    }
}
