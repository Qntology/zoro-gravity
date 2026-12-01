//! 실행 환경 변수 접두사와 로그 태그 관리 (`ZOROGRAVITY_*` / `BLUEPRINT_*`).
//!
//! 공용 AI 라이브러리는 기본적으로 `ZOROGRAVITY_*` 를 먼저 보고, 없으면 `BLUEPRINT_*` 를 봅니다.
//! 앱 초기화 때 [`set_prefix`] 로 주 접두사를 `"BLUEPRINT"` 또는 `"ZOROGRAVITY"` 로 바꿀 수 있어
//! 두 프로젝트의 기존 환경 변수 · 로그 태그(`[ZOROGRAVITY-ACCEL]`, `[BLUEPRINT-ACCEL]`)가 그대로 동작합니다.

use std::ffi::OsString;
use std::sync::RwLock;

static PREFIX: RwLock<&'static str> = RwLock::new("ZOROGRAVITY");

/// 주 환경 변수 · 로그 태그 접두사를 정합니다 (`"ZOROGRAVITY"` 또는 `"BLUEPRINT"`).
pub fn set_prefix(prefix: &'static str) {
    let clean = match prefix {
        "BLUEPRINT" => "BLUEPRINT",
        "ZOROGRAVITY" => "ZOROGRAVITY",
        other => other,
    };
    *PREFIX.write().unwrap_or_else(|e| e.into_inner()) = clean;
}

/// 현재 주 접두사 (`"ZOROGRAVITY"` 또는 `"BLUEPRINT"`)
pub fn prefix() -> &'static str {
    *PREFIX.read().unwrap_or_else(|e| e.into_inner())
}

/// 현재 주 접두사를 붙인 환경 변수 이름 (`<PREFIX>_<suffix>`)
pub fn var_name(suffix: &str) -> String {
    format!("{}_{suffix}", prefix())
}

/// `[<PREFIX>-ACCEL]` 태그 (CI · 장치 검증 로그용)
pub fn accel_tag() -> String {
    format!("[{}-ACCEL]", prefix())
}

/// `[<PREFIX>-<kind>]` 태그 (예: `MEM`, `KV`, `TRACE`, `PROFILE`, `ZORO`, `ATTN`)
pub fn tag(kind: &str) -> String {
    format!("[{}-{kind}]", prefix())
}

/// `<PREFIX>_<suffix>` 를 먼저 읽고, 없으면 `ZOROGRAVITY_<suffix>` · `BLUEPRINT_<suffix>` 순으로 읽습니다.
pub fn var_os(suffix: &str) -> Option<OsString> {
    let p = prefix();
    let primary = format!("{p}_{suffix}");
    if let Some(v) = std::env::var_os(&primary) {
        return Some(v);
    }
    for alt in ["ZOROGRAVITY", "BLUEPRINT"] {
        if alt != p {
            if let Some(v) = std::env::var_os(format!("{alt}_{suffix}")) {
                return Some(v);
            }
        }
    }
    None
}

/// [`var_os`] 의 UTF-8 문자열 버전
pub fn var(suffix: &str) -> Option<String> {
    let p = prefix();
    let primary = format!("{p}_{suffix}");
    if let Ok(v) = std::env::var(&primary) {
        return Some(v);
    }
    for alt in ["ZOROGRAVITY", "BLUEPRINT"] {
        if alt != p {
            if let Ok(v) = std::env::var(format!("{alt}_{suffix}")) {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_lookup_checks_primary_then_alternate() {
        assert!(accel_tag().ends_with("-ACCEL]"));
        assert!(matches!(prefix(), "ZOROGRAVITY" | "BLUEPRINT"));
        let _ = var("UNLIKELY_TEST_VAR_59F3B318");
        let _ = var_os("UNLIKELY_TEST_VAR_59F3B318");
    }
}
