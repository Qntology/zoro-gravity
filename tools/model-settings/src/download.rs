//! 모델 다운로드. logis-center 의 `download_model` 과 같이 `.tmp` 로 받은 뒤 이름을 바꾸고, 진행률을 이벤트로 알립니다.
//! 공식 원본 파일은 `<모델>/bf16/` 에 저장되며, 원격 Hugging Face 경로에서는 `bf16/` 접두어를 뗍니다.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use ureq::Agent;

use crate::{entry, model_dir, originals_present, ModelEntry};

const HUB: &str = "https://huggingface.co";
pub const MIRROR_ENV: &str = "ZOROGRAVITY_MODEL_MIRROR";

const CHUNK: usize = 1 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Progress {
    pub model: &'static str,
    pub percent: u32,
    pub message: String,
}

fn remote_name(local: &str) -> &str {
    local.strip_prefix("bf16/").unwrap_or(local)
}

fn url(repo: &str, file: &str) -> String {
    let base = std::env::var(MIRROR_ENV).ok().filter(|m| !m.trim().is_empty()).unwrap_or_else(|| HUB.to_string());
    format!("{}/{repo}/resolve/main/{}", base.trim_end_matches('/'), remote_name(file))
}

fn content_range_total(value: &str) -> Option<u64> {
    value.rsplit('/').next()?.trim().parse().ok()
}

fn fetch(agent: &Agent, url: &str, tmp: &Path, on_bytes: &mut dyn FnMut(u64, Option<u64>)) -> Result<()> {
    if let Some(parent) = tmp.parent() {
        fs::create_dir_all(parent)?;
    }
    let have = fs::metadata(tmp).map_or(0, |m| m.len());
    let mut request = agent.get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = match request.call() {
        Err(ureq::Error::StatusCode(416)) => {
            fs::remove_file(tmp)?;
            return fetch(agent, url, tmp, on_bytes);
        }
        other => other.with_context(|| format!("다운로드 실패: {url}"))?,
    };
    let resumed = response.status() == 206;
    let total = if resumed {
        response.headers().get("content-range").and_then(|v| v.to_str().ok()).and_then(content_range_total)
    } else {
        response.body().content_length()
    };
    let mut out = OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(tmp)?;
    let mut written = if resumed { have } else { 0 };
    on_bytes(written, total);
    let mut body = response.into_body().into_reader();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = body.read(&mut buf).with_context(|| format!("연결이 끊겼습니다: {url}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        written += n as u64;
        on_bytes(written, total);
    }
    out.flush()?;
    match total {
        Some(total) if total != written => bail!("크기가 맞지 않습니다: {url} ({written} / {total} 바이트)"),
        _ => Ok(()),
    }
}

fn run(entry: &'static ModelEntry, repo: &str, on: &mut dyn FnMut(Progress)) -> Result<()> {
    let dir = model_dir(entry.name);
    fs::create_dir_all(&dir).with_context(|| format!("모델 폴더를 만들 수 없습니다: {}", dir.display()))?;
    if originals_present(&dir, entry) {
        on(Progress { model: entry.name, percent: 100, message: "원본 준비됨".to_string() });
        return Ok(());
    }
    let agent: Agent = Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .max_idle_connections(0)
        .max_idle_connections_per_host(0)
        .build()
        .into();
    let total = entry.total_bytes().max(1);
    let percent_at = |bytes: u64| ((bytes as f64 / total as f64) * 100.0).min(100.0) as u32;
    let mut done = 0u64;
    for file in entry.files {
        let path = dir.join(file.name);
        if fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            done += file.bytes;
            on(Progress { model: entry.name, percent: percent_at(done), message: format!("이미 있음: {}", file.name) });
            continue;
        }
        let link = url(repo, file.name);
        on(Progress { model: entry.name, percent: percent_at(done), message: format!("다운로드 중: {} ({link})", file.name) });
        let tmp = dir.join(format!("{}.tmp", file.name));
        let mut last = u32::MAX;
        fetch(&agent, &link, &tmp, &mut |bytes, size| {
            let part = match size {
                Some(size) if size > 0 => (bytes as f64 / size as f64).min(1.0),
                _ => 0.0,
            };
            let percent = percent_at(done + (file.bytes as f64 * part) as u64);
            if percent != last {
                last = percent;
                on(Progress { model: entry.name, percent, message: format!("다운로드 중: {}", file.name) });
            }
        })?;
        fs::rename(&tmp, &path).with_context(|| format!("파일을 옮길 수 없습니다: {}", path.display()))?;
        done += file.bytes;
    }
    on(Progress { model: entry.name, percent: 100, message: "원본 다운로드 완료".to_string() });
    Ok(())
}

/// 모델의 공식 원본(`bf16/`)을 내려받습니다. 끝날 때까지 돌아오지 않으므로 앱은 별도 스레드에서 부릅니다.
pub fn download(name: &str, on: &mut dyn FnMut(Progress)) -> Result<()> {
    let entry = entry(name).ok_or_else(|| anyhow!("모르는 모델입니다: {name}"))?;
    let Some(repo) = entry.repo else {
        bail!("{name} 은 내려받을 곳이 없습니다. 직접 변환해서 {} 에 넣으세요", model_dir(name).display());
    };
    run(entry, repo, on)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempModels;
    use crate::GRAVITY_OCR_MODEL;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    type Seen = Arc<Mutex<Vec<(String, Option<String>)>>>;

    struct Mirror {
        files: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        ignore_range: Arc<Mutex<bool>>,
        cut_at: Arc<Mutex<Option<usize>>>,
        silent_close: Arc<Mutex<bool>>,
        requests: Seen,
        base: String,
    }

    impl Mirror {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let m = Self {
                files: Arc::default(),
                ignore_range: Arc::default(),
                cut_at: Arc::default(),
                silent_close: Arc::default(),
                requests: Arc::default(),
                base,
            };
            let (files, ignore, cut, seen) = (m.files.clone(), m.ignore_range.clone(), m.cut_at.clone(), m.requests.clone());
            let silent = m.silent_close.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map_while(|l| l.ok());
                    let path = lines.next().unwrap_or_default().split(' ').nth(1).unwrap_or("").to_string();
                    let mut range = None;
                    for line in lines.by_ref() {
                        if line.is_empty() {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            range = v.trim_end_matches('-').parse::<usize>().ok();
                        }
                    }
                    seen.lock().unwrap().push((path.clone(), range.map(|r| r.to_string())));
                    let mut s = stream;
                    let body = files.lock().unwrap().get(&path).cloned();
                    let Some(body) = body else {
                        let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    };
                    let from = range.filter(|_| !*ignore.lock().unwrap());
                    if from.is_some_and(|f| f > body.len()) {
                        let _ = s.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let start = from.unwrap_or(0);
                    let head = match from {
                        Some(_) => format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len() - 1,
                            body.len(),
                            body.len() - start
                        ),
                        None => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()),
                    };
                    let head = if *silent.lock().unwrap() { head.replace("Connection: close\r\n", "") } else { head };
                    let _ = s.write_all(head.as_bytes());
                    let end = cut.lock().unwrap().take().map_or(body.len(), |c| c.min(body.len()));
                    let _ = s.write_all(&body[start..end.max(start)]);
                    if *silent.lock().unwrap() {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            });
            std::env::set_var(MIRROR_ENV, &m.base);
            m
        }

        fn add_model(&self, name: &str, size: usize) {
            let e = entry(name).unwrap();
            let mut files = self.files.lock().unwrap();
            for (i, f) in e.files.iter().enumerate() {
                let body: Vec<u8> = (0..size + i).map(|b| (b % 251) as u8).collect();
                files.insert(format!("/{}/resolve/main/{}", e.repo.unwrap(), remote_name(f.name)), body);
            }
        }
    }

    impl Drop for Mirror {
        fn drop(&mut self) {
            std::env::remove_var(MIRROR_ENV);
        }
    }

    fn collect(name: &str) -> (Result<()>, Vec<Progress>) {
        let mut seen = Vec::new();
        let result = download(name, &mut |p| seen.push(p));
        (result, seen)
    }

    #[test]
    fn links_point_at_the_hub_or_the_mirror() {
        let _t = TempModels::new("url");
        assert_eq!(url("trillionlabs/Zoro-1", "bf16/config.json"), "https://huggingface.co/trillionlabs/Zoro-1/resolve/main/config.json");
        std::env::set_var(MIRROR_ENV, "http://mirror.local/hf/");
        assert_eq!(url("a/b", "bf16/c.safetensors"), "http://mirror.local/hf/a/b/resolve/main/c.safetensors");
        std::env::remove_var(MIRROR_ENV);
    }

    #[test]
    fn reads_the_total_from_a_content_range() {
        assert_eq!(content_range_total("bytes 100-199/200"), Some(200));
        assert_eq!(content_range_total("bytes 0-1/*"), None);
    }

    #[test]
    fn downloads_every_file_and_reports_rising_progress() {
        let t = TempModels::new("ok");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 2048);
        let (result, seen) = collect(GRAVITY_OCR_MODEL);
        result.unwrap();
        let dir = t.path().join(GRAVITY_OCR_MODEL);
        for (i, f) in entry(GRAVITY_OCR_MODEL).unwrap().files.iter().enumerate() {
            assert_eq!(fs::metadata(dir.join(f.name)).unwrap().len(), 2048 + i as u64, "{}", f.name);
            assert!(!dir.join(format!("{}.tmp", f.name)).exists());
        }
        assert_eq!(seen.last().unwrap().percent, 100);
        assert!(seen.windows(2).all(|w| w[0].percent <= w[1].percent));
        assert!(originals_present(&dir, entry(GRAVITY_OCR_MODEL).unwrap()));
    }

    #[test]
    fn a_connection_closed_by_the_server_is_not_reused_for_the_next_file() {
        let _t = TempModels::new("close");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 1024);
        *mirror.silent_close.lock().unwrap() = true;
        collect(GRAVITY_OCR_MODEL).0.unwrap();
    }

    #[test]
    fn files_already_there_are_not_fetched_again() {
        let t = TempModels::new("skip");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 16);
        fs::create_dir_all(t.path().join(GRAVITY_OCR_MODEL).join("bf16")).unwrap();
        fs::write(t.path().join(GRAVITY_OCR_MODEL).join("bf16/model.safetensors"), b"kept").unwrap();
        collect(GRAVITY_OCR_MODEL).0.unwrap();
        assert_eq!(fs::read(t.path().join(GRAVITY_OCR_MODEL).join("bf16/model.safetensors")).unwrap(), b"kept");
        assert!(!mirror.requests.lock().unwrap().iter().any(|(p, _)| p.ends_with("model.safetensors")));
    }

    #[test]
    fn a_broken_connection_keeps_the_partial_file_and_the_next_run_resumes() {
        let t = TempModels::new("resume");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 4096);
        *mirror.cut_at.lock().unwrap() = Some(1000);
        let (result, _) = collect(GRAVITY_OCR_MODEL);
        assert!(result.is_err());
        let dir = t.path().join(GRAVITY_OCR_MODEL);
        assert!(!dir.join("bf16/model.safetensors").exists());
        assert_eq!(fs::metadata(dir.join("bf16/model.safetensors.tmp")).unwrap().len(), 1000);
        assert!(!originals_present(&dir, entry(GRAVITY_OCR_MODEL).unwrap()));

        collect(GRAVITY_OCR_MODEL).0.unwrap();
        let want: Vec<u8> = (0..4096).map(|b| (b % 251) as u8).collect();
        assert_eq!(fs::read(dir.join("bf16/model.safetensors")).unwrap(), want);
        let seen = mirror.requests.lock().unwrap();
        assert!(seen.iter().any(|(p, r)| p.ends_with("model.safetensors") && r.as_deref() == Some("1000")));
    }

    #[test]
    fn a_server_that_ignores_ranges_restarts_the_file() {
        let t = TempModels::new("restart");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 512);
        *mirror.ignore_range.lock().unwrap() = true;
        let dir = t.path().join(GRAVITY_OCR_MODEL).join("bf16");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.safetensors.tmp"), vec![0xAAu8; 100]).unwrap();
        collect(GRAVITY_OCR_MODEL).0.unwrap();
        let want: Vec<u8> = (0..512).map(|b| (b % 251) as u8).collect();
        assert_eq!(fs::read(dir.join("model.safetensors")).unwrap(), want);
    }

    #[test]
    fn a_partial_file_longer_than_the_source_restarts_from_zero() {
        let t = TempModels::new("416");
        let mirror = Mirror::start();
        mirror.add_model(GRAVITY_OCR_MODEL, 64);
        let dir = t.path().join(GRAVITY_OCR_MODEL).join("bf16");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.safetensors.tmp"), vec![0u8; 500]).unwrap();
        collect(GRAVITY_OCR_MODEL).0.unwrap();
        assert_eq!(fs::metadata(dir.join("model.safetensors")).unwrap().len(), 64);
    }

    #[test]
    fn a_missing_file_is_an_error_and_leaves_nothing_behind() {
        let t = TempModels::new("404");
        let _mirror = Mirror::start();
        let err = collect(GRAVITY_OCR_MODEL).0.unwrap_err();
        assert!(format!("{err:#}").contains("model.safetensors"), "{err:#}");
        assert!(!t.path().join(GRAVITY_OCR_MODEL).join("bf16/model.safetensors").exists());
    }

    #[test]
    fn unknown_names_are_refused() {
        let _t = TempModels::new("refuse");
        assert!(collect("모르는모델").0.is_err());
    }
}
