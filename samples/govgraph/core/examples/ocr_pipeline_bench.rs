//! Real-model GravityOCR / GLM-SigLiT end-to-end pipeline benchmark (speed + OCR accuracy).
//!
//! Example:
//!   $env:ZOROGRAVITY_MODELS_DIR="$env:LOCALAPPDATA\blueprint\models"
//!   $env:ZOROGRAVITY_DEVICE="vulkan"
//!   cargo run -p zorogravity-core --release --example ocr_pipeline_bench -- --model GravityOCR-KO --out out/bench.json

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use image::{open as open_image, RgbImage};
use serde::Deserialize;
use serde_json::json;
use zorogravity_core::ai::accel;
use zorogravity_core::ai::document::{cut, DocumentReader};
use zorogravity_core::ai::gocr::image::{prepare_ocr_crop, OcrTask};
use zorogravity_core::ai::gocr::{
    open_variant, text::profile, GocrInput, Strategy, Variant, EARLY_EXIT, TEXT_PROMPT,
};
use zorogravity_core::ai::model_store::models_dir;
use zorogravity_core::ai::residency::{Budget, Residency};

const MAX_TOKENS: usize = 1024;
const CROP_PAD_PX: u32 = 4;

#[derive(Deserialize)]
struct GtBox {
    kind: Option<String>,
    #[serde(rename = "box")]
    bbox: Vec<f64>,
    text: Option<String>,
}

#[derive(Deserialize)]
struct PageJson {
    #[serde(default)]
    doc: Option<String>,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    gt: Vec<GtBox>,
}

struct CropSample {
    fixture_dir: String,
    stem: String,
    kind: String,
    lang: String,
    gt_text: String,
    image: RgbImage,
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn flags(args: &[String], name: &str) -> Vec<String> {
    args.iter()
        .enumerate()
        .filter(|(_, a)| *a == name)
        .filter_map(|(i, _)| args.get(i + 1).cloned())
        .collect()
}

fn resolve_model_dir_named(root: &Path, name: &str) -> PathBuf {
    let direct = root.join(name);
    if direct.exists() {
        return direct;
    }
    if name.eq_ignore_ascii_case("GravityOCR-KO") {
        let alias = root.join("gocr");
        if alias.exists() {
            return alias;
        }
    }
    direct
}

fn find_image_for_stem(dir: &Path, stem: &str) -> Option<PathBuf> {
    for ext in ["png", "jpg", "jpeg"] {
        let p = dir.join(format!("{stem}.{ext}"));
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn norm_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.is_empty() {
        return bc.len();
    }
    if bc.is_empty() {
        return ac.len();
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut cur = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (cur[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bc.len()]
}

fn clamp_box(bbox: &[f64], w: u32, h: u32, pad: u32) -> Option<(u32, u32, u32, u32)> {
    if bbox.len() != 4 || w < 4 || h < 4 {
        return None;
    }
    let x0 = (bbox[0].floor() as i64 - pad as i64).clamp(0, (w - 2) as i64) as u32;
    let y0 = (bbox[1].floor() as i64 - pad as i64).clamp(0, (h - 2) as i64) as u32;
    let x1 = (bbox[2].ceil() as i64 + pad as i64).clamp((x0 + 2) as i64, w as i64) as u32;
    let y1 = (bbox[3].ceil() as i64 + pad as i64).clamp((y0 + 2) as i64, h as i64) as u32;
    if x1 > x0 + 1 && y1 > y0 + 1 {
        Some((x0, y0, x1, y1))
    } else {
        None
    }
}

fn load_pages_and_crops(
    fixture_dirs: &[PathBuf],
    kinds: &BTreeSet<String>,
    limit_pages_per_dir: usize,
    max_crops: usize,
) -> Result<(Vec<(String, RgbImage)>, Vec<CropSample>)> {
    let mut per_dir_pages: Vec<Vec<(String, RgbImage)>> = Vec::with_capacity(fixture_dirs.len());
    let mut crops = Vec::new();
    let per_dir_crop_cap = (max_crops / fixture_dirs.len().max(1)).max(1);
    for (dir_idx, dir) in fixture_dirs.iter().enumerate() {
        if !dir.exists() {
            bail!("fixture directory not found: {}", dir.display());
        }
        let mut jsons: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        jsons.sort();
        let mut loaded_pages = 0usize;
        let dir_crop_target = if dir_idx + 1 == fixture_dirs.len() {
            max_crops
        } else {
            (crops.len() + per_dir_crop_cap).min(max_crops)
        };
        let mut dir_pages = Vec::new();
        let dir_label = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("fixtures")
            .to_string();
        for jp in jsons {
            if loaded_pages >= limit_pages_per_dir {
                break;
            }
            let Some(stem) = jp.file_stem().and_then(|s| s.to_str()).map(str::to_string) else {
                continue;
            };
            let Some(img_path) = find_image_for_stem(dir, &stem) else {
                continue;
            };
            let parsed: PageJson = match serde_json::from_str(&fs::read_to_string(&jp)?) {
                Ok(p) => p,
                Err(_) => continue,
            };
            if parsed.gt.is_empty() {
                continue;
            }
            let rgb = open_image(&img_path)
                .with_context(|| format!("failed to open {}", img_path.display()))?
                .to_rgb8();
            let (w, h) = rgb.dimensions();
            loaded_pages += 1;
            let page_lang = parsed.lang.clone().unwrap_or_else(|| "ko".to_string());
            let _doc = parsed.doc.as_deref().unwrap_or("doc");
            if crops.len() < dir_crop_target {
                for g in &parsed.gt {
                    if crops.len() >= dir_crop_target {
                        break;
                    }
                    let kind = g.kind.as_deref().unwrap_or("value");
                    if !kinds.is_empty() && !kinds.contains(kind) {
                        continue;
                    }
                    let Some(gt_text) = g.text.as_deref().map(str::trim).filter(|t| !t.is_empty()) else {
                        continue;
                    };
                    let Some(bbox) = clamp_box(&g.bbox, w, h, CROP_PAD_PX) else {
                        continue;
                    };
                    crops.push(CropSample {
                        fixture_dir: dir_label.clone(),
                        stem: stem.clone(),
                        kind: kind.to_string(),
                        lang: page_lang.clone(),
                        gt_text: gt_text.to_string(),
                        image: cut(&rgb, bbox, 1.0),
                    });
                }
            }
            dir_pages.push((format!("{dir_label}/{stem}"), rgb));
        }
        per_dir_pages.push(dir_pages);
    }
    let mut pages = Vec::new();
    let max_len = per_dir_pages.iter().map(Vec::len).max().unwrap_or(0);
    for round in 0..max_len {
        for v in &per_dir_pages {
            if let Some(item) = v.get(round) {
                pages.push(item.clone());
            }
        }
    }
    Ok((pages, crops))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_name = flag(&args, "--model").unwrap_or_else(|| "GravityOCR-KO".to_string());
    let models_root = flag(&args, "--models-dir").map(PathBuf::from).unwrap_or_else(models_dir);
    let mut fixture_dirs: Vec<PathBuf> = flags(&args, "--fixtures").into_iter().map(PathBuf::from).collect();
    if fixture_dirs.is_empty() {
        fixture_dirs = vec![
            PathBuf::from("out/forms_test"),
            PathBuf::from("out/v4_rough_handwritten_eval"),
        ];
    }
    let kinds_str = flag(&args, "--kinds").unwrap_or_else(|| "value,title".to_string());
    let kinds: BTreeSet<String> = kinds_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let limit_pages: usize = flag(&args, "--limit-pages").and_then(|s| s.parse().ok()).unwrap_or(4);
    let max_crops: usize = flag(&args, "--max-crops").and_then(|s| s.parse().ok()).unwrap_or(24);
    let page_limit: usize = flag(&args, "--page-limit").and_then(|s| s.parse().ok()).unwrap_or(4);
    let mode = flag(&args, "--mode").unwrap_or_else(|| "both".to_string());
    let out_path = flag(&args, "--out");

    std::env::set_var("ZOROGRAVITY_OCR_MODEL", &model_name);
    let model_dir = resolve_model_dir_named(&models_root, &model_name);
    if !model_dir.exists() {
        bail!("model dir not found: {}", model_dir.display());
    }

    let device = accel::select_device()?;
    let backend = accel::backend_name(&device);
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let (pages, crops) = load_pages_and_crops(&fixture_dirs, &kinds, limit_pages, max_crops)?;
    if crops.is_empty() && mode != "page" {
        bail!("no crops collected from {:?}", fixture_dirs);
    }

    let mut crops_summary = json!(null);
    let mut crop_records = Vec::new();
    if mode == "crops" || mode == "both" {
        let _ = profile::take();
        let t_open = Instant::now();
        let engine = open_variant(
            &model_dir,
            residency.clone(),
            MAX_TOKENS,
            Strategy::Speculative { early_exit: Some(EARLY_EXIT) },
            Variant::Auto,
        )?;
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        let quant = engine.quant();
        let head_rows = engine.head_rows();
        let inputs: Vec<GocrInput> = crops
            .iter()
            .map(|c| {
                Ok(GocrInput::new(
                    prepare_ocr_crop(&c.image, 14, 2, OcrTask::Text)?,
                    TEXT_PROMPT,
                ))
            })
            .collect::<Result<_>>()?;
        let t_run = Instant::now();
        let outputs = engine.recognize(&inputs)?;
        let wall_ms = t_run.elapsed().as_secs_f64() * 1e3;
        let prof_arr = profile::take();

        let (mut vision_ms_sum, mut prefill_ms_sum, mut decode_ms_sum) = (0.0, 0.0, 0.0);
        let (mut total_tokens, mut total_image_tokens, mut total_drafts, mut total_verifies) = (0usize, 0usize, 0usize, 0usize);
        let (mut early_exits, mut truncated, mut exact_raw, mut exact_norm) = (0usize, 0usize, 0usize, 0usize);
        let (mut edit_raw, mut ref_chars_raw, mut edit_norm, mut ref_chars_norm) = (0usize, 0usize, 0usize, 0usize);

        for (c, o) in crops.iter().zip(&outputs) {
            vision_ms_sum += o.vision_ms;
            prefill_ms_sum += o.prefill_ms;
            decode_ms_sum += o.decode_ms;
            total_tokens += o.tokens.len();
            total_image_tokens += o.image_tokens;
            total_drafts += o.drafts;
            total_verifies += o.verifies;
            early_exits += usize::from(o.early_exit);
            truncated += usize::from(o.truncated);

            let gt_raw = c.gt_text.trim();
            let pred_raw = o.text.trim();
            let gt_n = norm_text(gt_raw);
            let pred_n = norm_text(pred_raw);
            if gt_raw == pred_raw {
                exact_raw += 1;
            }
            if gt_n == pred_n {
                exact_norm += 1;
            }
            let ed_r = levenshtein_chars(gt_raw, pred_raw);
            let ed_n = levenshtein_chars(&gt_n, &pred_n);
            edit_raw += ed_r;
            ref_chars_raw += gt_raw.chars().count();
            edit_norm += ed_n;
            ref_chars_norm += gt_n.chars().count();

            crop_records.push(json!({
                "fixture": c.fixture_dir,
                "stem": c.stem,
                "kind": c.kind,
                "lang": c.lang,
                "gt": gt_n,
                "pred": pred_n,
                "exact_norm": gt_n == pred_n,
                "edit_norm": ed_n,
                "tokens": o.tokens.len(),
                "image_tokens": o.image_tokens,
                "drafts": o.drafts,
                "verifies": o.verifies,
                "early_exit": o.early_exit,
                "truncated": o.truncated,
                "mean_conf": o.mean_confidence,
                "min_conf": o.min_confidence,
                "vision_ms": o.vision_ms,
                "prefill_ms": o.prefill_ms,
                "decode_ms": o.decode_ms,
            }));
        }

        let n = crops.len().max(1);
        let cer_raw = edit_raw as f64 / ref_chars_raw.max(1) as f64;
        let cer_norm = edit_norm as f64 / ref_chars_norm.max(1) as f64;
        let prof_map: serde_json::Map<String, serde_json::Value> = profile::NAMES
            .iter()
            .zip(prof_arr)
            .map(|(k, v)| (k.to_string(), json!(v)))
            .collect();
        crops_summary = json!({
            "model": model_name,
            "quant": quant,
            "head_rows": head_rows,
            "open_ms": open_ms,
            "count": crops.len(),
            "wall_ms": wall_ms,
            "vision_ms_sum": vision_ms_sum,
            "prefill_ms_sum": prefill_ms_sum,
            "decode_ms_sum": decode_ms_sum,
            "ms_per_crop": wall_ms / n as f64,
            "tok_per_s": if decode_ms_sum > 0.0 { total_tokens as f64 / (decode_ms_sum / 1e3) } else { 0.0 },
            "tokens": total_tokens,
            "image_tokens": total_image_tokens,
            "drafts": total_drafts,
            "verifies": total_verifies,
            "early_exits": early_exits,
            "truncated": truncated,
            "exact_raw": exact_raw,
            "exact_norm": exact_norm,
            "exact_norm_rate": exact_norm as f64 / n as f64,
            "cer_raw": cer_raw,
            "cer_norm": cer_norm,
            "profile_ms": if profile::on() { json!(prof_map) } else { json!(null) },
        });
        println!(
            "[BENCH crops] {backend} | {model_name} ({quant}, head={head_rows}) | {} crops | wall {:.1} ms (vis {:.1}, pre {:.1}, dec {:.1}) | {} tok ({:.1} tok/s) | exact_norm {}/{} | cer_norm {:.4}",
            crops.len(),
            wall_ms,
            vision_ms_sum,
            prefill_ms_sum,
            decode_ms_sum,
            total_tokens,
            if decode_ms_sum > 0.0 { total_tokens as f64 / (decode_ms_sum / 1e3) } else { 0.0 },
            exact_norm,
            crops.len(),
            cer_norm
        );
    }

    let mut page_summary = json!(null);
    if (mode == "page" || mode == "both") && !pages.is_empty() {
        let sub_pages: Vec<RgbImage> = pages.iter().take(page_limit).map(|(_, im)| im.clone()).collect();
        let names: Vec<&str> = pages.iter().take(page_limit).map(|(n, _)| n.as_str()).collect();
        let t_open = Instant::now();
        let reader = DocumentReader::open(&models_root, residency)?;
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        let t_run = Instant::now();
        let readings = reader.read_pages(&sub_pages)?;
        let wall_ms = t_run.elapsed().as_secs_f64() * 1e3;
        let layout_ms: f64 = readings.iter().map(|r| r.timings.layout_ms).sum();
        let siglit_ms: f64 = readings.iter().map(|r| r.timings.siglip2_ms).sum();
        let ocr_ms: f64 = readings.iter().map(|r| r.timings.ocr_ms).sum();
        let total_crops: usize = readings.iter().map(|r| r.crops.len()).sum();
        let total_tokens: usize = readings.iter().flat_map(|r| &r.crops).map(|c| c.output.tokens.len()).sum();
        let total_img_tokens: usize = readings.iter().flat_map(|r| &r.crops).map(|c| c.output.image_tokens).sum();
        let total_drafts: usize = readings.iter().flat_map(|r| &r.crops).map(|c| c.output.drafts).sum();
        let total_verifies: usize = readings.iter().flat_map(|r| &r.crops).map(|c| c.output.verifies).sum();
        page_summary = json!({
            "pages": names,
            "open_ms": open_ms,
            "wall_ms": wall_ms,
            "layout_ms": layout_ms,
            "siglit_ms": siglit_ms,
            "ocr_ms": ocr_ms,
            "crops": total_crops,
            "tokens": total_tokens,
            "image_tokens": total_img_tokens,
            "drafts": total_drafts,
            "verifies": total_verifies,
        });
        println!(
            "[BENCH page]  {backend} | {model_name} | {} pages ({total_crops} crops, {total_tokens} tok, {total_img_tokens} img_tok) | wall {wall_ms:.1} ms (layout {layout_ms:.1}, siglit {siglit_ms:.1}, ocr {ocr_ms:.1})",
            sub_pages.len()
        );
    }

    let report = json!({
        "backend": backend,
        "device": accel::device_label(&device),
        "model": model_name,
        "crops_summary": crops_summary,
        "page_summary": page_summary,
        "crops": crop_records,
    });
    if let Some(p) = out_path {
        let out = PathBuf::from(p);
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(&out, serde_json::to_string_pretty(&report)?)?;
        println!("[BENCH] saved -> {}", out.display());
    }
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}
