//! GravityOCR-KO CogViT 14×14 특징 추출 · GLM-SigLiT 투영 · 자가 증류 전사 · 문구 평가 도구.
//!
//! 사용법:
//!   gocr_siglit_dump raw-grids <이미지 폴더> <최대 패치> <출력 폴더>
//!   gocr_siglit_dump list-raw <목록.json> <최대 패치> <출력 폴더>
//!   gocr_siglit_dump grids <이미지 폴더> <최대 패치> <head.safetensors|raw> <출력 폴더>
//!   gocr_siglit_dump token-embeds <문구.json> <출력.safetensors>
//!   gocr_siglit_dump self-distill <이미지 폴더> <출력.json> [최대 장수]
//!   gocr_siglit_dump eval-phrases <서식 폴더> <head.safetensors> <최대 패치>

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};
use candle_core::{DType, Tensor};
use image::RgbImage;
use serde::Deserialize;
use serde_json::json;
use zorogravity_core::ai::accel;
use zorogravity_core::ai::document::cut;
use zorogravity_core::ai::gocr::image::prepare as gocr_prepare;
use zorogravity_core::ai::gocr::siglit::SiglitHead;
use zorogravity_core::ai::gocr::{self, GocrInput, Strategy, EARLY_EXIT};
use zorogravity_core::ai::model_store::model_dir;
use zorogravity_core::ai::residency::{Budget, Residency};
use zorogravity_core::ai::siglip2::ink::{deskew, estimate_skew, InkPage};
use zorogravity_core::ai::siglip2::plan::{plan_unfiltered, PlanParams};
use zorogravity_core::ai::siglip2::probe::smooth;

fn write_f32(out: &mut impl Write, v: &[f32]) -> Result<()> {
    for x in v {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn collect_images(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png"))
        .collect();
    paths.sort();
    Ok(paths)
}

#[derive(Deserialize)]
struct ListItem {
    id: String,
    path: String,
}

fn open_rgb(path: &Path) -> Result<RgbImage> {
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    reader.no_limits();
    Ok(reader.decode()?.to_rgb8())
}

fn auc(pos: &[f32], neg: &[f32]) -> f32 {
    if pos.is_empty() || neg.is_empty() {
        return f32::NAN;
    }
    let mut all: Vec<(f32, bool)> = pos.iter().map(|&v| (v, true)).chain(neg.iter().map(|&v| (v, false))).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0f64;
    let mut i = 0usize;
    while i < all.len() {
        let mut j = i + 1;
        while j < all.len() && (all[j].0 - all[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for item in &all[i..j] {
            if item.1 {
                rank_sum += avg_rank;
            }
        }
        i = j;
    }
    let p = pos.len() as f64;
    let n = neg.len() as f64;
    ((rank_sum - p * (p + 1.0) / 2.0) / (p * n)) as f32
}

fn main() -> Result<()> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut custom_dir: Option<PathBuf> = None;
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--model-dir" {
            let val = raw_args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model-dir 뒤에 경로가 필요합니다"))?;
            custom_dir = Some(PathBuf::from(val));
            i += 2;
        } else if let Some(val) = raw_args[i].strip_prefix("--model-dir=") {
            custom_dir = Some(PathBuf::from(val));
            i += 1;
        } else {
            args.push(raw_args[i].clone());
            i += 1;
        }
    }
    let dir = custom_dir.unwrap_or_else(|| model_dir("GravityOCR-KO"));
    let device = accel::select_device()?;
    println!("장치 {}", accel::backend_name(&device));
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let engine = gocr::open(&dir, residency, 256, Strategy::Speculative { early_exit: Some(EARLY_EXIT) })?;

    match args.first().map(String::as_str) {
        Some("raw-grids") if args.len() == 4 => {
            let max: usize = args[2].parse()?;
            fs::create_dir_all(&args[3])?;
            let paths = collect_images(Path::new(&args[1]))?;
            let t = Instant::now();
            for chunk in paths.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|p| open_rgb(p)).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_raw_post_norm_grids(&refs, max)?;
                for (p, (rows, cols, _w, _h, feats)) in chunk.iter().zip(grids) {
                    let dim = feats.len() / (rows * cols);
                    let name = format!("{}.p{max}.raw.bin", p.file_stem().unwrap().to_string_lossy());
                    let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[3]).join(name))?);
                    for v in [rows, cols, dim] {
                        out.write_all(&(v as u32).to_le_bytes())?;
                    }
                    write_f32(&mut out, &feats)?;
                }
            }
            println!("{}장 raw-grids · 장당 {:.3} s", paths.len(), t.elapsed().as_secs_f64() / paths.len().max(1) as f64);
        }
        Some("list-raw") if args.len() == 4 => {
            let max: usize = args[2].parse()?;
            fs::create_dir_all(&args[3])?;
            let items: Vec<ListItem> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let t = Instant::now();
            for chunk in items.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|it| open_rgb(Path::new(&it.path))).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_raw_post_norm_grids(&refs, max)?;
                for (it, (rows, cols, _w, _h, feats)) in chunk.iter().zip(grids) {
                    let dim = feats.len() / (rows * cols);
                    let safe = it.id.replace(['/', '\\'], "_");
                    let name = format!("{safe}.p{max}.raw.bin");
                    let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[3]).join(name))?);
                    for v in [rows, cols, dim] {
                        out.write_all(&(v as u32).to_le_bytes())?;
                    }
                    write_f32(&mut out, &feats)?;
                }
            }
            println!("{}건 list-raw · 건당 {:.3} s", items.len(), t.elapsed().as_secs_f64() / items.len().max(1) as f64);
        }
        Some("grids") if args.len() == 5 => {
            let max: usize = args[2].parse()?;
            let head = if args[3] == "raw" { None } else { Some(SiglitHead::from_file(Path::new(&args[3]))?) };
            fs::create_dir_all(&args[4])?;
            let paths = collect_images(Path::new(&args[1]))?;
            let t = Instant::now();
            for chunk in paths.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|p| open_rgb(p)).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_vision_grids(&refs, max, head.as_ref())?;
                for (p, grid) in chunk.iter().zip(grids) {
                    let name = format!("{}.p{max}.bin", p.file_stem().unwrap().to_string_lossy());
                    let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[4]).join(name))?);
                    for v in [grid.rows, grid.cols, grid.dim] {
                        out.write_all(&(v as u32).to_le_bytes())?;
                    }
                    write_f32(&mut out, &grid.patches)?;
                    write_f32(&mut out, &grid.pooled)?;
                }
            }
            println!("{}장 grids · 장당 {:.3} s", paths.len(), t.elapsed().as_secs_f64() / paths.len().max(1) as f64);
        }
        Some("list-grids") if args.len() == 5 => {
            let max: usize = args[2].parse()?;
            let head = if args[3] == "raw" { None } else { Some(SiglitHead::from_file(Path::new(&args[3]))?) };
            fs::create_dir_all(&args[4])?;
            let items: Vec<ListItem> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let t = Instant::now();
            for chunk in items.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|it| open_rgb(Path::new(&it.path))).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_vision_grids(&refs, max, head.as_ref())?;
                for (it, grid) in chunk.iter().zip(grids) {
                    let safe = it.id.replace(['/', '\\'], "_");
                    let name = format!("{safe}.p{max}.bin");
                    let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[4]).join(name))?);
                    for v in [grid.rows, grid.cols, grid.dim] {
                        out.write_all(&(v as u32).to_le_bytes())?;
                    }
                    write_f32(&mut out, &grid.patches)?;
                    write_f32(&mut out, &grid.pooled)?;
                }
            }
            println!("{}건 list-grids · 건당 {:.3} s", items.len(), t.elapsed().as_secs_f64() / items.len().max(1) as f64);
        }
        Some("token-embeds") if args.len() == 3 => {
            let phrases: Vec<String> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let mut all_embeds = Vec::with_capacity(phrases.len());
            let mut meta = Vec::with_capacity(phrases.len());
            let mut offset = 0usize;
            for phrase in &phrases {
                let (ids, embeds) = engine.gather_phrase_token_embeds(phrase)?;
                let len = ids.len();
                all_embeds.push(embeds);
                meta.push(json!({ "phrase": phrase, "ids": ids, "start": offset, "len": len }));
                offset += len;
            }
            let cat = Tensor::cat(&all_embeds, 0)?.to_dtype(DType::F32)?;
            let mut map = HashMap::new();
            map.insert("embeds".to_string(), cat);
            let out_path = Path::new(&args[2]);
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            candle_core::safetensors::save(&map, out_path)?;
            let meta_path = format!("{}.ids.json", out_path.display());
            fs::write(&meta_path, serde_json::to_string(&meta)?)?;
            println!("{}개 문구 · 총 토큰 {}개 -> {}", phrases.len(), offset, out_path.display());
        }
        Some("self-distill") if args.len() == 3 || args.len() == 4 => {
            let paths = collect_images(Path::new(&args[1]))?;
            let limit: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(paths.len());
            let mut pages_out = Vec::new();
            let t = Instant::now();
            for p in paths.iter().take(limit) {
                let img = open_rgb(p)?;
                let gray = image::DynamicImage::ImageRgb8(img.clone()).to_luma8();
                let skew = estimate_skew(&gray);
                let straight = deskew(&img, skew);
                let sg = image::DynamicImage::ImageRgb8(straight.clone()).to_luma8();
                let ink = InkPage::new(&sg);
                let plan = plan_unfiltered(&ink, &PlanParams::default());
                let mut valid_boxes = Vec::new();
                let mut inputs = Vec::new();
                for c in &plan.crops {
                    if let Ok(image) = gocr_prepare(&cut(&straight, c.bbox, c.upscale), 14, 2) {
                        valid_boxes.push(c.bbox);
                        inputs.push(GocrInput::text(image));
                    }
                }
                let outputs = if inputs.is_empty() { Vec::new() } else { engine.recognize(&inputs)? };
                let crops: Vec<_> = valid_boxes
                    .into_iter()
                    .zip(outputs)
                    .map(|(bbox, o)| json!({ "bbox": [bbox.0, bbox.1, bbox.2, bbox.3], "text": o.text, "mean_confidence": o.mean_confidence }))
                    .collect();
                pages_out.push(json!({
                    "stem": p.file_stem().unwrap().to_string_lossy(),
                    "path": p.display().to_string(),
                    "skew": skew,
                    "width": straight.width(),
                    "height": straight.height(),
                    "crops": crops,
                }));
            }
            let out_path = Path::new(&args[2]);
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out_path, serde_json::to_string_pretty(&pages_out)?)?;
            println!("자가 증류 {}장 ({:.1} s) -> {}", pages_out.len(), t.elapsed().as_secs_f64(), out_path.display());
        }
        Some("eval-phrases") if args.len() == 4 => {
            let dir = Path::new(&args[1]);
            let head = SiglitHead::from_file(Path::new(&args[2]))?;
            let max: usize = args[3].parse()?;
            let classes = [
                ("form", "입력란 수기 기입 값"),
                ("sign", "서명 날인 도장"),
                ("table", "표 테이블"),
                ("title", "문서 제목 표제란"),
                ("guide", "고정 안내문 범례"),
            ];
            let phrases: Vec<String> = classes.iter().map(|(_, p)| (*p).to_string()).collect();
            let qvecs = engine.encode_siglit_phrases(&head, &phrases)?;
            let paths = collect_images(dir)?;
            let mut pos_raw: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut neg_raw: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut pos_sm: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut neg_sm: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            for chunk in paths.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|p| open_rgb(p)).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_vision_grids(&refs, max, Some(&head))?;
                for (p, grid) in chunk.iter().zip(grids) {
                    let gt_path = p.with_extension("json");
                    if !gt_path.exists() {
                        continue;
                    }
                    let gt: serde_json::Value = serde_json::from_str(&fs::read_to_string(gt_path)?)?;
                    let w = gt["width"].as_f64().unwrap_or(grid.width as f64);
                    let h = gt["height"].as_f64().unwrap_or(grid.height as f64);
                    let cw = w / grid.cols as f64;
                    let ch = h / grid.rows as f64;
                    let n = grid.len();
                    let mut labels = vec![vec![false; n]; classes.len()];
                    for g in gt["gt"].as_array().into_iter().flatten() {
                        let k = match g["kind"].as_str().unwrap_or("") {
                            "value" | "label" => 0,
                            "sign" => 1,
                            "table" => 2,
                            "title" => 3,
                            "guide" => 4,
                            _ => continue,
                        };
                        let bx = g["box"].as_array().unwrap();
                        let (x0, y0, x1, y1) = (bx[0].as_f64().unwrap(), bx[1].as_f64().unwrap(), bx[2].as_f64().unwrap(), bx[3].as_f64().unwrap());
                        for r in 0..grid.rows {
                            for c in 0..grid.cols {
                                let ox = (x1.min((c + 1) as f64 * cw) - x0.max(c as f64 * cw)).max(0.0);
                                let oy = (y1.min((r + 1) as f64 * ch) - y0.max(r as f64 * ch)).max(0.0);
                                if ox * oy / (cw * ch) >= 0.10 {
                                    labels[k][r * grid.cols + c] = true;
                                }
                            }
                        }
                    }
                    for k in 0..classes.len() {
                        let raw: Vec<f32> = (0..n).map(|i| grid.patch(i).iter().zip(&qvecs[k]).map(|(a, b)| a * b).sum()).collect();
                        let sm = smooth(&raw, grid.rows, grid.cols);
                        for i in 0..n {
                            if labels[k][i] {
                                pos_raw[k].push(raw[i]);
                                pos_sm[k].push(sm[i]);
                            } else {
                                neg_raw[k].push(raw[i]);
                                neg_sm[k].push(sm[i]);
                            }
                        }
                    }
                }
            }
            for k in 0..classes.len() {
                println!(
                    "  [{:<5}] '{}'  raw AUC={:.3}  smooth3x3 AUC={:.3}",
                    classes[k].0,
                    classes[k].1,
                    auc(&pos_raw[k], &neg_raw[k]),
                    auc(&pos_sm[k], &neg_sm[k])
                );
            }
        }
        Some("eval-multilingual") if args.len() == 4 => {
            let dir = Path::new(&args[1]);
            let head = SiglitHead::from_file(Path::new(&args[2]))?;
            let max: usize = args[3].parse()?;
            let sets: [(&str, [(&str, &str); 5]); 4] = [
                ("KO", [("form", "입력란 수기 기입 값"), ("sign", "서명 날인 도장"), ("table", "표 테이블"), ("title", "문서 제목 표제란"), ("guide", "고정 안내문 범례")]),
                ("EN", [("form", "form field value"), ("sign", "signature stamp seal"), ("table", "table of numbers"), ("title", "document title block"), ("guide", "fine print paragraph")]),
                ("EN-unseen", [("form", "filled entry box"), ("sign", "a red stamp seal"), ("table", "structured data grid"), ("title", "header title banner"), ("guide", "small disclaimer text")]),
                ("KO+EN-mix", [("form", "form 입력란 value 값"), ("sign", "signature 서명 stamp 도장"), ("table", "table 표 일람표"), ("title", "document title 문서 제목 표제란"), ("guide", "fine print 고정 안내문 notes")]),
            ];
            let paths = collect_images(dir)?;
            let mut grids_all = Vec::new();
            for chunk in paths.chunks(8) {
                let imgs: Vec<RgbImage> = chunk.iter().map(|p| open_rgb(p)).collect::<Result<_>>()?;
                let refs: Vec<&RgbImage> = imgs.iter().collect();
                let grids = engine.encode_vision_grids(&refs, max, Some(&head))?;
                grids_all.extend(chunk.iter().cloned().zip(grids));
            }
            for (tag, classes) in &sets {
                let phrases: Vec<String> = classes.iter().map(|(_, p)| (*p).to_string()).collect();
                let qvecs = engine.encode_siglit_phrases(&head, &phrases)?;
                let mut pos_raw: Vec<Vec<f32>> = vec![Vec::new(); 5];
                let mut neg_raw: Vec<Vec<f32>> = vec![Vec::new(); 5];
                let mut pos_sm: Vec<Vec<f32>> = vec![Vec::new(); 5];
                let mut neg_sm: Vec<Vec<f32>> = vec![Vec::new(); 5];
                for (p, grid) in &grids_all {
                    let gt_path = p.with_extension("json");
                    if !gt_path.exists() {
                        continue;
                    }
                    let gt: serde_json::Value = serde_json::from_str(&fs::read_to_string(gt_path)?)?;
                    let w = gt["width"].as_f64().unwrap_or(grid.width as f64);
                    let h = gt["height"].as_f64().unwrap_or(grid.height as f64);
                    let cw = w / grid.cols as f64;
                    let ch = h / grid.rows as f64;
                    let n = grid.len();
                    let mut labels = vec![vec![false; n]; 5];
                    for g in gt["gt"].as_array().into_iter().flatten() {
                        let k = match g["kind"].as_str().unwrap_or("") {
                            "value" | "label" => 0,
                            "sign" => 1,
                            "table" => 2,
                            "title" => 3,
                            "guide" => 4,
                            _ => continue,
                        };
                        let bx = g["box"].as_array().unwrap();
                        let (x0, y0, x1, y1) = (bx[0].as_f64().unwrap(), bx[1].as_f64().unwrap(), bx[2].as_f64().unwrap(), bx[3].as_f64().unwrap());
                        for r in 0..grid.rows {
                            for c in 0..grid.cols {
                                let ox = (x1.min((c + 1) as f64 * cw) - x0.max(c as f64 * cw)).max(0.0);
                                let oy = (y1.min((r + 1) as f64 * ch) - y0.max(r as f64 * ch)).max(0.0);
                                if ox * oy / (cw * ch) >= 0.10 {
                                    labels[k][r * grid.cols + c] = true;
                                }
                            }
                        }
                    }
                    for k in 0..5 {
                        let raw: Vec<f32> = (0..n).map(|i| grid.patch(i).iter().zip(&qvecs[k]).map(|(a, b)| a * b).sum()).collect();
                        let sm = smooth(&raw, grid.rows, grid.cols);
                        for i in 0..n {
                            if labels[k][i] {
                                pos_raw[k].push(raw[i]);
                                pos_sm[k].push(sm[i]);
                            } else {
                                neg_raw[k].push(raw[i]);
                                neg_sm[k].push(sm[i]);
                            }
                        }
                    }
                }
                let mut sum_sm = 0.0f32;
                let mut cnt = 0usize;
                let mut parts = Vec::new();
                for k in 0..5 {
                    let a_r = auc(&pos_raw[k], &neg_raw[k]);
                    let a_s = auc(&pos_sm[k], &neg_sm[k]);
                    if !a_s.is_nan() {
                        sum_sm += a_s;
                        cnt += 1;
                    }
                    parts.push(format!("{}:{:.3}/{:.3}", classes[k].0, a_r, a_s));
                }
                println!("  [{:<9}] mean_smooth={:.3} | {}", tag, sum_sm / cnt.max(1) as f32, parts.join(" "));
            }
        }
        Some("check-parity") if args.len() == 5 => {
            #[derive(Deserialize)]
            struct ParityFixture {
                page_id: String,
                rows: usize,
                cols: usize,
                patches_head: Vec<Vec<f32>>,
                pooled: Vec<f32>,
                phrases: Vec<String>,
                phrase_vecs: Vec<Vec<f32>>,
            }
            let pf: ParityFixture = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let head = SiglitHead::from_file(Path::new(&args[2]))?;
            let dir = Path::new(&args[3]);
            let max: usize = args[4].parse()?;
            let img_path = ["png", "jpg"]
                .iter()
                .map(|ext| dir.join(format!("{}.{ext}", pf.page_id)))
                .find(|p| p.exists())
                .ok_or_else(|| anyhow::anyhow!("이미지를 찾을 수 없습니다: {}", pf.page_id))?;
            let img = open_rgb(&img_path)?;
            let mut grids = engine.encode_vision_grids(&[&img], max, Some(&head))?;
            let grid = grids.pop().ok_or_else(|| anyhow::anyhow!("격자 결과 없음"))?;
            if (grid.rows, grid.cols) != (pf.rows, pf.cols) {
                bail!("격자 크기 불일치: rust=({},{}) vs py=({},{})", grid.rows, grid.cols, pf.rows, pf.cols);
            }
            let mut max_patch = 0.0f32;
            for (i, py_row) in pf.patches_head.iter().enumerate() {
                let r_row = grid.patch(i);
                for (j, &pv) in py_row.iter().enumerate() {
                    max_patch = max_patch.max((r_row[j] - pv).abs());
                }
            }
            let max_pooled = grid.pooled.iter().zip(&pf.pooled).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let qvecs = engine.encode_siglit_phrases(&head, &pf.phrases)?;
            let mut max_text = 0.0f32;
            for (rv, pv) in qvecs.iter().zip(&pf.phrase_vecs) {
                for (a, b) in rv.iter().zip(pv) {
                    max_text = max_text.max((a - b).abs());
                }
            }
            println!("[Parity] max_patch_diff={max_patch:.6e}  max_pooled_diff={max_pooled:.6e}  max_text_diff={max_text:.6e}");
            if max_patch > 1e-3 || max_pooled > 1e-3 || max_text > 1e-3 {
                bail!("PyTorch <-> Rust 동등성 오차가 1e-3 을 넘습니다");
            }
        }
        _ => bail!("사용법: gocr_siglit_dump raw-grids|list-raw|grids|list-grids|token-embeds|self-distill|eval-phrases|check-parity ..."),
    }
    accel::finish_process(&device, 0);
    Ok(())
}
