//! siglip2 특징을 파일로 뽑습니다. 앵커 문구를 고를 때 GPU 없이 반복해서 분석하려고 씁니다.
//!
//!   siglip2_dump grids <이미지 폴더> <최대 패치> <출력 폴더>    페이지마다 <이름>.p<최대 패치>.bin
//!   siglip2_dump phrases <문구 파일> <출력.bin>                 한 줄에 문구 하나
//!
//! 파일 형식 (little endian): grids 는 u32 rows, cols, dim 뒤에 f32 patches[rows*cols*dim], pooled[dim].
//! phrases 는 u32 n, dim 뒤에 f32 vectors[n*dim].

use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use image::RgbImage;
use serde::Deserialize;
use zorogravity_core::ai::accel;
use zorogravity_core::ai::model_store::model_dir;
use zorogravity_core::ai::residency::{Budget, Residency};
use zorogravity_core::ai::siglip2::image::prepare;
use zorogravity_core::ai::siglip2::probe::smooth;
use zorogravity_core::ai::siglip2::Siglip2;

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

fn write_f32(out: &mut impl Write, v: &[f32]) -> Result<()> {
    for x in v {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let device = accel::select_device()?;
    println!("장치 {}", accel::backend_name(&device));
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let model = Siglip2::open(&model_dir("siglip2"), residency)?;
    match args.first().map(String::as_str) {
        Some("grids") if args.len() == 4 => {
            let max: usize = args[2].parse()?;
            fs::create_dir_all(&args[3])?;
            let mut paths: Vec<_> = fs::read_dir(&args[1])?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png"))
                .collect();
            paths.sort();
            let t = Instant::now();
            for p in &paths {
                let img = open_rgb(p)?;
                let input = prepare(&img, model.config().patch, max)?;
                let grid = model.encode_image(&input)?;
                let name = format!("{}.p{max}.bin", p.file_stem().unwrap().to_string_lossy());
                let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[3]).join(name))?);
                for v in [grid.rows, grid.cols, grid.dim] {
                    out.write_all(&(v as u32).to_le_bytes())?;
                }
                write_f32(&mut out, &grid.patches)?;
                write_f32(&mut out, &grid.pooled)?;
            }
            println!("{}장 · 장당 {:.3} s", paths.len(), t.elapsed().as_secs_f64() / paths.len().max(1) as f64);
        }
        Some("list-grids") if args.len() == 4 => {
            let max: usize = args[2].parse()?;
            fs::create_dir_all(&args[3])?;
            let items: Vec<ListItem> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let t = Instant::now();
            for chunk in items.chunks(8) {
                let inputs = chunk
                    .iter()
                    .map(|it| prepare(&open_rgb(Path::new(&it.path))?, model.config().patch, max))
                    .collect::<Result<Vec<_>>>()?;
                let grids = model.encode_images(&inputs)?;
                for (it, grid) in chunk.iter().zip(grids) {
                    let safe = it.id.replace(['/', '\\'], "_");
                    let name = format!("{safe}.p{max}.bin");
                    let mut out = std::io::BufWriter::new(fs::File::create(Path::new(&args[3]).join(name))?);
                    for v in [grid.rows, grid.cols, grid.dim] {
                        out.write_all(&(v as u32).to_le_bytes())?;
                    }
                    write_f32(&mut out, &grid.patches)?;
                    write_f32(&mut out, &grid.pooled)?;
                }
            }
            println!("{}건 list-grids · 건당 {:.3} s", items.len(), t.elapsed().as_secs_f64() / items.len().max(1) as f64);
        }
        Some("phrases") if args.len() == 3 => {
            let text = fs::read_to_string(&args[1])?;
            let phrases: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
            let t = Instant::now();
            let vectors = model.encode_phrases(&phrases)?;
            let mut out = std::io::BufWriter::new(fs::File::create(&args[2])?);
            out.write_all(&(phrases.len() as u32).to_le_bytes())?;
            out.write_all(&(model.config().dim() as u32).to_le_bytes())?;
            for v in &vectors {
                write_f32(&mut out, v)?;
            }
            println!("{}개 · {:.2} s", phrases.len(), t.elapsed().as_secs_f64());
        }
        Some("eval-phrases") if args.len() == 3 => {
            let dir = Path::new(&args[1]);
            let max: usize = args[2].parse()?;
            let classes = [
                ("form", "입력란 수기 기입 값"),
                ("sign", "서명 날인 도장"),
                ("table", "표 테이블"),
                ("title", "문서 제목 표제란"),
                ("guide", "고정 안내문 범례"),
            ];
            let phrases: Vec<String> = classes.iter().map(|(_, p)| (*p).to_string()).collect();
            let qvecs = model.encode_phrases(&phrases)?;
            let mut paths: Vec<_> = fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png"))
                .collect();
            paths.sort();
            let mut pos_raw: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut neg_raw: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut pos_sm: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            let mut neg_sm: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
            for chunk in paths.chunks(8) {
                let inputs = chunk.iter().map(|p| prepare(&open_rgb(p)?, model.config().patch, max)).collect::<Result<Vec<_>>>()?;
                let grids = model.encode_images(&inputs)?;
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
        Some("eval-multilingual") if args.len() == 3 => {
            let dir = Path::new(&args[1]);
            let max: usize = args[2].parse()?;
            let sets: [(&str, [(&str, &str); 5]); 4] = [
                ("KO", [("form", "입력란 수기 기입 값"), ("sign", "서명 날인 도장"), ("table", "표 테이블"), ("title", "문서 제목 표제란"), ("guide", "고정 안내문 범례")]),
                ("EN", [("form", "form field value"), ("sign", "signature stamp seal"), ("table", "table of numbers"), ("title", "document title block"), ("guide", "fine print paragraph")]),
                ("EN-unseen", [("form", "filled entry box"), ("sign", "a red stamp seal"), ("table", "structured data grid"), ("title", "header title banner"), ("guide", "small disclaimer text")]),
                ("KO+EN-mix", [("form", "form 입력란 value 값"), ("sign", "signature 서명 stamp 도장"), ("table", "table 표 일람표"), ("title", "document title 문서 제목 표제란"), ("guide", "fine print 고정 안내문 notes")]),
            ];
            let mut paths: Vec<_> = fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png"))
                .collect();
            paths.sort();
            let mut grids_all = Vec::new();
            for chunk in paths.chunks(8) {
                let inputs = chunk.iter().map(|p| prepare(&open_rgb(p)?, model.config().patch, max)).collect::<Result<Vec<_>>>()?;
                let grids = model.encode_images(&inputs)?;
                grids_all.extend(chunk.iter().cloned().zip(grids));
            }
            for (tag, classes) in &sets {
                let phrases: Vec<String> = classes.iter().map(|(_, p)| (*p).to_string()).collect();
                let qvecs = model.encode_phrases(&phrases)?;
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
        _ => bail!("사용법: siglip2_dump grids|list-grids|phrases|eval-phrases|eval-multilingual ..."),
    }
    accel::finish_process(&device, 0);
    Ok(())
}
