//! Offline Stage 2/3 oracle & student extractor, bit-parity verifier, and latency benchmark
//! for the 3-model synthetic multimodal distillation pipeline (`Zoro-1` + `FISHER` + `zoro_av_bridge`).
//!
//! Subcommands:
//!   parity   --fisher <st> [--bridge <st>] --wav <f32.bin> --sr <hz> [--band-lo L --band-hi H] [--out <json>]
//!   vision   --model-dir <zoro> --manifest <jsonl> --out <st> [--stats-out <json>]
//!   oracle   --model-dir <zoro> --manifest <jsonl> --out <st> [--stats-out <json>]
//!   student  --model-dir <zoro> --fisher <st> --bridge <st> --manifest <jsonl> [--vision-cache <st>] [--av-head <st>] --out <st> [--stats-out <json>]

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use serde::Deserialize;
use serde_json::json;

use zoro_model::av_bridge::AvBridge;
use zoro_model::fisher_stem::FisherStem;
use zoro_model::jev_head::{JevHead, HIDDEN};
use zoro_model::pointer::{AudioSlotInput, Backbone, MultimodalInput, PointerModel, PointerPrompt, VisionSlotInput};
use zoro_model::zoro::model::{rows_to_host, AudioSlot, GenerateOptions, ImageSlot, StreamMode, ZoroModel};
use zoro_model::zoro::vision::{self, MAX_PIXELS};
use zoro_model::zoro::ZoroBackbone;
use zoro_runtime::accel;
use zoro_runtime::prepare::{export_gguf_pyramid, export_gguf_variant};
use zoro_runtime::pyramid::{load_imatrix, zoro_plan};
use zoro_runtime::residency::{Budget, Residency};
use zoro_runtime::speculative::BlockDiffusion;
use zoro_runtime::tokenizer::{token_covering, ModelTokenizer};
use zoro_runtime::weights::WeightFile;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn req_arg(args: &[String], flag: &str) -> Result<String> {
    arg_val(args, flag).with_context(|| format!("필수 인자가 없습니다: {flag}"))
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("오디오 bin 을 읽을 수 없습니다: {}", path.display()))?;
    if !bytes.len().is_multiple_of(4) {
        bail!("{} 크기({}) 가 f32 (4B) 배수가 아닙니다", path.display(), bytes.len());
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn open_backbone(model_dir: &Path) -> Result<(&'static str, Device, ZoroBackbone)> {
    let device = accel::select_device()?;
    let backend = accel::backend_name(&device);
    let res = Residency::shared(device.clone(), Budget::auto(&device));
    let backbone = ZoroBackbone::open_variant(model_dir, res, StreamMode::Auto, false)?;
    Ok((backend, device, backbone))
}

fn cmd_parity(args: &[String]) -> Result<()> {
    let fisher_path = PathBuf::from(req_arg(args, "--fisher")?);
    let wav_path = PathBuf::from(req_arg(args, "--wav")?);
    let sr: u32 = req_arg(args, "--sr")?.parse()?;
    let band_range = match (arg_val(args, "--band-lo"), arg_val(args, "--band-hi")) {
        (Some(lo), Some(hi)) => Some((lo.parse()?, hi.parse()?)),
        _ => None,
    };
    let wav = read_f32_bin(&wav_path)?;
    let t0 = Instant::now();
    let stem = FisherStem::from_safetensors(&fisher_path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let out = stem.encode_waveform(&wav, sr, band_range)?;
    let fisher_ms = t1.elapsed().as_secs_f64() * 1e3;

    let bridge_res = if let Some(bpath) = arg_val(args, "--bridge") {
        let bridge = AvBridge::from_safetensors(Path::new(&bpath))?;
        let tb = Instant::now();
        let bout = bridge.encode_bands(&out.band_features, 0)?;
        let bridge_ms = tb.elapsed().as_secs_f64() * 1e3;
        Some((bout, bridge_ms))
    } else {
        None
    };

    let payload = json!({
        "load_ms": load_ms,
        "fisher_ms": fisher_ms,
        "sha256": out.sha256,
        "time_frames": out.time_frames,
        "freq_bins": out.freq_bins,
        "summary": out.summary,
        "bands": out.band_features.iter().map(|(b, v)| json!({"band": b, "vec": v})).collect::<Vec<_>>(),
        "bridge": bridge_res.as_ref().map(|(b, ms)| json!({
            "bridge_ms": ms,
            "num_tokens": b.num_tokens,
            "emb_768": b.emb_768,
            "emb_256": b.emb_256,
            "anomaly_score": b.anomaly_score,
            "spectral_residual": b.spectral_residual,
            "token_norm_range": b.token_norm_range,
            "soft_tokens": b.soft_tokens,
        })),
    });

    if let Some(out_path) = arg_val(args, "--out") {
        std::fs::write(&out_path, serde_json::to_vec(&payload)?)?;
    } else {
        println!("{}", serde_json::to_string(&payload)?);
    }
    Ok(())
}

#[derive(Deserialize)]
struct VisionRow {
    id: String,
    image_path: String,
    #[serde(default)]
    max_pixels: Option<usize>,
}

fn cmd_vision(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let manifest = PathBuf::from(req_arg(args, "--manifest")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let (backend, _dev, backbone) = open_backbone(&model_dir)?;
    let vcfg = backbone.model().vision_config()?;

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut times_ms = Vec::new();
    let f = BufReader::new(File::open(&manifest)?);
    for line in f.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: VisionRow = serde_json::from_str(&line)?;
        let img = image::open(&row.image_path)
            .with_context(|| format!("이미지 열기 실패: {}", row.image_path))?
            .to_rgb8();
        let prep = vision::prepare(&img, &vcfg, row.max_pixels.unwrap_or(MAX_PIXELS))?;
        let t0 = Instant::now();
        let vis_toks = backbone.model().encode_image(&prep)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let rows = (prep.grid_h / vcfg.merge) as i64;
        let cols = (prep.grid_w / vcfg.merge) as i64;
        tensors.insert(format!("{}.vision", row.id), vis_toks.to_dtype(DType::F32)?);
        tensors.insert(format!("{}.grid", row.id), Tensor::from_vec(vec![rows, cols], 2, &Device::Cpu)?);
    }
    candle_core::safetensors::save(&tensors, &out_path)?;
    let avg = if times_ms.is_empty() { 0.0 } else { times_ms.iter().sum::<f64>() / times_ms.len() as f64 };
    let stats = json!({ "backend": backend, "count": times_ms.len(), "avg_vision_ms": avg });
    if let Some(sp) = arg_val(args, "--stats-out") {
        std::fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }
    eprintln!("[vision] {backend}: {} images, avg {avg:.1} ms", times_ms.len());
    std::mem::forget(backbone);
    Ok(())
}

#[derive(Deserialize)]
struct OracleRow {
    id: String,
    system: String,
    title: String,
    facts: Vec<[String; 2]>,
    options: Vec<String>,
    symptom_phrase: String,
}

fn cmd_oracle(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let manifest = PathBuf::from(req_arg(args, "--manifest")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let (backend, _dev, backbone) = open_backbone(&model_dir)?;
    let head = JevHead::from_safetensors(&model_dir.join("jev_head.safetensors"))?;

    let mut rows = Vec::new();
    for line in BufReader::new(File::open(&manifest)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str::<OracleRow>(&line)?);
        }
    }

    // Measure Zoro-1 `token_embd.weight` RMS/L2 norm distribution across oracle phrases.
    let mut rms_vals = Vec::new();
    let mut norm_vals = Vec::new();
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut times_ms = Vec::new();

    for r in &rows {
        let fact_refs: Vec<(&str, &str)> = r.facts.iter().map(|kv| (kv[0].as_str(), kv[1].as_str())).collect();
        let opt_refs: Vec<&str> = r.options.iter().map(String::as_str).collect();
        let prompt = PointerPrompt::render_raw(&r.system, &r.title, &fact_refs, &opt_refs);
        let t0 = Instant::now();
        let hidden = backbone.encode(&prompt)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);

        let logits = head.scores(&hidden.query, &hidden.options)?;
        tensors.insert(format!("{}.h_q", r.id), Tensor::from_vec(hidden.query, HIDDEN, &Device::Cpu)?);
        tensors.insert(format!("{}.e_i", r.id), Tensor::from_vec(hidden.options, (opt_refs.len(), HIDDEN), &Device::Cpu)?);
        tensors.insert(format!("{}.logits", r.id), Tensor::from_vec(logits, opt_refs.len(), &Device::Cpu)?);

        // Extract pooled token_embd vector for oracle symptom phrase.
        let pids = backbone.tokenizer().encode(&r.symptom_phrase)?.ids;
        if !pids.is_empty() {
            let emb = backbone.model().spec().file.gather_rows("token_embd.weight", &pids, &Device::Cpu)?;
            let embs = emb.to_vec2::<f32>()?;
            for row in &embs {
                let sq = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                rms_vals.push((sq / HIDDEN as f64).sqrt() as f32);
                norm_vals.push(sq.sqrt() as f32);
            }
            let mut mean = vec![0.0f32; HIDDEN];
            let inv = 1.0 / (embs.len() as f32);
            for row in &embs {
                for j in 0..HIDDEN {
                    mean[j] += row[j] * inv;
                }
            }
            tensors.insert(format!("{}.phrase_emb", r.id), Tensor::from_vec(mean, HIDDEN, &Device::Cpu)?);
        }
    }

    let rms_mean = if rms_vals.is_empty() { 0.02 } else { rms_vals.iter().sum::<f32>() / rms_vals.len() as f32 };
    let norm_mean = if norm_vals.is_empty() { 1.0 } else { norm_vals.iter().sum::<f32>() / norm_vals.len() as f32 };
    let norm_var = if norm_vals.is_empty() {
        0.1
    } else {
        norm_vals.iter().map(|&n| (n - norm_mean) * (n - norm_mean)).sum::<f32>() / (norm_vals.len() as f32)
    };
    tensors.insert("token_embd_rms_mean".into(), Tensor::from_vec(vec![rms_mean], 1, &Device::Cpu)?);
    tensors.insert("token_embd_norm_mean".into(), Tensor::from_vec(vec![norm_mean], 1, &Device::Cpu)?);
    tensors.insert("token_embd_norm_std".into(), Tensor::from_vec(vec![norm_var.sqrt()], 1, &Device::Cpu)?);

    candle_core::safetensors::save(&tensors, &out_path)?;
    let avg = if times_ms.is_empty() { 0.0 } else { times_ms.iter().sum::<f64>() / times_ms.len() as f64 };
    let stats = json!({
        "backend": backend,
        "count": rows.len(),
        "avg_oracle_ms": avg,
        "token_embd_rms_mean": rms_mean,
        "token_embd_norm_mean": norm_mean,
        "token_embd_norm_std": norm_var.sqrt(),
    });
    if let Some(sp) = arg_val(args, "--stats-out") {
        std::fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }
    eprintln!("[oracle] {backend}: {} samples, avg {avg:.1} ms, tok_rms {rms_mean:.5}, tok_l2 {norm_mean:.4}", rows.len());
    std::mem::forget((backbone, head));
    Ok(())
}

#[derive(Deserialize)]
struct StudentRow {
    id: String,
    system: String,
    title: String,
    facts: Vec<[String; 2]>,
    options: Vec<String>,
    #[serde(default)]
    image_id: Option<String>,
    #[serde(default)]
    image_path: Option<String>,
    #[serde(default)]
    wav_path: Option<String>,
    #[serde(default)]
    ref_wav_path: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    band_range: Option<[usize; 2]>,
    #[serde(default)]
    check_reversed: bool,
}

fn encode_student_one(
    backbone: &ZoroBackbone,
    stem: &FisherStem,
    bridge: &AvBridge,
    vision_cache: Option<&HashMap<String, Tensor>>,
    r: &StudentRow,
    options: &[String],
) -> Result<(Vec<f32>, Vec<f32>, f64, f64, f64, f64)> {
    let fact_refs: Vec<(&str, &str)> = r.facts.iter().map(|kv| (kv[0].as_str(), kv[1].as_str())).collect();
    let opt_refs: Vec<&str> = options.iter().map(String::as_str).collect();
    let prompt = PointerPrompt::render_raw(&r.system, &r.title, &fact_refs, &opt_refs);

    // If no vision_cache is given, exercise full end-to-end `ZoroBackbone::encode_multimodal` directly.
    if vision_cache.is_none() {
        let vision = if let Some(ip) = &r.image_path {
            Some(VisionSlotInput {
                image: image::open(ip)?.to_rgb8(),
                max_pixels: MAX_PIXELS,
            })
        } else {
            None
        };
        let audio = if let Some(wp) = &r.wav_path {
            Some(AudioSlotInput {
                samples: read_f32_bin(Path::new(wp))?,
                sample_rate: r.sample_rate.unwrap_or(100_000),
                band_range: r.band_range.map(|b| (b[0], b[1])),
                reference_samples: match &r.ref_wav_path {
                    Some(rp) => Some(read_f32_bin(Path::new(rp))?),
                    None => None,
                },
            })
        } else {
            None
        };
        let t0 = Instant::now();
        let (h, used_mm) = backbone.encode_multimodal(&prompt, &MultimodalInput { vision, audio })?;
        if !used_mm {
            bail!("학생 추론에서 멀티모달 폴백이 발생했습니다: {}", r.id);
        }
        return Ok((h.query, h.options, 0.0, 0.0, 0.0, t0.elapsed().as_secs_f64() * 1e3));
    }

    let vcache = vision_cache.unwrap();
    let split = prompt.user_prefix_byte()?;
    let prefix_ids = backbone.tokenizer().encode(&prompt.text[..split])?.ids;
    let body_enc = backbone.tokenizer().encode(&prompt.text[split..])?;
    let body_query = token_covering(&body_enc.offsets, prompt.query_byte - split).context("query_byte 범위 밖")?;
    let mut body_opts = Vec::with_capacity(prompt.option_bytes.len());
    for &b in &prompt.option_bytes {
        body_opts.push(token_covering(&body_enc.offsets, b - split).context("option_byte 범위 밖")?);
    }

    let mut ids = prefix_ids;
    let mut vis_owned: Option<(Tensor, ImageSlot)> = None;
    let t_vis = Instant::now();
    if let Some(iid) = &r.image_id {
        let vt = vcache.get(&format!("{iid}.vision")).with_context(|| format!("캐시 없음: {iid}.vision"))?.clone();
        let grid = vcache.get(&format!("{iid}.grid")).with_context(|| format!("캐시 없음: {iid}.grid"))?.to_vec1::<i64>()?;
        let slot = ImageSlot { at: ids.len() + 1, rows: grid[0] as usize, cols: grid[1] as usize };
        let vs = backbone.tokenizer().token_to_id("<|vision_start|>").context("<|vision_start|>")?;
        let vpad = backbone.tokenizer().token_to_id("<|image_pad|>").context("<|image_pad|>")?;
        let ve = backbone.tokenizer().token_to_id("<|vision_end|>").context("<|vision_end|>")?;
        ids.push(vs);
        ids.extend(std::iter::repeat_n(vpad, slot.tokens()));
        ids.push(ve);
        vis_owned = Some((vt, slot));
    }
    let vis_ms = t_vis.elapsed().as_secs_f64() * 1e3;

    let mut fisher_ms = 0.0;
    let mut bridge_ms = 0.0;
    let mut aud_owned: Option<(Tensor, AudioSlot)> = None;
    if let Some(wp) = &r.wav_path {
        let sr = r.sample_rate.unwrap_or(100_000);
        let br = r.band_range.map(|b| (b[0], b[1]));
        let wav = read_f32_bin(Path::new(wp))?;
        let tf = Instant::now();
        let cur = stem.encode_waveform(&wav, sr, br)?;
        let prev = match &r.ref_wav_path {
            Some(rp) => Some(stem.encode_waveform(&read_f32_bin(Path::new(rp))?, sr, br)?),
            None => None,
        };
        fisher_ms = tf.elapsed().as_secs_f64() * 1e3;

        let tb = Instant::now();
        let bout = match &prev {
            Some(p) => bridge.encode_pair(&p.band_features, &cur.band_features)?,
            None => bridge.encode_bands(&cur.band_features, 0)?,
        };
        bridge_ms = tb.elapsed().as_secs_f64() * 1e3;

        let slot = AudioSlot { at: ids.len() + 1, tokens: bout.num_tokens };
        let as_id = backbone.tokenizer().token_to_id("<|audio_start|>").context("<|audio_start|>")?;
        let apad = backbone.tokenizer().token_to_id("<|audio_pad|>").context("<|audio_pad|>")?;
        let ae_id = backbone.tokenizer().token_to_id("<|audio_end|>").context("<|audio_end|>")?;
        ids.push(as_id);
        ids.extend(std::iter::repeat_n(apad, bout.num_tokens));
        ids.push(ae_id);
        aud_owned = Some((Tensor::from_vec(bout.soft_tokens, (bout.num_tokens, HIDDEN), &Device::Cpu)?, slot));
    }

    let body_start = ids.len();
    ids.extend_from_slice(&body_enc.ids);
    let mut rows = vec![body_start + body_query];
    for ro in body_opts {
        rows.push(body_start + ro);
    }

    let tp = Instant::now();
    let hidden = backbone.model().hidden_states_preencoded(
        &ids,
        vis_owned.as_ref().map(|(t, s)| (t, *s)),
        aud_owned.as_ref().map(|(t, s)| (t, *s)),
    )?;
    let picked = rows_to_host(&hidden, &rows)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;
    let mut it = picked.into_iter();
    let q = it.next().unwrap();
    let e: Vec<f32> = it.flatten().collect();
    Ok((q, e, vis_ms, fisher_ms, bridge_ms, prefill_ms))
}

fn cmd_student(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let fisher_path = PathBuf::from(req_arg(args, "--fisher")?);
    let bridge_path = PathBuf::from(req_arg(args, "--bridge")?);
    let manifest = PathBuf::from(req_arg(args, "--manifest")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);

    let stem = Arc::new(FisherStem::from_safetensors(&fisher_path)?);
    let bridge = Arc::new(AvBridge::from_safetensors(&bridge_path)?);
    let (backend, _dev, mut backbone) = open_backbone(&model_dir)?;
    backbone = backbone.with_fisher_stem(Arc::clone(&stem)).with_av_bridge(Arc::clone(&bridge));

    let vision_cache = match arg_val(args, "--vision-cache") {
        Some(vp) => Some(candle_core::safetensors::load(vp, &Device::Cpu)?),
        None => None,
    };
    let head = match arg_val(args, "--av-head") {
        Some(hp) => Some(JevHead::from_safetensors_calibrated(Path::new(&hp))?),
        None => None,
    };
    let check_rev_all = args.iter().any(|a| a == "--check-reversed-all");

    let mut rows = Vec::new();
    for line in BufReader::new(File::open(&manifest)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str::<StudentRow>(&line)?);
        }
    }

    let mut tensors: HashMap<String, Tensor> = match arg_val(args, "--resume-cache") {
        Some(rp) => candle_core::safetensors::load(rp, &Device::Cpu)?,
        None => HashMap::new(),
    };
    let (mut sum_f, mut sum_b, mut sum_p) = (0.0, 0.0, 0.0);
    let mut fwd_timed = 0usize;
    let mut per_sample_logits = Vec::new();

    for r in &rows {
        let hq_key = format!("{}.h_q", r.id);
        let ei_key = format!("{}.e_i", r.id);
        let (hq, ei) = if let (Some(ht), Some(et)) = (tensors.get(&hq_key), tensors.get(&ei_key)) {
            (ht.to_vec1::<f32>()?, et.flatten_all()?.to_vec1::<f32>()?)
        } else {
            let (hq_new, ei_new, _vms, fms, bms, pms) =
                encode_student_one(&backbone, &stem, &bridge, vision_cache.as_ref(), r, &r.options)?;
            sum_f += fms;
            sum_b += bms;
            sum_p += pms;
            fwd_timed += 1;
            tensors.insert(hq_key, Tensor::from_vec(hq_new.clone(), HIDDEN, &Device::Cpu)?);
            tensors.insert(ei_key, Tensor::from_vec(ei_new.clone(), (r.options.len(), HIDDEN), &Device::Cpu)?);
            (hq_new, ei_new)
        };
        if let Some(h) = &head {
            let probs = h.probabilities(&hq, &ei)?;
            per_sample_logits.push(json!({ "id": r.id, "probs": probs }));
        }
        let hqr_key = format!("{}.h_q_rev", r.id);
        let eir_key = format!("{}.e_i_rev", r.id);
        if (r.check_reversed || check_rev_all) && !(tensors.contains_key(&hqr_key) && tensors.contains_key(&eir_key)) {
            let rev: Vec<String> = r.options.iter().rev().cloned().collect();
            let (hq_r, ei_r, _, _, _, _) = encode_student_one(&backbone, &stem, &bridge, vision_cache.as_ref(), r, &rev)?;
            tensors.insert(hqr_key, Tensor::from_vec(hq_r, HIDDEN, &Device::Cpu)?);
            tensors.insert(eir_key, Tensor::from_vec(ei_r, (rev.len(), HIDDEN), &Device::Cpu)?);
        }
    }

    // Score end-to-end un-cached sample if needed for real timing measurement via PointerModel::probabilities_multimodal
    let e2e_bench_ms = if !rows.is_empty() && vision_cache.is_none() {
        Some(sum_p / fwd_timed.max(1) as f64)
    } else {
        None
    };

    candle_core::safetensors::save(&tensors, &out_path)?;
    let n = fwd_timed.max(1) as f64;
    let stats = json!({
        "backend": backend,
        "count": rows.len(),
        "avg_fisher_ms": sum_f / n,
        "avg_bridge_ms": sum_b / n,
        "avg_prefill_ms": sum_p / n,
        "e2e_avg_ms": e2e_bench_ms,
        "scored": per_sample_logits,
    });
    if let Some(sp) = arg_val(args, "--stats-out") {
        std::fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }
    eprintln!(
        "[student] {backend}: {} samples, avg fisher {:.1} ms, bridge {:.2} ms, prefill {:.1} ms",
        rows.len(),
        sum_f / n,
        sum_b / n,
        sum_p / n
    );
    std::mem::forget((backbone, head));
    Ok(())
}

fn cmd_e2e_bench(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let fisher_path = PathBuf::from(req_arg(args, "--fisher")?);
    let bridge_path = PathBuf::from(req_arg(args, "--bridge")?);
    let av_head_path = PathBuf::from(req_arg(args, "--av-head")?);
    let manifest = PathBuf::from(req_arg(args, "--manifest")?);
    let limit: usize = arg_val(args, "--limit").and_then(|s| s.parse().ok()).unwrap_or(8);

    let stem = Arc::new(FisherStem::from_safetensors(&fisher_path)?);
    let bridge = Arc::new(AvBridge::from_safetensors(&bridge_path)?);
    let (backend, _dev, mut backbone) = open_backbone(&model_dir)?;
    backbone = backbone.with_fisher_stem(stem).with_av_bridge(bridge);
    let jev_head = JevHead::from_safetensors(&model_dir.join("jev_head.safetensors"))?;
    let av_head = JevHead::from_safetensors_calibrated(&av_head_path)?;
    let pm = PointerModel::new(Box::new(backbone), jev_head).with_av_head(av_head);

    let mut total_times = Vec::new();
    for line in BufReader::new(File::open(&manifest)?).lines().take(limit) {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: StudentRow = serde_json::from_str(&line)?;
        let facts: Vec<(&str, &str)> = r.facts.iter().map(|kv| (kv[0].as_str(), kv[1].as_str())).collect();
        let opts: Vec<&str> = r.options.iter().map(String::as_str).collect();
        let mm = MultimodalInput {
            vision: match &r.image_path {
                Some(ip) => Some(VisionSlotInput { image: image::open(ip)?.to_rgb8(), max_pixels: MAX_PIXELS }),
                None => None,
            },
            audio: match &r.wav_path {
                Some(wp) => Some(AudioSlotInput {
                    samples: read_f32_bin(Path::new(wp))?,
                    sample_rate: r.sample_rate.unwrap_or(100_000),
                    band_range: r.band_range.map(|b| (b[0], b[1])),
                    reference_samples: match &r.ref_wav_path {
                        Some(rp) => Some(read_f32_bin(Path::new(rp))?),
                        None => None,
                    },
                }),
                None => None,
            },
        };
        let t0 = Instant::now();
        let (probs, used_mm) = pm.probabilities_multimodal(&r.system, &r.title, &facts, &opts, &mm)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        total_times.push(ms);
        println!("e2e {}: used_mm={used_mm} ms={ms:.1} probs={probs:?}", r.id);
    }
    let avg = total_times.iter().sum::<f64>() / total_times.len().max(1) as f64;
    if let Some(sp) = arg_val(args, "--stats-out") {
        std::fs::write(sp, serde_json::to_string_pretty(&json!({"backend": backend, "count": total_times.len(), "avg_total_ms": avg, "times_ms": total_times}))?)?;
    }
    std::mem::forget(pm);
    Ok(())
}

fn cmd_quantize_gguf(args: &[String]) -> Result<()> {
    let bf16_dir = PathBuf::from(req_arg(args, "--bf16-dir")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let model_name = arg_val(args, "--model").unwrap_or_else(|| "zoro".into());
    let dtype_s = arg_val(args, "--dtype").unwrap_or_else(|| "q8".into());
    let t0 = Instant::now();
    let (bytes, stats) = if dtype_s.eq_ignore_ascii_case("pyramid") {
        let plan_name = arg_val(args, "--plan").unwrap_or_else(|| zoro_runtime::pyramid::DEFAULT_ZORO_PLAN.into());
        let plan = zoro_plan(&plan_name).with_context(|| format!("unknown zoro pyramid plan: {plan_name}"))?;
        let imatrix = match arg_val(args, "--imatrix") {
            Some(p) => Some(load_imatrix(Path::new(&p))?),
            None => None,
        };
        export_gguf_pyramid(&bf16_dir, &model_name, &out_path, &plan, imatrix.as_ref(), &mut |done, total, item| {
            if done == 0 || done == total {
                eprintln!("[quantize-gguf] {item}: {done}/{total}");
            }
        })?
    } else {
        let qtype = match dtype_s.to_ascii_lowercase().as_str() {
            "q8" | "q8_0" => GgmlDType::Q8_0,
            "q4" | "q4k" | "q4_k" => GgmlDType::Q4K,
            "q5" | "q5k" | "q5_k" => GgmlDType::Q5K,
            "q6" | "q6k" | "q6_k" => GgmlDType::Q6K,
            other => bail!("unsupported --dtype: {other}"),
        };
        export_gguf_variant(&bf16_dir, &model_name, &out_path, qtype, &mut |done, total, item| {
            if done == 0 || done == total {
                eprintln!("[quantize-gguf] {item}: {done}/{total}");
            }
        })?
    };
    let wf = WeightFile::open(&out_path)?;
    let tensor_count = wf.tensor_count();
    let elapsed_s = t0.elapsed().as_secs_f64();
    eprintln!("[quantize-gguf] verified {out_path:?} ({bytes} bytes, {tensor_count} tensors, {elapsed_s:.1}s)");
    if let Some(sp) = arg_val(args, "--stats-out") {
        std::fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct WriterPromptRow {
    prompt_ids: Vec<u32>,
    tokens: Vec<u32>,
    #[serde(default)]
    finished: Option<bool>,
    #[serde(default)]
    system: String,
    #[serde(default)]
    user: String,
}

fn cosine_and_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (x as f64, y as f64);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
        let d = xd - yd;
        diff2 += d * d;
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    let rel = (diff2 / nb.max(1e-30)).sqrt();
    (cos, rel)
}

fn cmd_verify_zoro(args: &[String]) -> Result<()> {
    let gguf_path = PathBuf::from(req_arg(args, "--gguf")?);
    let tok_path = PathBuf::from(req_arg(args, "--tokenizer")?);
    let prompts_path = PathBuf::from(req_arg(args, "--prompts")?);
    let limit: usize = arg_val(args, "--limit").and_then(|s| s.parse().ok()).unwrap_or(16);
    let gen_limit: usize = arg_val(args, "--gen-limit").and_then(|s| s.parse().ok()).unwrap_or(4);
    let max_tokens: usize = arg_val(args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(32);

    let device = accel::select_device()?;
    let backend = accel::backend_name(&device);
    let res = Residency::shared(device.clone(), Budget::auto(&device));
    let file = Arc::new(WeightFile::open(&gguf_path)?);
    let tokenizer = ModelTokenizer::from_file(&tok_path)?;
    let diffusion = BlockDiffusion::from_file(&file)?;
    let quant_label = file
        .meta_str("zorogravity.quant")
        .map(str::to_string)
        .unwrap_or_else(|_| "unknown".into());
    let tensor_count = file.tensor_count();
    let model = ZoroModel::new(file, res.clone(), StreamMode::Auto)?.with_diffusion(diffusion)?;
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .collect();
    let im_end = tokenizer.token_to_id("<|im_end|>").unwrap_or(0);

    let mut seen = std::collections::HashSet::new();
    let mut rows = Vec::new();
    for line in BufReader::new(File::open(&prompts_path)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: WriterPromptRow = serde_json::from_str(&line)?;
        if seen.insert((r.system.clone(), r.user.clone())) {
            rows.push(r);
            if rows.len() >= limit {
                break;
            }
        }
    }

    let mut nll_sum = 0.0f64;
    let mut nll_toks = 0usize;
    let mut all_finite = true;
    let mut total_score_ms = 0.0f64;
    let mut total_gen_decode_ms = 0.0f64;
    let mut total_gen_toks = 0usize;
    let mut records = Vec::with_capacity(rows.len());

    for (idx, r) in rows.iter().enumerate() {
        let mut target = r.tokens.clone();
        if r.finished == Some(true) && im_end != 0 {
            target.push(im_end);
        }
        let t0 = Instant::now();
        let scored = model.score_text(&r.prompt_ids, &target)?;
        let hidden_t = model.hidden_states(&r.prompt_ids)?;
        let last_row = hidden_t
            .narrow(0, r.prompt_ids.len() - 1, 1)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        total_score_ms += elapsed_ms;

        let hidden_finite = last_row.iter().all(|v| v.is_finite());
        let nll_finite = scored.iter().all(|(n, _)| n.is_finite());
        all_finite &= hidden_finite && nll_finite;

        let p_nll: f64 = scored.iter().map(|(n, _)| *n as f64).sum();
        nll_sum += p_nll;
        nll_toks += scored.len();
        let top1: Vec<u32> = scored.iter().map(|(_, id)| *id).collect();
        let matches = scored.iter().zip(&target).filter(|((_, pred), want)| pred == *want).count();

        let (gen_tokens, gen_text) = if idx < gen_limit {
            let spec = model.default_speculation();
            let gen = model.generate(&r.prompt_ids, &GenerateOptions::new(max_tokens, stop.clone()).with_speculation(spec))?;
            total_gen_decode_ms += gen.decode_ms;
            total_gen_toks += gen.tokens.len();
            let txt = tokenizer.decode(&gen.tokens)?;
            (Some(gen.tokens), Some(txt))
        } else {
            (None, None)
        };

        records.push(json!({
            "idx": idx,
            "prompt_nll": p_nll / scored.len().max(1) as f64,
            "tokens": scored.len(),
            "top1_target_match": matches,
            "top1": top1,
            "hidden": last_row,
            "hidden_finite": hidden_finite,
            "elapsed_ms": elapsed_ms,
            "gen_tokens": gen_tokens,
            "gen_text": gen_text,
        }));
    }

    let this_nll = nll_sum / nll_toks.max(1) as f64;
    let compare_summary = if let Some(cmp_path) = arg_val(args, "--compare") {
        let cmp_val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cmp_path)?)?;
        let cmp_recs = cmp_val["records"].as_array().context("--compare missing records")?;
        let (mut cos_sum, mut min_cos, mut rel_sum, mut max_rel, mut pairs) = (0.0f64, 1.0f64, 0.0f64, 0.0f64, 0usize);
        let (mut top1_agree, mut top1_total) = (0usize, 0usize);
        let (mut gen_tok_agree, mut gen_tok_total, mut gen_text_exact) = (0usize, 0usize, 0usize);
        for (a, b) in records.iter().zip(cmp_recs.iter()) {
            let ha: Vec<f32> = a["hidden"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let hb: Vec<f32> = b["hidden"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let (cos, rel) = cosine_and_rel(&ha, &hb);
            cos_sum += cos;
            min_cos = min_cos.min(cos);
            rel_sum += rel;
            max_rel = max_rel.max(rel);
            pairs += 1;

            for (ta, tb) in a["top1"].as_array().unwrap().iter().zip(b["top1"].as_array().unwrap().iter()) {
                top1_total += 1;
                if ta.as_u64() == tb.as_u64() {
                    top1_agree += 1;
                }
            }
            if let (Some(ga), Some(gb)) = (a["gen_tokens"].as_array(), b["gen_tokens"].as_array()) {
                for (xa, xb) in ga.iter().zip(gb.iter()) {
                    gen_tok_total += 1;
                    if xa.as_u64() == xb.as_u64() {
                        gen_tok_agree += 1;
                    }
                }
                if a["gen_text"].as_str() == b["gen_text"].as_str() {
                    gen_text_exact += 1;
                }
            }
        }
        let cmp_nll = cmp_val["nll"].as_f64().unwrap_or(0.0);
        Some(json!({
            "compare_quant": cmp_val["quant"],
            "compare_nll": cmp_nll,
            "this_nll": this_nll,
            "this_minus_compare_nll": this_nll - cmp_nll,
            "compare_minus_this_nll": cmp_nll - this_nll,
            "pairs": pairs,
            "mean_hidden_cos": cos_sum / pairs.max(1) as f64,
            "min_hidden_cos": min_cos,
            "mean_hidden_rel_err": rel_sum / pairs.max(1) as f64,
            "max_hidden_rel_err": max_rel,
            "top1_agree": top1_agree,
            "top1_total": top1_total,
            "top1_agree_rate": top1_agree as f64 / top1_total.max(1) as f64,
            "gen_tok_agree": gen_tok_agree,
            "gen_tok_total": gen_tok_total,
            "gen_text_exact": gen_text_exact,
        }))
    } else {
        None
    };

    let summary = json!({
        "backend": backend,
        "quant": quant_label,
        "tensors": tensor_count,
        "prompts": rows.len(),
        "tokens": nll_toks,
        "nll": this_nll,
        "all_finite": all_finite,
        "avg_score_prefill_ms": total_score_ms / rows.len().max(1) as f64,
        "gen_tokens": total_gen_toks,
        "gen_ms_per_token": if total_gen_toks > 0 { Some(total_gen_decode_ms / total_gen_toks as f64) } else { None },
        "comparison": compare_summary,
        "records": records,
    });

    if let Some(out) = arg_val(args, "--out") {
        std::fs::write(&out, serde_json::to_string_pretty(&summary)?)?;
    }
    eprintln!(
        "[verify-zoro] {backend} ({quant_label}): prompts={}, tokens={nll_toks}, nll={this_nll:.5}, finite={all_finite}, avg_ms={:.1}, gen_ms_tok={:?}",
        rows.len(),
        total_score_ms / rows.len().max(1) as f64,
        summary["gen_ms_per_token"]
    );
    if let Some(cmp) = summary["comparison"].as_object() {
        eprintln!(
            "[verify-zoro-cmp] mean_cos={:.6}, min_cos={:.6}, max_rel={:.5}, top1_agree={}/{} ({:.4}), cmp_minus_this_nll={:+.5}",
            cmp["mean_hidden_cos"].as_f64().unwrap_or(0.0),
            cmp["min_hidden_cos"].as_f64().unwrap_or(0.0),
            cmp["max_hidden_rel_err"].as_f64().unwrap_or(0.0),
            cmp["top1_agree"].as_u64().unwrap_or(0),
            cmp["top1_total"].as_u64().unwrap_or(0),
            cmp["top1_agree_rate"].as_f64().unwrap_or(0.0),
            cmp["compare_minus_this_nll"].as_f64().unwrap_or(0.0),
        );
    }
    std::mem::forget((model, res));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        bail!("usage: zoro_av_extract <parity|vision|oracle|student|e2e-bench|quantize-gguf|verify-zoro> ...");
    };
    let res = match cmd {
        "parity" => cmd_parity(&args[2..]),
        "vision" => cmd_vision(&args[2..]),
        "oracle" => cmd_oracle(&args[2..]),
        "student" => cmd_student(&args[2..]),
        "e2e-bench" => cmd_e2e_bench(&args[2..]),
        "quantize-gguf" => cmd_quantize_gguf(&args[2..]),
        "verify-zoro" => cmd_verify_zoro(&args[2..]),
        other => bail!("unknown subcommand: {other}"),
    };
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let _ = std::io::Write::flush(&mut std::io::stderr());
    res?;
    // Bypass Windows HIP/ROCm CRT teardown hang after outputs and handles are flushed.
    std::process::exit(0);
}
