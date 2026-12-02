//! Ternary Bonsai calibration & verification driver (`bonsai_calib`).
//!
//! Subcommands:
//!   bonsai_calib pyramid <model_dir> <model_canon> <plan_name> [--imatrix <path>] [--out <dir>] [--corpus-dir <dir>]
//!   bonsai_calib build-nv <model_dir> <model_canon> <plan_name> [--imatrix <path>] [--merge-bonsai <bf16_st>] [--out <dir>] [--corpus-dir <dir>]
//!   bonsai_calib compress-sidecar <src_bf16_st> <dst_nvfp8_st>
//!   bonsai_calib zoro-boundary <model_dir> <dump_dir_or_file> <out_st> [--q8] [--add-masks] [--max-prompts N] [--boundaries 7,11,15,19,23,27,31] [--capture-inputs <inputs_st>]
//!   bonsai_calib zoro-pointer-hidden <model_dir> <pointer_jsonl> <out_st> [--q8] [--max-prompts N]
//!   bonsai_calib gocr-boundary <model_dir> <crops_dir> <out_st> [--q8] [--ref-tokens <ref_json>] [--limit N] [--boundaries 3,7,11,14,15] [--ko-focal] [--capture-inputs <inputs_st>]
//!   bonsai_calib zoro-verify <model_dir> <out_json> [--q8] [--gguf <path>] [--sidecar <st>] [--ref-json <q8_ref.json>] [--texts-dir <dir>]
//!   bonsai_calib verify-gocr <model_dir> <gguf> <mmproj> [--sidecar <st>] [--ref-gguf <q8>] [--ref-mmproj <bf16>] [--crops-dir <dir>] [--limit N] [--out <json>]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;
use serde_json::{json, Value};
use zorogravity_core::ai::accel;
use zorogravity_core::ai::bonsai::{compress_sidecar_bf16_to_nvfp8, write_safetensors_raw, RawStEntry};
use zorogravity_core::ai::gguf_model::load_active;
use zorogravity_core::ai::gocr::image::prepare as gocr_prepare;
use zorogravity_core::ai::gocr::siglit::{SiglitHead, SIGLIT_HEAD_FILE};
use zorogravity_core::ai::gocr::{open_paths_with_sidecar as gocr_open_paths, open_variant, GocrInput, Strategy, Variant};
use zorogravity_core::ai::head;
use zorogravity_core::ai::jev_head::JevHead;
use zorogravity_core::ai::pointer::{Backbone, PointerPrompt};
use zorogravity_core::ai::pyramid::{
    build, build_nv_with_options, corpus, domain_corpus, gocr_plan, load_hessian, load_imatrix,
    nv_tag, save_hessian, save_imatrix, zoro_plan, Imatrix, PYRAMID_ENV,
};
use zorogravity_core::ai::residency::{
    calib_inputs, hessian, imatrix, Budget, Group, Loaded, ModelId, ModelSpec, Phase, Residency,
};
use zorogravity_core::ai::speculative::BlockDiffusion;
use zorogravity_core::ai::tokenizer::token_covering;
use zorogravity_core::ai::weights::WeightFile;
use zorogravity_core::ai::zoro::model::{StreamMode, PREPARE as ZORO_PREPARE};
use zorogravity_core::ai::zoro::ZoroBackbone;

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn positional_args(args: &[String]) -> Vec<String> {
    let mut skip = HashSet::new();
    for (i, a) in args.iter().enumerate() {
        if matches!(
            a.as_str(),
            "--imatrix"
                | "--out"
                | "--corpus-dir"
                | "--max-prompts"
                | "--boundaries"
                | "--capture-inputs"
                | "--ref-tokens"
                | "--limit"
                | "--greedy-limit"
                | "--ref-cache"
                | "--ref-json"
                | "--texts-dir"
                | "--merge-bonsai"
                | "--ref-gguf"
                | "--ref-mmproj"
                | "--sidecar"
                | "--gguf"
                | "--crops-dir"
                | "--hessian"
                | "--zoro-dir"
                | "--siglip2-dir"
                | "--save-vecs"
                | "--compare-vecs"
        ) {
            skip.insert(i + 1);
        }
    }
    args.iter()
        .enumerate()
        .filter(|(i, a)| !a.starts_with("--") && !skip.contains(i))
        .map(|(_, a)| a.clone())
        .collect()
}

fn parse_boundaries(s: Option<&str>, default: &[usize]) -> Result<Vec<usize>> {
    match s {
        Some(v) => v
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<usize>().map_err(Into::into))
            .collect(),
        None => Ok(default.to_vec()),
    }
}

fn f32_slice_to_f16_le(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &v in xs {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_slice_to_le(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_le(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_slice_to_le(xs: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn save_captured_inputs(
    path: &Path,
    captured: HashMap<String, (usize, usize, Vec<u16>)>,
) -> Result<()> {
    let mut items: Vec<(String, usize, usize, Vec<u8>)> = Vec::with_capacity(captured.len());
    for (name, (rows, cols, bits)) in captured {
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        items.push((format!("{name}.in"), rows, cols, bytes));
    }
    let entries: Vec<RawStEntry<'_>> = items
        .iter()
        .map(|(n, rows, cols, b)| RawStEntry {
            name: n.as_str(),
            dtype: "F16",
            shape: vec![*rows, *cols],
            bytes: b.as_slice(),
        })
        .collect();
    let written = write_safetensors_raw(path, &entries)?;
    println!(
        "[calib_inputs] {} tensors ({:.2} MB) -> {}",
        entries.len(),
        written as f64 / 1048576.0,
        path.display()
    );
    Ok(())
}

fn extract_top32_and_prob(
    loaded_out: &Loaded,
    weight_name: &str,
    h_normed_cpu: &Tensor,
    device: &Device,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
    let total = h_normed_cpu.dim(0)?;
    let mut ids_out = Vec::with_capacity(total * 32);
    let mut vals_out = Vec::with_capacity(total * 32);
    let mut prob_out = Vec::with_capacity(total);
    let chunk = 16usize;
    let mut offset = 0usize;
    while offset < total {
        let take = (total - offset).min(chunk);
        let h_slice = h_normed_cpu.narrow(0, offset, take)?.to_device(device)?;
        let rows = head::logits(loaded_out, weight_name, None, &h_slice)?;
        for r in rows {
            let max_v = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = r.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
            prob_out.push((1.0 / sum_exp.max(1e-30)) as f32);
            let mut indexed: Vec<(u32, f32)> =
                r.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            let k = 32usize.min(indexed.len());
            if k > 0 {
                indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                let top = &mut indexed[..k];
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(id, val) in top.iter() {
                    ids_out.push(id);
                    vals_out.push(val);
                }
            }
            for _ in k..32 {
                ids_out.push(0);
                vals_out.push(f32::NEG_INFINITY);
            }
        }
        offset += take;
    }
    Ok((ids_out, vals_out, prob_out))
}

/// Deterministic subset selection per sequence to bound boundary trace tensor size
/// while keeping every high-weight token and tail context identical between teacher and student.
fn select_zoro_rows(len: usize, weights: &[f32], max_keep: usize) -> Vec<usize> {
    if len <= max_keep {
        return (0..len).collect();
    }
    let mut picked = vec![false; len];
    for (i, &w) in weights.iter().enumerate() {
        if w > 1.05 {
            picked[i] = true;
        }
    }
    let tail_start = len.saturating_sub(16);
    for p in picked.iter_mut().take(len).skip(tail_start) {
        *p = true;
    }
    let mut count = picked.iter().filter(|&&x| x).count();
    let rem_budget = max_keep.saturating_sub(count);
    if rem_budget > 0 {
        for slot in 0..rem_budget {
            let idx = (slot * len) / rem_budget;
            if !picked[idx] {
                picked[idx] = true;
                count += 1;
                if count >= max_keep {
                    break;
                }
            }
        }
    }
    (0..len).filter(|&i| picked[i]).collect()
}

fn canonical_model(raw: &str) -> &str {
    match raw {
        "Zoro-1" | "zoro-1" | "Zoro" | "zoro" => "zoro",
        "gocr" => "GravityOCR-KO",
        other => other,
    }
}

fn cmd_pyramid(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib pyramid <model_dir> <model_canon> <plan_name> [--imatrix <p>] [--out <d>] [--corpus-dir <d>]");
    }
    let model_dir = Path::new(&pos[1]);
    let canon = canonical_model(&pos[2]);
    let plan_name = &pos[3];
    let plan = if canon == "zoro" {
        zoro_plan(plan_name)
    } else {
        gocr_plan(plan_name)
    }
    .with_context(|| format!("unknown plan {plan_name} for {canon}"))?;
    let imatrix = flag_value(all, "--imatrix")
        .map(|p| Ok::<_, anyhow::Error>(Arc::new(load_imatrix(Path::new(&p))?)))
        .transpose()?;
    let out_dir = flag_value(all, "--out").map(PathBuf::from);
    let corp = if let Some(cdir) = flag_value(all, "--corpus-dir") {
        let mut jsons = Vec::new();
        for entry in fs::read_dir(&cdir)?.flatten() {
            if entry.path().extension().is_some_and(|e| e == "json") {
                jsons.push(fs::read_to_string(entry.path())?);
            }
        }
        let refs: Vec<&str> = jsons.iter().map(String::as_str).collect();
        domain_corpus(&refs)
    } else {
        corpus(true)
    };
    let built = build(
        model_dir,
        canon,
        &plan,
        &corp,
        imatrix,
        out_dir.as_deref(),
        &mut |msg| println!("{msg}"),
    )?;
    for b in built {
        println!(
            "  built {} ({:.2} MB)",
            b.path.display(),
            b.bytes as f64 / 1048576.0
        );
    }
    Ok(())
}

fn read_jsonl_values(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(Into::into))
        .collect()
}

type ZoroSeq = (Vec<u32>, Vec<f32>, Option<(usize, Vec<usize>)>);

fn collect_zoro_sequences(
    source: &Path,
    bb: &ZoroBackbone,
    mask_id: Option<u32>,
    max_prompts: Option<usize>,
) -> Result<Vec<ZoroSeq>> {
    let mut seqs: Vec<ZoroSeq> = Vec::new();
    let ptr_file = if source.is_dir() {
        Some(source.join("pointer.jsonl"))
    } else if source
        .file_name()
        .is_some_and(|n| n.to_string_lossy().contains("pointer"))
    {
        Some(source.to_path_buf())
    } else {
        None
    };
    let wrt_file = if source.is_dir() {
        Some(source.join("writer.jsonl"))
    } else if source
        .file_name()
        .is_some_and(|n| n.to_string_lossy().contains("writer"))
    {
        Some(source.to_path_buf())
    } else {
        None
    };

    if let Some(pf) = ptr_file.filter(|p| p.exists()) {
        let mut seen = HashSet::new();
        for v in read_jsonl_values(&pf)? {
            let text = v["text"].as_str().unwrap_or("");
            if text.is_empty() || !seen.insert(text.to_string()) {
                continue;
            }
            let qb = v["query_byte"].as_u64().unwrap_or(0) as usize;
            let ob: Vec<usize> = v["option_bytes"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            let enc = bb.tokenizer().encode(text)?;
            let mut ids = enc.ids;
            if ids.len() > 1024 {
                ids.truncate(1024);
            }
            let mut w = vec![1.0f32; ids.len()];
            let mut ptr_meta = None;
            if let Some(qi) = token_covering(&enc.offsets, qb).filter(|&i| i < w.len()) {
                w[qi] = 3.0;
                let mut opts_tok = Vec::with_capacity(ob.len());
                for o in ob {
                    if let Some(oi) = token_covering(&enc.offsets, o).filter(|&i| i < w.len()) {
                        w[oi] = w[oi].max(2.5);
                        opts_tok.push(oi);
                    }
                }
                if !opts_tok.is_empty() {
                    ptr_meta = Some((qi, opts_tok));
                }
            }
            seqs.push((ids, w, ptr_meta));
        }
    }

    if let Some(wf) = wrt_file.filter(|p| p.exists()) {
        let mut seen = HashSet::new();
        let all_rows = read_jsonl_values(&wf)?;
        let has_q8 = all_rows.iter().any(|v| v["quant"].as_str() == Some("q8"));
        for v in all_rows {
            if has_q8 && v["quant"].as_str() != Some("q8") {
                continue;
            }
            let key = format!(
                "{}|{}",
                v["system"].as_str().unwrap_or(""),
                v["user"].as_str().unwrap_or("")
            );
            if !seen.insert(key) {
                continue;
            }
            let mut ids: Vec<u32> = v["prompt_ids"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as u32))
                        .collect()
                })
                .unwrap_or_default();
            let tok: Vec<u32> = v["tokens"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as u32))
                        .collect()
                })
                .unwrap_or_default();
            if ids.is_empty() {
                let prompt = format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    v["system"].as_str().unwrap_or(""),
                    v["user"].as_str().unwrap_or("")
                );
                ids = bb.tokenizer().encode(&prompt)?.ids;
            }
            let prompt_len = ids.len();
            let mut full_ids = ids.clone();
            full_ids.extend_from_slice(&tok);
            if full_ids.len() > 1024 {
                full_ids.truncate(1024);
            }
            let mut w = vec![1.0f32; full_ids.len()];
            for wi in w.iter_mut().skip(prompt_len) {
                *wi = 1.5;
            }
            seqs.push((full_ids, w, None));

            if let Some(mid) = mask_id {
                let half_tok = tok.len() / 2;
                let mut m_ids = ids;
                m_ids.extend_from_slice(&tok[..half_tok]);
                let m_start = m_ids.len();
                m_ids.extend(std::iter::repeat_n(mid, 4));
                if m_ids.len() <= 1024 {
                    let mut mw = vec![1.0f32; m_ids.len()];
                    for wi in mw.iter_mut().skip(m_start) {
                        *wi = 2.5;
                    }
                    seqs.push((m_ids, mw, None));
                }
            }
        }
    }

    if seqs.is_empty() && source.is_dir() {
        let mut md_files: Vec<PathBuf> = fs::read_dir(source)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "md" || e == "txt"))
            .collect();
        md_files.sort();
        for p in md_files.into_iter().take(16) {
            let text = fs::read_to_string(&p)?;
            let ids = bb.tokenizer().encode(&text)?.ids;
            for chunk in ids.chunks(192).filter(|c| c.len() >= 64).take(3) {
                let w = vec![1.0f32; chunk.len()];
                seqs.push((chunk.to_vec(), w, None));
            }
        }
    }

    if let Some(lim) = max_prompts {
        seqs.truncate(lim);
    }
    if seqs.is_empty() {
        bail!("no calibration sequences found in {}", source.display());
    }
    Ok(seqs)
}

fn cmd_zoro_boundary(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib zoro-boundary <model_dir> <dump_dir> <out_st> [--q8] [--add-masks] [--max-prompts N] [--boundaries ...] [--capture-inputs <p>]");
    }
    let model_dir = Path::new(&pos[1]);
    let source = Path::new(&pos[2]);
    let out_st = Path::new(&pos[3]);
    let q8_only = has_flag(all, "--q8");
    let add_masks = has_flag(all, "--add-masks");
    let max_prompts = flag_value(all, "--max-prompts").and_then(|v| v.parse::<usize>().ok());
    let boundaries = parse_boundaries(
        flag_value(all, "--boundaries").as_deref(),
        &[7, 11, 15, 19, 23, 27, 31],
    )?;
    let capture_path = flag_value(all, "--capture-inputs").map(PathBuf::from);

    std::env::set_var(PYRAMID_ENV, if q8_only { "0" } else { "1" });
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let mask_id = if add_masks {
        Some(
            BlockDiffusion::from_dir(model_dir)?
                .map_or(248_077, |b| b.mask_id),
        )
    } else {
        None
    };

    let t0 = Instant::now();
    let (rms_eps, mut by_boundary, final_rows, weights_flat, ptr_rows_vec) = {
        let bb = ZoroBackbone::open_variant(model_dir, residency.clone(), StreamMode::Auto, q8_only)?;
        let seqs = collect_zoro_sequences(source, &bb, mask_id, max_prompts)?;
        println!(
            "[zoro-boundary] quant={} device={} seqs={} boundaries={:?}",
            bb.quant(),
            accel::backend_name(&device),
            seqs.len(),
            boundaries
        );
        if capture_path.is_some() {
            calib_inputs::start(&["blk."], 128);
        }
        let mut by_boundary: HashMap<usize, Vec<Tensor>> = boundaries
            .iter()
            .map(|&b| (b, Vec::with_capacity(seqs.len())))
            .collect();
        let mut finals = Vec::with_capacity(seqs.len());
        let mut all_w = Vec::new();
        let mut ptr_rows_vec: Vec<(i32, Vec<i32>)> = Vec::new();
        let mut row_offset = 0usize;
        for (idx, (ids, w, ptr_meta)) in seqs.iter().enumerate() {
            let (map, fin) = bb.model().forward_trace_boundaries(ids, &boundaries)?;
            let keep = select_zoro_rows(ids.len(), w, 64);
            let keep_u32: Vec<u32> = keep.iter().map(|&i| i as u32).collect();
            let keep_t = Tensor::new(keep_u32.as_slice(), &Device::Cpu)?;
            for &b in &boundaries {
                let bt = map
                    .get(&b)
                    .with_context(|| format!("missing boundary layer {b}"))?
                    .index_select(&keep_t, 0)?;
                by_boundary.get_mut(&b).unwrap().push(bt);
            }
            finals.push(fin.index_select(&keep_t, 0)?);
            if let Some((qi, ref opts)) = ptr_meta {
                if let Ok(q_pos) = keep.binary_search(qi) {
                    let o_pos: Vec<i32> = opts
                        .iter()
                        .filter_map(|oi| keep.binary_search(oi).ok().map(|p| (row_offset + p) as i32))
                        .collect();
                    if o_pos.len() == opts.len() {
                        ptr_rows_vec.push(((row_offset + q_pos) as i32, o_pos));
                    }
                }
            }
            row_offset += keep.len();
            for &ki in &keep {
                all_w.push(w[ki]);
            }
            if (idx + 1) % 20 == 0 || idx + 1 == seqs.len() {
                println!("  traced {}/{} seqs ({:.1}s)", idx + 1, seqs.len(), t0.elapsed().as_secs_f64());
            }
        }
        if let Some(ref cp) = capture_path {
            let cap = calib_inputs::stop();
            save_captured_inputs(cp, cap)?;
        }
        let rms_eps = bb.model().config().rms_eps;
        (rms_eps, by_boundary, finals, all_w, ptr_rows_vec)
    };
    residency.lock().unwrap().release_all()?;

    let final_cat = Tensor::cat(&final_rows, 0)?.to_dtype(DType::F32)?;
    let (s_rows, d_hidden) = final_cat.dims2()?;
    let final_f32 = final_cat.flatten_all()?.to_vec1::<f32>()?;

    let mut owned_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for &b in &boundaries {
        let chunks = by_boundary.remove(&b).unwrap_or_default();
        let cat = Tensor::cat(&chunks, 0)?.to_dtype(DType::F32)?;
        let (r, c) = cat.dims2()?;
        let vals = cat.flatten_all()?.to_vec1::<f32>()?;
        owned_tensors.push((
            format!("blk.{b}.out"),
            "F16",
            vec![r, c],
            f32_slice_to_f16_le(&vals),
        ));
    }
    owned_tensors.push((
        "final_hidden".to_string(),
        "F16",
        vec![s_rows, d_hidden],
        f32_slice_to_f16_le(&final_f32),
    ));
    owned_tensors.push((
        "tok_weight".to_string(),
        "F32",
        vec![weights_flat.len()],
        f32_slice_to_le(&weights_flat),
    ));
    if !ptr_rows_vec.is_empty() {
        let max_o = ptr_rows_vec.iter().map(|(_, o)| o.len()).max().unwrap_or(0);
        let cols = 1 + max_o;
        let mut flat = vec![-1i32; ptr_rows_vec.len() * cols];
        for (pi, (qr, orows)) in ptr_rows_vec.iter().enumerate() {
            flat[pi * cols] = *qr;
            for (oi, &orow) in orows.iter().enumerate() {
                flat[pi * cols + 1 + oi] = orow;
            }
        }
        owned_tensors.push((
            "ptr_rows".to_string(),
            "I32",
            vec![ptr_rows_vec.len(), cols],
            i32_slice_to_le(&flat),
        ));
    }

    if q8_only {
        let active = load_active(model_dir)?;
        let wf = Arc::new(WeightFile::open(&active.path)?);
        let spec = ModelSpec::new(ModelId::Zoro, wf).with_prepare(ZORO_PREPARE);
        let output_norm_eff = {
            let mut r = residency.lock().unwrap();
            let phase_out = Phase::new("output", [Group::Output]);
            let loaded = r.enter(&spec, &phase_out)?;
            let w = loaded[0]
                .dense("output_norm.weight")?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            drop(loaded);
            r.release_all()?;
            w
        };
        let (top32_ids, top32_vals, _probs) = {
            let mut r = residency.lock().unwrap();
            let phase_emb = Phase::new("embed", [Group::Embedding]);
            let loaded = r.enter(&spec, &phase_emb)?;
            let out = extract_top32_and_prob(&loaded[0], "token_embd.weight", &final_cat, &device)?;
            drop(loaded);
            r.release_all()?;
            out
        };
        owned_tensors.push((
            "output_norm_eff".to_string(),
            "F32",
            vec![output_norm_eff.len()],
            f32_slice_to_le(&output_norm_eff),
        ));
        owned_tensors.push((
            "rms_eps".to_string(),
            "F32",
            vec![1],
            f32_slice_to_le(&[rms_eps]),
        ));
        owned_tensors.push((
            "top32_ids".to_string(),
            "U32",
            vec![s_rows, 32],
            u32_slice_to_le(&top32_ids),
        ));
        owned_tensors.push((
            "top32_vals".to_string(),
            "F32",
            vec![s_rows, 32],
            f32_slice_to_le(&top32_vals),
        ));
    }

    let entries: Vec<RawStEntry<'_>> = owned_tensors
        .iter()
        .map(|(n, dt, sh, b)| RawStEntry {
            name: n.as_str(),
            dtype: dt,
            shape: sh.clone(),
            bytes: b.as_slice(),
        })
        .collect();
    let written = write_safetensors_raw(out_st, &entries)?;
    println!(
        "[zoro-boundary] saved {} rows x {} ({:.2} MB, {:.1}s) -> {}",
        s_rows,
        d_hidden,
        written as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        out_st.display()
    );
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

fn cmd_zoro_pointer_hidden(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib zoro-pointer-hidden <model_dir> <pointer_jsonl> <out_st> [--q8] [--max-prompts N]");
    }
    let model_dir = Path::new(&pos[1]);
    let ptr_path = Path::new(&pos[2]);
    let out_st = Path::new(&pos[3]);
    let q8_only = has_flag(all, "--q8");
    let max_prompts = flag_value(all, "--max-prompts").and_then(|v| v.parse::<usize>().ok());

    std::env::set_var(PYRAMID_ENV, if q8_only { "0" } else { "1" });
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let bb = ZoroBackbone::open_variant(model_dir, residency.clone(), StreamMode::Auto, q8_only)?;
    let jev = JevHead::from_safetensors(&model_dir.join("jev_head.safetensors"))?;

    let mut seen = HashSet::new();
    let mut prompts: Vec<PointerPrompt> = read_jsonl_values(ptr_path)?
        .into_iter()
        .filter(|v| seen.insert(v["text"].as_str().unwrap_or("").to_string()))
        .map(|v| PointerPrompt {
            text: v["text"].as_str().unwrap().to_string(),
            query_byte: v["query_byte"].as_u64().unwrap() as usize,
            option_bytes: v["option_bytes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_u64().unwrap() as usize)
                .collect(),
        })
        .collect();
    if let Some(lim) = max_prompts {
        prompts.truncate(lim);
    }
    if prompts.is_empty() {
        bail!("no prompts in {}", ptr_path.display());
    }

    let p_count = prompts.len();
    let mut max_o = 0usize;
    let mut hidden_d = 0usize;
    let mut encoded = Vec::with_capacity(p_count);
    let mut logits_rows = Vec::with_capacity(p_count);
    let scale = jev.scale() as f32;
    for p in &prompts {
        let h = bb.encode(p)?;
        hidden_d = h.query.len();
        let n_opts = h.options.len() / hidden_d.max(1);
        max_o = max_o.max(n_opts);
        let lg: Vec<f32> = jev
            .scores(&h.query, &h.options)?
            .into_iter()
            .map(|s| s * scale)
            .collect();
        logits_rows.push(lg);
        encoded.push(h);
    }
    residency.lock().unwrap().release_all()?;

    let mut q_flat = Vec::with_capacity(p_count * hidden_d);
    let mut o_flat = vec![0.0f32; p_count * max_o * hidden_d];
    let mut mask_flat = vec![0u8; p_count * max_o];
    let mut lg_flat = vec![0.0f32; p_count * max_o];
    for (pi, (h, lg)) in encoded.iter().zip(logits_rows.iter()).enumerate() {
        q_flat.extend_from_slice(&h.query);
        let n_opts = h.options.len() / hidden_d;
        for oi in 0..n_opts {
            mask_flat[pi * max_o + oi] = 1;
            lg_flat[pi * max_o + oi] = lg[oi];
            let src_start = oi * hidden_d;
            let dst = (pi * max_o + oi) * hidden_d;
            o_flat[dst..dst + hidden_d].copy_from_slice(&h.options[src_start..src_start + hidden_d]);
        }
    }

    let q_b = f32_slice_to_le(&q_flat);
    let o_b = f32_slice_to_le(&o_flat);
    let l_b = f32_slice_to_le(&lg_flat);
    let written = write_safetensors_raw(
        out_st,
        &[
            RawStEntry {
                name: "query",
                dtype: "F32",
                shape: vec![p_count, hidden_d],
                bytes: &q_b,
            },
            RawStEntry {
                name: "options",
                dtype: "F32",
                shape: vec![p_count, max_o, hidden_d],
                bytes: &o_b,
            },
            RawStEntry {
                name: "opt_mask",
                dtype: "U8",
                shape: vec![p_count, max_o],
                bytes: &mask_flat,
            },
            RawStEntry {
                name: "jev_logits",
                dtype: "F32",
                shape: vec![p_count, max_o],
                bytes: &l_b,
            },
        ],
    )?;
    println!(
        "[zoro-pointer-hidden] {} prompts ({} max_o, {:.2} MB) -> {}",
        p_count,
        max_o,
        written as f64 / 1048576.0,
        out_st.display()
    );
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

fn is_ko_focal_token(piece: &str) -> bool {
    if piece.contains("td") || piece.contains("tr") || piece.contains("th") {
        return true;
    }
    piece.chars().any(|c| {
        matches!(c as u32, 0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F)
            || c.is_ascii_digit()
    })
}

fn select_gocr_rows(prefix_len: usize, pred_len: usize) -> Vec<usize> {
    let total = prefix_len + pred_len;
    let mut keep = Vec::new();
    let max_prefix = 12usize.min(prefix_len);
    if max_prefix > 0 {
        for slot in 0..max_prefix {
            keep.push((slot * prefix_len) / max_prefix);
        }
        keep.dedup();
    }
    for pos in prefix_len..total {
        keep.push(pos);
    }
    keep
}

fn cmd_gocr_boundary(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib gocr-boundary <model_dir> <crops_dir> <out_st> [--q8] [--ref-tokens <p>] [--limit N] [--boundaries ...] [--ko-focal] [--capture-inputs <p>]");
    }
    let model_dir = Path::new(&pos[1]);
    let crops_dir = Path::new(&pos[2]);
    let out_st = Path::new(&pos[3]);
    let q8_only = has_flag(all, "--q8");
    let ko_focal = has_flag(all, "--ko-focal");
    let limit = flag_value(all, "--limit").and_then(|v| v.parse::<usize>().ok());
    let boundaries = parse_boundaries(
        flag_value(all, "--boundaries").as_deref(),
        &[3, 7, 11, 14, 15],
    )?;
    let ref_path = flag_value(all, "--ref-tokens")
        .map(PathBuf::from)
        .unwrap_or_else(|| crops_dir.join("ref_q8.json"));
    let capture_path = flag_value(all, "--capture-inputs").map(PathBuf::from);

    let mut list: Vec<Value> = serde_json::from_str(
        &fs::read_to_string(crops_dir.join("crops.json")).context("missing crops.json")?,
    )?;
    if let Some(n) = limit {
        list.truncate(n);
    }
    let inputs: Vec<GocrInput> = list
        .iter()
        .map(|c| {
            let img = image::open(crops_dir.join(c["image"].as_str().unwrap()))?.to_rgb8();
            let prompt = c["prompt"].as_str().unwrap_or("Text Recognition:");
            Ok(GocrInput::new(gocr_prepare(&img, 14, 2)?, prompt))
        })
        .collect::<Result<Vec<_>>>()?;

    std::env::set_var(PYRAMID_ENV, if q8_only { "0" } else { "1" });
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));

    if !ref_path.exists() {
        let q8_eng = open_variant(
            model_dir,
            residency.clone(),
            1024,
            Strategy::Autoregressive,
            Variant::Q8,
        )?;
        let outs = q8_eng.recognize(&inputs)?;
        let refs: Vec<Value> = outs
            .iter()
            .map(|o| json!({ "tokens": o.tokens, "text": o.text }))
            .collect();
        fs::write(&ref_path, serde_json::to_string(&refs)?)?;
        println!(
            "[gocr-boundary] generated ref tokens ({} crops) -> {}",
            refs.len(),
            ref_path.display()
        );
        drop(q8_eng);
        residency.lock().unwrap().release_all()?;
    }

    let refs: Vec<Value> = serde_json::from_str(&fs::read_to_string(&ref_path)?)?;
    if refs.len() < inputs.len() {
        bail!(
            "{} has {} entries < {} inputs",
            ref_path.display(),
            refs.len(),
            inputs.len()
        );
    }

    let t0 = Instant::now();
    let (rms_eps, mut by_boundary, final_rows, pred_finals, weights_flat, pred_mask_flat, target_ids_flat) = {
        let eng = open_variant(
            model_dir,
            residency.clone(),
            1024,
            Strategy::Autoregressive,
            if q8_only { Variant::Q8 } else { Variant::Auto },
        )?;
        println!(
            "[gocr-boundary] quant={} device={} crops={} boundaries={:?}",
            eng.quant(),
            accel::backend_name(&device),
            inputs.len(),
            boundaries
        );
        let eos = eng.decoder().eos_first();
        if capture_path.is_some() {
            calib_inputs::start(&["blk.", "model.visual."], 128);
        }
        let mut by_boundary: HashMap<usize, Vec<Tensor>> = boundaries
            .iter()
            .map(|&b| (b, Vec::with_capacity(inputs.len())))
            .collect();
        let mut finals = Vec::with_capacity(inputs.len());
        let mut pred_finals = Vec::with_capacity(inputs.len());
        let mut weights = Vec::new();
        let mut is_pred = Vec::new();
        let mut target_ids = Vec::new();

        for (ci, (input, ref_row)) in inputs.iter().zip(&refs).enumerate() {
            let mut tgt: Vec<u32> = ref_row["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_u64().map(|u| u as u32))
                .collect();
            tgt.push(eos);
            let (map, fin) = eng.trace_boundaries_teacher_forcing(input, &tgt, &boundaries)?;
            let total_rows = fin.dim(0)?;
            if total_rows < tgt.len() {
                bail!("crop {ci}: rows {total_rows} < targets {}", tgt.len());
            }
            let prefix_len = total_rows - tgt.len();
            let keep = select_gocr_rows(prefix_len, tgt.len());
            let keep_u32: Vec<u32> = keep.iter().map(|&i| i as u32).collect();
            let keep_t = Tensor::new(keep_u32.as_slice(), &Device::Cpu)?;
            for &b in &boundaries {
                let bt = map
                    .get(&b)
                    .with_context(|| format!("missing boundary {b}"))?
                    .index_select(&keep_t, 0)?;
                by_boundary.get_mut(&b).unwrap().push(bt);
            }
            finals.push(fin.index_select(&keep_t, 0)?);
            pred_finals.push(fin.narrow(0, prefix_len, tgt.len())?);
            for &row_idx in &keep {
                if row_idx < prefix_len {
                    weights.push(0.5);
                    is_pred.push(0u8);
                    target_ids.push(0u32);
                } else {
                    let ti = row_idx - prefix_len;
                    let tid = tgt[ti];
                    let w = if ko_focal {
                        let dec = eng.decoder().tokenizer().decode(&[tid]).unwrap_or_default();
                        if is_ko_focal_token(&dec) {
                            2.5
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    weights.push(w);
                    is_pred.push(1u8);
                    target_ids.push(tid);
                }
            }
            if (ci + 1) % 50 == 0 || ci + 1 == inputs.len() {
                println!(
                    "  traced {}/{} crops ({:.1}s)",
                    ci + 1,
                    inputs.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        if let Some(ref cp) = capture_path {
            let cap = calib_inputs::stop();
            save_captured_inputs(cp, cap)?;
        }
        (
            eng.config().rms_eps,
            by_boundary,
            finals,
            pred_finals,
            weights,
            is_pred,
            target_ids,
        )
    };
    residency.lock().unwrap().release_all()?;

    let final_cat = Tensor::cat(&final_rows, 0)?.to_dtype(DType::F32)?;
    let (s_rows, d_hidden) = final_cat.dims2()?;
    let final_f32 = final_cat.flatten_all()?.to_vec1::<f32>()?;
    let pred_cat = Tensor::cat(&pred_finals, 0)?.to_dtype(DType::F32)?;
    let p_rows = pred_cat.dim(0)?;

    let mut owned_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for &b in &boundaries {
        let chunks = by_boundary.remove(&b).unwrap_or_default();
        let cat = Tensor::cat(&chunks, 0)?.to_dtype(DType::F32)?;
        let (r, c) = cat.dims2()?;
        let vals = cat.flatten_all()?.to_vec1::<f32>()?;
        owned_tensors.push((
            format!("blk.{b}.out"),
            "F16",
            vec![r, c],
            f32_slice_to_f16_le(&vals),
        ));
    }
    owned_tensors.push((
        "final_hidden".to_string(),
        "F16",
        vec![s_rows, d_hidden],
        f32_slice_to_f16_le(&final_f32),
    ));
    owned_tensors.push((
        "tok_weight".to_string(),
        "F32",
        vec![weights_flat.len()],
        f32_slice_to_le(&weights_flat),
    ));
    owned_tensors.push((
        "is_pred".to_string(),
        "U8",
        vec![pred_mask_flat.len()],
        pred_mask_flat,
    ));
    owned_tensors.push((
        "target_ids".to_string(),
        "U32",
        vec![target_ids_flat.len()],
        u32_slice_to_le(&target_ids_flat),
    ));

    if q8_only {
        // Full untrimmed output.weight from base Q8 file so all vocab IDs match bf16/lm_head.weight.
        let active_q8 = load_active(model_dir)?;
        let wf = Arc::new(WeightFile::open(&active_q8.path)?);
        let spec = ModelSpec::new(ModelId::Gocr, wf);
        let mut r = residency.lock().unwrap();
        let phase_out = Phase::new("output", [Group::Output]);
        let loaded = r.enter(&spec, &phase_out)?;
        let output_norm_eff = loaded[0]
            .dense("output_norm.weight")?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let (top32_ids, top32_vals, probs) =
            extract_top32_and_prob(&loaded[0], "output.weight", &pred_cat, &device)?;
        drop(loaded);
        r.release_all()?;
        owned_tensors.push((
            "output_norm_eff".to_string(),
            "F32",
            vec![output_norm_eff.len()],
            f32_slice_to_le(&output_norm_eff),
        ));
        owned_tensors.push((
            "rms_eps".to_string(),
            "F32",
            vec![1],
            f32_slice_to_le(&[rms_eps]),
        ));
        owned_tensors.push((
            "top32_ids".to_string(),
            "U32",
            vec![p_rows, 32],
            u32_slice_to_le(&top32_ids),
        ));
        owned_tensors.push((
            "top32_vals".to_string(),
            "F32",
            vec![p_rows, 32],
            f32_slice_to_le(&top32_vals),
        ));
        owned_tensors.push((
            "teacher_top1_prob".to_string(),
            "F32",
            vec![p_rows],
            f32_slice_to_le(&probs),
        ));
    }

    let entries: Vec<RawStEntry<'_>> = owned_tensors
        .iter()
        .map(|(n, dt, sh, b)| RawStEntry {
            name: n.as_str(),
            dtype: dt,
            shape: sh.clone(),
            bytes: b.as_slice(),
        })
        .collect();
    let written = write_safetensors_raw(out_st, &entries)?;
    println!(
        "[gocr-boundary] saved {} rows ({} pred) x {} ({:.2} MB, {:.1}s) -> {}",
        s_rows,
        p_rows,
        d_hidden,
        written as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        out_st.display()
    );
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

const VERIFY_TEXTS: [&str; 16] = [
    "Steam turbine governor valve differential pressure reached 1.48 MPa while upstream strainer DP rose from 18 kPa to 94 kPa over 12 minutes.",
    "발전소 주증기 차단밸브(MSIV-01A) 차압이 1.24 MPa로 상승하였고 베어링 진동 실효값이 7.8 mm/s에 도달하여 예방정비가 필요합니다.",
    "Reactor coolant pump seal injection flow dropped to 14.2 L/min after filter differential pressure exceeded 120 kPa.",
    "냉각수 순환 펌프 P-204B 의 펌프 토출 압력이 0.62 MPa 로 저하되었으며 흡입 스트레이너 막힘이 의심됩니다.",
    "CDU secondary coolant supply temperature climbed from 28.4 C to 36.9 C while rack delta-P fell by 38 percent.",
    "AI 데이터센터 랙 열교환기 입출구 온도 차가 11.5 K 로 확대되어 냉각수 유량 제어밸브 개도 점검이 필요합니다.",
    "Ultrasonic acoustic emission in the 28-44 kHz subband surged by 18.5 dB near valve V-312 indicating early seat cavitation.",
    "고압 급수가열기 쉘 측 드레인 밸브 LV-408 에서 32 kHz 대역 캐비테이션 음향 신호가 검출되었습니다.",
    "fn q2_0_g128_dot(x: &[f32], q: &[u8]) -> f32 { let mut acc = 0.0f32; for g in 0..q.len()/34 { acc += g as f32; } acc }",
    "SELECT equipment_id, MAX(vibration_rms), AVG(temp_c) FROM sensor_60s WHERE facility = 'AIDC-02' GROUP BY equipment_id;",
    "Emergency Operating Procedure EOP-104: Isolate affected branch manually only after confirming redundant train availability >= 100%.",
    "비상운전절차서 EOP-207: 예비 펌프 P-102B 기동 및 압력 정상화 확인 전까지 주 라인 차단 밸브를 폐쇄하지 마십시오.",
    "Transformer oil dissolved gas analysis: H2 42 ppm, CH4 18 ppm, C2H2 0 ppm, winding hot-spot temperature 74.2 C.",
    "변압기 유중가스 분석 결과 수소가스 42 ppm, 아세틸렌 0 ppm 으로 정상 허용치 이내이나 냉각팬 점검을 권장합니다.",
    "UPS inverter bus DC link voltage stabilized at 718 V with total harmonic distortion below 1.9% across all three phases.",
    "무정전 전원장치 인버터 직류 링크 전압은 718 V 로 안정적이며 3상 고조파 왜곡률은 1.8% 입니다.",
];

const GREEDY_PROMPTS: [(&str, &str); 4] = [
    ("Answer in one concise English sentence.", "What happens to differential pressure across a clogged pump suction strainer?"),
    ("한국어로 한 문장으로만 답하세요.", "베어링 마찰과 밸브 캐비테이션이 주로 나타나는 초음파 주파수 대역의 특징을 설명하세요."),
    ("Reply with the exact SQL query only.", "Write a SQL query returning avg(temp_c) from readings grouped by rack_id."),
    ("한국어로 정확히 답하세요.", "압력 1.5 MPa 는 몇 kPa 입니까?"),
];

fn eval_jev_gate3(model_dir: &Path, bb: &ZoroBackbone) -> Result<Option<Vec<Vec<f32>>>> {
    let jev_path = model_dir.join("jev_head.safetensors");
    if !jev_path.exists() {
        return Ok(None);
    }
    let jev = JevHead::from_safetensors(&jev_path)?;
    let scale = jev.scale() as f32;
    let opts = ["approve", "reject", "defer", "escalate"];
    let cases: [(&str, &str, [(&str, &str); 3]); 6] = [
        (
            "Evaluate equipment maintenance clearance.",
            "Steam Valve MSIV-01A",
            [("dp_mpa", "1.48"), ("vibration_mm_s", "7.8"), ("redundant_train", "ready")],
        ),
        (
            "Evaluate reactor pump seal status.",
            "Pump Seal P-204B",
            [("seal_flow_lpm", "14.2"), ("filter_dp_kpa", "124"), ("alarm", "high_dp")],
        ),
        (
            "공정 안전 승인 여부를 판단하세요.",
            "랙 열교환기 CDU-02",
            [("temp_delta_k", "11.5"), ("rack_dp_drop_pct", "38"), ("backup_loop", "ok")],
        ),
        (
            "예방정비 지시 분류를 선택하세요.",
            "드레인 밸브 LV-408",
            [("acoustic_32khz_db", "+18.5"), ("cavitation", "suspected"), ("isolation", "available")],
        ),
        (
            "Select transformer diagnostic action.",
            "Main Transformer T-1",
            [("h2_ppm", "42"), ("c2h2_ppm", "0"), ("hotspot_c", "74.2")],
        ),
        (
            "무정전 전원장치 상태를 판정하세요.",
            "UPS Bus A",
            [("dc_link_v", "718"), ("thd_pct", "1.8"), ("battery_health", "normal")],
        ),
    ];
    let mut probs_all = Vec::with_capacity(cases.len());
    for (sys, title, facts) in cases {
        let prompt = PointerPrompt::render_raw(sys, title, &facts, &opts);
        let h = bb.encode(&prompt)?;
        let logits: Vec<f32> = jev
            .scores(&h.query, &h.options)?
            .into_iter()
            .map(|s| s * scale)
            .collect();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
        probs_all.push(exps.into_iter().map(|e| e / sum).collect());
    }
    Ok(Some(probs_all))
}

fn cmd_zoro_verify(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 3 {
        bail!("usage: bonsai_calib zoro-verify <model_dir> <out_json> [--q8] [--gguf <path>] [--sidecar <st>] [--ref-json <q8_ref.json>] [--texts-dir <dir>]");
    }
    let model_dir = Path::new(&pos[1]);
    let out_json = Path::new(&pos[2]);
    let q8_only = has_flag(all, "--q8");
    let gguf_override = flag_value(all, "--gguf").map(PathBuf::from);
    let sidecar_override = flag_value(all, "--sidecar").map(PathBuf::from);
    let ref_path = flag_value(all, "--ref-json").map(PathBuf::from);
    let _texts_dir = flag_value(all, "--texts-dir");

    std::env::set_var(PYRAMID_ENV, if q8_only { "0" } else { "1" });
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let bb = if let Some(ref gguf_path) = gguf_override {
        ZoroBackbone::open_paths_with_sidecar(
            model_dir,
            gguf_path,
            None,
            sidecar_override.as_deref(),
            residency.clone(),
            StreamMode::Auto,
        )?
    } else {
        ZoroBackbone::open_variant(model_dir, residency.clone(), StreamMode::Auto, q8_only)?
    };
    let quant = bb.quant();
    println!(
        "[zoro-verify] quant={} device={}",
        quant,
        accel::backend_name(&device)
    );

    let t0 = Instant::now();
    let mut seq_nlls = Vec::with_capacity(VERIFY_TEXTS.len());
    let mut seq_tokens = Vec::with_capacity(VERIFY_TEXTS.len());
    let mut total_nll = 0.0f64;
    let mut total_toks = 0usize;
    let mut top1_matches = 0usize;
    let mut greedy_texts = Vec::with_capacity(GREEDY_PROMPTS.len());
    let mut greedy_toks = 0usize;
    let mut greedy_ms = 0.0f64;
    let mut greedy_skipped: Option<String> = None;

    let run_greedy_try = |ref_greedy: Option<&Vec<String>>,
                          greedy_texts: &mut Vec<Value>,
                          greedy_toks: &mut usize,
                          greedy_ms: &mut f64,
                          greedy_skipped: &mut Option<String>|
     -> Result<usize> {
        let mut greedy_exact = 0usize;
        for (i, &(sys, usr)) in GREEDY_PROMPTS.iter().enumerate() {
            match bb.write(sys, usr, 32) {
                Ok(w) => {
                    *greedy_toks += w.tokens;
                    *greedy_ms += w.decode_ms;
                    if let Some(rg) = ref_greedy.and_then(|v| v.get(i)) {
                        let same = &w.text == rg;
                        if same {
                            greedy_exact += 1;
                        }
                        greedy_texts.push(json!({ "text": w.text, "ref": rg, "same": same, "tokens": w.tokens }));
                    } else {
                        greedy_texts.push(json!({ "text": w.text, "tokens": w.tokens }));
                    }
                }
                Err(e) if e.to_string().contains("가중치 예산") => {
                    *greedy_skipped = Some("vram_budget_exceeded".to_string());
                    greedy_texts.clear();
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(greedy_exact)
    };

    if let Some(ref rp) = ref_path.filter(|p| p.exists() && !q8_only) {
        let ref_doc: Value = serde_json::from_str(&fs::read_to_string(rp)?)?;
        let ref_nll = ref_doc["mean_nll"].as_f64().unwrap_or(0.0);
        let ref_top1: Vec<Vec<u32>> = ref_doc["teacher_top1"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| {
                a.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect();
        let ref_greedy: Vec<String> = ref_doc["greedy"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x["text"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let mut same_top1 = 0usize;
        for (i, text) in VERIFY_TEXTS.iter().enumerate() {
            let ids = bb.tokenizer().encode(text)?.ids;
            let split = (ids.len() / 3).max(4);
            let s = bb.model().score_text(&ids[..split], &ids[split..])?;
            let nll: f64 = s.iter().map(|x| x.0 as f64).sum();
            total_nll += nll;
            total_toks += s.len();
            top1_matches += s.iter().zip(&ids[split..]).filter(|(x, want)| x.1 == **want).count();
            same_top1 += s
                .iter()
                .zip(&ref_top1[i])
                .filter(|(a, b)| a.1 == **b)
                .count();
            seq_nlls.push(nll / s.len().max(1) as f64);
            seq_tokens.push(s.len());
        }
        let jev_probs = eval_jev_gate3(model_dir, &bb)?;
        let (jev_match, jev_total, jev_max_dp) = match (&jev_probs, ref_doc["jev_probs"].as_array()) {
            (Some(cands), Some(refs)) => {
                let mut m = 0usize;
                let mut mdp = 0.0f64;
                for (c, r) in cands.iter().zip(refs.iter()) {
                    let r_vec: Vec<f32> = r
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                        .collect();
                    let argmax = |xs: &[f32]| {
                        xs.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|x| x.0)
                            .unwrap_or(0)
                    };
                    if argmax(c) == argmax(&r_vec) {
                        m += 1;
                    }
                    for (&cv, &rv) in c.iter().zip(r_vec.iter()) {
                        mdp = mdp.max((cv as f64 - rv as f64).abs());
                    }
                }
                (Some(m), Some(cands.len()), Some(mdp))
            }
            _ => (None, None, None),
        };
        let greedy_exact = if !ref_greedy.is_empty() {
            run_greedy_try(
                Some(&ref_greedy),
                &mut greedy_texts,
                &mut greedy_toks,
                &mut greedy_ms,
                &mut greedy_skipped,
            )?
        } else {
            greedy_skipped = Some("ref_skipped".to_string());
            0
        };
        let mean_nll = total_nll / total_toks.max(1) as f64;
        let dnll = mean_nll - ref_nll;
        let ms_per_tok = (greedy_toks > 0).then(|| greedy_ms / greedy_toks as f64);
        let doc = json!({
            "quant": quant,
            "tokens": total_toks,
            "mean_nll": mean_nll,
            "ref_nll": ref_nll,
            "dnll": dnll,
            "top1_gt_acc": top1_matches as f64 / total_toks.max(1) as f64,
            "top1_q8_match": same_top1 as f64 / total_toks.max(1) as f64,
            "same_top1": same_top1,
            "jev_top1_match": jev_match,
            "jev_total": jev_total,
            "jev_max_dp": jev_max_dp,
            "greedy_exact": greedy_exact,
            "greedy_total": greedy_texts.len(),
            "greedy_skipped_reason": greedy_skipped,
            "ms_per_token": ms_per_tok,
            "seconds": t0.elapsed().as_secs_f64(),
            "greedy": greedy_texts,
        });
        fs::write(out_json, serde_json::to_string_pretty(&doc)?)?;
        let jev_str = match (jev_match, jev_total, jev_max_dp) {
            (Some(m), Some(t), Some(dp)) => format!(" · jev {m}/{t} (max_dp {dp:.5})"),
            _ => String::new(),
        };
        println!(
            "[zoro-verify] {quant} · NLL {mean_nll:.5} (ΔNLL {dnll:+.5}) · q8_top1 {same_top1}/{total_toks} ({:.2}%){jev_str} · greedy {greedy_exact}/{} ({})",
            100.0 * same_top1 as f64 / total_toks.max(1) as f64,
            greedy_texts.len(),
            ms_per_tok.map(|m| format!("{m:.1} ms/tok")).unwrap_or_else(|| "vram_budget_skip".to_string()),
        );
    } else {
        let mut teacher_top1 = Vec::with_capacity(VERIFY_TEXTS.len());
        for text in &VERIFY_TEXTS {
            let ids = bb.tokenizer().encode(text)?.ids;
            let split = (ids.len() / 3).max(4);
            let s = bb.model().score_text(&ids[..split], &ids[split..])?;
            let nll: f64 = s.iter().map(|x| x.0 as f64).sum();
            total_nll += nll;
            total_toks += s.len();
            top1_matches += s.iter().zip(&ids[split..]).filter(|(x, want)| x.1 == **want).count();
            teacher_top1.push(s.iter().map(|x| x.1).collect::<Vec<u32>>());
            seq_nlls.push(nll / s.len().max(1) as f64);
            seq_tokens.push(s.len());
        }
        let jev_probs = eval_jev_gate3(model_dir, &bb)?;
        run_greedy_try(
            None,
            &mut greedy_texts,
            &mut greedy_toks,
            &mut greedy_ms,
            &mut greedy_skipped,
        )?;
        let mean_nll = total_nll / total_toks.max(1) as f64;
        let ms_per_tok = (greedy_toks > 0).then(|| greedy_ms / greedy_toks as f64);
        let doc = json!({
            "quant": quant,
            "tokens": total_toks,
            "mean_nll": mean_nll,
            "top1_gt_acc": top1_matches as f64 / total_toks.max(1) as f64,
            "teacher_top1": teacher_top1,
            "jev_probs": jev_probs,
            "greedy": greedy_texts,
            "greedy_skipped_reason": greedy_skipped,
            "ms_per_token": ms_per_tok,
            "seconds": t0.elapsed().as_secs_f64(),
        });
        fs::write(out_json, serde_json::to_string_pretty(&doc)?)?;
        println!(
            "[zoro-verify] REF {quant} · tokens {total_toks} · mean_nll {mean_nll:.5}{} · {} -> {}",
            jev_probs.as_ref().map(|v| format!(" · jev_cases {}", v.len())).unwrap_or_default(),
            ms_per_tok.map(|m| format!("{m:.1} ms/tok")).unwrap_or_else(|| "greedy_vram_skip".to_string()),
            out_json.display(),
        );
    }

    drop(bb);
    residency.lock().unwrap().release_all()?;
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn collect_image_paths_rec(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for ent in entries {
        let p = ent.path();
        if p.is_dir() {
            collect_image_paths_rec(&p, out)?;
        } else if p.extension().is_some_and(|e| {
            matches!(e.to_string_lossy().to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp")
        }) {
            out.push(p);
        }
    }
    Ok(())
}

fn load_or_synth_gocr_images(crops_dir: Option<&Path>, limit: usize) -> Result<Vec<(String, image::RgbImage, String)>> {
    if let Some(dir) = crops_dir {
        let manifest = dir.join("crops.json");
        if manifest.exists() {
            let list: Vec<Value> = serde_json::from_str(&fs::read_to_string(&manifest)?)?;
            let mut out = Vec::new();
            for c in list.into_iter().take(limit) {
                let rel = c["image"].as_str().unwrap_or_default();
                let img = image::open(dir.join(rel))?.to_rgb8();
                let prompt = c["prompt"].as_str().unwrap_or("Text Recognition:").to_string();
                out.push((rel.to_string(), img, prompt));
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }
        let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().is_some_and(|e| {
                        matches!(e.to_string_lossy().to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp")
                    })
            })
            .collect();
        if paths.is_empty() {
            collect_image_paths_rec(dir, &mut paths)?;
        }
        paths.sort();
        let mut out = Vec::new();
        for p in paths.into_iter().take(limit) {
            let name = p
                .strip_prefix(dir)
                .unwrap_or(&p)
                .to_string_lossy()
                .to_string();
            let img = image::open(&p)?.to_rgb8();
            out.push((name, img, "Text Recognition:".to_string()));
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    // Deterministic high-contrast multi-aspect synthetic table/text pattern crops when --crops-dir is omitted
    let dims = [(280u32, 224u32), (336, 168), (196, 336), (392, 196)];
    let mut out = Vec::new();
    for (idx, &(w, h)) in dims.iter().take(limit).enumerate() {
        let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([248, 248, 248]));
        for x in 12..w.saturating_sub(12) {
            for y in [14u32, h / 2, h.saturating_sub(16)] {
                img.put_pixel(x, y, image::Rgb([28, 28, 28]));
                if y + 1 < h {
                    img.put_pixel(x, y + 1, image::Rgb([28, 28, 28]));
                }
            }
        }
        for col in (20..w.saturating_sub(20)).step_by(28 + idx * 4) {
            for row in 24..h.saturating_sub(24) {
                if ((row + idx as u32 * 5) % 18) < 10 && ((col + row) % 7) < 5 {
                    img.put_pixel(col, row, image::Rgb([20, 20, 20]));
                    if col + 2 < w {
                        img.put_pixel(col + 1, row, image::Rgb([40, 40, 40]));
                        img.put_pixel(col + 2, row, image::Rgb([30, 30, 30]));
                    }
                }
            }
        }
        out.push((format!("synth_{w}x{h}.png"), img, "Text Recognition:".to_string()));
    }
    Ok(out)
}

fn cmd_compress_sidecar(pos: &[String]) -> Result<()> {
    if pos.len() < 3 {
        bail!("usage: bonsai_calib compress-sidecar <src_bf16_st> <dst_nvfp8_st>");
    }
    let src = Path::new(&pos[1]);
    let dst = Path::new(&pos[2]);
    let stats = compress_sidecar_bf16_to_nvfp8(src, dst)?;
    println!(
        "[compress-sidecar] {} entries ({} bf16->nvfp8) · {:.2} MiB -> {:.2} MiB (bf16 {:.2} -> {:.2} MiB) · max_rel_err={:.6}",
        stats.entries_total,
        stats.bf16_tensors_compressed,
        stats.src_bytes as f64 / 1048576.0,
        stats.dst_bytes as f64 / 1048576.0,
        stats.bf16_src_bytes as f64 / 1048576.0,
        stats.nvfp8_dst_bytes as f64 / 1048576.0,
        stats.max_rel_err,
    );
    Ok(())
}

fn cmd_build_nv(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib build-nv <model_dir> <model_canon> <plan_name> [--imatrix <p>] [--hessian <p>] [--merge-bonsai <bf16_st>] [--out <d>] [--corpus-dir <d>]");
    }
    let model_dir = Path::new(&pos[1]);
    let canon = canonical_model(&pos[2]);
    let plan_name = &pos[3];
    let plan = if canon == "zoro" {
        zoro_plan(plan_name)
    } else {
        gocr_plan(plan_name)
    }
    .with_context(|| format!("unknown plan {plan_name} for {canon}"))?;
    let imatrix = flag_value(all, "--imatrix")
        .map(|p| Ok::<_, anyhow::Error>(Arc::new(load_imatrix(Path::new(&p))?)))
        .transpose()?;
    let hessian = flag_value(all, "--hessian")
        .map(|p| Ok::<_, anyhow::Error>(Arc::new(load_hessian(Path::new(&p))?)))
        .transpose()?;
    let merge_bonsai = flag_value(all, "--merge-bonsai").map(PathBuf::from);
    let out_dir = flag_value(all, "--out").map(PathBuf::from);
    let corp = if let Some(cdir) = flag_value(all, "--corpus-dir") {
        let mut jsons = Vec::new();
        for entry in fs::read_dir(&cdir)?.flatten() {
            if entry.path().extension().is_some_and(|e| e == "json") {
                jsons.push(fs::read_to_string(entry.path())?);
            }
        }
        let refs: Vec<&str> = jsons.iter().map(String::as_str).collect();
        domain_corpus(&refs)
    } else {
        corpus(true)
    };
    let built = build_nv_with_options(
        model_dir,
        canon,
        &plan,
        &corp,
        imatrix,
        hessian,
        merge_bonsai.as_deref(),
        out_dir.as_deref(),
        &mut |msg| println!("{msg}"),
    )?;
    let mut files_json = Vec::new();
    let mut total_bytes = 0u64;
    for b in &built {
        total_bytes += b.bytes;
        println!("  built {} ({:.2} MB)", b.path.display(), b.bytes as f64 / 1048576.0);
        let types: serde_json::Map<String, Value> = b
            .by_type
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        files_json.push(json!({
            "file": b.path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
            "bytes": b.bytes,
            "by_type": types,
        }));
    }
    let meta_dir = out_dir.as_deref().unwrap_or(model_dir);
    let meta_path = meta_dir.join(format!("precision-{}.json", nv_tag(plan.name)));
    fs::write(
        &meta_path,
        serde_json::to_string_pretty(&json!({
            "model": canon,
            "plan": plan.name,
            "tag": nv_tag(plan.name),
            "merge_bonsai": merge_bonsai.as_ref().map(|p| p.display().to_string()),
            "total_bytes": total_bytes,
            "files": files_json,
        }))?,
    )?;
    println!("  wrote {}", meta_path.display());
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
struct GocrRefCacheMeta {
    crops: usize,
    ref_nll: f64,
    ref_tokens: Vec<Vec<u32>>,
    ref_texts: Vec<String>,
    ref_top1: Vec<Vec<u32>>,
    grid_lens: Vec<(usize, usize)>,
}

fn write_f32_le_slice(w: &mut impl std::io::Write, xs: &[f32]) -> Result<()> {
    for &v in xs {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_le_vec(r: &mut impl std::io::Read, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn cmd_verify_gocr(pos: &[String], all: &[String]) -> Result<()> {
    use std::io::{BufReader, BufWriter, Write as _};
    if pos.len() < 4 {
        bail!("usage: bonsai_calib verify-gocr <model_dir> <gguf> <mmproj> [--sidecar <st>] [--ref-gguf <q8>] [--ref-mmproj <bf16>] [--crops-dir <d>] [--limit N] [--greedy-limit N] [--ref-cache <json>] [--out <json>]");
    }
    let model_dir = Path::new(&pos[1]);
    let cand_gguf = Path::new(&pos[2]);
    let cand_mmproj = Path::new(&pos[3]);
    let sidecar = flag_value(all, "--sidecar").map(PathBuf::from);
    let active = load_active(model_dir)?;
    let ref_gguf = flag_value(all, "--ref-gguf")
        .map(PathBuf::from)
        .unwrap_or_else(|| active.path.clone());
    let ref_mmproj = flag_value(all, "--ref-mmproj")
        .map(PathBuf::from)
        .or_else(|| active.mmproj.clone())
        .ok_or_else(|| anyhow!("missing --ref-mmproj and active.json has no mmproj"))?;
    let crops_dir = flag_value(all, "--crops-dir").map(PathBuf::from);
    let limit = flag_value(all, "--limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let greedy_limit = flag_value(all, "--greedy-limit").and_then(|s| s.parse::<usize>().ok());
    let ref_cache_path = flag_value(all, "--ref-cache").map(PathBuf::from);
    let out_json = flag_value(all, "--out").map(PathBuf::from);

    let samples = load_or_synth_gocr_images(crops_dir.as_deref(), limit)?;
    let greedy_n = greedy_limit.unwrap_or(samples.len()).min(samples.len());
    let img_refs: Vec<&image::RgbImage> = samples.iter().map(|(_, im, _)| im).collect();
    let inputs: Vec<GocrInput> = samples
        .iter()
        .map(|(_, im, prompt)| Ok(GocrInput::new(gocr_prepare(im, 14, 2)?, prompt.clone())))
        .collect::<Result<Vec<_>>>()?;

    let siglit_path = model_dir.join(SIGLIT_HEAD_FILE);
    let siglit = if siglit_path.exists() {
        Some(SiglitHead::from_file(&siglit_path)?)
    } else {
        None
    };

    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));

    // Try loading precomputed Q8+BF16 reference cache (binary .grids.bin keeps 218-crop cache compact & low-RAM)
    let mut loaded_cache: Option<(Vec<(Vec<f32>, Vec<f32>)>, Vec<Vec<u32>>, Vec<String>, f64, Vec<Vec<u32>>)> = None;
    if let Some(ref cpath) = ref_cache_path {
        let bin_path = PathBuf::from(format!("{}.grids.bin", cpath.display()));
        if cpath.exists() && bin_path.exists() {
            let meta: GocrRefCacheMeta = serde_json::from_str(&fs::read_to_string(cpath)?)?;
            if meta.crops == samples.len() && meta.ref_texts.len() >= greedy_n {
                let mut reader = BufReader::new(fs::File::open(&bin_path)?);
                let mut grid_vecs = Vec::with_capacity(meta.grid_lens.len());
                for (plen, qlen) in meta.grid_lens {
                    let pooled = read_f32_le_vec(&mut reader, plen)?;
                    let patches = read_f32_le_vec(&mut reader, qlen)?;
                    grid_vecs.push((pooled, patches));
                }
                loaded_cache = Some((
                    grid_vecs,
                    meta.ref_tokens,
                    meta.ref_texts,
                    meta.ref_nll,
                    meta.ref_top1,
                ));
                println!("[verify-gocr] loaded ref cache ({} crops, {} greedy) <- {}", samples.len(), greedy_n, cpath.display());
            }
        }
    }

    let (ref_grid_vecs, ref_tokens, ref_texts, ref_nll, ref_top1) = if let Some(c) = loaded_cache {
        c
    } else {
        // Reference pass (Q8 + BF16), then release VRAM before loading candidate
        let ref_eng = gocr_open_paths(
            model_dir,
            &ref_gguf,
            Some(&ref_mmproj),
            None,
            residency.clone(),
            256,
            Strategy::Autoregressive,
        )?;
        let grids = ref_eng.encode_vision_grids(&img_refs, 576, siglit.as_ref())?;
        let grid_vecs: Vec<(Vec<f32>, Vec<f32>)> = grids
            .into_iter()
            .map(|g| (g.pooled, g.patches))
            .collect();
        let outs = ref_eng.recognize(&inputs)?;
        let eos = ref_eng.decoder().eos_first();
        let tokens: Vec<Vec<u32>> = outs
            .iter()
            .map(|o| if o.tokens.is_empty() { vec![eos] } else { o.tokens.clone() })
            .collect();
        let texts: Vec<String> = outs.iter().map(|o| o.text.clone()).collect();
        let scored = ref_eng.score(&inputs, &tokens)?;
        let mut nll_sum = 0.0f64;
        let mut tok_cnt = 0usize;
        let mut top1 = Vec::with_capacity(scored.len());
        for seq in scored {
            top1.push(seq.iter().map(|x| x.1).collect::<Vec<u32>>());
            for (loss, _) in seq {
                nll_sum += loss as f64;
                tok_cnt += 1;
            }
        }
        let rnll = nll_sum / tok_cnt.max(1) as f64;
        drop(ref_eng);
        residency.lock().unwrap().release_all()?;

        if let Some(ref cpath) = ref_cache_path {
            if let Some(parent) = cpath.parent() {
                fs::create_dir_all(parent)?;
            }
            let bin_path = PathBuf::from(format!("{}.grids.bin", cpath.display()));
            {
                let mut writer = BufWriter::new(fs::File::create(&bin_path)?);
                for (pooled, patches) in &grid_vecs {
                    write_f32_le_slice(&mut writer, pooled)?;
                    write_f32_le_slice(&mut writer, patches)?;
                }
                writer.flush()?;
            }
            let grid_lens = grid_vecs.iter().map(|(p, q)| (p.len(), q.len())).collect();
            let meta = GocrRefCacheMeta {
                crops: samples.len(),
                ref_nll: rnll,
                ref_tokens: tokens.clone(),
                ref_texts: texts.clone(),
                ref_top1: top1.clone(),
                grid_lens,
            };
            fs::write(cpath, serde_json::to_string(&meta)?)?;
            println!("[verify-gocr] saved ref cache ({} crops, ref_nll={rnll:.5}) -> {}", samples.len(), cpath.display());
        }
        (grid_vecs, tokens, texts, rnll, top1)
    };

    let t0 = Instant::now();
    let cand_eng = gocr_open_paths(
        model_dir,
        cand_gguf,
        Some(cand_mmproj),
        sidecar.as_deref(),
        residency.clone(),
        256,
        Strategy::Autoregressive,
    )?;
    let quant = cand_eng.quant();
    let cand_grids = cand_eng.encode_vision_grids(&img_refs, 576, siglit.as_ref())?;
    let mut pooled_cos = Vec::with_capacity(ref_grid_vecs.len());
    let mut patch_cos = Vec::with_capacity(ref_grid_vecs.len());
    for ((rp, rq), cg) in ref_grid_vecs.iter().zip(cand_grids.iter()) {
        pooled_cos.push(cosine_f32(rp, &cg.pooled));
        patch_cos.push(cosine_f32(rq, &cg.patches));
    }
    let siglit_pooled_cos_min = pooled_cos.iter().copied().fold(f64::INFINITY, f64::min);
    let siglit_pooled_cos_mean = pooled_cos.iter().sum::<f64>() / pooled_cos.len().max(1) as f64;
    let siglit_patch_cos_mean = patch_cos.iter().sum::<f64>() / patch_cos.len().max(1) as f64;

    let scored = cand_eng.score(&inputs, &ref_tokens)?;
    let mut cand_nll_sum = 0.0f64;
    let mut cand_tok_cnt = 0usize;
    let mut tf_same = 0usize;
    for (seq, rtop) in scored.iter().zip(ref_top1.iter()) {
        for ((loss, pred), want) in seq.iter().zip(rtop.iter()) {
            cand_nll_sum += *loss as f64;
            cand_tok_cnt += 1;
            if pred == want {
                tf_same += 1;
            }
        }
    }
    let cand_nll = cand_nll_sum / cand_tok_cnt.max(1) as f64;
    let delta_nll = cand_nll - ref_nll;
    let tf_agree = tf_same as f64 / cand_tok_cnt.max(1) as f64;

    let cand_outs = cand_eng.recognize(&inputs[..greedy_n])?;
    let greedy_exact = cand_outs
        .iter()
        .zip(ref_texts[..greedy_n].iter())
        .filter(|(c, r)| &c.text == *r)
        .count();
    let greedy_exact_rate = greedy_exact as f64 / greedy_n.max(1) as f64;
    let peak_resident_bytes = residency.lock().unwrap().resident_bytes();
    let seconds = t0.elapsed().as_secs_f64();

    let doc = json!({
        "quant": quant,
        "gguf": cand_gguf.display().to_string(),
        "mmproj": cand_mmproj.display().to_string(),
        "sidecar": sidecar.as_ref().map(|p| p.display().to_string()),
        "crops": samples.len(),
        "has_siglit_head": siglit.is_some(),
        "siglit_pooled_cos_min": siglit_pooled_cos_min,
        "siglit_pooled_cos_mean": siglit_pooled_cos_mean,
        "siglit_patch_cos_mean": siglit_patch_cos_mean,
        "ref_nll": ref_nll,
        "cand_nll": cand_nll,
        "delta_nll": delta_nll,
        "tf_agree": tf_agree,
        "greedy_exact": greedy_exact,
        "greedy_total": greedy_n,
        "greedy_exact_rate": greedy_exact_rate,
        "resident_bytes": peak_resident_bytes,
        "seconds": seconds,
    });
    if let Some(ref p) = out_json {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, serde_json::to_string_pretty(&doc)?)?;
    }
    println!(
        "[verify-gocr] {quant} · siglit_cos(min={siglit_pooled_cos_min:.5}, mean={siglit_pooled_cos_mean:.5}, patch={siglit_patch_cos_mean:.5}) · ref_nll={ref_nll:.5} cand_nll={cand_nll:.5} ΔNLL={delta_nll:+.5} · tf_agree={:.2}% · greedy={greedy_exact}/{greedy_n} · resident={:.2} MiB ({seconds:.2}s)",
        tf_agree * 100.0,
        peak_resident_bytes as f64 / 1048576.0,
    );

    drop(cand_eng);
    residency.lock().unwrap().release_all()?;
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

const CALIB_EXTRA_TEXTS: [&str; 28] = [
    "Piping & Instrumentation Diagram P&ID-3012-REV4: 6-inch Schedule 40 SS316L process header from V-101 separator to P-205A/B centrifugal charge pumps.",
    "공정배관계장도 P&ID-4108: 열교환기 E-301 동체측 설계압력 2.4 MPa, 설계온도 320 °C, 안전밸브 PSV-301A 설정압력 2.15 MPa.",
    "ASME Section VIII Div. 1 shell thickness calculation: t = P*R / (S*E - 0.6*P) + C.A. = 18.42 mm using SA-516 Gr. 70 plate.",
    "배관 응력 해석 결과 열팽창 앵커 NOZ-204B 에서 허용 모멘트 84% 수준이며 스프링 행거 SH-19 설치가 권장됩니다.",
    "Transformer Differential Relay 87T pickup curve checked at 0.30 pu slope-1 (25%) and slope-2 (50%), CT ratio 1200:5 A.",
    "고압 배전반 VCB-104B 절연저항 측정 2,500 MΩ 이상, 접촉저항 18 μΩ으로 IEEE C37.09 기준 만족.",
    "SELECT tag_id, subsystem, pressure_mpa, temp_c, status FROM plant_telemetry WHERE alarm_level >= 2 ORDER BY updated_at DESC LIMIT 50;",
    "{\"doc_type\":\"isometric\",\"line_no\":\"150-P-2041-CS1A\",\"spec\":\"CS150\",\"insulation\":\"50mm_MW\",\"test_pressure_mpa\":2.25}",
    "Emergency shutdown ESD-101 logic table: HI-HI level LSHH-102 OR manual pushbutton HS-101 trips XV-101 within 2.5 seconds.",
    "정기검사 체크리스트: 플랜지 볼트 체결 토크 420 N·m, 가스켓 재질 Spiral Wound 316L/Graphite, 기밀시험 압력 1.1x MAWP.",
    "for (int i = 0; i < n; ++i) { acc = fmaf(scale[i], q[i] * x[i], acc); } // fused quantization inner loop",
    "HVAC Cleanroom AHU-05 HEPA filter differential pressure 310 Pa, airflow 18,400 CMH, relative humidity 45.2% ± 1.5%.",
    "제2조(비밀유지 의무) 수급인은 본 계약의 이행 과정에서 취득한 발주자의 설계도면, 공정 사양 및 영업비밀을 계약 종료 후 5년간 제3자에게 누설하여서는 아니 된다.",
    "Patient intake summary: 58yo male presenting with mild dyspnea; SpO2 97% on room air, BP 128/78 mmHg, resting HR 72 bpm, ECG normal sinus rhythm.",
    "분개장 전기 예시: 차변 원재료 45,000,000원 / 대변 외상매입금 45,000,000원 (부가가치세 4,500,000원 별도, 전자세금계산서 발행 완료).",
    "Concrete mix design C35/45: water-cement ratio 0.42, slump 150 ± 25 mm, air content 4.5%, 28-day characteristic compressive strength 41.2 MPa.",
    "풍력발전단지 계통연계 검토: 변압기 154kV/22.9kV 60MVA OLTC 탭 범위 ±10%(17스텝), 무효전력 보상용 SVC ±15 Mvar 설치.",
    "async fn stream_chunks(rx: &mut mpsc::Receiver<Vec<u8>>, limit: usize) -> anyhow::Result<usize> { let mut total = 0; while let Some(buf) = rx.recv().await { total += buf.len(); if total >= limit { break; } } Ok(total) }",
    "제어 루프 I-204 PID 튜닝 기록: 비례이득 Kp = 1.45, 적분시간 Ti = 18.0 s, 미분시간 Td = 2.2 s, 오버슈트 4.1% 미만 유지.",
    "Balance Sheet Highlights (FY2025 Q4): Cash & Equivalents $142.8M (+12.4% YoY), Total Debt $38.5M, Operating Margin 19.6%, Free Cash Flow $31.2M.",
    "방화구획 내화채움구조 시험성적서: 관통부 직경 100mm 강관, 차염성능 120분, 차열성능 120분 (KS F ISO 10295-1 합격).",
    "Cholesky factorization H + lambda I = L L^T solves sequential block-wise optimal weight updates min ||X W - X Q||_F^2 row by row.",
    "환경영향평가 대기질 측정 결과: 미세먼지(PM10) 34 μg/m³, 초미세먼지(PM2.5) 16 μg/m³, 이산화질소(NO2) 0.021 ppm으로 전 항목 기준치 이내.",
    "Marine Gearbox G-12 reduction ratio 3.48:1, continuous rating 2,200 kW at 1,800 rpm, lube oil sump temperature 62 °C under 100% sea trial load.",
    "개인정보 처리방침 제7조: 정보주체는 언제든지 개인정보 열람·정정·삭제·처리정지를 요구할 수 있으며, 회사는 10일 이내에 조치 결과를 통지합니다.",
    "Semiconductor wafer fab UPW resistivity 18.2 MΩ·cm at 25 °C, TOC < 1.0 ppb, dissolved oxygen < 1.5 ppb, particle count (>0.05 μm) < 0.2/mL.",
    "물류창고 자동화 설비 AS/RS 스태커 크레인 주행속도 180 m/min, 포크 인출속도 45 m/min, 최대 적재하중 1,500 kg/pallet.",
    "Boundary value problem: -div(k grad u) = f on Omega with Dirichlet condition u = g_D on Gamma_D and Neumann flux k dn u = q_N on Gamma_N.",
];

fn cmd_collect_calib(pos: &[String], all: &[String]) -> Result<()> {
    if pos.len() < 4 {
        bail!("usage: bonsai_calib collect-calib <model_dir> <gocr|zoro> <out_imatrix> [--hessian <out_hess>] [--crops-dir <d>] [--texts-dir <d>] [--limit N]");
    }
    let model_dir = Path::new(&pos[1]);
    let family = canonical_model(&pos[2]);
    let out_im = Path::new(&pos[3]);
    let out_hess = flag_value(all, "--hessian").map(PathBuf::from);
    let crops_dir = flag_value(all, "--crops-dir").map(PathBuf::from);
    let texts_dir = flag_value(all, "--texts-dir").map(PathBuf::from);
    let limit = flag_value(all, "--limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16);

    std::env::set_var(PYRAMID_ENV, "0");
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let t0 = Instant::now();

    if family == "zoro" {
        let bb = ZoroBackbone::open_variant(model_dir, residency.clone(), StreamMode::Auto, true)?;
        let mut prompts: Vec<String> = Vec::new();
        prompts.extend(CALIB_EXTRA_TEXTS.iter().map(|s| s.to_string()));
        if let Some(ref td) = texts_dir {
            if td.exists() {
                let mut entries: Vec<_> = fs::read_dir(td)?.flatten().collect();
                entries.sort_by_key(|e| e.file_name());
                for ent in entries {
                    let p = ent.path();
                    if p.extension().is_some_and(|e| e == "txt" || e == "md") {
                        if let Ok(s) = fs::read_to_string(&p) {
                            for chunk in s.split("\n\n").filter(|c| c.trim().len() >= 40) {
                                prompts.push(chunk.trim().to_string());
                            }
                        }
                    }
                }
            }
        }
        prompts.truncate(limit.max(28));
        imatrix::start();
        if out_hess.is_some() {
            hessian::start();
        }
        for (i, text) in prompts.iter().enumerate() {
            let mut ids = bb.tokenizer().encode(text)?.ids;
            if ids.len() > 256 {
                ids.truncate(256);
            }
            if ids.len() < 8 {
                continue;
            }
            let split = (ids.len() / 3).max(4).min(ids.len() - 1);
            let _ = bb.model().score_text(&ids[..split], &ids[split..])?;
            if (i + 1) % 8 == 0 || i + 1 == prompts.len() {
                println!("  [collect-calib zoro] {}/{} prompts ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        let _ = eval_jev_gate3(model_dir, &bb)?;
    } else {
        let eng = open_variant(model_dir, residency.clone(), 256, Strategy::Autoregressive, Variant::Q8)?;
        let samples = load_or_synth_gocr_images(crops_dir.as_deref(), limit)?;
        let inputs: Vec<GocrInput> = samples
            .iter()
            .map(|(_, im, prompt)| Ok(GocrInput::new(gocr_prepare(im, 14, 2)?, prompt.clone())))
            .collect::<Result<Vec<_>>>()?;
        let outs = eng.recognize(&inputs)?;
        let eos = eng.decoder().eos_first();
        let tokens: Vec<Vec<u32>> = outs
            .iter()
            .map(|o| if o.tokens.is_empty() { vec![eos] } else { o.tokens.clone() })
            .collect();
        imatrix::start();
        if out_hess.is_some() {
            hessian::start();
        }
        let siglit_path = model_dir.join(SIGLIT_HEAD_FILE);
        let siglit = siglit_path.exists().then(|| SiglitHead::from_file(&siglit_path)).transpose()?;
        let img_refs: Vec<&image::RgbImage> = samples.iter().map(|(_, im, _)| im).collect();
        let _ = eng.encode_vision_grids(&img_refs, 576, siglit.as_ref())?;
        let _ = eng.score(&inputs, &tokens)?;
        println!(
            "  [collect-calib gocr] {} crops ({:.1}s)",
            samples.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    let im_raw = imatrix::stop();
    let im_map: Imatrix = im_raw.into_iter().map(|(k, (v, _cnt))| (k, v)).collect();
    if let Some(parent) = out_im.parent() {
        fs::create_dir_all(parent)?;
    }
    save_imatrix(out_im, &im_map)?;
    println!(
        "[collect-calib] saved imatrix ({} tensors) -> {} ({:.1}s)",
        im_map.len(),
        out_im.display(),
        t0.elapsed().as_secs_f64()
    );

    if let Some(ref hp) = out_hess {
        let h_map = hessian::stop();
        if let Some(parent) = hp.parent() {
            fs::create_dir_all(parent)?;
        }
        save_hessian(hp, &h_map)?;
        let total_mb: f64 = h_map.values().map(|(_, v)| v.len() * 4).sum::<usize>() as f64 / 1048576.0;
        println!(
            "[collect-calib] saved hessian ({} tensors, {total_mb:.1} MiB) -> {}",
            h_map.len(),
            hp.display()
        );
    }

    residency.lock().unwrap().release_all()?;
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

fn max_abs_diff_and_cos(a: &[f32], b: &[f32]) -> (f32, f64) {
    let md = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    (md, cosine_f32(a, b))
}

fn cmd_bench_vision(pos: &[String], all: &[String]) -> Result<()> {
    use std::io::{BufReader, BufWriter, Write as _};
    if pos.len() < 2 {
        bail!("usage: bonsai_calib bench-vision <gocr_dir|-> [--zoro-dir <d>] [--siglip2-dir <d>] [--crops-dir <d>] [--limit N] [--save-vecs <path>] [--compare-vecs <path>]");
    }
    let gocr_arg = &pos[1];
    let zoro_dir = flag_value(all, "--zoro-dir").map(PathBuf::from);
    let siglip2_dir = flag_value(all, "--siglip2-dir").map(PathBuf::from);
    let crops_dir = flag_value(all, "--crops-dir").map(PathBuf::from);
    let save_vecs = flag_value(all, "--save-vecs").map(PathBuf::from);
    let compare_vecs = flag_value(all, "--compare-vecs").map(PathBuf::from);
    let limit = flag_value(all, "--limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);

    std::env::set_var(PYRAMID_ENV, "1");
    let device = accel::select_device()?;
    let residency = Residency::shared(device.clone(), Budget::auto(&device));
    let mut collected_vecs: Vec<f32> = Vec::new();

    // 1) CogViT + GLM-SigLiT benchmark & GPU vs CPU SigLiT parity
    if gocr_arg != "-" {
        let gocr_dir = Path::new(gocr_arg);
        let eng = open_variant(gocr_dir, residency.clone(), 256, Strategy::Autoregressive, Variant::Auto)?;
        let siglit_path = gocr_dir.join(SIGLIT_HEAD_FILE);
        let siglit = siglit_path.exists().then(|| SiglitHead::from_file(&siglit_path)).transpose()?;
        let samples = load_or_synth_gocr_images(crops_dir.as_deref(), limit)?;
        let img_refs: Vec<&image::RgbImage> = samples.iter().map(|(_, im, _)| im).collect();
        // Warmup
        let _ = eng.encode_vision_grids(&img_refs[..1], 576, siglit.as_ref())?;
        let t0 = Instant::now();
        let gpu_grids = eng.encode_vision_grids(&img_refs, 576, siglit.as_ref())?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut siglit_max_diff = 0.0f32;
        if let Some(ref sh) = siglit {
            let raw_grids = eng.encode_raw_post_norm_grids(&img_refs, 576)?;
            for ((rows, cols, w, h, raw), gg) in raw_grids.iter().zip(gpu_grids.iter()) {
                let cpu_g = sh.project_grid(raw, *rows, *cols, *w, *h)?;
                for (&a, &b) in gg.patches.iter().zip(cpu_g.patches.iter()) {
                    siglit_max_diff = siglit_max_diff.max((a - b).abs());
                }
                for (&a, &b) in gg.pooled.iter().zip(cpu_g.pooled.iter()) {
                    siglit_max_diff = siglit_max_diff.max((a - b).abs());
                }
            }
        }
        for gg in &gpu_grids {
            collected_vecs.extend_from_slice(&gg.pooled);
        }
        println!(
            "[bench-vision] CogViT+SigLiT ({}, {} crops): {:.2} ms total ({:.2} ms/crop) · SigLiT GPU-vs-CPU max_diff={siglit_max_diff:.2e}",
            eng.quant(),
            samples.len(),
            gpu_ms,
            gpu_ms / samples.len().max(1) as f64,
        );
    }
    residency.lock().unwrap().release_all()?;

    // 2) Zoro Qwen3.5 ViT benchmark
    if let Some(ref zd) = zoro_dir {
        let bb = ZoroBackbone::open_variant(zd, residency.clone(), StreamMode::Auto, false)?;
        let active = load_active(zd)?;
        if let Some(mm_path) = active.mmproj {
            let wf = Arc::new(WeightFile::open(&mm_path)?);
            let vcfg = zorogravity_core::ai::zoro::vision::VisionConfig::from_file(&wf)?;
            let samples = load_or_synth_gocr_images(crops_dir.as_deref(), 2)?;
            let img = zorogravity_core::ai::zoro::vision::prepare(&samples[0].1, &vcfg, 256 * 256)?;
            let handles = residency.lock().unwrap().enter(bb.model().spec(), &Phase::new("zoro:vision", [Group::Vision]))?;
            let first = zorogravity_core::ai::zoro::vision::encode(&vcfg, &handles[0], &img, &device)?;
            let flat = first.flatten_all()?.to_vec1::<f32>()?;
            collected_vecs.extend_from_slice(&flat);
            let t0 = Instant::now();
            for _ in 0..3 {
                let _ = zorogravity_core::ai::zoro::vision::encode(&vcfg, &handles[0], &img, &device)?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;
            println!("[bench-vision] Zoro ViT ({} patches, 24L): {:.2} ms/img", img.n_patches(), ms);
        }
        drop(bb);
        residency.lock().unwrap().release_all()?;
    }

    // 3) SigLIP2 / SigViT (real dir if present)
    if let Some(ref sd) = siglip2_dir {
        let sig2 = zorogravity_core::ai::siglip2::Siglip2::open(sd, residency.clone())?;
        let scfg = sig2.config();
        let max_patches = scfg.pos_side * scfg.pos_side;
        let samples = load_or_synth_gocr_images(crops_dir.as_deref(), limit)?;
        let pinputs: Vec<_> = samples
            .iter()
            .map(|(_, im, _)| zorogravity_core::ai::siglip2::image::prepare(im, scfg.patch, max_patches))
            .collect::<Result<_>>()?;
        let _ = sig2.encode_image(&pinputs[0])?;
        let t0 = Instant::now();
        let embs = sig2.encode_images(&pinputs)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for e in &embs {
            collected_vecs.extend_from_slice(&e.pooled);
        }
        println!(
            "[bench-vision] SigLIP2/SigViT ({} imgs): {:.2} ms ({:.2} ms/img)",
            pinputs.len(),
            ms,
            ms / pinputs.len().max(1) as f64
        );
    }

    if let Some(ref sv) = save_vecs {
        let mut w = BufWriter::new(fs::File::create(sv)?);
        let len_u64 = collected_vecs.len() as u64;
        w.write_all(&len_u64.to_le_bytes())?;
        write_f32_le_slice(&mut w, &collected_vecs)?;
        w.flush()?;
        println!("[bench-vision] saved {} floats -> {}", collected_vecs.len(), sv.display());
    }
    if let Some(ref cv) = compare_vecs {
        let mut r = BufReader::new(fs::File::open(cv)?);
        let mut len_buf = [0u8; 8];
        std::io::Read::read_exact(&mut r, &mut len_buf)?;
        let n = u64::from_le_bytes(len_buf) as usize;
        let ref_vecs = read_f32_le_vec(&mut r, n)?;
        if ref_vecs.len() != collected_vecs.len() {
            println!(
                "[bench-vision] parity length mismatch: ref={} vs cur={}",
                ref_vecs.len(),
                collected_vecs.len()
            );
        } else {
            let (md, cos) = max_abs_diff_and_cos(&ref_vecs, &collected_vecs);
            println!("[bench-vision] ref-vs-cur parity ({n} floats): max_abs_diff={md:.2e} cos={cos:.7}");
        }
    }

    residency.lock().unwrap().release_all()?;
    accel::finish_process(&device, 0);
    #[allow(unreachable_code)]
    Ok(())
}

fn main() -> Result<()> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let pos = positional_args(&all);
    match pos.first().map(String::as_str) {
        Some("pyramid") => cmd_pyramid(&pos, &all),
        Some("build-nv") => cmd_build_nv(&pos, &all),
        Some("collect-calib") => cmd_collect_calib(&pos, &all),
        Some("bench-vision") => cmd_bench_vision(&pos, &all),
        Some("compress-sidecar") => cmd_compress_sidecar(&pos),
        Some("zoro-boundary") => cmd_zoro_boundary(&pos, &all),
        Some("zoro-pointer-hidden") => cmd_zoro_pointer_hidden(&pos, &all),
        Some("gocr-boundary") => cmd_gocr_boundary(&pos, &all),
        Some("zoro-verify") => cmd_zoro_verify(&pos, &all),
        Some("verify-gocr") => cmd_verify_gocr(&pos, &all),
        other => bail!("unknown subcommand {other:?}; expected pyramid | build-nv | collect-calib | bench-vision | compress-sidecar | zoro-boundary | zoro-pointer-hidden | gocr-boundary | zoro-verify | verify-gocr"),
    }
}
