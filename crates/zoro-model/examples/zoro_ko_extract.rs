//! Offline Korean synthetic colloquial distillation extractor, single-pass LoRA merger,
//! and real-hardware evaluator for `Zoro-1` and `Zoro`.
//!
//! Subcommands:
//!   rollout       --model-dir <dir> --prompts <jsonl> --out <jsonl> [--lora <st>] [--q8] [--gguf <p>] [--sidecar <st>] [--max-tokens 160] [--speculation 2:2:3]
//!   trace         --model-dir <dir> --rollouts <jsonl> --out <st> [--pointer-prompts <jsonl>] [--lora <st>] [--q8] [--gguf <p>] [--sidecar <st>] [--capture-layer 26] [--topk 32] [--mask-k 4] [--max-mask-blocks 3]
//!   export-merged --model-dir <dir> --lora <st> --out-dir <dir> [--variants q8,pyramid,q4,bonsai,nvfp8,nvfp4] [--model-canon zoro] [--imatrix <p>]
//!   eval-ko       --model-dir <dir> --prompts <jsonl> --out <json> [--lora <st>] [--q8] [--gguf <p>] [--sidecar <st>] [--max-tokens 160] [--speculation 2:2:3] [--exact-check 12] [--jev-cases <jsonl>]

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::quantized::GgmlDType;
use candle_core::{Device, Tensor};
use serde::Deserialize;
use serde_json::json;

use zoro_model::jev_head::JevHead;
use zoro_model::pointer::{Backbone, PointerPrompt};
use zoro_model::zoro::model::StreamMode;
use zoro_model::zoro::{parse_speculation, ZoroBackbone, ANSWER_START};
use zoro_runtime::accel;
use zoro_runtime::lora::LoraOverlay;
use zoro_runtime::prepare::{export_gguf_pyramid_with_lora, export_gguf_variant_with_lora};
use zoro_runtime::pyramid::{build as pyramid_build, build_nv_with_options, corpus as pyramid_corpus, load_imatrix, zoro_plan};
use zoro_runtime::residency::{Budget, Residency};
use zoro_runtime::speculative::Speculation;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn req_arg(args: &[String], flag: &str) -> Result<String> {
    arg_val(args, flag).with_context(|| format!("필수 인자가 없습니다: {flag}"))
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn open_backbone_from_args(args: &[String]) -> Result<(&'static str, Device, PathBuf, ZoroBackbone)> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let use_q8 = has_flag(args, "--q8");
    let device = accel::select_device()?;
    let backend = accel::backend_name(&device);
    let res = Residency::shared(device.clone(), Budget::auto(&device));

    let mut backbone = if let Some(gguf) = arg_val(args, "--gguf") {
        let sidecar = arg_val(args, "--sidecar").map(PathBuf::from);
        let active_mmproj = fs::read_to_string(model_dir.join("active.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v["mmproj"].as_str().map(|m| model_dir.join(m)))
            .filter(|p| p.is_file());
        ZoroBackbone::open_paths_with_sidecar(
            &model_dir,
            Path::new(&gguf),
            active_mmproj.as_deref(),
            sidecar.as_deref(),
            res,
            StreamMode::Auto,
        )?
    } else {
        ZoroBackbone::open_variant(&model_dir, res, StreamMode::Auto, use_q8)?
    };

    if let Some(lora_path) = arg_val(args, "--lora") {
        let lora = Arc::new(LoraOverlay::open(Path::new(&lora_path))?);
        backbone = backbone.with_lora(lora)?;
    }

    Ok((backend, device, model_dir, backbone))
}

#[derive(Deserialize)]
struct PromptRow {
    id: String,
    #[serde(default)]
    persona: String,
    system: String,
    user: String,
    #[serde(default)]
    prefix: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

fn render_chat_prompt(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n{ANSWER_START}")
}

fn cmd_rollout(args: &[String]) -> Result<()> {
    let prompts_path = PathBuf::from(req_arg(args, "--prompts")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let default_max_tokens: usize = arg_val(args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(160);
    let spec: Option<Speculation> = match arg_val(args, "--speculation") {
        Some(s) => Some(parse_speculation(&s)?),
        None => None,
    };

    let (backend, _dev, _dir, backbone) = open_backbone_from_args(args)?;
    let use_spec = spec.unwrap_or_else(|| backbone.model().default_speculation());

    let mut rows = Vec::new();
    for line in BufReader::new(File::open(&prompts_path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str::<PromptRow>(&line)?);
        }
    }

    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut writer = BufWriter::new(File::create(&out_path)?);
    let t_all = Instant::now();
    let mut total_toks = 0usize;

    for (idx, r) in rows.iter().enumerate() {
        let rendered = render_chat_prompt(&r.system, &r.user);
        let prompt_ids = backbone.tokenizer().encode(&rendered)?.ids;
        let max_tok = r.max_tokens.unwrap_or(default_max_tokens);

        let (gen_ids, finished, reads, drafted, accepted, prefill_ms, decode_ms) =
            if let Some(pfx) = r.prefix.as_deref().filter(|s| !s.is_empty()) {
                let pfx_ids = backbone.tokenizer().encode(pfx)?.ids;
                let mut feed = Vec::with_capacity(prompt_ids.len() + pfx_ids.len());
                feed.extend_from_slice(&prompt_ids);
                feed.extend_from_slice(&pfx_ids);
                let cont_budget = max_tok.saturating_sub(pfx_ids.len()).max(16);
                let gen = backbone.generate_ids_with(&feed, cont_budget, use_spec)?;
                let mut combined = Vec::with_capacity(pfx_ids.len() + gen.tokens.len());
                combined.extend_from_slice(&pfx_ids);
                combined.extend_from_slice(&gen.tokens);
                (combined, gen.finished, gen.reads, gen.drafted, gen.accepted, gen.prefill_ms, gen.decode_ms)
            } else {
                let gen = backbone.generate_ids_with(&prompt_ids, max_tok, use_spec)?;
                (gen.tokens, gen.finished, gen.reads, gen.drafted, gen.accepted, gen.prefill_ms, gen.decode_ms)
            };

        let text = backbone.tokenizer().decode(&gen_ids)?;
        total_toks += gen_ids.len();
        let rec = json!({
            "id": r.id,
            "persona": r.persona,
            "system": r.system,
            "user": r.user,
            "prefix": r.prefix,
            "prompt_ids": prompt_ids,
            "gen_ids": gen_ids,
            "text": text,
            "tokens": gen_ids.len(),
            "finished": finished,
            "reads": reads,
            "drafted": drafted,
            "accepted": accepted,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
        });
        writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
        if (idx + 1) % 20 == 0 || idx + 1 == rows.len() {
            eprintln!("[rollout] {backend}: {}/{} prompts ({} tokens, {:.1}s)", idx + 1, rows.len(), total_toks, t_all.elapsed().as_secs_f64());
        }
    }
    writer.flush()?;
    std::mem::forget(backbone);
    Ok(())
}

#[derive(Deserialize)]
struct RolloutRow {
    id: String,
    prompt_ids: Vec<u32>,
    gen_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct PointerPromptRow {
    id: String,
    system: String,
    title: String,
    facts: Vec<[String; 2]>,
    options: Vec<String>,
}

fn sample_mask_boundaries(ans_start: usize, seq_len: usize, mask_k: usize, max_blocks: usize) -> Vec<usize> {
    if mask_k == 0 || max_blocks == 0 || seq_len <= ans_start + mask_k + 2 {
        return Vec::new();
    }
    let lo = ans_start.max(1);
    let hi = seq_len - mask_k - 1;
    if hi < lo {
        return Vec::new();
    }
    let span = hi - lo + 1;
    let count = max_blocks.min(span);
    let mut out = Vec::with_capacity(count);
    for b in 0..count {
        let pos = if count == 1 {
            lo + span / 2
        } else {
            lo + (b * (span - 1)) / (count - 1)
        };
        if !out.contains(&pos) {
            out.push(pos);
        }
    }
    out
}

fn cmd_trace(args: &[String]) -> Result<()> {
    let rollouts_path = PathBuf::from(req_arg(args, "--rollouts")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let capture_layer: usize = arg_val(args, "--capture-layer").and_then(|s| s.parse().ok()).unwrap_or(26);
    let topk: usize = arg_val(args, "--topk").and_then(|s| s.parse().ok()).unwrap_or(32);
    let mask_k: usize = arg_val(args, "--mask-k").and_then(|s| s.parse().ok()).unwrap_or(4);
    let max_mask_blocks: usize = arg_val(args, "--max-mask-blocks").and_then(|s| s.parse().ok()).unwrap_or(3);
    let pointer_path = arg_val(args, "--pointer-prompts").map(PathBuf::from);

    let (backend, _dev, _dir, backbone) = open_backbone_from_args(args)?;

    let mut rollouts = Vec::new();
    for line in BufReader::new(File::open(&rollouts_path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            let r: RolloutRow = serde_json::from_str(&line)?;
            if !r.gen_ids.is_empty() && !r.prompt_ids.is_empty() {
                rollouts.push(r);
            }
        }
    }

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let mut saved_norm = false;
    let mut seq_meta = Vec::with_capacity(rollouts.len());
    let t0 = Instant::now();

    for (idx, r) in rollouts.iter().enumerate() {
        let mut full_ids = Vec::with_capacity(r.prompt_ids.len() + r.gen_ids.len());
        full_ids.extend_from_slice(&r.prompt_ids);
        full_ids.extend_from_slice(&r.gen_ids);
        let p_len = r.prompt_ids.len();
        let ans_logit_start = p_len - 1;
        let boundaries = sample_mask_boundaries(p_len, full_ids.len(), mask_k, max_mask_blocks);
        let tr = backbone.model().forward_trace_ko(
            &full_ids,
            capture_layer,
            ans_logit_start,
            topk,
            &boundaries,
            mask_k,
        )?;
        if !saved_norm {
            tensors.insert("output_norm_eff".into(), tr.output_norm_eff.clone());
            saved_norm = true;
        }
        let k = &r.id;
        tensors.insert(format!("seq.{k}.x_in"), tr.x_in);
        tensors.insert(format!("seq.{k}.token_ids"), Tensor::from_vec(full_ids.clone(), full_ids.len(), &Device::Cpu)?);
        tensors.insert(format!("seq.{k}.ans_start"), Tensor::from_vec(vec![p_len as u32], 1, &Device::Cpu)?);
        tensors.insert(format!("seq.{k}.z0_top_ids"), tr.top_ids);
        tensors.insert(format!("seq.{k}.z0_top_vals"), tr.top_vals);
        tensors.insert(format!("seq.{k}.z0_lse"), tr.lse);
        if let Some(mx) = tr.mask_x_in {
            let mpos: Vec<u32> = tr.mask_positions.iter().map(|&p| p as u32).collect();
            tensors.insert(format!("seq.{k}.mask_x_in"), mx);
            tensors.insert(format!("seq.{k}.mask_pos"), Tensor::from_vec(mpos, tr.mask_positions.len(), &Device::Cpu)?);
        }
        seq_meta.push(json!({
            "id": k,
            "seq_len": full_ids.len(),
            "ans_start": p_len,
            "mask_positions": tr.mask_positions,
        }));
        if (idx + 1) % 20 == 0 || idx + 1 == rollouts.len() {
            eprintln!("[trace] {backend}: {}/{} seqs ({:.1}s)", idx + 1, rollouts.len(), t0.elapsed().as_secs_f64());
        }
    }

    let mut ptr_count = 0usize;
    if let Some(ppath) = pointer_path {
        let mut prows = Vec::new();
        for line in BufReader::new(File::open(&ppath)?).lines() {
            let line = line?;
            if !line.trim().is_empty() {
                prows.push(serde_json::from_str::<PointerPromptRow>(&line)?);
            }
        }
        for r in &prows {
            let facts: Vec<(&str, &str)> = r.facts.iter().map(|kv| (kv[0].as_str(), kv[1].as_str())).collect();
            let opts: Vec<&str> = r.options.iter().map(String::as_str).collect();
            let prompt = PointerPrompt::render_raw(&r.system, &r.title, &facts, &opts);
            let enc = backbone.tokenizer().encode(&prompt.text)?;
            let q_tok = zoro_runtime::tokenizer::token_covering(&enc.offsets, prompt.query_byte)
                .context("pointer query_byte 밖")?;
            let mut pos = vec![q_tok as u32];
            for &ob in &prompt.option_bytes {
                let ot = zoro_runtime::tokenizer::token_covering(&enc.offsets, ob)
                    .context("pointer option_byte 밖")?;
                pos.push(ot as u32);
            }
            let ans_start = enc.ids.len() - 1;
            let tr = backbone.model().forward_trace_ko(&enc.ids, capture_layer, ans_start, 1, &[], 0)?;
            if !saved_norm {
                tensors.insert("output_norm_eff".into(), tr.output_norm_eff.clone());
                saved_norm = true;
            }
            let pos_usize: Vec<usize> = pos.iter().map(|&p| p as usize).collect();
            let picked = zoro_model::zoro::model::rows_to_host(&tr.final_hidden, &pos_usize)?;
            let hidden_dim = backbone.model().config().hidden;
            let flat_z0: Vec<f32> = picked.into_iter().flatten().collect();
            let k = &r.id;
            tensors.insert(format!("ptr.{k}.x_in"), tr.x_in);
            tensors.insert(format!("ptr.{k}.pos"), Tensor::from_vec(pos.clone(), pos.len(), &Device::Cpu)?);
            tensors.insert(
                format!("ptr.{k}.z0_final"),
                Tensor::from_vec(flat_z0, (pos_usize.len(), hidden_dim), &Device::Cpu)?,
            );
            ptr_count += 1;
        }
    }

    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    candle_core::safetensors::save(&tensors, &out_path)?;
    if let Some(sp) = arg_val(args, "--stats-out") {
        let stats = json!({
            "backend": backend,
            "capture_layer": capture_layer,
            "topk": topk,
            "mask_k": mask_k,
            "sequences": seq_meta,
            "pointer_prompts": ptr_count,
            "elapsed_s": t0.elapsed().as_secs_f64(),
        });
        fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }
    eprintln!("[trace] saved {} tensors ({} seqs, {} ptrs) to {} in {:.1}s", tensors.len(), seq_meta.len(), ptr_count, out_path.display(), t0.elapsed().as_secs_f64());
    std::mem::forget(backbone);
    Ok(())
}

fn copy_or_hardlink(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_file() {
        return Ok(());
    }
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst)?;
    }
    Ok(())
}

struct JunctionGuard(Option<PathBuf>);
impl Drop for JunctionGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            #[cfg(windows)]
            let _ = Command::new("cmd").args(["/c", "rmdir", &p.display().to_string()]).status();
            #[cfg(not(windows))]
            let _ = fs::remove_file(p);
        }
    }
}

fn cmd_export_merged(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(req_arg(args, "--model-dir")?);
    let lora_path = fs::canonicalize(PathBuf::from(req_arg(args, "--lora")?))?;
    let out_dir = PathBuf::from(req_arg(args, "--out-dir")?);
    let variants_s = arg_val(args, "--variants").unwrap_or_else(|| "q8,pyramid,q4,bonsai,nvfp8,nvfp4".into());
    let model_canon = arg_val(args, "--model-canon").unwrap_or_else(|| "zoro".into());
    let imatrix = match arg_val(args, "--imatrix") {
        Some(p) => Some(Arc::new(load_imatrix(Path::new(&p))?)),
        None => None,
    };

    let variants: Vec<&str> = variants_s.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let bf16_dir = model_dir.join("bf16");
    if !bf16_dir.is_dir() {
        bail!("원본 bf16 디렉터리가 없습니다: {}", bf16_dir.display());
    }
    let lora = Arc::new(LoraOverlay::open(&lora_path)?);
    fs::create_dir_all(&out_dir)?;

    // Copy/link tokenizer, diffusion, heads, and mmproj into out_dir
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "block_diffusion.json",
        "jev_head.safetensors",
        "jev_av_head.safetensors",
        "fisher_stem.safetensors",
        "zoro_av_bridge.safetensors",
        "mmproj-zoro-bf16.gguf",
    ] {
        copy_or_hardlink(&model_dir.join(name), &out_dir.join(name))?;
    }
    copy_or_hardlink(&lora_path, &out_dir.join("zoro-ko-lora.safetensors"))?;

    let needs_pyramid_builder = variants.iter().any(|v| matches!(*v, "bonsai" | "nvfp8" | "nvfp4"));
    let mut reports = HashMap::new();

    let q8_path = out_dir.join("zoro-q8.gguf");
    if variants.contains(&"q8") || (needs_pyramid_builder && !q8_path.is_file()) {
        let (bytes, stats) = export_gguf_variant_with_lora(&bf16_dir, &model_canon, &q8_path, GgmlDType::Q8_0, Some(Arc::clone(&lora)), &mut |_, _, _| {})?;
        eprintln!("[export-merged] zoro-q8.gguf ({:.2} GB)", bytes as f64 / (1u64 << 30) as f64);
        reports.insert("q8", stats);
    } else if needs_pyramid_builder {
        eprintln!("[export-merged] reusing existing {}", q8_path.display());
    }

    if variants.contains(&"pyramid") {
        let plan = zoro_plan("zoro-safe").context("zoro-safe plan 없음")?;
        let p_path = out_dir.join("zoro-pyramid.gguf");
        let (bytes, stats) = export_gguf_pyramid_with_lora(&bf16_dir, &model_canon, &p_path, &plan, imatrix.as_deref(), Some(Arc::clone(&lora)), &mut |_, _, _| {})?;
        eprintln!("[export-merged] zoro-pyramid.gguf ({:.2} GB)", bytes as f64 / (1u64 << 30) as f64);
        reports.insert("pyramid", stats);
    }

    if variants.contains(&"q4") {
        let q4_path = out_dir.join("zoro-q4.gguf");
        let (bytes, stats) = export_gguf_variant_with_lora(&bf16_dir, &model_canon, &q4_path, GgmlDType::Q4K, Some(Arc::clone(&lora)), &mut |_, _, _| {})?;
        eprintln!("[export-merged] zoro-q4.gguf ({:.2} GB)", bytes as f64 / (1u64 << 30) as f64);
        reports.insert("q4", stats);
    }

    if needs_pyramid_builder {
        let mmproj_name = out_dir.join("mmproj-zoro-bf16.gguf").is_file().then_some("mmproj-zoro-bf16.gguf");
        let active = json!({
            "model": &model_canon,
            "architecture": "zoro",
            "file": "zoro-q8.gguf",
            "mmproj": mmproj_name,
        });
        fs::write(out_dir.join("active.json"), serde_json::to_string_pretty(&active)?)?;

        let bf16_link = out_dir.join("bf16");
        if bf16_link.exists() {
            #[cfg(windows)]
            let _ = Command::new("cmd").args(["/c", "rmdir", &bf16_link.display().to_string()]).status();
        }
        #[cfg(windows)]
        {
            let status = Command::new("cmd")
                .args(["/c", "mklink", "/J", &bf16_link.display().to_string(), &bf16_dir.display().to_string()])
                .status()?;
            if !status.success() {
                bail!("mklink /J 실패: {} -> {}", bf16_link.display(), bf16_dir.display());
            }
        }
        let _guard = JunctionGuard(Some(bf16_link));
        env::set_var("ZOROGRAVITY_MERGE_LORA", &lora_path);
        let corpus = pyramid_corpus(true);

        if variants.contains(&"bonsai") {
            let plan = zoro_plan("zoro-bonsai-hybrid").context("zoro-bonsai-hybrid plan 없음")?;
            let built = pyramid_build(&out_dir, "zoro", &plan, &corpus, imatrix.clone(), None, &mut |msg| eprintln!("{msg}"))?;
            eprintln!("[export-merged] bonsai built {} artifact(s)", built.len());
        }
        if variants.contains(&"nvfp8") {
            let plan = zoro_plan("zoro-nvfp8").context("zoro-nvfp8 plan 없음")?;
            let built = build_nv_with_options(&out_dir, "zoro", &plan, &corpus, imatrix.clone(), None, None, None, &mut |msg| eprintln!("{msg}"))?;
            eprintln!("[export-merged] nvfp8 built {} artifact(s)", built.len());
        }
        if variants.contains(&"nvfp4") {
            let plan = zoro_plan("zoro-nvfp4").context("zoro-nvfp4 plan 없음")?;
            let built = build_nv_with_options(&out_dir, "zoro", &plan, &corpus, imatrix.clone(), None, None, None, &mut |msg| eprintln!("{msg}"))?;
            eprintln!("[export-merged] nvfp4 built {} artifact(s)", built.len());
        }
        env::remove_var("ZOROGRAVITY_MERGE_LORA");
    }

    if let Some(sp) = arg_val(args, "--stats-out") {
        fs::write(sp, serde_json::to_string_pretty(&reports)?)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct JevCaseRow {
    id: String,
    system: String,
    title: String,
    facts: Vec<[String; 2]>,
    options: Vec<String>,
    #[serde(default)]
    label: Option<usize>,
}

fn cmd_eval_ko(args: &[String]) -> Result<()> {
    let prompts_path = PathBuf::from(req_arg(args, "--prompts")?);
    let out_path = PathBuf::from(req_arg(args, "--out")?);
    let default_max_tokens: usize = arg_val(args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(160);
    let exact_check: usize = arg_val(args, "--exact-check").and_then(|s| s.parse().ok()).unwrap_or(8);
    let spec_s = arg_val(args, "--speculation").unwrap_or_else(|| "2:2:3".into());
    let spec = parse_speculation(&spec_s)?;

    let (backend, _dev, model_dir, backbone) = open_backbone_from_args(args)?;

    let mut rows = Vec::new();
    for line in BufReader::new(File::open(&prompts_path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            rows.push(serde_json::from_str::<PromptRow>(&line)?);
        }
    }

    let mut outputs = Vec::with_capacity(rows.len());
    let (mut sum_toks, mut sum_reads, mut sum_drafted, mut sum_accepted) = (0usize, 0usize, 0usize, 0usize);
    let mut sum_decode_ms = 0.0f64;
    let mut exact_matches = 0usize;
    let mut exact_total = 0usize;

    for (idx, r) in rows.iter().enumerate() {
        let max_tok = r.max_tokens.unwrap_or(default_max_tokens);
        let w_spec = backbone.write_with(&r.system, &r.user, max_tok, spec)?;
        sum_toks += w_spec.tokens;
        sum_reads += w_spec.reads;
        sum_drafted += w_spec.drafted;
        sum_accepted += w_spec.accepted;
        sum_decode_ms += w_spec.decode_ms;

        let greedy_exact = if idx < exact_check {
            let w_greedy = backbone.write_with(&r.system, &r.user, max_tok, Speculation::NONE)?;
            exact_total += 1;
            let same = w_spec.text == w_greedy.text && w_spec.finished == w_greedy.finished;
            if same {
                exact_matches += 1;
            }
            Some(same)
        } else {
            None
        };

        outputs.push(json!({
            "id": r.id,
            "persona": r.persona,
            "text": w_spec.text,
            "tokens": w_spec.tokens,
            "finished": w_spec.finished,
            "reads": w_spec.reads,
            "drafted": w_spec.drafted,
            "accepted": w_spec.accepted,
            "prefill_ms": w_spec.prefill_ms,
            "decode_ms": w_spec.decode_ms,
            "greedy_exact": greedy_exact,
        }));
    }

    let jev_summary = if let Some(jp) = arg_val(args, "--jev-cases") {
        let head_path = model_dir.join("jev_head.safetensors");
        if head_path.is_file() {
            let head = JevHead::from_safetensors(&head_path)?;
            let mut correct = 0usize;
            let mut labeled = 0usize;
            let mut brier_sum = 0.0f64;
            let mut gate3_ge_95 = 0usize;
            let mut case_results = Vec::new();
            for line in BufReader::new(File::open(&jp)?).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let c: JevCaseRow = serde_json::from_str(&line)?;
                let facts: Vec<(&str, &str)> = c.facts.iter().map(|kv| (kv[0].as_str(), kv[1].as_str())).collect();
                let opts: Vec<&str> = c.options.iter().map(String::as_str).collect();
                let prompt = PointerPrompt::render_raw(&c.system, &c.title, &facts, &opts);
                let h = backbone.encode(&prompt)?;
                let probs = head.probabilities(&h.query, &h.options)?;
                let (pred_idx, max_p) = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, &p)| (i, p))
                    .unwrap_or((0, 0.0));
                if max_p >= 0.95 {
                    gate3_ge_95 += 1;
                }
                if let Some(y) = c.label {
                    labeled += 1;
                    if pred_idx == y {
                        correct += 1;
                    }
                    let mut b = 0.0f64;
                    for (oi, &p) in probs.iter().enumerate() {
                        let tgt = if oi == y { 1.0 } else { 0.0 };
                        b += ((p as f64) - tgt).powi(2);
                    }
                    brier_sum += b / probs.len().max(1) as f64;
                }
                case_results.push(json!({
                    "id": c.id,
                    "pred": pred_idx,
                    "label": c.label,
                    "max_prob": max_p,
                    "probs": probs,
                }));
            }
            Some(json!({
                "cases": case_results.len(),
                "labeled": labeled,
                "accuracy": if labeled > 0 { Some(correct as f64 / labeled as f64) } else { None },
                "brier": if labeled > 0 { Some(brier_sum / labeled as f64) } else { None },
                "gate3_ge_095_count": gate3_ge_95,
                "details": case_results,
            }))
        } else {
            None
        }
    } else {
        None
    };

    let report = json!({
        "backend": backend,
        "quant": backbone.quant(),
        "speculation": spec_s,
        "prompts": rows.len(),
        "total_tokens": sum_toks,
        "total_reads": sum_reads,
        "tokens_per_read": sum_toks as f64 / sum_reads.max(1) as f64,
        "drafted": sum_drafted,
        "accepted": sum_accepted,
        "accept_rate": sum_accepted as f64 / sum_drafted.max(1) as f64,
        "ms_per_tok": sum_decode_ms / sum_toks.max(1) as f64,
        "greedy_exact_matches": exact_matches,
        "greedy_exact_total": exact_total,
        "jev_eval": jev_summary,
        "outputs": outputs,
    });
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[eval-ko] {backend} ({}) prompts={}, tok/read={:.3}, acc={:.1}%, ms/tok={:.1}, exact={}/{}",
        backbone.quant(),
        rows.len(),
        report["tokens_per_read"].as_f64().unwrap_or(0.0),
        report["accept_rate"].as_f64().unwrap_or(0.0) * 100.0,
        report["ms_per_tok"].as_f64().unwrap_or(0.0),
        exact_matches,
        exact_total,
    );
    std::mem::forget(backbone);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        bail!("usage: zoro_ko_extract <rollout|trace|export-merged|eval-ko> ...");
    };
    let res = match cmd {
        "rollout" => cmd_rollout(&args[2..]),
        "trace" => cmd_trace(&args[2..]),
        "export-merged" => cmd_export_merged(&args[2..]),
        "eval-ko" => cmd_eval_ko(&args[2..]),
        other => bail!("unknown subcommand: {other}"),
    };
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let _ = std::io::Write::flush(&mut std::io::stderr());
    res?;
    accel::rocm_exit_now_if_used(0);
    std::process::exit(0);
}
