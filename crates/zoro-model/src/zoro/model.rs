//! zoro 텍스트 백본 순전파 (프리필 한 번). 가중치는 단계별로 `Residency` 에서 받아 쓰고, 쓰지 않는 가중치는 올리지 않습니다.
//!
//! 가중치 사용 방식 (zoro-gravity docs/weight-residency.md):
//! - 토큰 임베딩 표(약 640 MB)는 올리지 않고, 프롬프트의 토큰 행만 파일에서 읽습니다.
//! - 비전 타워와 출력 투영(lm_head, 임베딩과 공유)은 포인터 판단에 쓰이지 않으므로 올리지 않습니다.
//! - 텍스트 블록은 예산이 넉넉하면 전부 상주, 빠듯하면 구간별로 올렸다 내립니다. 구간 사이에서는 이전 구간을 먼저 내립니다.
//!
//! 판단은 한 번의 프리필이라 KV 캐시와 순환 상태를 층 밖으로 넘기지 않습니다.
//! 글을 쓸 때만([`ZoroModel::generate`]) 층별 상태([`ZoroState`])를 이어 가고, 그때만 출력 투영으로 쓰는 임베딩 표를 올립니다.
//!
//! 글쓰기는 자기 추측 디코딩입니다 (`ai::speculative`). 검증할 토큰 뒤에 마스크를 이어 읽어 다음 후보를 얻고, 상태에는 어긋나기 전까지만 넣습니다.
//! 전체 주의는 키 · 값을 앞에서 잘라 넣으면 되지만 선형 주의의 순환 상태는 자를 수 없어서, 입력을 들고 있다가 그 자리까지 다시 계산합니다.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use candle_core::delta_rule::GdnConfig;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;

use super::config::{LayerKind, ZoroConfig};
use super::vision;
use super::ops::{gated_delta_state, gated_delta_state_on_host, gated_delta_step, gated_delta_step_on_host, gdn_config, gdn_on_device, GdnState, GdnWeights};
use zoro_runtime::attention::{causal_attention, residual_rms_norm_inplace, rms_norm, AttnMode, Causal, LayerCache, Rope, StepMask, ATTN_QUERY_CHUNK};
use zoro_runtime::bonsai::BonsaiSidecar;
use zoro_runtime::head::{self, HeadMap};
use zoro_runtime::kv_turbo::{self, KvCodec, KvShape};
use zoro_runtime::residency::{headroom_bytes_for, spec_group_bytes, Budget, Group, Loaded, ModelId, ModelSpec, Phase, Prepare, Requant, Residency, SharedResidency};
use zoro_runtime::speculative::{decode_stream, BlockDiffusion, Speculation, StreamModel, StreamOptions};
use zoro_runtime::weights::WeightFile;

/// `BLUEPRINT_ZORO_PROFILE=1` 이면 층 종류별 시간을 표준 오류로 출력합니다 (측정을 위해 층마다 장치 작업을 기다리므로 느려집니다).
fn profile_enabled() -> bool {
    zoro_runtime::env::var("ZORO_PROFILE").ok_or(()).map(|v| v == "1").unwrap_or(false)
}

/// `BLUEPRINT_ZORO_TRACE=1` 이면 층마다 출력의 체크섬을 표준 오류로 냅니다 (재현성 진단용, 느려짐).
fn layer_trace_enabled() -> bool {
    zoro_runtime::env::var("ZORO_TRACE").ok_or(()).map(|v| v == "1").unwrap_or(false)
}

/// 한 번에 처리하는 토큰 수의 상한. 판단 프롬프트는 이보다 훨씬 짧습니다.
pub const MAX_TOKENS: usize = 8192;
/// 텍스트 블록을 올리는 방식을 정하는 환경 변수: `auto`(기본) · `resident`(= 0) · 숫자 N (블록 N 개씩 올렸다 내림)
pub const STREAM_ENV: &str = "ZOROGRAVITY_ZORO_STREAM_BLOCKS";
/// ROCm: 3행까지는 순전파 비용이 조금만 늘어서 마스크까지 싣는 편이 빠릅니다 (토큰당 35.7 → 30.2 ms).
const ROCM_SPECULATION: Speculation = Speculation { masks: 2, lookup: 2, width: 3 };
/// Vulkan · 블록 디퓨전 설정이 없는 파일: 문맥에서 찾은 후보만 씁니다 (Vulkan 80.0 → 74.9 ms, 마스크를 실으면 88.1 ms).
const LOOKUP_ONLY: Speculation = Speculation { masks: 0, lookup: 2, width: 3 };

/// 올릴 때 한 번 하는 변환.
///
/// - 디코더 RMSNorm 가중치는 0 근처에서 시작하는 형태(`정규화 × (1 + w)`)라서 1 을 더해 둡니다.
/// - `A_log` 는 감쇠율 `−exp(A_log)` 로 바꿔 둡니다.
///
/// 선형 주의 안의 게이트 정규화(`ssm_norm`)는 가중치를 그대로 곱하므로 건드리지 않습니다.
pub const PREPARE: Prepare = Prepare { touches: prepared, apply: prepare };

const ZERO_CENTERED: [&str; 5] =
    [".attn_norm.weight", ".post_attention_norm.weight", ".attn_q_norm.weight", ".attn_k_norm.weight", "output_norm.weight"];

fn prepared(name: &str) -> bool {
    name.ends_with(".ssm_a")
        || name == vision::PATCH_EMBED
        || ZERO_CENTERED.iter().any(|s| name.ends_with(s))
        || (name.starts_with("model.visual.")
            && (name.ends_with(".bias") || name.ends_with("norm.weight") || name.ends_with("norm1.weight") || name.ends_with("norm2.weight")))
}

fn prepare(name: &str, t: Tensor) -> candle_core::Result<Tensor> {
    if name == vision::PATCH_EMBED {
        // 비전 패치 임베딩: 같은 프레임 두 장의 시간축을 더해 선형 가중치로 (`zoro::vision`)
        vision::prepare_patch_embed(t)
    } else if name.ends_with(".ssm_a") {
        t.exp()?.neg()
    } else if ZERO_CENTERED.iter().any(|s| name.ends_with(s)) {
        t.affine(1.0, 1.0)
    } else if name.starts_with("model.visual.") && t.rank() == 1 && t.dtype() != DType::F32 {
        t.to_dtype(DType::F32)
    } else {
        Ok(t)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    /// 예산에 모두 들어가면 상주, 아니면 예산에 맞는 구간으로 나눠 스트리밍
    Auto,
    /// 항상 모든 블록을 상주 (예산을 넘으면 오류)
    Resident,
    /// 블록 N 개씩 올렸다 내림
    Chunks(usize),
}

impl StreamMode {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "auto" => Ok(Self::Auto),
            "0" | "resident" => Ok(Self::Resident),
            n => match n.parse::<usize>() {
                Ok(k) if k > 0 => Ok(Self::Chunks(k)),
                _ => bail!("{STREAM_ENV}={n:?}: auto, resident, 또는 양의 정수여야 합니다"),
            },
        }
    }

    pub fn from_env() -> Result<Self> {
        match zoro_runtime::env::var("ZORO_STREAM_BLOCKS").ok_or(()) {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }
}

/// 블록별 바이트 수를 `limit` 안에서 이어 붙여 구간으로 나눕니다. 블록 하나가 `limit` 보다 커도 그 블록은 구간 하나가 됩니다
/// (올릴 때 예산 오류로 알려 줍니다).
pub fn chunk_ranges(per_block: &[u64], limit: u64) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut used) = (0usize, 0u64);
    for (i, &b) in per_block.iter().enumerate() {
        if i > start && used.saturating_add(b) > limit {
            ranges.push(start..i);
            start = i;
            used = 0;
        }
        used = used.saturating_add(b);
    }
    if start < per_block.len() {
        ranges.push(start..per_block.len());
    }
    ranges
}

/// 모든 블록을 구간 하나로
fn whole(n: usize) -> Vec<Range<usize>> {
    std::iter::once(0..n).collect()
}

fn plan_phases(cfg: &ZoroConfig, spec: &ModelSpec, device: &Device, budget: Budget, mode: StreamMode) -> Result<Vec<Phase>> {
    let n = cfg.n_layers;
    let per_block = (0..n)
        .map(|i| spec_group_bytes(spec, Group::blocks(i..i + 1), device))
        .collect::<Result<Vec<_>>>()?;
    let output = spec_group_bytes(spec, Group::Output, device)?;
    let ranges: Vec<Range<usize>> = match mode {
        StreamMode::Resident => whole(n),
        StreamMode::Chunks(k) => (0..n).step_by(k).map(|s| s..(s + k).min(n)).collect(),
        StreamMode::Auto => match budget.max_bytes() {
            None => whole(n),
            Some(max) if per_block.iter().sum::<u64>() + output <= max => whole(n),
            Some(max) => chunk_ranges(&per_block, max.saturating_sub(output)),
        },
    };
    let last = ranges.len() - 1;
    Ok(ranges
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            let name = format!("zoro:블록 {}..{}", r.start, r.end);
            let mut groups = vec![Group::blocks(r)];
            if i == last {
                groups.push(Group::Output);
            }
            Phase::new(name, groups)
        })
        .collect())
}

/// 파일(및 Bonsai 사이드카)의 텐서 모양이 이 구조 값과 맞는지 확인해, 잘못된 파일을 첫 순전파 전에 알립니다.
fn validate_tensors(cfg: &ZoroConfig, spec: &ModelSpec) -> Result<()> {
    let check = |name: &str, want: &[usize]| -> Result<()> {
        let got = spec.tensor_dims(name)?;
        if got != want {
            bail!("{name} 의 모양이 {want:?} 이어야 하는데 {got:?} 입니다");
        }
        Ok(())
    };
    let h = cfg.hidden;
    check("token_embd.weight", &[cfg.vocab, h])?;
    check("output_norm.weight", &[h])?;
    for i in 0..cfg.n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        check(&p("attn_norm.weight"), &[h])?;
        check(&p("post_attention_norm.weight"), &[h])?;
        check(&p("ffn_gate.weight"), &[cfg.ffn, h])?;
        check(&p("ffn_up.weight"), &[cfg.ffn, h])?;
        check(&p("ffn_down.weight"), &[h, cfg.ffn])?;
        match cfg.kind(i) {
            LayerKind::LinearAttention => {
                check(&p("attn_qkv.weight"), &[cfg.gdn_conv_dim(), h])?;
                check(&p("attn_gate.weight"), &[cfg.gdn_value_dim(), h])?;
                check(&p("ssm_beta.weight"), &[cfg.gdn_v_heads, h])?;
                check(&p("ssm_alpha.weight"), &[cfg.gdn_v_heads, h])?;
                check(&p("ssm_out.weight"), &[h, cfg.gdn_value_dim()])?;
                check(&p("ssm_conv1d.weight"), &[cfg.gdn_conv_dim(), 1, cfg.conv_kernel])?;
                check(&p("ssm_dt.bias"), &[cfg.gdn_v_heads])?;
                check(&p("ssm_a"), &[cfg.gdn_v_heads])?;
                check(&p("ssm_norm.weight"), &[cfg.gdn_v_dim])?;
            }
            LayerKind::FullAttention => {
                check(&p("attn_q.weight"), &[cfg.q_proj_rows(), h])?;
                check(&p("attn_k.weight"), &[cfg.n_kv_heads * cfg.head_dim, h])?;
                check(&p("attn_v.weight"), &[cfg.n_kv_heads * cfg.head_dim, h])?;
                check(&p("attn_output.weight"), &[h, cfg.n_heads * cfg.head_dim])?;
                check(&p("attn_q_norm.weight"), &[cfg.head_dim])?;
                check(&p("attn_k_norm.weight"), &[cfg.head_dim])?;
            }
        }
    }
    Ok(())
}

/// 층 하나의 이어 읽기 상태
enum LayerState {
    Linear(Option<GdnState>),
    Full(LayerCache),
}

/// 지금까지 읽은 토큰의 상태. 층마다 전체 주의의 키 · 값이나 선형 주의의 순환 상태를 담습니다.
pub struct ZoroState {
    layers: Vec<LayerState>,
    len: usize,
    /// 다음 토큰의 RoPE 위치 − 읽은 토큰 수. 글만 읽었으면 0 이고, 이미지를 읽었으면 이미지 토큰 수보다 위치가 적게 늘어 음수입니다
    /// (이미지 토큰은 격자 위치를 갖고, 다음 글은 격자 최댓값 + 1 부터: transformers `get_rope_index` 의 `rope_deltas`).
    delta: i64,
}

impl ZoroState {
    /// 지금까지 읽은 토큰 수
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 다음 토큰의 RoPE 위치
    fn position(&self) -> usize {
        (self.len as i64 + self.delta).max(0) as usize
    }
}

/// 토큰마다 (시간, 높이, 너비) 위치. 글은 세 축이 같고, 이미지 토큰은 (시작, 시작 + 행, 시작 + 열) 입니다.
pub type Pos3 = [u32; 3];

/// 인터리브 M-RoPE 의 주파수 i 가 쓰는 축 (transformers `apply_interleaved_mrope`): 높이는 i % 3 == 1 이고 i < 3 × 높이 몫,
/// 너비는 i % 3 == 2 이고 i < 3 × 너비 몫, 나머지는 시간 축. 글만 읽으면 세 축이 같아 1차원 RoPE 와 같습니다.
pub fn mrope_axis(i: usize, sections: [usize; 3]) -> usize {
    if i % 3 == 1 && i < 3 * sections[1] {
        1
    } else if i % 3 == 2 && i < 3 * sections[2] {
        2
    } else {
        0
    }
}

/// 3축 위치의 RoPE 표 (앞쪽 `rope_dim` 차원을 앞뒤 절반으로 회전, 주파수마다 축은 [`mrope_axis`])
pub fn mrope(pos: &[Pos3], rope_dim: usize, theta: f64, sections: [usize; 3], device: &Device) -> Result<Rope> {
    let half = rope_dim / 2;
    let inv_axes: Vec<(usize, f64)> = (0..half)
        .map(|i| (mrope_axis(i, sections), theta.powf(-(2.0 * i as f64) / rope_dim as f64)))
        .collect();
    let (mut cos, mut sin) = (Vec::with_capacity(pos.len() * half), Vec::with_capacity(pos.len() * half));
    for p in pos {
        for &(axis, inv) in &inv_axes {
            let a = p[axis] as f64 * inv;
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    Rope::from_tables(Tensor::from_vec(cos, (pos.len(), half), device)?, Tensor::from_vec(sin, (pos.len(), half), device)?)
}

/// 프롬프트 안 이미지 한 장의 자리: `ids[at..at + rows × cols]` 가 `<|image_pad|>` 이고, 그 자리에 이미지 토큰을 넣습니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSlot {
    pub at: usize,
    /// 병합 뒤 이미지 토큰 격자
    pub rows: usize,
    pub cols: usize,
}

impl ImageSlot {
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }

    /// 프롬프트 `n` 토큰의 3축 위치와, 프롬프트 다음 토큰의 위치 − n (`ZoroState::delta`)
    pub fn positions(&self, n: usize) -> (Vec<Pos3>, i64) {
        let mut out = Vec::with_capacity(n);
        for t in 0..self.at as u32 {
            out.push([t; 3]);
        }
        let base = self.at as u32;
        for r in 0..self.rows as u32 {
            for c in 0..self.cols as u32 {
                out.push([base, base + r, base + c]);
            }
        }
        let after = base + self.rows.max(self.cols) as u32;
        for j in 0..(n - self.at - self.tokens()) as u32 {
            out.push([after + j; 3]);
        }
        let next = after as i64 + (n - self.at - self.tokens()) as i64;
        (out, next - n as i64)
    }
}

/// 프롬프트 안 오디오 소프트 토큰 구간: `ids[at..at + tokens]` 가 `<|audio_pad|>` 이고, 그 자리에 `[tokens, hidden]` 을 넣습니다.
/// 3축 위치는 시간 창 순서를 따라 `[p+k, p+k, p+k]` 로 늘어납니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioSlot {
    pub at: usize,
    pub tokens: usize,
}

/// 텍스트 · 비전(`2×2` 격자) · 오디오(순차 시간 좌표) 구간이 섞인 프롬프트의 3축 mRoPE 위치와 다음 토큰 `delta` 를 계산합니다.
pub fn multimodal_positions(n: usize, vision: Option<ImageSlot>, audio: Option<AudioSlot>) -> Result<(Vec<Pos3>, i64)> {
    #[derive(Clone, Copy)]
    enum Kind {
        Vis(usize, usize),
        Aud(usize),
    }
    let mut spans: Vec<(usize, usize, Kind)> = Vec::new();
    if let Some(v) = vision {
        spans.push((v.at, v.tokens(), Kind::Vis(v.rows, v.cols)));
    }
    if let Some(a) = audio {
        spans.push((a.at, a.tokens, Kind::Aud(a.tokens)));
    }
    spans.sort_by_key(|s| s.0);
    for (idx, &(at, len, _)) in spans.iter().enumerate() {
        if len == 0 {
            bail!("모달리티 슬롯 길이는 1 이상이어야 합니다");
        }
        if at + len > n {
            bail!("모달리티 슬롯 ({at}..{}) 이 프롬프트 길이 {n} 를 넘습니다", at + len);
        }
        if idx + 1 < spans.len() && at + len > spans[idx + 1].0 {
            bail!("모달리티 슬롯 ({at}..{}) 와 ({}) 이 겹칩니다", at + len, spans[idx + 1].0);
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut cursor = 0usize;
    let mut pos = 0u32;
    for (at, len, kind) in spans {
        while cursor < at {
            out.push([pos; 3]);
            cursor += 1;
            pos += 1;
        }
        match kind {
            Kind::Vis(rows, cols) => {
                for r in 0..rows as u32 {
                    for c in 0..cols as u32 {
                        out.push([pos, pos + r, pos + c]);
                    }
                }
                cursor += len;
                pos += rows.max(cols) as u32;
            }
            Kind::Aud(toks) => {
                for k in 0..toks as u32 {
                    out.push([pos + k; 3]);
                }
                cursor += len;
                pos += toks as u32;
            }
        }
    }
    while cursor < n {
        out.push([pos; 3]);
        cursor += 1;
        pos += 1;
    }
    Ok((out, pos as i64 - n as i64))
}

/// 선형 주의에 넣은 순환 입력. 앞 몇 토큰만 상태에 넣을 때 이 값으로 그 자리의 상태를 다시 계산합니다.
struct GdnInputs {
    mixed: Tensor,
    a: Tensor,
    b: Tensor,
}

/// 아직 상태에 넣지 않은 층 하나의 결과
enum PendingLayer {
    Linear { next: GdnState, inputs: Option<GdnInputs> },
    Full { kt: Tensor, v: Tensor },
}

/// 새 토큰을 읽은 결과. 상태에 넣을지, 앞 몇 개만 넣을지는 호출자가 정합니다 (초안은 버리고, 검증은 어긋나기 전까지만 넣습니다).
struct PendingRead {
    layers: Vec<PendingLayer>,
    n: usize,
}

/// 층 하나를 어떻게 이어 읽는가
#[derive(Clone, Copy)]
struct LayerRead<'a> {
    state: &'a LayerState,
    /// 앞 몇 토큰만 상태에 넣을 수 있도록 순환 입력을 들고 있는가
    partial: bool,
}

/// 글쓰기 설정
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    /// 이 토큰이 나오면 멈춥니다.
    pub stop: Vec<u32>,
    /// 순전파 하나에 실어 보내는 추측의 양. 얼마이든 같은 글이 나옵니다.
    pub speculation: Speculation,
}

impl GenerateOptions {
    pub fn new(max_tokens: usize, stop: Vec<u32>) -> Self {
        Self { max_tokens, stop, speculation: Speculation::NONE }
    }

    pub fn with_speculation(mut self, speculation: Speculation) -> Self {
        self.speculation = speculation;
        self
    }
}

/// 글쓰기 결과 (토큰 번호)
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedIds {
    pub tokens: Vec<u32>,
    /// 토큰마다 모델이 준 확률
    pub confidences: Vec<f32>,
    /// 끝 토큰으로 멈췄는가 (아니면 길이 제한이나 반복으로 멈춤)
    pub finished: bool,
    /// 같은 말을 되풀이해서 멈췄는가
    pub looped: bool,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// 순전파 횟수
    pub reads: usize,
    /// 검증에 넘긴 후보 수와 그중 채택한 수
    pub drafted: usize,
    pub accepted: usize,
}

/// 한국어 합성 증류 오프라인 추적 결과 (`ZoroModel::forward_trace_ko`)
pub struct KoTraceOutput {
    /// `capture_layer` 직후 은닉 상태 `[T, hidden]` (CPU `F16`)
    pub x_in: Tensor,
    /// `output_norm` 적용 후 최종 은닉 상태 `[T, hidden]` (CPU `F32`)
    pub final_hidden: Tensor,
    /// 실제 적용된 `output_norm.weight` (`1 + w`, `[hidden]`, CPU `F32`)
    pub output_norm_eff: Tensor,
    /// 정답 구간 `[ans_start..T)` 상위 `topk` 토큰 ID `[T_ans, topk]` (CPU `U32`)
    pub top_ids: Tensor,
    /// 정답 구간 상위 `topk` 로짓 값 `[T_ans, topk]` (CPU `F32`)
    pub top_vals: Tensor,
    /// 정답 구간 전체 어휘 `logsumexp` `[T_ans]` (CPU `F32`)
    pub lse: Tensor,
    /// 인과 마스크 프로브 `[B * (1 + mask_k), hidden]` (`capture_layer` 직후, CPU `F16`)
    pub mask_x_in: Option<Tensor>,
    /// 실제 추출된 경계 위치 `t_b` 목록 `[B]`
    pub mask_positions: Vec<usize>,
}

/// 끝이 같은 토큰 묶음의 반복인가. 묶음을 세 번 이상, 합쳐서 `MIN_SPAN` 토큰 이상 되풀이하면 그만 씁니다.
/// 숫자는 한 자가 한 토큰이라 `500,000` 의 `000` 처럼 짧은 반복은 정상입니다.
fn is_looping(tokens: &[u32]) -> bool {
    const MAX_PERIOD: usize = 32;
    const MIN_SPAN: usize = 12;
    (1..=MAX_PERIOD).any(|p| {
        let span = (3 * p).max(MIN_SPAN.div_ceil(p) * p);
        let n = tokens.len();
        n >= span && (p..span).all(|i| tokens[n - 1 - i] == tokens[n - 1 - i + p])
    })
}

/// 전체 주의의 마스크. 층마다 같아서 순전파마다 한 번만 올립니다.
enum Masks {
    /// 상태 없이 프롬프트 전체를 읽을 때
    Whole(Causal),
    /// 상태에 이어 읽을 때
    Stepping(StepMask),
}

/// 순전파 한 번 동안 공유하는 값
struct Ctx {
    rope: Rope,
    masks: Masks,
    gdn: GdnConfig,
    /// 선형 주의의 핵심을 장치 커널로 계산할 수 있는가 (아니면 CPU 커널)
    gdn_native: bool,
}

pub struct ZoroModel {
    cfg: ZoroConfig,
    spec: ModelSpec,
    residency: SharedResidency,
    stream_mode: StreamMode,
    plan: Vec<Phase>,
    /// 블록 디퓨전 설정. 없으면 초안을 쓰지 않습니다.
    diffusion: Option<BlockDiffusion>,
    /// 장치 커널이 없을 때 쓰는 선형 주의 작은 텐서(층당 약 130 KB)의 CPU 사본. 가중치 상주와 별개로 RAM 에 남습니다.
    host: Mutex<HashMap<usize, Arc<GdnWeights>>>,
    /// 🌟 [VOCAB TRIM] 잘라 낸 출력 투영: 묶인 임베딩 표 `token_embd.weight` 에서 남긴 행만의 행 보기 (`ai::trim`, 새 파일 없음).
    /// 없으면 묶인 임베딩 표 전체로 곱합니다. 문서 언어를 알면 바꿉니다 ([`ZoroModel::retrim`]).
    head: std::sync::RwLock<Option<Arc<HeadMap>>>,
    trim: Option<zoro_runtime::trim::HeadSource>,
}

impl ZoroModel {
    pub fn new(file: Arc<WeightFile>, residency: SharedResidency, mode: StreamMode) -> Result<Self> {
        Self::new_with_sidecar(file, None, residency, mode)
    }

    pub fn new_with_sidecar(
        file: Arc<WeightFile>,
        sidecar: Option<Arc<BonsaiSidecar>>,
        residency: SharedResidency,
        mode: StreamMode,
    ) -> Result<Self> {
        let cfg = ZoroConfig::from_file(&file)?;
        let mut spec = ModelSpec::new(ModelId::Zoro, Arc::clone(&file)).with_prepare(PREPARE);
        if let Some(sc) = sidecar {
            spec = spec.with_sidecar(sc);
        }
        validate_tensors(&cfg, &spec)?;
        let (device, budget) = {
            let r = residency.lock().unwrap_or_else(|p| p.into_inner());
            (r.device().clone(), r.budget())
        };
        let plan = plan_phases(&cfg, &spec, &device, budget, mode)?;
        let diffusion = BlockDiffusion::from_file(&file)?.map(|d| d.validate(cfg.vocab)).transpose()?;
        let head = HeadMap::from_file(&file, "zoro", cfg.vocab)?.map(Arc::new);
        Ok(Self {
            cfg,
            spec,
            residency,
            stream_mode: mode,
            plan,
            diffusion,
            host: Mutex::new(HashMap::new()),
            head: std::sync::RwLock::new(head),
            trim: None,
        })
    }

    /// Ternary Bonsai 사이드카 파일을 붙이고 단계 계획을 재계산합니다.
    pub fn with_sidecar(mut self, sidecar: Arc<BonsaiSidecar>) -> Result<Self> {
        self.spec = self.spec.with_sidecar(sidecar);
        let (device, budget) = {
            let r = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            (r.device().clone(), r.budget())
        };
        self.plan = plan_phases(&self.cfg, &self.spec, &device, budget, self.stream_mode)?;
        Ok(self)
    }

    /// 런타임 LoRA 어댑터를 붙이고 단계 계획을 재계산합니다.
    pub fn with_lora(mut self, lora: Arc<zoro_runtime::lora::LoraOverlay>) -> Result<Self> {
        self.spec = self.spec.with_lora(lora);
        let (device, budget) = {
            let r = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            (r.device().clone(), r.budget())
        };
        self.plan = plan_phases(&self.cfg, &self.spec, &device, budget, self.stream_mode)?;
        Ok(self)
    }

    /// 🌟 [VOCAB TRIM] 출력 투영을 잘라 냅니다 (`BLUEPRINT_TRIM` · `BLUEPRINT_TRIM_LANGS`, 기본 `full` · 문서 언어 자동).
    /// 묶인 임베딩 표에서 남긴 행만 행 보기로 두므로 파일은 그대로이고, 글쓰기 때 그 행만 장치에 올라옵니다.
    pub fn with_trim(mut self, tokenizer: &zoro_runtime::tokenizer::ModelTokenizer) -> Result<Self> {
        let src = zoro_runtime::trim::HeadSource::from_env("zoro", "token_embd.weight", None)?;
        let head = src.head_for(&self.spec.file, tokenizer, self.cfg.vocab, src.langs)?.map(Arc::new);
        *self.head.write().unwrap_or_else(|p| p.into_inner()) = head;
        self.trim = Some(src);
        Ok(self)
    }

    /// 🌟 [DOC LANG] 문서 언어로 출력 투영을 다시 자릅니다. 바뀌면 올라와 있는 출력 투영 묶음을 내립니다.
    pub fn retrim(&self, tokenizer: &zoro_runtime::tokenizer::ModelTokenizer, langs: zoro_runtime::trim::Langs) -> Result<bool> {
        let Some(src) = &self.trim else { return Ok(false) };
        let next = src.head_for(&self.spec.file, tokenizer, self.cfg.vocab, langs)?;
        let changed = {
            let mut cur = self.head.write().unwrap_or_else(|p| p.into_inner());
            let changed = cur.as_ref().map(|h| &h.kept) != next.as_ref().map(|h| &h.kept);
            *cur = next.map(Arc::new);
            changed
        };
        if changed {
            let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            res.release(Group::Head)?;
        }
        Ok(changed)
    }

    /// `BLUEPRINT_TRIM_LANGS=auto` 인가
    pub fn trim_auto(&self) -> bool {
        self.trim.as_ref().is_some_and(|t| t.auto)
    }

    /// 지금 남긴 행 수 (자르지 않았으면 전체 어휘)
    pub fn head_rows(&self) -> usize {
        self.current_head().map_or(self.cfg.vocab, |h| h.kept.len())
    }

    fn current_head(&self) -> Option<Arc<HeadMap>> {
        self.head.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// 올릴 때 이 배분으로 다시 양자화합니다 (정밀도 배분 측정용, [`ModelSpec::with_requant`]).
    pub fn with_requant(mut self, label: impl Into<String>, requant: Requant) -> Self {
        self.spec = self.spec.with_requant(label, requant);
        self
    }

    /// 지금의 잘라 낸 출력 투영 (없으면 묶인 임베딩 표 전체)
    pub fn head(&self) -> Option<Arc<HeadMap>> {
        self.current_head()
    }

    /// 다시 양자화할 때 이 중요도 행렬을 씁니다.
    pub fn with_imatrix(mut self, imatrix: Arc<zoro_runtime::pyramid::Imatrix>) -> Self {
        self.spec = self.spec.with_imatrix(imatrix);
        self
    }

    /// 올릴 때 양자화하는 텐서의 재료를 이 원본 BF16 에서 읽습니다.
    pub fn with_original(mut self, original: Arc<zoro_runtime::original::Original>) -> Self {
        self.spec = self.spec.with_original(original);
        self
    }

    /// 블록 디퓨전 설정을 정합니다.
    pub fn with_diffusion(mut self, diffusion: Option<BlockDiffusion>) -> Result<Self> {
        self.diffusion = diffusion.map(|d| d.validate(self.cfg.vocab)).transpose()?;
        Ok(self)
    }

    /// 이 장치와 파일에 알맞은 추측의 양
    pub fn default_speculation(&self) -> Speculation {
        let device = self.residency.lock().unwrap_or_else(|p| p.into_inner()).device().clone();
        speculation_for(&device, self.diffusion.is_some())
    }

    /// 비전 타워를 따로 둔 파일을 붙입니다.
    pub fn with_mmproj(mut self, mmproj: Arc<WeightFile>) -> Self {
        self.spec = self.spec.with_mmproj(mmproj);
        self
    }

    pub fn config(&self) -> &ZoroConfig {
        &self.cfg
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// 단계 계획 (구간이 하나면 상주, 여럿이면 스트리밍)
    pub fn plan(&self) -> &[Phase] {
        &self.plan
    }

    /// 토큰 번호들을 읽어 최종 정규화까지 마친 은닉 상태 `[T, hidden]` 를 장치 위에 돌려줍니다.
    pub fn hidden_states(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self.hidden_states_pair(ids)?.1)
    }

    /// 최종 정규화 전 · 후의 은닉 상태 `([T, hidden], [T, hidden])`
    pub fn hidden_states_pair(&self, ids: &[u32]) -> Result<(Tensor, Tensor)> {
        self.check_ids(ids)?;
        if ids.len() > MAX_TOKENS {
            bail!("토큰 {}개는 한 번에 처리할 수 있는 {MAX_TOKENS}개를 넘습니다", ids.len());
        }
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let device = res.device().clone();
        let t = ids.len();

        // 임베딩 표는 올리지 않고 필요한 행만 파일에서 읽습니다.
        let x = self.spec.file.gather_rows("token_embd.weight", ids, &device)?;
        let gdn = gdn_config(&self.cfg);
        let ctx = Ctx {
            rope: Rope::new(t, self.cfg.rope_dim, self.cfg.rope_theta, &device)?,
            masks: Masks::Whole(Causal::new(t, ATTN_QUERY_CHUNK, &device)?),
            gdn_native: gdn_on_device(&device, &gdn),
            gdn,
        };
        self.run_prefill_blocks(&mut res, &ctx, x)
    }

    /// 0-Generation 멀티모달 프리필 (Gate 3 포인터 판단 전용): 640 MB 임베딩 표(`lm_head`)를 올리지 않고
    /// ① `Group::Vision` 적재 → 이미지 토큰 CPU 추출 및 해제 → ② CPU 오디오 소프트 토큰 준비 → ③ 텍스트 블록 + `mrope` 1회 프리필 순서로 실행합니다.
    pub fn hidden_states_multimodal(
        &self,
        ids: &[u32],
        vision: Option<(&vision::VisionImage, ImageSlot)>,
        audio: Option<(&Tensor, AudioSlot)>,
    ) -> Result<Tensor> {
        let vision_cpu = if let Some((img, v_slot)) = vision {
            let cfg = self.vision_config()?;
            if img.n_tokens(cfg.merge) != v_slot.tokens() || (img.grid_h / cfg.merge, img.grid_w / cfg.merge) != (v_slot.rows, v_slot.cols) {
                bail!(
                    "이미지 토큰 격자 {} × {} 가 자리 {} × {} 와 다릅니다",
                    img.grid_h / cfg.merge,
                    img.grid_w / cfg.merge,
                    v_slot.rows,
                    v_slot.cols
                );
            }
            let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            let handles = res.enter(&self.spec, &Phase::new("zoro:비전", [Group::Vision]))?;
            let device = res.device().clone();
            Some((vision::encode(&cfg, &handles[0], img, &device)?.to_device(&Device::Cpu)?, v_slot))
        } else {
            None
        };
        self.hidden_states_preencoded(ids, vision_cpu.as_ref().map(|(t, s)| (t, *s)), audio)
    }

    /// 이미 CPU 에 추출된 비전 · 오디오 소프트 토큰으로 `lm_head` 없이 1회 프리필 은닉 상태 `[T, hidden]` 을 구합니다.
    pub fn hidden_states_preencoded(
        &self,
        ids: &[u32],
        vision: Option<(&Tensor, ImageSlot)>,
        audio: Option<(&Tensor, AudioSlot)>,
    ) -> Result<Tensor> {
        self.check_ids(ids)?;
        if ids.len() > MAX_TOKENS {
            bail!("토큰 {}개는 한 번에 처리할 수 있는 {MAX_TOKENS}개를 넘습니다", ids.len());
        }
        let v_slot = vision.map(|(_, s)| s);
        let a_slot = audio.map(|(_, s)| s);
        if let Some((vt, vs)) = vision {
            if vt.dims() != [vs.tokens(), self.cfg.hidden] {
                bail!("비전 소프트 토큰 모양 {:?} != [{}, {}]", vt.dims(), vs.tokens(), self.cfg.hidden);
            }
        }
        if let Some((at_t, as_slot)) = audio {
            if at_t.dims() != [as_slot.tokens, self.cfg.hidden] {
                bail!("오디오 소프트 토큰 모양 {:?} != [{}, {}]", at_t.dims(), as_slot.tokens, self.cfg.hidden);
            }
        }
        let t = ids.len();
        let (pos, _) = multimodal_positions(t, v_slot, a_slot)?;

        let mut spans: Vec<(usize, usize, &Tensor)> = Vec::new();
        if let Some((vt, vs)) = vision {
            spans.push((vs.at, vs.tokens(), vt));
        }
        if let Some((at_t, as_slot)) = audio {
            spans.push((as_slot.at, as_slot.tokens, at_t));
        }
        spans.sort_by_key(|s| s.0);

        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let device = res.device().clone();
        let mut parts: Vec<Tensor> = Vec::new();
        let mut cursor = 0usize;
        for (at, len, tensor) in spans {
            if cursor < at {
                parts.push(self.spec.file.gather_rows("token_embd.weight", &ids[cursor..at], &device)?);
            }
            parts.push(tensor.to_dtype(DType::F32)?.to_device(&device)?);
            cursor = at + len;
        }
        if cursor < t {
            parts.push(self.spec.file.gather_rows("token_embd.weight", &ids[cursor..], &device)?);
        }
        let x = if parts.len() == 1 {
            parts.into_iter().next().unwrap()
        } else {
            Tensor::cat(&parts, 0)?
        };

        let gdn = gdn_config(&self.cfg);
        let ctx = Ctx {
            rope: mrope(&pos, self.cfg.rope_dim, self.cfg.rope_theta, self.cfg.rope_sections, &device)?,
            masks: Masks::Whole(Causal::new(t, ATTN_QUERY_CHUNK, &device)?),
            gdn_native: gdn_on_device(&device, &gdn),
            gdn,
        };
        Ok(self.run_prefill_blocks(&mut res, &ctx, x)?.1)
    }

    fn run_prefill_blocks(&self, res: &mut Residency, ctx: &Ctx, mut x: Tensor) -> Result<(Tensor, Tensor)> {
        let t = x.dim(0)?;
        let profile = profile_enabled();
        let mut spent = [std::time::Duration::ZERO; 3]; // 선형 주의 층 · 전체 주의 층 · 기타(적재 포함)
        let started = std::time::Instant::now();
        let mut before_norm = None;
        for phase in &self.plan {
            // 이 단계가 쓰는 묶음만 올라온 상태로 만듭니다 (이전 구간은 여기서 내려갑니다).
            let loaded = res.enter(&self.spec, phase)?;
            for l in &loaded {
                match l.group() {
                    Group::Blocks { start, end } => {
                        for i in start as usize..end as usize {
                            let t0 = std::time::Instant::now();
                            x = self.layer(ctx, l, i, x, None)?.0;
                            if layer_trace_enabled() {
                                // 진단: 층 출력의 체크섬. 두 번의 실행을 비교해 처음 달라지는 층을 찾습니다.
                                let v = x.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
                                let sum: f64 = v.iter().map(|e| *e as f64).sum();
                                let sq: f64 = v.iter().map(|e| (*e as f64) * (*e as f64)).sum();
                                let bits = v.iter().fold(0u64, |a, e| a.wrapping_mul(1_000_003).wrapping_add(e.to_bits() as u64));
                                eprintln!("{} 층 {i:>2} {:?} 합 {sum:+.9e} 제곱합 {sq:.9e} 비트 {bits:016x}", zoro_runtime::env::tag("TRACE"), self.cfg.kind(i));
                            }
                            if profile {
                                // 장치 작업이 끝난 시간을 재려고 값을 한 번 읽습니다 (프로필 모드에서만).
                                let _ = x.narrow(0, 0, 1)?.to_device(&Device::Cpu)?;
                                let k = if self.cfg.kind(i) == LayerKind::LinearAttention { 0 } else { 1 };
                                spent[k] += t0.elapsed();
                            }
                        }
                    }
                    Group::Output => {
                        let normed = rms_norm(&x, l.dense("output_norm.weight")?, self.cfg.rms_eps)?;
                        before_norm = Some(std::mem::replace(&mut x, normed));
                    }
                    other => bail!("zoro 단계에 예상하지 못한 묶음: {other}"),
                }
            }
            // `loaded` 는 이 반복이 끝나면서 놓입니다. 다음 단계에서 이전 구간을 내릴 수 있어야 하기 때문입니다.
        }
        if profile {
            spent[2] = started.elapsed().saturating_sub(spent[0] + spent[1]);
            eprintln!(
                "{} 토큰 {t}개: 선형 주의 층 합계 {:.0} ms · 전체 주의 층 합계 {:.0} ms · 나머지(적재 · 임베딩 · 정규화) {:.0} ms",
                zoro_runtime::env::tag("PROFILE"),
                spent[0].as_secs_f64() * 1e3,
                spent[1].as_secs_f64() * 1e3,
                spent[2].as_secs_f64() * 1e3,
            );
        }
        let before = before_norm.ok_or_else(|| anyhow!("단계 계획에 출력 정규화가 없습니다"))?;
        Ok((before, x))
    }

    /// 쓸 단계의 파일을 배경에서 미리 읽습니다.
    pub fn announce(&self) {
        self.spec.announce(&self.generation_phase());
    }

    /// 글쓰기에 쓰는 묶음: 텍스트 블록 전부 · 출력 정규화 · 출력 투영. 출력 투영은 잘라 냈으면 남긴 행의 행 보기(`Group::Head`),
    /// 아니면 묶인 임베딩 표 전체(`Group::Embedding`)입니다.
    pub fn generation_phase(&self) -> Phase {
        let projection = if self.current_head().is_some() { Group::Head } else { Group::Embedding };
        Phase::new("zoro:글쓰기", [Group::blocks(0..self.cfg.n_layers), Group::Output, projection])
    }

    /// 정규화한 은닉 상태의 행마다 다음 토큰과 확률. `table` 은 글쓰기 단계의 출력 투영 묶음입니다.
    /// Pack A/C: 장치 내 `logits_argmax_cs` + `lse` 로 `[n, V]` 전체 D2H 전송을 제거합니다.
    fn next_tokens(&self, table: &Loaded, h: &Tensor) -> Result<Vec<(u32, f32)>> {
        let map = self.current_head();
        head::top1_on_device(table, "token_embd.weight", map.as_deref(), None, &h.contiguous()?)
    }

    /// teacher forcing 진단: 프롬프트 뒤에 `targets` 를 한 번에 읽어, 자리마다 (그 토큰의 음의 로그 확률, 모델의 1위 토큰).
    /// 같은 프롬프트를 기준 모델(q8)이 쓴 글로 다른 양자화 배분을 견줄 때 씁니다 (`examples/quant_screen.rs`).
    pub fn score_text(&self, prompt: &[u32], targets: &[u32]) -> Result<Vec<(f32, u32)>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = prompt.to_vec();
        ids.extend_from_slice(&targets[..targets.len() - 1]);
        self.check_ids(&ids)?;
        // Stream transformer blocks in chunks when full-model residency exceeds VRAM budget (e.g. 4 GB RTX 3050).
        let h = self.hidden_states(&ids)?;
        let rows = h.narrow(0, prompt.len() - 1, targets.len())?.contiguous()?;
        let projection = if self.current_head().is_some() { Group::Head } else { Group::Embedding };
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let loaded = res.enter(&self.spec, &Phase::new("zoro:score_head", [projection]))?;
        head::score(&loaded[0], "token_embd.weight", self.current_head().as_deref(), &rows, targets)
    }

    pub fn new_state(&self) -> ZoroState {
        self.new_state_with(None)
    }

    /// 코덱이 있으면 전체 주의의 키 · 값을 FP8 로 압축해 보관합니다. 선형 주의의 순환 상태는 그대로입니다.
    pub fn new_state_with(&self, codec: Option<Arc<KvCodec>>) -> ZoroState {
        self.new_state_with_capacity(codec, 0)
    }

    /// 코덱과 예상 총 토큰 수(`planned_tokens`)로 압축 버퍼를 초기 예약합니다.
    pub fn new_state_with_capacity(&self, codec: Option<Arc<KvCodec>>, planned_tokens: usize) -> ZoroState {
        let layers = (0..self.cfg.n_layers)
            .map(|i| match self.cfg.kind(i) {
                LayerKind::LinearAttention => LayerState::Linear(None),
                LayerKind::FullAttention => LayerState::Full(LayerCache::with_capacity(codec.clone(), planned_tokens)),
            })
            .collect();
        ZoroState { layers, len: 0, delta: 0 }
    }

    /// `tokens` 토큰을 쓰는 동안의 KV 크기
    fn kv_shape(&self, tokens: usize) -> KvShape {
        let c = &self.cfg;
        let layers = c.layer_kinds.iter().filter(|k| **k == LayerKind::FullAttention).count();
        KvShape { layers, tokens, q_heads: c.n_heads, kv_heads: c.n_kv_heads, head_dim: c.head_dim }
    }

    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            bail!("토큰이 없습니다");
        }
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            bail!("토큰 번호 {bad} 가 어휘 크기 {} 를 넘습니다", self.cfg.vocab);
        }
        Ok(())
    }

    /// 새 토큰을 이어 읽고 최종 정규화까지 마친 은닉 상태 `[n, hidden]` 를 돌려줍니다.
    pub fn advance(&self, blocks: &Loaded, output: &Loaded, device: &Device, state: &mut ZoroState, ids: &[u32]) -> Result<Tensor> {
        let (h, read) = self.read(blocks, output, device, state, ids, false)?;
        let n = read.n;
        self.commit(blocks, device, state, read, n)?;
        Ok(h)
    }

    /// 새 토큰을 읽습니다. 상태는 바꾸지 않고, 상태에 넣을 값을 돌려줍니다.
    fn read(&self, blocks: &Loaded, output: &Loaded, device: &Device, state: &ZoroState, ids: &[u32], partial: bool) -> Result<(Tensor, PendingRead)> {
        self.check_ids(ids)?;
        let x = self.spec.file.gather_rows("token_embd.weight", ids, device)?;
        let rope = Rope::span(state.position(), ids.len(), self.cfg.rope_dim, self.cfg.rope_theta, device)?;
        self.read_embeds(blocks, output, device, state, x, rope, partial)
    }

    /// 임베딩 `x` `[n, hidden]` 와 그 RoPE 표로 읽습니다 (이미지 토큰을 넣은 프롬프트).
    #[allow(clippy::too_many_arguments)]
    fn read_embeds(&self, blocks: &Loaded, output: &Loaded, device: &Device, state: &ZoroState, mut x: Tensor, rope: Rope, partial: bool) -> Result<(Tensor, PendingRead)> {
        let n = x.dim(0)?;
        let gdn = gdn_config(&self.cfg);
        let ctx = Ctx {
            rope,
            masks: Masks::Stepping(StepMask::new(AttnMode::Causal, n, self.cfg.n_heads / self.cfg.n_kv_heads, device)?),
            gdn_native: gdn_on_device(device, &gdn),
            gdn,
        };
        let mut layers = Vec::with_capacity(self.cfg.n_layers);
        let mut pending_down: Option<Tensor> = None;
        for i in 0..self.cfg.n_layers {
            let (next_x, down, pending) = self.layer_step(
                &ctx,
                blocks,
                i,
                x,
                pending_down.as_ref(),
                Some(LayerRead { state: &state.layers[i], partial }),
            )?;
            x = next_x;
            pending_down = Some(down);
            layers.push(pending.ok_or_else(|| anyhow!("층 {i} 의 상태가 없습니다"))?);
        }
        let normed = match pending_down {
            Some(delta) => residual_rms_norm_inplace(x, &delta, output.dense("output_norm.weight")?, self.cfg.rms_eps)?.1,
            None => rms_norm(&x, output.dense("output_norm.weight")?, self.cfg.rms_eps)?,
        };
        Ok((normed, PendingRead { layers, n }))
    }

    /// 읽은 토큰 앞 `keep` 개를 상태에 넣습니다. 전부가 아니면 선형 주의는 순환 입력으로 그 자리의 상태를 다시 계산합니다.
    fn commit(&self, blocks: &Loaded, device: &Device, state: &mut ZoroState, read: PendingRead, keep: usize) -> Result<()> {
        if keep > read.n {
            bail!("넣을 토큰 {keep}개가 읽은 토큰 {}개보다 많습니다", read.n);
        }
        if keep == 0 {
            return Ok(());
        }
        let whole = keep == read.n;
        let cut = |x: &Tensor, dim: usize| -> Result<Tensor> { Ok(x.narrow(dim, 0, keep)?.contiguous()?) };
        for (i, (layer, pending)) in state.layers.iter_mut().zip(read.layers).enumerate() {
            match (layer, pending) {
                (LayerState::Full(cache), PendingLayer::Full { kt, v }) if whole => cache.push(&kt, &v)?,
                (LayerState::Full(cache), PendingLayer::Full { kt, v }) => cache.push(&cut(&kt, 2)?, &cut(&v, 1)?)?,
                (LayerState::Linear(s), PendingLayer::Linear { next, .. }) if whole => *s = Some(next),
                (LayerState::Linear(s), PendingLayer::Linear { inputs, .. }) => {
                    let GdnInputs { mixed, a, b } = inputs.ok_or_else(|| anyhow!("층 {i} 은 앞부분만 넣을 수 있게 읽지 않았습니다"))?;
                    *s = Some(self.rewound_state(blocks, device, i, &cut(&mixed, 0)?, &cut(&a, 0)?, &cut(&b, 0)?, s.as_ref())?);
                }
                _ => bail!("층 {i} 의 상태 종류가 층 구조와 다릅니다"),
            }
        }
        state.len += keep;
        Ok(())
    }

    /// `previous` 에서 순환 입력을 이어 읽은 뒤의 선형 주의 상태
    #[allow(clippy::too_many_arguments)]
    fn rewound_state(&self, w: &Loaded, device: &Device, i: usize, mixed: &Tensor, a: &Tensor, b: &Tensor, previous: Option<&GdnState>) -> Result<GdnState> {
        let gdn = gdn_config(&self.cfg);
        if gdn_on_device(device, &gdn) {
            gated_delta_state(mixed, a, b, &self.small_weights(w, i)?, &gdn, previous)
        } else {
            let host = self.host_weights(i, || self.small_weights(w, i))?;
            gated_delta_state_on_host(mixed, a, b, &host, &gdn, previous)
        }
    }

    /// 프롬프트를 읽고 이어서 씁니다. 가장 확률이 높은 토큰을 고르므로 같은 입력이면 같은 글이 나옵니다.
    /// 호출하는 동안 상주 관리자를 잡고 있고, 모든 블록이 함께 있어야 하므로 예산이 모자라면 오류입니다.
    ///
    /// 추측이 있으면 자기 추측 디코딩입니다. 모든 토큰을 자기회귀로 검증하므로 글은 달라지지 않고 시간만 달라집니다.
    /// 초안과 검증은 같은 가중치를 쓰므로 올리는 묶음은 그대로이고, 비전 타워(mmproj)는 어느 쪽에도 쓰이지 않습니다.
    pub fn generate(&self, prompt: &[u32], opts: &GenerateOptions) -> Result<GeneratedIds> {
        self.check_ids(prompt)?;
        if prompt.len() + opts.max_tokens > MAX_TOKENS {
            bail!("프롬프트 {} + 생성 {} 토큰은 상한 {MAX_TOKENS} 을 넘습니다", prompt.len(), opts.max_tokens);
        }
        if opts.speculation.masks > 0 && self.diffusion.is_none() {
            bail!("블록 디퓨전 설정이 없어서 마스크 초안을 쓸 수 없습니다");
        }
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        self.write_locked(&mut res, prompt, None, opts)
    }

    /// 이미지 한 장을 읽고 이어서 씁니다 (다국어 문서 · 고난도 조각 판독). 상주 관리자를 잡은 채로
    /// ① 비전 타워만 올려 이미지 토큰을 만들고 CPU 로 옮김 → ② 비전 타워를 내리고 텍스트 블록 · 출력 투영을 올림 → ③ 프롬프트의
    /// `<|image_pad|>` 자리(`slot`)에 이미지 토큰을 넣어 0 번 블록부터 읽고 씁니다. 비전과 텍스트 블록이 함께 올라와 있는 때가 없습니다.
    /// `prompt` 는 `slot` 자리에 이미지 패드 토큰을 이미지 토큰 수만큼 둔 것이어야 합니다 ([`ZoroModel::vision_config`] 의 병합으로 셉니다).
    pub fn generate_with_image(&self, prompt: &[u32], image: &vision::VisionImage, slot: ImageSlot, opts: &GenerateOptions) -> Result<(GeneratedIds, f64)> {
        let mut out = self.generate_with_images(&[(prompt, image, slot)], opts)?;
        out.pop().ok_or_else(|| anyhow!("결과가 없습니다"))
    }

    /// 이미지 여러 장: 비전 단계를 한 번 거쳐 모두 인코딩한 뒤(비전 타워만 상주) 비전을 내리고, 텍스트 블록을 한 번 올려 차례로 씁니다.
    /// 장마다 비전과 블록을 오가며 올렸다 내리지 않습니다 (gocr 의 `OcrEngine` 과 같은 모양). 결과는 (글, 그 장의 비전 시간) 입니다.
    pub fn generate_with_images(&self, items: &[(&[u32], &vision::VisionImage, ImageSlot)], opts: &GenerateOptions) -> Result<Vec<(GeneratedIds, f64)>> {
        self.generate_with_images_retrim(items, opts, None, |_| Ok(None))
    }

    /// 이미지 여러 장을 **비전 단계 1회**로 인코딩한 뒤 텍스트 블록을 올리고, 첫 결과 뒤 `after_first` 가 문서 언어를 돌려주면
    /// 32개 텍스트 블록은 장치에 유지한 채 `Group::Head` 만 교체해 나머지를 생성합니다 (이중 비전↔언어 스왑 제거).
    pub fn generate_with_images_retrim(
        &self,
        items: &[(&[u32], &vision::VisionImage, ImageSlot)],
        opts: &GenerateOptions,
        tokenizer: Option<&zoro_runtime::tokenizer::ModelTokenizer>,
        mut after_first: impl FnMut(&GeneratedIds) -> Result<Option<zoro_runtime::trim::Langs>>,
    ) -> Result<Vec<(GeneratedIds, f64)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = self.vision_config()?;
        for (_, image, slot) in items {
            if image.n_tokens(cfg.merge) != slot.tokens() || (image.grid_h / cfg.merge, image.grid_w / cfg.merge) != (slot.rows, slot.cols) {
                bail!("이미지 토큰 격자 {} × {} 가 프롬프트 자리 {} × {} 와 다릅니다", image.grid_h / cfg.merge, image.grid_w / cfg.merge, slot.rows, slot.cols);
            }
        }
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let mut encoded = Vec::with_capacity(items.len());
        {
            let handles = res.enter(&self.spec, &Phase::new("zoro:비전", [Group::Vision]))?;
            let device = res.device().clone();
            for (_, image, _) in items {
                let t = Instant::now();
                encoded.push((vision::encode(&cfg, &handles[0], image, &device)?.to_device(&Device::Cpu)?, t.elapsed().as_secs_f64() * 1e3));
            }
            // 핸들을 여기서 놓아야 글쓰기 단계에서 비전을 내릴 수 있습니다.
        }
        let mut out = Vec::with_capacity(items.len());
        for (idx, ((prompt, _, slot), (tokens, vision_ms))) in items.iter().zip(encoded).enumerate() {
            let gen = self.write_locked(&mut res, prompt, Some((&tokens, *slot)), opts)?;
            if idx == 0 && items.len() > 1 {
                if let (Some(tok), Some(langs)) = (tokenizer, after_first(&gen)?) {
                    // 텍스트 블록은 상주 유지, 출력 투영 묶음(`Group::Head`)만 교체합니다.
                    if let Some(src) = &self.trim {
                        let next = src.head_for(&self.spec.file, tok, self.cfg.vocab, langs)?;
                        let changed = {
                            let mut cur = self.head.write().unwrap_or_else(|p| p.into_inner());
                            let changed = cur.as_ref().map(|h| &h.kept) != next.as_ref().map(|h| &h.kept);
                            *cur = next.map(Arc::new);
                            changed
                        };
                        if changed {
                            res.release(Group::Head)?;
                        }
                    }
                }
            }
            out.push((gen, vision_ms));
        }
        Ok(out)
    }

    /// 비전 단계만: 이미지 토큰 `[병합 토큰, hidden]` (CPU). 진단 · 수치 대조용입니다 (`examples/zoro_vision.rs`).
    pub fn encode_image(&self, image: &vision::VisionImage) -> Result<Tensor> {
        let cfg = self.vision_config()?;
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let handles = res.enter(&self.spec, &Phase::new("zoro:비전", [Group::Vision]))?;
        let device = res.device().clone();
        Ok(vision::encode(&cfg, &handles[0], image, &device)?.to_device(&Device::Cpu)?)
    }

    /// 비전 타워 구조 (mmproj). 비전 파일을 붙이지 않았으면 오류입니다.
    pub fn vision_config(&self) -> Result<vision::VisionConfig> {
        let file = self.spec.mmproj.as_ref().ok_or_else(|| anyhow!("Zoro-1 비전 타워 파일(mmproj-zoro-*.gguf)이 없습니다"))?;
        vision::VisionConfig::from_file(file)
    }

    /// 글쓰기 본체. `image` 가 있으면 그 자리에 이미지 토큰(CPU `[토큰, hidden]`)을 넣고 3축 위치로 읽습니다.
    fn write_locked(&self, res: &mut Residency, prompt: &[u32], image: Option<(&Tensor, ImageSlot)>, opts: &GenerateOptions) -> Result<GeneratedIds> {
        let device = res.device().clone();
        let loaded = res.enter(&self.spec, &self.generation_phase())?;
        let (blocks, output, table) = (&loaded[0], &loaded[1], &loaded[2]);
        let planned_tokens = prompt.len() + opts.max_tokens;
        let codec = kv_turbo::plan(&self.kv_shape(planned_tokens), &device, res.free_bytes(), headroom_bytes_for(&device))?;

        let t = Instant::now();
        let mut state = self.new_state_with_capacity(codec, planned_tokens);
        let h = match image {
            None => self.advance(blocks, output, &device, &mut state, prompt)?,
            Some((tokens, slot)) => {
                if slot.at + slot.tokens() > prompt.len() || tokens.dim(0)? != slot.tokens() || tokens.dim(1)? != self.cfg.hidden {
                    bail!("이미지 토큰 {:?} 가 프롬프트 자리 {slot:?} 에 맞지 않습니다", tokens.dims());
                }
                let gather = |ids: &[u32]| -> Result<Option<Tensor>> { if ids.is_empty() { Ok(None) } else { Ok(Some(self.spec.file.gather_rows("token_embd.weight", ids, &device)?)) } };
                let parts: Vec<Tensor> = [gather(&prompt[..slot.at])?, Some(tokens.to_device(&device)?), gather(&prompt[slot.at + slot.tokens()..])?].into_iter().flatten().collect();
                let x = Tensor::cat(&parts, 0)?;
                let (pos, delta) = slot.positions(prompt.len());
                let rope = mrope(&pos, self.cfg.rope_dim, self.cfg.rope_theta, self.cfg.rope_sections, &device)?;
                let (h, read) = self.read_embeds(blocks, output, &device, &state, x, rope, false)?;
                self.commit(blocks, &device, &mut state, read, prompt.len())?;
                state.delta = delta;
                h
            }
        };
        let first = self.next_tokens(table, &h.narrow(0, h.dim(0)? - 1, 1)?)?[0];
        let prefill_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let mut writer = Writer { model: self, blocks, output, table, device: &device, state, pending: None };
        // 공문서에 들어갈 글이라 모든 토큰을 검증합니다 (조기 종료 없음).
        let opts = StreamOptions { eos: &opts.stop, max_tokens: opts.max_tokens, speculation: opts.speculation, context: prompt, halt: Some(is_looping) };
        let out = decode_stream(&mut writer, first, &opts)?;
        Ok(GeneratedIds {
            finished: !out.truncated,
            looped: out.halted,
            tokens: out.tokens,
            confidences: out.confs,
            prefill_ms,
            decode_ms: t.elapsed().as_secs_f64() * 1e3,
            reads: out.verifies,
            drafted: out.drafted,
            accepted: out.accepted,
        })
    }

    /// 교정·증류 전용: 지정한 경계 층들의 `(x + down)`(해당 층 highway 적용 전)과 최종 `output_norm` 후 은닉 상태를 CPU 로 돌려줍니다.
    pub fn forward_trace_boundaries(&self, ids: &[u32], boundaries: &[usize]) -> Result<(HashMap<usize, Tensor>, Tensor)> {
        self.check_ids(ids)?;
        if ids.len() > MAX_TOKENS {
            bail!("토큰 {}개는 한 번에 처리할 수 있는 {MAX_TOKENS}개를 넘습니다", ids.len());
        }
        let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
        let device = res.device().clone();
        let t = ids.len();
        let mut x = self.spec.file.gather_rows("token_embd.weight", ids, &device)?;
        let gdn = gdn_config(&self.cfg);
        let ctx = Ctx {
            rope: Rope::new(t, self.cfg.rope_dim, self.cfg.rope_theta, &device)?,
            masks: Masks::Whole(Causal::new(t, ATTN_QUERY_CHUNK, &device)?),
            gdn_native: gdn_on_device(&device, &gdn),
            gdn,
        };
        let mut captured = HashMap::new();
        let mut final_norm = None;
        for phase in &self.plan {
            let loaded = res.enter(&self.spec, phase)?;
            for l in &loaded {
                match l.group() {
                    Group::Blocks { start, end } => {
                        for i in start as usize..end as usize {
                            let p = |s: &str| format!("blk.{i}.{s}");
                            let eps = self.cfg.rms_eps;
                            let h = rms_norm(&x, l.dense(&p("attn_norm.weight"))?, eps)?;
                            let (mix, _) = match self.cfg.kind(i) {
                                LayerKind::LinearAttention => self.linear_attention(&ctx, l, i, &h, None)?,
                                LayerKind::FullAttention => self.full_attention(&ctx, l, i, &h, None)?,
                            };
                            let (x_mid, h_ffn) = residual_rms_norm_inplace(x, &mix, l.dense(&p("post_attention_norm.weight"))?, eps)?;
                            let act = l.fused_gate_up_silu(&p("ffn_gate.weight"), &p("ffn_up.weight"), &h_ffn)?;
                            let down = l.linear(&p("ffn_down.weight"), &act)?;
                            let x_after = (x_mid + down)?;
                            if boundaries.contains(&i) {
                                captured.insert(i, x_after.to_device(&Device::Cpu)?);
                            }
                            x = if l.has(&p("bonsai_highway.down")) {
                                let hw_h = candle_nn::ops::silu(&l.linear(&p("bonsai_highway.down"), &x_after)?)?;
                                (x_after + l.linear(&p("bonsai_highway.up"), &hw_h)?)?
                            } else {
                                x_after
                            };
                        }
                    }
                    Group::Output => {
                        final_norm = Some(rms_norm(&x, l.dense("output_norm.weight")?, self.cfg.rms_eps)?.to_device(&Device::Cpu)?);
                    }
                    other => bail!("zoro 단계에 예상하지 못한 묶음: {other}"),
                }
            }
        }
        Ok((captured, final_norm.ok_or_else(|| anyhow!("단계 계획에 출력 정규화가 없습니다"))?))
    }

    /// 한국어 합성 증류 오프라인 추적:
    /// - `capture_layer` (보통 `26`) 출력 `[T, hidden]` 과 `output_norm` 후 `[T, hidden]` 을 추출하고,
    /// - 선택적 인과 마스크 경계 `t_b` 에서 `[ids[t_b], mask_id × mask_k]` 의 `capture_layer` 출력을 상태 변형 없이 수집하며,
    /// - 정답 구간 `[ans_start..T)` 에 대해 잘리지 않은 전체 `token_embd.weight` 로부터 정확한 Top-K 로짓과 전체 어휘 LSE 를 계산합니다.
    pub fn forward_trace_ko(
        &self,
        ids: &[u32],
        capture_layer: usize,
        ans_start: usize,
        topk: usize,
        mask_boundaries: &[usize],
        mask_k: usize,
    ) -> Result<KoTraceOutput> {
        self.check_ids(ids)?;
        let t = ids.len();
        if t > MAX_TOKENS {
            bail!("토큰 {t}개는 상한 {MAX_TOKENS}개를 넘습니다");
        }
        if capture_layer >= self.cfg.n_layers {
            bail!("capture_layer={capture_layer} >= n_layers={}", self.cfg.n_layers);
        }
        if ans_start >= t {
            bail!("ans_start={ans_start} >= seq_len={t}");
        }
        if topk == 0 || topk > self.cfg.vocab {
            bail!("topk={topk} 이 어휘 크기 {} 범위를 벗어납니다", self.cfg.vocab);
        }

        let mut valid_boundaries: Vec<usize> = if mask_k > 0 {
            mask_boundaries
                .iter()
                .copied()
                .filter(|&tb| tb >= ans_start.max(1) && tb + mask_k < t)
                .collect()
        } else {
            Vec::new()
        };
        valid_boundaries.sort_unstable();
        valid_boundaries.dedup();

        let (x_in, final_hidden, output_norm_eff, mask_x_in) = {
            let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            let device = res.device().clone();
            let gdn = gdn_config(&self.cfg);
            let gdn_native = gdn_on_device(&device, &gdn);

            if valid_boundaries.is_empty() {
                let mut x = self.spec.file.gather_rows("token_embd.weight", ids, &device)?;
                let ctx = Ctx {
                    rope: Rope::new(t, self.cfg.rope_dim, self.cfg.rope_theta, &device)?,
                    masks: Masks::Whole(Causal::new(t, ATTN_QUERY_CHUNK, &device)?),
                    gdn_native,
                    gdn,
                };
                let mut captured_x_in = None;
                let mut captured_final = None;
                let mut captured_norm = None;
                for phase in &self.plan {
                    let loaded = res.enter(&self.spec, phase)?;
                    for l in &loaded {
                        match l.group() {
                            Group::Blocks { start, end } => {
                                for i in start as usize..end as usize {
                                    x = self.layer(&ctx, l, i, x, None)?.0;
                                    if i == capture_layer {
                                        captured_x_in = Some(x.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
                                    }
                                }
                            }
                            Group::Output => {
                                let nw = l.dense("output_norm.weight")?;
                                captured_norm = Some(nw.to_dtype(DType::F32)?.to_device(&Device::Cpu)?);
                                let normed = rms_norm(&x, nw, self.cfg.rms_eps)?;
                                captured_final = Some(normed.to_dtype(DType::F32)?.to_device(&Device::Cpu)?);
                            }
                            other => bail!("zoro 단계에 예상하지 못한 묶음: {other}"),
                        }
                    }
                }
                (
                    captured_x_in.ok_or_else(|| anyhow!("capture_layer={capture_layer} 캡처 실패"))?,
                    captured_final.ok_or_else(|| anyhow!("output_norm 캡처 실패"))?,
                    captured_norm.ok_or_else(|| anyhow!("output_norm 가중치 캡처 실패"))?,
                    None,
                )
            } else {
                let mask_id = self.diffusion.map(|d| d.mask_id).unwrap_or(248_077);
                if (mask_id as usize) >= self.cfg.vocab {
                    bail!("mask_id={mask_id} >= vocab={}", self.cfg.vocab);
                }
                let phase = Phase::new(
                    "zoro:ko_trace_blocks",
                    [Group::blocks(0..self.cfg.n_layers), Group::Output],
                );
                let loaded = res.enter(&self.spec, &phase)?;
                let (blocks, output) = (&loaded[0], &loaded[1]);

                let mut prefix_states: Vec<LayerState> = (0..=capture_layer)
                    .map(|i| match self.cfg.kind(i) {
                        LayerKind::LinearAttention => LayerState::Linear(None),
                        LayerKind::FullAttention => LayerState::Full(LayerCache::with_capacity(None, t)),
                    })
                    .collect();

                let run_prefix = |states: &[LayerState], pos_start: usize, seg_ids: &[u32]| -> Result<(Tensor, Vec<PendingLayer>)> {
                    let mut seg_x = self.spec.file.gather_rows("token_embd.weight", seg_ids, &device)?;
                    let seg_ctx = Ctx {
                        rope: Rope::span(pos_start, seg_ids.len(), self.cfg.rope_dim, self.cfg.rope_theta, &device)?,
                        masks: Masks::Stepping(StepMask::new(AttnMode::Causal, seg_ids.len(), self.cfg.n_heads / self.cfg.n_kv_heads, &device)?),
                        gdn_native,
                        gdn: gdn.clone(),
                    };
                    let mut pendings = Vec::with_capacity(capture_layer + 1);
                    for (i, st) in states.iter().enumerate() {
                        let (nx, p) = self.layer(&seg_ctx, blocks, i, seg_x, Some(LayerRead { state: st, partial: false }))?;
                        seg_x = nx;
                        pendings.push(p.ok_or_else(|| anyhow!("층 {i} 의 상태가 없습니다"))?);
                    }
                    Ok((seg_x, pendings))
                };

                let mut cursor = 0usize;
                let mut clean_chunks: Vec<Tensor> = Vec::new();
                let mut mask_chunks: Vec<Tensor> = Vec::with_capacity(valid_boundaries.len());

                for &tb in &valid_boundaries {
                    if tb > cursor {
                        let seg = &ids[cursor..tb];
                        let (seg_x, pendings) = run_prefix(&prefix_states, cursor, seg)?;
                        for (i, (st, p)) in prefix_states.iter_mut().zip(pendings).enumerate() {
                            match (st, p) {
                                (LayerState::Full(cache), PendingLayer::Full { kt, v }) => cache.push(&kt, &v)?,
                                (LayerState::Linear(s), PendingLayer::Linear { next, .. }) => *s = Some(next),
                                _ => bail!("층 {i} 상태 종류 불일치"),
                            }
                        }
                        clean_chunks.push(seg_x);
                        cursor = tb;
                    }
                    let mut probe_ids = Vec::with_capacity(1 + mask_k);
                    probe_ids.push(ids[tb]);
                    probe_ids.resize(1 + mask_k, mask_id);
                    let (mask_x, _) = run_prefix(&prefix_states, tb, &probe_ids)?;
                    mask_chunks.push(mask_x.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
                }
                if cursor < t {
                    let seg = &ids[cursor..];
                    let (seg_x, _) = run_prefix(&prefix_states, cursor, seg)?;
                    clean_chunks.push(seg_x);
                }

                let mut x = if clean_chunks.len() == 1 {
                    clean_chunks.into_iter().next().unwrap()
                } else {
                    let refs: Vec<&Tensor> = clean_chunks.iter().collect();
                    Tensor::cat(&refs, 0)?
                };
                let x_in_cpu = x.to_dtype(DType::F16)?.to_device(&Device::Cpu)?;
                let whole_ctx = Ctx {
                    rope: Rope::new(t, self.cfg.rope_dim, self.cfg.rope_theta, &device)?,
                    masks: Masks::Whole(Causal::new(t, ATTN_QUERY_CHUNK, &device)?),
                    gdn_native,
                    gdn,
                };
                for i in (capture_layer + 1)..self.cfg.n_layers {
                    x = self.layer(&whole_ctx, blocks, i, x, None)?.0;
                }
                let nw = output.dense("output_norm.weight")?;
                let norm_cpu = nw.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                let final_cpu = rms_norm(&x, nw, self.cfg.rms_eps)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                let mask_refs: Vec<&Tensor> = mask_chunks.iter().collect();
                let mask_cat = if mask_refs.len() == 1 {
                    mask_chunks.into_iter().next().unwrap()
                } else {
                    Tensor::cat(&mask_refs, 0)?
                };
                (x_in_cpu, final_cpu, norm_cpu, Some(mask_cat))
            }
        };

        let (top_ids, top_vals, lse) = {
            let mut res = self.residency.lock().unwrap_or_else(|p| p.into_inner());
            let device = res.device().clone();
            let emb = res.enter(&self.spec, &Phase::new("zoro:ko_trace_emb", [Group::Embedding]))?;
            let emb_w = &emb[0];
            let ans_rows = t - ans_start;
            let mut all_ids = Vec::with_capacity(ans_rows * topk);
            let mut all_vals = Vec::with_capacity(ans_rows * topk);
            let mut all_lse = Vec::with_capacity(ans_rows);
            let chunk = 32usize;
            for start in (0..ans_rows).step_by(chunk) {
                let n = chunk.min(ans_rows - start);
                let h_slice = final_hidden
                    .narrow(0, ans_start + start, n)?
                    .to_device(&device)?;
                let logits = emb_w
                    .linear("token_embd.weight", &h_slice)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec2::<f32>()?;
                let row_stats = summarize_topk_lse(&logits, topk);
                for (r_lse, pairs) in row_stats {
                    all_lse.push(r_lse);
                    for (tid, tval) in pairs {
                        all_ids.push(tid);
                        all_vals.push(tval);
                    }
                }
            }
            (
                Tensor::from_vec(all_ids, (ans_rows, topk), &Device::Cpu)?,
                Tensor::from_vec(all_vals, (ans_rows, topk), &Device::Cpu)?,
                Tensor::from_vec(all_lse, ans_rows, &Device::Cpu)?,
            )
        };

        Ok(KoTraceOutput {
            x_in,
            final_hidden,
            output_norm_eff,
            top_ids,
            top_vals,
            lse,
            mask_x_in,
            mask_positions: valid_boundaries,
        })
    }

    fn layer(&self, ctx: &Ctx, w: &Loaded, i: usize, x: Tensor, read: Option<LayerRead<'_>>) -> Result<(Tensor, Option<PendingLayer>)> {
        let (x, down, pending) = self.layer_step(ctx, w, i, x, None, read)?;
        Ok(((x + down)?, pending))
    }

    /// 🌟 [SPD-08] 직전 층의 FFN 잔차(`pending_down`)를 이번 층 `attn_norm` 과 인플레이스 융합하여
    /// 층 경계 커널 발사를 2회 → 1회로 줄입니다. 경계 `bonsai_highway` 가 있으면 후속 잔차로 이어줍니다.
    fn layer_step(
        &self,
        ctx: &Ctx,
        w: &Loaded,
        i: usize,
        x: Tensor,
        pending_down: Option<&Tensor>,
        read: Option<LayerRead<'_>>,
    ) -> Result<(Tensor, Tensor, Option<PendingLayer>)> {
        let p = |s: &str| format!("blk.{i}.{s}");
        let eps = self.cfg.rms_eps;
        let (x, h) = match pending_down {
            Some(delta) => residual_rms_norm_inplace(x, delta, w.dense(&p("attn_norm.weight"))?, eps)?,
            None => {
                let normed = rms_norm(&x, w.dense(&p("attn_norm.weight"))?, eps)?;
                (x, normed)
            }
        };
        let (mix, pending) = match (self.cfg.kind(i), read) {
            (LayerKind::LinearAttention, None) => self.linear_attention(ctx, w, i, &h, None)?,
            (LayerKind::FullAttention, None) => self.full_attention(ctx, w, i, &h, None)?,
            (LayerKind::LinearAttention, Some(LayerRead { state: LayerState::Linear(s), partial, .. })) => {
                self.linear_attention(ctx, w, i, &h, Some((s.as_ref(), partial)))?
            }
            (LayerKind::FullAttention, Some(LayerRead { state: LayerState::Full(c), .. })) => self.full_attention(ctx, w, i, &h, Some(c))?,
            _ => bail!("층 {i} 의 상태 종류가 층 구조와 다릅니다"),
        };
        let (x, h) = residual_rms_norm_inplace(x, &mix, w.dense(&p("post_attention_norm.weight"))?, eps)?;
        let act = w.fused_gate_up_silu(&p("ffn_gate.weight"), &p("ffn_up.weight"), &h)?;
        let down = w.linear(&p("ffn_down.weight"), &act)?;
        if w.has(&p("bonsai_highway.down")) {
            let x_after = (x + down)?;
            let hw_h = candle_nn::ops::silu(&w.linear(&p("bonsai_highway.down"), &x_after)?)?;
            let hw_delta = w.linear(&p("bonsai_highway.up"), &hw_h)?;
            return Ok((x_after, hw_delta, pending));
        }
        Ok((x, down, pending))
    }

    /// 출력 게이트가 있는 전체 주의. `attn_q` 의 출력은 헤드마다 [질의 | 게이트] 로 나뉩니다.
    fn full_attention(&self, ctx: &Ctx, w: &Loaded, i: usize, h: &Tensor, cache: Option<&LayerCache>) -> Result<(Tensor, Option<PendingLayer>)> {
        let c = &self.cfg;
        let p = |s: &str| format!("blk.{i}.{s}");
        let t = h.dim(0)?;
        let (nh, nkv, d) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let qg = w.linear(&p("attn_q.weight"), h)?.reshape((t, nh, 2 * d))?;
        let q = qg.narrow(2, 0, d)?.contiguous()?;
        let gate = qg.narrow(2, d, d)?.contiguous()?.reshape((t, nh * d))?;
        let k = w.linear(&p("attn_k.weight"), h)?.reshape((t, nkv, d))?;
        let v = w.linear(&p("attn_v.weight"), h)?.reshape((t, nkv, d))?;
        // 질의·키는 헤드별로 정규화한 뒤 RoPE
        let q = rms_norm(&q, w.dense(&p("attn_q_norm.weight"))?, c.rms_eps)?;
        let k = rms_norm(&k, w.dense(&p("attn_k_norm.weight"))?, c.rms_eps)?;
        let q = ctx.rope.apply(&q.transpose(0, 1)?.contiguous()?)?;
        let k = ctx.rope.apply(&k.transpose(0, 1)?.contiguous()?)?;
        let v = v.transpose(0, 1)?.contiguous()?;
        let scale = 1.0 / (d as f64).sqrt();
        let (o, pending) = match (cache, &ctx.masks) {
            (None, Masks::Whole(causal)) => (causal_attention(&q, &k, &v, scale, causal)?, None),
            (Some(cache), Masks::Stepping(mask)) => {
                let kt = k.transpose(1, 2)?.contiguous()?;
                (cache.attend(&q, &kt, &v, mask, scale)?, Some(PendingLayer::Full { kt, v }))
            }
            _ => bail!("층 {i} 의 상태와 마스크가 맞지 않습니다"),
        };
        let o = o.transpose(0, 1)?.contiguous()?.reshape((t, nh * d))?;
        let o = (o * sigmoid(&gate)?)?;
        Ok((w.linear(&p("attn_output.weight"), &o)?, pending))
    }

    /// 게이트 델타 규칙 선형 주의. `read` 는 이전 상태와, 앞 몇 토큰만 상태에 넣을 수 있게 읽을지입니다.
    fn linear_attention(&self, ctx: &Ctx, w: &Loaded, i: usize, h: &Tensor, read: Option<(Option<&GdnState>, bool)>) -> Result<(Tensor, Option<PendingLayer>)> {
        let p = |s: &str| format!("blk.{i}.{s}");
        let mixed = w.linear(&p("attn_qkv.weight"), h)?;
        let z = w.linear(&p("attn_gate.weight"), h)?;
        let b = w.linear(&p("ssm_beta.weight"), h)?;
        let a = w.linear(&p("ssm_alpha.weight"), h)?;
        let eps = self.cfg.rms_eps as f64;
        let previous = read.and_then(|(s, _)| s);
        let (y, next) = if ctx.gdn_native {
            gated_delta_step(&mixed, &z, &a, &b, &self.small_weights(w, i)?, &ctx.gdn, eps, previous)?
        } else {
            let host = self.host_weights(i, || self.small_weights(w, i))?;
            gated_delta_step_on_host(&mixed, &z, &a, &b, &host, &ctx.gdn, eps, previous)?
        };
        let y = w.linear(&p("ssm_out.weight"), &y)?;
        Ok((y, read.map(|(_, partial)| PendingLayer::Linear { next, inputs: partial.then_some(GdnInputs { mixed, a, b }) })))
    }

    fn small_weights(&self, w: &Loaded, i: usize) -> Result<GdnWeights> {
        let p = |s: &str| format!("blk.{i}.{s}");
        Ok(GdnWeights {
            conv: w.dense(&p("ssm_conv1d.weight"))?.clone(),
            neg_a: w.dense(&p("ssm_a"))?.clone(),
            dt_bias: w.dense(&p("ssm_dt.bias"))?.clone(),
            norm: w.dense(&p("ssm_norm.weight"))?.clone(),
        })
    }

    fn host_weights(&self, layer: usize, small: impl FnOnce() -> Result<GdnWeights>) -> Result<Arc<GdnWeights>> {
        let mut cache = self.host.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(w) = cache.get(&layer) {
            return Ok(Arc::clone(w));
        }
        let w = Arc::new(small()?.to_device(&Device::Cpu)?);
        cache.insert(layer, Arc::clone(&w));
        Ok(w)
    }
}

/// 잰 장치에서만 추측합니다. 순전파 비용이 행 수에 비례하면 추측이 오히려 손해이기 때문입니다.
/// CUDA 도 ROCm 과 같이 묶음 검증이 빠르므로 추측 디코딩을 활성화합니다.
fn speculation_for(device: &Device, has_masks: bool) -> Speculation {
    if (device.is_rocm() || device.is_cuda()) && has_masks {
        ROCM_SPECULATION
    } else if device.is_rocm() || device.is_cuda() || device.is_vulkan() {
        LOOKUP_ONLY
    } else {
        Speculation::NONE
    }
}

/// 글쓰기 한 번의 가중치와 상태를 [`BlockModel`] 로 묶습니다.
struct Writer<'a> {
    model: &'a ZoroModel,
    blocks: &'a Loaded,
    output: &'a Loaded,
    table: &'a Loaded,
    device: &'a Device,
    state: ZoroState,
    pending: Option<PendingRead>,
}

impl StreamModel for Writer<'_> {
    fn read(&mut self, tokens: &[u32], masks: usize) -> Result<Vec<(u32, f32)>> {
        let mut ids = tokens.to_vec();
        if masks > 0 {
            let mask = self.model.diffusion.map(|d| d.mask_id).ok_or_else(|| anyhow!("블록 디퓨전 설정이 없습니다"))?;
            ids.resize(tokens.len() + masks, mask);
        }
        let (h, read) = self.model.read(self.blocks, self.output, self.device, &self.state, &ids, ids.len() > 1)?;
        self.pending = Some(read);
        self.model.next_tokens(self.table, &h)
    }

    fn commit(&mut self, keep: usize) -> Result<()> {
        let read = self.pending.take().ok_or_else(|| anyhow!("검증한 토큰이 없습니다"))?;
        self.model.commit(self.blocks, self.device, &mut self.state, read, keep)
    }
}

/// 은닉 상태의 선택한 행을 CPU 로 가져옵니다. 수치가 깨졌으면 (NaN · 무한대) 오류입니다. 깨진 값으로 판단하지 않기 위해서입니다.
pub fn rows_to_host(hidden: &Tensor, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
    let idx: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
    let picked = hidden.index_select(&Tensor::new(idx, hidden.device())?, 0)?.to_device(&Device::Cpu)?;
    let out = picked.to_vec2::<f32>()?;
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(anyhow!("백본 출력에 NaN 또는 무한대가 있습니다. 이 결과로 판단하지 않습니다"));
    }
    Ok(out)
}

fn summarize_topk_lse(rows: &[Vec<f32>], topk: usize) -> Vec<(f32, Vec<(u32, f32)>)> {
    use rayon::prelude::*;
    rows.par_iter()
        .map(|row| {
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
            let lse = max_v + (sum_exp.ln() as f32);
            let mut indexed: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            let k = topk.min(indexed.len());
            if k < indexed.len() {
                indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                indexed.truncate(k);
            }
            indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            (lse, indexed)
        })
        .collect()
}

/// 합성 모델을 GPU 에서 돌려 스칼라 기준 구현 · CPU 결과와 맞춰 봅니다 (장치 검증 공용 실행기).
#[doc(hidden)]
pub fn check_text_matches_scalar_reference() {
    use zoro_runtime::accel;
    use zoro_runtime::weights::testing::TempDir;
    use crate::zoro::reference::MiniZoro;

    const IDS: [u32; 11] = [5, 17, 250, 3, 99, 0, 42, 299, 120, 7, 61];
    let run_fn = |m: &ZoroModel, ids: &[u32]| m.hidden_states(ids).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let rel_fn = |a: &[f32], b: &[f32]| -> f32 {
        let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let n: f32 = b.iter().map(|y| y * y).sum();
        (d / n).sqrt()
    };

    let device = accel::test_gpu();
    let res = Residency::shared(device.clone(), Budget::unlimited());
    let dir = TempDir::new("zm-gpu");
    let mini = MiniZoro::new();
    let file = mini.write(&dir, false).unwrap();
    let m = ZoroModel::new(file, res.clone(), StreamMode::Resident).unwrap();
    let want = mini.forward(&IDS);
    let whole = rel_fn(&run_fn(&m, &IDS), &want);
    assert!(whole < 1e-3, "한 번에 읽은 결과의 상대오차 {whole}");

    let w = res.lock().unwrap().enter(m.spec(), &m.generation_phase()).unwrap();
    let mut state = m.new_state();
    let mut parts = Vec::new();
    let mut at = 0;
    for n in [5usize, 1, 1, 3, 1] {
        parts.push(m.advance(&w[0], &w[1], &device, &mut state, &IDS[at..at + n]).unwrap());
        at += n;
    }
    let got = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let pieces = rel_fn(&got, &want);
    assert!(pieces < 1e-3, "이어 읽은 결과의 상대오차 {pieces}");
    drop(w);

    let cpu_dir = TempDir::new("zm-gpu-cpu");
    let cpu_mini = MiniZoro::new();
    let cpu_res = Residency::shared(Device::Cpu, Budget::unlimited());
    let on_cpu = ZoroModel::new(cpu_mini.write(&cpu_dir, false).unwrap(), cpu_res, StreamMode::Resident).unwrap();
    let opts = GenerateOptions::new(6, vec![]);
    let tokens = m.generate(&IDS[..4], &opts).unwrap().tokens;
    assert_eq!(tokens, on_cpu.generate(&IDS[..4], &opts).unwrap().tokens, "CPU 와 같은 글을 써야 합니다");

    let dir = TempDir::new("zm-gpu-q8");
    let mini = MiniZoro::with_gain(0.3);
    let m = ZoroModel::new(mini.write(&dir, true).unwrap(), res, StreamMode::Resident).unwrap();
    let quant = rel_fn(&run_fn(&m, &IDS), &mini.forward(&IDS));
    assert!(quant < 0.03, "q8 파일의 상대오차 {quant}");
    println!("[DEVICE-CHECK] {} zoro: 순전파 {whole:.1e}, 이어 읽기 {pieces:.1e}, q8 {quant:.1e}, 글쓰기 {} 토큰", accel::backend_name(&device), tokens.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoro_runtime::residency::{estimate_group_bytes, Action, Residency};
    use zoro_runtime::weights::testing::{write_gguf, TempDir};
    use crate::zoro::reference::MiniZoro;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;

    const IDS: [u32; 11] = [5, 17, 250, 3, 99, 0, 42, 299, 120, 7, 61];

    fn cpu_residency() -> SharedResidency {
        Residency::shared(Device::Cpu, Budget::unlimited())
    }

    fn model(dir: &TempDir, quantize: bool, mode: StreamMode, res: SharedResidency) -> (MiniZoro, ZoroModel) {
        let mini = MiniZoro::new();
        let file = mini.write(dir, quantize).unwrap();
        let m = ZoroModel::new(file, res, mode).unwrap();
        (mini, m)
    }

    fn run(m: &ZoroModel, ids: &[u32]) -> Vec<f32> {
        m.hidden_states(ids).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let n: f32 = b.iter().map(|y| y * y).sum();
        (d / n).sqrt()
    }

    #[test]
    fn the_forward_pass_matches_the_scalar_reference() {
        let dir = TempDir::new("zm-a");
        let (mini, m) = model(&dir, false, StreamMode::Resident, cpu_residency());
        let got = run(&m, &IDS);
        let want = mini.forward(&IDS);
        assert_eq!(got.len(), IDS.len() * 64);
        let err = rel(&got, &want);
        assert!(err < 1e-4, "기준 구현과의 상대오차 {err}");
        // 모든 층 종류를 지났는지: 선형 3 + 전체 1
        assert_eq!(m.config().layer_kinds.iter().filter(|k| **k == LayerKind::FullAttention).count(), 1);
    }

    #[test]
    fn a_quantized_file_stays_within_quantization_error() {
        // 이득이 낮은 모델: 부분 출력이 잔차보다 작아서 8비트 양자화 오차가 증폭되지 않습니다.
        let dir = TempDir::new("zm-b");
        let mini = MiniZoro::with_gain(0.3);
        let file = mini.write(&dir, true).unwrap();
        let m = ZoroModel::new(file, cpu_residency(), StreamMode::Resident).unwrap();
        let err = rel(&run(&m, &IDS), &mini.forward(&IDS));
        assert!(err < 0.03, "q8 파일의 상대오차 {err}");
    }

    /// 진단: 텐서 종류별로 Q8_0 을 하나씩만 켜고 F32 기준과의 오차를 봅니다.
    #[test]
    #[ignore]
    fn which_tensor_group_dominates_the_quantization_error() {
        let dir = TempDir::new("zm-diag");
        let mini = MiniZoro::new();
        let want = mini.forward(&IDS);
        type Select<'a> = &'a dyn Fn(&str) -> bool;
        let groups: [(&str, Select); 8] = [
            ("임베딩", &|n| n == "token_embd.weight"),
            ("ffn", &|n| n.contains("ffn_")),
            ("attn_qkv", &|n| n.contains("attn_qkv")),
            ("attn_gate(z)", &|n| n.contains("attn_gate")),
            ("ssm_out", &|n| n.contains("ssm_out")),
            ("attn_q/k/v", &|n| n.contains("attn_q.") || n.contains("attn_k.") || n.contains("attn_v.")),
            ("attn_output", &|n| n.contains("attn_output")),
            ("전부", &|_| true),
        ];
        for (n, (label, select)) in groups.into_iter().enumerate() {
            let file = mini.write_with(&dir, &format!("diag-{n}"), select).unwrap();
            let m = ZoroModel::new(file, cpu_residency(), StreamMode::Resident).unwrap();
            println!("{label:<14} 상대오차 {:.4}", rel(&run(&m, &IDS), &want));
        }
    }

    #[test]
    fn the_output_depends_on_the_tokens_and_only_on_earlier_tokens() {
        let dir = TempDir::new("zm-c");
        let (_mini, m) = model(&dir, false, StreamMode::Resident, cpu_residency());
        let a = run(&m, &IDS);
        let mut ids2 = IDS;
        ids2[IDS.len() - 1] = 200;
        let b = run(&m, &ids2);
        let h = 64;
        // 마지막 토큰만 바꾸면 앞 토큰들의 은닉 상태는 그대로입니다 (인과성은 선형 주의 · 전체 주의 모두에서)
        assert_eq!(a[..h * (IDS.len() - 1)], b[..h * (IDS.len() - 1)]);
        assert!(rel(&a[h * (IDS.len() - 1)..], &b[h * (IDS.len() - 1)..]) > 1e-2);
    }

    #[test]
    fn streaming_gives_the_same_numbers_and_never_holds_more_than_one_chunk() {
        let dir_a = TempDir::new("zm-d1");
        let dir_b = TempDir::new("zm-d2");
        let (_m1, resident) = model(&dir_a, true, StreamMode::Resident, cpu_residency());
        let stream_res = cpu_residency();
        let (_m2, stream) = model(&dir_b, true, StreamMode::Chunks(1), stream_res.clone());
        assert_eq!(resident.plan().len(), 1);
        assert_eq!(stream.plan().len(), 4);
        assert!(stream.plan()[3].groups.contains(&Group::Output), "출력 정규화는 마지막 구간에 붙습니다");
        assert!(!stream.plan()[0].groups.contains(&Group::Output));

        assert_eq!(run(&resident, &IDS), run(&stream, &IDS), "같은 연산이므로 값이 같아야 합니다");

        let res = stream_res.lock().unwrap();
        let one_block = (0..4)
            .map(|i| estimate_group_bytes(&stream.spec().file, Group::blocks(i..i + 1), &Device::Cpu).unwrap())
            .max()
            .unwrap();
        // 어느 시점에도 상주량이 (가장 큰 블록 하나 + 출력) 을 넘지 않았는지 기록으로 되짚습니다.
        let mut live = 0u64;
        let mut peak = 0u64;
        for t in res.history() {
            match t.action {
                Action::Load => live += t.bytes,
                Action::Release => live -= t.bytes,
            }
            peak = peak.max(live);
        }
        let output = estimate_group_bytes(&stream.spec().file, Group::Output, &Device::Cpu).unwrap();
        assert!(peak <= one_block + output, "최대 상주 {peak} > 가장 큰 블록 {one_block} + 출력 {output}");
    }

    #[test]
    fn a_tight_budget_makes_the_auto_plan_stream_and_a_roomy_one_stays_resident() {
        let dir = TempDir::new("zm-e");
        let mini = MiniZoro::new();
        let file = mini.write(&dir, true).unwrap();
        let one = estimate_group_bytes(&file, Group::blocks(0..1), &Device::Cpu).unwrap();
        let out = estimate_group_bytes(&file, Group::Output, &Device::Cpu).unwrap();
        let roomy = Residency::shared(Device::Cpu, Budget::bytes(one * 8));
        assert_eq!(ZoroModel::new(Arc::clone(&file), roomy, StreamMode::Auto).unwrap().plan().len(), 1);
        let tight = Residency::shared(Device::Cpu, Budget::bytes(one * 2 + out));
        let m = ZoroModel::new(Arc::clone(&file), tight.clone(), StreamMode::Auto).unwrap();
        assert!(m.plan().len() > 1, "{:?}", m.plan());
        // 빠듯한 예산에서도 끝까지 계산되고, 상주량은 예산을 넘지 않습니다.
        let got = run(&m, &IDS);
        assert!(got.iter().all(|v| v.is_finite()));
        let res = tight.lock().unwrap();
        assert!(res.resident_bytes() <= one * 2 + out);
        // 한 블록도 못 올리는 예산이면 오류입니다.
        let hopeless = Residency::shared(Device::Cpu, Budget::bytes(one / 2));
        let m = ZoroModel::new(file, hopeless, StreamMode::Auto).unwrap();
        assert!(m.hidden_states(&IDS).is_err());
    }

    #[test]
    fn only_the_needed_weights_are_ever_loaded() {
        // 비전 타워가 든 파일이어도 텍스트 판단은 비전도 임베딩 표도 올리지 않습니다.
        let dir = TempDir::new("zm-f");
        let mini = MiniZoro::new();
        let plain = mini.write(&dir, true).unwrap();
        let mut tensors = Vec::new();
        for n in plain.names_with_prefix("") {
            let t = plain.read_dense(&n, &Device::Cpu, candle_core::DType::F32).unwrap();
            let dtype = plain.info(&n).unwrap().dtype;
            tensors.push((n, t, dtype));
        }
        tensors.push((
            "model.visual.blocks.0.attn.qkv.weight".into(),
            Tensor::zeros((96, 32), candle_core::DType::F32, &Device::Cpu).unwrap(),
            GgmlDType::BF16,
        ));
        let path = dir.0.join("with-vision.gguf");
        let meta: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("zoro".into())),
            ("zoro.block_count", Value::U32(4)),
            ("zoro.embedding_length", Value::U32(64)),
            ("zoro.feed_forward_length", Value::U32(128)),
            ("zoro.vocab_size", Value::U32(300)),
            ("zoro.attention.head_count", Value::U32(4)),
            ("zoro.attention.head_count_kv", Value::U32(2)),
            ("zoro.attention.key_length", Value::U32(32)),
            ("zoro.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("zoro.rope.dimension_count", Value::U32(8)),
            ("zoro.rope.freq_base", Value::F32(10000.0)),
            ("zoro.full_attention_interval", Value::U32(4)),
            ("zoro.ssm.conv_kernel", Value::U32(4)),
            ("zoro.ssm.state_size", Value::U32(16)),
            ("zoro.ssm.group_count", Value::U32(2)),
            ("zoro.ssm.time_step_rank", Value::U32(4)),
            ("zoro.ssm.inner_size", Value::U32(64)),
        ];
        write_gguf(&path, &meta, &tensors).unwrap();
        let file = Arc::new(WeightFile::open(&path).unwrap());
        assert!(file.names_with_prefix("model.visual.").len() == 1);

        let res = cpu_residency();
        let m = ZoroModel::new(file, res.clone(), StreamMode::Resident).unwrap();
        run(&m, &IDS);
        let res = res.lock().unwrap();
        let loaded: Vec<Group> = res.history().iter().filter(|t| t.action == Action::Load).map(|t| t.group).collect();
        assert!(!loaded.contains(&Group::Vision), "비전은 올라오면 안 됩니다: {loaded:?}");
        assert!(!loaded.contains(&Group::Embedding), "임베딩 표 전체는 올라오면 안 됩니다: {loaded:?}");
        assert_eq!(res.resident_groups(), vec![Group::blocks(0..4), Group::Output]);
    }

    #[test]
    fn another_model_in_between_unloads_zoro_and_the_next_run_reloads_it() {
        let dir = TempDir::new("zm-g");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, true, StreamMode::Resident, res.clone());
        let before = run(&m, &IDS);

        // 다른 모델(여기서는 비전 가중치만 든 작은 gocr 모양 파일)이 장치를 쓰러 옵니다.
        let path = dir.0.join("other.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Value::String("gocr".into()))],
            &[(
                "model.visual.blocks.0.attn.qkv.weight".into(),
                Tensor::zeros((96, 32), candle_core::DType::F32, &Device::Cpu).unwrap(),
                GgmlDType::BF16,
            )],
        )
        .unwrap();
        let other = ModelSpec::new(ModelId::Gocr, Arc::new(WeightFile::open(&path).unwrap()));
        {
            let mut r = res.lock().unwrap();
            drop(r.enter(&other, &Phase::new("vision", [Group::Vision])).unwrap());
            assert_eq!(r.resident_model(), Some(ModelId::Gocr));
            assert_eq!(r.resident_groups(), vec![Group::Vision], "zoro 의 블록은 하나도 남지 않아야 합니다");
        }
        let after = run(&m, &IDS);
        assert_eq!(before, after, "내렸다 다시 올려도 같은 결과여야 합니다");
        let r = res.lock().unwrap();
        assert_eq!(r.resident_model(), Some(ModelId::Zoro));
        assert!(!r.resident_groups().contains(&Group::Vision));
    }

    #[test]
    fn bad_inputs_and_bad_files_are_rejected() {
        let dir = TempDir::new("zm-h");
        let (_mini, m) = model(&dir, false, StreamMode::Resident, cpu_residency());
        assert!(m.hidden_states(&[]).is_err());
        assert!(m.hidden_states(&[300]).is_err(), "어휘 크기와 같은 번호는 범위 밖");
        assert!(m.hidden_states(&vec![1; MAX_TOKENS + 1]).is_err());

        // 모양이 틀린 파일은 첫 순전파 전에 거부합니다. Windows 는 매핑 중인 파일을 덮어쓰지 못하므로 폴더를 따로 씁니다.
        let other = TempDir::new("zm-h2");
        let mini = MiniZoro::new();
        let file = mini.write(&other, false).unwrap();
        let mut tensors = Vec::new();
        for n in file.names_with_prefix("") {
            let mut t = file.read_dense(&n, &Device::Cpu, candle_core::DType::F32).unwrap();
            if n == "blk.1.ffn_up.weight" {
                // 새로 만든 텐서여야 합니다 (narrow 한 뷰는 quantize 가 전체 저장소를 읽습니다)
                t = Tensor::zeros((64, 64), candle_core::DType::F32, &Device::Cpu).unwrap();
            }
            tensors.push((n, t, GgmlDType::F32));
        }
        let path = dir.0.join("broken.gguf");
        let meta: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("zoro".into())),
            ("zoro.block_count", Value::U32(4)),
            ("zoro.embedding_length", Value::U32(64)),
            ("zoro.feed_forward_length", Value::U32(128)),
            ("zoro.vocab_size", Value::U32(300)),
            ("zoro.attention.head_count", Value::U32(4)),
            ("zoro.attention.head_count_kv", Value::U32(2)),
            ("zoro.attention.key_length", Value::U32(32)),
            ("zoro.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("zoro.rope.dimension_count", Value::U32(8)),
            ("zoro.rope.freq_base", Value::F32(10000.0)),
            ("zoro.full_attention_interval", Value::U32(4)),
            ("zoro.ssm.conv_kernel", Value::U32(4)),
            ("zoro.ssm.state_size", Value::U32(16)),
            ("zoro.ssm.group_count", Value::U32(2)),
            ("zoro.ssm.time_step_rank", Value::U32(4)),
            ("zoro.ssm.inner_size", Value::U32(64)),
        ];
        write_gguf(&path, &meta, &tensors).unwrap();
        let broken = Arc::new(WeightFile::open(&path).unwrap());
        let err = ZoroModel::new(broken, cpu_residency(), StreamMode::Resident).err().expect("거부되어야 함");
        assert!(err.to_string().contains("blk.1.ffn_up.weight"), "{err}");
    }

    /// 모든 블록과 출력, 임베딩 표를 올린 핸들
    fn weights(m: &ZoroModel, res: &SharedResidency) -> Vec<Arc<Loaded>> {
        res.lock().unwrap().enter(m.spec(), &m.generation_phase()).unwrap()
    }

    #[test]
    fn reading_in_pieces_equals_reading_everything_at_once() {
        let dir = TempDir::new("zm-state");
        let res = cpu_residency();
        let (mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let w = weights(&m, &res);
        let mut state = m.new_state();
        let mut parts = Vec::new();
        let mut at = 0;
        for n in [5usize, 1, 1, 3, 1] {
            parts.push(m.advance(&w[0], &w[1], &Device::Cpu, &mut state, &IDS[at..at + n]).unwrap());
            at += n;
        }
        assert_eq!(state.len(), IDS.len());
        let got = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let err = rel(&got, &mini.forward(&IDS));
        assert!(err < 1e-4, "기준 구현과의 상대오차 {err}");
    }

    #[test]
    fn a_compressed_state_reads_close_to_the_exact_one_and_keeps_part_of_a_read() {
        let dir = TempDir::new("zm-fp8");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let w = weights(&m, &res);
        let cpu = Device::Cpu;
        let d = m.config().head_dim;
        let read = |codec: Option<Arc<KvCodec>>| {
            let mut state = m.new_state_with(codec);
            m.advance(&w[0], &w[1], &cpu, &mut state, &IDS[..5]).unwrap();
            let pending = m.read(&w[0], &w[1], &cpu, &state, &IDS[5..9], true).unwrap().1;
            m.commit(&w[0], &cpu, &mut state, pending, 2).unwrap();
            assert_eq!(state.len(), 7);
            next_after(&m, &w, &mut state, 3)
        };
        let exact = read(None);
        let got = read(Some(Arc::new(KvCodec::new(d, &cpu).unwrap())));
        assert_ne!(exact, got, "압축한 키 · 값을 읽어야 합니다");
        assert!(rel(&got, &exact) < 0.1, "{}", rel(&got, &exact));
    }

    /// 표로 쓰는 출력 투영까지 포함한 다음 토큰
    fn next_by_full_forward(m: &ZoroModel, ids: &[u32], table: &[f32]) -> u32 {
        let h = run(m, ids);
        let d = m.config().hidden;
        let last = &h[(ids.len() - 1) * d..];
        let score = |row: usize| table[row * d..(row + 1) * d].iter().zip(last).map(|(a, b)| a * b).sum::<f32>();
        (0..m.config().vocab).max_by(|a, b| score(*a).total_cmp(&score(*b))).unwrap() as u32
    }

    #[test]
    fn generating_with_state_writes_the_same_tokens_as_rereading_every_time() {
        let dir = TempDir::new("zm-gen");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let table = m.spec().file.read_dense("token_embd.weight", &Device::Cpu, candle_core::DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let prompt = &IDS[..4];
        let got = m.generate(prompt, &GenerateOptions::new(6, vec![])).unwrap();

        // 토큰마다 처음부터 다시 읽는 느린 방식이 기준입니다. 되풀이로 일찍 멈췄으면 그만큼만 비교합니다.
        let mut ids = prompt.to_vec();
        for &t in &got.tokens {
            let want = next_by_full_forward(&m, &ids, &table);
            assert_eq!(t, want, "{} 번째 토큰", ids.len());
            ids.push(want);
        }
        assert!(!got.tokens.is_empty());
        assert!(got.confidences.iter().all(|c| (0.0..=1.0).contains(c)));
        assert_eq!(got.tokens.len(), got.confidences.len());
    }

    /// 합성 모델을 GPU 에서 돌려 스칼라 기준 구현 · CPU 결과와 맞춰 봅니다. 프리필, 이어 읽기, 글쓰기, 양자화 파일을 모두 지납니다.
    #[test]
    #[ignore = "GPU 가 필요합니다"]
    fn device_text_matches_the_scalar_reference() {
        super::check_text_matches_scalar_reference();
    }

    #[test]
    fn a_stop_token_ends_the_text_and_the_table_is_loaded_only_for_writing() {
        let dir = TempDir::new("zm-stop");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        run(&m, &IDS);
        assert!(!res.lock().unwrap().resident_groups().contains(&Group::Embedding), "판단에는 표가 없습니다");

        let first = m.generate(&IDS[..4], &GenerateOptions::new(1, vec![])).unwrap().tokens[0];
        assert!(res.lock().unwrap().resident_groups().contains(&Group::Embedding), "글쓰기에만 표가 올라옵니다");
        let stopped = m.generate(&IDS[..4], &GenerateOptions::new(5, vec![first])).unwrap();
        assert!(stopped.tokens.is_empty() && stopped.finished);

        run(&m, &IDS);
        assert!(!res.lock().unwrap().resident_groups().contains(&Group::Embedding), "판단으로 돌아가면 표를 내립니다");
        assert!(m.generate(&[], &GenerateOptions::new(1, vec![])).is_err());
        assert!(m.generate(&[300], &GenerateOptions::new(1, vec![])).is_err());
        assert!(m.generate(&IDS, &GenerateOptions::new(MAX_TOKENS, vec![])).is_err());
    }

    /// 다음 토큰을 하나 읽은 은닉 상태. 상태가 같으면 이 값이 같습니다.
    fn next_after(m: &ZoroModel, w: &[Arc<Loaded>], state: &mut ZoroState, id: u32) -> Vec<f32> {
        m.advance(&w[0], &w[1], &Device::Cpu, state, &[id]).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn a_read_leaves_the_state_alone_until_it_is_committed() {
        let dir = TempDir::new("zm-read");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let w = weights(&m, &res);
        let cpu = Device::Cpu;
        let (mut plain, mut drafted) = (m.new_state(), m.new_state());
        m.advance(&w[0], &w[1], &cpu, &mut plain, &IDS[..5]).unwrap();
        m.advance(&w[0], &w[1], &cpu, &mut drafted, &IDS[..5]).unwrap();
        // 초안을 두 번 읽어도 상태는 그대로이고, 같은 상태에서 다시 읽으면 값이 같습니다.
        let draft = |s: &ZoroState| m.read(&w[0], &w[1], &cpu, s, &[7, 299, 299], false).unwrap().0.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(draft(&drafted), draft(&drafted));
        assert_eq!(drafted.len(), 5);
        assert_eq!(next_after(&m, &w, &mut drafted, 7), next_after(&m, &w, &mut plain, 7));
    }

    #[test]
    fn a_row_does_not_depend_on_the_masks_after_it() {
        let dir = TempDir::new("zm-mode");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let w = weights(&m, &res);
        let cpu = Device::Cpu;
        let mut state = m.new_state();
        m.advance(&w[0], &w[1], &cpu, &mut state, &IDS[..5]).unwrap();
        // 검증과 초안을 한 순전파에 싣는 근거입니다. 뒤에 마스크가 붙어도 앞 행은 그대로입니다.
        let rows = |ids: &[u32]| m.read(&w[0], &w[1], &cpu, &state, ids, false).unwrap().0.narrow(0, 0, 2).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (bare, masked) = (rows(&[7, 8]), rows(&[7, 8, 299, 299, 299]));
        assert!(rel(&bare, &masked) < 1e-5, "{}", rel(&bare, &masked));
    }

    #[test]
    fn keeping_part_of_a_read_equals_reading_only_that_part() {
        let dir = TempDir::new("zm-keep");
        let res = cpu_residency();
        let (_mini, m) = model(&dir, false, StreamMode::Resident, res.clone());
        let w = weights(&m, &res);
        let cpu = Device::Cpu;
        for keep in 1..=4usize {
            let (mut parted, mut plain) = (m.new_state(), m.new_state());
            m.advance(&w[0], &w[1], &cpu, &mut parted, &IDS[..5]).unwrap();
            m.advance(&w[0], &w[1], &cpu, &mut plain, &IDS[..5]).unwrap();
            let read = m.read(&w[0], &w[1], &cpu, &parted, &IDS[5..9], true).unwrap().1;
            m.commit(&w[0], &cpu, &mut parted, read, keep).unwrap();
            m.advance(&w[0], &w[1], &cpu, &mut plain, &IDS[5..5 + keep]).unwrap();
            assert_eq!(parted.len(), 5 + keep);
            let (a, b) = (next_after(&m, &w, &mut parted, 3), next_after(&m, &w, &mut plain, 3));
            assert!(rel(&a, &b) < 1e-5, "{keep}개만 넣음: {}", rel(&a, &b));
        }
        // 앞부분만 넣을 수 없게 읽은 결과는 잘라 넣지 못합니다. 틀린 상태로 이어 쓰지 않기 위해서입니다.
        let mut state = m.new_state();
        let read = m.read(&w[0], &w[1], &cpu, &state, &IDS[..4], false).unwrap().1;
        assert!(m.commit(&w[0], &cpu, &mut state, read, 2).is_err());
        let read = m.read(&w[0], &w[1], &cpu, &state, &IDS[..4], true).unwrap().1;
        assert!(m.commit(&w[0], &cpu, &mut state, read, 5).is_err(), "읽은 것보다 많이 넣을 수 없습니다");
    }

    /// 마스크 토큰을 정한 작은 모델
    fn drafting_model(dir: &TempDir, res: SharedResidency) -> ZoroModel {
        let (_mini, m) = model(dir, false, StreamMode::Resident, res);
        m.with_diffusion(Some(BlockDiffusion { bd_size: 4, mask_id: 299 })).unwrap()
    }

    #[test]
    fn every_amount_of_speculation_writes_the_same_tokens() {
        let dir = TempDir::new("zm-spec");
        let res = cpu_residency();
        let m = drafting_model(&dir, res.clone());
        assert_eq!(m.default_speculation(), Speculation::NONE, "재지 않은 장치에서는 추측하지 않습니다");
        let want = m.generate(&IDS[..4], &GenerateOptions::new(24, vec![])).unwrap();
        assert!(want.tokens.len() > 8, "비교할 글이 너무 짧습니다: {:?}", want.tokens);
        assert_eq!(want.reads, want.tokens.len());
        assert_eq!(want.drafted, 0);
        for (masks, lookup, width) in [(1, 0, 0), (2, 0, 0), (4, 0, 0), (0, 3, 0), (1, 3, 0), (3, 6, 0), (2, 2, 3)] {
            let speculation = Speculation { masks, lookup, width };
            let got = m.generate(&IDS[..4], &GenerateOptions::new(24, vec![]).with_speculation(speculation)).unwrap();
            assert_eq!(got.tokens, want.tokens, "{speculation:?}");
            assert_eq!(got.looped, want.looped, "{speculation:?}");
            assert!(got.accepted <= got.drafted);
            for (a, b) in got.confidences.iter().zip(&want.confidences) {
                assert!((a - b).abs() < 1e-4, "{speculation:?}: 확률 {a} / {b}");
            }
        }
    }

    #[test]
    fn a_stop_token_ends_a_speculative_text_at_the_same_place() {
        let dir = TempDir::new("zm-spec-stop");
        let res = cpu_residency();
        let m = drafting_model(&dir, res.clone());
        let free = m.generate(&IDS[..4], &GenerateOptions::new(10, vec![])).unwrap();
        let stop = free.tokens[free.tokens.len() / 2];
        let at = free.tokens.iter().position(|t| *t == stop).unwrap();
        let got = m.generate(&IDS[..4], &GenerateOptions::new(10, vec![stop]).with_speculation(Speculation { masks: 3, lookup: 3, width: 0 })).unwrap();
        assert_eq!(got.tokens, free.tokens[..at]);
        assert!(got.finished);
    }

    #[test]
    fn drafting_loads_nothing_more_than_writing() {
        let dir = TempDir::new("zm-spec-res");
        let res = cpu_residency();
        let m = drafting_model(&dir, res.clone());
        m.generate(&IDS[..4], &GenerateOptions::new(6, vec![])).unwrap();
        let resident = res.lock().unwrap().resident_groups();
        let loads = |r: &SharedResidency| r.lock().unwrap().history().iter().filter(|t| t.action == Action::Load).count();
        let before = loads(&res);
        m.generate(&IDS[..4], &GenerateOptions::new(6, vec![]).with_speculation(Speculation { masks: 3, lookup: 3, width: 0 })).unwrap();
        assert_eq!(loads(&res), before, "같은 가중치라 다시 올리지 않습니다");
        assert_eq!(res.lock().unwrap().resident_groups(), resident);
        assert!(!resident.contains(&Group::Vision), "글쓰기에는 비전 타워가 없습니다");
    }

    #[test]
    fn masks_need_the_diffusion_settings_but_lookup_does_not() {
        let dir = TempDir::new("zm-spec-none");
        let (_mini, m) = model(&dir, false, StreamMode::Resident, cpu_residency());
        let masked = GenerateOptions::new(4, vec![]).with_speculation(Speculation { masks: 2, lookup: 0, width: 0 });
        let err = m.generate(&IDS[..4], &masked).expect_err("거부되어야 함");
        assert!(err.to_string().contains("블록 디퓨전"), "{err}");
        let found = GenerateOptions::new(4, vec![]).with_speculation(Speculation { masks: 0, lookup: 3, width: 0 });
        assert!(m.generate(&IDS[..4], &found).is_ok());
        assert!(m.with_diffusion(Some(BlockDiffusion { bd_size: 8, mask_id: 300 })).is_err(), "마스크가 어휘 밖입니다");
    }

    #[test]
    fn repeated_phrases_are_detected() {
        assert!(is_looping(&[1; 12]));
        assert!(is_looping(&[9, 5, 6, 5, 6, 5, 6, 5, 6, 5, 6, 5, 6]));
        assert!(is_looping(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5]));
        assert!(!is_looping(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]), "두 번은 괜찮습니다");
        assert!(!is_looping(&[5, 0, 0, 7, 0, 0, 0]), "500,000 의 000 은 반복이 아닙니다");
        assert!(!is_looping(&[1; 11]));
        assert!(!is_looping(&[1, 2, 3, 4, 5, 6]));
        assert!(!is_looping(&[]));
    }

    #[test]
    fn chunk_ranges_cover_every_block_exactly_once() {
        assert_eq!(chunk_ranges(&[10, 10, 10, 10], 25), vec![0..2, 2..4]);
        assert_eq!(chunk_ranges(&[10, 10, 10, 10], 100), vec![0..4]);
        assert_eq!(chunk_ranges(&[10, 10, 10, 10], 5), vec![0..1, 1..2, 2..3, 3..4], "블록 하나가 한도보다 커도 구간 하나");
        assert_eq!(chunk_ranges(&[], 5), Vec::<Range<usize>>::new());
        for limit in [1u64, 15, 29, 30, 1000] {
            let sizes = [7u64, 9, 30, 4, 4, 12, 1];
            let r = chunk_ranges(&sizes, limit);
            let covered: Vec<usize> = r.iter().flat_map(|x| x.clone()).collect();
            assert_eq!(covered, (0..sizes.len()).collect::<Vec<_>>(), "한도 {limit}");
        }
    }

    #[test]
    fn stream_mode_parses_the_environment_values() {
        assert_eq!(StreamMode::parse("").unwrap(), StreamMode::Auto);
        assert_eq!(StreamMode::parse("AUTO").unwrap(), StreamMode::Auto);
        assert_eq!(StreamMode::parse("0").unwrap(), StreamMode::Resident);
        assert_eq!(StreamMode::parse("resident").unwrap(), StreamMode::Resident);
        assert_eq!(StreamMode::parse("8").unwrap(), StreamMode::Chunks(8));
        assert!(StreamMode::parse("-1").is_err());
        assert!(StreamMode::parse("many").is_err());
    }

    #[test]
    fn prepare_changes_only_the_zero_centered_norms_and_the_decay_rate() {
        let t = |v: Vec<f32>| Tensor::from_vec(v.clone(), v.len(), &Device::Cpu).unwrap();
        let v = |x: Tensor| x.to_vec1::<f32>().unwrap();
        assert_eq!(v(prepare("blk.0.attn_norm.weight", t(vec![0.0, -0.5])).unwrap()), vec![1.0, 0.5]);
        assert_eq!(v(prepare("blk.7.attn_q_norm.weight", t(vec![0.25])).unwrap()), vec![1.25]);
        assert_eq!(v(prepare("output_norm.weight", t(vec![2.0])).unwrap()), vec![3.0]);
        assert_eq!(v(prepare("blk.0.ssm_norm.weight", t(vec![0.9])).unwrap()), vec![0.9], "게이트 정규화는 직접 곱함");
        let a = v(prepare("blk.0.ssm_a", t(vec![0.0, (2.0f32).ln()])).unwrap());
        assert!((a[0] + 1.0).abs() < 1e-6 && (a[1] + 2.0).abs() < 1e-6, "−exp(A_log): {a:?}");
        assert_eq!(v(prepare("blk.0.ssm_dt.bias", t(vec![3.0])).unwrap()), vec![3.0]);
    }

    #[test]
    fn the_interleaved_mrope_axes_follow_transformers() {
        // transformers `apply_interleaved_mrope`, mrope_section [11, 11, 10], 주파수 32 개
        let s = [11, 11, 10];
        let h: Vec<usize> = (0..32).filter(|&i| mrope_axis(i, s) == 1).collect();
        let w: Vec<usize> = (0..32).filter(|&i| mrope_axis(i, s) == 2).collect();
        let t: Vec<usize> = (0..32).filter(|&i| mrope_axis(i, s) == 0).collect();
        assert_eq!(h, (1..33).step_by(3).collect::<Vec<_>>());
        assert_eq!(w, (2..30).step_by(3).collect::<Vec<_>>());
        assert_eq!((t.len(), h.len(), w.len()), (11, 11, 10));
        assert_eq!(t.last(), Some(&30));
        // 몫이 없으면 모두 시간 축 (글만 읽는 1차원 RoPE)
        assert!((0..4).all(|i| mrope_axis(i, [4, 0, 0]) == 0));
    }

    #[test]
    fn image_positions_continue_after_the_grid_maximum() {
        // transformers `get_rope_index`: 이미지 토큰 (시작, 시작 + 행, 시작 + 열), 다음 글은 시작 + max(행, 열) 부터
        let slot = ImageSlot { at: 3, rows: 2, cols: 4 };
        let (pos, delta) = slot.positions(3 + 8 + 2);
        assert_eq!(&pos[..3], &[[0; 3], [1; 3], [2; 3]]);
        assert_eq!(pos[3], [3, 3, 3]);
        assert_eq!(pos[3 + 5], [3, 4, 4], "둘째 행 둘째 열");
        assert_eq!(&pos[11..], &[[7; 3], [8; 3]], "3 + max(2, 4) = 7 부터");
        assert_eq!(13 + delta, 9, "다음 토큰 위치 = 마지막 위치 + 1");
    }

    #[test]
    fn text_only_mrope_equals_the_plain_rope() -> Result<()> {
        let pos: Vec<Pos3> = (5..12).map(|p| [p; 3]).collect();
        let a = mrope(&pos, 64, 1e7, [11, 11, 10], &Device::Cpu)?;
        let b = Rope::span(5, 7, 64, 1e7, &Device::Cpu)?;
        let x = Tensor::from_vec(zoro_runtime::verify::det_normal(2 * 7 * 256, 3), (2, 7, 256), &Device::Cpu)?;
        let d = (a.apply(&x)? - b.apply(&x)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(d < 1e-6, "{d}");
        Ok(())
    }

    /// 작은 zoro + 작은 비전 mmproj. 회전 차원 8 의 주파수 넷을 (시간 2, 높이 1, 너비 1) 로 나눠 세 축을 모두 지납니다.
    fn vision_model(dir: &TempDir, res: SharedResidency) -> ZoroModel {
        let (_mini, mut m) = model(dir, false, StreamMode::Resident, res);
        m.cfg.rope_sections = [2, 1, 1];
        m.with_mmproj(crate::zoro::vision::tiny_mmproj(dir, 64))
    }

    fn tiny_image() -> crate::zoro::vision::VisionImage {
        let mut img = image::RgbImage::new(8, 8);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 30) as u8, (y * 20) as u8, 77]);
        }
        let cfg = crate::zoro::vision::VisionConfig { depth: 1, hidden: 32, ffn: 64, heads: 2, patch: 2, merge: 2, temporal: 2, out: 64, grid_side: 4 };
        crate::zoro::vision::prepare(&img, &cfg, 64).unwrap()
    }

    #[test]
    fn an_image_prompt_runs_vision_first_and_releases_it_before_the_blocks() -> Result<()> {
        let dir = TempDir::new("zm-img");
        let res = cpu_residency();
        let m = vision_model(&dir, res.clone());
        let image = tiny_image();
        assert_eq!((image.grid_h, image.grid_w), (4, 4));
        let slot = ImageSlot { at: 2, rows: 2, cols: 2 };
        let ids = [5u32, 17, 7, 7, 7, 7, 42, 120];
        let opts = GenerateOptions::new(4, vec![]);
        let (a, _) = m.generate_with_image(&ids, &image, slot, &opts)?;
        assert!(!a.tokens.is_empty());
        let log: Vec<(Action, Group)> = res.lock().unwrap().history().iter().map(|t| (t.action, t.group)).collect();
        let vision_up = log.iter().position(|e| *e == (Action::Load, Group::Vision)).expect("비전을 올림");
        let vision_down = log.iter().position(|e| *e == (Action::Release, Group::Vision)).expect("비전을 내림");
        let blocks_up = log.iter().position(|e| matches!(e, (Action::Load, Group::Blocks { .. }))).expect("블록을 올림");
        assert!(vision_up < vision_down && vision_down < blocks_up, "비전 → 비전 내림 → 텍스트 블록: {log:?}");
        assert!(!res.lock().unwrap().resident_groups().contains(&Group::Vision));
        // 프롬프트 자리와 이미지 격자가 다르면 거부
        assert!(m.generate_with_image(&ids, &image, ImageSlot { at: 2, rows: 1, cols: 4 }, &opts).is_err());
        Ok(())
    }

    #[test]
    fn decoding_after_an_image_continues_the_grid_positions() -> Result<()> {
        let dir = TempDir::new("zm-img-pos");
        let res = cpu_residency();
        let m = vision_model(&dir, res.clone());
        let w = weights(&m, &res);
        let cpu = Device::Cpu;
        let img = Tensor::from_vec(zoro_runtime::verify::det_normal(4 * 64, 9), (4, 64), &cpu)?;
        let slot = ImageSlot { at: 2, rows: 2, cols: 2 };
        let ids = [5u32, 17, 7, 7, 7, 7, 42, 120];
        let embeds = |ids: &[u32]| m.spec.file.gather_rows("token_embd.weight", ids, &cpu).unwrap();
        let x = Tensor::cat(&[embeds(&ids[..2]), img.clone(), embeds(&ids[6..])], 0)?;
        let (pos, delta) = slot.positions(ids.len());
        // 한 번에 읽고 상태에 넣은 뒤, 다음 토큰 하나를 이어 읽음
        let mut state = m.new_state();
        let (_, read) = m.read_embeds(&w[0], &w[1], &cpu, &state, x.clone(), mrope(&pos, m.cfg.rope_dim, m.cfg.rope_theta, m.cfg.rope_sections, &cpu)?, false)?;
        m.commit(&w[0], &cpu, &mut state, read, ids.len())?;
        state.delta = delta;
        let step = m.advance(&w[0], &w[1], &cpu, &mut state, &[99])?;
        // 프롬프트와 다음 토큰을 처음부터 한 번에 (다음 토큰 위치를 직접)
        let mut all_pos = pos.clone();
        let next = (ids.len() as i64 + delta) as u32;
        all_pos.push([next; 3]);
        let x2 = Tensor::cat(&[x, embeds(&[99])], 0)?;
        let (whole, _) = m.read_embeds(&w[0], &w[1], &cpu, &m.new_state(), x2, mrope(&all_pos, m.cfg.rope_dim, m.cfg.rope_theta, m.cfg.rope_sections, &cpu)?, false)?;
        let last = whole.narrow(0, ids.len(), 1)?;
        let err = rel(&step.flatten_all()?.to_vec1::<f32>()?, &last.flatten_all()?.to_vec1::<f32>()?);
        assert!(err < 1e-4, "{err}");
        Ok(())
    }

    #[test]
    fn multimodal_prefill_releases_vision_skips_embedding_table_and_sets_mrope_positions() -> Result<()> {
        let dir = TempDir::new("zm-mm-prefill");
        let res = cpu_residency();
        let m = vision_model(&dir, res.clone());
        let image = tiny_image();
        // Text (2) + Vision (4 in 2x2 grid) + Audio (3 sequential) + Text (2) = 11 tokens
        let v_slot = ImageSlot { at: 2, rows: 2, cols: 2 };
        let a_slot = AudioSlot { at: 6, tokens: 3 };
        let ids = [5u32, 17, 7, 7, 7, 7, 8, 8, 8, 42, 120];
        let (pos, delta) = multimodal_positions(ids.len(), Some(v_slot), Some(a_slot))?;
        assert_eq!(&pos[..2], &[[0; 3], [1; 3]]);
        assert_eq!(pos[2], [2, 2, 2]);
        assert_eq!(pos[5], [2, 3, 3]);
        // Next after 2 + max(2,2) = 4
        assert_eq!(&pos[6..9], &[[4; 3], [5; 3], [6; 3]]);
        assert_eq!(&pos[9..], &[[7; 3], [8; 3]]);
        assert_eq!(ids.len() as i64 + delta, 9);

        let audio = Tensor::from_vec(zoro_runtime::verify::det_normal(3 * 64, 41), (3, 64), &Device::Cpu)?;
        let h = m.hidden_states_multimodal(&ids, Some((&image, v_slot)), Some((&audio, a_slot)))?;
        assert_eq!(h.dims(), &[11, 64]);

        let log: Vec<(Action, Group)> = res.lock().unwrap().history().iter().map(|t| (t.action, t.group)).collect();
        let v_up = log.iter().position(|e| *e == (Action::Load, Group::Vision)).unwrap();
        let v_dn = log.iter().position(|e| *e == (Action::Release, Group::Vision)).unwrap();
        let b_up = log.iter().position(|e| matches!(e, (Action::Load, Group::Blocks { .. }))).unwrap();
        assert!(v_up < v_dn && v_dn < b_up, "{log:?}");
        assert!(!log.iter().any(|(_, g)| *g == Group::Embedding || *g == Group::Head), "0-generation 프리필은 lm_head 를 올리지 않습니다: {log:?}");

        // Overlapping slots are rejected
        assert!(multimodal_positions(11, Some(ImageSlot { at: 2, rows: 2, cols: 2 }), Some(AudioSlot { at: 5, tokens: 2 })).is_err());
        Ok(())
    }

    #[test]
    fn rows_to_host_refuses_broken_numbers() {
        let ok = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        assert_eq!(rows_to_host(&ok, &[1, 0]).unwrap(), vec![vec![3.0, 4.0], vec![1.0, 2.0]]);
        let bad = Tensor::from_vec(vec![1f32, f32::NAN, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        assert!(rows_to_host(&bad, &[0]).is_err());
        assert!(rows_to_host(&bad, &[1]).is_ok(), "고른 행에만 NaN 이 없으면 통과");
    }

    #[test]
    fn bonsai_sidecar_and_highway_match_across_prefill_step_and_trace() -> Result<()> {
        use zoro_runtime::bonsai::{encode_matrix_stage0, write_safetensors_raw, BonsaiSidecar, RawStEntry};
        let dir = TempDir::new("zm-bonsai");
        let mini = MiniZoro::new();
        let file = mini.write(&dir, false)?;
        let (rows, cols, r) = (128usize, 64usize, 4usize);
        // Zero highways check identity; non-zero highways test prefill == decode step == forward_trace_boundaries.
        // MiniZoro hidden=64 (not 128), so keep blk.0.ffn_down in GGUF and attach highway blk.1.bonsai_highway.{down,up}.
        let mut down_bytes = Vec::with_capacity(8 * 64 * 2);
        let mut up_bytes = Vec::with_capacity(64 * 8 * 2);
        for v in zoro_runtime::verify::det_normal(8 * 64, 511) {
            down_bytes.extend_from_slice(&half::bf16::from_f32(v * 0.25).to_bits().to_le_bytes());
        }
        for v in zoro_runtime::verify::det_normal(64 * 8, 512) {
            up_bytes.extend_from_slice(&half::bf16::from_f32(v * 0.25).to_bits().to_le_bytes());
        }
        let sc_path = dir.0.join("mini-sidecar-bf16.safetensors");
        // Verify write_safetensors_raw + highway loading (ensure encode_matrix_stage0 isn't dead-code either)
        let dummy_w = zoro_runtime::verify::det_normal(128 * 128, 513);
        let _enc = encode_matrix_stage0(&dummy_w, rows, 128, "blk.1.dummy.weight", None, r)?;
        let _ = cols;
        write_safetensors_raw(
            &sc_path,
            &[
                RawStEntry { name: "blk.1.bonsai_highway.down", dtype: "BF16", shape: vec![8, 64], bytes: &down_bytes },
                RawStEntry { name: "blk.1.bonsai_highway.up", dtype: "BF16", shape: vec![64, 8], bytes: &up_bytes },
            ],
        )?;
        let sc = Arc::new(BonsaiSidecar::open(&sc_path)?);
        let res = cpu_residency();
        let m_base = ZoroModel::new(Arc::clone(&file), cpu_residency(), StreamMode::Resident)?;
        let m_hw = ZoroModel::new_with_sidecar(file, Some(sc), res.clone(), StreamMode::Resident)?;

        let base_h = run(&m_base, &IDS);
        let prefill_h = run(&m_hw, &IDS);
        assert!(rel(&prefill_h, &base_h) > 1e-3, "non-zero highway must affect output");

        let w = res.lock().unwrap().enter(m_hw.spec(), &m_hw.generation_phase())?;
        let mut st = m_hw.new_state();
        let step_h = m_hw.advance(&w[0], &w[1], &Device::Cpu, &mut st, &IDS)?.flatten_all()?.to_vec1::<f32>()?;
        drop(w);
        assert!(rel(&step_h, &prefill_h) < 1e-4, "step vs prefill highway mismatch");

        let (traced, trace_final) = m_hw.forward_trace_boundaries(&IDS, &[1, 2])?;
        assert!(traced.contains_key(&1) && traced.contains_key(&2));
        let trace_vec = trace_final.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel(&trace_vec, &prefill_h) < 1e-4, "trace final mismatch");
        Ok(())
    }

    #[test]
    fn forward_trace_ko_matches_hidden_masks_and_exact_logits() -> Result<()> {
        let dir = TempDir::new("zm-ko-trace");
        let res = cpu_residency();
        let m = drafting_model(&dir, res.clone());
        let whole_h = run(&m, &IDS);

        let tr_clean = m.forward_trace_ko(&IDS, 1, 5, 8, &[], 0)?;
        assert_eq!(tr_clean.x_in.dims(), &[IDS.len(), 64]);
        assert_eq!(tr_clean.top_ids.dims(), &[IDS.len() - 5, 8]);
        assert_eq!(tr_clean.lse.dims(), &[IDS.len() - 5]);
        assert!(tr_clean.mask_x_in.is_none());
        let tr_vec = tr_clean.final_hidden.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel(&tr_vec, &whole_h) < 1e-4, "clean trace final_hidden mismatch");

        let tr_mask = m.forward_trace_ko(&IDS, 1, 5, 8, &[6], 3)?;
        assert_eq!(tr_mask.mask_positions, vec![6]);
        let mx = tr_mask.mask_x_in.as_ref().expect("mask_x_in present");
        assert_eq!(mx.dims(), &[4, 64]);
        let tr_mask_vec = tr_mask.final_hidden.flatten_all()?.to_vec1::<f32>()?;
        assert!(rel(&tr_mask_vec, &whole_h) < 1e-4, "masked trace final_hidden mismatch");

        // Compare traced logits against brute-force matmul at answer position 5 (index 0 in ans)
        let table = m.spec().file.read_dense("token_embd.weight", &Device::Cpu, DType::F32)?;
        let h5 = tr_mask.final_hidden.narrow(0, 5, 1)?;
        let logits5 = h5.matmul(&table.t()?)?.flatten_all()?.to_vec1::<f32>()?;
        let max_v = logits5.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let want_lse = max_v + logits5.iter().map(|&v| ((v - max_v) as f64).exp()).sum::<f64>().ln() as f32;
        let got_lse = tr_mask.lse.to_vec1::<f32>()?[0];
        assert!((got_lse - want_lse).abs() < 1e-3, "lse {got_lse} vs {want_lse}");
        let got_top0_id = tr_mask.top_ids.to_vec2::<u32>()?[0][0];
        let got_top0_val = tr_mask.top_vals.to_vec2::<f32>()?[0][0];
        assert!((got_top0_val - max_v).abs() < 1e-3);
        assert!((logits5[got_top0_id as usize] - max_v).abs() < 1e-3);
        Ok(())
    }
}
