//! gocr 언어 디코더: 층 16개 (샌드위치 정규화 · GQA 주의 · SwiGLU) + KV 캐시.
//!
//! 층: `x + 정규화(주의(정규화(x)))` 다음 `x + 정규화(MLP(정규화(x)))`.
//! 위치는 (시간, 높이, 너비) 3축이고, head_dim/2 개의 주파수를 축별로 나눠 씁니다 (`mrope_section`). 이미지 토큰은 격자 좌표를, 글자 토큰은 세 축 모두 같은 값을 갖습니다.
//! 회전은 인접한 두 차원을 한 쌍으로 돌립니다 (zoro 의 앞뒤 절반 방식과 다릅니다).
//!
//! KV 캐시와 캐시를 읽는 주의는 `ai::attention` 에 있습니다 (zoro 도 함께 씁니다).

use std::sync::Arc;

use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};

use std::sync::{Mutex, Once, OnceLock};

use super::config::GocrConfig;
pub use zoro_runtime::attention::{top1, top3, AttnMode};
use zoro_runtime::attention::{residual_rms_norm_inplace, rms_norm, rotate_pairs, silu_mul, LayerCache, StepMask};
use zoro_runtime::head::{self, HeadMap};
use zoro_runtime::kv_turbo::KvCodec;
use zoro_runtime::residency::{register_settle_hook, Loaded};
use zoro_runtime::speculative::Pick;

const ROPE_1D_CACHE_LEN: usize = 4096;

struct Rope1dEntry {
    loc: candle_core::DeviceLocation,
    theta_bits: u64,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
}

fn rope_1d_cache() -> &'static Mutex<Vec<Rope1dEntry>> {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| register_settle_hook(clear_device_caches));
    static CACHE: OnceLock<Mutex<Vec<Rope1dEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// [`zoro_runtime::residency::Residency::settle`] 호출 시 장치 1D mRoPE 캐시를 비웁니다.
pub fn clear_device_caches() {
    if let Ok(mut g) = rope_1d_cache().lock() {
        g.clear();
    }
}

fn cached_1d_rope(cfg: &GocrConfig, start: usize, len: usize, device: &Device) -> Result<Option<(Tensor, Tensor)>> {
    if device.is_cpu()
        || len == 0
        || start + len > ROPE_1D_CACHE_LEN
        || cfg.rope_sections.iter().sum::<usize>() != cfg.head_dim / 2
    {
        return Ok(None);
    }
    let loc = device.location();
    let theta_bits = cfg.rope_theta.to_bits();
    let mut guard = rope_1d_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard
        .iter()
        .find(|e| e.loc == loc && e.theta_bits == theta_bits && e.head_dim == cfg.head_dim)
    {
        return Ok(Some((
            entry.cos.narrow(0, start, len)?,
            entry.sin.narrow(0, start, len)?,
        )));
    }
    let half = cfg.head_dim / 2;
    let inv: Vec<f64> = (0..half).map(|i| cfg.rope_theta.powf(-(2.0 * i as f64) / cfg.head_dim as f64)).collect();
    let mut cos = Vec::with_capacity(ROPE_1D_CACHE_LEN * half);
    let mut sin = Vec::with_capacity(ROPE_1D_CACHE_LEN * half);
    for p in 0..ROPE_1D_CACHE_LEN {
        let pf = p as f64;
        for &f in &inv {
            let angle = pf * f;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let cos_t = Tensor::from_vec(cos, (ROPE_1D_CACHE_LEN, half), device)?;
    let sin_t = Tensor::from_vec(sin, (ROPE_1D_CACHE_LEN, half), device)?;
    let out = (cos_t.narrow(0, start, len)?, sin_t.narrow(0, start, len)?);
    if guard.len() >= 8 {
        guard.clear();
    }
    guard.push(Rope1dEntry { loc, theta_bits, head_dim: cfg.head_dim, cos: cos_t, sin: sin_t });
    Ok(Some(out))
}

/// 토큰의 (시간, 높이, 너비) 위치
pub type Pos = [u32; 3];

/// `BLUEPRINT_GOCR_PROFILE=1` 이면 디코딩 순전파의 단계별 시간을 모읍니다 (장치 작업을 단계마다 기다리므로 느려짐, 측정 전용).
/// 칸: [q·k·v 투영, 주의(캐시 읽기), 출력 투영, MLP, 정규화 · 잔차, 출력 투영(어휘)]
pub mod profile {
    use std::sync::Mutex;
    use std::time::Instant;

    pub const NAMES: [&str; 6] = ["qkv", "attend", "o_proj", "mlp", "norm", "head"];
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static TIMES: Mutex<([f64; 6], [u64; 6])> = Mutex::new(([0.0; 6], [0; 6]));

    pub fn on() -> bool {
        *ON.get_or_init(|| zoro_runtime::env::var("GOCR_PROFILE").ok_or(()).is_ok_and(|v| v == "1"))
    }

    /// 장치 작업이 끝날 때까지 기다린 뒤의 시각
    pub fn mark(t: &candle_core::Tensor) -> Instant {
        if on() {
            let _ = t.flatten_all().and_then(|f| f.narrow(0, 0, 1)).and_then(|f| f.to_device(&candle_core::Device::Cpu));
        }
        Instant::now()
    }

    pub fn add(slot: usize, since: Instant) {
        if on() {
            let mut g = TIMES.lock().unwrap_or_else(|p| p.into_inner());
            g.0[slot] += since.elapsed().as_secs_f64() * 1e3;
            g.1[slot] += 1;
        }
    }

    /// `t` 의 장치 작업이 끝날 때까지 기다린 뒤 `since` 부터의 시간을 `slot` 에 더하고 지금 시각을 돌려줍니다.
    /// 기다린 다음에 더해야 장치 시간이 그 칸에 들어갑니다 (먼저 더하면 띄우는 시간만 세고 장치 시간은 어느 칸에도 안 들어감).
    pub fn lap(slot: usize, since: Instant, t: &candle_core::Tensor) -> Instant {
        if on() {
            let now = mark(t);
            add(slot, since);
            now
        } else {
            Instant::now()
        }
    }

    /// 모은 시간 (ms) 을 꺼내고 비웁니다.
    pub fn take() -> [f64; 6] {
        let mut g = TIMES.lock().unwrap_or_else(|p| p.into_inner());
        let out = g.0;
        *g = ([0.0; 6], [0; 6]);
        out
    }
}

pub struct KvCache {
    layers: Vec<LayerCache>,
    len: usize,
}

/// 새 토큰들의 층별 (전치한 키, 값). 캐시에 넣을지, 앞 몇 개만 넣을지는 호출자가 정합니다 (초안은 버리고, 검증은 일치한 앞부분만 넣습니다).
pub struct PendingKv {
    layers: Vec<(Tensor, Tensor)>,
    n: usize,
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self::with_codec(n_layers, None)
    }

    /// 코덱이 있으면 키 · 값을 FP8 로 압축해 보관합니다.
    pub fn with_codec(n_layers: usize, codec: Option<Arc<KvCodec>>) -> Self {
        Self::with_codec_capacity(n_layers, codec, 0)
    }

    /// 코덱과 예상 총 토큰 수(`planned_tokens`)로 압축 버퍼를 초기 예약합니다 (재할당 복사 방지).
    pub fn with_codec_capacity(n_layers: usize, codec: Option<Arc<KvCodec>>, planned_tokens: usize) -> Self {
        Self { layers: (0..n_layers).map(|_| LayerCache::with_capacity(codec.clone(), planned_tokens)).collect(), len: 0 }
    }

    /// 캐시에 들어간 토큰 수
    pub fn len(&self) -> usize {
        self.len
    }

    /// 새 토큰 앞 `keep` 개의 키 · 값을 캐시에 넣습니다.
    pub fn commit(&mut self, pending: &PendingKv, keep: usize) -> Result<()> {
        if keep > pending.n {
            return Err(anyhow!("넣을 토큰 {keep}개가 계산한 토큰 {}개보다 많습니다", pending.n));
        }
        if keep == 0 {
            return Ok(());
        }
        for (lc, (kt, v)) in self.layers.iter_mut().zip(&pending.layers) {
            if keep == pending.n {
                lc.push(kt, v)?;
            } else {
                lc.push(&kt.narrow(2, 0, keep)?.contiguous()?, &v.narrow(1, 0, keep)?.contiguous()?)?;
            }
        }
        self.len += keep;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// 위치 → cos, sin `[토큰, head_dim/2]` (1D 연속 디코드 위치는 장치 캐시 `[4096, half]` 에서 슬라이스)
pub fn rope_tables(cfg: &GocrConfig, pos: &[Pos], device: &Device) -> Result<(Tensor, Tensor)> {
    if !pos.is_empty() {
        let p0 = pos[0][0];
        let is_1d_contig = pos.iter().enumerate().all(|(i, &p)| p == [p0 + i as u32; 3]);
        if is_1d_contig {
            if let Some(hit) = cached_1d_rope(cfg, p0 as usize, pos.len(), device)? {
                return Ok(hit);
            }
        }
    }
    let half = cfg.head_dim / 2;
    let inv: Vec<f64> = (0..half).map(|i| cfg.rope_theta.powf(-(2.0 * i as f64) / cfg.head_dim as f64)).collect();
    let mut axis = Vec::with_capacity(half);
    for (a, &k) in cfg.rope_sections.iter().enumerate() {
        axis.extend(std::iter::repeat_n(a, k));
    }
    let n = pos.len();
    let (mut cos, mut sin) = (Vec::with_capacity(n * half), Vec::with_capacity(n * half));
    for p in pos {
        for i in 0..half {
            let angle = p[axis[i]] as f64 * inv[i];
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    Ok((Tensor::from_vec(cos, (n, half), device)?, Tensor::from_vec(sin, (n, half), device)?))
}

/// 언어 단계에서 받은 가중치로 돌아가는 디코더
pub struct Decoder<'a> {
    pub cfg: &'a GocrConfig,
    pub blocks: &'a Loaded,
    pub output: &'a Loaded,
    /// 잘라 낸 출력 투영의 행 번호 (`ai::trim`). 없으면 `output.weight` 가 전체 어휘입니다.
    pub head: Option<std::sync::Arc<HeadMap>>,
}

impl Decoder<'_> {
    /// 새 토큰 임베딩 `x` `[n, hidden]` 를 층 전체에 통과시켜 은닉 상태 `[n, hidden]` (최종 정규화 전)와 새 토큰의 키 · 값을 돌려줍니다.
    /// 캐시는 바뀌지 않습니다. 넣으려면 [`KvCache::commit`] 을 부릅니다.
    pub fn forward(&self, cache: &KvCache, x: &Tensor, pos: &[Pos], mode: AttnMode) -> Result<(Tensor, PendingKv)> {
        let (cos, sin) = rope_tables(self.cfg, pos, x.device())?;
        let n = x.dim(0)?;
        let mask = StepMask::new(mode, n, self.cfg.n_heads / self.cfg.n_kv_heads, x.device())?;
        let mut h = x.clone();
        let mut pending_delta: Option<Tensor> = None;
        let mut layers = Vec::with_capacity(self.cfg.n_layers);
        for i in 0..self.cfg.n_layers {
            let (next_x, next_delta, kv) = self.layer(&cache.layers[i], i, h, pending_delta.as_ref(), &cos, &sin, &mask)?;
            h = next_x;
            pending_delta = Some(next_delta);
            layers.push(kv);
        }
        if let Some(delta) = pending_delta {
            h = (h + delta)?;
        }
        Ok((h, PendingKv { layers, n }))
    }

    pub fn forward_trace_boundaries(&self, cache: &KvCache, x: &Tensor, pos: &[Pos], mode: AttnMode, boundaries: &[usize]) -> Result<(std::collections::HashMap<usize, Tensor>, Tensor)> {
        let (cos, sin) = rope_tables(self.cfg, pos, x.device())?;
        let n = x.dim(0)?;
        let mask = StepMask::new(mode, n, self.cfg.n_heads / self.cfg.n_kv_heads, x.device())?;
        let mut h = x.clone();
        let mut captured = std::collections::HashMap::new();
        for i in 0..self.cfg.n_layers {
            let w = self.blocks;
            let p = |s: &str| format!("blk.{i}.{s}");
            let eps = self.cfg.rms_eps;
            let h_attn = rms_norm(&h, w.dense(&p("attn_norm.weight"))?, eps)?;
            let (a, _) = self.attention(&cache.layers[i], i, &h_attn, &cos, &sin, &mask)?;
            let a = rms_norm(&a, w.dense(&p("post_attn_norm.weight"))?, eps)?;
            let (x_mid, h_mlp) = residual_rms_norm_inplace(h, &a, w.dense(&p("ffn_norm.weight"))?, eps)?;
            let gu = w.linear(&p("ffn_gate_up.weight"), &h_mlp)?;
            let ffn = self.cfg.ffn;
            let gate = gu.narrow(1, 0, ffn)?;
            let up = gu.narrow(1, ffn, ffn)?;
            let m = w.linear(&p("ffn_down.weight"), &zoro_runtime::attention::silu_mul(&gate, &up)?)?;
            let m = rms_norm(&m, w.dense(&p("post_ffn_norm.weight"))?, eps)?;
            let x_after = (x_mid + m)?;
            if boundaries.contains(&i) {
                captured.insert(i, x_after.to_device(&Device::Cpu)?);
            }
            h = if w.has(&p("bonsai_highway.down")) {
                let hw_h = candle_nn::ops::silu(&w.linear(&p("bonsai_highway.down"), &x_after)?)?;
                (x_after + w.linear(&p("bonsai_highway.up"), &hw_h)?)?
            } else {
                x_after
            };
        }
        Ok((captured, self.normed(&h)?.to_device(&Device::Cpu)?))
    }

    /// 정규화된 최종 은닉 상태를 반환합니다 (교정/로짓 추출용).
    pub fn normed_hidden(&self, h: &Tensor) -> Result<Tensor> {
        self.normed(h)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        lc: &LayerCache,
        i: usize,
        x: Tensor,
        pending_delta: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        mask: &StepMask,
    ) -> Result<(Tensor, Tensor, (Tensor, Tensor))> {
        let w = self.blocks;
        let p = |s: &str| format!("blk.{i}.{s}");
        let eps = self.cfg.rms_eps;
        let t = profile::mark(&x);
        // 🌟 [SPD-08] 직전 층의 FFN 잔차(`pending_delta`)와 이번 층 `attn_norm` 을 1회 인플레이스 커널로 융합합니다.
        let (x, h) = match pending_delta {
            Some(delta) => residual_rms_norm_inplace(x, delta, w.dense(&p("attn_norm.weight"))?, eps)?,
            None => {
                let normed = rms_norm(&x, w.dense(&p("attn_norm.weight"))?, eps)?;
                (x, normed)
            }
        };
        profile::lap(4, t, &h);
        let (a, kv) = self.attention(lc, i, &h, cos, sin, mask)?;
        let t = profile::mark(&a);
        let a = rms_norm(&a, w.dense(&p("post_attn_norm.weight"))?, eps)?;
        let (x, h) = residual_rms_norm_inplace(x, &a, w.dense(&p("ffn_norm.weight"))?, eps)?;
        let t = profile::lap(4, t, &h);
        let gu = w.linear(&p("ffn_gate_up.weight"), &h)?;
        let ffn = self.cfg.ffn;
        let gate = gu.narrow(1, 0, ffn)?;
        let up = gu.narrow(1, ffn, ffn)?;
        let m = w.linear(&p("ffn_down.weight"), &silu_mul(&gate, &up)?)?;
        let t = profile::lap(3, t, &m);
        let m = rms_norm(&m, w.dense(&p("post_ffn_norm.weight"))?, eps)?;
        profile::lap(4, t, &m);
        if w.has(&p("bonsai_highway.down")) {
            let x_after = (x + m)?;
            let hw_h = candle_nn::ops::silu(&w.linear(&p("bonsai_highway.down"), &x_after)?)?;
            let hw_delta = w.linear(&p("bonsai_highway.up"), &hw_h)?;
            return Ok((x_after, hw_delta, kv));
        }
        Ok((x, m, kv))
    }

    fn attention(&self, lc: &LayerCache, i: usize, h: &Tensor, cos: &Tensor, sin: &Tensor, mask: &StepMask) -> Result<(Tensor, (Tensor, Tensor))> {
        let w = self.blocks;
        let c = self.cfg;
        let p = |s: &str| format!("blk.{i}.{s}");
        let n = h.dim(0)?;
        let (nh, nkv, d) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let t = profile::mark(h);
        let q = w.linear(&p("attn_q.weight"), h)?.reshape((n, nh, d))?.transpose(0, 1)?.contiguous()?;
        let k = w.linear(&p("attn_k.weight"), h)?.reshape((n, nkv, d))?.transpose(0, 1)?.contiguous()?;
        let v = w.linear(&p("attn_v.weight"), h)?.reshape((n, nkv, d))?.transpose(0, 1)?.contiguous()?;
        let q = rotate_pairs(&q, cos, sin)?;
        let k = rotate_pairs(&k, cos, sin)?;
        let kt = k.transpose(1, 2)?.contiguous()?;
        let t = profile::lap(0, t, &kt);
        let o = lc.attend(&q, &kt, &v, mask, 1.0 / (d as f64).sqrt())?;
        let t = profile::lap(1, t, &o);
        let o = o.transpose(0, 1)?.contiguous()?.reshape((n, nh * d))?;
        let out = w.linear(&p("attn_output.weight"), &o)?;
        profile::lap(2, t, &out);
        Ok((out, (kt, v)))
    }

    fn normed(&self, h: &Tensor) -> Result<Tensor> {
        rms_norm(h, self.output.dense("output_norm.weight")?, self.cfg.rms_eps)
    }

    /// 은닉 상태 `[n, hidden]` → 출력 투영의 로짓 `[n, 행]` (CPU). 잘라 냈으면 남긴 행만, 아니면 전체 어휘입니다.
    pub fn logits(&self, h: &Tensor) -> Result<Vec<Vec<f32>>> {
        head::logits(self.output, "output.weight", self.head.as_deref(), &self.normed(h)?)
    }

    /// 초안용 1위 토큰 뽑기 (`need_conf=false` 면 0-byte 그리디 경로, `true` 면 장치 softmax 확률 포함)
    pub fn draft_picks(&self, h: &Tensor, need_conf: bool) -> Result<Vec<Pick>> {
        let t = profile::mark(h);
        let nh = self.normed(h)?;
        let out = if !need_conf {
            head::top1_greedy_on_device(self.output, "output.weight", self.head.as_deref(), None, &nh)?
                .into_iter()
                .map(|token| Pick::new(token, 1.0))
                .collect()
        } else {
            head::top1_on_device(self.output, "output.weight", self.head.as_deref(), None, &nh)?
                .into_iter()
                .map(|(token, conf)| Pick::new(token, conf))
                .collect()
        };
        profile::add(5, t);
        Ok(out)
    }

    /// 행마다 상위 셋 (번호는 전체 어휘). 장치에서 `SHADOW_CEIL` 이상 고신뢰 행은 전체 로짓 D2H 복사를 생략합니다.
    pub fn picks(&self, h: &Tensor) -> Result<Vec<Pick>> {
        let t = profile::mark(h);
        let out = head::picks_on_device(
            self.output,
            "output.weight",
            self.head.as_deref(),
            None,
            &self.normed(h)?,
            super::SHADOW_CEIL,
        )?;
        profile::add(5, t);
        Ok(out)
    }

    /// 마지막 행의 상위 셋
    pub fn last_pick(&self, h: &Tensor) -> Result<Pick> {
        let n = h.dim(0)?;
        self.picks(&h.narrow(0, n - 1, 1)?)?.into_iter().next().ok_or_else(|| anyhow!("빈 로짓"))
    }

    /// teacher forcing: 행 i 의 다음 토큰이 `targets[i]` 일 때의 (음의 로그 확률, 1위 토큰). 남긴 행의 소프트맥스입니다.
    pub fn score(&self, h: &Tensor, targets: &[u32]) -> Result<Vec<(f32, u32)>> {
        head::score(self.output, "output.weight", self.head.as_deref(), &self.normed(h)?, targets)
    }
}

/// 작은 합성 gocr 디코더 CPU vs GPU 검증 공용 실행기.
#[doc(hidden)]
pub fn check_decoder_matches_cpu() -> Result<()> {
    use zoro_runtime::accel;
    use zoro_runtime::residency::{Budget, Group, ModelId, ModelSpec, Phase, Residency};
    use zoro_runtime::verify::{det_normal, rel_err};
    use zoro_runtime::weights::testing::{write_gguf, TempDir};
    use zoro_runtime::weights::WeightFile;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;

    let mini_on = |device: &Device| -> (GocrConfig, Arc<Loaded>, Arc<Loaded>, TempDir) {
        let cfg = GocrConfig {
            n_layers: 2, hidden: 16, ffn: 32, vocab: 50, n_heads: 4, n_kv_heads: 2, head_dim: 8,
            rms_eps: 1e-5, rope_theta: 10000.0, rope_sections: [2, 1, 1],
            v_depth: 1, v_hidden: 32, v_ffn: 64, v_heads: 2, v_patch: 2, v_merge: 2, v_out: 16, v_rms_eps: 1e-5,
            image_token: 40, image_start: 41, image_end: 42, eos: vec![49],
        };
        let (d, ffn, hq, hk) = (cfg.hidden, cfg.ffn, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
        let mut t: Vec<(String, Tensor, GgmlDType)> = Vec::new();
        let mut seed = 40u64;
        let mut add = |name: String, shape: Vec<usize>, gain: f32| {
            seed += 1;
            let n: usize = shape.iter().product();
            let v: Vec<f32> = det_normal(n, seed).into_iter().map(|x| x * gain).collect();
            t.push((name, Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), GgmlDType::F32));
        };
        for i in 0..cfg.n_layers {
            for n in ["attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm"] {
                add(format!("blk.{i}.{n}.weight"), vec![d], 0.5);
            }
            add(format!("blk.{i}.attn_q.weight"), vec![hq, d], 0.2);
            add(format!("blk.{i}.attn_k.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_v.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_output.weight"), vec![d, hq], 0.2);
            add(format!("blk.{i}.ffn_gate_up.weight"), vec![2 * ffn, d], 0.2);
            add(format!("blk.{i}.ffn_down.weight"), vec![d, ffn], 0.2);
        }
        add("output_norm.weight".into(), vec![d], 0.5);
        add("output.weight".into(), vec![cfg.vocab, d], 0.2);
        let dir = TempDir::new("gocr-text");
        let path = dir.0.join("mini.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("gocr".into()))], &t).unwrap();
        let file = Arc::new(WeightFile::open(&path).unwrap());
        let spec = ModelSpec::new(ModelId::Gocr, file);
        let mut res = Residency::new(device.clone(), Budget::unlimited());
        let mut h = res.enter(&spec, &Phase::new("언어", [Group::blocks(0..cfg.n_layers), Group::Output])).unwrap();
        let output = h.pop().unwrap();
        let blocks = h.pop().unwrap();
        (cfg, blocks, output, dir)
    };
    let read = |dev: &Device| -> Result<Tensor> {
        let (cfg, blocks, output, _dir) = mini_on(dev);
        let dec = Decoder { cfg: &cfg, blocks: &blocks, output: &output, head: None };
        let x = Tensor::from_vec(det_normal(12 * cfg.hidden, 5), (12, cfg.hidden), dev)?;
        let pos = |from: usize, n: usize| -> Vec<Pos> { (from..from + n).map(|i| [i as u32; 3]).collect() };
        let mut cache = KvCache::new(cfg.n_layers);
        let (_, kv) = dec.forward(&cache, &x.narrow(0, 0, 9)?.contiguous()?, &pos(0, 9), AttnMode::Causal)?;
        cache.commit(&kv, 9)?;
        let mut h = None;
        for at in 9..12 {
            let (y, kv) = dec.forward(&cache, &x.narrow(0, at, 1)?.contiguous()?, &pos(at, 1), AttnMode::Causal)?;
            cache.commit(&kv, 1)?;
            h = Some(y);
        }
        let logits = dec.logits(&h.expect("마지막 은닉 상태"))?.pop().expect("마지막 행");
        Ok(Tensor::from_vec(logits, cfg.vocab, &Device::Cpu)?)
    };
    let device = accel::test_gpu();
    let err = rel_err(&read(&device)?, &read(&Device::Cpu)?)?;
    assert!(err < 1e-3, "{err}");
    println!("[DEVICE-CHECK] {} gocr 언어: CPU 대비 상대오차 {err:.1e}", accel::backend_name(&device));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoro_runtime::attention::attend;
    use zoro_runtime::residency::{Budget, Group, ModelId, ModelSpec, Phase, Residency};
    use zoro_runtime::verify::{det_normal, rel_err};
    use zoro_runtime::weights::testing::{write_gguf, TempDir};
    use zoro_runtime::weights::WeightFile;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;
    use std::sync::Arc;

    #[test]
    fn pair_rotation_matches_the_definition() -> Result<()> {
        let (h, n, d) = (2usize, 3usize, 8usize);
        let x = Tensor::from_vec(det_normal(h * n * d, 1), (h, n, d), &Device::Cpu)?;
        let c = Tensor::from_vec(det_normal(n * d / 2, 2), (n, d / 2), &Device::Cpu)?;
        let s = Tensor::from_vec(det_normal(n * d / 2, 3), (n, d / 2), &Device::Cpu)?;
        let out = rotate_pairs(&x, &c, &s)?.flatten_all()?.to_vec1::<f32>()?;
        let xs = x.flatten_all()?.to_vec1::<f32>()?;
        let (cs, ss) = (c.flatten_all()?.to_vec1::<f32>()?, s.flatten_all()?.to_vec1::<f32>()?);
        for head in 0..h {
            for t in 0..n {
                for i in 0..d / 2 {
                    let b = (head * n + t) * d + 2 * i;
                    let (a0, a1) = (xs[b], xs[b + 1]);
                    let (ci, si) = (cs[t * d / 2 + i], ss[t * d / 2 + i]);
                    assert!((out[b] - (a0 * ci - a1 * si)).abs() < 1e-5);
                    assert!((out[b + 1] - (a1 * ci + a0 * si)).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn top1_gives_the_argmax_and_its_probability() {
        let (i, p) = top1(&[0.0, 3.0, 1.0]);
        assert_eq!(i, 1);
        let z = 1.0 + (-3.0f32).exp() + (-2.0f32).exp();
        assert!((p - 1.0 / z).abs() < 1e-6);
    }

    #[test]
    fn attention_in_one_shot_equals_attention_with_a_cache() -> Result<()> {
        // 토큰 6개를 한 번에 계산한 결과와, 앞 4개를 캐시에 넣고 뒤 2개를 계산한 결과가 같아야 합니다.
        let (h, hkv, d) = (4usize, 2usize, 8usize);
        let t = 6;
        let dev = Device::Cpu;
        let q = Tensor::from_vec(det_normal(h * t * d, 7), (h, t, d), &dev)?;
        let k = Tensor::from_vec(det_normal(hkv * t * d, 8), (hkv, t, d), &dev)?;
        let v = Tensor::from_vec(det_normal(hkv * t * d, 9), (hkv, t, d), &dev)?;
        let kt = k.transpose(1, 2)?.contiguous()?;
        let whole = attend(&q, &kt, &v, &[], &StepMask::new(AttnMode::Causal, t, h / hkv, &dev)?, 0.5)?;
        let mut lc = LayerCache::default();
        lc.push(&kt.narrow(2, 0, 3)?.contiguous()?, &v.narrow(1, 0, 3)?.contiguous()?)?;
        lc.push(&kt.narrow(2, 3, 1)?.contiguous()?, &v.narrow(1, 3, 1)?.contiguous()?)?;
        let tail = attend(
            &q.narrow(1, 4, 2)?.contiguous()?,
            &kt.narrow(2, 4, 2)?.contiguous()?,
            &v.narrow(1, 4, 2)?.contiguous()?,
            &lc.segments(),
            &StepMask::new(AttnMode::Causal, 2, h / hkv, &dev)?,
            0.5,
        )?;
        let err = rel_err(&tail, &whole.narrow(1, 4, 2)?)?;
        assert!(err < 1e-5, "{err}");
        Ok(())
    }

    /// 층 2개짜리 작은 디코더 (가중치는 F32)
    struct Mini {
        cfg: GocrConfig,
        blocks: std::sync::Arc<Loaded>,
        output: std::sync::Arc<Loaded>,
        device: Device,
        _dir: TempDir,
    }

    fn mini() -> Mini {
        mini_on(&Device::Cpu)
    }

    fn mini_on(device: &Device) -> Mini {
        let cfg = GocrConfig {
            n_layers: 2,
            hidden: 16,
            ffn: 32,
            vocab: 50,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            rope_sections: [2, 1, 1],
            v_depth: 1,
            v_hidden: 32,
            v_ffn: 64,
            v_heads: 2,
            v_patch: 2,
            v_merge: 2,
            v_out: 16,
            v_rms_eps: 1e-5,
            image_token: 40,
            image_start: 41,
            image_end: 42,
            eos: vec![49],
        };
        let (d, ffn, hq, hk) = (cfg.hidden, cfg.ffn, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
        let mut t: Vec<(String, Tensor, GgmlDType)> = Vec::new();
        let mut seed = 40u64;
        let mut add = |name: String, shape: Vec<usize>, gain: f32| {
            seed += 1;
            let n: usize = shape.iter().product();
            let v: Vec<f32> = det_normal(n, seed).into_iter().map(|x| x * gain).collect();
            t.push((name, Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), GgmlDType::F32));
        };
        for i in 0..cfg.n_layers {
            for n in ["attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm"] {
                add(format!("blk.{i}.{n}.weight"), vec![d], 0.5);
            }
            add(format!("blk.{i}.attn_q.weight"), vec![hq, d], 0.2);
            add(format!("blk.{i}.attn_k.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_v.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_output.weight"), vec![d, hq], 0.2);
            add(format!("blk.{i}.ffn_gate_up.weight"), vec![2 * ffn, d], 0.2);
            add(format!("blk.{i}.ffn_down.weight"), vec![d, ffn], 0.2);
        }
        add("output_norm.weight".into(), vec![d], 0.5);
        add("output.weight".into(), vec![cfg.vocab, d], 0.2);
        let dir = TempDir::new("gocr-text");
        let path = dir.0.join("mini.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("gocr".into()))], &t).unwrap();
        let file = Arc::new(WeightFile::open(&path).unwrap());
        let spec = ModelSpec::new(ModelId::Gocr, file);
        let mut res = Residency::new(device.clone(), Budget::unlimited());
        let mut h = res.enter(&spec, &Phase::new("언어", [Group::blocks(0..cfg.n_layers), Group::Output])).unwrap();
        let output = h.pop().unwrap();
        let blocks = h.pop().unwrap();
        Mini { cfg, blocks, output, device: device.clone(), _dir: dir }
    }

    impl Mini {
        fn dec(&self) -> Decoder<'_> {
            Decoder { cfg: &self.cfg, blocks: &self.blocks, output: &self.output, head: None }
        }

        fn embed(&self, n: usize, seed: u64) -> Tensor {
            Tensor::from_vec(det_normal(n * self.cfg.hidden, seed), (n, self.cfg.hidden), &self.device).unwrap()
        }
    }

    fn positions(from: usize, n: usize) -> Vec<Pos> {
        (from..from + n).map(|i| [i as u32; 3]).collect()
    }

    /// 프리필 뒤에 토큰을 조금씩 넣은 결과가 한 번에 읽은 결과와 같아야 합니다. `TAIL_LIMIT` 를 넘겨 합치는 경로까지 지납니다.
    #[test]
    fn reading_in_pieces_equals_reading_everything_at_once() -> Result<()> {
        let m = mini();
        let dec = m.dec();
        let total = zoro_runtime::attention::TAIL_LIMIT + 30;
        let x = m.embed(total, 5);
        let (whole, _) = dec.forward(&KvCache::new(m.cfg.n_layers), &x, &positions(0, total), AttnMode::Causal)?;

        let mut cache = KvCache::new(m.cfg.n_layers);
        let mut at = 0;
        let mut got = Vec::new();
        for n in std::iter::once(9).chain(std::iter::repeat_n(7, total / 7)) {
            let n = n.min(total - at);
            if n == 0 {
                break;
            }
            let (h, kv) = dec.forward(&cache, &x.narrow(0, at, n)?.contiguous()?, &positions(at, n), AttnMode::Causal)?;
            cache.commit(&kv, n)?;
            got.push(h);
            at += n;
        }
        assert_eq!(cache.len(), total);
        let refs: Vec<&Tensor> = got.iter().collect();
        let err = rel_err(&Tensor::cat(&refs, 0)?, &whole)?;
        assert!(err < 1e-4, "{err}");
        Ok(())
    }

    /// 프리필 뒤에 한 토큰씩 읽은 로짓이 GPU 와 CPU 에서 같아야 합니다.
    #[test]
    #[ignore = "GPU 가 필요합니다"]
    fn device_decoder_matches_the_cpu() -> Result<()> {
        super::check_decoder_matches_cpu()
    }

    /// FP8 로 압축한 캐시로 읽어도 원본 캐시와 가깝고, 앞부분만 넣어도 문맥이 어긋나지 않습니다.
    #[test]
    fn a_compressed_cache_reads_close_to_the_exact_one() -> Result<()> {
        let m = mini();
        let dec = m.dec();
        let total = 40usize;
        let x = m.embed(total, 31);
        let read = |codec: Option<Arc<KvCodec>>| -> Result<Tensor> {
            let mut cache = KvCache::with_codec(m.cfg.n_layers, codec);
            let (_, kv) = dec.forward(&cache, &x.narrow(0, 0, 30)?.contiguous()?, &positions(0, 30), AttnMode::Causal)?;
            cache.commit(&kv, 30)?;
            // 세 토큰을 읽고 하나만 넣은 뒤, 한 토큰씩 읽습니다.
            let (_, kv) = dec.forward(&cache, &x.narrow(0, 30, 3)?.contiguous()?, &positions(30, 3), AttnMode::Causal)?;
            cache.commit(&kv, 1)?;
            let mut h = None;
            for at in 31..total {
                let (y, kv) = dec.forward(&cache, &x.narrow(0, at, 1)?.contiguous()?, &positions(at, 1), AttnMode::Causal)?;
                cache.commit(&kv, 1)?;
                h = Some(y);
            }
            assert_eq!(cache.len(), total);
            Ok(h.expect("마지막 은닉 상태"))
        };
        let exact = read(None)?;
        let got = read(Some(Arc::new(KvCodec::new(m.cfg.head_dim, &Device::Cpu)?)))?;
        let err = rel_err(&got, &exact)?;
        assert!(err < 0.1, "{err}");
        Ok(())
    }

    /// 검증에서 앞부분만 채택하면, 다음 계산은 채택한 토큰만 문맥으로 봐야 합니다.
    #[test]
    fn a_partial_commit_keeps_only_the_accepted_tokens() -> Result<()> {
        let m = mini();
        let dec = m.dec();
        let (head, tail) = (6usize, 4usize);
        let x = m.embed(head + tail + 1, 6);
        let mut cache = KvCache::new(m.cfg.n_layers);
        let (_, kv) = dec.forward(&cache, &x.narrow(0, 0, head)?.contiguous()?, &positions(0, head), AttnMode::Causal)?;
        cache.commit(&kv, head)?;
        let (_, kv) = dec.forward(&cache, &x.narrow(0, head, tail)?.contiguous()?, &positions(head, tail), AttnMode::Causal)?;
        cache.commit(&kv, 2)?;
        assert_eq!(cache.len(), head + 2);
        // 채택한 두 토큰 뒤에 새 토큰을 잇습니다.
        let next = x.narrow(0, head + tail, 1)?.contiguous()?;
        let (h, _) = dec.forward(&cache, &next, &positions(head + 2, 1), AttnMode::Causal)?;

        let along = Tensor::cat(&[x.narrow(0, 0, head + 2)?, next.clone()], 0)?.contiguous()?;
        let (whole, _) = dec.forward(&KvCache::new(m.cfg.n_layers), &along, &positions(0, head + 3), AttnMode::Causal)?;
        let err = rel_err(&h, &whole.narrow(0, head + 2, 1)?)?;
        assert!(err < 1e-4, "{err}");
        assert!(cache.commit(&kv_of(&dec, &cache, &next)?, 2).is_err(), "계산한 것보다 많이 넣을 수 없습니다");
        Ok(())
    }

    fn kv_of(dec: &Decoder<'_>, cache: &KvCache, x: &Tensor) -> Result<PendingKv> {
        Ok(dec.forward(cache, x, &positions(cache.len(), 1), AttnMode::Causal)?.1)
    }

    #[test]
    fn a_draft_does_not_touch_the_cache() -> Result<()> {
        let m = mini();
        let dec = m.dec();
        let x = m.embed(5, 8);
        let mut cache = KvCache::new(m.cfg.n_layers);
        let (_, kv) = dec.forward(&cache, &x, &positions(0, 5), AttnMode::Causal)?;
        cache.commit(&kv, 5)?;
        let draft = m.embed(3, 9);
        let (a, _) = dec.forward(&cache, &draft, &positions(5, 3), AttnMode::Block)?;
        let (b, _) = dec.forward(&cache, &draft, &positions(5, 3), AttnMode::Block)?;
        assert_eq!(cache.len(), 5);
        assert!(rel_err(&a, &b)? < 1e-7, "커밋하지 않으면 다음 계산에 영향이 없습니다");
        let (c, _) = dec.forward(&cache, &draft, &positions(5, 3), AttnMode::Causal)?;
        assert!(rel_err(&a, &c)? > 1e-4, "블록과 인과 주의는 결과가 다릅니다");
        assert_eq!(dec.logits(&a)?.len(), 3);
        assert_eq!(dec.logits(&a)?[0].len(), m.cfg.vocab);
        Ok(())
    }

    #[test]
    fn block_mode_lets_a_token_see_later_tokens_of_its_block() -> Result<()> {
        let (h, hkv, d, t) = (2usize, 2usize, 4usize, 3usize);
        let dev = Device::Cpu;
        let q = Tensor::from_vec(det_normal(h * t * d, 17), (h, t, d), &dev)?;
        let k = Tensor::from_vec(det_normal(hkv * t * d, 18), (hkv, t, d), &dev)?;
        let v = Tensor::from_vec(det_normal(hkv * t * d, 19), (hkv, t, d), &dev)?;
        let mut v2 = v.flatten_all()?.to_vec1::<f32>()?;
        for head in 0..hkv {
            for i in 0..d {
                v2[(head * t + t - 1) * d + i] += 3.0;
            }
        }
        let v2 = Tensor::from_vec(v2, (hkv, t, d), &dev)?;
        let kt = k.transpose(1, 2)?.contiguous()?;
        let diff = |mode| -> Result<f32> {
            let mask = StepMask::new(mode, t, h / hkv, &dev)?;
            let a = attend(&q, &kt, &v, &[], &mask, 0.5)?;
            let b = attend(&q, &kt, &v2, &[], &mask, 0.5)?;
            Ok((a.narrow(1, 0, 1)? - b.narrow(1, 0, 1)?)?.abs()?.max_all()?.to_scalar::<f32>()?)
        };
        assert_eq!(diff(AttnMode::Causal)?, 0.0, "인과 모드의 첫 토큰은 뒤 토큰을 보지 않습니다");
        assert!(diff(AttnMode::Block)? > 1e-4, "블록 모드의 첫 토큰은 뒤 토큰을 봅니다");
        Ok(())
    }

    #[test]
    fn bonsai_highway_and_trace_match_in_decoder() -> Result<()> {
        use zoro_runtime::bonsai::{write_safetensors_raw, BonsaiSidecar, RawStEntry};
        let m = mini();
        let dir = TempDir::new("gocr-bonsai-hw");
        let gpath = dir.0.join("mini.gguf");
        let (d, ffn, hq, hk) = (m.cfg.hidden, m.cfg.ffn, m.cfg.n_heads * m.cfg.head_dim, m.cfg.n_kv_heads * m.cfg.head_dim);
        let mut t: Vec<(String, Tensor, GgmlDType)> = Vec::new();
        let mut seed = 40u64;
        let mut add = |name: String, shape: Vec<usize>, gain: f32| {
            seed += 1;
            let n: usize = shape.iter().product();
            let v: Vec<f32> = det_normal(n, seed).into_iter().map(|x| x * gain).collect();
            t.push((name, Tensor::from_vec(v, shape, &Device::Cpu).unwrap(), GgmlDType::F32));
        };
        for i in 0..m.cfg.n_layers {
            for n in ["attn_norm", "post_attn_norm", "ffn_norm", "post_ffn_norm"] {
                add(format!("blk.{i}.{n}.weight"), vec![d], 0.5);
            }
            add(format!("blk.{i}.attn_q.weight"), vec![hq, d], 0.2);
            add(format!("blk.{i}.attn_k.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_v.weight"), vec![hk, d], 0.2);
            add(format!("blk.{i}.attn_output.weight"), vec![d, hq], 0.2);
            add(format!("blk.{i}.ffn_gate_up.weight"), vec![2 * ffn, d], 0.2);
            add(format!("blk.{i}.ffn_down.weight"), vec![d, ffn], 0.2);
        }
        add("output_norm.weight".into(), vec![d], 0.5);
        add("output.weight".into(), vec![m.cfg.vocab, d], 0.2);
        write_gguf(&gpath, &[("general.architecture", Value::String("gocr".into()))], &t)?;

        let mut down_b = Vec::with_capacity(4 * d * 2);
        let mut up_b = Vec::with_capacity(d * 4 * 2);
        for v in det_normal(4 * d, 901) {
            down_b.extend_from_slice(&half::bf16::from_f32(v * 0.25).to_bits().to_le_bytes());
        }
        for v in det_normal(d * 4, 902) {
            up_b.extend_from_slice(&half::bf16::from_f32(v * 0.25).to_bits().to_le_bytes());
        }
        let sc_path = dir.0.join("mini-sidecar-bf16.safetensors");
        write_safetensors_raw(
            &sc_path,
            &[
                RawStEntry { name: "blk.0.bonsai_highway.down", dtype: "BF16", shape: vec![4, d], bytes: &down_b },
                RawStEntry { name: "blk.0.bonsai_highway.up", dtype: "BF16", shape: vec![d, 4], bytes: &up_b },
            ],
        )?;
        let spec = ModelSpec::new(ModelId::Gocr, Arc::new(WeightFile::open(&gpath)?))
            .with_sidecar(Arc::new(BonsaiSidecar::open(&sc_path)?));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &Phase::new("언어", [Group::blocks(0..m.cfg.n_layers), Group::Output]))?;
        let dec = Decoder { cfg: &m.cfg, blocks: &h[0], output: &h[1], head: None };
        let x = m.embed(6, 77);
        let pos: Vec<Pos> = (0..6).map(|i| [i as u32; 3]).collect();
        let (fwd_h, _) = dec.forward(&KvCache::new(m.cfg.n_layers), &x, &pos, AttnMode::Causal)?;
        let fwd_norm = dec.normed_hidden(&fwd_h)?;
        let (traced, trace_norm) = dec.forward_trace_boundaries(&KvCache::new(m.cfg.n_layers), &x, &pos, AttnMode::Causal, &[0])?;
        assert!(traced.contains_key(&0));
        let base_norm = m.dec().normed_hidden(&m.dec().forward(&KvCache::new(m.cfg.n_layers), &x, &pos, AttnMode::Causal)?.0)?;
        assert!(rel_err(&fwd_norm, &base_norm)? > 1e-4);
        assert!(rel_err(&trace_norm, &fwd_norm)? < 1e-5);
        Ok(())
    }
}
