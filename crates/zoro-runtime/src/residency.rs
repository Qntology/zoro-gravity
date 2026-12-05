//! 가중치 상주 관리: 모델은 한 번에 하나만, 그 안에서도 지금 단계가 쓰는 묶음만 장치에 올립니다.
//!
//! logis-center 의 단계 전환 방식을 따릅니다 (구조만 참고했고 코드는 가져오지 않았습니다).
//! - 쓰는 타워만 올립니다. 질의 인코딩에 비전 인코더가 필요 없으면 올리지 않습니다.
//! - 다음 모델이나 다음 단계의 가중치를 올리기 **전에** 이전 것을 먼저 내립니다. 동시 상주가 없습니다.
//! - 내린 뒤에는 장치 동기화 → 작업 버퍼 반환 → 메모리 풀 반환(`settle`)으로 VRAM 을 실제로 돌려받고,
//!   전후의 장치 여유 메모리를 [`Transition`] 으로 기록합니다. 함께 내리는 묶음은 정리를 한 번만 합니다.
//! - 변환이 없는 일반 텐서는 CPU 를 거치지 않고 매핑에서 바로 장치로 올립니다.
//! - 파일은 미리 읽어 둘 수 있습니다 ([`ModelSpec::announce`]). 장치에는 올리지 않으므로 동시 상주가 아닙니다.
//!
//! 단위는 [`Group`] (비전 타워, 텍스트 블록 구간, 출력 정규화 …) 입니다. 단계([`Phase`])는 "지금 필요한 묶음의 전체 목록"이고,
//! [`Residency::enter`] 가 거기에 없는 묶음은 내리고 없는 묶음만 올립니다. 모델이 바뀌면 이전 모델을 통째로 내립니다.
//!
//! 쓰는 쪽이 핸들(`Arc<Loaded>`)을 쥔 채로는 묶음을 내릴 수 없습니다. 내렸다고 기록했는데 메모리가 남는 일을 막기 위해서입니다.
//!
//! 예외 하나 (켤 때만, [`Coexist`]): 작은 묶음(SigLIP2 비전 타워, 약 0.8 GB)은 모델이 바뀌어도 장치에 남겨 둘 수 있습니다.
//! 다음 단계를 올리고도 여유분 + 공존 여유가 남을 때만 남기고, 모자라면 다음 단계를 올리기 **전에** 먼저 내립니다.
//! 기본은 꺼짐입니다 (한 번에 한 모델). 실측 이득이 스캔 한 번에 0.3 초 남짓이라서입니다 (`docs/verification.md`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{NvfpWeight, QMatMul};
use candle_core::{DType, Device, Module, Tensor};
use serde_json::json;

use super::accel;
use super::trace;
use super::weights::{TensorMeta, WeightFile};

/// 장치에 올릴 가중치 합계의 상한(MB)을 직접 정하는 환경 변수
pub const BUDGET_ENV: &str = "ZOROGRAVITY_VRAM_BUDGET_MB";
/// 활성값·작업 버퍼용으로 비워 둘 장치 메모리(MB). 상한을 직접 정하지 않을 때만 쓰며 기본 1024
pub const RESERVE_ENV: &str = "ZOROGRAVITY_VRAM_RESERVE_MB";
const DEFAULT_RESERVE_MB: u64 = 1024;
const HISTORY_LIMIT: usize = 512;
/// 묶음을 올리기 전에 장치에 남아 있어야 하는 여유 (MB). 포크의 Vulkan 가중치 할당이 512 MB 를 따로 비워 두기 때문에 그보다 조금 크게 잡습니다.
pub const HEADROOM_ENV: &str = "ZOROGRAVITY_VRAM_HEADROOM_MB";
const DEFAULT_HEADROOM_MB: u64 = 640;
/// siglip2 토큰 임베딩 표. [`Group::Embedding`] 과 같은 이유로 올리지 않고 필요한 행만 파일에서 읽습니다.
pub const TEXT_TOKEN_TABLE: &str = "text_model.embeddings.token_embedding.weight";
/// 🌟 [VOCAB TRIM] 잘라 낸 출력 투영의 행 보기 (`ai::trim`, [`WeightFile::set_row_view`]): 묶인 임베딩 표(zoro `token_embd.weight`)
/// 또는 출력 투영(gocr `output.weight`)에서 남긴 행만. 파일에 따로 저장하지 않습니다.
pub const HEAD_VIEW: &str = "head.view";
/// 호스트에 남은 가중치가 있어도 계속 진행하도록 허용하는 환경 변수 (`1`). 수치가 실행마다 달라질 수 있어 진단용으로만 씁니다.
pub const ALLOW_HOST_ENV: &str = "ZOROGRAVITY_ALLOW_HOST_WEIGHTS";
/// 모델이 바뀌어도 남겨 둘 묶음 (`siglip2` = SigLIP2 비전 타워). 없거나 `off` 면 한 번에 한 모델입니다.
pub const COEXIST_ENV: &str = "ZOROGRAVITY_COEXIST";
/// 남겨 둔 묶음과 다음 단계를 함께 올린 뒤에도 여유분 위로 더 남아 있어야 하는 장치 메모리 (MB)
pub const COEXIST_MARGIN_ENV: &str = "ZOROGRAVITY_COEXIST_MARGIN_MB";
const DEFAULT_COEXIST_MARGIN_MB: u64 = 512;

fn env_mb(key: &str) -> Option<u64> {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

/// 가중치와 KV 캐시를 잡은 뒤에도 장치에 남겨 둘 여유
pub fn headroom_bytes() -> u64 {
    env_mb("VRAM_HEADROOM_MB").unwrap_or(DEFAULT_HEADROOM_MB) << 20
}

/// 장치별 KV/작업 버퍼 여유. CUDA 는 Vulkan 처럼 512 MB 고정 예약이 없어 기본 256 MB 로 두어
/// 4 GB VRAM 에서 원본(F32) KV 상주 여유를 확보합니다 (`BLUEPRINT_VRAM_HEADROOM_MB` 지정 시 우선).
pub fn headroom_bytes_for(device: &Device) -> u64 {
    if let Some(mb) = env_mb("VRAM_HEADROOM_MB") {
        return mb << 20;
    }
    if device.is_cuda() {
        256 << 20
    } else {
        DEFAULT_HEADROOM_MB << 20
    }
}

fn allow_host_weights() -> bool {
    crate::env::var("ALLOW_HOST_WEIGHTS").map(|v| v == "1").unwrap_or(false)
}

/// 한 번에 하나만 올라올 수 있는 모델
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ModelId {
    Zoro,
    Gocr,
    Siglip2,
}

impl ModelId {
    pub fn name(self) -> &'static str {
        match self {
            Self::Zoro => "zoro",
            Self::Gocr => "GravityOCR-KO",
            Self::Siglip2 => "siglip2",
        }
    }

    pub fn from_architecture(arch: &str) -> Result<Self> {
        match arch {
            "zoro" => Ok(Self::Zoro),
            "GravityOCR" | "GravityOCR-KO" | "gocr" => Ok(Self::Gocr),
            "siglip2" => Ok(Self::Siglip2),
            other => bail!("알 수 없는 모델 구조: {other}"),
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// 함께 올리고 함께 내리는 가중치 묶음
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    /// 토큰 임베딩 표 전체 (`token_embd.weight`). 몇 행만 필요하면 올리지 말고 [`WeightFile::gather_rows`] 를 쓰세요.
    Embedding,
    /// 텍스트 블록 `[start, end)` (`blk.N.*`)
    Blocks { start: u32, end: u32 },
    /// 출력 정규화와, 있으면 출력 투영 (`output_norm.weight`, `output.weight`). 출력 투영의 행 보기([`HEAD_VIEW`])가 있으면
    /// `output.weight` 대신 그 행만입니다.
    Output,
    /// 비전 타워 (`model.visual.*`, `vision_model.*`). 이미지를 읽을 때만 필요합니다.
    Vision,
    /// 묶인 임베딩 표에서 남긴 행만의 출력 투영 ([`HEAD_VIEW`], `ai::trim`). 출력 투영을 따로 두지 않은 모델(zoro)의 글쓰기에만 필요합니다.
    Head,
    /// siglip2 텍스트 타워 (`text_model.*`, 토큰 임베딩 표 제외). 앵커 문구를 새로 인코딩할 때만 필요합니다.
    Text,
}

impl Group {
    pub fn blocks(range: Range<usize>) -> Self {
        Self::Blocks { start: range.start as u32, end: range.end as u32 }
    }

    /// 이 묶음에 속하는 텐서 이름 (정렬됨)
    pub fn tensor_names(&self, file: &WeightFile) -> Vec<String> {
        match *self {
            Self::Embedding => ["token_embd.weight"].iter().filter(|n| file.has(n)).map(|n| n.to_string()).collect(),
            Self::Output => {
                // Zoro ties token_embd/lm_head via Group::Head or Group::Embedding even if output.weight is also present.
                let is_zoro = file.meta_str("general.architecture").is_ok_and(|a| a == "zoro");
                let projection = if file.has(HEAD_VIEW) { HEAD_VIEW } else { "output.weight" };
                let mut names = vec!["output_norm.weight".to_string()];
                if file.has("output.weight") && !is_zoro {
                    names.push(projection.to_string());
                }
                names.retain(|n| file.has(n));
                names
            }
            Self::Head => {
                let is_zoro = file.meta_str("general.architecture").is_ok_and(|a| a == "zoro");
                if file.has(HEAD_VIEW) && (is_zoro || !file.has("output.weight")) {
                    vec![HEAD_VIEW.to_string()]
                } else {
                    Vec::new()
                }
            }
            Self::Vision => {
                let mut names = file.names_with_prefix("model.visual.");
                names.extend(file.names_with_prefix("vision_model."));
                names
            }
            Self::Text => {
                let mut names = file.names_with_prefix("text_model.");
                names.retain(|n| n != TEXT_TOKEN_TABLE);
                names
            }
            Self::Blocks { start, end } => (start..end).flat_map(|i| file.names_with_prefix(&format!("blk.{i}."))).collect(),
        }
    }
}

impl fmt::Display for Group {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Embedding => f.write_str("임베딩"),
            Self::Output => f.write_str("출력"),
            Self::Vision => f.write_str("비전"),
            Self::Head => f.write_str("출력 투영"),
            Self::Text => f.write_str("텍스트 타워"),
            Self::Blocks { start, end } => write!(f, "블록 {start}..{end}"),
        }
    }
}

/// 올린 텐서 하나
pub enum Weight {
    /// 양자화 선형 가중치 (y = x Wᵀ)
    Quant(QMatMul),
    /// Ternary Bonsai `Q2_0_G128` + Hadamard + 선택적 pre-rotation `BF16` / `NVFP8` 구제 사이드카
    Bonsai(super::bonsai::BonsaiWeight),
    /// Planar NVFP4 / NVFP8 선형 가중치 (`candle_core::quantized::NvfpWeight`)
    Nvfp(NvfpWeight),
    /// 일반 텐서 (정규화·컨볼루션·양자화하지 않은 선형 가중치 …)
    Dense(Tensor),
}

/// 올라온 묶음. 쓰는 동안 `Arc` 핸들을 쥐고, 다 쓰면 놓아야 내릴 수 있습니다.
pub struct Loaded {
    group: Group,
    device_bytes: u64,
    file_bytes: u64,
    weights: HashMap<String, Weight>,
    lora: HashMap<String, (Tensor, Tensor, f32)>,
}

impl Loaded {
    pub fn group(&self) -> Group {
        self.group
    }

    /// 장치에서 차지하는 바이트 수 (일반 텐서는 장치 dtype 기준)
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// 파일에서 차지하던 바이트 수
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn len(&self) -> usize {
        self.weights.len()
    }

    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.weights.keys().map(String::as_str)
    }

    pub fn has(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&Weight> {
        self.weights.get(name).ok_or_else(|| anyhow!("{} 묶음에 {name} 텐서가 올라와 있지 않습니다", self.group))
    }

    /// 일반 텐서
    pub fn dense(&self, name: &str) -> Result<&Tensor> {
        match self.get(name)? {
            Weight::Dense(t) => Ok(t),
            Weight::Quant(_) | Weight::Bonsai(_) | Weight::Nvfp(_) => {
                bail!("{name} 은 양자화 가중치라 일반 텐서로 쓸 수 없습니다")
            }
        }
    }

    /// `y = x Wᵀ`. 양자화 가중치와 일반 2차원 가중치 모두 받습니다. 일반 가중치가 BF16 이면(ROCm) 행렬곱만 그 dtype 으로 합니다.
    pub fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        if imatrix::on() {
            imatrix::record(name, x)?;
        }
        if calib_inputs::on() {
            calib_inputs::record(name, x)?;
        }
        if hessian::on() {
            hessian::record(name, x)?;
        }
        let y = match self.get(name)? {
            // CUDA · Metal 의 기본 곱은 활성값 정밀도를 낮추거나 호스트로 풀 수 있습니다.
            // candle@881b3c8 의 Metal 네이티브 Q8 `forward_exact` 와 CUDA 정확한 곱을 함께 씁니다.
            Weight::Quant(m) if x.device().is_cuda() || x.device().is_metal() => m.forward_exact(x)?,
            Weight::Quant(m) => m.forward(x)?,
            Weight::Bonsai(bw) => bw.forward(x)?,
            Weight::Nvfp(nw) => nw.forward(x)?,
            Weight::Dense(w) if w.rank() == 2 => dense_linear(x, w)?,
            Weight::Dense(w) => bail!("{name}: 선형 가중치가 아닙니다 (모양 {:?})", w.dims()),
        };
        if let Some((a, b, scale)) = self.lora.get(name) {
            let h = dense_linear(x, a)?;
            let mut delta = dense_linear(&h, b)?;
            if (*scale - 1.0).abs() > 1e-7 {
                delta = (delta * (*scale as f64))?;
            }
            if delta.dtype() != y.dtype() {
                delta = delta.to_dtype(y.dtype())?;
            }
            return Ok((y + delta)?);
        }
        Ok(y)
    }

    /// 단일 라운딩 융합 W8A16 SwiGLU (`silu(x @ gateᵀ) * (x @ upᵀ)`).
    /// CUDA/ROCm 디코드(`M <= 8`)에서 `Q8_0`/`Q4_0`/`Q4K`/`Q5K`/`Q6K`, `NVFP4`/`NVFP8`, 또는
    /// `Bonsai` 가중치 쌍이면 `x` 를 1회만 읽고 커널 1회로 계산합니다. 그 외는 기존 경로로 폴백합니다.
    pub fn fused_gate_up_silu(&self, gate_name: &str, up_name: &str, x: &Tensor) -> Result<Tensor> {
        if !self.lora.contains_key(gate_name)
            && !self.lora.contains_key(up_name)
            && !imatrix::on()
            && !calib_inputs::on()
            && !hessian::on()
            && (x.device().is_cuda() || x.device().is_rocm())
            && matches!(x.dtype(), DType::F16 | DType::BF16 | DType::F32)
        {
            let k = *x.dims().last().unwrap_or(&0);
            let m = if k > 0 { x.elem_count() / k } else { 0 };
            if m > 0 && m <= 8 {
                match (self.get(gate_name)?, self.get(up_name)?) {
                    (Weight::Quant(g), Weight::Quant(u)) => {
                        if let (
                            candle_core::quantized::QMatMul::QTensor(gt),
                            candle_core::quantized::QMatMul::QTensor(ut),
                        ) = (g, u)
                        {
                            use candle_core::quantized::GgmlDType;
                            let supported = matches!(
                                gt.dtype(),
                                GgmlDType::Q8_0 | GgmlDType::Q4_0 | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
                            );
                            if supported
                                && gt.dtype() == ut.dtype()
                                && gt.device().same_device(x.device())
                                && ut.device().same_device(x.device())
                            {
                                return Ok(gt.fused_gate_up_silu(ut, x)?);
                            }
                        }
                    }
                    (Weight::Nvfp(g), Weight::Nvfp(u)) => {
                        return Ok(g.fused_gate_up_silu(u, x)?);
                    }
                    (Weight::Bonsai(g), Weight::Bonsai(u)) => {
                        return crate::bonsai::BonsaiWeight::forward_pair_silu(g, u, x);
                    }
                    _ => {}
                }
            }
        }
        let gate = self.linear(gate_name, x)?;
        let up = self.linear(up_name, x)?;
        crate::attention::silu_mul(&gate, &up)
    }
}

/// 중요도 행렬 모으기: 선형 층마다 입력의 열별 제곱 평균 (llama.cpp `imatrix` 와 같은 뜻). 켰을 때만 [`Loaded::linear`] 가 모읍니다.
/// K 형식으로 다시 양자화할 때 열마다의 가중으로 씁니다 (`ai::pyramid`). 측정 · 파일 만들기 전용이고 앱은 켜지 않습니다.
pub mod imatrix {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor, D};

    static ON: AtomicBool = AtomicBool::new(false);
    static SUMS: Mutex<Option<HashMap<String, (Vec<f64>, u64)>>> = Mutex::new(None);

    pub fn on() -> bool {
        ON.load(Ordering::Relaxed)
    }

    /// 모으기 시작 (이전 값은 버림)
    pub fn start() {
        *SUMS.lock().unwrap_or_else(|p| p.into_inner()) = Some(HashMap::new());
        ON.store(true, Ordering::Relaxed);
    }

    /// 모으기를 멈추고 텐서마다 (열별 제곱 평균, 본 행 수)를 돌려줍니다.
    pub fn stop() -> HashMap<String, (Vec<f32>, u64)> {
        ON.store(false, Ordering::Relaxed);
        let taken = SUMS.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or_default();
        taken.into_iter().map(|(k, (s, n))| (k, (s.iter().map(|v| (v / n.max(1) as f64) as f32).collect(), n))).collect()
    }

    pub(super) fn record(name: &str, x: &Tensor) -> Result<()> {
        let cols = x.dim(D::Minus1)?;
        let rows = x.elem_count() / cols.max(1);
        let s = x.reshape((rows, cols))?.to_dtype(DType::F32)?.sqr()?.sum(0)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        let mut g = SUMS.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(map) = g.as_mut() {
            let e = map.entry(name.to_string()).or_insert_with(|| (vec![0.0; cols], 0));
            if e.0.len() == cols {
                e.0.iter_mut().zip(&s).for_each(|(a, b)| *a += *b as f64);
                e.1 += rows as u64;
            }
        }
        Ok(())
    }
}

/// 블록 대각 입력 헤시안 `H_b = X_b^T X_b` (`B <= 256`) 수집기 (GPTQ 열 오차 보상 양자화용).
pub mod hessian {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use anyhow::Result;
    use candle_core::{DType, Device, Tensor, D};

    static ON: AtomicBool = AtomicBool::new(false);
    static ACC: Mutex<Option<HashMap<String, (usize, Vec<f32>)>>> = Mutex::new(None);

    pub fn on() -> bool {
        ON.load(Ordering::Relaxed)
    }

    pub fn start() {
        *ACC.lock().unwrap_or_else(|p| p.into_inner()) = Some(HashMap::new());
        ON.store(true, Ordering::Relaxed);
    }

    pub fn stop() -> HashMap<String, (usize, Vec<f32>)> {
        ON.store(false, Ordering::Relaxed);
        ACC.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or_default()
    }

    fn pick_block_dim(cols: usize) -> Option<usize> {
        [256usize, 128, 64, 32, 16]
            .into_iter()
            .find(|&b| cols > 0 && cols.is_multiple_of(b))
    }

    pub(super) fn record(name: &str, x: &Tensor) -> Result<()> {
        let cols = x.dim(D::Minus1)?;
        let Some(bdim) = pick_block_dim(cols) else {
            return Ok(());
        };
        let rows = x.elem_count() / cols.max(1);
        if rows == 0 {
            return Ok(());
        }
        let nb = cols / bdim;
        // [rows, nb, bdim] -> [nb, rows, bdim]; batched H_b = [nb, bdim, bdim] on target device
        let xb = x
            .reshape((rows, nb, bdim))?
            .to_dtype(DType::F32)?
            .transpose(0, 1)?
            .contiguous()?;
        let hb = xb.transpose(1, 2)?.contiguous()?.matmul(&xb)?;
        let vals = hb.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let mut g = ACC.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(map) = g.as_mut() {
            let entry = map
                .entry(name.to_string())
                .or_insert_with(|| (bdim, vec![0.0f32; nb * bdim * bdim]));
            if entry.0 == bdim && entry.1.len() == vals.len() {
                for (dst, &src) in entry.1.iter_mut().zip(&vals) {
                    if src.is_finite() {
                        *dst += src;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Stage 1 보정용 선형 계층 입력 활성 `[rows, cols]` (`F16` 비트) 수집 스위치.
/// 활성화된 동안 [`Loaded::linear`] 가 텐서별 최대 `max_rows` 개 행을 저수지 표집으로 보관한다.
pub mod calib_inputs {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    use candle_core::{DType, Result, Tensor};

    static ON: AtomicBool = AtomicBool::new(false);

    struct State {
        filters: Vec<String>,
        max_rows: usize,
        rng: u64,
        /// `name -> (cols, total_seen, f16_bits)`
        data: HashMap<String, (usize, usize, Vec<u16>)>,
    }

    static STORE: OnceLock<Mutex<Option<State>>> = OnceLock::new();

    fn store() -> &'static Mutex<Option<State>> {
        STORE.get_or_init(|| Mutex::new(None))
    }

    #[inline]
    pub fn on() -> bool {
        ON.load(Ordering::Relaxed)
    }

    /// 입력 수집 시작. `filters` 가 비어 있으면 모든 선형 계층을 기록하고,
    /// 비어 있지 않으면 이름이 부분 문자열 중 하나와 일치할 때만 기록한다.
    pub fn start(filters: &[&str], max_rows: usize) {
        let mut g = store().lock().expect("calib_inputs lock");
        *g = Some(State {
            filters: filters.iter().map(|s| (*s).to_string()).collect(),
            max_rows: max_rows.max(1),
            rng: 0x9E37_79B9_7F4A_7C15,
            data: HashMap::new(),
        });
        ON.store(true, Ordering::SeqCst);
    }

    /// 수집 종료 및 `name -> (rows, cols, f16_bits)` 반환.
    pub fn stop() -> HashMap<String, (usize, usize, Vec<u16>)> {
        ON.store(false, Ordering::SeqCst);
        let mut g = store().lock().expect("calib_inputs lock");
        let Some(state) = g.take() else {
            return HashMap::new();
        };
        state
            .data
            .into_iter()
            .filter_map(|(k, (cols, _seen, bits))| {
                (cols > 0 && bits.len() >= cols).then_some((k, (bits.len() / cols, cols, bits)))
            })
            .collect()
    }

    pub(crate) fn record(name: &str, x: &Tensor) -> Result<()> {
        let dims = x.dims();
        if dims.len() < 2 {
            return Ok(());
        }
        let cols = dims[dims.len() - 1];
        let rows: usize = dims[..dims.len() - 1].iter().product();
        if cols == 0 || rows == 0 {
            return Ok(());
        }
        {
            let g = store().lock().expect("calib_inputs lock");
            let Some(st) = g.as_ref() else {
                return Ok(());
            };
            if !st.filters.is_empty() && !st.filters.iter().any(|f| name.contains(f.as_str())) {
                return Ok(());
            }
        }

        let flat = x.reshape((rows, cols))?;
        let sampled = if rows > 32 {
            let idx: Vec<u32> = (0..32).map(|i| ((i * rows) / 32) as u32).collect();
            let idx_t = Tensor::new(idx.as_slice(), x.device())?;
            flat.index_select(&idx_t, 0)?
        } else {
            flat
        };
        let host = sampled.to_dtype(DType::F32)?.to_vec2::<f32>()?;

        let mut g = store().lock().expect("calib_inputs lock");
        let Some(st) = g.as_mut() else {
            return Ok(());
        };
        let cap = st.max_rows;
        let mut rng = st.rng;
        let entry = st.data.entry(name.to_string()).or_insert_with(|| (cols, 0, Vec::new()));
        if entry.0 != cols {
            return Ok(());
        }
        for row in host {
            if row.len() != cols || !row.iter().all(|v| v.is_finite()) {
                continue;
            }
            let seen = entry.1;
            entry.1 += 1;
            let dst_row = if entry.2.len() < cap * cols {
                let idx = entry.2.len() / cols;
                entry.2.resize((idx + 1) * cols, 0);
                Some(idx)
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = (rng as usize) % (seen + 1);
                (j < cap).then_some(j)
            };
            if let Some(r) = dst_row {
                let dst = &mut entry.2[r * cols..(r + 1) * cols];
                for (d, &v) in dst.iter_mut().zip(&row) {
                    *d = candle_core::quantized::bonsai::f32_to_f16_bits(v.clamp(-65504.0, 65504.0));
                }
            }
        }
        st.rng = rng;
        Ok(())
    }
}

/// `y = x Wᵀ` (일반 가중치). `x` 는 `[…, 열]` 이고, 행렬곱만 가중치의 dtype 으로 합니다.
pub fn dense_linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let mut dims = x.dims().to_vec();
    let last = dims.last_mut().ok_or_else(|| anyhow!("스칼라에는 선형 변환을 할 수 없습니다"))?;
    let cols = *last;
    let rows_w = w.dim(0)?;
    *last = rows_w;
    let flat = x.reshape(((), cols))?;
    let orig_rows = flat.dim(0)?;
    // Vulkan `dense_gemm_nt_v4` (64×64 타일) 커널은 9 <= M < 96 범위에서 출력이 손상되므로
    // `dense_gemm_nt_v4_128` (128×128 타일, M >= 96 · 4배수 정렬) 경로가 돌도록 96행으로 0-패딩 후 잘라 냅니다.
    let padded = if x.device().is_vulkan()
        && orig_rows > 8
        && orig_rows < 96
        && rows_w >= 96
        && rows_w.is_multiple_of(4)
        && cols.is_multiple_of(4)
    {
        let pad = Tensor::zeros((96 - orig_rows, cols), flat.dtype(), x.device())?;
        Some(Tensor::cat(&[&flat, &pad], 0)?)
    } else {
        None
    };
    let lhs = padded.as_ref().unwrap_or(&flat);
    static VULKAN_MIXED_MATMUL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let y = if x.device().is_vulkan()
        && lhs.dtype() == candle_core::DType::F32
        && matches!(w.dtype(), candle_core::DType::BF16 | candle_core::DType::F16)
    {
        if VULKAN_MIXED_MATMUL.load(std::sync::atomic::Ordering::Relaxed) {
            match lhs.matmul(&w.t()?) {
                Ok(out) => out,
                Err(_) => {
                    VULKAN_MIXED_MATMUL.store(false, std::sync::atomic::Ordering::Relaxed);
                    lhs.matmul(&w.to_dtype(candle_core::DType::F32)?.t()?)?
                }
            }
        } else {
            lhs.matmul(&w.to_dtype(candle_core::DType::F32)?.t()?)?
        }
    } else {
        lhs.to_dtype(w.dtype())?.matmul(&w.t()?)?.to_dtype(x.dtype())?
    };
    let y = if padded.is_some() { y.narrow(0, 0, orig_rows)? } else { y };
    Ok(y.reshape(dims)?)
}

/// 일반 텐서를 올릴 때 한 번 적용하는 변환 (예: 정규화 가중치에 1 을 더함). 이름과 텐서를 받습니다.
pub type PrepareFn = fn(&str, Tensor) -> candle_core::Result<Tensor>;

/// 올릴 때의 변환과 그 대상. 대상이 아닌 텐서는 CPU 를 거치지 않고 바로 장치로 올립니다.
#[derive(Clone, Copy)]
pub struct Prepare {
    pub touches: fn(&str) -> bool,
    pub apply: PrepareFn,
}

/// 올릴 때 양자화할 형식 (텐서 목차 → 형식, `None` 이면 저장된 그대로). 정밀도 배분을 파일을 새로 쓰지 않고 재 볼 때 씁니다
/// (`ai::pyramid`, `examples/quant_screen`). 파일로 만든 피라미드 GGUF 와 같은 함수(`pyramid::quantize_tensor`)로, 원본 BF16
/// ([`ModelSpec::with_original`]) 또는 원본 그대로 저장된 BF16 값에서 한 번 양자화합니다. 저장된 Q8_0 을 다시 양자화하지 않습니다.
pub type Requant = Arc<dyn Fn(&TensorMeta) -> Option<candle_core::quantized::GgmlDType> + Send + Sync>;

/// 어느 모델의 어느 파일을 쓰는지. 같은 모델이라도 파일이 다르면 다른 상주로 칩니다.
#[derive(Clone)]
pub struct ModelSpec {
    pub id: ModelId,
    pub file: Arc<WeightFile>,
    /// 비전 타워를 따로 둔 파일 (`mmproj-*.gguf`). 없으면 비전 타워도 `file` 에 있습니다.
    pub mmproj: Option<Arc<WeightFile>>,
    /// Ternary Bonsai `Q2_0_G128` + `BF16` 구제 · 경계 하이웨이 보조 파일 (`*-sidecar-bf16.safetensors`).
    pub sidecar: Option<Arc<super::bonsai::BonsaiSidecar>>,
    pub prepare: Option<Prepare>,
    /// 올릴 때 다시 양자화하는 배분과 그 이름. 이름이 다르면 같은 파일이어도 다른 상주로 칩니다.
    pub requant: Option<(String, Requant)>,
    /// 양자화할 때 쓰는 중요도 행렬 (텐서 이름 → 열마다 가중, [`imatrix`])
    pub imatrix: Option<Arc<super::pyramid::Imatrix>>,
    /// 양자화 재료인 원본 BF16 (`ai::original`). 없으면 원본 그대로 저장된(BF16 · F16 · F32) 텐서만 양자화할 수 있습니다.
    pub original: Option<Arc<super::original::Original>>,
    /// 런타임 LoRA 어댑터 오버레이 (`*.lora_a`, `*.lora_b`)
    pub lora: Option<Arc<super::lora::LoraOverlay>>,
}

impl ModelSpec {
    pub fn new(id: ModelId, file: Arc<WeightFile>) -> Self {
        Self { id, file, mmproj: None, sidecar: None, prepare: None, requant: None, imatrix: None, original: None, lora: None }
    }

    /// 런타임 LoRA 어댑터를 붙입니다.
    pub fn with_lora(mut self, lora: Arc<super::lora::LoraOverlay>) -> Self {
        self.lora = Some(lora);
        self
    }

    /// LoRA 어댑터 파일 경로 (상주 동일성 구분용)
    pub fn lora_path(&self) -> Option<&std::path::Path> {
        self.lora.as_ref().map(|l| l.path())
    }

    /// Ternary Bonsai · BF16 사이드카 파일을 붙입니다 (`active.json` 의 `pyramid.sidecar`).
    pub fn with_sidecar(mut self, sidecar: Arc<super::bonsai::BonsaiSidecar>) -> Self {
        self.sidecar = Some(sidecar);
        self
    }

    /// 사이드카 파일 경로 (상주 동일성 구분용)
    pub fn sidecar_path(&self) -> Option<&std::path::Path> {
        self.sidecar.as_ref().map(|s| s.path())
    }

    /// 논리적 텐서 모양: 사이드카에 Bonsai 로 저장된 텐서는 원래 `[N, K]` 모양을, 아니면 GGUF 목차를 돌려줍니다.
    pub fn tensor_dims(&self, name: &str) -> Result<Vec<usize>> {
        if let Some(dims) = self.sidecar.as_ref().and_then(|s| s.logical_dims(name)) {
            return Ok(dims);
        }
        Ok(self.file.info(name)?.dims)
    }

    /// 양자화할 때 이 중요도 행렬로 K 형식의 블록 오차를 가중합니다.
    pub fn with_imatrix(mut self, imatrix: Arc<super::pyramid::Imatrix>) -> Self {
        self.imatrix = Some(imatrix);
        self
    }

    /// 올릴 때 양자화하는 텐서의 재료를 이 원본 BF16 에서 읽습니다.
    pub fn with_original(mut self, original: Arc<super::original::Original>) -> Self {
        self.original = Some(original);
        self
    }

    pub fn with_prepare(mut self, prepare: Prepare) -> Self {
        self.prepare = Some(prepare);
        self
    }

    pub fn with_mmproj(mut self, mmproj: Arc<WeightFile>) -> Self {
        self.mmproj = Some(mmproj);
        self
    }

    /// 올릴 때 `requant` 이 정한 형식으로 다시 양자화합니다 (진단 · 배분 측정용).
    pub fn with_requant(mut self, label: impl Into<String>, requant: Requant) -> Self {
        self.requant = Some((label.into(), requant));
        self
    }

    /// 상주를 가르는 이름: 다시 양자화하는 배분의 이름 (없으면 빈 글)
    pub fn variant(&self) -> &str {
        self.requant.as_ref().map_or("", |(label, _)| label.as_str())
    }

    /// 이 텐서를 장치에 둘 목차 (다시 양자화하면 그 형식과 크기로). 2차원보다 큰 텐서(합성곱)는 [첫 차원, 나머지] 로 펴서 양자화합니다
    /// (`ai::pyramid` 의 파일과 같은 모양). 열이 블록 크기의 배수가 아니면 다시 양자화하지 않습니다.
    fn effective(&self, meta: TensorMeta) -> TensorMeta {
        let cols: usize = meta.dims.iter().skip(1).product();
        let target = self.requant.as_ref().and_then(|(_, f)| f(&meta)).filter(|d| *d != meta.dtype && meta.dims.len() >= 2 && cols.is_multiple_of(d.block_size()));
        match target {
            Some(dtype) => TensorMeta { bytes: (meta.elems() / dtype.block_size() * dtype.type_size()) as u64, dtype, dims: vec![meta.dims[0], cols], ..meta },
            None => meta,
        }
    }

    /// 이 묶음의 텐서가 있는 파일
    pub fn file_of(&self, group: Group) -> &Arc<WeightFile> {
        match (&self.mmproj, group) {
            (Some(mmproj), Group::Vision) => mmproj,
            _ => &self.file,
        }
    }

    /// 곧 쓸 단계를 알립니다. 파일을 배경에서 미리 읽을 뿐 장치에는 아무것도 올리지 않습니다.
    pub fn announce(&self, phase: &Phase) {
        for group in &phase.groups {
            let file = self.file_of(*group);
            file.warm(group.tensor_names(file));
        }
    }
}

/// 한 단계에 필요한 묶음의 전체 목록
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phase {
    pub name: String,
    pub groups: Vec<Group>,
}

impl Phase {
    pub fn new(name: impl Into<String>, groups: impl IntoIterator<Item = Group>) -> Self {
        Self { name: name.into(), groups: groups.into_iter().collect() }
    }

    fn validate(&self) -> Result<()> {
        if self.groups.is_empty() {
            bail!("단계 {} 에 묶음이 없습니다", self.name);
        }
        for (i, a) in self.groups.iter().enumerate() {
            for b in &self.groups[i + 1..] {
                let overlap = match (a, b) {
                    (Group::Blocks { start: s1, end: e1 }, Group::Blocks { start: s2, end: e2 }) => s1 < e2 && s2 < e1,
                    _ => a == b,
                };
                if overlap {
                    bail!("단계 {} 의 묶음 {a} 와 {b} 가 겹칩니다", self.name);
                }
            }
        }
        Ok(())
    }
}

/// 장치에 올려 둘 가중치 합계의 상한
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    max_bytes: Option<u64>,
}

impl Budget {
    pub const fn unlimited() -> Self {
        Self { max_bytes: None }
    }

    pub const fn bytes(max: u64) -> Self {
        Self { max_bytes: Some(max) }
    }

    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    pub fn allows(&self, resident: u64, extra: u64) -> bool {
        self.max_bytes.is_none_or(|m| resident.saturating_add(extra) <= m)
    }

    /// `BLUEPRINT_VRAM_BUDGET_MB` 가 있으면 그 값. 없으면 GPU 는 지금 여유 메모리에서 `BLUEPRINT_VRAM_RESERVE_MB`(기본 1024)를 뺀 값,
    /// CPU 는 제한 없음. 모델이 아무것도 올라오지 않은 시점에 부르는 것을 전제로 합니다.
    pub fn auto(device: &Device) -> Self {
        if let Some(mb) = env_mb("VRAM_BUDGET_MB") {
            return Self::bytes(mb << 20);
        }
        if device.is_cpu() {
            return Self::unlimited();
        }
        let reserve = env_mb("VRAM_RESERVE_MB").unwrap_or(DEFAULT_RESERVE_MB) << 20;
        match device.effective_free_memory() {
            Ok(Some(free)) => Self::bytes((free as u64).saturating_sub(reserve)),
            _ => Self::unlimited(),
        }
    }
}

/// 상한을 넘겨서 올릴 수 없을 때의 오류. 호출자가 구간을 줄여 다시 시도할 수 있게 형식을 갖춥니다.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{group} 묶음 {need_mb} MB 를 올리면 가중치 예산 {max_mb} MB 를 넘습니다 (지금 {resident_mb} MB 상주)", need_mb = .need >> 20, max_mb = .max >> 20, resident_mb = .resident >> 20)]
pub struct OverBudget {
    pub group: Group,
    pub need: u64,
    pub resident: u64,
    pub max: u64,
}

/// 장치 여유 메모리가 모자라 묶음을 올릴 수 없을 때의 오류.
/// 모자란 채로 올리면 포크가 일부 가중치를 조용히 호스트 메모리에 두어서, 그 층만 CPU 경로로 계산되고 수치가 실행마다 달라집니다.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{group} 묶음은 장치 메모리 {need_mb} MB 가 필요한데 여유가 {free_mb} MB 뿐입니다 (여유분 {headroom_mb} MB 포함). 같은 GPU 를 쓰는 다른 프로그램을 닫거나 BLUEPRINT_ZORO_STREAM_BLOCKS 로 구간을 줄이세요", need_mb = .need >> 20, free_mb = .free >> 20, headroom_mb = .headroom >> 20)]
pub struct DeviceMemoryShort {
    pub group: Group,
    pub need: u64,
    pub free: u64,
    pub headroom: u64,
}

/// 올린 뒤 줄어든 장치 여유가 예상보다 크게 적을 때의 오류 (일부 가중치가 장치에 올라가지 않았다는 뜻)
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{group} 묶음에서 장치에 올라가야 할 {expected_mb} MB 중 {observed_mb} MB 만 올라갔습니다. 일부 가중치가 호스트에 남아 수치가 달라질 수 있어 올리기를 취소했습니다 (진단용으로 BLUEPRINT_ALLOW_HOST_WEIGHTS=1 로 허용할 수 있습니다)", expected_mb = .expected >> 20, observed_mb = .observed >> 20)]
pub struct WeightsLeftOnHost {
    pub group: Group,
    pub expected: u64,
    pub observed: u64,
}

/// 올리기 전 검사: 여유(`free`)가 필요량 + 여유분을 담는가. `free` 를 모르면(CPU 등) 통과.
pub fn check_headroom(group: Group, need: u64, free: Option<u64>, headroom: u64) -> std::result::Result<(), DeviceMemoryShort> {
    match free {
        Some(f) if need > 0 && f < need.saturating_add(headroom) => Err(DeviceMemoryShort { group, need, free: f, headroom }),
        _ => Ok(()),
    }
}

static SETTLE_HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// [`Residency::settle`] 호출 시 장치 캐시(예: `siglip2::vision` · `gocr::text` 캐시)를 비울 훅을 등록합니다.
pub fn register_settle_hook(hook: fn()) {
    let mut g = SETTLE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let addr = hook as usize;
    if !g.iter().any(|&h| (h as usize) == addr) {
        g.push(hook);
    }
}

/// 올린 뒤 검사: 줄어든 여유(`observed`)가 예상(`expected`)에서 허용 오차 이상 모자라면 true (일부가 장치에 없다는 뜻).
/// 허용 오차는 예상의 10% 와 64 MB 중 큰 값입니다 (다른 프로그램이 동시에 메모리를 돌려주는 정도는 눈감음).
pub fn weights_missing_from_device(expected: u64, observed: u64) -> bool {
    const FLOOR: u64 = 64 << 20;
    if expected < FLOOR {
        return false;
    }
    observed.saturating_add((expected / 10).max(FLOOR)) < expected
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Load,
    Release,
}

/// 올리고 내린 기록. 전후의 장치 여유 메모리로 반환이 실제로 일어났는지 볼 수 있습니다.
#[derive(Debug, Clone)]
pub struct Transition {
    pub action: Action,
    pub model: ModelId,
    pub group: Group,
    pub bytes: u64,
    pub free_before: Option<u64>,
    pub free_after: Option<u64>,
    /// Vulkan 일반 텐서 버퍼의 총량 전 · 후 (다른 장치는 None). 아래 `Residency::tensor_buffer_bytes` 참고
    pub buffers_before: Option<u64>,
    pub buffers_after: Option<u64>,
    pub millis: u64,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub model: Option<ModelId>,
    pub groups: Vec<(Group, u64)>,
    pub resident_bytes: u64,
    pub free_bytes: Option<u64>,
    pub budget_bytes: Option<u64>,
}

struct Current {
    id: ModelId,
    file: Arc<WeightFile>,
    /// [`ModelSpec::variant`]
    variant: String,
    sidecar: Option<std::path::PathBuf>,
    lora: Option<std::path::PathBuf>,
    groups: BTreeMap<Group, Arc<Loaded>>,
}

/// 모델이 바뀌어도 장치에 남겨 둘 수 있는 묶음 목록. 기본은 비어 있습니다 (한 번에 한 모델).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Coexist {
    pins: Vec<(ModelId, Group)>,
    margin: u64,
}

impl Coexist {
    pub fn off() -> Self {
        Self::default()
    }

    /// `model` 의 `group` 을 남겨 둡니다. 여유는 `BLUEPRINT_COEXIST_MARGIN_MB` (기본 512 MB).
    pub fn pin(model: ModelId, group: Group) -> Self {
        Self { pins: vec![(model, group)], margin: env_mb("COEXIST_MARGIN_MB").unwrap_or(DEFAULT_COEXIST_MARGIN_MB) << 20 }
    }

    /// `BLUEPRINT_COEXIST=siglip2` 이면 SigLIP2 비전 타워를 남깁니다. 그 밖의 값은 꺼짐입니다.
    pub fn from_env() -> Self {
        match crate::env::var("COEXIST").ok_or(()).map(|v| v.trim().to_lowercase()) {
            Ok(v) if v == "siglip2" || v == "siglip2:vision" => Self::pin(ModelId::Siglip2, Group::Vision),
            _ => Self::off(),
        }
    }

    pub fn is_off(&self) -> bool {
        self.pins.is_empty()
    }

    fn allows(&self, model: ModelId, group: Group) -> bool {
        self.pins.contains(&(model, group))
    }
}

/// 모델이 바뀐 뒤에도 남겨 둔 묶음
struct Pinned {
    file: Arc<WeightFile>,
    variant: String,
    sidecar: Option<std::path::PathBuf>,
    lora: Option<std::path::PathBuf>,
    loaded: Arc<Loaded>,
}

impl Pinned {
    fn serves(&self, spec: &ModelSpec) -> bool {
        self.file.path() == spec.file.path()
            && self.variant == spec.variant()
            && self.sidecar.as_deref() == spec.sidecar_path()
            && self.lora.as_deref() == spec.lora_path()
    }
}

/// 모델 하나, 단계 하나의 가중치만 장치에 두는 관리자
pub struct Residency {
    device: Device,
    budget: Budget,
    current: Option<Current>,
    coexist: Coexist,
    pinned: BTreeMap<(ModelId, Group), Pinned>,
    /// 남겨 둔 묶음을 다시 올리지 않고 그대로 쓴 횟수
    coexist_hits: u64,
    history: Vec<Transition>,
}

/// 여러 곳(zoro 백본, gocr 엔진)이 한 관리자를 공유합니다. 그래야 "한 번에 한 모델"이 지켜집니다.
pub type SharedResidency = Arc<Mutex<Residency>>;

impl Residency {
    pub fn new(device: Device, budget: Budget) -> Self {
        Self { device, budget, current: None, coexist: Coexist::off(), pinned: BTreeMap::new(), coexist_hits: 0, history: Vec::new() }
    }

    pub fn with_coexist(mut self, coexist: Coexist) -> Self {
        self.coexist = coexist;
        self
    }

    pub fn shared(device: Device, budget: Budget) -> SharedResidency {
        Arc::new(Mutex::new(Self::new(device, budget)))
    }

    pub fn shared_with(device: Device, budget: Budget, coexist: Coexist) -> SharedResidency {
        Arc::new(Mutex::new(Self::new(device, budget).with_coexist(coexist)))
    }

    /// 남겨 둔 묶음 (모델, 묶음)
    pub fn pinned_groups(&self) -> Vec<(ModelId, Group)> {
        self.pinned.keys().copied().collect()
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.pinned.values().map(|p| p.loaded.device_bytes).sum()
    }

    pub fn coexist_hits(&self) -> u64 {
        self.coexist_hits
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }

    pub fn resident_model(&self) -> Option<ModelId> {
        self.current.as_ref().map(|c| c.id)
    }

    pub fn resident_groups(&self) -> Vec<Group> {
        self.current.as_ref().map(|c| c.groups.keys().copied().collect()).unwrap_or_default()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.current.as_ref().map(|c| c.groups.values().map(|l| l.device_bytes).sum()).unwrap_or(0)
    }

    pub fn history(&self) -> &[Transition] {
        &self.history
    }

    /// Vulkan 장치가 쥔 일반 텐서 버퍼의 총량 (재사용 풀 포함). 다른 장치는 None.
    /// Vulkan 에서는 일반 텐서(활성값 · F32 정규화 가중치 · 비전 타워)가 호스트에서 보이는 메모리(RAM)에 잡혀서
    /// `free_bytes` 에 나타나지 않고, 양자화(Q8_0) 가중치만 장치 힙에 올라가 `free_bytes` 로 보입니다.
    pub fn tensor_buffer_bytes(&self) -> Option<u64> {
        match &self.device {
            Device::Vulkan(d) => Some(d.allocated_bytes() as u64),
            _ => None,
        }
    }

    /// 장치의 여유 메모리 (CPU 이거나 조회가 안 되면 None)
    pub fn free_bytes(&self) -> Option<u64> {
        match &self.device {
            // CUDA · ROCm stream-ordered pool idle memory (`reserved - used + cached`) is device VRAM
            // immediately reusable by `load_group`; counting only raw `mem_info()` misses pool reuse
            // and falsely triggers `WeightsLeftOnHost`. Vulkan `pooled_bytes()` tracks host-visible
            // dense buffers, so Vulkan keeps `mem_info()` (DEVICE_LOCAL VRAM).
            Device::Rocm(_) | Device::Cuda(_) => match self.device.effective_free_memory() {
                Ok(Some(free)) => Some(free as u64),
                _ => None,
            },
            _ => match self.device.mem_info() {
                Ok(Some((free, _))) => Some(free as u64),
                _ => None,
            },
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            model: self.resident_model(),
            groups: self
                .current
                .as_ref()
                .map(|c| c.groups.iter().map(|(g, l)| (*g, l.device_bytes)).collect())
                .unwrap_or_default(),
            resident_bytes: self.resident_bytes(),
            free_bytes: self.free_bytes(),
            budget_bytes: self.budget.max_bytes(),
        }
    }

    /// 이 단계가 쓰는 묶음만 올라온 상태로 만들고, 그 핸들을 `phase.groups` 순서대로 돌려줍니다.
    ///
    /// 1. 다른 모델이 올라와 있으면 통째로 내립니다 (동시 상주 금지). [`Coexist`] 를 켰으면 그 묶음만 자리가 될 때 남깁니다.
    /// 2. 이 단계에 없는 묶음을 내립니다.
    /// 3. 아직 없는 묶음을 올립니다. 상한을 넘으면 [`OverBudget`] 오류입니다.
    ///
    /// 남겨 둔 묶음만으로 되는 단계(예: 다른 모델이 올라와 있을 때의 SigLIP2 비전)는 지금 모델을 건드리지 않고 그 핸들을 돌려줍니다.
    pub fn enter(&mut self, spec: &ModelSpec, phase: &Phase) -> Result<Vec<Arc<Loaded>>> {
        phase.validate()?;
        if let Some(handles) = self.pinned_handles(spec, phase) {
            self.coexist_hits += 1;
            trace::record(spec.id.name(), "공존 상주", 0.0, json!({ "groups": phase.groups.iter().map(|g| g.to_string()).collect::<Vec<_>>(), "bytes": handles.iter().map(|h| h.device_bytes).sum::<u64>() }));
            return Ok(handles);
        }
        self.switch_model(spec, phase)?;
        let stale: Vec<Group> = self
            .resident_groups()
            .into_iter()
            .filter(|g| !phase.groups.contains(g))
            .collect();
        self.release_groups(&stale)?;
        for g in &phase.groups {
            if !self.is_resident(*g) {
                self.load_one(spec, *g)?;
            }
        }
        let cur = self.current.as_ref().ok_or_else(|| anyhow!("모델이 올라와 있지 않습니다"))?;
        Ok(phase.groups.iter().map(|g| Arc::clone(&cur.groups[g])).collect())
    }

    /// 묶음 하나를 내립니다. 쓰는 곳이 핸들을 쥐고 있으면 오류입니다.
    pub fn release(&mut self, group: Group) -> Result<()> {
        if !self.is_resident(group) {
            return Ok(());
        }
        self.release_groups(&[group])
    }

    /// 올라온 것을 모두 내리고 장치 메모리를 돌려받습니다 (남겨 둔 묶음 포함).
    pub fn release_all(&mut self) -> Result<()> {
        self.release_current()?;
        self.release_pinned()
    }

    /// 지금 모델의 묶음을 모두 내립니다 (남겨 둔 묶음은 그대로).
    fn release_current(&mut self) -> Result<()> {
        let groups = self.resident_groups();
        if groups.is_empty() {
            // 내릴 것이 없어도 정리합니다. 다른 관리자가 남긴 풀과 버퍼 캐시가 여유 메모리 검사를 흐리지 않게 하기 위해서입니다.
            self.settle();
        }
        self.release_groups(&groups)?;
        self.current = None;
        Ok(())
    }

    fn is_resident(&self, group: Group) -> bool {
        self.current.as_ref().is_some_and(|c| c.groups.contains_key(&group))
    }

    /// 이 단계의 묶음이 모두 남겨 둔 묶음(같은 모델 · 같은 파일)이면 그 핸들
    fn pinned_handles(&self, spec: &ModelSpec, phase: &Phase) -> Option<Vec<Arc<Loaded>>> {
        if self.pinned.is_empty() {
            return None;
        }
        phase
            .groups
            .iter()
            .map(|g| self.pinned.get(&(spec.id, *g)).filter(|p| p.serves(spec)).map(|p| Arc::clone(&p.loaded)))
            .collect()
    }

    fn switch_model(&mut self, spec: &ModelSpec, phase: &Phase) -> Result<()> {
        // 같은 모델의 같은 파일이면 이미 올라온 가중치를 그대로 씁니다 (파일을 다시 열어 만든 `WeightFile` 도 같은 파일로 봅니다).
        // 다시 양자화하는 배분이나 사이드카가 다르면 다른 가중치입니다.
        let same = matches!(
            &self.current,
            Some(c)
                if c.id == spec.id
                    && c.file.path() == spec.file.path()
                    && c.variant == spec.variant()
                    && c.sidecar.as_deref() == spec.sidecar_path()
                    && c.lora.as_deref() == spec.lora_path()
        );
        if same {
            return Ok(());
        }
        // 새 모델의 첫 바이트를 읽기 전에 이전 모델을 모두 내립니다. 공존을 켰으면 그 묶음만 따로 둡니다.
        self.pin_outgoing();
        self.release_current()?;
        // 이 모델의 남겨 둔 묶음은 다시 이 모델의 묶음이 됩니다 (다시 올리지 않음). 파일이 다르면 내립니다.
        let mine: Vec<(ModelId, Group)> = self.pinned.keys().filter(|(m, _)| *m == spec.id).copied().collect();
        let mut groups = BTreeMap::new();
        let mut other_file = false;
        for key in mine {
            if self.pinned[&key].serves(spec) {
                if let Some(p) = self.pinned.remove(&key) {
                    groups.insert(key.1, p.loaded);
                }
            } else {
                other_file = true;
            }
        }
        if other_file {
            self.release_pinned()?;
        }
        self.current = Some(Current {
            id: spec.id,
            file: Arc::clone(&spec.file),
            variant: spec.variant().to_string(),
            sidecar: spec.sidecar_path().map(std::path::Path::to_path_buf),
            lora: spec.lora_path().map(std::path::Path::to_path_buf),
            groups,
        });
        self.make_room(spec, phase)
    }

    /// 지금 모델에서 공존을 허락한 묶음을 내리지 않고 따로 둡니다.
    fn pin_outgoing(&mut self) {
        if self.coexist.is_off() {
            return;
        }
        let Some(cur) = self.current.as_mut() else { return };
        let keep: Vec<Group> = cur.groups.keys().copied().filter(|g| self.coexist.allows(cur.id, *g)).collect();
        for g in keep {
            if let Some(loaded) = cur.groups.remove(&g) {
                trace::record(cur.id.name(), "공존 남김", 0.0, json!({ "group": g.to_string(), "bytes": loaded.device_bytes }));
                self.pinned.insert(
                    (cur.id, g),
                    Pinned {
                        file: Arc::clone(&cur.file),
                        variant: cur.variant.clone(),
                        sidecar: cur.sidecar.clone(),
                        lora: cur.lora.clone(),
                        loaded,
                    },
                );
            }
        }
    }

    /// 남겨 둔 묶음과 함께 이 단계를 올릴 자리(예산 · 장치 여유분 + 공존 여유)가 없으면 남겨 둔 묶음을 먼저 내립니다.
    fn make_room(&mut self, spec: &ModelSpec, phase: &Phase) -> Result<()> {
        if self.pinned.is_empty() {
            return Ok(());
        }
        let (mut need, mut on_device) = (0u64, 0u64);
        for g in phase.groups.iter().filter(|g| !self.is_resident(**g)) {
            need += spec_group_bytes(spec, *g, &self.device)?;
            on_device += spec_heap_bytes(spec, *g, &self.device)?;
        }
        let fits_budget = self.budget.allows(self.resident_bytes() + self.pinned_bytes(), need);
        let fits_device = self.free_bytes().is_none_or(|free| free >= on_device + headroom_bytes() + self.coexist.margin);
        if fits_budget && fits_device {
            Ok(())
        } else {
            self.release_pinned()
        }
    }

    /// 남겨 둔 묶음을 모두 내립니다. 쓰는 곳이 남은 묶음이 하나라도 있으면 아무것도 내리지 않습니다.
    fn release_pinned(&mut self) -> Result<()> {
        if self.pinned.is_empty() {
            return Ok(());
        }
        for ((model, group), p) in &self.pinned {
            let holders = Arc::strong_count(&p.loaded) - 1;
            if holders > 0 {
                bail!("{model} {group} 묶음을 아직 쓰는 곳이 있어 내릴 수 없습니다 (핸들 {holders}개). 핸들을 놓은 뒤에 내리세요");
            }
        }
        let (free_before, buffers_before) = (self.free_bytes(), self.tensor_buffer_bytes());
        let t0 = Instant::now();
        let released: Vec<((ModelId, Group), u64)> = std::mem::take(&mut self.pinned).into_iter().map(|(k, p)| (k, p.loaded.device_bytes)).collect();
        self.settle();
        let (free_after, buffers_after) = (self.free_bytes(), self.tensor_buffer_bytes());
        let millis = t0.elapsed().as_millis() as u64 / released.len().max(1) as u64;
        for ((model, group), bytes) in released {
            self.record(Transition { action: Action::Release, model, group, bytes, free_before, free_after, buffers_before, buffers_after, millis });
        }
        Ok(())
    }

    fn load_one(&mut self, spec: &ModelSpec, group: Group) -> Result<()> {
        let need = spec_group_bytes(spec, group, &self.device)?;
        if !self.pinned.is_empty() && !self.budget.allows(self.resident_bytes() + self.pinned_bytes(), need) {
            // 남겨 둔 묶음 때문에 예산을 넘으면 그것부터 내립니다.
            self.release_pinned()?;
        }
        let resident = self.resident_bytes() + self.pinned_bytes();
        if !self.budget.allows(resident, need) {
            return Err(OverBudget { group, need, resident, max: self.budget.max_bytes().unwrap_or(u64::MAX) }.into());
        }
        // 올리기 전에 장치에 실제로 자리가 있는지 봅니다. 다른 프로세스가 같은 GPU 를 쓰고 있으면 예산을 잡은 때와 여유가 달라졌을 수 있습니다.
        let on_device = spec_heap_bytes(spec, group, &self.device)?;
        // 큰 묶음(>= 64 MiB: `weights_missing_from_device` 측정 대상)일 때만 사전 동기화·풀 반환을 수행하고,
        // 작은 묶음(Output · Head 등)은 여유 메모리가 모자랄 때만 지연 정리해 핫패스 스톨을 줄입니다.
        let needs_measure_drain = on_device >= (64 << 20);
        if !self.device.is_cpu() && needs_measure_drain {
            let _ = self.device.synchronize_all();
            if !self.device.is_metal() {
                let _ = self.device.trim_memory_pool(0);
            }
        }
        let (mut free_before, mut buffers_before) = (self.free_bytes(), self.tensor_buffer_bytes());
        if !self.device.is_cpu()
            && !needs_measure_drain
            && check_headroom(group, on_device, free_before, headroom_bytes()).is_err()
        {
            let _ = self.device.synchronize_all();
            if !self.device.is_metal() {
                let _ = self.device.trim_memory_pool(0);
            }
            (free_before, buffers_before) = (self.free_bytes(), self.tensor_buffer_bytes());
        }
        // 남겨 둔 묶음이 있으면 공존 여유까지 남아야 올립니다. 모자라면 남겨 둔 묶음을 먼저 내립니다 (저사양 GPU 는 예전과 같아짐).
        if !self.pinned.is_empty() && check_headroom(group, on_device, free_before, headroom_bytes() + self.coexist.margin).is_err() {
            self.release_pinned()?;
            (free_before, buffers_before) = (self.free_bytes(), self.tensor_buffer_bytes());
        }
        if !allow_host_weights() {
            check_headroom(group, on_device, free_before, headroom_bytes())?;
        }
        let t0 = Instant::now();
        let loaded = load_group(spec, group, &self.device)?;
        // 큰 묶음 측정이 필요할 때만 복사 완료 동기화로 `free_after` 를 확정합니다.
        if needs_measure_drain && !self.device.is_cpu() {
            let _ = self.device.synchronize_all();
        }
        let (free_after, buffers_after) = (self.free_bytes(), self.tensor_buffer_bytes());
        if let (Some(before), Some(after)) = (free_before, free_after) {
            let observed = before.saturating_sub(after);
            if weights_missing_from_device(on_device, observed) && !allow_host_weights() {
                // 올라간 만큼 되돌려 놓고 알립니다.
                drop(loaded);
                self.settle();
                return Err(WeightsLeftOnHost { group, expected: on_device, observed }.into());
            }
        }
        self.record(Transition {
            action: Action::Load,
            model: spec.id,
            group,
            bytes: loaded.device_bytes,
            free_before,
            free_after,
            buffers_before,
            buffers_after,
            millis: t0.elapsed().as_millis() as u64,
        });
        let cur = self.current.as_mut().ok_or_else(|| anyhow!("모델이 올라와 있지 않습니다"))?;
        cur.groups.insert(group, Arc::new(loaded));
        Ok(())
    }

    /// 묶음들을 함께 내립니다. 정리는 전체에 한 번만 하고, 쓰는 곳이 남은 묶음이 하나라도 있으면 아무것도 내리지 않습니다.
    /// 기록의 여유 메모리와 시간은 함께 내린 묶음 전체의 값입니다 (시간은 묶음 수로 나눕니다).
    fn release_groups(&mut self, groups: &[Group]) -> Result<()> {
        if groups.is_empty() {
            return Ok(());
        }
        let (free_before, buffers_before) = (self.free_bytes(), self.tensor_buffer_bytes());
        let t0 = Instant::now();
        let cur = self.current.as_mut().ok_or_else(|| anyhow!("모델이 올라와 있지 않습니다"))?;
        for group in groups {
            let loaded = cur.groups.get(group).ok_or_else(|| anyhow!("{group} 묶음이 올라와 있지 않습니다"))?;
            let holders = Arc::strong_count(loaded) - 1;
            if holders > 0 {
                bail!("{group} 묶음을 아직 쓰는 곳이 있어 내릴 수 없습니다 (핸들 {holders}개). 핸들을 놓은 뒤에 내리세요");
            }
        }
        let model = cur.id;
        let released: Vec<(Group, u64)> = groups.iter().filter_map(|g| cur.groups.remove(g).map(|l| (*g, l.device_bytes))).collect();
        let released_total: u64 = released.iter().map(|(_, b)| *b).sum();
        if released_total < (64 << 20) && !cur.groups.is_empty() {
            // 작은 묶음(Head · Output 등)만 내리고 모델은 계속 상주할 때는 ROCm 256 MiB 핫 풀을 유지합니다.
            self.settle_keep_hot();
        } else {
            self.settle();
        }
        let (free_after, buffers_after) = (self.free_bytes(), self.tensor_buffer_bytes());
        let millis = t0.elapsed().as_millis() as u64 / released.len().max(1) as u64;
        for (group, bytes) in released {
            self.record(Transition { action: Action::Release, model, group, bytes, free_before, free_after, buffers_before, buffers_after, millis });
        }
        Ok(())
    }

/// 동기화 → 작업 버퍼 반환 → 메모리 풀 반환 (logis-center 의 `settle_gpu_memory` 와 같은 순서)
    fn settle(&self) {
        super::head::clear_device_caches();
        let hooks: Vec<fn()> = SETTLE_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for hook in hooks {
            hook();
        }
        if self.device.is_cpu() {
            return;
        }
        let tag = crate::env::tag("MEM");
        let _ = self.device.bind_to_thread();
        if let Err(e) = self.device.synchronize_all() {
            eprintln!("{tag} 장치 동기화 실패: {e}");
        }
        if let Err(e) = self.device.release_workspaces() {
            eprintln!("{tag} 작업 버퍼 반환 실패: {e}");
        }
        if let Err(e) = self.device.trim_memory_pool(0) {
            eprintln!("{tag} 메모리 풀 반환 실패: {e}");
        }
    }

    /// 모델 내 소규모 전환(예: retrim 중 Head 교체)용 보수적 정리: ROCm 은 256 MiB 핫 풀을 유지합니다.
    fn settle_keep_hot(&self) {
        if self.device.is_cpu() {
            return;
        }
        let _ = self.device.bind_to_thread();
        accel::trim_idle_gpu_pool(&self.device);
    }

    fn record(&mut self, t: Transition) {
        let step = match t.action {
            Action::Load => "올림",
            Action::Release => "내림",
        };
        trace::record(t.model.name(), step, t.millis as f64, json!({ "group": t.group.to_string(), "bytes": t.bytes, "free_after": t.free_after }));
        if self.history.len() >= HISTORY_LIMIT {
            self.history.drain(..HISTORY_LIMIT / 2);
        }
        self.history.push(t);
    }
}

/// 텐서를 장치에 어떤 모양으로 둘지
enum Plan {
    Quant,
    Dense(DType),
}

fn plan_tensor(meta: &TensorMeta, device: &Device) -> Plan {
    if meta.is_float() {
        // F32 · 1D 정규화/편향 텐서는 F32 그대로 두고, 2D 가중치는 장치 dtype 정책을 따릅니다.
        if meta.dtype == candle_core::quantized::GgmlDType::F32 || meta.dims.len() < 2 {
            Plan::Dense(DType::F32)
        } else {
            Plan::Dense(accel::dense_dtype(device))
        }
    } else if meta.dims.len() == 2 {
        Plan::Quant
    } else {
        Plan::Dense(DType::F32)
    }
}

fn device_bytes_of(meta: &TensorMeta, device: &Device) -> u64 {
    match plan_tensor(meta, device) {
        Plan::Quant => meta.bytes,
        Plan::Dense(dtype) => (meta.elems() * dtype.size_in_bytes()) as u64,
    }
}

/// 텐서 하나가 **장치 힙**에 차지할 바이트 수 (아래 [`estimate_device_heap_bytes`])
fn heap_bytes_of(meta: &TensorMeta, device: &Device) -> u64 {
    use candle_core::quantized::GgmlDType;
    match (plan_tensor(meta, device), device) {
        (_, Device::Cpu) => 0,
        (Plan::Quant, Device::Vulkan(_)) => match meta.dtype {
            // `candle-core/src/vulkan_backend/qgpu.rs` 의 GpuQuant VRAM 패킹 크기와 동일합니다.
            GgmlDType::Q8_0 => meta.bytes / 34 * 36,
            GgmlDType::Q4_0 => meta.bytes / 18 * 20,
            GgmlDType::Q4K | GgmlDType::Q5K => meta.bytes,
            GgmlDType::Q6K => meta.bytes / 210 * 212,
            _ => 0,
        },
        (Plan::Quant, _) => meta.bytes,
        (Plan::Dense(_), Device::Vulkan(_)) => 0,
        (Plan::Dense(dtype), _) => (meta.elems() * dtype.size_in_bytes()) as u64,
    }
}

/// 묶음이 **장치 힙**에 차지할 바이트 수 (Vulkan 은 일반 텐서가 호스트 메모리라 제외, 양자화 가중치는 `GpuQuant` 가
/// DEVICE_LOCAL VRAM 에 올리는 Q8_0 · Q4_0 · Q4_K · Q5_K · Q6_K 의 패킹 바이트를 합산). 장치 여유 메모리(`mem_info`)와 비교하는 값입니다.
pub fn estimate_device_heap_bytes(file: &WeightFile, group: Group, device: &Device) -> Result<u64> {
    sum_group(file, group, |meta| heap_bytes_of(&meta, device))
}

/// 묶음을 `device` 에 올렸을 때의 바이트 수를 파일 목차만으로 계산합니다 (아무것도 읽지 않음).
pub fn estimate_group_bytes(file: &WeightFile, group: Group, device: &Device) -> Result<u64> {
    sum_group(file, group, |meta| device_bytes_of(&meta, device))
}

/// [`estimate_group_bytes`] 에 올릴 때의 다시 양자화([`ModelSpec::with_requant`]) 및 Bonsai/NVFP 사이드카를 반영한 값
pub fn spec_group_bytes(spec: &ModelSpec, group: Group, device: &Device) -> Result<u64> {
    let file = spec.file_of(group);
    let names = group.tensor_names(file);
    let sidecar_bonsai = spec.sidecar.as_ref().map(|s| s.bonsai_bases_in(group)).unwrap_or_default();
    let sidecar_nvfp = spec.sidecar.as_ref().map(|s| s.nvfp_bases_in(group)).unwrap_or_default();
    let sidecar_hw = spec.sidecar.as_ref().map(|s| s.highway_names_in(group)).unwrap_or_default();
    if names.is_empty() && sidecar_bonsai.is_empty() && sidecar_nvfp.is_empty() && sidecar_hw.is_empty() {
        bail!("{group} 에 해당하는 텐서가 파일에 없습니다");
    }
    let mut total = 0u64;
    for n in &names {
        if spec.sidecar.as_ref().is_some_and(|s| s.has_bonsai(n) || s.has_nvfp(n)) {
            continue;
        }
        total += device_bytes_of(&spec.effective(file.info(n)?), device);
    }
    if let Some(sc) = &spec.sidecar {
        total += sc.group_bytes(group, device)?.0;
    }
    if let Some(lora) = &spec.lora {
        total += lora.group_bytes(group, device);
    }
    Ok(total)
}

/// [`estimate_device_heap_bytes`] 에 다시 양자화 및 Bonsai/NVFP 사이드카를 반영한 값
fn spec_heap_bytes(spec: &ModelSpec, group: Group, device: &Device) -> Result<u64> {
    let file = spec.file_of(group);
    let names = group.tensor_names(file);
    let sidecar_bonsai = spec.sidecar.as_ref().map(|s| s.bonsai_bases_in(group)).unwrap_or_default();
    let sidecar_nvfp = spec.sidecar.as_ref().map(|s| s.nvfp_bases_in(group)).unwrap_or_default();
    let sidecar_hw = spec.sidecar.as_ref().map(|s| s.highway_names_in(group)).unwrap_or_default();
    if names.is_empty() && sidecar_bonsai.is_empty() && sidecar_nvfp.is_empty() && sidecar_hw.is_empty() {
        bail!("{group} 에 해당하는 텐서가 파일에 없습니다");
    }
    let mut total = 0u64;
    for n in &names {
        if spec.sidecar.as_ref().is_some_and(|s| s.has_bonsai(n) || s.has_nvfp(n)) {
            continue;
        }
        total += heap_bytes_of(&spec.effective(file.info(n)?), device);
    }
    if let Some(sc) = &spec.sidecar {
        total += sc.group_bytes(group, device)?.1;
    }
    if let Some(lora) = &spec.lora {
        total += lora.group_bytes(group, device);
    }
    Ok(total)
}

fn sum_group(file: &WeightFile, group: Group, bytes: impl Fn(TensorMeta) -> u64) -> Result<u64> {
    let names = group.tensor_names(file);
    if names.is_empty() {
        bail!("{group} 에 해당하는 텐서가 파일에 없습니다");
    }
    let mut total = 0u64;
    for n in names {
        total += bytes(file.info(&n)?);
    }
    Ok(total)
}

fn load_group(spec: &ModelSpec, group: Group, device: &Device) -> Result<Loaded> {
    let file = spec.file_of(group);
    let names = group.tensor_names(file);
    let sidecar_bonsai = spec.sidecar.as_ref().map(|s| s.bonsai_bases_in(group)).unwrap_or_default();
    let sidecar_nvfp = spec.sidecar.as_ref().map(|s| s.nvfp_bases_in(group)).unwrap_or_default();
    let sidecar_hw = spec.sidecar.as_ref().map(|s| s.highway_names_in(group)).unwrap_or_default();
    if names.is_empty() && sidecar_bonsai.is_empty() && sidecar_nvfp.is_empty() && sidecar_hw.is_empty() {
        bail!("{group} 에 해당하는 텐서가 파일에 없습니다");
    }
    file.warm(names.clone());
    let mut weights = HashMap::with_capacity(
        names.len() + sidecar_bonsai.len() + sidecar_nvfp.len() + sidecar_hw.len(),
    );
    let (mut device_bytes, mut file_bytes) = (0u64, 0u64);
    for name in names {
        if spec.sidecar.as_ref().is_some_and(|s| s.has_bonsai(&name) || s.has_nvfp(&name)) {
            continue;
        }
        let stored = file.info(&name)?;
        file_bytes += stored.bytes;
        let meta = spec.effective(stored.clone());
        device_bytes += device_bytes_of(&meta, device);
        let weight = match plan_tensor(&meta, device) {
            // 배분이 형식을 바꾸는 텐서: 원본 BF16 (없으면 원본 그대로 저장된 값)을 그 형식으로 한 번 양자화한 바이트를 올립니다
            // (`ai::pyramid` 의 파일과 같은 함수). 저장된 Q8_0 만 있고 원본이 없으면 거부합니다.
            Plan::Quant if meta.dtype != stored.dtype => {
                let weights = spec.imatrix.as_ref().and_then(|m| m.get(&name)).map(Vec::as_slice);
                let raw = super::pyramid::quantize_tensor(file, &name, spec.original.as_deref(), meta.dtype, weights)?;
                Weight::Quant(QMatMul::from_qtensor(qtensor_from_ggml(meta.dtype, &raw, meta.dims.clone(), device)?)?)
            }
            Plan::Quant => Weight::Quant(QMatMul::from_qtensor(file.read_qtensor(&name, device)?)?),
            // 배분이 일반 형식(F32 등)으로 바꾸는 텐서: 저장된 Q8_0 을 풀지 않고 원본 값을 그대로 올립니다.
            Plan::Dense(dtype) if meta.dtype != stored.dtype => {
                let (rows, cols) = super::original::rows_cols(&stored.dims);
                let values = super::pyramid::material_rows(file, &name, spec.original.as_deref(), 0, rows)?;
                let t = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?.reshape(stored.dims.clone())?.to_dtype(dtype)?;
                Weight::Dense(match spec.prepare.filter(|p| (p.touches)(&name)) {
                    Some(p) => (p.apply)(&name, t)?.to_device(device)?,
                    None => t.to_device(device)?,
                })
            }
            // 변환은 CPU 에서 한 번만 하고 결과를 장치로 옮깁니다 (장치에서 작은 연산을 여러 번 돌리지 않습니다).
            Plan::Dense(dtype) => match spec.prepare.filter(|p| (p.touches)(&name)) {
                Some(p) => Weight::Dense((p.apply)(&name, file.read_dense(&name, &Device::Cpu, dtype)?)?.to_device(device)?),
                None => Weight::Dense(file.read_dense(&name, device, dtype)?),
            },
        };
        weights.insert(name, weight);
    }
    if let Some(sc) = &spec.sidecar {
        let sc_bytes = sc.group_bytes(group, device)?.0;
        device_bytes += sc_bytes;
        file_bytes += sc_bytes;
        for base in sidecar_bonsai {
            let bw = sc.load_bonsai(&base, device)?;
            weights.insert(base, Weight::Bonsai(bw));
        }
        for base in sidecar_nvfp {
            let nw = sc.load_nvfp(&base, device)?;
            weights.insert(base, Weight::Nvfp(nw));
        }
        for hname in sidecar_hw {
            let w = match sc.load_highway_weight(&hname, device)? {
                super::bonsai::HighwayWeight::Dense(ht) => Weight::Dense(ht),
                super::bonsai::HighwayWeight::Nvfp(nw) => Weight::Nvfp(nw),
            };
            weights.insert(hname, w);
        }
    }
    let mut lora = HashMap::new();
    if let Some(ov) = &spec.lora {
        device_bytes += ov.group_bytes(group, device);
        for target in ov.targets_in(group) {
            if !weights.contains_key(&target) {
                bail!("{group} 묶음에 LoRA 대상 {target} 이 없습니다");
            }
            if let Some(pair) = ov.load_pair(&target, device)? {
                lora.insert(target, pair);
            }
        }
    }
    Ok(Loaded { group, device_bytes, file_bytes, weights, lora })
}

/// `Residency` 적재/해제 GPU 메모리 회수 검증 (장치 검증 공용 실행기).
#[doc(hidden)]
pub fn check_loading_and_release() -> Result<()> {
    use crate::verify::det_normal;
    use crate::weights::testing::{write_gguf, TempDir};
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;

    let _ = det_normal(1, 0);
    let device = accel::test_gpu();
    let dir = TempDir::new("res-gpu");
    let tensors: Vec<(String, Tensor, GgmlDType)> = (0..2)
        .map(|i| (format!("blk.{i}.ffn_up.weight"), Tensor::zeros((8192, 4096), DType::F32, &Device::Cpu).unwrap(), GgmlDType::F32))
        .collect();
    let path = dir.0.join("big.gguf");
    write_gguf(&path, &[("general.architecture", Value::String("zoro".into()))], &tensors)?;
    let file = Arc::new(WeightFile::open(&path)?);
    let spec = ModelSpec::new(ModelId::Zoro, Arc::clone(&file));
    let mut res = Residency::new(device.clone(), Budget::unlimited());
    res.release_all()?;
    let start = res.free_bytes();

    let front = res.enter(&spec, &Phase::new("앞", [Group::blocks(0..1)]))?;
    front[0].dense("blk.0.ffn_up.weight")?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    drop(front);
    drop(res.enter(&spec, &Phase::new("앞뒤", [Group::blocks(0..1), Group::blocks(1..2)]))?);
    assert_eq!(res.resident_groups(), vec![Group::blocks(0..1), Group::blocks(1..2)]);
    res.release_all()?;

    if estimate_device_heap_bytes(&file, Group::blocks(0..1), &device)? > 0 {
        let (before, after) = (start.expect("장치 여유"), res.free_bytes().expect("장치 여유"));
        assert!(after + (16 << 20) >= before, "내린 메모리가 돌아오지 않았습니다: {} → {} MB", before >> 20, after >> 20);
    }
    println!("[DEVICE-CHECK] {} 상주 관리: 128 MiB 묶음 2개를 올리고 내림, 여유 {:?} → {:?} MB", accel::backend_name(&device), start.map(|b| b >> 20), res.free_bytes().map(|b| b >> 20));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::testing::{write_gguf, TempDir};
    use crate::verify::det_normal;
    use candle_core::quantized::gguf_file::Value;
    use candle_core::quantized::GgmlDType;

    fn rand(shape: &[usize], seed: u64) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_vec(det_normal(n, seed), shape.to_vec(), &Device::Cpu).unwrap()
    }

    /// 작은 zoro 모양 파일: 블록 4 개, 임베딩, 출력 정규화, 비전 2 개
    fn zoro_like(dir: &TempDir) -> Arc<WeightFile> {
        let mut t: Vec<(String, Tensor, GgmlDType)> = vec![
            ("token_embd.weight".into(), rand(&[64, 64], 1), GgmlDType::Q8_0),
            ("output_norm.weight".into(), rand(&[64], 2), GgmlDType::F32),
            ("model.visual.blocks.0.attn.qkv.weight".into(), rand(&[96, 32], 3), GgmlDType::BF16),
            ("model.visual.patch_embed.proj.weight".into(), rand(&[8, 3, 2, 4], 4), GgmlDType::BF16),
        ];
        for i in 0..4u64 {
            t.push((format!("blk.{i}.ffn_up.weight"), rand(&[128, 64], 10 + i), GgmlDType::Q8_0));
            t.push((format!("blk.{i}.attn_norm.weight"), rand(&[64], 20 + i), GgmlDType::F32));
        }
        let path = dir.0.join("zoro.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("zoro".into()))], &t).unwrap();
        Arc::new(WeightFile::open(&path).unwrap())
    }

    fn gocr_like(dir: &TempDir) -> Arc<WeightFile> {
        let mut t: Vec<(String, Tensor, GgmlDType)> = vec![
            ("token_embd.weight".into(), rand(&[64, 32], 31), GgmlDType::Q8_0),
            ("output.weight".into(), rand(&[64, 32], 32), GgmlDType::Q8_0),
            ("output_norm.weight".into(), rand(&[32], 33), GgmlDType::F32),
            ("model.visual.blocks.0.attn.qkv.weight".into(), rand(&[96, 32], 34), GgmlDType::BF16),
        ];
        for i in 0..2u64 {
            t.push((format!("blk.{i}.ffn_down.weight"), rand(&[32, 64], 40 + i), GgmlDType::Q8_0));
        }
        let path = dir.0.join("gocr.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("gocr".into()))], &t).unwrap();
        Arc::new(WeightFile::open(&path).unwrap())
    }

    fn phase(name: &str, groups: &[Group]) -> Phase {
        Phase::new(name, groups.iter().copied())
    }

    /// `weights_missing_from_device` 가 보는 크기(64 MB 이상)의 묶음을 GPU 에 올리고 내립니다.
    /// 앞 계산의 작업 버퍼가 남아 있어도 올리기가 거부되면 안 되고, 내린 메모리는 돌아와야 합니다.
    #[test]
    #[ignore = "GPU 가 필요합니다"]
    fn device_loading_is_measured_and_releasing_returns_the_memory() -> Result<()> {
        super::check_loading_and_release()
    }

    #[test]
    fn the_vision_tower_comes_from_the_mmproj_file() -> Result<()> {
        let dir = TempDir::new("res-mmproj");
        let text = dir.0.join("zoro-q8.gguf");
        let arch = [("general.architecture", Value::String("zoro".into()))];
        write_gguf(
            &text,
            &arch,
            &[
                ("blk.0.ffn_up.weight".into(), rand(&[128, 64], 1), GgmlDType::Q8_0),
                ("output_norm.weight".into(), rand(&[64], 2), GgmlDType::F32),
            ],
        )?;
        let vision = dir.0.join("mmproj-zoro-bf16.gguf");
        write_gguf(&vision, &arch, &[("model.visual.blocks.0.attn.qkv.weight".into(), rand(&[96, 32], 3), GgmlDType::BF16)])?;
        let spec = ModelSpec::new(ModelId::Zoro, Arc::new(WeightFile::open(&text)?));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());

        let err = res.enter(&spec, &phase("비전", &[Group::Vision])).err().expect("mmproj 없이는 비전이 없습니다");
        assert!(err.to_string().contains("비전"), "{err}");

        let spec = spec.with_mmproj(Arc::new(WeightFile::open(&vision)?));
        let h = res.enter(&spec, &phase("언어", &[Group::blocks(0..1), Group::Output]))?;
        assert!(h[0].has("blk.0.ffn_up.weight"));
        drop(h);
        let h = res.enter(&spec, &phase("비전", &[Group::Vision]))?;
        assert!(h[0].has("model.visual.blocks.0.attn.qkv.weight"));
        assert_eq!(h[0].dense("model.visual.blocks.0.attn.qkv.weight")?.dims(), &[96, 32]);
        drop(h);
        assert_eq!(res.resident_groups(), vec![Group::Vision], "언어 묶음은 내려갑니다");
        Ok(())
    }

    #[test]
    fn a_phase_loads_only_its_own_groups() -> Result<()> {
        let dir = TempDir::new("res-a");
        let zoro = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&zoro, &phase("text", &[Group::blocks(0..2), Group::Output]))?;
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].group(), Group::blocks(0..2));
        assert!(h[0].has("blk.1.ffn_up.weight") && !h[0].has("blk.2.ffn_up.weight"));
        assert!(h[1].has("output_norm.weight"));
        // 쓰지 않는 비전과 임베딩은 올라오지 않았습니다.
        assert_eq!(res.resident_groups(), vec![Group::blocks(0..2), Group::Output]);
        assert!(zoro.file.info("token_embd.weight")?.bytes > 0);
        let want: u64 = h.iter().map(|l| l.device_bytes()).sum();
        assert_eq!(res.resident_bytes(), want);
        Ok(())
    }

    #[test]
    fn device_bytes_follow_the_planned_storage() -> Result<()> {
        let dir = TempDir::new("res-b");
        let file = zoro_like(&dir);
        // 양자화 선형은 파일 크기 그대로, F32 는 4 바이트, BF16 은 CPU 정책(F32)으로 올라옵니다.
        let blocks = estimate_group_bytes(&file, Group::blocks(0..1), &Device::Cpu)?;
        assert_eq!(blocks, (128 * 64 / 32 * 34 + 64 * 4) as u64);
        let vision = estimate_group_bytes(&file, Group::Vision, &Device::Cpu)?;
        assert_eq!(vision, ((96 * 32 + 8 * 3 * 2 * 4) * 4) as u64, "BF16 으로 저장된 비전은 F32 로 올라옵니다");
        assert!(estimate_group_bytes(&file, Group::blocks(9..10), &Device::Cpu).is_err(), "없는 구간");
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let spec = ModelSpec::new(ModelId::Zoro, file);
        let h = res.enter(&spec, &phase("v", &[Group::Vision]))?;
        assert_eq!(h[0].device_bytes(), vision);
        assert!(h[0].file_bytes() < vision);
        Ok(())
    }

    #[test]
    fn entering_the_next_phase_drops_what_it_does_not_need() -> Result<()> {
        // OCR 같은 흐름: 비전만 → 비전을 내리고 언어만
        let dir = TempDir::new("res-c");
        let spec = ModelSpec::new(ModelId::Gocr, gocr_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let vision = phase("vision", &[Group::Vision]);
        let language = phase("language", &[Group::Embedding, Group::blocks(0..2), Group::Output]);

        drop(res.enter(&spec, &vision)?);
        assert_eq!(res.resident_groups(), vec![Group::Vision]);

        drop(res.enter(&spec, &language)?);
        assert_eq!(res.resident_groups(), vec![Group::Embedding, Group::blocks(0..2), Group::Output]);
        assert!(!res.resident_groups().contains(&Group::Vision), "언어 단계에서는 비전이 내려가 있어야 합니다");

        // 기록 순서: 비전을 올림 → 비전을 내림 → 언어를 올림 (내린 뒤에 올립니다)
        let log: Vec<(Action, Group)> = res.history().iter().map(|t| (t.action, t.group)).collect();
        let release_vision = log.iter().position(|e| *e == (Action::Release, Group::Vision)).unwrap();
        let first_language_load = log.iter().position(|e| e.0 == Action::Load && e.1 != Group::Vision).unwrap();
        assert!(release_vision < first_language_load, "{log:?}");
        Ok(())
    }

    #[test]
    fn a_resident_group_is_kept_when_the_next_phase_still_needs_it() -> Result<()> {
        let dir = TempDir::new("res-d");
        let spec = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let p = phase("text", &[Group::blocks(0..4), Group::Output]);
        drop(res.enter(&spec, &p)?);
        let loads = res.history().iter().filter(|t| t.action == Action::Load).count();
        drop(res.enter(&spec, &p)?);
        drop(res.enter(&spec, &p)?);
        assert_eq!(res.history().iter().filter(|t| t.action == Action::Load).count(), loads, "다시 올리지 않습니다");
        assert_eq!(res.history().iter().filter(|t| t.action == Action::Release).count(), 0);
        Ok(())
    }

    #[test]
    fn switching_models_releases_the_previous_model_first() -> Result<()> {
        let dir = TempDir::new("res-e");
        let zoro = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let gocr = ModelSpec::new(ModelId::Gocr, gocr_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());

        drop(res.enter(&zoro, &phase("text", &[Group::blocks(0..4), Group::Output]))?);
        assert_eq!(res.resident_model(), Some(ModelId::Zoro));
        let zoro_bytes = res.resident_bytes();
        assert!(zoro_bytes > 0);

        drop(res.enter(&gocr, &phase("vision", &[Group::Vision]))?);
        assert_eq!(res.resident_model(), Some(ModelId::Gocr));
        assert_eq!(res.resident_groups(), vec![Group::Vision], "zoro 의 블록은 하나도 남지 않아야 합니다");

        // 어느 시점에도 두 모델이 함께 올라와 있지 않았는지 기록으로 되짚습니다.
        let mut resident: HashMap<ModelId, u64> = HashMap::new();
        for t in res.history() {
            let e = resident.entry(t.model).or_default();
            match t.action {
                Action::Load => *e += t.bytes,
                Action::Release => *e -= t.bytes,
            }
            let live: Vec<_> = resident.iter().filter(|(_, b)| **b > 0).map(|(m, _)| *m).collect();
            assert!(live.len() <= 1, "동시 상주: {live:?} · 기록 {:?}", res.history());
        }
        Ok(())
    }

    #[test]
    fn a_group_that_is_still_borrowed_cannot_be_released() -> Result<()> {
        let dir = TempDir::new("res-f");
        let zoro = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let gocr = ModelSpec::new(ModelId::Gocr, gocr_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let held = res.enter(&zoro, &phase("text", &[Group::blocks(0..2)]))?;
        // 핸들을 쥔 채 다른 단계로 가면 메모리가 남으므로 거부합니다.
        let err = res.enter(&zoro, &phase("other", &[Group::blocks(2..4)])).err().expect("거부되어야 함");
        assert!(err.to_string().contains("아직 쓰는 곳"), "{err}");
        let err = res.enter(&gocr, &phase("vision", &[Group::Vision])).err().expect("모델 전환도 거부");
        assert!(err.to_string().contains("아직 쓰는 곳"), "{err}");
        drop(held);
        res.enter(&gocr, &phase("vision", &[Group::Vision]))?;
        assert_eq!(res.resident_model(), Some(ModelId::Gocr));
        Ok(())
    }

    #[test]
    fn the_budget_is_enforced_and_the_error_is_typed() -> Result<()> {
        let dir = TempDir::new("res-g");
        let file = zoro_like(&dir);
        let one_block = estimate_group_bytes(&file, Group::blocks(0..1), &Device::Cpu)?;
        let spec = ModelSpec::new(ModelId::Zoro, file);
        let mut res = Residency::new(Device::Cpu, Budget::bytes(one_block * 2));
        drop(res.enter(&spec, &phase("a", &[Group::blocks(0..2)]))?);
        let err = res.enter(&spec, &phase("b", &[Group::blocks(0..3)])).err().expect("예산 초과");
        let over = err.downcast_ref::<OverBudget>().expect("OverBudget 형식이어야 합니다");
        assert_eq!(over.group, Group::blocks(0..3));
        assert_eq!(over.max, one_block * 2);
        // 구간을 나누어 한 구간씩 쓰면 같은 예산에서 모든 블록을 지나갈 수 있습니다.
        for start in 0..4 {
            drop(res.enter(&spec, &phase("stream", &[Group::blocks(start..start + 1)]))?);
            assert!(res.resident_bytes() <= one_block * 2);
        }
        Ok(())
    }

    #[test]
    fn prepare_runs_once_on_dense_tensors_at_load() -> Result<()> {
        fn is_norm(name: &str) -> bool {
            name.ends_with("norm.weight")
        }
        fn plus_one(_: &str, t: Tensor) -> candle_core::Result<Tensor> {
            t.affine(1.0, 1.0)
        }
        let dir = TempDir::new("res-h");
        let file = zoro_like(&dir);
        let raw = file.read_dense("blk.0.attn_norm.weight", &Device::Cpu, DType::F32)?.to_vec1::<f32>()?;
        let spec = ModelSpec::new(ModelId::Zoro, file).with_prepare(Prepare { touches: is_norm, apply: plus_one });
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &phase("text", &[Group::blocks(0..1)]))?;
        let got = h[0].dense("blk.0.attn_norm.weight")?.to_vec1::<f32>()?;
        for (g, r) in got.iter().zip(&raw) {
            assert!((g - (r + 1.0)).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn tensors_outside_the_prepare_target_are_read_as_stored() -> Result<()> {
        fn nothing(_: &str) -> bool {
            false
        }
        fn broken(_: &str, _: Tensor) -> candle_core::Result<Tensor> {
            unreachable!("대상이 아닌 텐서를 변환했습니다")
        }
        let dir = TempDir::new("res-direct");
        let file = zoro_like(&dir);
        let raw = file.read_dense("blk.0.attn_norm.weight", &Device::Cpu, DType::F32)?.to_vec1::<f32>()?;
        let spec = ModelSpec::new(ModelId::Zoro, file).with_prepare(Prepare { touches: nothing, apply: broken });
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &phase("text", &[Group::blocks(0..1)]))?;
        assert_eq!(h[0].dense("blk.0.attn_norm.weight")?.to_vec1::<f32>()?, raw);
        Ok(())
    }

    #[test]
    fn groups_released_together_are_recorded_one_by_one_and_all_or_nothing() -> Result<()> {
        let dir = TempDir::new("res-batch");
        let spec = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let gocr = ModelSpec::new(ModelId::Gocr, gocr_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let held = res.enter(&spec, &phase("a", &[Group::blocks(0..2), Group::Output, Group::Vision]))?;
        let keep = Arc::clone(&held[1]);
        drop(held);
        // 하나라도 쓰는 곳이 있으면 나머지도 내려가지 않습니다.
        let err = res.enter(&gocr, &phase("b", &[Group::Vision])).err().expect("거부되어야 함");
        assert!(err.to_string().contains("아직 쓰는 곳"), "{err}");
        assert_eq!(res.resident_groups().len(), 3, "아무것도 내려가지 않았습니다");
        drop(keep);
        drop(res.enter(&gocr, &phase("b", &[Group::Vision]))?);
        let released: Vec<Group> = res.history().iter().filter(|t| t.action == Action::Release).map(|t| t.group).collect();
        assert_eq!(released.len(), 3, "내린 묶음마다 기록이 남습니다");
        Ok(())
    }

    #[test]
    fn announcing_a_phase_loads_nothing_onto_the_device() -> Result<()> {
        let dir = TempDir::new("res-announce");
        let spec = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        spec.announce(&phase("text", &[Group::blocks(0..4), Group::Output]));
        assert!(res.resident_groups().is_empty());
        assert_eq!(res.resident_bytes(), 0);
        assert!(res.history().is_empty());
        drop(res.enter(&spec, &phase("text", &[Group::blocks(0..4), Group::Output]))?);
        assert_eq!(res.resident_groups().len(), 2);
        Ok(())
    }

    #[test]
    fn linear_works_for_quantized_and_plain_weights() -> Result<()> {
        let dir = TempDir::new("res-i");
        let file = zoro_like(&dir);
        let spec = ModelSpec::new(ModelId::Zoro, file.clone());
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &phase("text", &[Group::blocks(0..1)]))?;
        let x = rand(&[3, 64], 99);
        let y = h[0].linear("blk.0.ffn_up.weight", &x)?;
        assert_eq!(y.dims(), &[3, 128]);
        // 양자화 오차 안에서 F32 로 푼 가중치의 곱과 같아야 합니다.
        let w = file.read_dense("blk.0.ffn_up.weight", &Device::Cpu, DType::F32)?;
        let want = x.matmul(&w.t()?)?;
        let err = crate::verify::rel_err(&y, &want)?;
        assert!(err < 0.03, "{err}");
        assert!(h[0].linear("blk.0.attn_norm.weight", &x).is_err(), "1차원은 선형 가중치가 아님");
        assert!(h[0].linear("nope", &x).is_err());
        Ok(())
    }

    #[test]
    fn loading_is_refused_when_the_device_has_no_room_instead_of_leaving_weights_on_the_host() {
        let g = Group::blocks(0..4);
        let mb = |n: u64| n << 20;
        // 여유 3000 MB, 필요 2400 MB + 여유분 640 MB = 3040 MB → 모자람
        let err = check_headroom(g, mb(2400), Some(mb(3000)), mb(640)).unwrap_err();
        assert_eq!((err.group, err.need, err.free, err.headroom), (g, mb(2400), mb(3000), mb(640)));
        assert!(err.to_string().contains("2400") && err.to_string().contains("3000"), "{err}");
        assert!(check_headroom(g, mb(2400), Some(mb(3040)), mb(640)).is_ok(), "정확히 맞으면 통과");
        // 알 수 없으면(CPU) 통과, 올릴 것이 장치 힙에 없으면(Vulkan 의 일반 텐서) 통과
        assert!(check_headroom(g, mb(2400), None, mb(640)).is_ok());
        assert!(check_headroom(g, 0, Some(0), mb(640)).is_ok());
    }

    #[test]
    fn missing_weights_are_noticed_with_a_tolerance_for_other_programs() {
        let mb = |n: u64| n << 20;
        assert!(!weights_missing_from_device(mb(3600), mb(3850)), "예상보다 더 줄어든 것은 정상 (스케일 · 작업 버퍼)");
        assert!(!weights_missing_from_device(mb(3600), mb(3300)), "10% 이내 차이는 허용");
        assert!(weights_missing_from_device(mb(3600), mb(2800)), "800 MB 가 모자라면 호스트에 남은 것");
        assert!(weights_missing_from_device(mb(3600), 0), "하나도 안 올라갔음");
        assert!(!weights_missing_from_device(mb(10), 0), "작은 묶음은 측정 오차가 커서 판정하지 않음");
        assert!(!weights_missing_from_device(0, 0));
    }

    #[test]
    fn overlapping_or_empty_phases_are_rejected() {
        assert!(phase("empty", &[]).validate().is_err());
        assert!(phase("dup", &[Group::Vision, Group::Vision]).validate().is_err());
        assert!(phase("overlap", &[Group::blocks(0..4), Group::blocks(3..6)]).validate().is_err());
        assert!(phase("ok", &[Group::blocks(0..3), Group::blocks(3..6), Group::Output]).validate().is_ok());
    }

    #[test]
    fn release_all_empties_the_manager() -> Result<()> {
        let dir = TempDir::new("res-j");
        let spec = ModelSpec::new(ModelId::Zoro, zoro_like(&dir));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        drop(res.enter(&spec, &phase("text", &[Group::blocks(0..4), Group::Output]))?);
        res.release_all()?;
        assert_eq!(res.resident_model(), None);
        assert_eq!(res.resident_bytes(), 0);
        assert!(res.resident_groups().is_empty());
        Ok(())
    }

    /// 작은 siglip2 모양 파일: 비전 타워 2 개, 텍스트 타워 1 개
    fn siglip_like(dir: &TempDir) -> Arc<WeightFile> {
        let t: Vec<(String, Tensor, GgmlDType)> = vec![
            ("vision_model.encoder.layers.0.mlp.fc1.weight".into(), rand(&[96, 32], 51), GgmlDType::BF16),
            ("vision_model.post_layernorm.weight".into(), rand(&[32], 52), GgmlDType::F32),
            ("text_model.encoder.layers.0.mlp.fc1.weight".into(), rand(&[64, 32], 53), GgmlDType::BF16),
        ];
        let path = dir.0.join("siglip2.gguf");
        write_gguf(&path, &[("general.architecture", Value::String("siglip2".into()))], &t).unwrap();
        Arc::new(WeightFile::open(&path).unwrap())
    }

    fn loads_of(res: &Residency, model: ModelId, group: Group) -> usize {
        res.history().iter().filter(|t| t.action == Action::Load && t.model == model && t.group == group).count()
    }

    /// 문서 스캔을 여러 번: siglip2 비전 → gocr 비전 → gocr 언어 → zoro 판단
    fn scan_cycles(res: &mut Residency, siglip: &ModelSpec, gocr: &ModelSpec, zoro: &ModelSpec, cycles: usize) -> Result<()> {
        for _ in 0..cycles {
            drop(res.enter(siglip, &phase("siglip2:비전", &[Group::Vision]))?);
            drop(res.enter(gocr, &phase("gocr:비전", &[Group::Vision]))?);
            drop(res.enter(gocr, &phase("gocr:언어", &[Group::Embedding, Group::blocks(0..2), Group::Output]))?);
            drop(res.enter(zoro, &phase("zoro:판단", &[Group::blocks(0..4), Group::Output]))?);
        }
        Ok(())
    }

    #[test]
    fn with_coexist_off_every_scan_reloads_the_vision_tower() -> Result<()> {
        let dir = TempDir::new("res-co-off");
        let (siglip, gocr, zoro) = (ModelSpec::new(ModelId::Siglip2, siglip_like(&dir)), ModelSpec::new(ModelId::Gocr, gocr_like(&dir)), ModelSpec::new(ModelId::Zoro, zoro_like(&dir)));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        scan_cycles(&mut res, &siglip, &gocr, &zoro, 3)?;
        assert_eq!(loads_of(&res, ModelId::Siglip2, Group::Vision), 3);
        assert_eq!(res.coexist_hits(), 0);
        assert!(res.pinned_groups().is_empty());
        Ok(())
    }

    #[test]
    fn a_pinned_vision_tower_stays_across_other_models_when_there_is_room() -> Result<()> {
        let dir = TempDir::new("res-co-on");
        let (siglip, gocr, zoro) = (ModelSpec::new(ModelId::Siglip2, siglip_like(&dir)), ModelSpec::new(ModelId::Gocr, gocr_like(&dir)), ModelSpec::new(ModelId::Zoro, zoro_like(&dir)));
        let mut res = Residency::new(Device::Cpu, Budget::unlimited()).with_coexist(Coexist::pin(ModelId::Siglip2, Group::Vision));
        scan_cycles(&mut res, &siglip, &gocr, &zoro, 3)?;
        assert_eq!(loads_of(&res, ModelId::Siglip2, Group::Vision), 1, "한 번만 올립니다");
        assert_eq!(res.coexist_hits(), 2, "두 번째 스캔부터는 남겨 둔 타워를 그대로 씁니다");
        assert_eq!(res.pinned_groups(), vec![(ModelId::Siglip2, Group::Vision)]);
        assert_eq!(res.resident_model(), Some(ModelId::Zoro));
        // 남기는 것은 siglip2 비전뿐입니다. gocr 와 zoro 는 여전히 함께 올라오지 않습니다.
        let mut resident: HashMap<ModelId, u64> = HashMap::new();
        for t in res.history() {
            let e = resident.entry(t.model).or_default();
            match t.action {
                Action::Load => *e += t.bytes,
                Action::Release => *e -= t.bytes,
            }
            assert!(!(resident.get(&ModelId::Gocr).is_some_and(|b| *b > 0) && resident.get(&ModelId::Zoro).is_some_and(|b| *b > 0)), "gocr · zoro 동시 상주: {:?}", res.history());
        }
        res.release_all()?;
        assert!(res.pinned_groups().is_empty() && res.resident_model().is_none());
        Ok(())
    }

    #[test]
    fn a_pinned_tower_is_released_first_when_the_next_model_would_not_fit() -> Result<()> {
        let dir = TempDir::new("res-co-tight");
        let (siglip, gocr, zoro) = (ModelSpec::new(ModelId::Siglip2, siglip_like(&dir)), ModelSpec::new(ModelId::Gocr, gocr_like(&dir)), ModelSpec::new(ModelId::Zoro, zoro_like(&dir)));
        let vision = estimate_group_bytes(&siglip.file, Group::Vision, &Device::Cpu)?;
        let zoro_text = estimate_group_bytes(&zoro.file, Group::blocks(0..4), &Device::Cpu)? + estimate_group_bytes(&zoro.file, Group::Output, &Device::Cpu)?;
        let gocr_lang: u64 = [Group::Embedding, Group::blocks(0..2), Group::Output].iter().map(|g| estimate_group_bytes(&gocr.file, *g, &Device::Cpu).unwrap()).sum();
        assert!(zoro_text > gocr_lang);
        // 예산: siglip2 비전 + gocr 언어는 들어가고, siglip2 비전 + zoro 는 안 들어감 (저사양 GPU 흉내)
        let budget = Budget::bytes(vision + zoro_text - 1);
        assert!(budget.allows(vision, gocr_lang));
        let mut res = Residency::new(Device::Cpu, budget).with_coexist(Coexist::pin(ModelId::Siglip2, Group::Vision));
        drop(res.enter(&siglip, &phase("siglip2:비전", &[Group::Vision]))?);
        drop(res.enter(&gocr, &phase("gocr:언어", &[Group::Embedding, Group::blocks(0..2), Group::Output]))?);
        assert_eq!(res.pinned_groups().len(), 1, "gocr 와는 함께 들어갑니다");
        drop(res.enter(&zoro, &phase("zoro:판단", &[Group::blocks(0..4), Group::Output]))?);
        assert!(res.pinned_groups().is_empty(), "zoro 를 올리기 전에 내렸습니다");
        let log: Vec<(Action, ModelId, Group)> = res.history().iter().map(|t| (t.action, t.model, t.group)).collect();
        let released = log.iter().position(|e| *e == (Action::Release, ModelId::Siglip2, Group::Vision)).unwrap();
        let zoro_loaded = log.iter().position(|e| e.0 == Action::Load && e.1 == ModelId::Zoro).unwrap();
        assert!(released < zoro_loaded, "{log:?}");
        Ok(())
    }

    #[test]
    fn a_pinned_tower_that_is_still_borrowed_is_not_dropped_silently() -> Result<()> {
        let dir = TempDir::new("res-co-held");
        let (siglip, zoro) = (ModelSpec::new(ModelId::Siglip2, siglip_like(&dir)), ModelSpec::new(ModelId::Zoro, zoro_like(&dir)));
        let vision = estimate_group_bytes(&siglip.file, Group::Vision, &Device::Cpu)?;
        let zoro_text = estimate_group_bytes(&zoro.file, Group::blocks(0..4), &Device::Cpu)?;
        let mut res = Residency::new(Device::Cpu, Budget::bytes(vision + zoro_text - 1)).with_coexist(Coexist::pin(ModelId::Siglip2, Group::Vision));
        let held = res.enter(&siglip, &phase("siglip2:비전", &[Group::Vision]))?;
        let err = res.enter(&zoro, &phase("zoro:판단", &[Group::blocks(0..4)])).err().expect("쥔 핸들은 내릴 수 없습니다");
        assert!(err.to_string().contains("아직 쓰는 곳"), "{err}");
        drop(held);
        drop(res.enter(&zoro, &phase("zoro:판단", &[Group::blocks(0..4)]))?);
        assert!(res.pinned_groups().is_empty());
        Ok(())
    }

    #[test]
    fn the_coexist_setting_reads_only_the_named_tower() {
        assert!(Coexist::off().is_off());
        let pin = Coexist::pin(ModelId::Siglip2, Group::Vision);
        assert!(pin.allows(ModelId::Siglip2, Group::Vision));
        assert!(!pin.allows(ModelId::Gocr, Group::Vision), "gocr 비전은 남기지 않습니다");
        assert!(!pin.allows(ModelId::Siglip2, Group::Text));
    }

    #[test]
    fn sidecar_bonsai_and_highways_follow_group_residency_and_release() -> Result<()> {
        use super::super::bonsai::{encode_matrix_stage0, write_safetensors_raw, BonsaiSidecar, RawStEntry};
        let dir = TempDir::new("res-bonsai");
        let gpath = dir.0.join("bonsai.gguf");
        write_gguf(
            &gpath,
            &[("general.architecture", Value::String("zoro".into()))],
            &[
                ("blk.0.attn_norm.weight".into(), rand(&[128], 1), GgmlDType::F32),
                ("blk.1.attn_norm.weight".into(), rand(&[128], 2), GgmlDType::F32),
                ("output_norm.weight".into(), rand(&[128], 3), GgmlDType::F32),
            ],
        )?;
        let w = det_normal(64 * 128, 99);
        let enc = encode_matrix_stage0(&w, 64, 128, "blk.1.ffn_down.weight", None, 4)?;
        let spath = dir.0.join("bonsai-sidecar-bf16.safetensors");
        let hw_d = vec![0u8; 16 * 128 * 2];
        let hw_u = vec![0u8; 128 * 16 * 2];
        write_safetensors_raw(
            &spath,
            &[
                RawStEntry { name: "blk.1.ffn_down.weight.bonsai.blocks", dtype: "U8", shape: vec![64, 34], bytes: &enc.blocks },
                RawStEntry { name: "blk.1.ffn_down.weight.bonsai.sign", dtype: "U8", shape: vec![16], bytes: &enc.sign },
                RawStEntry { name: "blk.1.ffn_down.weight.bonsai.rescue_a", dtype: "BF16", shape: vec![4, 128], bytes: &enc.rescue_a_bf16 },
                RawStEntry { name: "blk.1.ffn_down.weight.bonsai.rescue_b", dtype: "BF16", shape: vec![64, 4], bytes: &enc.rescue_b_bf16 },
                RawStEntry { name: "blk.0.bonsai_highway.down", dtype: "BF16", shape: vec![16, 128], bytes: &hw_d },
                RawStEntry { name: "blk.0.bonsai_highway.up", dtype: "BF16", shape: vec![128, 16], bytes: &hw_u },
            ],
        )?;

        let file = Arc::new(WeightFile::open(&gpath)?);
        let sc = Arc::new(BonsaiSidecar::open(&spath)?);
        let spec = ModelSpec::new(ModelId::Zoro, file).with_sidecar(sc);
        assert_eq!(spec.tensor_dims("blk.1.ffn_down.weight")?, vec![64, 128]);
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &phase("p", &[Group::blocks(0..2), Group::Output]))?;
        assert!(h[0].has("blk.0.bonsai_highway.down"));
        assert!(h[0].has("blk.1.ffn_down.weight"));
        let x = rand(&[2, 128], 77);
        let y = h[0].linear("blk.1.ffn_down.weight", &x)?;
        assert_eq!(y.dims(), &[2, 64]);
        drop(h);
        res.release_all()?;
        assert_eq!(res.resident_bytes(), 0);
        assert!(res.resident_groups().is_empty());
        Ok(())
    }

    #[test]
    fn zoro_with_output_weight_serves_head_view() -> Result<()> {
        let dir = TempDir::new("res-zoro-out");
        let path = dir.0.join("zoro-tied.gguf");
        write_gguf(
            &path,
            &[("general.architecture", Value::String("zoro".into()))],
            &[
                ("token_embd.weight".into(), rand(&[16, 32], 1), GgmlDType::Q8_0),
                ("output.weight".into(), rand(&[16, 32], 2), GgmlDType::Q8_0),
                ("output_norm.weight".into(), rand(&[32], 3), GgmlDType::F32),
            ],
        )?;
        let file = WeightFile::open(&path)?;
        file.set_row_view(HEAD_VIEW, "token_embd.weight", vec![0, 2, 4])?;
        assert_eq!(Group::Output.tensor_names(&file), vec!["output_norm.weight".to_string()]);
        assert_eq!(Group::Head.tensor_names(&file), vec![HEAD_VIEW.to_string()]);
        Ok(())
    }

    #[test]
    fn nv_sidecar_group_and_heap_bytes_and_budget_are_accounted() -> Result<()> {
        use super::super::bonsai::{write_safetensors_raw, BonsaiSidecar, RawStEntry};
        use candle_core::quantized::{encode_nvfp4_rows, encode_nvfp8_rows, NvfpPlanarLayout};

        let dir = TempDir::new("res-nv-sidecar");
        let gpath = dir.0.join("nv-empty-linears.gguf");
        // 본체 GGUF 에는 blk.0 정규화만 두고 모든 선형 가중치는 NV 사이드카에 둡니다.
        write_gguf(
            &gpath,
            &[("general.architecture", Value::String("zoro".into()))],
            &[
                ("blk.0.attn_norm.weight".into(), rand(&[256], 1), GgmlDType::F32),
                ("output_norm.weight".into(), rand(&[256], 2), GgmlDType::F32),
            ],
        )?;

        let w_gate = det_normal(64 * 256, 11);
        let w_down = det_normal(32 * 256, 12);
        let p8 = encode_nvfp8_rows(&w_gate, 256, None)?;
        let p4 = encode_nvfp4_rows(&w_down, 256, None)?;
        let to_le = |xs: &[f32]| -> Vec<u8> {
            xs.iter().flat_map(|f| f.to_le_bytes()).collect()
        };
        let p8_s2 = to_le(&p8.rscale);
        let p4_s2 = to_le(&p4.rscale);
        let spath = dir.0.join("nv-sidecar.safetensors");
        write_safetensors_raw(
            &spath,
            &[
                RawStEntry {
                    name: "blk.0.ffn_gate.weight.weight_packed",
                    dtype: "F8_E4M3",
                    shape: vec![64, 256],
                    bytes: &p8.qdata,
                },
                RawStEntry {
                    name: "blk.0.ffn_gate.weight.weight_scale_2",
                    dtype: "F32",
                    shape: vec![64],
                    bytes: &p8_s2,
                },
                RawStEntry {
                    name: "blk.0.ffn_down.weight.weight_packed",
                    dtype: "U8",
                    shape: vec![32, 128],
                    bytes: &p4.qdata,
                },
                RawStEntry {
                    name: "blk.0.ffn_down.weight.weight_scale",
                    dtype: "F8_E4M3",
                    shape: vec![32, 16],
                    bytes: p4.bscale.as_deref().unwrap(),
                },
                RawStEntry {
                    name: "blk.0.ffn_down.weight.weight_scale_2",
                    dtype: "F32",
                    shape: vec![32],
                    bytes: &p4_s2,
                },
            ],
        )?;

        let file = Arc::new(WeightFile::open(&gpath)?);
        let sc = Arc::new(BonsaiSidecar::open(&spath)?);
        let spec = ModelSpec::new(ModelId::Zoro, file).with_sidecar(sc);

        let norm_bytes = (256 * 4) as u64;
        let expected_nv8 = NvfpPlanarLayout::nvfp8(64, 256)?.total_bytes as u64;
        let expected_nv4 = NvfpPlanarLayout::nvfp4(32, 256)?.total_bytes as u64;
        let expected_total = norm_bytes + expected_nv8 + expected_nv4;

        assert_eq!(
            spec_group_bytes(&spec, Group::blocks(0..1), &Device::Cpu)?,
            expected_total,
            "GGUF 선형층이 비어 있어도 NV 사이드카 바이트가 정확히 합산되어야 합니다"
        );
        // CPU 힙은 0 이지만 Budget 검사는 spec_group_bytes 로 작동합니다.
        let mut small_res = Residency::new(Device::Cpu, Budget::bytes(norm_bytes + 512));
        let err = small_res
            .enter(&spec, &phase("b0", &[Group::blocks(0..1)]))
            .err()
            .expect("사이드카 포함 크기가 예산을 넘어야 합니다");
        let over = err.downcast_ref::<OverBudget>().expect("OverBudget 형식");
        assert_eq!(over.need, expected_total);

        let mut res = Residency::new(Device::Cpu, Budget::bytes(expected_total));
        let h = res.enter(&spec, &phase("b0", &[Group::blocks(0..1)]))?;
        assert_eq!(h[0].device_bytes(), expected_total);
        let x = rand(&[2, 256], 99);
        assert_eq!(h[0].linear("blk.0.ffn_gate.weight", &x)?.dims(), &[2, 64]);
        assert_eq!(h[0].linear("blk.0.ffn_down.weight", &x)?.dims(), &[2, 32]);
        drop(h);

        #[cfg(feature = "cuda")]
        if let Ok(cuda_dev) = Device::new_cuda(0) {
            assert_eq!(
                spec_heap_bytes(&spec, Group::blocks(0..1), &cuda_dev)?,
                expected_total,
                "CUDA spec_heap_bytes 는 NV 사이드카 VRAM 크기를 포함해야 합니다"
            );
        }
        Ok(())
    }

    #[test]
    fn lora_overlay_matches_premerged_linear_and_swiglu() -> Result<()> {
        let dir = TempDir::new("res-lora-overlay");
        let path = dir.0.join("zoro-base.gguf");
        let w_gate = rand(&[64, 32], 101);
        let w_up = rand(&[64, 32], 102);
        write_gguf(
            &path,
            &[("general.architecture", Value::String("zoro".into()))],
            &[
                ("blk.31.ffn_gate.weight".into(), w_gate.clone(), GgmlDType::F32),
                ("blk.31.ffn_up.weight".into(), w_up.clone(), GgmlDType::F32),
            ],
        )?;
        let a_g = det_normal(2 * 32, 201);
        let b_g = det_normal(64 * 2, 202);
        let a_u = det_normal(2 * 32, 203);
        let b_u = det_normal(64 * 2, 204);
        let lora_path = dir.0.join("ko-lora.safetensors");
        super::super::lora::testing::write_lora_st(
            &lora_path,
            &[
                ("blk.31.ffn_gate.weight.lora_a", vec![2, 32], a_g.clone(), "F32"),
                ("blk.31.ffn_gate.weight.lora_b", vec![64, 2], b_g.clone(), "F32"),
                ("blk.31.ffn_gate.weight.lora_scale", vec![1], vec![2.0], "F32"),
                ("blk.31.ffn_up.weight.lora_a", vec![2, 32], a_u.clone(), "F32"),
                ("blk.31.ffn_up.weight.lora_b", vec![64, 2], b_u.clone(), "F32"),
                ("blk.31.ffn_up.weight.lora_scale", vec![1], vec![2.0], "F32"),
            ],
        );
        let file = Arc::new(WeightFile::open(&path)?);
        let lora = Arc::new(super::super::lora::LoraOverlay::open(&lora_path)?);
        let spec = ModelSpec::new(ModelId::Zoro, file).with_lora(lora);
        let mut res = Residency::new(Device::Cpu, Budget::unlimited());
        let h = res.enter(&spec, &phase("b31", &[Group::blocks(31..32)]))?;

        let x = rand(&[3, 32], 301);
        let out_swiglu = h[0].fused_gate_up_silu("blk.31.ffn_gate.weight", "blk.31.ffn_up.weight", &x)?;

        let wg_eff = (w_gate
            + (Tensor::from_vec(b_g, (64, 2), &Device::Cpu)?
                .matmul(&Tensor::from_vec(a_g, (2, 32), &Device::Cpu)?)?
                * 2.0)?)?;
        let wu_eff = (w_up
            + (Tensor::from_vec(b_u, (64, 2), &Device::Cpu)?
                .matmul(&Tensor::from_vec(a_u, (2, 32), &Device::Cpu)?)?
                * 2.0)?)?;
        let ref_gate = x.matmul(&wg_eff.t()?)?;
        let ref_up = x.matmul(&wu_eff.t()?)?;
        let ref_out = (candle_nn::ops::silu(&ref_gate)? * ref_up)?;
        let diff = (out_swiglu - ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "LoRA SwiGLU mismatch: {diff}");
        Ok(())
    }
}
