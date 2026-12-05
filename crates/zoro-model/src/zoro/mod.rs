//! zoro(Zoro-1) 백본: 텍스트 순전파를 직접 구현했습니다 (다른 구현을 가져오지 않았습니다).
//!
//! - `config`: GGUF 메타데이터에서 읽는 구조 값
//! - `ops`: 게이트 델타 규칙 선형 주의 (RMSNorm · RoPE · 인과 주의는 `ai::attention`)
//! - `model`: 층 순전파와 단계별 가중치 사용 (`ai::residency`)
//!
//! [`ZoroBackbone`] 이 `ai::pointer::Backbone` 을 구현하고, [`open_decision_model`] 이 `jev_head` 와 묶어 `DecisionModel` 을 만듭니다.
//! 글쓰기는 [`ZoroBackbone::write`] 입니다. 판단과 같은 몸통에 임베딩 표를 출력 투영으로 붙입니다 (명세의 듀얼 헤드).

pub mod config;
pub mod model;
pub mod ops;
#[doc(hidden)]
pub mod reference;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use serde_json::json;

use self::model::{rows_to_host, AudioSlot, GenerateOptions, StreamMode, ZoroModel};
use crate::av_bridge::AvBridge;
use crate::fisher_stem::FisherStem;
use crate::jev_head::JevHead;
use crate::pointer::{AudioSlotInput, Backbone, MultimodalInput, PointerHidden, PointerModel, PointerPrompt};
use crate::writer::{through_last_sentence, TextWriter};
use zoro_runtime::gguf_model::{load_active, load_active_on};
use zoro_runtime::residency::{Requant, SharedResidency};
use zoro_runtime::speculative::{BlockDiffusion, Speculation};
use zoro_runtime::tokenizer::{token_covering, ModelTokenizer};
use zoro_runtime::trace;
use zoro_runtime::weights::WeightFile;

pub use config::{LayerKind, ZoroConfig};

/// 글쓰기의 추측을 `마스크:탐색:폭` 으로 정하는 환경 변수. `0:0:0` 이면 한 토큰씩 읽습니다.
pub const SPECULATION_ENV: &str = "ZOROGRAVITY_ZORO_SPECULATION";
/// 런타임 LoRA 어댑터 파일 경로 환경 변수 (`*.lora_a`, `*.lora_b`)
pub const LORA_ENV: &str = "ZOROGRAVITY_LORA";
/// 자연스러운 한국어 구어체 응답용 기본 시스템 지시문 (`write_colloquial`)
pub const COLLOQUIAL_KO_SYSTEM: &str = "한국어로 자연스럽고 친근한 구어체(~해요, ~거든요, ~잖아요, ~네요)로 분명하게 답하세요. 사실과 수치는 정확하게 지키고 번역투는 쓰지 마세요.";
/// 끝 토큰 (`<|im_end|>`, `<|endoftext|>`)
const STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];
/// 생각 구간을 비워 바로 답하게 하는 어시스턴트 머리말 (모델의 채팅 템플릿에서 `enable_thinking=false` 일 때의 형태)
pub const ANSWER_START: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// `마스크:탐색:폭` 형식의 추측 설정을 읽습니다.
pub fn parse_speculation(text: &str) -> Result<Speculation> {
    let mut parts = text.trim().split(':').map(str::parse::<usize>);
    let mut next = || parts.next().and_then(|v| v.ok());
    let parsed = (|| Some(Speculation { masks: next()?, lookup: next()?, width: next()? }))();
    parsed.with_context(|| format!("{SPECULATION_ENV}={text:?}: `마스크:탐색:폭` 형식의 정수여야 합니다"))
}

/// 판단 · 글쓰기 프롬프트를 남길 폴더 (`pointer.jsonl` · `writer.jsonl`). 양자화 배분을 같은 입력으로 다시 잴 때 씁니다
/// (`examples/quant_screen.rs zoro`). 합성 데이터 측정 전용이라 앱은 켜지 않습니다.
pub const DUMP_ENV: &str = "ZOROGRAVITY_ZORO_DUMP";

fn dump(kind: &str, row: serde_json::Value) {
    let Some(dir) = zoro_runtime::env::var_os("ZORO_DUMP").filter(|v| !v.is_empty()) else { return };
    let path = std::path::PathBuf::from(dir).join(format!("{kind}.jsonl"));
    let line = format!("{row}\n");
    let write = || -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        use std::io::Write;
        std::fs::OpenOptions::new().create(true).append(true).open(&path)?.write_all(line.as_bytes())
    };
    if let Err(e) = write() {
        eprintln!("{} {} 에 남기지 못했습니다: {e}", zoro_runtime::env::tag("ZORO"), path.display());
    }
}

/// 모델이 쓴 글
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    pub text: String,
    pub tokens: usize,
    /// 끝 토큰까지 썼는가 (아니면 길이 제한이나 반복으로 멈춤)
    pub finished: bool,
    pub min_confidence: f32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// 순전파 횟수
    pub reads: usize,
    /// 검증에 넘긴 후보 수와 그중 채택한 수
    pub drafted: usize,
    pub accepted: usize,
}

pub struct ZoroBackbone {
    model: ZoroModel,
    tokenizer: ModelTokenizer,
    /// 글쓰기에 쓰는 추측의 양
    speculation: Speculation,
    /// CPU 상주 음향 · 진동 스템 (`fisher_stem.safetensors`, 선택)
    fisher: Option<Arc<FisherStem>>,
    /// 오디오 · 진동 → Zoro-1 소프트 토큰 브리지 + 256d 선행 프로브 (`zoro_av_bridge.safetensors`, 선택)
    av_bridge: Option<Arc<AvBridge>>,
    /// 생성 하나(출력 투영 다시 자르기 → 생성)를 통째로 묶는 잠금. 글쓰기(writer)와 문서 판독(reader)이 이 백본 하나를 나눠 쓰는데
    /// (`SharedBackbone`), 투영은 모델 안의 공유 상태라 둘이 겹치면 한쪽이 자른 행으로 다른 쪽이 생성하고, 상주 관리자가 올린 행과
    /// 행 번호표가 어긋날 수 있었습니다. GPU 는 어차피 한 번에 생성 하나를 돌립니다.
    run: std::sync::Mutex<()>,
}

impl ZoroBackbone {
    /// `model_dir/active.json` 이 가리키는 GGUF 와 `model_dir/tokenizer.json` 을 엽니다. 가중치는 여기서 올리지 않고,
    /// 첫 판단에서 필요한 묶음만 올라옵니다. 장치가 K 형식을 장치에서 곱하고 피라미드 파일이 있으면 그 파일입니다 (`ai::pyramid`).
    pub fn open(model_dir: &Path, residency: SharedResidency) -> Result<Self> {
        Self::open_with(model_dir, residency, StreamMode::from_env()?)
    }

    pub fn open_with(model_dir: &Path, residency: SharedResidency, mode: StreamMode) -> Result<Self> {
        Self::open_variant(model_dir, residency, mode, false)
    }

    /// `q8_only` 면 피라미드 파일이 있어도 q8 파일을 엽니다 (측정의 기준).
    pub fn open_variant(model_dir: &Path, residency: SharedResidency, mode: StreamMode, q8_only: bool) -> Result<Self> {
        let device = residency.lock().unwrap_or_else(|p| p.into_inner()).device().clone();
        let active = if q8_only { load_active(model_dir)? } else { load_active_on(model_dir, &device)? };
        if active.architecture != "zoro" {
            bail!("zoro 모델 폴더가 아닙니다: {} ({})", model_dir.display(), active.architecture);
        }
        Self::open_paths_with_sidecar(
            model_dir,
            &active.path,
            active.mmproj.as_deref(),
            active.sidecar.as_deref(),
            residency,
            mode,
        )
    }

    /// 명시적 GGUF · mmproj · sidecar 경로로 Zoro 백본을 엽니다 (검증/벤치마크용).
    pub fn open_paths_with_sidecar(
        model_dir: &Path,
        path: &Path,
        mmproj: Option<&Path>,
        sidecar_path: Option<&Path>,
        residency: SharedResidency,
        mode: StreamMode,
    ) -> Result<Self> {
        let file = Arc::new(WeightFile::open(path)?);
        let sidecar = sidecar_path
            .filter(|p| p.exists())
            .map(zoro_runtime::bonsai::BonsaiSidecar::open)
            .transpose()?
            .map(Arc::new);
        let tokenizer = ModelTokenizer::from_file(&model_dir.join("tokenizer.json"))?;
        // GGUF 에 없으면 모델 폴더의 설정을 씁니다 (예전에 변환한 파일).
        let diffusion = BlockDiffusion::resolve(&file, model_dir)?;
        let mut model = ZoroModel::new_with_sidecar(file, sidecar, residency, mode)?.with_diffusion(diffusion)?.with_trim(&tokenizer)?;
        if let Some(mm) = mmproj.filter(|p| p.exists()) {
            // 매핑만 합니다. 비전 단계가 없으면 이 파일의 텐서는 읽지 않습니다.
            model = model.with_mmproj(Arc::new(WeightFile::open(mm)?));
        }
        if let Some(lora_path) = zoro_runtime::env::var("LORA").filter(|s| !s.trim().is_empty()) {
            let lora = Arc::new(zoro_runtime::lora::LoraOverlay::open(Path::new(&lora_path))?);
            model = model.with_lora(lora)?;
        }
        model.announce();
        let speculation = match zoro_runtime::env::var("ZORO_SPECULATION").ok_or(()) {
            Ok(v) => parse_speculation(&v)?,
            Err(_) => model.default_speculation(),
        };
        let fisher = {
            let p = model_dir.join("fisher_stem.safetensors");
            if p.is_file() {
                match FisherStem::from_safetensors(&p) {
                    Ok(s) => Some(Arc::new(s)),
                    Err(e) => {
                        eprintln!("[ZORO-AV] fisher_stem 을 열지 못해 텍스트 전용으로 둡니다: {e:#}");
                        None
                    }
                }
            } else {
                None
            }
        };
        let av_bridge = {
            let p = model_dir.join("zoro_av_bridge.safetensors");
            if p.is_file() {
                match AvBridge::from_safetensors(&p) {
                    Ok(b) => Some(Arc::new(b)),
                    Err(e) => {
                        eprintln!("[ZORO-AV] zoro_av_bridge 를 열지 못해 텍스트 전용으로 둡니다: {e:#}");
                        None
                    }
                }
            } else {
                None
            }
        };
        Ok(Self { model, tokenizer, speculation, fisher, av_bridge, run: std::sync::Mutex::new(()) })
    }

    pub fn with_fisher_stem(mut self, fisher: Arc<FisherStem>) -> Self {
        self.fisher = Some(fisher);
        self
    }

    pub fn with_av_bridge(mut self, bridge: Arc<AvBridge>) -> Self {
        self.av_bridge = Some(bridge);
        self
    }

    pub fn fisher_stem(&self) -> Option<&Arc<FisherStem>> {
        self.fisher.as_ref()
    }

    pub fn av_bridge(&self) -> Option<&Arc<AvBridge>> {
        self.av_bridge.as_ref()
    }

    fn prepare_audio_soft_tokens(&self, audio: &AudioSlotInput) -> Option<(Tensor, usize)> {
        let (fisher, bridge) = (self.fisher.as_ref()?, self.av_bridge.as_ref()?);
        let cur = match fisher.encode_waveform(&audio.samples, audio.sample_rate, audio.band_range) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ZORO-AV] FISHER 인코딩 실패 → 텍스트 전용 폴백: {e:#}");
                return None;
            }
        };
        let bridge_out = match &audio.reference_samples {
            Some(ref_samples) => match fisher.encode_waveform(ref_samples, audio.sample_rate, audio.band_range) {
                Ok(prev) => bridge.encode_pair(&prev.band_features, &cur.band_features),
                Err(e) => {
                    eprintln!("[ZORO-AV] 기준 오디오 인코딩 실패 → 현재 창만 사용: {e:#}");
                    bridge.encode_bands(&cur.band_features, 0)
                }
            },
            None => bridge.encode_bands(&cur.band_features, 0),
        };
        let out = match bridge_out {
            Ok(o) => o,
            Err(e) => {
                eprintln!("[ZORO-AV] 브리지 워치독 발동 → 텍스트 전용 폴백: {e:#}");
                return None;
            }
        };
        let hidden_dim = self.model.config().hidden;
        match Tensor::from_vec(out.soft_tokens, (out.num_tokens, hidden_dim), &Device::Cpu) {
            Ok(t) => Some((t, out.num_tokens)),
            Err(e) => {
                eprintln!("[ZORO-AV] 오디오 텐서 변환 실패 → 텍스트 전용 폴백: {e:#}");
                None
            }
        }
    }

    fn lock_run(&self) -> std::sync::MutexGuard<'_, ()> {
        self.run.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn model(&self) -> &ZoroModel {
        &self.model
    }

    /// 올릴 때 이 배분으로 다시 양자화합니다 (정밀도 배분 측정용).
    pub fn with_requant(mut self, label: impl Into<String>, requant: Requant) -> Self {
        self.model = self.model.with_requant(label, requant);
        self
    }

    /// 다시 양자화할 때 이 중요도 행렬을 씁니다.
    pub fn with_imatrix(mut self, imatrix: Arc<zoro_runtime::pyramid::Imatrix>) -> Self {
        self.model = self.model.with_imatrix(imatrix);
        self
    }

    /// 올릴 때 양자화하는 텐서의 재료를 이 원본 BF16 에서 읽습니다.
    pub fn with_original(mut self, original: Arc<zoro_runtime::original::Original>) -> Self {
        self.model = self.model.with_original(original);
        self
    }

    /// 런타임 LoRA 어댑터를 연결합니다.
    pub fn with_lora(mut self, lora: Arc<zoro_runtime::lora::LoraOverlay>) -> Result<Self> {
        self.model = self.model.with_lora(lora)?;
        Ok(self)
    }

    /// 이 백본이 연 양자화 (`q8` 또는 `pyramid:<배분>`, 측정 중이면 다시 양자화하는 배분 이름)
    pub fn quant(&self) -> String {
        let spec = self.model.spec();
        if !spec.variant().is_empty() {
            return format!("requant:{}", spec.variant());
        }
        spec.file.meta_str(zoro_runtime::pyramid::META_PLAN).map_or_else(|_| "q8".to_string(), |p| format!("pyramid:{p}"))
    }

    pub fn tokenizer(&self) -> &ModelTokenizer {
        &self.tokenizer
    }

    /// 문서 언어로 출력 투영을 다시 자릅니다 ([`ZoroModel::retrim`]).
    pub fn retrim(&self, langs: zoro_runtime::trim::Langs) -> Result<bool> {
        let _run = self.lock_run();
        self.model.retrim(&self.tokenizer, langs)
    }

    /// 지금 남긴 출력 투영 행 수
    pub fn head_rows(&self) -> usize {
        self.model.head_rows()
    }

    /// 지시문과 입력으로 글을 씁니다. 가장 확률이 높은 토큰만 고르므로 같은 입력이면 같은 글이 나옵니다.
    pub fn write(&self, system: &str, user: &str, max_tokens: usize) -> Result<Written> {
        self.write_with(system, user, max_tokens, self.speculation)
    }

    /// 친근하고 자연스러운 한국어 구어체 시스템 지시문으로 답을 씁니다.
    pub fn write_colloquial(&self, user: &str, max_tokens: usize) -> Result<Written> {
        self.write_with(COLLOQUIAL_KO_SYSTEM, user, max_tokens, self.speculation)
    }

    /// 이미 토크나이징된 프롬프트 ID 열로부터 이어서 생성합니다 (반-온폴리시 프리픽스 롤아웃 · 오프라인 평가용).
    pub fn generate_ids_with(&self, prompt_ids: &[u32], max_tokens: usize, speculation: Speculation) -> Result<model::GeneratedIds> {
        let _run = self.lock_run();
        if self.model.trim_auto() {
            let decoded = self.tokenizer.decode(prompt_ids).unwrap_or_default();
            self.model.retrim(&self.tokenizer, zoro_runtime::trim::Langs::of_document(&decoded))?;
        }
        let stop = STOP_TOKENS.iter().filter_map(|t| self.tokenizer.token_to_id(t)).collect();
        self.model.generate(prompt_ids, &GenerateOptions::new(max_tokens, stop).with_speculation(speculation))
    }

    /// 추측의 양을 정해서 씁니다. 얼마이든 글은 같고 시간만 달라집니다.
    pub fn write_with(&self, system: &str, user: &str, max_tokens: usize, speculation: Speculation) -> Result<Written> {
        let _run = self.lock_run();
        // 🌟 [DOC LANG] 텍스트 맥락: 쓰기 전에 지시문 · 입력 글로 언어를 정하고 그 언어의 행만 남깁니다 (`BLUEPRINT_TRIM_LANGS=auto`).
        if self.model.trim_auto() {
            self.model.retrim(&self.tokenizer, zoro_runtime::trim::Langs::of_document(&format!("{system}\n{user}")))?;
        }
        let prompt = format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n{ANSWER_START}");
        let ids = self.tokenizer.encode(&prompt)?.ids;
        let stop = STOP_TOKENS.iter().filter_map(|t| self.tokenizer.token_to_id(t)).collect();
        let out = self.model.generate(&ids, &GenerateOptions::new(max_tokens, stop).with_speculation(speculation))?;
        let text = self.tokenizer.decode(&out.tokens)?;
        dump("writer", json!({ "system": system, "user": user, "max_tokens": max_tokens, "prompt_ids": ids, "tokens": out.tokens, "text": text, "finished": out.finished, "quant": self.quant() }));
        if trace::enabled() {
            let shown = if trace::with_text() { text.as_str() } else { "" };
            // 지시문은 고정된 글이라 사건 내용이 없습니다. 입력은 남기지 않습니다.
            let detail = json!({ "system": system, "tokens": out.tokens.len(), "reads": out.reads, "drafted": out.drafted, "accepted": out.accepted, "text": shown });
            trace::record("zoro", "글쓰기", out.prefill_ms + out.decode_ms, detail);
        }
        Ok(Written {
            text,
            tokens: out.tokens.len(),
            finished: out.finished,
            min_confidence: out.confidences.iter().copied().fold(1.0, f32::min),
            prefill_ms: out.prefill_ms,
            decode_ms: out.decode_ms,
            reads: out.reads,
            drafted: out.drafted,
            accepted: out.accepted,
        })
    }
}

/// 이미지 판독 지시문 (다국어 문서 · 도면 조각을 그대로 옮겨 적기)
pub const TRANSCRIBE: &str = "Transcribe all text in this image exactly as it appears, in its original language, keeping line breaks. Output only the text.";

/// 이미지 한 장을 읽은 결과
#[derive(Debug, Clone, PartialEq)]
pub struct ImageReading {
    pub text: String,
    pub tokens: usize,
    pub finished: bool,
    pub min_confidence: f32,
    /// 언어 모델에 넣은 이미지 토큰 수 (2 × 2 병합 뒤)
    pub image_tokens: usize,
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

impl ZoroBackbone {
    /// 이미지 한 장을 읽고 `instruction` 대로 씁니다 (Zoro-1 비전: 다국어 문서 · 도면 판독, gocr 저신뢰 조각 대체 판독).
    /// 비전 단계(mmproj) → 비전을 내림 → 텍스트 블록 순서이고 (`ZoroModel::generate_with_image`), 판단 프롬프트와 달리 지시문 언어는 자유입니다.
    /// `max_pixels` 는 이미지 토큰 수를 묶는 화소 상한입니다 (`zoro::vision::MAX_PIXELS`).
    pub fn read_image(&self, image: &image::RgbImage, instruction: &str, max_tokens: usize, max_pixels: usize) -> Result<ImageReading> {
        self.read_images(std::slice::from_ref(image), instruction, max_tokens, max_pixels)?.pop().context("결과가 없습니다")
    }

    /// 이미지 여러 장을 같은 지시문으로 읽습니다. 비전 단계 한 번(모두 인코딩) → 비전을 내림 → 텍스트 블록 한 번 올려 차례로 씁니다.
    /// 🌟 [DOC LANG] 이미지 맥락은 언어를 미리 모르므로 `BLUEPRINT_TRIM_LANGS=auto` 면 첫 장을 12 개 언어의 행으로 읽고, 그 글에 라틴 밖
    /// 글자가 있으면 그 언어로 다시 잘라 나머지를 읽습니다 (한 문서의 조각들, [`zoro_runtime::trim::Langs::decisive`]).
    pub fn read_images(&self, images: &[image::RgbImage], instruction: &str, max_tokens: usize, max_pixels: usize) -> Result<Vec<ImageReading>> {
        let _run = self.lock_run();
        let auto = self.model.trim_auto();
        if auto {
            // 새 문서는 12 개 언어의 행으로 시작합니다 (앞 문서의 언어로 잘린 행을 이어 쓰지 않음, 이미지가 한 장이어도)
            self.model.retrim(&self.tokenizer, zoro_runtime::trim::Langs::all())?;
        }
        // 모든 이미지를 비전 단계 1회로 인코딩한 뒤 텍스트 블록을 올리고, 첫 장에서 문서 언어가 확정되면
        // 32개 텍스트 블록은 유지한 채 `Group::Head` 만 교체합니다.
        self.read_images_held(images, instruction, max_tokens, max_pixels, auto)
    }

    /// 지금의 출력 투영으로 읽습니다.
    pub fn read_images_now(&self, images: &[image::RgbImage], instruction: &str, max_tokens: usize, max_pixels: usize) -> Result<Vec<ImageReading>> {
        let _run = self.lock_run();
        self.read_images_held(images, instruction, max_tokens, max_pixels, false)
    }

    /// [`Self::read_images_now`] 의 본체 (생성 잠금을 쥔 쪽에서 부릅니다)
    fn read_images_held(&self, images: &[image::RgbImage], instruction: &str, max_tokens: usize, max_pixels: usize, auto_retrim: bool) -> Result<Vec<ImageReading>> {
        let cfg = self.model.vision_config()?;
        let pad = self.tokenizer.token_to_id("<|image_pad|>").context("토크나이저에 <|image_pad|> 가 없습니다")?;
        let head = self.tokenizer.encode("<|im_start|>user\n<|vision_start|>")?.ids;
        let tail = self.tokenizer.encode(&format!("<|vision_end|>{instruction}<|im_end|>\n{ANSWER_START}"))?.ids;
        let prepared_imgs: Vec<vision::VisionImage> = if images.len() > 1 {
            use rayon::prelude::*;
            images
                .par_iter()
                .map(|image| vision::prepare(image, &cfg, max_pixels))
                .collect::<Result<Vec<_>>>()?
        } else {
            images
                .iter()
                .map(|image| vision::prepare(image, &cfg, max_pixels))
                .collect::<Result<Vec<_>>>()?
        };
        let mut prepared = Vec::with_capacity(prepared_imgs.len());
        for p in prepared_imgs {
            let slot = model::ImageSlot { at: head.len(), rows: p.grid_h / cfg.merge, cols: p.grid_w / cfg.merge };
            let mut ids = head.clone();
            ids.extend(std::iter::repeat_n(pad, slot.tokens()));
            ids.extend_from_slice(&tail);
            prepared.push((ids, p, slot));
        }
        let stop = STOP_TOKENS.iter().filter_map(|t| self.tokenizer.token_to_id(t)).collect();
        let opts = GenerateOptions::new(max_tokens, stop).with_speculation(self.speculation);
        let items: Vec<(&[u32], &vision::VisionImage, model::ImageSlot)> = prepared.iter().map(|(ids, p, s)| (ids.as_slice(), p, *s)).collect();
        let outs = if auto_retrim && items.len() > 1 {
            self.model.generate_with_images_retrim(&items, &opts, Some(&self.tokenizer), |first| {
                let text = self.tokenizer.decode(&first.tokens)?;
                Ok(zoro_runtime::trim::Langs::decisive(&text))
            })?
        } else {
            self.model.generate_with_images(&items, &opts)?
        };
        outs.into_iter()
            .zip(&prepared)
            .map(|((out, vision_ms), (_, _, slot))| {
                let text = self.tokenizer.decode(&out.tokens)?;
                if trace::enabled() {
                    let shown = if trace::with_text() { text.as_str() } else { "" };
                    trace::record("zoro", "이미지 판독", vision_ms + out.prefill_ms + out.decode_ms, json!({ "image_tokens": slot.tokens(), "tokens": out.tokens.len(), "vision_ms": vision_ms, "text": shown }));
                }
                Ok(ImageReading {
                    text,
                    tokens: out.tokens.len(),
                    finished: out.finished,
                    min_confidence: out.confidences.iter().copied().fold(1.0, f32::min),
                    image_tokens: slot.tokens(),
                    vision_ms,
                    prefill_ms: out.prefill_ms,
                    decode_ms: out.decode_ms,
                })
            })
            .collect()
    }
}

impl Backbone for ZoroBackbone {
    fn encode(&self, prompt: &PointerPrompt) -> Result<PointerHidden> {
        let enc = self.tokenizer.encode(&prompt.text)?;
        let query = token_covering(&enc.offsets, prompt.query_byte)
            .with_context(|| format!("질의 위치(바이트 {})를 덮는 토큰이 없습니다", prompt.query_byte))?;
        let mut rows = vec![query];
        for (i, &b) in prompt.option_bytes.iter().enumerate() {
            rows.push(
                token_covering(&enc.offsets, b)
                    .with_context(|| format!("선택지 {i} 의 위치(바이트 {b})를 덮는 토큰이 없습니다"))?,
            );
        }
        let hidden = self.model.hidden_states(&enc.ids)?;
        let picked = rows_to_host(&hidden, &rows)?;
        dump("pointer", json!({ "text": prompt.text, "query_byte": prompt.query_byte, "option_bytes": prompt.option_bytes, "quant": self.quant() }));
        let expected_dim = self.model.config().hidden;
        if picked.iter().any(|r| r.len() != expected_dim) {
            bail!("은닉 차원이 {expected_dim} 이 아닙니다: {}", picked[0].len());
        }
        let mut it = picked.into_iter();
        let query = it.next().expect("질의 행");
        Ok(PointerHidden { query, options: it.flatten().collect() })
    }

    fn encode_multimodal(&self, prompt: &PointerPrompt, mm: &MultimodalInput) -> Result<(PointerHidden, bool)> {
        if mm.is_empty() {
            return Ok((self.encode(prompt)?, false));
        }
        let split = prompt.user_prefix_byte()?;
        let prefix_ids = self.tokenizer.encode(&prompt.text[..split])?.ids;
        let body_enc = self.tokenizer.encode(&prompt.text[split..])?;
        let body_query = token_covering(&body_enc.offsets, prompt.query_byte - split)
            .with_context(|| format!("질의 위치(바이트 {})를 덮는 토큰이 없습니다", prompt.query_byte))?;
        let mut body_opt_rows = Vec::with_capacity(prompt.option_bytes.len());
        for (i, &b) in prompt.option_bytes.iter().enumerate() {
            body_opt_rows.push(
                token_covering(&body_enc.offsets, b - split)
                    .with_context(|| format!("선택지 {i} 의 위치(바이트 {b})를 덮는 토큰이 없습니다"))?,
            );
        }

        let mut ids = prefix_ids;
        let prepared_vis = if let Some(vis) = &mm.vision {
            if let (Ok(cfg), Some(vs), Some(vpad), Some(ve)) = (
                self.model.vision_config(),
                self.tokenizer.token_to_id("<|vision_start|>"),
                self.tokenizer.token_to_id("<|image_pad|>"),
                self.tokenizer.token_to_id("<|vision_end|>"),
            ) {
                let vimg = vision::prepare(&vis.image, &cfg, vis.max_pixels)?;
                let slot = model::ImageSlot {
                    at: ids.len() + 1,
                    rows: vimg.grid_h / cfg.merge,
                    cols: vimg.grid_w / cfg.merge,
                };
                ids.push(vs);
                ids.extend(std::iter::repeat_n(vpad, slot.tokens()));
                ids.push(ve);
                Some((vimg, slot))
            } else {
                None
            }
        } else {
            None
        };

        let prepared_aud = if let Some(aud) = &mm.audio {
            if let (Some((tensor, n_tokens)), Some(as_id), Some(apad), Some(ae_id)) = (
                self.prepare_audio_soft_tokens(aud),
                self.tokenizer.token_to_id("<|audio_start|>"),
                self.tokenizer.token_to_id("<|audio_pad|>"),
                self.tokenizer.token_to_id("<|audio_end|>"),
            ) {
                let slot = AudioSlot { at: ids.len() + 1, tokens: n_tokens };
                ids.push(as_id);
                ids.extend(std::iter::repeat_n(apad, n_tokens));
                ids.push(ae_id);
                Some((tensor, slot))
            } else {
                None
            }
        } else {
            None
        };

        if prepared_vis.is_none() && prepared_aud.is_none() {
            return Ok((self.encode(prompt)?, false));
        }

        let body_start = ids.len();
        ids.extend_from_slice(&body_enc.ids);
        let mut rows = vec![body_start + body_query];
        for r in body_opt_rows {
            rows.push(body_start + r);
        }

        let hidden = self.model.hidden_states_multimodal(
            &ids,
            prepared_vis.as_ref().map(|(img, s)| (img, *s)),
            prepared_aud.as_ref().map(|(t, s)| (t, *s)),
        )?;
        let picked = rows_to_host(&hidden, &rows)?;
        let expected_dim = self.model.config().hidden;
        if picked.iter().any(|r| r.len() != expected_dim) {
            bail!("은닉 차원이 {expected_dim} 이 아닙니다: {}", picked[0].len());
        }
        let mut it = picked.into_iter();
        let query = it.next().expect("질의 행");
        Ok((PointerHidden { query, options: it.flatten().collect() }, true))
    }
}

impl TextWriter for ZoroBackbone {
    /// 길이 제한이나 반복으로 멈춘 글은 마지막으로 완성된 문장까지만 넘깁니다.
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Result<String> {
        let w = self.write(system, user, max_tokens)?;
        Ok(if w.finished { w.text } else { through_last_sentence(&w.text).to_string() })
    }
}

/// 판단과 글쓰기가 함께 쓰는 백본 (명세의 듀얼 헤드)
#[derive(Clone)]
pub struct SharedBackbone(pub Arc<ZoroBackbone>);

impl Backbone for SharedBackbone {
    fn encode(&self, prompt: &PointerPrompt) -> Result<PointerHidden> {
        self.0.encode(prompt)
    }

    fn encode_multimodal(&self, prompt: &PointerPrompt, mm: &MultimodalInput) -> Result<(PointerHidden, bool)> {
        self.0.encode_multimodal(prompt, mm)
    }
}

impl TextWriter for SharedBackbone {
    fn complete(&self, system: &str, user: &str, max_tokens: usize) -> Result<String> {
        self.0.complete(system, user, max_tokens)
    }
}

fn build_pointer_model(backbone: Box<dyn Backbone>, model_dir: &Path) -> Result<PointerModel> {
    let head = JevHead::from_safetensors(&model_dir.join("jev_head.safetensors"))?;
    let mut pm = PointerModel::new(backbone, head);
    let av_path = model_dir.join("jev_av_head.safetensors");
    if av_path.is_file() {
        match JevHead::from_safetensors_calibrated(&av_path) {
            Ok(av_head) => pm = pm.with_av_head(av_head),
            Err(e) => eprintln!("[ZORO-AV] jev_av_head 를 읽지 못해 기본 jev_head 로 둡니다: {e:#}"),
        }
    }
    Ok(pm)
}

/// 판단 모델과 글쓰기 모델을 한 백본으로 엽니다. 가중치는 쓸 때 단계별로 올라옵니다.
pub fn open_engine_models(model_dir: &Path, residency: SharedResidency) -> Result<(PointerModel, SharedBackbone)> {
    let backbone = SharedBackbone(Arc::new(ZoroBackbone::open(model_dir, residency)?));
    Ok((build_pointer_model(Box::new(backbone.clone()), model_dir)?, backbone))
}

/// zoro 백본과 `jev_head` 로 판단 모델을 만듭니다. `residency` 는 gocr 등 다른 모델과 공유해야 "한 번에 한 모델"이 지켜집니다.
pub fn open_decision_model(model_dir: &Path, residency: SharedResidency) -> Result<PointerModel> {
    let backbone = ZoroBackbone::open(model_dir, residency)?;
    build_pointer_model(Box::new(backbone), model_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zoro::reference::MiniZoro;
    use tokenizers::models::bpe::{Vocab, BPE};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{AddedToken, Tokenizer};
    use zoro_runtime::residency::{Budget, Residency};
    use zoro_runtime::weights::testing::TempDir;

    fn test_tokenizer() -> ModelTokenizer {
        let mut chars: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        chars.sort();
        let vocab: Vocab = chars.iter().enumerate().map(|(i, c)| (c.to_string(), i as u32)).collect();
        let specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|audio_start|>",
            "<|audio_pad|>",
            "<|audio_end|>",
        ];
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tk = Tokenizer::new(bpe);
        tk.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tk.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let added: Vec<AddedToken> = specials.iter().map(|s| AddedToken::from(*s, true)).collect();
        tk.add_special_tokens(added).unwrap();
        ModelTokenizer::from_tokenizer(tk)
    }

    fn vision_model_for_test(dir: &TempDir, res: SharedResidency) -> ZoroModel {
        let file = MiniZoro::new().write(dir, false).unwrap();
        let m = ZoroModel::new(file, res, StreamMode::Resident).unwrap();
        m.with_mmproj(vision::tiny_mmproj(dir, 64))
    }

    #[test]
    fn multimodal_prompt_shifts_option_rows_and_falls_back_cleanly() -> Result<()> {
        let dir = TempDir::new("zm-mm-backbone");
        let res = Residency::shared(Device::Cpu, Budget::unlimited());
        let m = vision_model_for_test(&dir, res);
        let tk = test_tokenizer();
        let backbone = ZoroBackbone {
            model: m,
            tokenizer: tk,
            speculation: Speculation::NONE,
            fisher: None,
            av_bridge: None,
            run: std::sync::Mutex::new(()),
        };
        let prompt = PointerPrompt::render_raw("sys", "task", &[("k", "v")], &["OPT_A", "OPT_B"]);
        let text_only = backbone.encode(&prompt)?;
        assert_eq!(text_only.query.len(), 64);
        assert_eq!(text_only.options.len(), 128);

        // Without sidecars, audio-only cleanly falls back to text-only (`used_mm = false`) and matches `encode`.
        let aud_only = MultimodalInput {
            vision: None,
            audio: Some(AudioSlotInput {
                samples: vec![0.1; 1000],
                sample_rate: 100_000,
                band_range: None,
                reference_samples: None,
            }),
        };
        let (fb, used_mm) = backbone.encode_multimodal(&prompt, &aud_only)?;
        assert!(!used_mm);
        assert_eq!(fb, text_only);

        // With vision image (`mmproj` present), `used_mm = true` and output dim matches.
        let mut img = image::RgbImage::new(8, 8);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 20) as u8, (y * 10) as u8, 50]);
        }
        let vis_mm = MultimodalInput {
            vision: Some(crate::pointer::VisionSlotInput { image: img, max_pixels: 64 }),
            audio: None,
        };
        let (vh, used_v) = backbone.encode_multimodal(&prompt, &vis_mm)?;
        assert!(used_v);
        assert_eq!(vh.query.len(), 64);
        assert_eq!(vh.options.len(), 128);
        assert_ne!(vh.query, text_only.query);
        Ok(())
    }
}
