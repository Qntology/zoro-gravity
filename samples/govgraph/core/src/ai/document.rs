//! 문서 한 장 읽기: 기울기 보정 → GravityOCR-KO CogViT+GLM-SigLiT 크롭 계획 → GravityOCR-KO 조각 인식 (Stage 1 ~ 3).
//!
//! 단계마다 필요한 가중치만 올라옵니다. GravityOCR-KO 비전 → (내림) → GravityOCR-KO 언어 순서이고,
//! 모델 전환은 상주 관리자가 맡습니다. 시각 앵커 파일이 없으면 버리는 조각 없이 잉크 조각을 모두 읽습니다.
//!
//! 여러 장은 [`DocumentReader::read_pages`] 로 함께 읽어야 합니다. 모델을 장마다 오가지 않고 단계마다 한 번만 올립니다.
//! 픽셀 계산은 페이지 · 조각 단위로 병렬이고, 모델 계산은 한 번에 한 묶음입니다.

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Result};
use image::imageops::{resize, FilterType};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use serde_json::json;

use super::gocr::image::{prepare_ocr_crop as gocr_prepare_ocr, OcrTask};
use super::gocr::siglit::{SiglitHead, DEFAULT_SCAN_PATCHES, SIGLIT_HEAD_FILE};
use super::gocr::{open as open_gocr, GocrEngine, GocrInput, OcrOutput, Strategy, EARLY_EXIT, TEXT_PROMPT};
use super::prepare::find_bundled_asset;
use super::residency::SharedResidency;
use super::siglip2::ink::{deskew, estimate_skew, Bbox, InkPage};
use super::siglip2::plan::{plan_page, plan_unfiltered, CropKind, CropPlan, PagePlan, PlanParams, Scores};
use super::siglip2::probe::ProbeBank;
use super::trace;

/// 시각 앵커 파일 이름 (`GravityOCR-KO` 모델 폴더 안)
pub const PROBE_FILE: &str = "crop_probe.bin";
const TABLE_PROMPT: &str = "Table Recognition:";
/// 조각 하나에서 읽을 최대 토큰 수
const MAX_TOKENS: usize = 1024;
const GOCR_PATCH: usize = 14;
const GOCR_MERGE: usize = 2;

/// 조각 하나를 읽은 결과
#[derive(Debug, Clone, PartialEq)]
pub struct CropReading {
    pub kind: CropKind,
    /// 곧게 편 페이지의 좌표
    pub bbox: Bbox,
    pub output: OcrOutput,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Timings {
    pub layout_ms: f64,
    pub siglip2_ms: f64,
    pub ocr_ms: f64,
}

#[derive(Debug, Clone)]
pub struct PageReading {
    /// 곧게 펴려고 돌린 각도 (도)
    pub skew: f32,
    pub plan: PagePlan,
    pub crops: Vec<CropReading>,
    pub timings: Timings,
}

/// 읽는 방식
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadOptions {
    pub plan: PlanParams,
    /// 입력란도 표 프롬프트로 읽습니다. 항목과 값이 칸으로 묶여 나오고, 값을 건너뛰는 일이 줄어듭니다.
    pub forms_as_tables: bool,
    /// 사전 감지한 문서 언어 힌트 (`Some` 이면 첫 조각 전체 어휘 판독 · 출력 투영 재적재를 건너뜁니다)
    pub lang_hint: Option<zorogravity_ai::zoro_runtime::trim::Langs>,
    /// 저신뢰·조기중단 조각을 `1.6x` 업스케일로 1회 일괄 재시도합니다.
    pub adaptive_retry: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self { plan: PlanParams::default(), forms_as_tables: true, lang_hint: None, adaptive_retry: true }
    }
}

fn needs_adaptive_retry(kind: CropKind, output: &OcrOutput, upscale: f32) -> bool {
    kind != CropKind::Sign
        && upscale < 1.59
        && (output.halted
            || output.truncated
            || output.text.trim().is_empty()
            || (output.min_confidence < 0.45 && output.mean_confidence < 0.78))
}

fn retry_is_better(orig: &OcrOutput, retry: &OcrOutput) -> bool {
    !retry.halted
        && !retry.text.trim().is_empty()
        && (orig.halted
            || orig.truncated
            || orig.text.trim().is_empty()
            || retry.mean_confidence > orig.mean_confidence + 0.02)
}

pub struct DocumentReader {
    siglit: Option<SiglitHead>,
    probes: Option<ProbeBank>,
    gocr: GocrEngine,
    options: ReadOptions,
}

/// 이미지의 상자를 잘라 배율만큼 키웁니다.
pub fn cut(img: &RgbImage, (x0, y0, x1, y1): Bbox, upscale: f32) -> RgbImage {
    let piece = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
    if upscale <= 1.01 {
        return piece;
    }
    let (w, h) = (((x1 - x0) as f32 * upscale).round() as u32, ((y1 - y0) as f32 * upscale).round() as u32);
    resize(&piece, w.max(1), h.max(1), FilterType::Lanczos3)
}

fn gray_of(img: &RgbImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y).0;
        image::Luma([((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8])
    })
}

pub use super::resolve_ocr_dir;

impl DocumentReader {
    /// `models_dir` 아래의 OCR 백본(`GravityOCR-KO` / `gocr` → `GravityOCR`)을 엽니다. 가중치는 읽을 때 단계별로 올라옵니다.
    pub fn open(models_dir: &Path, residency: SharedResidency) -> Result<Self> {
        let dir = resolve_ocr_dir(models_dir);
        let siglit_path = dir.join(SIGLIT_HEAD_FILE);
        let siglit = if siglit_path.exists() { Some(siglit_path) } else { find_bundled_asset(SIGLIT_HEAD_FILE) }
            .map(|p| SiglitHead::from_file(&p))
            .transpose()?;
        let probe_path = dir.join(PROBE_FILE);
        let probes = if probe_path.exists() { Some(probe_path) } else { find_bundled_asset(PROBE_FILE) }
            .map(|p| ProbeBank::from_file(&p))
            .transpose()?;
        let gocr = open_gocr(&dir, residency, MAX_TOKENS, Strategy::Speculative { early_exit: Some(EARLY_EXIT) })?;
        Ok(Self { siglit, probes, gocr, options: ReadOptions::default() })
    }

    pub fn with_options(mut self, options: ReadOptions) -> Self {
        self.options = options;
        self
    }

    /// 페이지를 곧게 펴고 읽을 조각을 정합니다. `GravityOCR-KO` 비전 타워 + `GLM-SigLiT` 헤드만 씁니다.
    pub fn plan(&self, page: &RgbImage) -> Result<(RgbImage, f32, PagePlan, Timings)> {
        self.plan_pages(std::slice::from_ref(page))?.pop().ok_or_else(|| anyhow!("페이지 결과가 없습니다"))
    }

    /// 픽셀 계산은 페이지마다 병렬로 하고, GravityOCR-KO 는 격자가 같은 페이지를 묶어 한 번만 올려 계산합니다.
    fn plan_pages(&self, pages: &[RgbImage]) -> Result<Vec<(RgbImage, f32, PagePlan, Timings)>> {
        let t = Instant::now();
        let straight: Vec<(RgbImage, f32, InkPage)> = pages
            .par_iter()
            .map(|page| {
                let skew = estimate_skew(&gray_of(page));
                let image = deskew(page, skew);
                let ink = InkPage::new(&gray_of(&image));
                (image, skew, ink)
            })
            .collect();
        let per_page = |t: Instant| t.elapsed().as_secs_f64() * 1e3 / pages.len().max(1) as f64;
        let layout_ms = per_page(t);
        trace::record("규칙", "기울기 보정 · 잉크 분석", t.elapsed().as_secs_f64() * 1e3, json!({ "pages": pages.len() }));

        let Some(bank) = &self.probes else {
            let plan = |(image, skew, ink): (RgbImage, f32, InkPage)| {
                let plan = plan_unfiltered(&ink, &self.options.plan);
                (image, skew, plan, Timings { layout_ms, ..Timings::default() })
            };
            return Ok(straight.into_iter().map(plan).collect());
        };
        let t = Instant::now();
        let max_patches = self.siglit.as_ref().map_or(DEFAULT_SCAN_PATCHES, |h| h.config().default_max_patches);
        let refs: Vec<&RgbImage> = straight.iter().map(|(image, ..)| image).collect();
        let grids = self.gocr.encode_vision_grids(&refs, max_patches, self.siglit.as_ref())?;
        let siglip2_ms = per_page(t);
        trace::record("GravityOCR-KO", "패치 특징 (GLM-SigLiT)", t.elapsed().as_secs_f64() * 1e3, json!({ "pages": pages.len(), "patches": grids.iter().map(|g| g.len()).sum::<usize>() }));
        let t = Instant::now();
        let planned: Vec<(RgbImage, f32, PagePlan)> = straight
            .into_par_iter()
            .zip(grids)
            .map(|((image, skew, ink), grid)| Ok((image, skew, plan_page(&ink, &Scores::new(bank, &grid)?, &self.options.plan))))
            .collect::<Result<_>>()?;
        let layout_ms = layout_ms + per_page(t);
        if trace::enabled() {
            let pages: Vec<_> = planned
                .iter()
                .map(|(_, skew, plan)| json!({ "skew": skew, "crops": plan.crops.iter().map(|c| json!({ "kind": c.kind.name(), "bbox": [c.bbox.0, c.bbox.1, c.bbox.2, c.bbox.3] })).collect::<Vec<_>>() }))
                .collect();
            trace::record("규칙", "조각 계획", t.elapsed().as_secs_f64() * 1e3, json!({ "pages": pages }));
        }
        Ok(planned.into_iter().map(|(image, skew, plan)| (image, skew, plan, Timings { layout_ms, siglip2_ms, ocr_ms: 0.0 })).collect())
    }

    fn prompt_of(&self, kind: CropKind) -> &'static str {
        match kind {
            CropKind::Table => TABLE_PROMPT,
            CropKind::Form if self.options.forms_as_tables => TABLE_PROMPT,
            _ => TEXT_PROMPT,
        }
    }

    pub fn read(&self, page: &RgbImage) -> Result<PageReading> {
        let mut out = self.read_pages(std::slice::from_ref(page))?;
        out.pop().ok_or_else(|| anyhow!("페이지 결과가 없습니다"))
    }

    /// 페이지들을 읽습니다. 모델을 페이지마다 오가지 않도록 계획을 모두 세운 뒤 조각을 한꺼번에 읽습니다.
    /// 서명 조각은 글자로 읽지 않고 좌표만 계획에 남깁니다.
    pub fn read_pages(&self, pages: &[RgbImage]) -> Result<Vec<PageReading>> {
        let planned = self.plan_pages(pages)?;
        let t = Instant::now();
        let crops: Vec<(&RgbImage, &CropPlan)> = planned.iter().flat_map(|(straight, _, plan, _)| plan.crops.iter().filter(|c| c.kind != CropKind::Sign).map(move |c| (straight, c))).collect();
        let task_of = |kind: CropKind| match kind {
            CropKind::Table => OcrTask::Table,
            CropKind::Form if self.options.forms_as_tables => OcrTask::Table,
            _ => OcrTask::Text,
        };
        let inputs: Vec<GocrInput> = crops
            .par_iter()
            .map(|(straight, c)| {
                Ok(GocrInput::new(gocr_prepare_ocr(&cut(straight, c.bbox, c.upscale), GOCR_PATCH, GOCR_MERGE, task_of(c.kind))?, self.prompt_of(c.kind)))
            })
            .collect::<Result<_>>()?;
        let hint = if self.options.lang_hint.is_some() || pages.len() <= 1 {
            self.options.lang_hint
        } else {
            Some(zorogravity_ai::zoro_runtime::trim::Langs::all())
        };
        let mut outputs = self.gocr.recognize_document_with_hint(&inputs, hint)?;
        if self.options.adaptive_retry {
            let retry_idxs: Vec<usize> = outputs
                .iter()
                .zip(&crops)
                .enumerate()
                .filter(|(_, (o, (_, c)))| needs_adaptive_retry(c.kind, o, c.upscale))
                .map(|(i, _)| i)
                .collect();
            if !retry_idxs.is_empty() {
                let retry_inputs: Vec<GocrInput> = retry_idxs
                    .par_iter()
                    .map(|&i| {
                        let (straight, c) = crops[i];
                        let next_scale = (c.upscale * 1.6).min(2.0);
                        Ok(GocrInput::new(
                            gocr_prepare_ocr(&cut(straight, c.bbox, next_scale), GOCR_PATCH, GOCR_MERGE, task_of(c.kind))?,
                            self.prompt_of(c.kind),
                        ))
                    })
                    .collect::<Result<_>>()?;
                let retried = self.gocr.recognize(&retry_inputs)?;
                for (&i, r) in retry_idxs.iter().zip(retried) {
                    if retry_is_better(&outputs[i], &r) {
                        outputs[i] = r;
                    }
                }
            }
        }
        let ocr_ms = t.elapsed().as_secs_f64() * 1e3 / pages.len().max(1) as f64;
        if trace::enabled() {
            let texts: Vec<_> = if trace::with_text() { outputs.iter().map(|o| json!({ "text": o.text, "conf": o.min_confidence })).collect() } else { Vec::new() };
            let detail = json!({
                "crops": outputs.len(),
                "tokens": outputs.iter().map(|o| o.tokens.len()).sum::<usize>(),
                "image_tokens": outputs.iter().map(|o| o.image_tokens).sum::<usize>(),
                "drafts": outputs.iter().map(|o| o.drafts).sum::<usize>(),
                "verifies": outputs.iter().map(|o| o.verifies).sum::<usize>(),
                "texts": texts,
            });
            trace::record("GravityOCR-KO", "결과", 0.0, detail);
        }
        let mut outputs = outputs.into_iter();
        Ok(planned
            .into_iter()
            .map(|(_, skew, plan, mut timings)| {
                timings.ocr_ms = ocr_ms;
                let crops = plan
                    .crops
                    .iter()
                    .filter(|c| c.kind != CropKind::Sign)
                    .zip(outputs.by_ref())
                    .map(|(c, output)| CropReading { kind: c.kind, bbox: c.bbox, output })
                    .collect();
                PageReading { skew, plan, crops, timings }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn cutting_keeps_the_box_and_enlarges_on_request() {
        let mut img = RgbImage::from_pixel(100, 80, Rgb([255, 255, 255]));
        img.put_pixel(20, 10, Rgb([0, 0, 0]));
        let piece = cut(&img, (20, 10, 60, 30), 1.0);
        assert_eq!(piece.dimensions(), (40, 20));
        assert_eq!(piece.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(cut(&img, (20, 10, 60, 30), 2.5).dimensions(), (100, 50));
    }

    #[test]
    fn grayscale_matches_the_usual_weights() {
        let img = RgbImage::from_pixel(1, 1, Rgb([255, 0, 0]));
        let v = gray_of(&img).get_pixel(0, 0)[0];
        assert!((75..=78).contains(&v), "{v}");
    }

    #[test]
    fn adaptive_retry_triggers_and_selects_clean_improvement() {
        let dummy = OcrOutput {
            text: "abc".into(),
            tokens: vec![1, 2, 3],
            mean_confidence: 0.70,
            min_confidence: 0.40,
            char_confidence: vec![0.7; 3],
            alt_pieces: Vec::new(),
            truncated: false,
            halted: false,
            drafts: 1,
            verifies: 1,
            early_exit: false,
            image_tokens: 16,
            vision_ms: 1.0,
            prefill_ms: 1.0,
            decode_ms: 1.0,
        };
        assert!(needs_adaptive_retry(CropKind::Form, &dummy, 1.0));
        assert!(!needs_adaptive_retry(CropKind::Form, &dummy, 1.6));
        assert!(!needs_adaptive_retry(CropKind::Sign, &dummy, 1.0));

        let better = OcrOutput { mean_confidence: 0.85, min_confidence: 0.65, ..dummy.clone() };
        assert!(retry_is_better(&dummy, &better));

        let empty_retry = OcrOutput { text: "  ".into(), mean_confidence: 0.99, ..dummy.clone() };
        assert!(!retry_is_better(&dummy, &empty_retry));

        let halted_orig = OcrOutput { halted: true, text: "x".into(), mean_confidence: 0.95, ..dummy.clone() };
        let clean_retry = OcrOutput { halted: false, text: "x".into(), mean_confidence: 0.80, ..dummy };
        assert!(retry_is_better(&halted_orig, &clean_retry));
    }
}
