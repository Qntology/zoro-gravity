//! gocr 입력 전처리: 이미지 → 정규화된 패치.
//!
//! `processor_config.json` 을 따릅니다: 긴 변 · 짧은 변을 28(패치 14 × 병합 2)의 배수로 맞추고, 바이큐빅으로 줄이고,
//! CLIP 평균 · 표준편차로 정규화합니다. 패치는 2×2 병합 단위가 이어지도록 (병합 행, 병합 열, 2×2 안의 행, 열) 순서로 둡니다.

use anyhow::{bail, Result};
use image::imageops::{resize, FilterType};
use image::RgbImage;

pub const IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_7];
pub const IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
/// 시간축 패치 크기. 이미지는 같은 프레임을 두 번 넣은 것과 같습니다.
pub const TEMPORAL_PATCH: usize = 2;
/// `processor_config.json` 의 `shortest_edge` · `longest_edge` (높이 × 너비 × 시간축의 하한 · 상한)
pub const MIN_PIXELS: usize = 12_544;
pub const MAX_PIXELS: usize = 9_633_792;

/// 전처리된 이미지. `patches` 는 패치 수 × (3 × 14 × 14) 입니다.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedImage {
    pub patches: Vec<f32>,
    /// 패치 단위 높이 · 너비 (병합 크기의 배수)
    pub grid_h: usize,
    pub grid_w: usize,
}

impl PreparedImage {
    pub fn n_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }
}

/// 비전 입력 크기를 정합니다. `factor` 는 패치 × 병합(28)입니다.
pub fn smart_resize(height: usize, width: usize, factor: usize) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        bail!("빈 이미지입니다: {height}×{width}");
    }
    let (mut h, mut w) = (height as f64, width as f64);
    let f = factor as f64;
    if h < f || w < f {
        let scale = (f / h).max(f / w);
        h = (h * scale).floor();
        w = (w * scale).floor();
    }
    if h.max(w) / h.min(w) > 200.0 {
        bail!("가로세로 비가 200 을 넘습니다: {height}×{width}");
    }
    let t = TEMPORAL_PATCH as f64;
    let mut h_bar = (h / f).round() * f;
    let mut w_bar = (w / f).round() * f;
    if t * h_bar * w_bar > MAX_PIXELS as f64 {
        let beta = (t * h * w / MAX_PIXELS as f64).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if t * h_bar * w_bar < MIN_PIXELS as f64 {
        let beta = (MIN_PIXELS as f64 / (t * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// 바이큐빅으로 맞춘 RGB 이미지를 패치로 자릅니다 (단일 패스 병렬 FMA 정규화).
pub fn patchify(img: &RgbImage, patch: usize, merge: usize) -> Result<PreparedImage> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if !h.is_multiple_of(patch * merge) || !w.is_multiple_of(patch * merge) {
        bail!("이미지 크기 {h}×{w} 가 {} 의 배수가 아닙니다", patch * merge);
    }
    let (grid_h, grid_w) = (h / patch, w / patch);
    let mut patches = vec![0.0f32; grid_h * grid_w * 3 * patch * patch];
    zoro_cpu_kernels::patchify_norm_chw_merge_u8_f32(
        img.as_raw(),
        w,
        h,
        patch,
        merge,
        IMAGE_MEAN,
        IMAGE_STD,
        &mut patches,
    );
    Ok(PreparedImage { patches, grid_h, grid_w })
}

/// 이미지 한 장을 비전 입력으로 바꿉니다.
pub fn prepare(img: &RgbImage, patch: usize, merge: usize) -> Result<PreparedImage> {
    let (h, w) = (img.height() as usize, img.width() as usize);
    let (nh, nw) = smart_resize(h, w, patch * merge)?;
    if (nh, nw) == (h, w) {
        return patchify(img, patch, merge);
    }
    patchify(&resize(img, nw as u32, nh as u32, FilterType::CatmullRom), patch, merge)
}

/// OCR 크롭 종류 (`minion` v11/v12 `margin_crop` + `textscale` 적응형 전처리 선택용)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrTask {
    Text,
    Table,
    Formula,
}

fn sorted_percentile_usize(sorted: &[usize], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0] as f64;
    }
    let pos = (q / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f64;
    sorted[lo] as f64 * (1.0 - frac) + sorted[hi] as f64 * frac
}

fn robust_pct_usize(ht: &mut [usize], q: f64) -> f64 {
    ht.sort_unstable();
    let med = sorted_percentile_usize(ht, 50.0);
    let lo_v = 0.35 * med;
    let hi_v = 3.0 * med;
    let a = ht.partition_point(|&v| (v as f64) < lo_v);
    let b = ht.partition_point(|&v| (v as f64) <= hi_v);
    if b <= a {
        med
    } else {
        sorted_percentile_usize(&ht[a..b], q)
    }
}

/// 초록 채널 기반 글자 본체 높이(px) 추정 (`minion/rust_gpu/kernels/track2_cpu_prep.c::t2_glyph_size_u8` 이식).
pub fn glyph_size_u8(img: &RgbImage) -> Option<f32> {
    let mut h = img.height() as usize;
    let mut w = img.width() as usize;
    if h < 12 || w < 66 {
        return None;
    }
    let raw = img.as_raw();
    let mut g: Vec<u8> = raw.chunks_exact(3).map(|p| p[1]).collect();
    let mut f = 1usize;
    while h * w > 2_000_000 && f < 4 {
        let (h2, w2) = (h / 2, w / 2);
        let mut nxt = vec![0u8; h2 * w2];
        for y in 0..h2 {
            let r0 = &g[2 * y * w..];
            let r1 = &g[(2 * y + 1) * w..];
            for x in 0..w2 {
                let x2 = 2 * x;
                nxt[y * w2 + x] = ((r0[x2] as u32 + r0[x2 + 1] as u32 + r1[x2] as u32 + r1[x2 + 1] as u32 + 2) >> 2) as u8;
            }
        }
        g = nxt;
        h = h2;
        w = w2;
        f *= 2;
    }
    let n8 = (w.saturating_sub(2)) / 8;
    if h < 12 || n8 < 8 {
        return None;
    }
    let ew = w - 2;
    let mut p8 = vec![0i16; h * n8];
    let mut edge_cnt = 0usize;
    for y in 0..h {
        let row = &g[y * w..];
        let prow = &mut p8[y * n8..];
        for b in 0..n8 {
            let mut s = 0i16;
            for j in 0..8 {
                let x = b * 8 + j;
                if (row[x + 2] as i16 - row[x] as i16).abs() > 32 {
                    s += 1;
                }
            }
            prow[b] = s;
            edge_cnt += s as usize;
        }
        for x in (n8 * 8)..ew {
            if (row[x + 2] as i16 - row[x] as i16).abs() > 32 {
                edge_cnt += 1;
            }
        }
    }
    let dens = edge_cnt as f64 / (h * ew) as f64;
    if !(0.004..=0.30).contains(&dens) {
        return None;
    }
    let hmax = ((0.8 * h as f64) as usize).max(8);
    let mut res = [0.0f64; 2];
    let mut col_buf = vec![0usize; h];
    for (pass, &(k, dmax, min_runs, pct)) in [(3usize, 0.80f64, 8usize, 25.0f64), (8usize, 0.90f64, 3usize, 50.0f64)].iter().enumerate() {
        let nk = n8 / k;
        let max_val = k * 8;
        let mut on_cnt = 0usize;
        let mut hts = Vec::new();
        for c in 0..nk {
            let c0 = c * k;
            let mut hist = [0usize; 65];
            for y in 0..h {
                let prow = &p8[y * n8 + c0..];
                let mut sum = 0usize;
                for j in 0..k {
                    sum += prow[j] as usize;
                }
                col_buf[y] = sum;
                hist[sum.min(max_val)] += 1;
            }
            let pos = 0.10 * (h - 1) as f64;
            let lo_i = pos.floor() as usize;
            let hi_i = (lo_i + 1).min(h - 1);
            let frac = pos - lo_i as f64;
            let (mut acc, mut v_lo, mut v_hi) = (0usize, 0usize, 0usize);
            for (v, &cnt) in hist[..=max_val].iter().enumerate() {
                let prev = acc;
                acc += cnt;
                if prev <= lo_i && lo_i < acc {
                    v_lo = v;
                }
                if prev <= hi_i && hi_i < acc {
                    v_hi = v;
                    break;
                }
            }
            let thr = (v_lo as f64 * (1.0 - frac) + v_hi as f64 * frac) + 1.0;
            let mut run = 0usize;
            for &cv in &col_buf {
                if (cv as f64) > thr {
                    on_cnt += 1;
                    run += 1;
                } else if run > 0 {
                    if (4..=hmax).contains(&run) {
                        hts.push(run);
                    }
                    run = 0;
                }
            }
            if (4..=hmax).contains(&run) {
                hts.push(run);
            }
        }
        let duty = on_cnt as f64 / (h * nk) as f64;
        if duty > dmax || hts.len() < min_runs {
            return None;
        }
        res[pass] = robust_pct_usize(&mut hts, pct);
    }
    Some((f as f32) * (res[0] as f32).min((res[1] / 1.31) as f32))
}

fn glyph_scale(img: &RgbImage, task: OcrTask) -> f32 {
    if task == OcrTask::Formula {
        return 1.0;
    }
    let (h, w) = (img.height() as usize, img.width() as usize);
    let hb = 28usize.max(((h as f64 / 28.0).round() as usize) * 28);
    let wb = 28usize.max(((w as f64 / 28.0).round() as usize) * 28);
    let patches = (hb / 14) * (wb / 14);
    let down_ok = patches >= 512;
    let up_ok = task == OcrTask::Text && (96..=2048).contains(&patches);
    if !down_ok && !up_ok {
        return 1.0;
    }
    let Some(size) = glyph_size_u8(img) else {
        return 1.0;
    };
    if down_ok && size > 12.0 {
        let s = (12.0 / size).max(0.25);
        if s <= 0.9 {
            return s;
        }
    } else if up_ok && size < 12.0 {
        let s = (12.0 / size).min(1.5);
        if s >= 1.1 {
            return s;
        }
    }
    1.0
}

fn served_patches(h: usize, w: usize, scale: f32) -> usize {
    let (sh, sw) = if scale < 1.0 {
        (((h as f32 * scale + 0.5).floor() as usize).max(1), ((w as f32 * scale + 0.5).floor() as usize).max(1))
    } else {
        (h, w)
    };
    smart_resize(sh, sw, 28).map_or((h / 14).max(2) * (w / 14).max(2), |(th, tw)| (th / 14) * (tw / 14))
}

fn grow_span(lo: isize, hi: isize, limit: isize, size: isize) -> (isize, isize) {
    let need = size.min(limit) - (hi - lo);
    if need <= 0 {
        return (lo, hi);
    }
    let before = lo.min(need / 2);
    let after = (limit - hi).min(need - before);
    let before = lo.min(need - after);
    (lo - before, hi + after)
}

fn snap_span(lo: isize, hi: isize, limit: isize, flex_lo: isize, flex_hi: isize) -> (isize, isize) {
    const FACTOR: isize = 28;
    const MIN_SIDE: isize = 56;
    let size = hi - lo;
    let target = ((size as f64 / FACTOR as f64).round() as isize) * FACTOR;
    if target >= size {
        return if target <= limit { grow_span(lo, hi, limit, target) } else { (0, limit) };
    }
    let cut = size - target;
    if cut <= flex_lo + flex_hi && target >= MIN_SIDE {
        let a = flex_lo.min(cut / 2);
        let b = flex_hi.min(cut - a);
        let a = cut - b;
        return (lo + a, hi - b);
    }
    if (cut as f64) > 0.04 * size as f64 {
        if target + FACTOR <= limit {
            return grow_span(lo, hi, limit, target + FACTOR);
        }
        let full_target = ((limit as f64 / FACTOR as f64).round() as isize) * FACTOR;
        if target * limit < full_target * size {
            return (0, limit);
        }
    }
    (lo, hi)
}

/// 여백 자동 절단 + 28 px 스냅 (`minion/gravity_ocr/margin_crop.py::crop_box` 이식). `(x0, y0, x1, y1)` 반환.
fn margin_crop_box(img: &RgbImage, scale: f32) -> (u32, u32, u32, u32) {
    const EDGE: usize = 2;
    const BAND: usize = 4;
    const RING_SAMPLES: usize = 128;
    const TOL: f64 = 3.0;
    const TOL_MAX: usize = 20;
    const NOISE_K: f64 = 3.0;
    const STRONG: usize = 24;
    const NOISY_COUNT: usize = 4;
    const MIN_PAPER: f64 = 150.0;
    const MIN_SIDE: usize = 56;
    const MIN_AREA: f64 = 12544.0;
    const PAD: f64 = 8.0;
    const PAD_FAINT: f64 = 2.0;
    const PAD_MIN: f64 = 4.0;

    let (w, h) = (img.width() as usize, img.height() as usize);
    let full = (0u32, 0u32, w as u32, h as u32);
    let inv = if scale > 0.0 && scale < 1.0 { 1.0 / scale as f64 } else { 1.0 };
    let min_side_s = (MIN_SIDE as f64 * inv).ceil() as usize;
    if h < 24 || w < 24 || (h <= min_side_s && w <= min_side_s) {
        return full;
    }

    let raw = img.as_raw();
    let sx = ((w - 2 * EDGE) / RING_SAMPLES).max(1);
    let sy = ((h - 2 * (EDGE + BAND)) / RING_SAMPLES).max(1);
    let mut ring_ch = [Vec::new(), Vec::new(), Vec::new()];
    let mut side_ranges = [(0usize, 0usize); 4];

    side_ranges[0].0 = ring_ch[0].len();
    for y in EDGE..(EDGE + BAND) {
        for x in (EDGE..(w - EDGE)).step_by(sx) {
            let p = &raw[(y * w + x) * 3..];
            for ch in 0..3 {
                ring_ch[ch].push(p[ch]);
            }
        }
    }
    side_ranges[0].1 = ring_ch[0].len();
    side_ranges[1].0 = ring_ch[0].len();
    for y in (h - EDGE - BAND)..(h - EDGE) {
        for x in (EDGE..(w - EDGE)).step_by(sx) {
            let p = &raw[(y * w + x) * 3..];
            for ch in 0..3 {
                ring_ch[ch].push(p[ch]);
            }
        }
    }
    side_ranges[1].1 = ring_ch[0].len();
    side_ranges[2].0 = ring_ch[0].len();
    for y in ((EDGE + BAND)..(h - EDGE - BAND)).step_by(sy) {
        for x in EDGE..(EDGE + BAND) {
            let p = &raw[(y * w + x) * 3..];
            for ch in 0..3 {
                ring_ch[ch].push(p[ch]);
            }
        }
    }
    side_ranges[2].1 = ring_ch[0].len();
    side_ranges[3].0 = ring_ch[0].len();
    for y in ((EDGE + BAND)..(h - EDGE - BAND)).step_by(sy) {
        for x in (w - EDGE - BAND)..(w - EDGE) {
            let p = &raw[(y * w + x) * 3..];
            for ch in 0..3 {
                ring_ch[ch].push(p[ch]);
            }
        }
    }
    side_ranges[3].1 = ring_ch[0].len();

    let n = ring_ch[0].len();
    if n < 16 {
        return full;
    }
    let mut paper = [0u8; 3];
    for ch in 0..3 {
        let mut s = ring_ch[ch].clone();
        s.sort_unstable();
        paper[ch] = s[n / 2];
    }
    let lum = 0.299 * paper[0] as f64 + 0.587 * paper[1] as f64 + 0.114 * paper[2] as f64;
    if lum < MIN_PAPER {
        return full;
    }
    let mut diffs = vec![0u8; n];
    for i in 0..n {
        let mut md = 0u8;
        for ch in 0..3 {
            md = md.max(ring_ch[ch][i].abs_diff(paper[ch]));
        }
        diffs[i] = md;
    }
    let mut p75s = [0u8; 4];
    let mut tops = [0u8; 4];
    for (si, &(a, b)) in side_ranges.iter().enumerate() {
        let mut seg = diffs[a..b].to_vec();
        seg.sort_unstable();
        let k = seg.len();
        p75s[si] = seg[(3 * k) / 4];
        tops[si] = seg[k - 1];
    }
    p75s.sort_unstable();
    let noise = p75s[1] as usize;
    let ring_top = *tops.iter().min().unwrap_or(&0) as usize;
    let tol = (TOL + NOISE_K * noise as f64).ceil() as usize;
    if tol > TOL_MAX {
        return full;
    }
    let strong = STRONG.max(tol);
    let pad = (PAD * inv).ceil() as isize;
    let pad_f = pad.min((PAD_FAINT * inv).ceil() as isize);
    let pad_min = pad.min(pad_f.max((PAD_MIN * inv).ceil() as isize));
    if ring_top > strong && pad >= (EDGE + BAND - 1) as isize {
        return full;
    }
    let m = if noise == 0 { 1usize } else { NOISY_COUNT };
    let reach = (pad - pad_f).max(0) as usize;

    let scan_box = |ry0: usize, ry1: usize, rx0: usize, rx1: usize| -> Option<[isize; 8]> {
        let mut row_faint = Vec::with_capacity(ry1 - ry0);
        let mut row_strong = Vec::with_capacity(ry1 - ry0);
        for y in ry0..ry1 {
            let mut fc = 0usize;
            let mut st = false;
            let base = y * w * 3;
            for x in rx0..rx1 {
                let idx = base + x * 3;
                let md = raw[idx].abs_diff(paper[0]).max(raw[idx + 1].abs_diff(paper[1])).max(raw[idx + 2].abs_diff(paper[2])) as usize;
                if md > strong {
                    st = true;
                    fc += 1;
                    break;
                } else if md > tol {
                    fc += 1;
                }
            }
            row_strong.push(st);
            row_faint.push(st || fc >= m);
        }
        let fy0 = row_faint.iter().position(|&b| b)?;
        let fy1 = row_faint.iter().rposition(|&b| b)?;
        let sy0 = (fy0..(fy0 + reach).min(row_strong.len())).find(|&i| row_strong[i]);
        let sy1 = ((fy1 + 1).saturating_sub(reach)..=fy1).rfind(|&i| row_strong[i]);

        let mut col_faint = vec![false; rx1 - rx0];
        let mut col_strong = vec![false; rx1 - rx0];
        for (ci, x) in (rx0..rx1).enumerate() {
            let mut fc = 0usize;
            let mut st = false;
            for y in (ry0 + fy0)..=(ry0 + fy1) {
                let idx = (y * w + x) * 3;
                let md = raw[idx].abs_diff(paper[0]).max(raw[idx + 1].abs_diff(paper[1])).max(raw[idx + 2].abs_diff(paper[2])) as usize;
                if md > strong {
                    st = true;
                    fc += 1;
                    break;
                } else if md > tol {
                    fc += 1;
                }
            }
            col_strong[ci] = st;
            col_faint[ci] = st || fc >= m;
        }
        let fx0 = col_faint.iter().position(|&b| b)?;
        let fx1 = col_faint.iter().rposition(|&b| b)?;
        let sx0 = (fx0..(fx0 + reach).min(col_strong.len())).find(|&i| col_strong[i]);
        let sx1 = ((fx1 + 1).saturating_sub(reach)..=fx1).rfind(|&i| col_strong[i]);

        let (mut y0, mut ly0) = (fy0 as isize - pad_f, fy0 as isize - pad_f);
        let (mut y1, mut ly1) = (fy1 as isize + 1 + pad_f, fy1 as isize + 1 + pad_f);
        let (mut x0, mut lx0) = (fx0 as isize - pad_f, fx0 as isize - pad_f);
        let (mut x1, mut lx1) = (fx1 as isize + 1 + pad_f, fx1 as isize + 1 + pad_f);
        if let Some(s) = sy0 {
            y0 = s as isize - pad;
            ly0 = ly0.min(s as isize - pad_min);
        }
        if let Some(s) = sy1 {
            y1 = s as isize + 1 + pad;
            ly1 = ly1.max(s as isize + 1 + pad_min);
        }
        if let Some(s) = sx0 {
            x0 = s as isize - pad;
            lx0 = lx0.min(s as isize - pad_min);
        }
        if let Some(s) = sx1 {
            x1 = s as isize + 1 + pad;
            lx1 = lx1.max(s as isize + 1 + pad_min);
        }
        let off_y = ry0 as isize;
        let off_x = rx0 as isize;
        Some([
            (y0 + off_y).clamp(0, h as isize),
            (y1 + off_y).clamp(0, h as isize),
            (x0 + off_x).clamp(0, w as isize),
            (x1 + off_x).clamp(0, w as isize),
            (ly0 + off_y).clamp(0, h as isize),
            (ly1 + off_y).clamp(0, h as isize),
            (lx0 + off_x).clamp(0, w as isize),
            (lx1 + off_x).clamp(0, w as isize),
        ])
    };

    let finish = |[y0, y1, x0, x1, ly0, ly1, lx0, lx1]: [isize; 8]| -> (u32, u32, u32, u32) {
        let (mut y0, mut y1) = grow_span(y0, y1, h as isize, min_side_s as isize);
        let (mut x0, mut x1) = grow_span(x0, x1, w as isize, min_side_s as isize);
        let area = ((y1 - y0) * (x1 - x0)) as f64;
        let min_area = MIN_AREA * inv * inv;
        if area > 0.0 && area < min_area {
            let f = (min_area / area).sqrt();
            (y0, y1) = grow_span(y0, y1, h as isize, (((y1 - y0) as f64) * f).ceil() as isize);
            (x0, x1) = grow_span(x0, x1, w as isize, (((x1 - x0) as f64) * f).ceil() as isize);
        }
        if scale >= 1.0 {
            (y0, y1) = snap_span(y0, y1, h as isize, (ly0 - y0).max(0), (y1 - ly1).max(0));
            (x0, x1) = snap_span(x0, x1, w as isize, (lx0 - x0).max(0), (x1 - lx1).max(0));
        }
        let cw = (x1 - x0) as usize;
        let ch = (y1 - y0) as usize;
        if (x0, y0, cw, ch) == (0, 0, w, h) || cw == 0 || ch == 0 {
            return full;
        }
        if cw.max(ch) > 190 * cw.min(ch) {
            return full;
        }
        let before = served_patches(h, w, scale);
        let after = served_patches(ch, cw, scale);
        let saved = before.saturating_sub(after);
        if before <= after || ((saved as f64) < 0.05 * before as f64 && saved < 64) {
            return full;
        }
        (x0 as u32, y0 as u32, x1 as u32, y1 as u32)
    };

    let mut cand = match scan_box(EDGE, h - EDGE, EDGE, w - EDGE) {
        Some(b) => finish(b),
        None => full,
    };
    if cand != full {
        let mut frame_ink = false;
        'outer: for y in 0..h {
            let x_iter = if y < EDGE || y >= h - EDGE { 0..w } else { 0..EDGE };
            for x in x_iter {
                let idx = (y * w + x) * 3;
                let md = raw[idx].abs_diff(paper[0]).max(raw[idx + 1].abs_diff(paper[1])).max(raw[idx + 2].abs_diff(paper[2])) as usize;
                if md > strong {
                    frame_ink = true;
                    break 'outer;
                }
            }
            if !frame_ink && y >= EDGE && y < h - EDGE {
                for x in (w - EDGE)..w {
                    let idx = (y * w + x) * 3;
                    let md = raw[idx].abs_diff(paper[0]).max(raw[idx + 1].abs_diff(paper[1])).max(raw[idx + 2].abs_diff(paper[2])) as usize;
                    if md > strong {
                        frame_ink = true;
                        break 'outer;
                    }
                }
            }
        }
        if frame_ink {
            cand = match scan_box(0, h, 0, w) {
                Some(b) => finish(b),
                None => full,
            };
        }
    }
    cand
}

/// OCR 인식용 크롭 전처리 (`minion` v11/v12 여백 절단 + 글자 크기 정규화).
/// 전체 페이지/심볼 스캔용 `prepare_for_grid` 는 변경하지 않습니다.
pub fn prepare_ocr_crop(img: &RgbImage, patch: usize, merge: usize, task: OcrTask) -> Result<PreparedImage> {
    if zoro_runtime::env::var("OCR_PREPROC").is_some_and(|v| v == "0") || std::env::var("ZORO_OCR_PREPROC").is_ok_and(|v| v == "0")
    {
        return prepare(img, patch, merge);
    }
    let scale = glyph_scale(img, task);
    let (x0, y0, x1, y1) = margin_crop_box(img, scale);
    let cropped_cow;
    let work: &RgbImage = if (x0, y0, x1, y1) == (0, 0, img.width(), img.height()) {
        img
    } else {
        cropped_cow = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
        &cropped_cow
    };
    let (h, w) = (work.height() as usize, work.width() as usize);
    let (sh, sw) = if (scale - 1.0).abs() > 0.01 {
        let mut sh = ((h as f32 * scale + 0.5).floor() as usize).max(1);
        let mut sw = ((w as f32 * scale + 0.5).floor() as usize).max(1);
        let factor = (patch * merge) as f64;
        if scale < 1.0 {
            let gh = (sh as f64 / factor).round() * factor;
            if sh as f64 >= factor && gh < 0.92 * sh as f64 {
                sh = (gh + factor) as usize;
                sw = sw.max((((w as f64) * (sh as f64 / h as f64) + 0.5).floor() as usize).min(w));
            }
            let gw = (sw as f64 / factor).round() * factor;
            if sw as f64 >= factor && gw < 0.92 * sw as f64 {
                sw = (gw + factor) as usize;
            }
        }
        (sh, sw)
    } else {
        (h, w)
    };
    let (nh, nw) = smart_resize(sh, sw, patch * merge)?;
    if (nh, nw) == (h, w) {
        return patchify(work, patch, merge);
    }
    patchify(&resize(work, nw as u32, nh as u32, FilterType::CatmullRom), patch, merge)
}

/// NaFlex 스타일의 짝수(`merge` 배수) 패치 격자 `(grid_h, grid_w)` 를 고릅니다.
/// `grid_h * grid_w <= max_patches` 안에서 유효 패치 수를 최대화하면서 원본 종횡비를 유지합니다.
pub fn naflex_even_grid(height: u32, width: u32, patch: usize, merge: usize, max_patches: usize) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        bail!("빈 이미지입니다: {height}×{width}");
    }
    if patch == 0 || merge == 0 || max_patches < merge * merge {
        bail!("잘못된 격자 인자: patch={patch}, merge={merge}, max_patches={max_patches}");
    }
    let budget = max_patches / (merge * merge);
    let aspect = width as f64 / height as f64;
    let mut best: Option<(f64, usize, usize)> = None;
    for mr in 1..=budget {
        let mc_ideal = mr as f64 * aspect;
        let max_mc = (budget / mr).max(1);
        for cand in [mc_ideal.floor() as usize, mc_ideal.ceil() as usize] {
            let mc = cand.clamp(1, max_mc);
            if mr * mc > budget {
                continue;
            }
            let ratio_err = ((mr as f64 / mc as f64) * aspect).ln().abs();
            let fill = (mr * mc) as f64 / budget as f64;
            let score = fill - 0.5 * ratio_err;
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, mr, mc));
            }
        }
    }
    let (_, mr, mc) = best.ok_or_else(|| anyhow::anyhow!("격자를 정할 수 없습니다: {height}×{width}, max={max_patches}"))?;
    Ok((mr * merge, mc * merge))
}

/// 통짜 페이지나 심볼 크롭을 GLM-SigLiT 비전 스캔용 고정 상한(`max_patches`) 격자로 전처리합니다.
pub fn prepare_for_grid(img: &RgbImage, patch: usize, merge: usize, max_patches: usize) -> Result<PreparedImage> {
    let (grid_h, grid_w) = naflex_even_grid(img.height(), img.width(), patch, merge, max_patches)?;
    let (rw, rh) = ((grid_w * patch) as u32, (grid_h * patch) as u32);
    if (rw, rh) == img.dimensions() {
        return patchify(img, patch, merge);
    }
    patchify(&resize(img, rw, rh, FilterType::Triangle), patch, merge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn sizes_become_multiples_of_the_factor() {
        assert_eq!(smart_resize(336, 336, 28).unwrap(), (336, 336));
        assert_eq!(smart_resize(1000, 700, 28).unwrap(), (1008, 700));
        let (h, w) = smart_resize(40, 600, 28).unwrap();
        assert!(h % 28 == 0 && w % 28 == 0 && h >= 28, "{h}×{w}");
    }

    #[test]
    fn very_small_images_grow_and_very_large_images_shrink() {
        let (h, w) = smart_resize(10, 10, 28).unwrap();
        assert!(2 * h * w >= MIN_PIXELS, "{h}×{w}");
        let (h, w) = smart_resize(6000, 4000, 28).unwrap();
        assert!(2 * h * w <= MAX_PIXELS, "{h}×{w}");
        assert!(h % 28 == 0 && w % 28 == 0);
        // 비율은 대체로 유지
        assert!((h as f64 / w as f64 - 1.5).abs() < 0.05);
    }

    #[test]
    fn extreme_aspect_ratios_and_empty_images_are_rejected() {
        assert!(smart_resize(10, 5000, 28).is_err());
        assert!(smart_resize(0, 100, 28).is_err());
    }

    #[test]
    fn patches_follow_merge_order_and_are_normalized() -> Result<()> {
        // 4×4 패치(28×28 px × 2) 이미지: 각 패치를 자기 위치 값으로 칠합니다.
        let (p, m) = (2usize, 2usize);
        let (gh, gw) = (2usize, 4usize);
        let mut img = RgbImage::new((gw * p) as u32, (gh * p) as u32);
        for y in 0..gh * p {
            for x in 0..gw * p {
                let v = (y / p * gw + x / p) as u8;
                img.put_pixel(x as u32, y as u32, Rgb([v, v, v]));
            }
        }
        let out = patchify(&img, p, m)?;
        assert_eq!((out.grid_h, out.grid_w), (gh, gw));
        let plen = 3 * p * p;
        assert_eq!(out.patches.len(), out.n_patches() * plen);
        // 병합 순서: 왼쪽 2×2 블록(0,1,4,5) 다음 오른쪽 2×2 블록(2,3,6,7)
        let at = |n: usize| ((out.patches[n * plen] * IMAGE_STD[0] + IMAGE_MEAN[0]) * 255.0).round() as u8;
        assert_eq!((0..8).map(at).collect::<Vec<_>>(), vec![0, 1, 4, 5, 2, 3, 6, 7]);
        assert!(patchify(&RgbImage::new(3, 4), 2, 2).is_err(), "배수가 아니면 거부");
        Ok(())
    }

    #[test]
    fn naflex_even_grid_respects_merge_budget_and_aspect_ratio() -> Result<()> {
        for (h, w, max) in [(1754, 1240, 384), (1400, 2000, 384), (90, 90, 64), (1754, 1240, 256)] {
            let (gh, gw) = naflex_even_grid(h, w, 14, 2, max)?;
            assert!(gh % 2 == 0 && gw % 2 == 0, "{gh}×{gw}");
            assert!(gh * gw <= max, "{gh}×{gw} > {max}");
            let want = w as f64 / h as f64;
            let got = gw as f64 / gh as f64;
            assert!((want / got).max(got / want) < 1.35, "{h}×{w} -> {gh}×{gw}");
        }
        assert!(naflex_even_grid(0, 100, 14, 2, 384).is_err());
        assert!(naflex_even_grid(100, 100, 14, 2, 2).is_err());
        Ok(())
    }

    #[test]
    fn ocr_crop_trims_large_white_margin_and_keeps_ink() -> Result<()> {
        let mut page = RgbImage::from_pixel(640, 480, Rgb([250, 250, 250]));
        for y in 200..280 {
            for x in 200..440 {
                if (x + y) % 4 == 0 {
                    page.put_pixel(x, y, Rgb([15, 15, 15]));
                }
            }
        }
        let prep = prepare_ocr_crop(&page, 14, 2, OcrTask::Text)?;
        assert!(prep.n_patches() < (476 / 14) * (644 / 14), "여백 절단으로 패치 수가 줄어야 합니다: {}", prep.n_patches());
        Ok(())
    }

    #[test]
    fn ocr_crop_ignores_dark_paper_and_measures_glyphs() -> Result<()> {
        let dark = RgbImage::from_pixel(300, 200, Rgb([40, 40, 40]));
        assert_eq!(margin_crop_box(&dark, 1.0), (0, 0, 300, 200));

        let mut text_img = RgbImage::from_pixel(400, 240, Rgb([255, 255, 255]));
        for row in 0..4 {
            let y0 = 20 + row * 50;
            for col in 0..14 {
                let x0 = 16 + col * 24;
                for y in y0..y0 + 22 {
                    for x in x0..x0 + 4 {
                        text_img.put_pixel(x, y, Rgb([10, 10, 10]));
                    }
                    for x in x0 + 10..x0 + 14 {
                        text_img.put_pixel(x, y, Rgb([10, 10, 10]));
                    }
                }
            }
        }
        let gs = glyph_size_u8(&text_img).expect("합성 문자 높이를 추정해야 합니다");
        assert!((14.0..=26.0).contains(&gs), "측정된 glyph size={gs}");
        Ok(())
    }
}
