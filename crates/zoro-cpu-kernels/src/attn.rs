//! 64-Key panel streaming attention (`stream_attention_f32`) for CPU inference (Part 2 / Pack D).
//!
//! Eliminates `[B, H, seq_q, seq_kv]` score matrix allocations by streaming transposed key
//! panels `kt[head_dim][KP]` (`KP = 64`) through an online softmax accumulator.
//!
//! Crucially, the value accumulation loop uses a 2-tier SIMD split:
//!   1. Primary 64-element loop (`8 x ymm` AVX2 FMA)
//!   2. Secondary 8-element loop (`1 x ymm` AVX2 FMA)
//!   3. Scalar tail (`< 8` remaining elements)
//! so SigLIP2 (`head_dim = 72 = 64 + 8`) executes with **0 scalar tail fallbacks**!

use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Keys per streaming panel (8 x AVX2 ymm registers = 64 f32 lanes).
pub const KP: usize = 64;
/// Queries per parallel work block.
const QB: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct CpuStreamAttnCfg {
    pub num_heads: usize,    // SigLIP2-so400m: 16 (d=72), Qwen3-0.6B: 16 (d=128)
    pub num_kv_heads: usize, // ViT: == num_heads; GQA LLM: KV heads
    pub head_dim: usize,     // 32, 64, 72, 80, 128, ...
    pub scale: f32,
    pub causal: bool,
    /// Absolute sequence position of query index 0 (for causal KV-cache decoding: k <= past_offset + q).
    pub past_offset: usize,
}

static SCALAR_TAIL_HITS: AtomicUsize = AtomicUsize::new(0);

/// Returns how many times the `< 8` scalar tail of value accumulation ran (Gate 2-B checks `0` for `head_dim = 72`).
pub fn attn_scalar_tail_hits() -> usize {
    SCALAR_TAIL_HITS.load(Ordering::Relaxed)
}

pub fn reset_attn_scalar_tail_hits() {
    SCALAR_TAIL_HITS.store(0, Ordering::Relaxed);
}

#[derive(Default)]
struct TlsScratch {
    scores: Vec<f32>,
    weights: Vec<f32>,
    acc: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<TlsScratch> = RefCell::new(TlsScratch::default());
}

struct SendPtr(*mut f32);
unsafe impl Sync for SendPtr {}
unsafe impl Send for SendPtr {}

/// Computes `scores[0..valid] = (q[0..d] · kt[0..d, 0..valid]) * scale` for a 64-key panel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_panel_avx2(
    q: *const f32,
    kt_panel: *const f32, // [d, KP]
    d: usize,
    scale: f32,
    scores: *mut f32, // [KP]
) {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut s4 = _mm256_setzero_ps();
    let mut s5 = _mm256_setzero_ps();
    let mut s6 = _mm256_setzero_ps();
    let mut s7 = _mm256_setzero_ps();

    for e in 0..d {
        let qv = _mm256_set1_ps(*q.add(e));
        let kr = kt_panel.add(e * KP);
        s0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr), s0);
        s1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(8)), s1);
        s2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(16)), s2);
        s3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(24)), s3);
        s4 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(32)), s4);
        s5 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(40)), s5);
        s6 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(48)), s6);
        s7 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr.add(56)), s7);
    }

    let sv = _mm256_set1_ps(scale);
    _mm256_storeu_ps(scores, _mm256_mul_ps(s0, sv));
    _mm256_storeu_ps(scores.add(8), _mm256_mul_ps(s1, sv));
    _mm256_storeu_ps(scores.add(16), _mm256_mul_ps(s2, sv));
    _mm256_storeu_ps(scores.add(24), _mm256_mul_ps(s3, sv));
    _mm256_storeu_ps(scores.add(32), _mm256_mul_ps(s4, sv));
    _mm256_storeu_ps(scores.add(40), _mm256_mul_ps(s5, sv));
    _mm256_storeu_ps(scores.add(48), _mm256_mul_ps(s6, sv));
    _mm256_storeu_ps(scores.add(56), _mm256_mul_ps(s7, sv));
}

#[inline]
fn score_panel_scalar(q: &[f32], kt_panel: &[f32], d: usize, valid: usize, scale: f32, scores: &mut [f32]) {
    scores[..valid].fill(0.0);
    for e in 0..d {
        let qv = q[e];
        let kr = &kt_panel[e * KP..e * KP + valid];
        for j in 0..valid {
            scores[j] = qv.mul_add(kr[j], scores[j]);
        }
    }
    for j in 0..valid {
        scores[j] *= scale;
    }
}

/// 2-tier AVX2 value accumulator:
/// - Tier 1: 64-element primary loop (`8 x ymm`)
/// - Tier 2: 8-element secondary loop (`1 x ymm`) -> handles SigLIP2 `head_dim = 72` (`64 + 8`) with 0 scalar fallback
/// - Tier 3: `< 8` scalar tail safety net
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_avx2(
    acc: *mut f32,
    corr: f32,
    weights: *const f32,
    v_panel: *const f32,
    v_stride: usize,
    valid: usize,
    d: usize,
) {
    use std::arch::x86_64::*;
    let cv = _mm256_set1_ps(corr);
    let mut e = 0usize;

    // [Tier 1] 64-element primary loop (8 x ymm)
    while e + 64 <= d {
        let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e)), cv);
        let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 8)), cv);
        let mut a2 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 16)), cv);
        let mut a3 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 24)), cv);
        let mut a4 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 32)), cv);
        let mut a5 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 40)), cv);
        let mut a6 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 48)), cv);
        let mut a7 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e + 56)), cv);

        for j in 0..valid {
            let wv = _mm256_set1_ps(*weights.add(j));
            let vr = v_panel.add(j * v_stride + e);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(8)), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(16)), a2);
            a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(24)), a3);
            a4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(32)), a4);
            a5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(40)), a5);
            a6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(48)), a6);
            a7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr.add(56)), a7);
        }

        _mm256_storeu_ps(acc.add(e), a0);
        _mm256_storeu_ps(acc.add(e + 8), a1);
        _mm256_storeu_ps(acc.add(e + 16), a2);
        _mm256_storeu_ps(acc.add(e + 24), a3);
        _mm256_storeu_ps(acc.add(e + 32), a4);
        _mm256_storeu_ps(acc.add(e + 40), a5);
        _mm256_storeu_ps(acc.add(e + 48), a6);
        _mm256_storeu_ps(acc.add(e + 56), a7);
        e += 64;
    }

    // [Tier 2] 8-element secondary loop (1 x ymm) — covers head_dim = 72 (64..72), 80, 96, ...
    while e + 8 <= d {
        let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(acc.add(e)), cv);
        for j in 0..valid {
            let wv = _mm256_set1_ps(*weights.add(j));
            let vr = v_panel.add(j * v_stride + e);
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vr), a0);
        }
        _mm256_storeu_ps(acc.add(e), a0);
        e += 8;
    }

    // [Tier 3] Non-multiple-of-8 scalar safety tail
    if e < d {
        SCALAR_TAIL_HITS.fetch_add(1, Ordering::Relaxed);
        while e < d {
            let mut s = *acc.add(e) * corr;
            for j in 0..valid {
                s = (*weights.add(j)).mul_add(*v_panel.add(j * v_stride + e), s);
            }
            *acc.add(e) = s;
            e += 1;
        }
    }
}

#[inline]
fn accumulate_scalar(
    acc: &mut [f32],
    corr: f32,
    weights: &[f32],
    v_panel: &[f32],
    v_stride: usize,
    valid: usize,
    d: usize,
) {
    for v in &mut acc[..d] {
        *v *= corr;
    }
    for j in 0..valid {
        let w = weights[j];
        let vr = &v_panel[j * v_stride..j * v_stride + d];
        for e in 0..d {
            acc[e] = w.mul_add(vr[e], acc[e]);
        }
    }
}

#[inline]
fn use_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !crate::is_force_scalar()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            return true;
        }
    }
    false
}

/// 64-Key panel streaming attention over contiguous `[seq, heads * head_dim]` tensors (single batch).
///
/// - `q`: `[seq_q, num_heads * head_dim]`
/// - `k`: `[seq_kv, num_kv_heads * head_dim]`
/// - `v`: `[seq_kv, num_kv_heads * head_dim]`
/// - `out`: `[seq_q, num_heads * head_dim]`
/// - `key_mask`: optional per-key additive bias `[seq_kv]` (e.g. `0.0` for valid, `-1e9` for pad)
pub fn stream_attention_f32_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    cfg: &CpuStreamAttnCfg,
    key_mask: Option<&[f32]>,
    out: &mut [f32],
) {
    let hq = cfg.num_heads;
    let hkv = cfg.num_kv_heads;
    let d = cfg.head_dim;
    assert!(hkv > 0 && hq % hkv == 0 && d > 0);
    assert_eq!(q.len(), seq_q * hq * d);
    assert_eq!(k.len(), seq_kv * hkv * d);
    assert_eq!(v.len(), seq_kv * hkv * d);
    assert_eq!(out.len(), seq_q * hq * d);
    if let Some(m) = key_mask {
        assert_eq!(m.len(), seq_kv);
    }
    if seq_q == 0 || seq_kv == 0 {
        out.fill(0.0);
        return;
    }

    let group = hq / hkv;
    let q_stride = hq * d;
    let kv_stride = hkv * d;
    let avx2 = use_avx2_fma();

    // Fast path for single-query decode (seq_q == 1, e.g. autoregressive decode / MAP head):
    // compute q·k directly with SIMD dot and accumulate V in-place with stride `kv_stride`,
    // avoiding O(seq_kv * hkv * d) K-transpose and V-repack allocations on every token.
    if seq_q == 1 {
        let out_ptr = SendPtr(out.as_mut_ptr());
        let max_k = if cfg.causal {
            (cfg.past_offset + 1).min(seq_kv)
        } else {
            seq_kv
        };
        let active_panels = max_k.div_ceil(KP);
        let run_head = |head: usize| {
            let out_ptr = &out_ptr;
            let kvh = head / group;
            let q_row = &q[head * d..(head + 1) * d];
            SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.scores.len() < KP {
                    sc.scores.resize(KP, 0.0);
                }
                if sc.weights.len() < KP {
                    sc.weights.resize(KP, 0.0);
                }
                if sc.acc.len() < d {
                    sc.acc.resize(d, 0.0);
                }
                let TlsScratch { scores, weights, acc } = &mut *sc;

                acc[..d].fill(0.0);
                let mut m_curr = f32::NEG_INFINITY;
                let mut l_curr = 0.0f32;

                for p in 0..active_panels {
                    let j0 = p * KP;
                    let valid = KP.min(max_k - j0);
                    let mut p_max = f32::NEG_INFINITY;
                    if let Some(mask) = key_mask {
                        for j in 0..valid {
                            let k_off = (j0 + j) * kv_stride + kvh * d;
                            let s = crate::dot_f32_simd(q_row, &k[k_off..k_off + d]) * cfg.scale + mask[j0 + j];
                            scores[j] = s;
                            if s > p_max {
                                p_max = s;
                            }
                        }
                    } else {
                        for j in 0..valid {
                            let k_off = (j0 + j) * kv_stride + kvh * d;
                            let s = crate::dot_f32_simd(q_row, &k[k_off..k_off + d]) * cfg.scale;
                            scores[j] = s;
                            if s > p_max {
                                p_max = s;
                            }
                        }
                    }

                    let m_new = m_curr.max(p_max);
                    let corr = if m_curr.is_finite() {
                        (m_curr - m_new).exp()
                    } else {
                        0.0
                    };
                    let mut p_sum = 0.0f32;
                    for j in 0..valid {
                        let w = (scores[j] - m_new).exp();
                        weights[j] = w;
                        p_sum += w;
                    }

                    let v_p = &v[j0 * kv_stride + kvh * d..];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            accumulate_avx2(
                                acc.as_mut_ptr(),
                                corr,
                                weights.as_ptr(),
                                v_p.as_ptr(),
                                kv_stride,
                                valid,
                                d,
                            );
                        }
                    } else {
                        accumulate_scalar(acc, corr, weights, v_p, kv_stride, valid, d);
                    }

                    l_curr = l_curr * corr + p_sum;
                    m_curr = m_new;
                }

                let inv_l = if l_curr > 0.0 { 1.0 / l_curr } else { 0.0 };
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add(head * d), d) };
                for e in 0..d {
                    dst[e] = acc[e] * inv_l;
                }
            });
        };
        if hq <= 1 || seq_kv * hq * d < 65_536 {
            (0..hq).for_each(run_head);
        } else {
            (0..hq).into_par_iter().for_each(run_head);
        }
        return;
    }

    let n_panels = seq_kv.div_ceil(KP);

    // 1) Transpose K once per KV head into contiguous 64-key panels:
    //    kt_all[kvh][panel][e * KP + j] = k[(panel*KP + j) * kv_stride + kvh * d + e]
    //    and pack V per KV head into contiguous [seq_kv, d] for L1-friendly streaming.
    let kt_head_elems = n_panels * d * KP;
    let mut kt_all = vec![0.0f32; hkv * kt_head_elems];
    let mut v_all = vec![0.0f32; hkv * seq_kv * d];

    for kvh in 0..hkv {
        let kt_h = &mut kt_all[kvh * kt_head_elems..(kvh + 1) * kt_head_elems];
        let v_h = &mut v_all[kvh * seq_kv * d..(kvh + 1) * seq_kv * d];
        for p in 0..n_panels {
            let j0 = p * KP;
            let valid = KP.min(seq_kv - j0);
            let kt_p = &mut kt_h[p * d * KP..(p + 1) * d * KP];
            for j in 0..valid {
                let k_src = &k[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                let v_src = &v[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                v_h[(j0 + j) * d..(j0 + j + 1) * d].copy_from_slice(v_src);
                for e in 0..d {
                    kt_p[e * KP + j] = k_src[e];
                }
            }
        }
    }

    // 2) Parallelize over (head, q_block)
    let q_blocks = seq_q.div_ceil(QB);
    let total_tasks = hq * q_blocks;
    let out_ptr = SendPtr(out.as_mut_ptr());

    let run_task = |task_idx: usize| {
        let out_ptr = &out_ptr;
        let head = task_idx / q_blocks;
        let qb = task_idx % q_blocks;
        let kvh = head / group;
        let q0 = qb * QB;
        let q1 = (q0 + QB).min(seq_q);

        let kt_h = &kt_all[kvh * kt_head_elems..(kvh + 1) * kt_head_elems];
        let v_h = &v_all[kvh * seq_kv * d..(kvh + 1) * seq_kv * d];

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.scores.len() < KP {
                sc.scores.resize(KP, 0.0);
            }
            if sc.weights.len() < KP {
                sc.weights.resize(KP, 0.0);
            }
            if sc.acc.len() < d {
                sc.acc.resize(d, 0.0);
            }
            let TlsScratch {
                scores,
                weights,
                acc,
            } = &mut *sc;

            for qi in q0..q1 {
                let q_row = &q[qi * q_stride + head * d..qi * q_stride + (head + 1) * d];
                let max_k = if cfg.causal {
                    (cfg.past_offset + qi + 1).min(seq_kv)
                } else {
                    seq_kv
                };

                acc[..d].fill(0.0);
                let mut m_curr = f32::NEG_INFINITY;
                let mut l_curr = 0.0f32;

                let active_panels = max_k.div_ceil(KP);
                for p in 0..active_panels {
                    let j0 = p * KP;
                    let valid = KP.min(max_k - j0);
                    let kt_p = &kt_h[p * d * KP..(p + 1) * d * KP];

                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            score_panel_avx2(q_row.as_ptr(), kt_p.as_ptr(), d, cfg.scale, scores.as_mut_ptr());
                        }
                    } else {
                        score_panel_scalar(q_row, kt_p, d, valid, cfg.scale, scores);
                    }

                    let mut p_max = f32::NEG_INFINITY;
                    if let Some(mask) = key_mask {
                        for j in 0..valid {
                            let s = scores[j] + mask[j0 + j];
                            scores[j] = s;
                            if s > p_max {
                                p_max = s;
                            }
                        }
                    } else {
                        for j in 0..valid {
                            let s = scores[j];
                            if s > p_max {
                                p_max = s;
                            }
                        }
                    }

                    let m_new = m_curr.max(p_max);
                    let corr = if m_curr.is_finite() {
                        (m_curr - m_new).exp()
                    } else {
                        0.0
                    };

                    let mut p_sum = 0.0f32;
                    for j in 0..valid {
                        let w = (scores[j] - m_new).exp();
                        weights[j] = w;
                        p_sum += w;
                    }

                    let v_p = &v_h[j0 * d..];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            accumulate_avx2(
                                acc.as_mut_ptr(),
                                corr,
                                weights.as_ptr(),
                                v_p.as_ptr(),
                                d,
                                valid,
                                d,
                            );
                        }
                    } else {
                        accumulate_scalar(acc, corr, weights, v_p, d, valid, d);
                    }

                    l_curr = l_curr * corr + p_sum;
                    m_curr = m_new;
                }

                let inv_l = if l_curr > 0.0 { 1.0 / l_curr } else { 0.0 };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.0.add(qi * q_stride + head * d), d)
                };
                for e in 0..d {
                    dst[e] = acc[e] * inv_l;
                }
            }
        });
    };

    if total_tasks <= 1 || seq_q * seq_kv * hq * d < 65_536 {
        (0..total_tasks).for_each(run_task);
    } else {
        (0..total_tasks).into_par_iter().for_each(run_task);
    }
}

/// 64-Key panel streaming attention without additive key mask (bidirectional ViT & causal GQA LLM).
pub fn stream_attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    cfg: &CpuStreamAttnCfg,
    out: &mut [f32],
) {
    stream_attention_f32_masked(q, k, v, seq_q, seq_kv, cfg, None, out);
}

/// 64-Key panel streaming attention restricted to a per-query sliding window
/// `| (past_offset + qi) - ki | <= window_radius` (and `ki <= past_offset + qi` if `cfg.causal`).
pub fn stream_attention_f32_windowed(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    cfg: &CpuStreamAttnCfg,
    window_radius: usize,
    key_mask: Option<&[f32]>,
    out: &mut [f32],
) {
    if !cfg.causal
        && seq_q.saturating_add(cfg.past_offset) <= window_radius.saturating_add(1)
        && seq_kv <= window_radius.saturating_add(1)
    {
        stream_attention_f32_masked(q, k, v, seq_q, seq_kv, cfg, key_mask, out);
        return;
    }
    let hq = cfg.num_heads;
    let hkv = cfg.num_kv_heads;
    let d = cfg.head_dim;
    assert!(hkv > 0 && hq % hkv == 0 && d > 0);
    assert_eq!(q.len(), seq_q * hq * d);
    assert_eq!(k.len(), seq_kv * hkv * d);
    assert_eq!(v.len(), seq_kv * hkv * d);
    assert_eq!(out.len(), seq_q * hq * d);
    if let Some(m) = key_mask {
        assert_eq!(m.len(), seq_kv);
    }
    if seq_q == 0 || seq_kv == 0 {
        out.fill(0.0);
        return;
    }

    let group = hq / hkv;
    let q_stride = hq * d;
    let kv_stride = hkv * d;
    let avx2 = use_avx2_fma();
    let n_panels = seq_kv.div_ceil(KP);
    let kt_head_elems = n_panels * d * KP;
    let mut kt_all = vec![0.0f32; hkv * kt_head_elems];
    let mut v_all = vec![0.0f32; hkv * seq_kv * d];

    for kvh in 0..hkv {
        let kt_h = &mut kt_all[kvh * kt_head_elems..(kvh + 1) * kt_head_elems];
        let v_h = &mut v_all[kvh * seq_kv * d..(kvh + 1) * seq_kv * d];
        for p in 0..n_panels {
            let j0 = p * KP;
            let valid = KP.min(seq_kv - j0);
            let kt_p = &mut kt_h[p * d * KP..(p + 1) * d * KP];
            for j in 0..valid {
                let k_src = &k[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                let v_src = &v[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                v_h[(j0 + j) * d..(j0 + j + 1) * d].copy_from_slice(v_src);
                for e in 0..d {
                    kt_p[e * KP + j] = k_src[e];
                }
            }
        }
    }

    let q_blocks = seq_q.div_ceil(QB);
    let total_tasks = hq * q_blocks;
    let out_ptr = SendPtr(out.as_mut_ptr());

    let run_task = |task_idx: usize| {
        let out_ptr = &out_ptr;
        let head = task_idx / q_blocks;
        let qb = task_idx % q_blocks;
        let kvh = head / group;
        let q0 = qb * QB;
        let q1 = (q0 + QB).min(seq_q);

        let kt_h = &kt_all[kvh * kt_head_elems..(kvh + 1) * kt_head_elems];
        let v_h = &v_all[kvh * seq_kv * d..(kvh + 1) * seq_kv * d];

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.scores.len() < KP {
                sc.scores.resize(KP, 0.0);
            }
            if sc.weights.len() < KP {
                sc.weights.resize(KP, 0.0);
            }
            if sc.acc.len() < d {
                sc.acc.resize(d, 0.0);
            }
            let TlsScratch { scores, weights, acc } = &mut *sc;

            for qi in q0..q1 {
                let q_pos = cfg.past_offset + qi;
                let k_lo = q_pos.saturating_sub(window_radius);
                let k_hi = if cfg.causal {
                    (q_pos + 1).min(seq_kv)
                } else {
                    q_pos.saturating_add(window_radius).saturating_add(1).min(seq_kv)
                };
                if k_lo >= k_hi {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.0.add(qi * q_stride + head * d), d)
                    };
                    dst.fill(0.0);
                    continue;
                }
                let q_row = &q[qi * q_stride + head * d..qi * q_stride + (head + 1) * d];
                acc[..d].fill(0.0);
                let mut m_curr = f32::NEG_INFINITY;
                let mut l_curr = 0.0f32;

                let first_panel = k_lo / KP;
                let last_panel = (k_hi - 1) / KP;
                for p in first_panel..=last_panel {
                    let j0 = p * KP;
                    let valid = KP.min(seq_kv - j0);
                    let kt_p = &kt_h[p * d * KP..(p + 1) * d * KP];

                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            score_panel_avx2(q_row.as_ptr(), kt_p.as_ptr(), d, cfg.scale, scores.as_mut_ptr());
                        }
                    } else {
                        score_panel_scalar(q_row, kt_p, d, valid, cfg.scale, scores);
                    }

                    let mut p_max = f32::NEG_INFINITY;
                    for j in 0..valid {
                        let ki = j0 + j;
                        if ki < k_lo || ki >= k_hi {
                            scores[j] = f32::NEG_INFINITY;
                        } else {
                            let s = scores[j] + key_mask.map_or(0.0, |m| m[ki]);
                            scores[j] = s;
                            if s > p_max {
                                p_max = s;
                            }
                        }
                    }
                    if !p_max.is_finite() {
                        continue;
                    }

                    let m_new = m_curr.max(p_max);
                    let corr = if m_curr.is_finite() { (m_curr - m_new).exp() } else { 0.0 };
                    let mut p_sum = 0.0f32;
                    for j in 0..valid {
                        let w = if scores[j].is_finite() { (scores[j] - m_new).exp() } else { 0.0 };
                        weights[j] = w;
                        p_sum += w;
                    }

                    let v_p = &v_h[j0 * d..];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            accumulate_avx2(acc.as_mut_ptr(), corr, weights.as_ptr(), v_p.as_ptr(), d, valid, d);
                        }
                    } else {
                        accumulate_scalar(acc, corr, weights, v_p, d, valid, d);
                    }
                    l_curr = l_curr * corr + p_sum;
                    m_curr = m_new;
                }

                let inv_l = if l_curr > 0.0 { 1.0 / l_curr } else { 0.0 };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.0.add(qi * q_stride + head * d), d)
                };
                for e in 0..d {
                    dst[e] = acc[e] * inv_l;
                }
            }
        });
    };

    if total_tasks <= 1 || seq_q * seq_kv * hq * d < 65_536 {
        (0..total_tasks).for_each(run_task);
    } else {
        (0..total_tasks).into_par_iter().for_each(run_task);
    }
}

/// Sentinel bound representing empty masked intervals in FlashMask-3 4-vector bounds.
pub const MASK_INF: i32 = i32::MAX / 4;
const COLMASK_QB: usize = 16;

/// Column-wise 4-boundary FlashMask-3 representation per key column `ki in 0..seq_kv`.
/// Query indices in `[lts[ki], lte[ki]) U [uts[ki], ute[ki])` are masked out.
#[derive(Clone, Copy, Debug)]
pub struct ColSparseMask4<'a> {
    pub lts: &'a [i32],
    pub lte: &'a [i32],
    pub uts: &'a [i32],
    pub ute: &'a [i32],
}

impl<'a> ColSparseMask4<'a> {
    #[inline]
    pub fn key_masked(&self, ki: usize, qi: i32) -> bool {
        let lt = self.lts[ki] < self.lte[ki] && qi >= self.lts[ki] && qi < self.lte[ki];
        let ut = self.uts[ki] < self.ute[ki] && qi >= self.uts[ki] && qi < self.ute[ki];
        lt || ut
    }
}

/// Normalized conservative 2-interval bounds per key column (empty -> `(MASK_INF, -MASK_INF)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizedKeyIntervals {
    pub s1: i32,
    pub e1: i32,
    pub s2: i32,
    pub e2: i32,
}

/// Normalizes a column's `[lts, lte)` / `[uts, ute)` intervals so empty intervals map to
/// `(MASK_INF, -MASK_INF)` and touching/overlapping LT/UT intervals merge into interval 1.
#[inline]
pub fn normalize_key_intervals(lts: i32, lte: i32, uts: i32, ute: i32) -> NormalizedKeyIntervals {
    let v_lt = lts < lte;
    let v_ut = uts < ute;
    if v_lt && v_ut && ute >= lts && lte >= uts {
        return NormalizedKeyIntervals {
            s1: lts.min(uts),
            e1: lte.max(ute),
            s2: MASK_INF,
            e2: -MASK_INF,
        };
    }
    NormalizedKeyIntervals {
        s1: if v_lt { lts } else { MASK_INF },
        e1: if v_lt { lte } else { -MASK_INF },
        s2: if v_ut { uts } else { MASK_INF },
        e2: if v_ut { ute } else { -MASK_INF },
    }
}

/// 8-bound conservative min/max envelope over a key panel `[panel_start, panel_start + panel_len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyPanelBounds {
    pub s1_min: i32,
    pub s1_max: i32,
    pub e1_min: i32,
    pub e1_max: i32,
    pub s2_min: i32,
    pub s2_max: i32,
    pub e2_min: i32,
    pub e2_max: i32,
}

/// Exact 3-way tile mask classification for FlashMask-3 O(1) block skipping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileMaskClass {
    /// Entire `[q0, q1) x panel` tile is masked out (0 loads, 0 FMA, 0 exp).
    Skip,
    /// Entire `[q0, q1) x panel` tile is unmasked (branchless fast path).
    Unmasked,
    /// Mixed tile requiring element-wise mask evaluation.
    Partial,
}

/// Computes the 8-scalar panel envelope across `mask[panel_start..panel_start + panel_len]`.
pub fn build_panel_bounds(
    mask: &ColSparseMask4<'_>,
    panel_start: usize,
    panel_len: usize,
) -> KeyPanelBounds {
    let mut b = KeyPanelBounds {
        s1_min: MASK_INF,
        s1_max: -MASK_INF,
        e1_min: MASK_INF,
        e1_max: -MASK_INF,
        s2_min: MASK_INF,
        s2_max: -MASK_INF,
        e2_min: MASK_INF,
        e2_max: -MASK_INF,
    };
    if panel_len == 0 {
        return b;
    }
    for ki in panel_start..panel_start + panel_len {
        let iv = normalize_key_intervals(mask.lts[ki], mask.lte[ki], mask.uts[ki], mask.ute[ki]);
        b.s1_min = b.s1_min.min(iv.s1);
        b.s1_max = b.s1_max.max(iv.s1);
        b.e1_min = b.e1_min.min(iv.e1);
        b.e1_max = b.e1_max.max(iv.e1);
        b.s2_min = b.s2_min.min(iv.s2);
        b.s2_max = b.s2_max.max(iv.s2);
        b.e2_min = b.e2_min.min(iv.e2);
        b.e2_max = b.e2_max.max(iv.e2);
    }
    b
}

/// Lossless O(1) 3-way tile classifier over query interval `[q0, q1)` against panel bounds `b`.
#[inline]
pub fn classify_panel(b: &KeyPanelBounds, q0: i32, q1: i32) -> TileMaskClass {
    let skip1 = b.s1_max <= q0 && b.e1_min >= q1;
    let skip2 = b.s2_max <= q0 && b.e2_min >= q1;
    if skip1 || skip2 {
        return TileMaskClass::Skip;
    }
    let unmasked1 = b.e1_max <= q0 || b.s1_min >= q1;
    let unmasked2 = b.e2_max <= q0 || b.s2_min >= q1;
    if unmasked1 && unmasked2 {
        TileMaskClass::Unmasked
    } else {
        TileMaskClass::Partial
    }
}

/// 64-key panel streaming attention with FlashMask-3 column-wise 4-boundary sparse masking (`F32` accum).
pub fn stream_attention_colmask_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    cfg: &CpuStreamAttnCfg,
    mask: &ColSparseMask4<'_>,
    out: &mut [f32],
) {
    assert!(cfg.num_heads > 0 && cfg.num_kv_heads > 0 && cfg.head_dim > 0);
    assert!(cfg.num_heads % cfg.num_kv_heads == 0);
    assert!(mask.lts.len() >= seq_kv && mask.lte.len() >= seq_kv);
    assert!(mask.uts.len() >= seq_kv && mask.ute.len() >= seq_kv);
    let (hq, hkv, d) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    assert_eq!(q.len(), seq_q * hq * d);
    assert_eq!(k.len(), seq_kv * hkv * d);
    assert_eq!(v.len(), seq_kv * hkv * d);
    assert_eq!(out.len(), seq_q * hq * d);

    if seq_q == 0 || seq_kv == 0 {
        out.fill(0.0);
        return;
    }

    let group = hq / hkv;
    let q_stride = hq * d;
    let kv_stride = hkv * d;
    let avx2 = use_avx2_fma();
    let n_panels = seq_kv.div_ceil(KP);
    let kt_head_elems = n_panels * d * KP;
    let panel_bounds: Vec<KeyPanelBounds> = (0..n_panels)
        .map(|pi| {
            let p_start = pi * KP;
            let p_len = (seq_kv - p_start).min(KP);
            build_panel_bounds(mask, p_start, p_len)
        })
        .collect();

    let mut kt_all = vec![0.0f32; hkv * kt_head_elems];
    let mut v_all = vec![0.0f32; hkv * seq_kv * d];
    for kvh in 0..hkv {
        let kt_h = &mut kt_all[kvh * kt_head_elems..(kvh + 1) * kt_head_elems];
        let v_h = &mut v_all[kvh * seq_kv * d..(kvh + 1) * seq_kv * d];
        for p in 0..n_panels {
            let j0 = p * KP;
            let valid = KP.min(seq_kv - j0);
            let kt_p = &mut kt_h[p * d * KP..(p + 1) * d * KP];
            for j in 0..valid {
                let k_src = &k[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                let v_src = &v[(j0 + j) * kv_stride + kvh * d..(j0 + j) * kv_stride + (kvh + 1) * d];
                v_h[(j0 + j) * d..(j0 + j + 1) * d].copy_from_slice(v_src);
                for e in 0..d {
                    kt_p[e * KP + j] = k_src[e];
                }
            }
        }
    }

    let n_q_blocks = seq_q.div_ceil(COLMASK_QB);
    let total_tasks = hq * n_q_blocks;
    let out_ptr = SendPtr(out.as_mut_ptr());

    let run_task = |task: usize| {
        let out_ptr = &out_ptr;
        let head = task / n_q_blocks;
        let q_blk = task % n_q_blocks;
        let kv_head = head / group;
        let qb_start = q_blk * COLMASK_QB;
        let qb_end = (qb_start + COLMASK_QB).min(seq_q);
        let q0_global = (cfg.past_offset + qb_start) as i32;
        let q1_global = (cfg.past_offset + qb_end) as i32;

        let kt_h = &kt_all[kv_head * kt_head_elems..(kv_head + 1) * kt_head_elems];
        let v_h = &v_all[kv_head * seq_kv * d..(kv_head + 1) * seq_kv * d];

        SCRATCH.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.scores.len() < KP {
                st.scores.resize(KP, 0.0);
            }
            if st.weights.len() < KP {
                st.weights.resize(KP, 0.0);
            }
            if st.acc.len() < d {
                st.acc.resize(d, 0.0);
            }
            let TlsScratch { scores, weights, acc } = &mut *st;

            for qi in qb_start..qb_end {
                let q_global = (cfg.past_offset + qi) as i32;
                let max_valid_kv = if cfg.causal {
                    (cfg.past_offset + qi + 1).min(seq_kv)
                } else {
                    seq_kv
                };
                if max_valid_kv == 0 {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.0.add(qi * q_stride + head * d), d)
                    };
                    dst.fill(0.0);
                    continue;
                }
                let qp = &q[qi * q_stride + head * d..qi * q_stride + (head + 1) * d];
                let mut m_curr = f32::NEG_INFINITY;
                let mut l_curr = 0.0f32;
                acc[..d].fill(0.0);

                let active_panels = max_valid_kv.div_ceil(KP);
                for pi in 0..active_panels {
                    let cls = classify_panel(&panel_bounds[pi], q0_global, q1_global);
                    if cls == TileMaskClass::Skip {
                        continue;
                    }
                    let panel_start = pi * KP;
                    let valid = (max_valid_kv - panel_start).min(KP);
                    if valid == 0 {
                        break;
                    }
                    let ktp = &kt_h[pi * d * KP..(pi + 1) * d * KP];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            score_panel_avx2(qp.as_ptr(), ktp.as_ptr(), d, cfg.scale, scores.as_mut_ptr());
                        }
                    } else {
                        score_panel_scalar(qp, ktp, d, valid, cfg.scale, scores);
                    }

                    let mut m_block = f32::NEG_INFINITY;
                    match cls {
                        TileMaskClass::Skip => unreachable!(),
                        TileMaskClass::Unmasked => {
                            for j in 0..valid {
                                m_block = m_block.max(scores[j]);
                            }
                        }
                        TileMaskClass::Partial => {
                            for j in 0..valid {
                                if mask.key_masked(panel_start + j, q_global) {
                                    scores[j] = f32::NEG_INFINITY;
                                } else {
                                    m_block = m_block.max(scores[j]);
                                }
                            }
                        }
                    }
                    if !m_block.is_finite() {
                        continue;
                    }

                    let m_new = m_curr.max(m_block);
                    let mut p_sum = 0.0f32;
                    for j in 0..valid {
                        let w = if scores[j].is_finite() {
                            (scores[j] - m_new).exp()
                        } else {
                            0.0
                        };
                        weights[j] = w;
                        p_sum += w;
                    }
                    let alpha = if m_curr.is_finite() {
                        (m_curr - m_new).exp()
                    } else {
                        0.0
                    };
                    let vp = &v_h[panel_start * d..];
                    if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            accumulate_avx2(acc.as_mut_ptr(), alpha, weights.as_ptr(), vp.as_ptr(), d, valid, d);
                        }
                    } else {
                        accumulate_scalar(acc, alpha, weights, vp, d, valid, d);
                    }
                    l_curr = l_curr * alpha + p_sum;
                    m_curr = m_new;
                }

                let inv_l = if l_curr > 0.0 { 1.0 / l_curr } else { 0.0 };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.0.add(qi * q_stride + head * d), d)
                };
                for e in 0..d {
                    dst[e] = acc[e] * inv_l;
                }
            }
        });
    };

    if total_tasks <= 1 || seq_q * seq_kv * hq * d < 65_536 {
        (0..total_tasks).for_each(run_task);
    } else {
        (0..total_tasks).into_par_iter().for_each(run_task);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(n: usize, salt: u32) -> Vec<f32> {
        let mut x = 0x9E37_79B9u32 ^ salt.wrapping_mul(2_654_435_761);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn reference_attn(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_kv: usize,
        cfg: &CpuStreamAttnCfg,
        key_mask: Option<&[f32]>,
    ) -> Vec<f32> {
        let (hq, hkv, d) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let group = hq / hkv;
        let mut out = vec![0.0f32; seq_q * hq * d];
        for h in 0..hq {
            let kvh = h / group;
            for qi in 0..seq_q {
                let max_k = if cfg.causal {
                    (cfg.past_offset + qi + 1).min(seq_kv)
                } else {
                    seq_kv
                };
                let mut scores = vec![f32::NEG_INFINITY; max_k];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..max_k {
                    let mut dot = 0.0f64;
                    for e in 0..d {
                        dot += (q[(qi * hq + h) * d + e] as f64)
                            * (k[(ki * hkv + kvh) * d + e] as f64);
                    }
                    let mut s = (dot * cfg.scale as f64) as f32;
                    if let Some(m) = key_mask {
                        s += m[ki];
                    }
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut denom = 0.0f64;
                let mut exps = vec![0.0f64; max_k];
                for ki in 0..max_k {
                    let w = ((scores[ki] - mx) as f64).exp();
                    exps[ki] = w;
                    denom += w;
                }
                for e in 0..d {
                    let mut acc = 0.0f64;
                    for ki in 0..max_k {
                        acc += exps[ki] * (v[(ki * hkv + kvh) * d + e] as f64);
                    }
                    out[(qi * hq + h) * d + e] = (acc / denom) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn siglip2_head_dim_72_zero_scalar_fallback_and_accurate() {
        // Gate 2-B: SigLIP2-so400m (16 heads x 72 head_dim, seq = 137 > KP=64)
        let cfg = CpuStreamAttnCfg {
            num_heads: 16,
            num_kv_heads: 16,
            head_dim: 72,
            scale: 1.0 / (72.0f32).sqrt(),
            causal: false,
            past_offset: 0,
        };
        let seq = 137;
        let q = det(seq * 16 * 72, 10);
        let k = det(seq * 16 * 72, 11);
        let v = det(seq * 16 * 72, 12);
        let mut out = vec![0.0f32; q.len()];

        reset_attn_scalar_tail_hits();
        stream_attention_f32(&q, &k, &v, seq, seq, &cfg, &mut out);
        assert_eq!(
            attn_scalar_tail_hits(),
            0,
            "head_dim=72 (64+8) MUST NOT hit scalar tail fallback!"
        );

        let want = reference_attn(&q, &k, &v, seq, seq, &cfg, None);
        let max_err = out
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "head_dim=72 max_err {max_err}");
    }

    #[test]
    fn gqa_causal_decode_and_prefill_with_key_mask() {
        // GQA causal decode (Hq=8, Hkv=2, head_dim=128, past=70, seq_q=5, seq_kv=75)
        let cfg = CpuStreamAttnCfg {
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 128,
            scale: 1.0 / (128.0f32).sqrt(),
            causal: true,
            past_offset: 70,
        };
        let q = det(5 * 8 * 128, 20);
        let k = det(75 * 2 * 128, 21);
        let v = det(75 * 2 * 128, 22);
        let mut out = vec![0.0f32; q.len()];
        stream_attention_f32(&q, &k, &v, 5, 75, &cfg, &mut out);
        let want = reference_attn(&q, &k, &v, 5, 75, &cfg, None);
        let max_err = out
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "gqa causal max_err {max_err}");

        // Masked bidirectional text attention (SigLIP2 text: seq=64, 16 heads x 72)
        let tcfg = CpuStreamAttnCfg {
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 72,
            scale: 1.0 / (72.0f32).sqrt(),
            causal: false,
            past_offset: 0,
        };
        let mask: Vec<f32> = (0..64).map(|i| if i < 20 { 0.0 } else { -1e9 }).collect();
        let q2 = det(64 * 4 * 72, 30);
        let k2 = det(64 * 4 * 72, 31);
        let v2 = det(64 * 4 * 72, 32);
        let mut out2 = vec![0.0f32; q2.len()];
        stream_attention_f32_masked(&q2, &k2, &v2, 64, 64, &tcfg, Some(&mask), &mut out2);
        let want2 = reference_attn(&q2, &k2, &v2, 64, 64, &tcfg, Some(&mask));
        let max_err2 = out2
            .iter()
            .zip(want2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err2 < 1e-5, "masked text attn max_err {max_err2}");
    }

    #[test]
    fn single_query_decode_zero_transpose_matches_reference() {
        // 1) SigLIP2 MAP-head style (seq_q = 1, 16 heads, head_dim = 72, seq_kv = 137) — 0 scalar tail hits
        let cfg_map = CpuStreamAttnCfg {
            num_heads: 16,
            num_kv_heads: 16,
            head_dim: 72,
            scale: 1.0 / (72.0f32).sqrt(),
            causal: false,
            past_offset: 0,
        };
        let q1 = det(16 * 72, 40);
        let k1 = det(137 * 16 * 72, 41);
        let v1 = det(137 * 16 * 72, 42);
        let mut out1 = vec![0.0f32; q1.len()];
        reset_attn_scalar_tail_hits();
        stream_attention_f32(&q1, &k1, &v1, 1, 137, &cfg_map, &mut out1);
        assert_eq!(attn_scalar_tail_hits(), 0, "seq_q=1 head_dim=72 must not hit scalar tail");
        let want1 = reference_attn(&q1, &k1, &v1, 1, 137, &cfg_map, None);
        let err1 = out1.iter().zip(want1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err1 < 1e-5, "seq_q=1 MAP head max_err {err1}");

        // 2) Qwen3.5 GQA causal decode (seq_q = 1, Hq = 8, Hkv = 2, head_dim = 256, past = 140, seq_kv = 141)
        let cfg_qwen = CpuStreamAttnCfg {
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            scale: 1.0 / (256.0f32).sqrt(),
            causal: true,
            past_offset: 140,
        };
        let q2 = det(8 * 256, 50);
        let k2 = det(141 * 2 * 256, 51);
        let v2 = det(141 * 2 * 256, 52);
        let mask: Vec<f32> = (0..141).map(|i| if i < 100 { 0.0 } else { -1e9 }).collect();
        let mut out2 = vec![0.0f32; q2.len()];
        stream_attention_f32_masked(&q2, &k2, &v2, 1, 141, &cfg_qwen, Some(&mask), &mut out2);
        let want2 = reference_attn(&q2, &k2, &v2, 1, 141, &cfg_qwen, Some(&mask));
        let err2 = out2.iter().zip(want2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err2 < 1e-5, "seq_q=1 GQA masked decode max_err {err2}");
    }

    #[test]
    fn sliding_window_streaming_matches_exact_reference() {
        let seq = 180;
        let radius = 33;
        let cfg = CpuStreamAttnCfg {
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            scale: 1.0 / 8.0,
            causal: false,
            past_offset: 0,
        };
        let q = det(seq * 4 * 64, 71);
        let k = det(seq * 2 * 64, 72);
        let v = det(seq * 2 * 64, 73);
        let mut got = vec![0.0f32; q.len()];
        stream_attention_f32_windowed(&q, &k, &v, seq, seq, &cfg, radius, None, &mut got);

        let group = 2;
        let mut want = vec![0.0f32; q.len()];
        for h in 0..4 {
            let kvh = h / group;
            for qi in 0..seq {
                let lo = qi.saturating_sub(radius);
                let hi = (qi + radius + 1).min(seq);
                let mut scores = Vec::with_capacity(hi - lo);
                let mut mx = f64::NEG_INFINITY;
                for ki in lo..hi {
                    let mut dot = 0.0f64;
                    for e in 0..64 {
                        dot += (q[(qi * 4 + h) * 64 + e] as f64) * (k[(ki * 2 + kvh) * 64 + e] as f64);
                    }
                    let s = dot * cfg.scale as f64;
                    scores.push(s);
                    mx = mx.max(s);
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let denom: f64 = exps.iter().sum();
                for e in 0..64 {
                    let mut acc = 0.0f64;
                    for (idx, ki) in (lo..hi).enumerate() {
                        acc += exps[idx] * (v[(ki * 2 + kvh) * 64 + e] as f64);
                    }
                    want[(qi * 4 + h) * 64 + e] = (acc / denom) as f32;
                }
            }
        }
        let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "sliding window max_err={max_err}");
    }

    #[test]
    fn colmask4_classifier_safety_and_attention_parity() {
        // Fuzz 200 diverse variable-length FlashMask-3 4-vector patterns and verify SafetyErrors == 0
        // and attention max_abs_err < 1e-5 vs F64 dense reference.
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next_u32 = || -> u32 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        };

        for case in 0..200usize {
            let seq = 17 + (next_u32() as usize % 150);
            let mut lts = vec![0i32; seq];
            let mut lte = vec![0i32; seq];
            let mut uts = vec![0i32; seq];
            let mut ute = vec![0i32; seq];
            for k in 0..seq {
                let mode = (case + k) % 4;
                if mode == 0 {
                    let b_end = ((k / 16) + 1) * 16;
                    lts[k] = (b_end.min(seq)) as i32;
                    lte[k] = seq as i32;
                    uts[k] = 0;
                    ute[k] = if k >= 24 { ((k / 16) * 16) as i32 } else { 0 };
                } else {
                    lts[k] = (next_u32() as usize % (seq + 1)) as i32;
                    lte[k] = (next_u32() as usize % (seq + 1)) as i32;
                    uts[k] = (next_u32() as usize % (seq + 1)) as i32;
                    ute[k] = (next_u32() as usize % (seq + 1)) as i32;
                }
            }
            let mask = ColSparseMask4 {
                lts: &lts,
                lte: &lte,
                uts: &uts,
                ute: &ute,
            };
            let n_panels = (seq + KP - 1) / KP;
            let n_q_blocks = (seq + COLMASK_QB - 1) / COLMASK_QB;
            for pi in 0..n_panels {
                let ps = pi * KP;
                let plen = (seq - ps).min(KP);
                let b = build_panel_bounds(&mask, ps, plen);
                for qb in 0..n_q_blocks {
                    let q0 = (qb * COLMASK_QB) as i32;
                    let q1 = ((qb * COLMASK_QB + COLMASK_QB).min(seq)) as i32;
                    match classify_panel(&b, q0, q1) {
                        TileMaskClass::Skip => {
                            for qi in q0..q1 {
                                for ki in ps..ps + plen {
                                    assert!(mask.key_masked(ki, qi), "false Skip at q={qi} k={ki}");
                                }
                            }
                        }
                        TileMaskClass::Unmasked => {
                            for qi in q0..q1 {
                                for ki in ps..ps + plen {
                                    assert!(!mask.key_masked(ki, qi), "false Unmasked at q={qi} k={ki}");
                                }
                            }
                        }
                        TileMaskClass::Partial => {}
                    }
                }
            }
        }

        // Exact attention parity on counterfactual Share Question tree [P_vis(20) | P_txt(12) | B+(32) | B-(32)]
        let (lv, l0, s_neg, n_tot) = (20usize, 32usize, 64usize, 96usize);
        let mut lts = vec![0i32; n_tot];
        let mut lte = vec![0i32; n_tot];
        let mut uts = vec![0i32; n_tot];
        let mut ute = vec![0i32; n_tot];
        for k in 0..lv {
            lts[k] = s_neg as i32;
            lte[k] = n_tot as i32;
            uts[k] = 0;
            ute[k] = k as i32;
        }
        for k in lv..l0 {
            lts[k] = n_tot as i32;
            lte[k] = n_tot as i32;
            uts[k] = 0;
            ute[k] = k as i32;
        }
        for (sb, eb) in [(32usize, 48usize), (48, 64), (64, 80), (80, 96)] {
            for k in sb..eb {
                lts[k] = eb as i32;
                lte[k] = n_tot as i32;
                uts[k] = 0;
                ute[k] = k as i32;
            }
        }
        let cfg = CpuStreamAttnCfg {
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            scale: 1.0 / 8.0,
            causal: true,
            past_offset: 0,
        };
        let mask = ColSparseMask4 {
            lts: &lts,
            lte: &lte,
            uts: &uts,
            ute: &ute,
        };
        let q = det(n_tot * 4 * 64, 101);
        let k = det(n_tot * 2 * 64, 102);
        let v = det(n_tot * 2 * 64, 103);
        let mut got = vec![0.0f32; q.len()];
        stream_attention_colmask_f32(&q, &k, &v, n_tot, n_tot, &cfg, &mask, &mut got);

        let mut want = vec![0.0f32; q.len()];
        let group = 2;
        for h in 0..4 {
            let kvh = h / group;
            for qi in 0..n_tot {
                let mut scores = vec![f64::NEG_INFINITY; qi + 1];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    if mask.key_masked(ki, qi as i32) {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for e in 0..64 {
                        dot += (q[(qi * 4 + h) * 64 + e] as f64) * (k[(ki * 2 + kvh) * 64 + e] as f64);
                    }
                    let s = dot * cfg.scale as f64;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                if !mx.is_finite() {
                    continue;
                }
                let exps: Vec<f64> = scores
                    .iter()
                    .map(|&s| if s.is_finite() { (s - mx).exp() } else { 0.0 })
                    .collect();
                let denom: f64 = exps.iter().sum();
                for e in 0..64 {
                    let mut acc = 0.0f64;
                    for ki in 0..=qi {
                        acc += exps[ki] * (v[(ki * 2 + kvh) * 64 + e] as f64);
                    }
                    want[(qi * 4 + h) * 64 + e] = (acc / denom) as f32;
                }
            }
        }
        let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "colmask4 max_err={max_err}");
    }
}
