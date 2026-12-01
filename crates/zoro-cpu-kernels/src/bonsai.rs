//! Ternary Bonsai (`Q2_0_G128`: symmetric `{-1, 0, +1}` 32 B + lossless `FP16` scale 2 B = 34 B per 128 weights)
//! and signed Block-128 Fast Walsh-Hadamard Transform (`H(s ⊙ x)`).
//!
//! Binary block layout per 128 weights (`BLOCK_BYTES = 34`, matching `Q8_0` stride):
//! - `bytes[0..2]`: IEEE-754 binary16 scale `d` (little-endian)
//! - `bytes[2..34]`: 32 bytes packing 128 2-bit codes (4 per byte, LSB-first):
//!   - `0b00 (0)` -> `0`
//!   - `0b01 (1)` -> `+1`
//!   - `0b10 (2)` -> `-1`
//!   - `0b11 (3)` -> `0`

use rayon::prelude::*;

use crate::is_force_scalar;

pub const BLOCK_ELEMS: usize = 128;
pub const BLOCK_BYTES: usize = 34;
/// `1 / sqrt(128)` for orthonormal 128-point Walsh-Hadamard transform (`H = H^T = H^{-1}`).
pub const INV_SQRT_128: f32 = 0.088_388_35;

/// Decode IEEE-754 binary16 bits to `f32` (zero-dependency pure bitwise).
#[inline(always)]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize subnormal
            let shift = frac.leading_zeros() - 21; // frac bit 10 -> bit 31
            let m = (frac << shift) & 0x03FF;
            let e = 127 - 14 - shift;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13) | if frac != 0 { 0x0040_0000 } else { 0 }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Encode `f32` to nearest IEEE-754 binary16 bits (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs >= 0x7F80_0000 {
        // Inf or NaN
        return sign | 0x7C00 | if abs > 0x7F80_0000 { 0x0200 } else { 0 };
    }
    if abs > 0x477F_E000 {
        // Overflow -> +-Inf
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        // Subnormal or underflow in f16 (2^-14 = 0x3880_0000)
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32;
        let mant = 0x0080_0000 | (abs & 0x007F_FFFF);
        let shift = (126 - exp) as u32; // shift in [14, 24] for exp in [102, 112]
        if shift >= 25 {
            return sign;
        }
        let sticky_mask = (1u32 << shift) - 1;
        let q = mant >> shift;
        let rem = mant & sticky_mask;
        let half = 1u32 << (shift - 1);
        let round = if rem > half || (rem == half && (q & 1) != 0) { 1 } else { 0 };
        return sign | ((q + round) as u16);
    }
    // Normal f16
    let rebiased = abs - ((127 - 15) << 23);
    let q = rebiased >> 13;
    let rem = rebiased & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) { 1 } else { 0 };
    sign | ((q + round) as u16)
}

#[inline(always)]
pub fn decode_code(bits2: u8) -> i8 {
    // 0 -> 0, 1 -> +1, 2 -> -1, 3 -> 0
    (bits2 & 1) as i8 - ((bits2 >> 1) & 1) as i8
}

#[inline(always)]
fn fwht_128_signed_block(x: &[f32], sign_byte_slice: &[u8], out: &mut [f32]) {
    debug_assert_eq!(x.len(), BLOCK_ELEMS);
    debug_assert_eq!(sign_byte_slice.len(), BLOCK_ELEMS / 8);
    debug_assert_eq!(out.len(), BLOCK_ELEMS);

    for b in 0..16 {
        let sb = sign_byte_slice[b];
        let base = b * 8;
        for bit in 0..8 {
            let v = x[base + bit];
            out[base + bit] = if ((sb >> bit) & 1) != 0 { -v } else { v };
        }
    }

    let mut h = 1usize;
    while h < BLOCK_ELEMS {
        let step = h * 2;
        for start in (0..BLOCK_ELEMS).step_by(step) {
            for j in start..start + h {
                let a = out[j];
                let b = out[j + h];
                out[j] = a + b;
                out[j + h] = a - b;
            }
        }
        h = step;
    }

    for v in out.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

/// Apply signed Block-128 orthonormal Walsh-Hadamard transform `out = H(s ⊙ x)` to `[M, K]`.
/// `sign_bits` has length `K / 8` (bit `j` = `(sign_bits[j >> 3] >> (j & 7)) & 1`, `1` => `-1`, `0` => `+1`).
pub fn fwht_128_signed(x: &[f32], sign_bits: &[u8], m: usize, k: usize, out: &mut [f32]) {
    assert!(k > 0 && k.is_multiple_of(BLOCK_ELEMS), "k={k} must be a multiple of 128");
    assert_eq!(sign_bits.len(), k / 8);
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * k);

    let sign_block_bytes = BLOCK_ELEMS / 8;
    let process_row = |(xr, or): (&[f32], &mut [f32])| {
        for (blk_x, (sb, blk_o)) in xr
            .chunks_exact(BLOCK_ELEMS)
            .zip(sign_bits.chunks_exact(sign_block_bytes).zip(or.chunks_exact_mut(BLOCK_ELEMS)))
        {
            fwht_128_signed_block(blk_x, sb, blk_o);
        }
    };

    if m >= 8 && !is_force_scalar() {
        x.par_chunks_exact(k).zip(out.par_chunks_exact_mut(k)).for_each(process_row);
    } else {
        x.chunks_exact(k).zip(out.chunks_exact_mut(k)).for_each(process_row);
    }
}

/// Exact globally L2-optimal symmetric ternary encoding per 128-element group into 34-byte `Q2_0_G128` blocks.
/// For each 128-group, sorts `|w_rot|` descending and finds `k* = argmax (Σ_{i=1..k} |w|_{(i)})^2 / k`,
/// stores `d = f16(S_{k*} / k*)` and codes `{-1, 0, +1}` minimizing `||w - d * q||_2^2`.
pub fn encode_q2_0_g128_row_exact(w_rot: &[f32], k: usize, out_blocks: &mut [u8]) {
    assert!(k > 0 && k.is_multiple_of(BLOCK_ELEMS));
    assert_eq!(w_rot.len(), k);
    let nb = k / BLOCK_ELEMS;
    assert_eq!(out_blocks.len(), nb * BLOCK_BYTES);

    let mut pairs = [(0.0f32, 0usize); BLOCK_ELEMS];
    let mut codes = [0u8; BLOCK_ELEMS];
    for (g, blk_out) in out_blocks.chunks_exact_mut(BLOCK_BYTES).enumerate() {
        let blk = &w_rot[g * BLOCK_ELEMS..(g + 1) * BLOCK_ELEMS];
        for (i, &val) in blk.iter().enumerate() {
            pairs[i] = (val.abs(), i);
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut best_obj = 0.0f64;
        let mut best_k = 0usize;
        let mut best_sum = 0.0f64;
        let mut sum = 0.0f64;
        for (idx, &(av, _)) in pairs.iter().enumerate() {
            sum += av as f64;
            let cnt = (idx + 1) as f64;
            let obj = (sum * sum) / cnt;
            if obj > best_obj {
                best_obj = obj;
                best_k = idx + 1;
                best_sum = sum;
            }
        }

        if best_k == 0 || best_obj <= 0.0 {
            blk_out.fill(0);
            continue;
        }

        let d_raw = (best_sum / best_k as f64) as f32;
        let d_bits = f32_to_f16_bits(d_raw);
        let d = f16_bits_to_f32(d_bits);
        let thresh = 0.5f32 * d;

        for (i, &val) in blk.iter().enumerate() {
            codes[i] = if val > thresh {
                1
            } else if val < -thresh {
                2
            } else {
                0
            };
        }

        blk_out[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for (bi, quad) in codes.chunks_exact(4).enumerate() {
            blk_out[2 + bi] = quad[0] | (quad[1] << 2) | (quad[2] << 4) | (quad[3] << 6);
        }
    }
}

/// Dequantize one `Q2_0_G128`-encoded row `[k/128 * 34]` into `out [k]`.
pub fn dequant_q2_0_g128_row(blocks: &[u8], k: usize, out: &mut [f32]) {
    assert!(k > 0 && k.is_multiple_of(BLOCK_ELEMS));
    let nb = k / BLOCK_ELEMS;
    assert_eq!(blocks.len(), nb * BLOCK_BYTES);
    assert_eq!(out.len(), k);

    for (blk_in, blk_out) in blocks.chunks_exact(BLOCK_BYTES).zip(out.chunks_exact_mut(BLOCK_ELEMS)) {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk_in[0], blk_in[1]]));
        for (bi, &byte) in blk_in[2..34].iter().enumerate() {
            let base = bi * 4;
            blk_out[base] = (decode_code(byte & 3) as f32) * d;
            blk_out[base + 1] = (decode_code((byte >> 2) & 3) as f32) * d;
            blk_out[base + 2] = (decode_code((byte >> 4) & 3) as f32) * d;
            blk_out[base + 3] = (decode_code((byte >> 6) & 3) as f32) * d;
        }
    }
}

/// Exact scalar zero-multiply reference `out[M, N] = x_rot[M, K] · Q2(W_rot)^T`.
/// Inside each 128-element group only additions/subtractions happen; once per 128 elements we multiply by `d`.
pub fn q2_0_g128_matmul_scalar(x_rot: &[f32], blocks: &[u8], m: usize, n: usize, k: usize, out: &mut [f32]) {
    assert!(k > 0 && k.is_multiple_of(BLOCK_ELEMS));
    let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(blocks.len(), n * row_bytes);
    assert_eq!(out.len(), m * n);

    for r in 0..m {
        let xr = &x_rot[r * k..(r + 1) * k];
        let or = &mut out[r * n..(r + 1) * n];
        for (c, dst) in or.iter_mut().enumerate() {
            let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
            let mut acc = 0.0f32;
            for (g, blk) in wrow.chunks_exact(BLOCK_BYTES).enumerate() {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let xg = &xr[g * BLOCK_ELEMS..(g + 1) * BLOCK_ELEMS];
                let mut sum = 0.0f32;
                for (bi, &byte) in blk[2..34].iter().enumerate() {
                    let b = bi * 4;
                    let c0 = byte & 3;
                    let c1 = (byte >> 2) & 3;
                    let c2 = (byte >> 4) & 3;
                    let c3 = (byte >> 6) & 3;
                    if c0 == 1 {
                        sum += xg[b];
                    } else if c0 == 2 {
                        sum -= xg[b];
                    }
                    if c1 == 1 {
                        sum += xg[b + 1];
                    } else if c1 == 2 {
                        sum -= xg[b + 1];
                    }
                    if c2 == 1 {
                        sum += xg[b + 2];
                    } else if c2 == 2 {
                        sum -= xg[b + 2];
                    }
                    if c3 == 1 {
                        sum += xg[b + 3];
                    } else if c3 == 2 {
                        sum -= xg[b + 3];
                    }
                }
                acc = d.mul_add(sum, acc);
            }
            *dst = acc;
        }
    }
}

#[inline(always)]
fn dot_q2_row_branchless(xr: &[f32], wrow: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xg) in wrow.chunks_exact(BLOCK_BYTES).zip(xr.chunks_exact(BLOCK_ELEMS)) {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (bi, &byte) in blk[2..34].iter().enumerate() {
            let b = bi * 4;
            let c0 = byte & 3;
            let c1 = (byte >> 2) & 3;
            let c2 = (byte >> 4) & 3;
            let c3 = (byte >> 6) & 3;
            s0 += match c0 {
                1 => xg[b],
                2 => -xg[b],
                _ => 0.0,
            };
            s1 += match c1 {
                1 => xg[b + 1],
                2 => -xg[b + 1],
                _ => 0.0,
            };
            s2 += match c2 {
                1 => xg[b + 2],
                2 => -xg[b + 2],
                _ => 0.0,
            };
            s3 += match c3 {
                1 => xg[b + 3],
                2 => -xg[b + 3],
                _ => 0.0,
            };
        }
        acc = d.mul_add(s0 + s1 + s2 + s3, acc);
    }
    acc
}

/// Zero-multiply parallel CPU `Q2_0_G128` matrix multiplication `out[M, N] = x_rot[M, K] · Q2(W_rot)^T`.
/// Falls back cleanly to [`q2_0_g128_matmul_scalar`] when `is_force_scalar()` is enabled.
pub fn q2_0_g128_matmul(x_rot: &[f32], blocks: &[u8], m: usize, n: usize, k: usize, out: &mut [f32]) {
    if is_force_scalar() {
        return q2_0_g128_matmul_scalar(x_rot, blocks, m, n, k, out);
    }
    assert!(k > 0 && k.is_multiple_of(BLOCK_ELEMS));
    let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
    assert_eq!(x_rot.len(), m * k);
    assert_eq!(blocks.len(), n * row_bytes);
    assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }

    if m == 1 {
        let xr = &x_rot[..k];
        if n >= 128 {
            out.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
                let c0 = ci * 64;
                for (j, dst) in chunk.iter_mut().enumerate() {
                    let wrow = &blocks[(c0 + j) * row_bytes..(c0 + j + 1) * row_bytes];
                    *dst = dot_q2_row_branchless(xr, wrow);
                }
            });
        } else {
            for (c, dst) in out.iter_mut().enumerate() {
                let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
                *dst = dot_q2_row_branchless(xr, wrow);
            }
        }
        return;
    }

    x_rot.par_chunks_exact(k).zip(out.par_chunks_exact_mut(n)).for_each(|(xr, or)| {
        for (c, dst) in or.iter_mut().enumerate() {
            let wrow = &blocks[c * row_bytes..(c + 1) * row_bytes];
            *dst = dot_q2_row_branchless(xr, wrow);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) - 0.5) * 2.0
            })
            .collect()
    }

    #[test]
    fn fwht_128_signed_is_orthogonal_involution() {
        let (m, k) = (9usize, 256usize);
        let x = det(m * k, 101);
        let sign_bits: Vec<u8> = (0..k / 8).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut rot = vec![0.0f32; m * k];
        let mut back = vec![0.0f32; m * k];
        // Wait: (H S) (H S) = H S H S is NOT identity; orthogonality means (H S x) . (H S w) == x . w
        // AND applying S after H inverts H(s * x): s * H(rot) == x!
        fwht_128_signed(&x, &sign_bits, m, k, &mut rot);

        let w = det(m * k, 202);
        let mut w_rot = vec![0.0f32; m * k];
        fwht_128_signed(&w, &sign_bits, m, k, &mut w_rot);

        for r in 0..m {
            let dot_orig: f32 = x[r * k..(r + 1) * k].iter().zip(&w[r * k..(r + 1) * k]).map(|(a, b)| a * b).sum();
            let dot_rot: f32 = rot[r * k..(r + 1) * k].iter().zip(&w_rot[r * k..(r + 1) * k]).map(|(a, b)| a * b).sum();
            assert!((dot_orig - dot_rot).abs() < 1e-4, "dot mismatch: {dot_orig} vs {dot_rot}");
        }

        // Also check H(rot) * s == x:
        let zeros = vec![0u8; k / 8];
        fwht_128_signed(&rot, &zeros, m, k, &mut back);
        for (i, &val) in back.iter().enumerate() {
            let j = i % k;
            let s = if ((sign_bits[j >> 3] >> (j & 7)) & 1) != 0 { -1.0 } else { 1.0 };
            assert!((val * s - x[i]).abs() < 1e-5, "involution mismatch at {i}: {} vs {}", val * s, x[i]);
        }
    }

    #[test]
    fn q2_0_g128_matmul_matches_scalar_and_dequant_dot() {
        let (m, n, k) = (5usize, 192usize, 256usize);
        let x = det(m * k, 303);
        let w = det(n * k, 404);
        let sign_bits: Vec<u8> = (0..k / 8).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();

        let mut x_rot = vec![0.0f32; m * k];
        let mut w_rot = vec![0.0f32; n * k];
        fwht_128_signed(&x, &sign_bits, m, k, &mut x_rot);
        fwht_128_signed(&w, &sign_bits, n, k, &mut w_rot);

        let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
        let mut blocks = vec![0u8; n * row_bytes];
        let mut w_deq = vec![0.0f32; n * k];
        for r in 0..n {
            encode_q2_0_g128_row_exact(&w_rot[r * k..(r + 1) * k], k, &mut blocks[r * row_bytes..(r + 1) * row_bytes]);
            dequant_q2_0_g128_row(&blocks[r * row_bytes..(r + 1) * row_bytes], k, &mut w_deq[r * k..(r + 1) * k]);
        }

        let mut out_scalar = vec![0.0f32; m * n];
        let mut out_par = vec![0.0f32; m * n];
        q2_0_g128_matmul_scalar(&x_rot, &blocks, m, n, k, &mut out_scalar);
        q2_0_g128_matmul(&x_rot, &blocks, m, n, k, &mut out_par);

        let mut out_m1 = vec![0.0f32; n];
        q2_0_g128_matmul(&x_rot[..k], &blocks, 1, n, k, &mut out_m1);

        for r in 0..m {
            for c in 0..n {
                let exact_deq: f32 = x_rot[r * k..(r + 1) * k].iter().zip(&w_deq[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                let s = out_scalar[r * n + c];
                let p = out_par[r * n + c];
                assert!((s - exact_deq).abs() < 1e-4, "scalar vs deq at ({r},{c}): {s} vs {exact_deq}");
                assert!((p - s).abs() < 1e-4, "par vs scalar at ({r},{c}): {p} vs {s}");
                if r == 0 {
                    assert!((out_m1[c] - p).abs() < 1e-5, "m1 mismatch at {c}");
                }
            }
        }
    }

    #[test]
    fn f16_roundtrip_normal_zero_subnormal() {
        for &v in &[0.0f32, -0.0, 1.0, -1.5, 0.0001, 1e-5, -1e-5, 5e-6, -5e-6, 65504.0, -42.25] {
            let b = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(b);
            assert!(back.is_finite(), "{v} -> {b:#x} -> {back}");
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6, "{v} -> {b:#x} -> {back}");
        }
        assert!((f16_bits_to_f32(f32_to_f16_bits(5.96e-8)) - 5.96e-8).abs() < 5.96e-8);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e-8)), 0.0);
        assert!(f16_bits_to_f32(f32_to_f16_bits(1e5)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }
}
