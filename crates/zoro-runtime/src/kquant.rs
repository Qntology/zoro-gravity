//! GGML 블록 형식(Q8_0 · Q6_K · Q5_K · Q4_K) 인코더. 원본 가중치(BF16 을 F32 로 푼 값)를 **한 번만** 양자화합니다.
//!
//! 블록마다의 척도 탐색은 gravity-ocr-qsa-ngram 의 `gravity_ocr/quant.py` 와 같습니다 (그 저장소에서 실측으로 고른 방식).
//! - 중요도 `w = rms(블록) + |x|`: 곱의 대부분을 만드는 큰 가중치를 더 정확히 남깁니다. 중요도 행렬(열마다 입력 활성값의 제곱 평균,
//!   llama.cpp `imatrix` 와 같은 뜻)을 주면 그 열 값을 곱합니다.
//! - 대칭(Q8_0 · Q6_K): 척도 후보 19개 `(nmax + 0.1 s) / amax` (s = −9 ‥ 9) 마다 반올림하고, 그 반올림의 가중 최소제곱 척도
//!   `d = Σ w x q / Σ w q²` 중 가중 오차가 가장 작은 것.
//! - 비대칭(Q4_K · Q5_K): 후보 21개 `(nmax − 1 + 0.1 s) / (max − min(최소, 0))` (s = 0 ‥ 20) 마다 반올림하고 (척도, 오프셋)을
//!   가중 최소제곱으로 풉니다. GGML 은 오프셋을 빼는 값(≥ 0)으로만 담으므로 양수 오프셋이 나오면 0 으로 두고 척도만 다시 풉니다.
//! - 묶음(256) 안 블록들의 척도 · 최솟값은 GGML 대로 묶음 척도(F16)에 상대 양자화하고(Q4_K · Q5_K 6비트, Q6_K 부호 8비트),
//!   양자화한 척도로 값을 다시 반올림합니다 (quant.py `_to_super` 와 같은 순서, 묶음 척도는 최댓값을 덮도록 올림).
//!
//! 비트 배치는 GGML 그대로라 candle 이 장치에서 곱합니다 (시험이 candle 의 역양자화로 확인). quant.py 의 자체 컨테이너와 다른 점:
//! Q8_0 은 GGML 커널과 같은 −127 ‥ 127, Q6_K 묶음 척도는 GGML 의 부호 8비트(−128 ‥ 0, quant.py 는 부호 없는 8비트),
//! 같은 값만 있는 블록은 척도만 풉니다 (quant.py 는 0 으로 둠). 반올림은 numpy `rint` 와 같은 짝수 반올림입니다.
//! Q3_K 는 만들지 않습니다 (gravity-ocr 배분의 q3 자리는 한 단계 올려 Q4_K).

use anyhow::Result;
use candle_core::quantized::GgmlDType;
use half::f16;

/// 이 모듈이 만드는 형식 (`candle_core::quantized::importance` 로 통합).
pub fn supported(dtype: GgmlDType) -> bool {
    candle_core::quantized::importance::supported(dtype)
}

/// 행들(`xs`, 열 `cols`, 행 우선)을 `dtype` 의 GGML 바이트로 (`candle_core::quantized::importance` 위임).
pub fn encode(xs: &[f32], cols: usize, dtype: GgmlDType, importance: Option<&[f32]>) -> Result<Vec<u8>> {
    Ok(candle_core::quantized::importance::encode(xs, cols, dtype, importance)?)
}

/// GGML 바이트(행 `rows`, 열 `cols`)를 F32 로 풉니다 (candle 의 역양자화). 진단 · 시험용입니다.
pub fn decode(dtype: GgmlDType, bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>> {
    use candle_core::quantized::ggml_file::qtensor_from_ggml;
    use candle_core::Device;
    let half = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    Ok(match dtype {
        GgmlDType::F32 => bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GgmlDType::BF16 => bytes.chunks_exact(2).map(|b| f32::from_bits((half(b) as u32) << 16)).collect(),
        GgmlDType::F16 => bytes.chunks_exact(2).map(|b| f16::from_bits(half(b)).to_f32()).collect(),
        _ => {
            // `qtensor_from_ggml` 이 블록으로 다시 보므로 u32 로 정렬된 버퍼에 옮깁니다.
            let mut words = vec![0u32; bytes.len().div_ceil(4)];
            let (_, raw, _) = unsafe { words.align_to_mut::<u8>() };
            raw[..bytes.len()].copy_from_slice(bytes);
            let q = qtensor_from_ggml(dtype, &raw[..bytes.len()], vec![rows, cols], &Device::Cpu)?;
            q.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?
        }
    })
}

/// 양자화 전후의 가중치 상대오차 ‖Ŵ − W‖ / ‖W‖ (진단)
pub fn relative_error(xs: &[f32], cols: usize, dtype: GgmlDType, importance: Option<&[f32]>) -> Result<f32> {
    let q = encode(xs, cols, dtype, importance)?;
    let back = decode(dtype, &q, xs.len() / cols, cols)?;
    Ok(rel(&back, xs))
}

/// ‖a − b‖ / ‖b‖
pub fn rel(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::det_normal;

    /// 가우시안 행 + 드문 큰 값 (실제 가중치처럼 꼬리가 두꺼움)
    fn heavy(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut xs = det_normal(rows * cols, seed);
        for (i, x) in xs.iter_mut().enumerate() {
            *x *= 0.02;
            if i % 97 == 0 {
                *x *= 6.0;
            }
        }
        xs
    }

    /// candle 의 기본 양자화(`from_float`)로 만든 바이트
    fn candle_plain(xs: &[f32], dtype: GgmlDType) -> Vec<u8> {
        let mut q = dtype.cpu_zeros(xs.len());
        q.from_float(xs);
        unsafe { std::slice::from_raw_parts(q.as_ptr(), q.storage_size_in_bytes()) }.to_vec()
    }

    #[test]
    fn candle_reads_the_layout_and_the_error_beats_its_own_quantizer() -> Result<()> {
        let cols = 1024;
        let xs = heavy(32, cols, 7);
        for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let ours = encode(&xs, cols, dtype, None)?;
            assert_eq!(ours.len(), xs.len() / dtype.block_size() * dtype.type_size(), "{dtype:?} 바이트 수");
            let back = decode(dtype, &ours, 32, cols)?;
            let mine = rel(&back, &xs);
            let theirs = rel(&decode(dtype, &candle_plain(&xs, dtype), 32, cols)?, &xs);
            println!("{dtype:?}: 이 탐색 {mine:.5} · candle 기본 {theirs:.5}");
            // 배치가 틀리면 역양자화 값이 엉뚱해져 오차가 수십 % 가 됩니다 (4비트 · 블록 32 의 정상 오차는 약 9 %).
            let bound = match dtype {
                GgmlDType::Q4K => 0.11,
                GgmlDType::Q5K => 0.055,
                GgmlDType::Q6K => 0.03,
                _ => 0.008,
            };
            assert!(mine < bound, "{dtype:?} 오차 {mine}");
            assert!(mine <= theirs * 1.02, "{dtype:?}: 이 탐색 {mine:.5} · candle 기본 {theirs:.5}");
        }
        // 비트가 많을수록 오차가 작습니다.
        let e: Vec<f32> = [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0].iter().map(|d| relative_error(&xs, cols, *d, None).unwrap()).collect();
        assert!(e.windows(2).all(|w| w[0] > w[1]), "{e:?}");
        Ok(())
    }

    #[test]
    fn zero_and_constant_blocks_stay_finite() -> Result<()> {
        let cols = 256;
        let mut xs = vec![0f32; cols];
        xs.extend(std::iter::repeat_n(0.03f32, cols));
        xs.extend(std::iter::repeat_n(-0.03f32, cols));
        for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let back = decode(dtype, &encode(&xs, cols, dtype, None)?, 3, cols)?;
            assert!(back.iter().all(|v| v.is_finite()), "{dtype:?}");
            assert!(back[..cols].iter().all(|v| *v == 0.0), "{dtype:?}: 0 행은 0");
            let err = rel(&back[cols..], &xs[cols..]);
            assert!(err < 0.02, "{dtype:?}: 같은 값 행 오차 {err}");
        }
        Ok(())
    }

    #[test]
    fn column_importance_moves_the_error_to_unimportant_columns() -> Result<()> {
        let cols = 512;
        let xs = heavy(64, cols, 11);
        // 짝수 열이 100 배 중요. 중요도는 블록 안의 상대 가중이라 블록 안에서 달라야 효과가 있습니다
        // (한 블록이 모두 같은 중요도면 최소제곱의 답이 같음).
        let imp: Vec<f32> = (0..cols).map(|c| if c % 2 == 0 { 100.0 } else { 1.0 }).collect();
        let even = |v: &[f32]| -> Vec<f32> { v.iter().step_by(2).copied().collect() };
        for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let plain = decode(dtype, &encode(&xs, cols, dtype, None)?, 64, cols)?;
            let weighted = decode(dtype, &encode(&xs, cols, dtype, Some(&imp))?, 64, cols)?;
            let (a, b) = (rel(&even(&weighted), &even(&xs)), rel(&even(&plain), &even(&xs)));
            assert!(a < b, "{dtype:?}: 중요한 열 오차 {a:.5} (가중) · {b:.5} (균일)");
        }
        assert!(encode(&xs, cols, GgmlDType::Q4K, Some(&imp[..10])).is_err(), "중요도 길이가 다르면 거부");
        Ok(())
    }

    #[test]
    fn unsupported_or_misaligned_requests_are_refused() {
        assert!(encode(&[0.0; 256], 256, GgmlDType::Q3K, None).is_err(), "Q3_K 는 만들지 않음");
        assert!(encode(&[0.0; 200], 100, GgmlDType::Q8_0, None).is_err(), "열이 블록의 배수가 아님");
        assert!(encode(&[0.0; 10], 3, GgmlDType::F32, None).is_err());
        let b = encode(&[1.5, -2.0], 2, GgmlDType::BF16, None).unwrap();
        assert_eq!(decode(GgmlDType::BF16, &b, 1, 2).unwrap(), vec![1.5, -2.0]);
    }
}
