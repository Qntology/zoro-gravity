//! 두 타워가 함께 쓰는 층: Pre-LayerNorm · 전체 주의 · GELU MLP. 모두 F32 활성값으로 계산합니다.

use anyhow::Result;
use candle_core::{DType, Tensor};

use super::config::{Tower, NORM_EPS};
use zoro_runtime::attention::{full_attention, layer_norm, ATTN_QUERY_CHUNK};
use zoro_runtime::residency::Loaded;
use zoro_runtime::verify;

pub(super) struct Stack<'a> {
    pub w: &'a Loaded,
    /// 텐서 이름 앞부분 (`vision_model`, `text_model`)
    pub prefix: &'static str,
    pub cfg: &'a Tower,
}

impl Stack<'_> {
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let t = self.w.dense(&format!("{}.{name}", self.prefix))?;
        if t.dtype() == DType::F32 {
            Ok(t.clone())
        } else {
            Ok(t.to_dtype(DType::F32)?)
        }
    }

    pub fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let y = self.w.linear(&format!("{}.{name}.weight", self.prefix), x)?;
        Ok(y.broadcast_add(&self.tensor(&format!("{name}.bias"))?)?)
    }

    pub fn norm(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.tensor(&format!("{name}.weight"))?;
        let b = self.tensor(&format!("{name}.bias"))?;
        if !x.device().is_cpu() && verify::vis_ops_trusted(x.device()) {
            return Ok(candle_core::vis_ops::fused_res_layernorm_ls(
                x, None, None, Some(&w), Some(&b), NORM_EPS as f32, DType::F32,
            )?.1);
        }
        layer_norm(x, &w, &b, NORM_EPS)
    }

    pub fn mlp(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let fc1 = self.w.linear(&format!("{}.{name}.fc1.weight", self.prefix), x)?;
        let b1 = self.tensor(&format!("{name}.fc1.bias"))?;
        let h = if !fc1.device().is_cpu() && verify::vis_ops_trusted(fc1.device()) {
            candle_core::vis_ops::fused_bias_gelu(
                &fc1,
                Some(&b1),
                candle_core::vis_ops::GeluMode::PytorchTanh,
            )?
        } else {
            fc1.broadcast_add(&b1)?.gelu()?
        };
        self.linear(&format!("{name}.fc2"), &h)
    }

    /// `[B, T, H·d] → [B·H, T, d]`
    pub fn split(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (h, d) = (self.cfg.heads, self.cfg.hidden / self.cfg.heads);
        Ok(x.reshape((b, t, h, d))?.transpose(1, 2)?.contiguous()?.reshape((b * h, t, d))?)
    }

    /// `[B·H, T, d] → [B, T, H·d]`
    pub fn join(&self, x: &Tensor) -> Result<Tensor> {
        let (bh, t, d) = x.dims3()?;
        let h = self.cfg.heads;
        Ok(x.reshape((bh / h, h, t, d))?.transpose(1, 2)?.contiguous()?.reshape((bh / h, t, h * d))?)
    }

    pub fn scale(&self) -> f64 {
        1.0 / ((self.cfg.hidden / self.cfg.heads) as f64).sqrt()
    }

    fn attention(&self, b: &str, x: &Tensor) -> Result<Tensor> {
        let q = self.split(&self.linear(&format!("{b}.q_proj"), x)?)?;
        let k = self.split(&self.linear(&format!("{b}.k_proj"), x)?)?;
        let v = self.split(&self.linear(&format!("{b}.v_proj"), x)?)?;
        let o = full_attention(&q, &k, &v, self.scale(), ATTN_QUERY_CHUNK)?;
        self.linear(&format!("{b}.out_proj"), &self.join(&o)?)
    }

    fn layer(&self, i: usize, x: Tensor) -> Result<Tensor> {
        let b = format!("encoder.layers.{i}");
        let h = self.attention(&format!("{b}.self_attn"), &self.norm(&format!("{b}.layer_norm1"), &x)?)?;
        let x = (x + h)?;
        let h = self.mlp(&format!("{b}.mlp"), &self.norm(&format!("{b}.layer_norm2"), &x)?)?;
        Ok((x + h)?)
    }

    /// 인코더 전체. `x`: `[B, T, D]`. GPU 에서는 잔차+Chan-Welford LayerNorm 을 교차 층 퓨전으로 실행합니다.
    pub fn encoder(&self, mut x: Tensor) -> Result<Tensor> {
        if !x.device().is_cpu() && self.cfg.layers > 0 && verify::vis_ops_trusted(x.device()) {
            let eps = NORM_EPS as f32;
            let mut h = candle_core::vis_ops::fused_res_layernorm_ls(
                &x,
                None,
                None,
                Some(&self.tensor("encoder.layers.0.layer_norm1.weight")?),
                Some(&self.tensor("encoder.layers.0.layer_norm1.bias")?),
                eps,
                DType::F32,
            )?.1;
            for i in 0..self.cfg.layers {
                let b = format!("encoder.layers.{i}");
                let attn = self.attention(&format!("{b}.self_attn"), &h)?;
                let (x_mid, h_mlp) = candle_core::vis_ops::fused_res_layernorm_ls(
                    &x,
                    Some(&attn),
                    None,
                    Some(&self.tensor(&format!("{b}.layer_norm2.weight"))?),
                    Some(&self.tensor(&format!("{b}.layer_norm2.bias"))?),
                    eps,
                    DType::F32,
                )?;
                let mlp = self.mlp(&format!("{b}.mlp"), &h_mlp)?;
                if i + 1 < self.cfg.layers {
                    let nb = format!("encoder.layers.{}", i + 1);
                    let (x_next, h_next) = candle_core::vis_ops::fused_res_layernorm_ls(
                        &x_mid,
                        Some(&mlp),
                        None,
                        Some(&self.tensor(&format!("{nb}.layer_norm1.weight"))?),
                        Some(&self.tensor(&format!("{nb}.layer_norm1.bias"))?),
                        eps,
                        DType::F32,
                    )?;
                    x = x_next;
                    h = h_next;
                } else {
                    x = (x_mid + mlp)?;
                }
            }
            return Ok(x);
        }
        for i in 0..self.cfg.layers {
            x = self.layer(i, x)?;
        }
        Ok(x)
    }

    /// 비전 인코더 전체 + `post_layernorm` (마지막 블록 잔차 덧셈과 `post_layernorm` 까지 1회 커널로 퓨전).
    pub fn encoder_post_norm(&self, mut x: Tensor, post_norm: &str) -> Result<Tensor> {
        if !x.device().is_cpu() && self.cfg.layers > 0 && verify::vis_ops_trusted(x.device()) {
            let eps = NORM_EPS as f32;
            let mut h = candle_core::vis_ops::fused_res_layernorm_ls(
                &x,
                None,
                None,
                Some(&self.tensor("encoder.layers.0.layer_norm1.weight")?),
                Some(&self.tensor("encoder.layers.0.layer_norm1.bias")?),
                eps,
                DType::F32,
            )?.1;
            for i in 0..self.cfg.layers {
                let b = format!("encoder.layers.{i}");
                let attn = self.attention(&format!("{b}.self_attn"), &h)?;
                let (x_mid, h_mlp) = candle_core::vis_ops::fused_res_layernorm_ls(
                    &x,
                    Some(&attn),
                    None,
                    Some(&self.tensor(&format!("{b}.layer_norm2.weight"))?),
                    Some(&self.tensor(&format!("{b}.layer_norm2.bias"))?),
                    eps,
                    DType::F32,
                )?;
                let mlp = self.mlp(&format!("{b}.mlp"), &h_mlp)?;
                let (w_next, b_next) = if i + 1 < self.cfg.layers {
                    let nb = format!("encoder.layers.{}", i + 1);
                    (
                        self.tensor(&format!("{nb}.layer_norm1.weight"))?,
                        self.tensor(&format!("{nb}.layer_norm1.bias"))?,
                    )
                } else {
                    (
                        self.tensor(&format!("{post_norm}.weight"))?,
                        self.tensor(&format!("{post_norm}.bias"))?,
                    )
                };
                let (x_next, h_next) = candle_core::vis_ops::fused_res_layernorm_ls(
                    &x_mid,
                    Some(&mlp),
                    None,
                    Some(&w_next),
                    Some(&b_next),
                    eps,
                    DType::F32,
                )?;
                x = x_next;
                h = h_next;
            }
            return Ok(h);
        }
        let x = self.encoder(x)?;
        self.norm(post_norm, &x)
    }
}
