//! Qwen4-35B-A3B (llama.cpp arch `qwen4exp`) forward pass on MLX.
//!
//! Layout (40 trunk layers + 1 MTP layer):
//!   4 hyper-connection streams [T, hc, D] replace the residual; every block reads a mixed stream
//!   (hc_mix) and scatters its output back with per-stream weights (hc_combine).
//!   30 Gated DeltaNet layers, 10 Qwen Sparse Attention layers (3:1), MoE 256 experts top-8 +
//!   1 shared expert everywhere, a PLE n-gram embedding injected before layer 1's mixer.
//! Semantics follow llama.cpp `src/models/qwen4exp.cpp`, which is what the GGUF was written for.

pub mod cache;
pub mod config;
pub mod dflash2;
pub mod ple;
pub mod mtp;
pub mod weights;

use anyhow::{Result, ensure};
use mlx_rs::fast::ScaledDotProductAttentionMask;
use mlx_rs::{Array, Dtype, ops};

use crate::kernels::{fused, gdn};
use crate::kernels::quant::{qmatmul, qmatmul_id, qmatmul_id_swiglu, qmatmul_swiglu};
use crate::mx::{self, astype, concat, reshape, rms_norm, scalar, sigmoid, silu, slice};
pub use cache::{Cache, Checkpoint};
pub use config::Config;
use weights::{AttnLayer, GateUp, GdnLayer, HcMix, Layer, Mixer, Moe, Ple};
pub use weights::Model;

thread_local! {
    static ATTN_F32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Computes attention in f32 instead of f16 on this thread (`false` restores f16). Together with
/// mat-vec-only quant kernels this makes chunked and one-shot prefill bit-comparable, which the
/// selftest uses to check the state handoff exactly.
pub fn set_attention_f32(on: bool) {
    ATTN_F32.with(|c| c.set(on));
}

/// What a forward call should return.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    None,
    Last,
    All,
}

pub struct Output {
    /// [T or 1, vocab] f32, if requested.
    pub logits: Option<Array>,
    /// Trunk residual before the final mixer, [T, hc*D] f32 (the MTP head's input).
    pub h: Array,
    /// Optional concatenated target-layer hidden states `[T, K*D]` f32 for DFlash2 drafting.
    pub aux: Option<Array>,
}

impl Model {
    /// Runs `tokens` (positions cache.pos ..) through the trunk, updating `cache`.
    /// With `checkpoint`, records what `Cache::rollback` needs to keep only a prefix of them.
    pub fn forward(&self, cache: &mut Cache, tokens: &[u32], want: Logits, checkpoint: bool) -> Result<(Output, Option<Checkpoint>)> {
        self.forward_full(cache, tokens, None, &[], want, checkpoint)
    }

    /// Like [`forward`], optionally replacing every `image_token_id` embedding row with pre-encoded
    /// CPU vision embeddings `vision_embeds` (`[n_img_in_chunk, D]` f32).
    pub fn forward_with_vision(
        &self,
        cache: &mut Cache,
        tokens: &[u32],
        vision: Option<(u32, &[f32])>,
        want: Logits,
        checkpoint: bool,
    ) -> Result<(Output, Option<Checkpoint>)> {
        self.forward_full(cache, tokens, vision, &[], want, checkpoint)
    }

    /// Full trunk forward with optional CPU vision injection and optional DFlash2 auxiliary
    /// hidden-state capture at `capture_layers` (each `il` captures the `[T, D]` output of
    /// `layers[il].attn_mix`, i.e., `target_layer_id + 1`).
    pub fn forward_full(
        &self,
        cache: &mut Cache,
        tokens: &[u32],
        vision: Option<(u32, &[f32])>,
        capture_layers: &[usize],
        want: Logits,
        checkpoint: bool,
    ) -> Result<(Output, Option<Checkpoint>)> {
        let cfg = &self.cfg;
        let t = tokens.len() as i32;
        ensure!(t > 0, "empty batch");
        let pos0 = cache.pos;
        let mut ck = checkpoint.then(|| Checkpoint::new(pos0, cfg.n_layer));

        let ple_emb = match (&self.ngram, cfg.ple_layer) {
            (Some(table), Some(_)) => {
                let rows = ple::ngram_rows(cfg, &cache.tokens, tokens);
                let data = table.gather(&rows);
                Some(Array::from_slice(&data, &[t, (cfg.ple_heads() * cfg.ple_dim) as i32]))
            }
            _ => None,
        };
        cache.tokens.extend_from_slice(tokens);

        let d = cfg.n_embd as i32;
        let x = if let Some((img_tok, img_flat)) = vision {
            if !img_flat.is_empty() && tokens.contains(&img_tok) {
                let text_emb = self.embed(tokens)?; // [T, D] f32
                let mut host = mx::to_vec_f32(&text_emb)?;
                let d_us = cfg.n_embd;
                let mut img_row = 0usize;
                let max_rows = img_flat.len() / d_us;
                for (ti, &tok) in tokens.iter().enumerate() {
                    if tok == img_tok && img_row < max_rows {
                        host[ti * d_us..(ti + 1) * d_us]
                            .copy_from_slice(&img_flat[img_row * d_us..(img_row + 1) * d_us]);
                        img_row += 1;
                    }
                }
                Array::from_slice(&host, &[t, d])
            } else {
                self.embed(tokens)?
            }
        } else {
            self.embed(tokens)?
        };
        let hc = cfg.hc as i32;
        let mut res = ops::broadcast_to(&reshape(&x, &[t, 1, d])?, &[t, hc, d])?;

        let mut pre_xn: Option<Array> = None;
        let mut aux_list: Vec<Array> = Vec::with_capacity(capture_layers.len());
        let n_layer = self.layers.len();
        for (il, layer) in self.layers.iter().enumerate() {
            if let (Some(p), Some(emb)) = (&layer.ple, &ple_emb) {
                res = self.ple(p, cache, emb, &res, ck.as_mut())?;
                pre_xn = None;
            }
            let next_norm = if il + 1 < n_layer {
                if self.layers[il + 1].ple.is_some() && ple_emb.is_some() {
                    None
                } else {
                    Some(&self.layers[il + 1].attn_mix.norm)
                }
            } else if want == Logits::All || (want == Logits::Last && t == 1) {
                Some(&self.head_mix.norm)
            } else {
                None
            };
            let want_cap = !capture_layers.is_empty() && capture_layers.contains(&il);
            let (new_res, next_xn, cap) =
                self.block(il, layer, cache, &res, pre_xn.as_ref(), next_norm, pos0, ck.as_mut(), want_cap)?;
            if let Some(c) = cap {
                aux_list.push(c);
            }
            res = new_res;
            pre_xn = next_xn;
        }
        cache.pos = pos0 + tokens.len();

        let aux = if aux_list.is_empty() {
            None
        } else {
            let refs: Vec<&Array> = aux_list.iter().collect();
            Some(concat(&refs, 1)?)
        };
        let h = reshape(&res, &[t, hc * d])?;
        let logits = match want {
            Logits::None => None,
            Logits::Last => {
                if t == 1 {
                    Some(self.head_from_xn(&self.head_mix, pre_xn.as_ref().unwrap())?)
                } else {
                    let last = slice(&res, 0, t - 1, t)?;
                    Some(self.head(&self.head_mix, &last)?)
                }
            }
            Logits::All => Some(self.head_from_xn(&self.head_mix, pre_xn.as_ref().unwrap())?),
        };
        Ok((Output { logits, h, aux }, ck))
    }

    /// One transformer block: token mixer then MoE, each wrapped in a hyper-connection.
    /// When `pre_xn` is provided, skips the first `hc_norm`; when `next_norm` is provided,
    /// fuses the final `hc_combine` with the next sub-block's `hc_norm`.
    fn block(
        &self,
        il: usize,
        layer: &Layer,
        cache: &mut Cache,
        res: &Array,
        pre_xn: Option<&Array>,
        next_norm: Option<&Array>,
        pos0: usize,
        ck: Option<&mut Checkpoint>,
        capture_attn_in: bool,
    ) -> Result<(Array, Option<Array>, Option<Array>)> {
        let cfg = &self.cfg;
        let (cur, inject) = match pre_xn {
            Some(xn) => self.hc_mix_from_xn(&layer.attn_mix, xn)?,
            None => self.hc_mix(&layer.attn_mix, res)?,
        };
        let captured = capture_attn_in.then(|| cur.clone());
        let cur = match &layer.mixer {
            Mixer::Gdn(g) => self.gdn(g, cache, il, &cur, ck)?,
            Mixer::Attn(a) => {
                let kv = cache.attn[il].as_mut().expect("attention cache");
                self.attn(a, kv, &cur, pos0)?
            }
        };
        let li1 = inject.as_ref().unwrap();
        let off1 = li1.shape()[1] - res.shape()[1];
        let (res, ffn_xn) = fused::hc_combine_norm(res, &cur, li1, off1, &layer.ffn_mix.norm, cfg.eps)?;
        let (cur, inject) = self.hc_mix_from_xn(&layer.ffn_mix, &ffn_xn)?;
        let (down, mw, sh, shg, goff) = self.moe_parts(&layer.moe, &cur)?;
        let li2 = inject.as_ref().unwrap();
        let off2 = li2.shape()[1] - res.shape()[1];
        match next_norm {
            Some(nw) => {
                let (new_res, next_xn) =
                    fused::hc_combine_moe_norm(&res, &down, &mw, &sh, &shg, goff, li2, off2, nw, cfg.eps)?;
                Ok((new_res, Some(next_xn), captured))
            }
            None => Ok((fused::hc_combine_moe(&res, &down, &mw, &sh, &shg, goff, li2, off2)?, None, captured)),
        }
    }

    /// Direct LM head projection on an already-normalized `[T, D]` tensor (used by DFlash2).
    pub(crate) fn lm_head_hidden(&self, h: &Array) -> Result<Array> {
        qmatmul(&self.output, h)
    }

    /// Final mixer (it is the output norm) and LM head.
    pub(crate) fn head(&self, mix: &HcMix, res: &Array) -> Result<Array> {
        let (cur, _) = self.hc_mix(mix, res)?;
        qmatmul(&self.output, &cur)
    }

    pub(crate) fn head_from_xn(&self, mix: &HcMix, xn: &Array) -> Result<Array> {
        let (cur, _) = self.hc_mix_from_xn(mix, xn)?;
        qmatmul(&self.output, &cur)
    }

    /// Hyper-connection mixer: grouped RMSNorm, low-rank sigmoid gate per stream, mean of the
    /// gated streams. Returns the mixed [T, D] input and, for block mixers, the raw down-projection
    /// [T, rank + hc] whose last hc columns are the scatter logits (see `hc_combine`).
    pub(crate) fn hc_mix(&self, m: &HcMix, x: &Array) -> Result<(Array, Option<Array>)> {
        let xn = fused::hc_norm(x, &m.norm, self.cfg.eps)?; // [T, hc, D]
        self.hc_mix_from_xn(m, &xn)
    }

    pub(crate) fn hc_mix_from_xn(&self, m: &HcMix, xn: &Array) -> Result<(Array, Option<Array>)> {
        let cfg = &self.cfg;
        let t = xn.shape()[0];
        let hc = cfg.hc as i32;
        let d = cfg.n_embd as i32;
        let li = qmatmul(&m.down, &reshape(xn, &[t, hc * d])?)?;
        let mixed = if m.up.ty == crate::quant::GgmlType::Q8_0
            && m.up.k == 256
            && cfg.hc_rank == 256
            && m.up.n == (hc * d) as usize
        {
            if (1..=4).contains(&t) {
                fused::hc_up_gate_mean_q8_0(&m.up.data, &li, xn, hc, d)?
            } else if d % 32 == 0
                && crate::kernels::quant::use_tensor_api()
                && (t as usize) > crate::kernels::quant::thresholds().mv_max
            {
                let lo = fused::hc_lo(&li, cfg.hc_rank as i32, hc)?;
                fused::hc_up_gate_mean_mm_q8_0(&m.up.data, &lo, xn, hc, d)?
            } else {
                let lo = fused::hc_lo(&li, cfg.hc_rank as i32, hc)?;
                let gate = qmatmul(&m.up, &lo)?;
                fused::hc_gate_mean(xn, &gate)?
            }
        } else {
            let lo = fused::hc_lo(&li, cfg.hc_rank as i32, hc)?;
            let gate = qmatmul(&m.up, &lo)?; // [T, hc*D]
            fused::hc_gate_mean(xn, &gate)?
        };
        Ok((mixed, m.has_inject.then_some(li)))
    }

    /// Gated DeltaNet token mixer.
    fn gdn(&self, l: &GdnLayer, cache: &mut Cache, il: usize, x: &Array, ck: Option<&mut Checkpoint>) -> Result<Array> {
        let cfg = &self.cfg;
        let conv_dim = cfg.ssm_conv_dim() as i32;
        let hk = cfg.ssm_k_heads as i32;
        let hv = cfg.ssm_v_heads as i32;
        let ds = cfg.ssm_state as i32;

        let qkvz = qmatmul(&l.qkvz, x)?; // [T, conv_dim + value_dim]: [q k v | z]
        let ba = qmatmul(&l.ba, x)?; // [T, 2*hv]

        let st = cache.gdn[il].as_mut().expect("gdn state");
        let (q, k, v, new_conv) = fused::gdn_conv(&st.conv, &qkvz, &l.conv_w, hk, hv, ds, cfg.eps)?;
        let (o, new_ssm) = gdn::gated_delta_fused_gates(&q, &k, &v, &ba, &l.dt_bias, &l.a, &st.ssm)?;
        if let Some(ck) = ck {
            ck.gdn[il] = Some(cache::GdnReplay {
                conv: st.conv.clone(),
                ssm: st.ssm.clone(),
                qkv: qkvz.clone(),
                q,
                k,
                v,
                ba,
                dt_bias: l.dt_bias.clone(),
                a: l.a.clone(),
            });
        }
        st.conv = new_conv;
        st.ssm = new_ssm;
        let o = fused::gdn_out(&o, &l.norm, &qkvz, conv_dim, cfg.eps)?;
        qmatmul(&l.out, &o)
    }

    /// Qwen Sparse Attention: gated GQA attention over the cells the lightning indexer keeps
    /// (the top `budget/kpool` pools of `kpool` cells plus the incomplete tail).
    pub(crate) fn attn(&self, l: &AttnLayer, kv: &mut cache::AttnCache, x: &Array, pos0: usize) -> Result<Array> {
        let cfg = &self.cfg;
        let t = x.shape()[0];
        let nh = cfg.n_head as i32;
        let nkv = cfg.n_head_kv as i32;
        let hd = cfg.head_dim as i32;
        let attn_f32 = ATTN_F32.with(|c| c.get());

        let qg_flat = qmatmul(&l.q, x)?; // [T, nh*2*hd]
        let (qh, kh, vh, k_raw) = if let Some(kvi_w) = &l.kvi {
            let kvi = qmatmul(kvi_w, x)?; // [T, 2*nkv*hd + idx_dim]
            let (qh, kh, vh) = fused::attn_prep_qkv(
                &qg_flat,
                &kvi,
                &l.q_norm,
                &l.k_norm,
                nh,
                nkv,
                hd,
                cfg.n_rot as i32,
                pos0 as i32,
                cfg.eps,
                cfg.rope_base,
                false,
            )?;
            let k_raw = slice(&kvi, 1, 2 * nkv * hd, 2 * nkv * hd + cfg.idx_dim as i32)?;
            (qh, kh, vh, k_raw)
        } else {
            let qg = reshape(&qg_flat, &[t, nh, 2, hd])?;
            let q = reshape(&slice(&qg, 2, 0, 1)?, &[t, nh, hd])?;
            let k = reshape(&qmatmul(l.k.as_ref().unwrap(), x)?, &[t, nkv, hd])?;
            let v = reshape(&qmatmul(l.v.as_ref().unwrap(), x)?, &[t, nkv, hd])?;
            let q = rms_norm(&q, Some(&l.q_norm), cfg.eps)?;
            let k = rms_norm(&k, Some(&l.k_norm), cfg.eps)?;
            let q = q.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let k = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let v = v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?;
            let q = self.rope(&q, pos0)?;
            let k = self.rope(&k, pos0)?;
            let k_raw = qmatmul(l.idx_k.as_ref().unwrap(), x)?;
            (astype(&q, Dtype::Float16)?, astype(&k, Dtype::Float16)?, astype(&v, Dtype::Float16)?, k_raw)
        };

        let n_kv = pos0 + t as usize;
        kv.update_kv(&kh, &vh, &k_raw, pos0)?;

        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let max_dense = cfg.idx_budget + cfg.kpool - 1;
        let out = if n_kv <= max_dense {
            // every query keeps all of its visible cells: plain causal attention
            let (keys, vals) = kv.get_kv_dense(n_kv)?;
            let (qh, keys, vals) = if attn_f32 {
                (astype(&qh, Dtype::Float32)?, astype(&keys, Dtype::Float32)?, astype(&vals, Dtype::Float32)?)
            } else {
                (qh, keys, vals)
            };
            if t == 1 {
                mlx_rs::fast::scaled_dot_product_attention(&qh, &keys, &vals, scale, None, None)?
            } else {
                mlx_rs::fast::scaled_dot_product_attention(&qh, &keys, &vals, scale, ScaledDotProductAttentionMask::Causal, None)?
            }
        } else {
            let pooled = self.update_pools(l, kv)?; // [n_pool, idx_dim]
            let qi = reshape(&qmatmul(&l.idx_q, x)?, &[t, cfg.idx_heads as i32, cfg.idx_dim as i32])?;
            let qi = rms_norm(&qi, Some(&l.idx_q_norm), cfg.eps)?;
            let qi = self.rope(&qi.transpose_axes(&[1, 0, 2])?.expand_dims(0)?, pos0)?; // [1, h, T, dim]
            let qi = reshape(&qi, &[cfg.idx_heads as i32, t, cfg.idx_dim as i32])?;
            // score[t, p] = sum_h relu(q_h . k_p) / sqrt(dim)
            let s = ops::matmul(&qi, &pooled.t())?; // [h, T, n_pool]
            let s = ops::maximum(&s, &scalar(0.0))?.sum_axis(0, false)?;
            let s = ops::multiply(&s, &scalar(1.0 / (cfg.idx_dim as f32).sqrt()))?; // [T, n_pool]
            if t == 1 {
                // Sparse QSA decode: gather INT8 cells first, dequantize ONLY the picked ~2048 cells!
                self.sparse_decode(&qh, kv, &s, n_kv, scale, attn_f32)?
            } else {
                let (keys, vals) = kv.get_kv_dense(n_kv)?;
                let (qh, keys, vals) = if attn_f32 {
                    (astype(&qh, Dtype::Float32)?, astype(&keys, Dtype::Float32)?, astype(&vals, Dtype::Float32)?)
                } else {
                    (qh, keys, vals)
                };
                let mask = self.sparse_mask(&s, pos0, t as usize, n_kv)?;
                mlx_rs::fast::scaled_dot_product_attention(&qh, &keys, &vals, scale, ScaledDotProductAttentionMask::Array(&mask), None)?
            }
        };
        let out = fused::attn_gate_out(&out, &qg_flat, nh, hd)?;
        qmatmul(&l.o, &out)
    }

    /// Pools the indexer keys of every complete block not pooled yet; returns all pooled keys.
    fn update_pools(&self, l: &AttnLayer, kv: &mut cache::AttnCache) -> Result<Array> {
        let cfg = &self.cfg;
        let kp = cfg.kpool;
        let n_pool = kv.len / kp;
        if n_pool > kv.n_pooled {
            let b0 = kv.n_pooled;
            let nb = (n_pool - b0) as i32;
            let raw = slice(&kv.idx_raw, 0, (b0 * kp) as i32, (n_pool * kp) as i32)?;
            let mean = reshape(&raw, &[nb, kp as i32, cfg.idx_dim as i32])?.mean_axis(1, false)?;
            let normed = rms_norm(&mean, Some(&l.idx_k_norm), cfg.eps)?;
            // each pooled key is rotated to the position of its block's first member
            let pos: Vec<i32> = (b0..n_pool).map(|b| (b * kp) as i32).collect();
            let rotated = self.rope_at(&normed, &pos)?;
            kv.ensure_pool_capacity(n_pool)?;
            kv.pooled = mx::slice_update(&kv.pooled, &rotated, 0, b0 as i32)?;
            kv.n_pooled = n_pool;
        }
        slice(&kv.pooled, 0, 0, n_pool as i32)
    }

    /// Decode step with selection: gather the picked cells (in INT8 if Q8 KV!) and attend to them.
    fn sparse_decode(&self, q: &Array, kv: &cache::AttnCache, score: &Array, n_kv: usize, scale: f32, attn_f32: bool) -> Result<Array> {
        let cfg = &self.cfg;
        let kp = cfg.kpool;
        let n_pool = n_kv / kp; // all complete pools are visible to the last token
        let top = cfg.idx_top_pools();
        let s = reshape(score, &[n_pool as i32])?;
        let picked = slice(&ops::argpartition_axis(&ops::negative(&s)?, top as i32 - 1, 0)?, 0, 0, top as i32)?;
        let picked = astype(&picked, Dtype::Int32)?;
        // cells of the picked pools, then the tail
        let off = Array::from_slice(&(0..kp as i32).collect::<Vec<_>>(), &[1, kp as i32]);
        let cells = ops::add(&ops::multiply(&reshape(&picked, &[top as i32, 1])?, &scalar_i(kp as i32))?, &off)?;
        let mut cells = reshape(&cells, &[(top * kp) as i32])?;
        let tail0 = n_pool * kp;
        if tail0 < n_kv {
            let tail: Vec<i32> = (tail0..n_kv).map(|c| c as i32).collect();
            cells = concat(&[&cells, &Array::from_slice(&tail, &[tail.len() as i32])], 0)?;
        }
        let (k, v) = kv.gather_kv(&cells)?;
        let (q, k, v) = if attn_f32 {
            (astype(q, Dtype::Float32)?, astype(&k, Dtype::Float32)?, astype(&v, Dtype::Float32)?)
        } else {
            (q.clone(), k, v)
        };
        Ok(mlx_rs::fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)?)
    }

    /// Prefill with selection: boolean [T, n_kv] mask of the cells each query keeps.
    fn sparse_mask(&self, score: &Array, pos0: usize, t: usize, n_kv: usize) -> Result<Array> {
        let cfg = &self.cfg;
        let kp = cfg.kpool;
        let n_pool = n_kv / kp;
        let top = cfg.idx_top_pools().min(n_pool);
        // pools visible to query i: (rank+1)/kpool of them
        let nv: Vec<i32> = (0..t).map(|i| ((pos0 + i + 1) / kp) as i32).collect();
        let nv = Array::from_slice(&nv, &[t as i32, 1]);
        let pidx = Array::from_slice(&(0..n_pool as i32).collect::<Vec<_>>(), &[1, n_pool as i32]);
        let vis = pidx.lt(&nv)?; // [T, n_pool]
        let neg_inf = scalar(f32::NEG_INFINITY);
        let masked = ops::select(&vis, score, &neg_inf)?;
        let picked = slice(&ops::argpartition_axis(&ops::negative(&masked)?, top as i32 - 1, 1)?, 1, 0, top as i32)?;
        let ones = ops::ones_dtype(&[t as i32, top as i32], Dtype::Bool)?;
        let sel = ops::zeros_dtype(&[t as i32, n_pool as i32], Dtype::Bool)?.put_along_axis(&picked, &ones, 1)?;
        let sel = ops::logical_and(&sel, &vis)?;
        // expand pools to cells, pad the incomplete block
        let sel = reshape(&ops::broadcast_to(&sel.expand_dims(2)?, &[t as i32, n_pool as i32, kp as i32])?, &[t as i32, (n_pool * kp) as i32])?;
        let sel = if n_pool * kp < n_kv {
            concat(&[&sel, &ops::zeros_dtype(&[t as i32, (n_kv - n_pool * kp) as i32], Dtype::Bool)?], 1)?
        } else {
            sel
        };
        // tail: cells at or after the token's last complete pool, up to the token itself
        let cidx = Array::from_slice(&(0..n_kv as i32).collect::<Vec<_>>(), &[1, n_kv as i32]);
        let tail_start: Vec<i32> = (0..t).map(|i| (((pos0 + i + 1) / kp) * kp) as i32).collect();
        let rank: Vec<i32> = (0..t).map(|i| (pos0 + i) as i32).collect();
        let tail_start = Array::from_slice(&tail_start, &[t as i32, 1]);
        let rank = Array::from_slice(&rank, &[t as i32, 1]);
        let in_tail = ops::logical_and(&cidx.ge(&tail_start)?, &cidx.le(&rank)?)?;
        let causal = cidx.le(&rank)?;
        let keep = ops::logical_and(&ops::logical_or(&sel, &in_tail)?, &causal)?;
        Ok(reshape(&keep, &[1, 1, t as i32, n_kv as i32])?)
    }

    /// NEOX RoPE on the first n_rot dims of [1, H, T, D] for positions pos0.. .
    fn rope(&self, x: &Array, pos0: usize) -> Result<Array> {
        let cfg = &self.cfg;
        Ok(mlx_rs::fast::rope(x, cfg.n_rot as i32, false, cfg.rope_base, 1.0, pos0 as i32, None)?)
    }

    /// NEOX RoPE of [N, D] rows, each at its own position.
    fn rope_at(&self, x: &Array, pos: &[i32]) -> Result<Array> {
        let cfg = &self.cfg;
        let n = pos.len() as i32;
        let half = (cfg.n_rot / 2) as i32;
        let d = x.shape()[1];
        let inv: Vec<f32> = (0..half).map(|i| cfg.rope_base.powf(-2.0 * i as f32 / cfg.n_rot as f32)).collect();
        let mut cosv = Vec::with_capacity((n * half) as usize);
        let mut sinv = Vec::with_capacity((n * half) as usize);
        for &p in pos {
            for &f in &inv {
                let a = p as f64 * f as f64;
                cosv.push(a.cos() as f32);
                sinv.push(a.sin() as f32);
            }
        }
        let c = Array::from_slice(&cosv, &[n, half]);
        let s = Array::from_slice(&sinv, &[n, half]);
        let x1 = slice(x, 1, 0, half)?;
        let x2 = slice(x, 1, half, 2 * half)?;
        let r1 = ops::subtract(&ops::multiply(&x1, &c)?, &ops::multiply(&x2, &s)?)?;
        let r2 = ops::add(&ops::multiply(&x2, &c)?, &ops::multiply(&x1, &s)?)?;
        if 2 * half < d {
            concat(&[&r1, &r2, &slice(x, 1, 2 * half, d)?], 1)
        } else {
            concat(&[&r1, &r2], 1)
        }
    }

    /// Routed experts + shared expert outputs prior to reduction (for fusing with `hc_combine_norm`).
    pub(crate) fn moe_parts(&self, m: &Moe, x: &Array) -> Result<(Array, Array, Array, Array, i32)> {
        let cfg = &self.cfg;
        let ne = cfg.n_expert as i32;
        let logits = qmatmul(&m.router, x)?; // [T, n_expert (+1 shared gate)]
        let (ids, w) = fused::moe_route(&logits, ne, cfg.n_expert_used as i32, cfg.expert_weights_scale)?;
        let h = match &m.gate_up_exps {
            GateUp::Merged(gu) => qmatmul_id_swiglu(gu, x, &ids)?,
            GateUp::Split(g, u) => fused::swiglu(&qmatmul_id(g, x, &ids)?, &qmatmul_id(u, x, &ids)?)?,
        }; // [T, k, ff]
        let down = qmatmul_id(&m.down_exps, &h, &ids)?; // [T, k, D]
        let sh = match &m.gate_up_sh {
            GateUp::Merged(gu) => qmatmul_swiglu(gu, x)?,
            GateUp::Split(g, u) => fused::swiglu(&qmatmul(g, x)?, &qmatmul(u, x)?)?,
        };
        let sh = qmatmul(&m.down_sh, &sh)?;
        match &m.sh_gate {
            None => Ok((down, w, sh, logits, ne)),
            Some(g) => Ok((down, w, sh, qmatmul(g, x)?, 0)),
        }
    }

    /// Routed experts (softmax, top-k, renormalized) plus the sigmoid-gated shared expert.
    #[allow(dead_code)]
    pub(crate) fn moe(&self, m: &Moe, x: &Array) -> Result<Array> {
        let (down, w, sh, shg, goff) = self.moe_parts(m, x)?;
        fused::moe_sum(&down, &w, &sh, &shg, goff)
    }

    /// PLE: gated n-gram value plus a dilated causal depthwise conv, added to every stream.
    fn ple(&self, p: &Ple, cache: &mut Cache, emb: &Array, res: &Array, ck: Option<&mut Checkpoint>) -> Result<Array> {
        let cfg = &self.cfg;
        let t = res.shape()[0];
        let hc = cfg.hc as i32;
        let d = cfg.n_embd as i32;
        let key = reshape(&qmatmul(&p.key, emb)?, &[t, hc, d])?;
        let key = ops::multiply(&rms_norm(&key, None, cfg.eps)?, &p.norm_key)?;
        let value = qmatmul(&p.value, emb)?; // [T, D]
        let query = ops::multiply(&rms_norm(res, None, cfg.eps)?, &p.norm_query)?;
        let s = ops::multiply(&ops::multiply(&key, &query)?.sum_axis(-1, false)?, &scalar(1.0 / (d as f32).sqrt()))?;
        let mag = ops::sqrt(&ops::maximum(&ops::abs(&s)?, &scalar(1e-6))?)?;
        let gate = sigmoid(&ops::multiply(&ops::sign(&s)?, &mag)?)?; // [T, hc]
        let gated = ops::multiply(&reshape(&value, &[t, 1, d])?, &gate.expand_dims(-1)?)?; // [T, hc, D]
        let normalized = ops::multiply(&rms_norm(&gated, None, cfg.eps)?, &p.norm_conv)?;
        let normalized = reshape(&normalized, &[t, hc * d])?;

        let st = cache.ple.as_mut().expect("ple state");
        let kern = cfg.ple_conv as i32;
        let dil = cfg.ple_ngram as i32;
        let hist = (kern - 1) * dil;
        let padded = concat(&[&st.conv, &normalized], 0)?; // [hist + T, hc*D]
        let mut conv = ops::multiply(&slice(&padded, 0, 0, t)?, &p.conv_w[0])?;
        for k in 1..kern {
            let o = k * dil;
            conv = ops::add(&conv, &ops::multiply(&slice(&padded, 0, o, o + t)?, &p.conv_w[k as usize])?)?;
        }
        if let Some(ck) = ck {
            ck.ple = Some((st.conv.clone(), normalized.clone()));
        }
        st.conv = slice(&padded, 0, t, t + hist)?;
        let conv = reshape(&silu(&conv)?, &[t, hc, d])?;
        Ok(ops::add(res, &ops::add(&gated, &conv)?)?)
    }

    /// Token embedding rows, gathered on the CPU from the memory-mapped BF16 table.
    pub(crate) fn embed(&self, tokens: &[u32]) -> Result<Array> {
        let d = self.cfg.n_embd;
        let info = &self.tok_embd;
        let row_bytes = info.ty.row_bytes(d);
        let mut out = vec![0f32; tokens.len() * d];
        for (i, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < self.cfg.n_vocab, "token {tok} out of range");
            let off = info.offset as usize + tok as usize * row_bytes;
            crate::quant::cpu::dequantize_row(info.ty, &self.gguf.mmap[off..off + row_bytes], &mut out[i * d..(i + 1) * d]);
        }
        Ok(Array::from_slice(&out, &[tokens.len() as i32, d as i32]))
    }
}

/// residual + block_out scattered to every stream with weight 2*sigmoid(inject / hc), where
/// inject is the last hc columns of the mixer's raw down-projection `li`.
#[allow(dead_code)]
pub(crate) fn hc_combine(res: &Array, out: &Array, li: &Array) -> Result<Array> {
    let off = li.shape()[1] - res.shape()[1];
    fused::hc_combine(res, out, li, off)
}

fn scalar_i(v: i32) -> Array {
    Array::from_int(v)
}
