//! DFlash2 Block-Diffusion Speculative Drafter for Qwen4-35B-A3B.
//!
//! Loads an `incoai/Qwen4-35B-A3B-DFlash2` or `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint
//! (`config.json` + `model.safetensors`), quantizes the 5-layer transformer weights to `Q8_0`
//! on load (~284 MB GPU footprint) to reuse our Metal 4 `QTensor` kernels, and keeps the
//! 254 MB candidate-selector vocab codebooks memory-mapped on CPU (0 GPU VRAM).
//!
//! Generates `block_size - 1` (7) parallel lossless draft tokens in a single 5-layer pass.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use mlx_rs::fast::ScaledDotProductAttentionMask;
use mlx_rs::{Array, Dtype, ops};
use rayon::prelude::*;
use serde::Deserialize;

use crate::kernels::fused;
use crate::kernels::quant::{QTensor, qmatmul};
use crate::model::Model;
use crate::mx::{self, astype, concat, reshape, rms_norm, slice};
use crate::quant::GgmlType;

#[derive(Deserialize, Debug, Clone)]
struct DFlashSubConfig {
    #[serde(default = "default_block_size")]
    block_size: usize,
    target_layer_ids: Vec<usize>,
    #[serde(default = "default_mask_token_id")]
    mask_token_id: u32,
    #[serde(default = "default_conv_kernel")]
    conv_kernel_size: usize,
    #[serde(default = "default_conv_group")]
    conv_group_size: usize,
    #[serde(default = "default_selector_rank")]
    selector_rank: usize,
    #[serde(default = "default_selector_topk")]
    selector_top_k: usize,
    #[serde(default = "default_one")]
    output_multiplier: f32,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

fn default_block_size() -> usize { 8 }
fn default_mask_token_id() -> u32 { 248077 }
fn default_conv_kernel() -> usize { 2 }
fn default_conv_group() -> usize { 16 }
fn default_selector_rank() -> usize { 256 }
fn default_selector_topk() -> usize { 16 }
fn default_one() -> f32 { 1.0 }
fn default_sliding_window() -> usize { 2048 }
fn default_rope_theta() -> f32 { 1e7 }
fn default_eps() -> f32 { 1e-6 }
fn default_true() -> bool { true }

#[derive(Deserialize, Debug, Clone)]
struct RawConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_sliding_window")]
    sliding_window: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_true")]
    is_causal: bool,
    dflash_config: DFlashSubConfig,
}

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub intermediate_size: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub is_causal: bool,
    pub block_size: usize,
    /// Trunk layer indices to capture in `Model::forward_full` (`target_layer_id + 1`).
    pub capture_layers: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_taps: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub softcap: Option<f32>,
}

struct GroupedConv {
    num_groups: i32,
    group_size: i32,
    taps: usize,
    /// `[1, num_groups, group_size]` f32 for side 0 (input) and side 1 (output), taps 0..taps
    in_base: Vec<Array>,
    out_base: Vec<Array>,
    /// `[2 * taps * num_groups, hidden_size]` quantized Q8_0
    proj: QTensor,
}

impl GroupedConv {
    fn apply(&self, x: &Array, delta: &Array, bases: &[Array]) -> Result<Array> {
        let b = x.shape()[0];
        let ng = self.num_groups;
        let gs = self.group_size;
        let blocks = reshape(x, &[b, ng, gs])?;
        let d0 = reshape(&slice(delta, 1, 0, 1)?, &[b, ng, 1])?;
        let c0 = ops::add(&bases[0], &d0)?;
        let mut out = ops::multiply(&c0, &blocks)?;
        if self.taps > 1 && b > 1 {
            for tap in 1..self.taps {
                let ti = tap as i32;
                let dt = reshape(&slice(delta, 1, ti, ti + 1)?, &[b, ng, 1])?;
                let ct = ops::add(&bases[tap], &dt)?;
                let zeros = ops::zeros_dtype(&[ti, ng, gs], x.dtype())?;
                let shifted = concat(&[&zeros, &slice(&blocks, 0, 0, b - ti)?], 0)?;
                out = ops::add(&out, &ops::multiply(&ct, &shifted)?)?;
            }
        }
        reshape(&out, &[b, ng * gs])
    }

    fn prepare(&self, x: &Array) -> Result<(Array, Array)> {
        let b = x.shape()[0];
        let coeffs = reshape(&qmatmul(&self.proj, x)?, &[b, 2, self.taps as i32, self.num_groups])?;
        let d_in = reshape(&slice(&coeffs, 1, 0, 1)?, &[b, self.taps as i32, self.num_groups])?;
        let d_out = reshape(&slice(&coeffs, 1, 1, 2)?, &[b, self.taps as i32, self.num_groups])?;
        let x_conv = self.apply(x, &d_in, &self.in_base)?;
        Ok((x_conv, d_out))
    }

    fn finish(&self, x: &Array, d_out: &Array) -> Result<Array> {
        self.apply(x, d_out, &self.out_base)
    }
}

struct DraftLayer {
    input_norm: Array,
    post_attn_norm: Array,
    attn_conv: GroupedConv,
    mlp_conv: GroupedConv,
    q_proj: QTensor,
    /// Merged `[k_proj; v_proj]` (`[2 * kv_dim, hidden]`) shared between context KV & draft block!
    kv_proj: QTensor,
    o_proj: QTensor,
    q_norm: Array,
    k_norm: Array,
    /// Merged `[gate_proj; up_proj]` (`[2 * intermediate, hidden]`) for fused `swiglu_split`.
    gate_up: QTensor,
    down_proj: QTensor,
}

/// Sliding-window KV cache for one session's DFlash2 drafter (<= 10.5 MB even at 128K context!).
#[derive(Clone)]
pub struct DFlash2Cache {
    /// Trunk position corresponding to the start of the stored sliding window.
    pub start_pos: usize,
    /// Trunk position immediately after the last committed context token.
    pub pos: usize,
    pub window: usize,
    /// Per-layer cached K `[1, n_kv, len, head_dim]` fp16
    pub k: Vec<Option<Array>>,
    /// Per-layer cached V `[1, n_kv, len, head_dim]` fp16
    pub v: Vec<Option<Array>>,
}

impl DFlash2Cache {
    pub fn new(n_layers: usize, window: usize) -> Self {
        Self {
            start_pos: 0,
            pos: 0,
            window,
            k: vec![None; n_layers],
            v: vec![None; n_layers],
        }
    }

    pub fn reset(&mut self) {
        self.start_pos = 0;
        self.pos = 0;
        for slot in &mut self.k {
            *slot = None;
        }
        for slot in &mut self.v {
            *slot = None;
        }
    }

    /// Truncates the sliding window to trunk position `new_pos`.
    /// Returns `true` if the cache remained valid, or `false` if `new_pos` predates the window.
    pub fn truncate(&mut self, new_pos: usize) -> bool {
        if new_pos == self.pos {
            return true;
        }
        if new_pos < self.start_pos || new_pos > self.pos {
            self.reset();
            return false;
        }
        let keep = (new_pos - self.start_pos) as i32;
        if keep == 0 {
            self.reset();
            return new_pos == 0;
        }
        for i in 0..self.k.len() {
            if let (Some(ka), Some(va)) = (&self.k[i], &self.v[i]) {
                if let (Ok(ks), Ok(vs)) = (slice(ka, 2, 0, keep), slice(va, 2, 0, keep)) {
                    self.k[i] = Some(ks);
                    self.v[i] = Some(vs);
                } else {
                    self.reset();
                    return false;
                }
            }
        }
        self.pos = new_pos;
        true
    }

    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::with_capacity(self.k.len() * 2);
        for (ka, va) in self.k.iter().zip(&self.v) {
            if let Some(a) = ka {
                out.push(a);
            }
            if let Some(a) = va {
                out.push(a);
            }
        }
        out
    }
}

/// DFlash2 block-diffusion speculative drafter.
pub struct DFlash2 {
    pub cfg: DFlash2Config,
    fc: QTensor,
    hidden_norm: Array,
    layers: Vec<DraftLayer>,
    norm: Array,
    selector_proj: QTensor,
    /// Memory-mapped `model.safetensors` for zero-VRAM CPU codebook lookups.
    mmap: Mmap,
    pred_codebook_off: usize,
    succ_codebook_off: usize,
}

#[derive(Deserialize)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[inline]
fn bf16_to_f32(b0: u8, b1: u8) -> f32 {
    f32::from_bits(((b1 as u32) << 24) | ((b0 as u32) << 16))
}

/// Quantizes a row-major BF16 `[rows, cols]` matrix into ggml `Q8_0` blocks (34 bytes per 32 elems).
fn quantize_bf16_to_q8_0(raw_bf16: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 32, 0, "Q8_0 requires cols multiple of 32");
    assert_eq!(raw_bf16.len(), rows * cols * 2);
    let nb = cols / 32;
    let row_bytes = nb * 34;
    let mut out = vec![0u8; rows * row_bytes];
    out.par_chunks_mut(row_bytes).enumerate().for_each(|(r, dst_row)| {
        let src_row = &raw_bf16[r * cols * 2..(r + 1) * cols * 2];
        for b in 0..nb {
            let mut vals = [0f32; 32];
            let mut amax = 0f32;
            for i in 0..32 {
                let p = (b * 32 + i) * 2;
                let v = bf16_to_f32(src_row[p], src_row[p + 1]);
                vals[i] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let blk = &mut dst_row[b * 34..(b + 1) * 34];
            let dh = half::f16::from_f32(d).to_le_bytes();
            blk[0] = dh[0];
            blk[1] = dh[1];
            for i in 0..32 {
                let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                blk[2 + i] = q as u8;
            }
        }
    });
    out
}

fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(bf16_to_f32(raw[2 * i], raw[2 * i + 1]));
    }
    out
}

impl DFlash2 {
    /// Loads a DFlash2 directory containing `config.json` and `model.safetensors`.
    pub fn load(dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let cfg_path = dir.join("config.json");
        let st_path = dir.join("model.safetensors");
        let raw_cfg: RawConfig = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?,
        )
        .with_context(|| format!("parsing {}", cfg_path.display()))?;

        let dc = &raw_cfg.dflash_config;
        let capture_layers: Vec<usize> = dc.target_layer_ids.iter().map(|&id| id + 1).collect();
        let cfg = DFlash2Config {
            hidden_size: raw_cfg.hidden_size,
            vocab_size: raw_cfg.vocab_size,
            num_layers: raw_cfg.num_hidden_layers,
            intermediate_size: raw_cfg.intermediate_size,
            n_head: raw_cfg.num_attention_heads,
            n_kv: raw_cfg.num_key_value_heads,
            head_dim: raw_cfg.head_dim,
            sliding_window: raw_cfg.sliding_window,
            rope_theta: raw_cfg.rope_theta,
            eps: raw_cfg.rms_norm_eps,
            is_causal: raw_cfg.is_causal,
            block_size: dc.block_size,
            capture_layers,
            mask_token_id: dc.mask_token_id,
            conv_taps: dc.conv_kernel_size,
            conv_group_size: dc.conv_group_size,
            selector_rank: dc.selector_rank,
            selector_top_k: dc.selector_top_k,
            output_multiplier: dc.output_multiplier,
            softcap: dc.final_logit_softcapping,
        };

        let file = File::open(&st_path).with_context(|| format!("opening {}", st_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        ensure!(mmap.len() > 8, "safetensors file too small");
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + hdr_len;
        ensure!(data_base <= mmap.len(), "safetensors header truncated");
        let raw_hdr: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..data_base])?;
        let mut entries: HashMap<String, StEntry> = HashMap::new();
        for (k, v) in raw_hdr {
            if k == "__metadata__" {
                continue;
            }
            let e: StEntry = serde_json::from_value(v)?;
            entries.insert(k, e);
        }

        let get_bytes = |name: &str| -> Result<(&StEntry, &[u8])> {
            let e = entries.get(name).with_context(|| format!("dflash2 missing tensor {name}"))?;
            ensure!(e.dtype == "BF16", "dflash2 tensor {name} dtype {} != BF16", e.dtype);
            let s = data_base + e.data_offsets[0];
            let end = data_base + e.data_offsets[1];
            Ok((e, &mmap[s..end]))
        };

        let load_vec_f32 = |name: &str| -> Result<Array> {
            let (e, raw) = get_bytes(name)?;
            let v = bf16_bytes_to_f32_vec(raw);
            let shape: Vec<i32> = e.shape.iter().map(|&d| d as i32).collect();
            let a = Array::from_slice(&v, &shape);
            a.eval()?;
            Ok(a)
        };

        let load_q8 = |name: &str| -> Result<QTensor> {
            let (e, raw) = get_bytes(name)?;
            ensure!(e.shape.len() == 2, "expected 2D linear weight for {name}");
            let (n, k) = (e.shape[0], e.shape[1]);
            let qbytes = quantize_bf16_to_q8_0(raw, n, k);
            QTensor::from_ggml(&qbytes, GgmlType::Q8_0, &[k as u64, n as u64])
        };

        let load_q8_pair = |name_a: &str, name_b: &str| -> Result<QTensor> {
            let (ea, ra) = get_bytes(name_a)?;
            let (eb, rb) = get_bytes(name_b)?;
            ensure!(ea.shape.len() == 2 && eb.shape.len() == 2 && ea.shape[1] == eb.shape[1]);
            let k = ea.shape[1];
            let n = ea.shape[0] + eb.shape[0];
            let mut merged = quantize_bf16_to_q8_0(ra, ea.shape[0], k);
            merged.extend_from_slice(&quantize_bf16_to_q8_0(rb, eb.shape[0], k));
            QTensor::from_ggml(&merged, GgmlType::Q8_0, &[k as u64, n as u64])
        };

        let load_conv = |prefix: &str| -> Result<GroupedConv> {
            let (eb, raw) = get_bytes(&format!("{prefix}.base_kernel"))?;
            ensure!(eb.shape == [2, cfg.conv_taps, cfg.hidden_size]);
            let v = bf16_bytes_to_f32_vec(raw);
            let ng = (cfg.hidden_size / cfg.conv_group_size) as i32;
            let gs = cfg.conv_group_size as i32;
            let mut in_base = Vec::with_capacity(cfg.conv_taps);
            let mut out_base = Vec::with_capacity(cfg.conv_taps);
            for t in 0..cfg.conv_taps {
                let s0 = t * cfg.hidden_size;
                let a0 = Array::from_slice(&v[s0..s0 + cfg.hidden_size], &[1, ng, gs]);
                a0.eval()?;
                in_base.push(a0);
                let s1 = (cfg.conv_taps + t) * cfg.hidden_size;
                let a1 = Array::from_slice(&v[s1..s1 + cfg.hidden_size], &[1, ng, gs]);
                a1.eval()?;
                out_base.push(a1);
            }
            let proj = load_q8(&format!("{prefix}.kernel_projection.weight"))?;
            Ok(GroupedConv {
                num_groups: ng,
                group_size: gs,
                taps: cfg.conv_taps,
                in_base,
                out_base,
                proj,
            })
        };

        let fc = load_q8("fc.weight")?;
        let hidden_norm = load_vec_f32("hidden_norm.weight")?;
        let norm = load_vec_f32("norm.weight")?;
        let selector_proj = load_q8("candidate_selector.hidden_projection.weight")?;

        let (ep, _) = get_bytes("candidate_selector.predecessor_codebook")?;
        let (es, _) = get_bytes("candidate_selector.successor_codebook")?;
        ensure!(ep.shape == [cfg.vocab_size, cfg.selector_rank] && es.shape == [cfg.vocab_size, cfg.selector_rank]);
        let pred_codebook_off = data_base + ep.data_offsets[0];
        let succ_codebook_off = data_base + es.data_offsets[0];

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(DraftLayer {
                input_norm: load_vec_f32(&format!("layers.{i}.input_layernorm.weight"))?,
                post_attn_norm: load_vec_f32(&format!("layers.{i}.post_attention_layernorm.weight"))?,
                attn_conv: load_conv(&format!("layers.{i}.attention_conv"))?,
                mlp_conv: load_conv(&format!("layers.{i}.mlp_conv"))?,
                q_proj: load_q8(&format!("layers.{i}.self_attn.q_proj.weight"))?,
                kv_proj: load_q8_pair(
                    &format!("layers.{i}.self_attn.k_proj.weight"),
                    &format!("layers.{i}.self_attn.v_proj.weight"),
                )?,
                o_proj: load_q8(&format!("layers.{i}.self_attn.o_proj.weight"))?,
                q_norm: load_vec_f32(&format!("layers.{i}.self_attn.q_norm.weight"))?,
                k_norm: load_vec_f32(&format!("layers.{i}.self_attn.k_norm.weight"))?,
                gate_up: load_q8_pair(
                    &format!("layers.{i}.mlp.gate_proj.weight"),
                    &format!("layers.{i}.mlp.up_proj.weight"),
                )?,
                down_proj: load_q8(&format!("layers.{i}.mlp.down_proj.weight"))?,
            });
        }

        eprintln!(
            "  loaded DFlash2 drafter ({} layers, block={}, Q8_0 GPU + CPU codebooks) in {:.2}s",
            cfg.num_layers,
            cfg.block_size,
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            layers,
            norm,
            selector_proj,
            mmap,
            pred_codebook_off,
            succ_codebook_off,
        })
    }

    pub fn new_cache(&self) -> DFlash2Cache {
        DFlash2Cache::new(self.cfg.num_layers, self.cfg.sliding_window)
    }

    /// Materializes newly committed trunk context features `aux` (`[T, K*D]` f32) into the
    /// sliding-window KV cache of all 5 DFlash2 layers at positions `pos0 .. pos0 + T`.
    pub fn append_context(&self, cache: &mut DFlash2Cache, aux: &Array, pos0: usize) -> Result<()> {
        let t = aux.shape()[0] as usize;
        if t == 0 {
            return Ok(());
        }
        // Only materialize the tail that can fit inside the sliding window.
        let win = cache.window;
        let (aux_use, pos_start) = if t > win {
            let skip = (t - win) as i32;
            (slice(aux, 0, skip, t as i32)?, pos0 + (t - win))
        } else {
            (aux.clone(), pos0)
        };
        let n = aux_use.shape()[0];
        let ctx_hidden = rms_norm(&qmatmul(&self.fc, &aux_use)?, Some(&self.hidden_norm), self.cfg.eps)?;

        let nkv = self.cfg.n_kv as i32;
        let hd = self.cfg.head_dim as i32;
        let kv_dim = nkv * hd;

        if cache.pos != pos0 {
            cache.reset();
            cache.start_pos = pos_start;
        } else if cache.k[0].is_none() {
            cache.start_pos = pos_start;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            let kv = qmatmul(&layer.kv_proj, &ctx_hidden)?; // [n, 2*kv_dim]
            let k = reshape(&slice(&kv, 1, 0, kv_dim)?, &[n, nkv, hd])?;
            let v = reshape(&slice(&kv, 1, kv_dim, 2 * kv_dim)?, &[n, nkv, hd])?;
            let k = rms_norm(&k, Some(&layer.k_norm), self.cfg.eps)?;
            let k = k.transpose_axes(&[1, 0, 2])?.expand_dims(0)?; // [1, nkv, n, hd]
            let k = mlx_rs::fast::rope(&k, hd, false, self.cfg.rope_theta, 1.0, pos_start as i32, None)?;
            let k = astype(&k, Dtype::Float16)?;
            let v = astype(&v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?, Dtype::Float16)?;

            let (k_new, v_new) = match (&cache.k[i], &cache.v[i]) {
                (Some(ko), Some(vo)) if t <= win => (concat(&[ko, &k], 2)?, concat(&[vo, &v], 2)?),
                _ => (k, v),
            };
            let len = k_new.shape()[2] as usize;
            if len > win {
                let drop_n = (len - win) as i32;
                cache.k[i] = Some(slice(&k_new, 2, drop_n, len as i32)?);
                cache.v[i] = Some(slice(&v_new, 2, drop_n, len as i32)?);
            } else {
                cache.k[i] = Some(k_new);
                cache.v[i] = Some(v_new);
            }
        }
        cache.pos = pos0 + t;
        let stored_len = cache.k[0].as_ref().map_or(0, |a| a.shape()[2] as usize);
        cache.start_pos = cache.pos.saturating_sub(stored_len);
        Ok(())
    }

    #[inline]
    fn read_codebook_row(&self, base_off: usize, token_id: u32, out: &mut [f32]) {
        let r = self.cfg.selector_rank;
        let off = base_off + (token_id as usize) * r * 2;
        let raw = &self.mmap[off..off + r * 2];
        for i in 0..r {
            out[i] = bf16_to_f32(raw[2 * i], raw[2 * i + 1]);
        }
    }

    /// Runs one parallel 5-layer DFlash2 block forward + CandidateSelector path walk,
    /// returning `n_draft.clamp(1, block_size - 1)` draft tokens following `anchor`.
    pub fn draft_block(&self, cache: &DFlash2Cache, model: &Model, anchor: u32, n_draft: usize) -> Result<Vec<u32>> {
        let b = self.cfg.block_size;
        let bi = b as i32;
        let n_pred = n_draft.clamp(1, b - 1);
        let mut block_ids = vec![self.cfg.mask_token_id; b];
        block_ids[0] = anchor;

        let mut hidden = model.embed(&block_ids)?; // [B, 2048] f32
        let nh = self.cfg.n_head as i32;
        let nkv = self.cfg.n_kv as i32;
        let hd = self.cfg.head_dim as i32;
        let kv_dim = nkv * hd;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let pos0 = cache.pos as i32;

        for (i, layer) in self.layers.iter().enumerate() {
            // 1. Attention sub-block with grouped dynamic conv wrapper
            let res = hidden;
            let x = rms_norm(&res, Some(&layer.input_norm), self.cfg.eps)?;
            let (x_c, attn_d_out) = layer.attn_conv.prepare(&x)?;

            let q = reshape(&qmatmul(&layer.q_proj, &x_c)?, &[bi, nh, hd])?;
            let kv = qmatmul(&layer.kv_proj, &x_c)?;
            let k = reshape(&slice(&kv, 1, 0, kv_dim)?, &[bi, nkv, hd])?;
            let v = reshape(&slice(&kv, 1, kv_dim, 2 * kv_dim)?, &[bi, nkv, hd])?;

            let q = rms_norm(&q, Some(&layer.q_norm), self.cfg.eps)?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let k = rms_norm(&k, Some(&layer.k_norm), self.cfg.eps)?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let q = astype(&mlx_rs::fast::rope(&q, hd, false, self.cfg.rope_theta, 1.0, pos0, None)?, Dtype::Float16)?;
            let k = astype(&mlx_rs::fast::rope(&k, hd, false, self.cfg.rope_theta, 1.0, pos0, None)?, Dtype::Float16)?;
            let v = astype(&v.transpose_axes(&[1, 0, 2])?.expand_dims(0)?, Dtype::Float16)?;

            let (k_all, v_all) = match (&cache.k[i], &cache.v[i]) {
                (Some(kc), Some(vc)) => (concat(&[kc, &k], 2)?, concat(&[vc, &v], 2)?),
                _ => (k, v),
            };
            let mask = if self.cfg.is_causal {
                Some(ScaledDotProductAttentionMask::Causal)
            } else {
                None
            };
            let attn_out = mlx_rs::fast::scaled_dot_product_attention(q, k_all, v_all, scale, mask, None)?;
            let attn_out = reshape(&astype(&attn_out, Dtype::Float32)?.squeeze_axes(&[0])?.transpose_axes(&[1, 0, 2])?, &[bi, nh * hd])?;
            let attn_out = qmatmul(&layer.o_proj, &attn_out)?;
            let attn_out = layer.attn_conv.finish(&attn_out, &attn_d_out)?;

            // 2. MLP sub-block with grouped dynamic conv wrapper
            let res2 = ops::add(&res, &attn_out)?;
            let x2 = rms_norm(&res2, Some(&layer.post_attn_norm), self.cfg.eps)?;
            let (x2_c, mlp_d_out) = layer.mlp_conv.prepare(&x2)?;
            let m = fused::swiglu_split(&qmatmul(&layer.gate_up, &x2_c)?)?;
            let m = qmatmul(&layer.down_proj, &m)?;
            let m = layer.mlp_conv.finish(&m, &mlp_d_out)?;
            hidden = ops::add(&res2, &m)?;
        }

        // Final norm, keep only the `n_pred` proposal slots [1..1+n_pred] to skip wasted LM-head rows
        let hidden = rms_norm(&hidden, Some(&self.norm), self.cfg.eps)?;
        let pred_hidden = slice(&hidden, 0, 1, 1 + n_pred as i32)?; // [n_pred, 2048]

        // Target LM head + GPU top-K candidate extraction (transfers only ~8 KB to CPU!)
        let logits = model.lm_head_hidden(&pred_hidden)?; // [B-1, vocab] f32
        let top_k = self.cfg.selector_top_k;
        let part_idx = ops::argpartition_axis(&ops::negative(&logits)?, top_k as i32, -1)?;
        let top_ids = slice(&part_idx, 1, 0, top_k as i32)?; // [B-1, K]
        let top_vals = logits.take_along_axis(&top_ids, -1)?; // [B-1, K]
        let h_proj = qmatmul(&self.selector_proj, &pred_hidden)?; // [B-1, rank]

        mlx_rs::transforms::eval([&top_ids, &top_vals, &h_proj])?;
        let ids_host = mx::to_vec_i32(&top_ids)?;
        let mut vals_host = mx::to_vec_f32(&top_vals)?;
        let h_host = mx::to_vec_f32(&h_proj)?;

        // Optional unary logit scaling / softcap
        if (self.cfg.output_multiplier - 1.0).abs() > 1e-6 {
            for v in &mut vals_host {
                *v *= self.cfg.output_multiplier;
            }
        }
        if let Some(cap) = self.cfg.softcap {
            for v in &mut vals_host {
                *v = (*v / cap).tanh() * cap;
            }
        }

        // CandidateSelector path walk on CPU (7 slots x 16 candidates x 256 rank = <10 us, 0 GPU VRAM!)
        let rank = self.cfg.selector_rank;
        let mut prev_vec = vec![0f32; rank];
        let mut succ_vec = vec![0f32; rank];
        let mut query = vec![0f32; rank];
        let mut drafts = Vec::with_capacity(n_pred);
        let mut prev_tok = anchor;

        for s in 0..n_pred {
            self.read_codebook_row(self.pred_codebook_off, prev_tok, &mut prev_vec);
            let hp = &h_host[s * rank..(s + 1) * rank];
            for r in 0..rank {
                query[r] = prev_vec[r] * hp[r];
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = ids_host[s * top_k] as u32;
            for c in 0..top_k {
                let cid = ids_host[s * top_k + c] as u32;
                let unary = vals_host[s * top_k + c];
                self.read_codebook_row(self.succ_codebook_off, cid, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += query[r] * succ_vec[r];
                }
                let score = unary + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = cid;
                }
            }
            drafts.push(best_tok);
            prev_tok = best_tok;
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_to_q8_0_roundtrip_is_accurate() {
        let mut bf16 = Vec::with_capacity(64 * 2);
        let orig: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
        for &v in &orig {
            let bits = v.to_bits();
            bf16.push(((bits >> 16) & 0xFF) as u8);
            bf16.push(((bits >> 24) & 0xFF) as u8);
        }
        let q = quantize_bf16_to_q8_0(&bf16, 1, 64);
        assert_eq!(q.len(), 2 * 34);
        let mut dec = vec![0f32; 64];
        crate::quant::cpu::dequantize_row(GgmlType::Q8_0, &q, &mut dec);
        let max_err = orig.iter().zip(&dec).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "max_err={max_err}");
    }
}
