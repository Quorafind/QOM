//! Loading the GGUF tensors into MLX arrays.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use mlx_rs::Array;

use crate::gguf::{GgufFile, TensorInfo, UncachedReader};
use crate::kernels::quant::QTensor;
use crate::model::config::Config;
use crate::model::ple::NgramTable;
use crate::quant::cpu;

pub struct HcMix {
    /// [hc, D] grouped RMSNorm gamma (already folded to 1 + w by the converter).
    pub norm: Array,
    /// [hc*D] -> [rank (+ hc)]
    pub down: QTensor,
    /// [rank] -> [hc*D]
    pub up: QTensor,
    pub has_inject: bool,
}

pub struct GdnLayer {
    pub qkvz: QTensor,
    pub ba: QTensor,
    /// [channels, taps] depthwise conv weight, oldest tap first
    pub conv_w: Array,
    pub dt_bias: Array,
    pub a: Array,
    pub norm: Array,
    pub out: QTensor,
}

pub struct AttnLayer {
    pub q: QTensor,
    /// Merged [k | v | idx_k] when all three share the same quant type.
    pub kvi: Option<QTensor>,
    pub k: Option<QTensor>,
    pub v: Option<QTensor>,
    pub o: QTensor,
    pub q_norm: Array,
    pub k_norm: Array,
    pub idx_q: QTensor,
    pub idx_k: Option<QTensor>,
    pub idx_q_norm: Array,
    pub idx_k_norm: Array,
}

pub enum Mixer {
    Gdn(GdnLayer),
    Attn(AttnLayer),
}

/// A gate and an up projection, merged into one matmul ([gate | up] per expert) when both use
/// the same quantization.
pub enum GateUp {
    Merged(QTensor),
    Split(QTensor, QTensor),
}

pub struct Moe {
    /// router logits; with `sh_gate` None the shared-expert gate logit is merged in as the last column
    pub router: QTensor,
    pub sh_gate: Option<QTensor>,
    pub gate_up_exps: GateUp,
    pub down_exps: QTensor,
    pub gate_up_sh: GateUp,
    pub down_sh: QTensor,
}

pub struct Ple {
    pub key: QTensor,
    pub value: QTensor,
    pub norm_key: Array,
    pub norm_query: Array,
    pub norm_conv: Array,
    /// conv taps, oldest first: conv_w[k] is [hc*D]
    pub conv_w: Vec<Array>,
}

pub struct Layer {
    pub attn_mix: HcMix,
    pub ffn_mix: HcMix,
    pub mixer: Mixer,
    pub moe: Moe,
    pub ple: Option<Ple>,
}

pub struct Mtp {
    pub layer: Layer,
    pub eh_proj: QTensor,
    pub enorm: Array,
    pub hnorm: Array,
    pub head_mix: HcMix,
}

pub struct Model {
    pub cfg: Config,
    pub gguf: GgufFile,
    pub tok_embd: TensorInfo,
    pub layers: Vec<Layer>,
    pub head_mix: HcMix,
    pub output: QTensor,
    pub mtp: Option<Mtp>,
    pub ngram: Option<NgramTable>,
}

struct Loader<'a> {
    g: &'a GgufFile,
    rd: UncachedReader,
    bytes: u64,
}

impl<'a> Loader<'a> {
    fn info(&self, name: &str) -> Result<&'a TensorInfo> {
        self.g.tensor(name)
    }

    fn q(&mut self, name: &str) -> Result<QTensor> {
        let t = self.info(name)?;
        let mut dims = t.dims.clone();
        if dims.len() == 1 {
            dims.push(1); // a vector weight is a matmul with one output
        }
        self.bytes += t.nbytes;
        QTensor::from_ggml(&self.rd.read(t)?, t.ty, &dims).with_context(|| format!("loading {name}"))
    }

    /// Any float/quant tensor as an f32 array with the reversed ggml shape (row-major).
    fn f32(&mut self, name: &str, shape: &[i32]) -> Result<Array> {
        let t = self.info(name)?;
        let n = t.n_elements() as usize;
        let mut out = vec![0f32; n];
        cpu::dequantize_row(t.ty, &self.rd.read(t)?, &mut out);
        self.bytes += t.nbytes;
        anyhow::ensure!(shape.iter().product::<i32>() as usize == n, "{name}: shape {shape:?} vs {n} elements");
        Ok(Array::from_slice(&out, shape))
    }

    /// Tensors concatenated along the output dimension (per expert for 3-D ones), as one matmul.
    /// None when their types or input sizes differ.
    fn q_cat(&mut self, names: &[&str]) -> Result<Option<QTensor>> {
        let infos: Vec<&TensorInfo> = names.iter().map(|n| self.info(n)).collect::<Result<_>>()?;
        let ty = infos[0].ty;
        let k = infos[0].dims[0];
        let ne = |t: &TensorInfo| t.dims.get(2).copied().unwrap_or(1);
        let e = ne(infos[0]);
        if infos.iter().any(|t| t.ty != ty || t.dims[0] != k || ne(t) != e) {
            return Ok(None);
        }
        let n_of = |t: &TensorInfo| t.dims.get(1).copied().unwrap_or(1);
        let row = ty.row_bytes(k as usize);
        let n_total: u64 = infos.iter().map(|t| n_of(t)).sum();
        let data: Vec<Vec<u8>> = infos.iter().map(|t| self.rd.read(t)).collect::<Result<_>>()?;
        let mut buf = Vec::with_capacity(data.iter().map(Vec::len).sum());
        for ex in 0..e as usize {
            for (t, d) in infos.iter().zip(&data) {
                let per = n_of(t) as usize * row;
                buf.extend_from_slice(&d[ex * per..(ex + 1) * per]);
            }
        }
        for t in &infos {
            self.bytes += t.nbytes;
        }
        let dims: Vec<u64> = if e > 1 { vec![k, n_total, e] } else { vec![k, n_total] };
        Ok(Some(QTensor::from_ggml(&buf, ty, &dims).with_context(|| format!("loading {names:?}"))?))
    }

    fn gate_up(&mut self, gate: &str, up: &str) -> Result<GateUp> {
        Ok(match self.q_cat(&[gate, up])? {
            Some(m) => GateUp::Merged(m),
            None => GateUp::Split(self.q(gate)?, self.q(up)?),
        })
    }

    /// A [channels, taps] conv weight split into per-tap [channels] vectors.
    fn taps(&mut self, name: &str) -> Result<Vec<Array>> {
        let t = self.info(name)?;
        let taps = t.dims[0] as usize;
        let ch = (t.n_elements() as usize) / taps;
        let mut w = vec![0f32; taps * ch];
        cpu::dequantize_row(t.ty, &self.rd.read(t)?, &mut w);
        self.bytes += t.nbytes;
        Ok((0..taps)
            .map(|k| {
                let col: Vec<f32> = (0..ch).map(|c| w[c * taps + k]).collect();
                Array::from_slice(&col, &[ch as i32])
            })
            .collect())
    }

    fn hc_mix(&mut self, cfg: &Config, norm: &str, down: &str, down_inject: &str, up: &str) -> Result<HcMix> {
        let has_inject = self.g.tensors.contains_key(down_inject);
        Ok(HcMix {
            norm: self.f32(norm, &[cfg.hc as i32, cfg.n_embd as i32])?,
            down: if has_inject { self.q(down_inject)? } else { self.q(down)? },
            up: self.q(up)?,
            has_inject,
        })
    }

    fn layer(&mut self, cfg: &Config, il: usize) -> Result<Layer> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let attn_mix = self.hc_mix(cfg, &p("hc_attn_norm.weight"), &p("hc_attn_down.weight"), &p("hc_attn_down_inject.weight"), &p("hc_attn_up.weight"))?;
        let ffn_mix = self.hc_mix(cfg, &p("hc_ffn_norm.weight"), &p("hc_ffn_down.weight"), &p("hc_ffn_down_inject.weight"), &p("hc_ffn_up.weight"))?;
        let mixer = if cfg.is_recurrent[il] {
            Mixer::Gdn(GdnLayer {
                qkvz: self.q(&p("attn_qkv_gate.weight"))?,
                ba: self.q(&p("ssm_beta_alpha.weight"))?,
                conv_w: self.f32(&p("ssm_conv1d.weight"), &[cfg.ssm_conv_dim() as i32, cfg.ssm_conv as i32])?,
                dt_bias: self.f32(&p("ssm_dt.bias"), &[cfg.ssm_v_heads as i32])?,
                a: self.f32(&p("ssm_a"), &[cfg.ssm_v_heads as i32])?,
                norm: self.f32(&p("ssm_norm.weight"), &[cfg.ssm_state as i32])?,
                out: self.q(&p("ssm_out.weight"))?,
            })
        } else {
            let kvi = self.q_cat(&[&p("attn_k.weight"), &p("attn_v.weight"), &p("indexer.k_proj.weight")])?;
            let (k, v, idx_k) = if kvi.is_some() {
                (None, None, None)
            } else {
                (Some(self.q(&p("attn_k.weight"))?), Some(self.q(&p("attn_v.weight"))?), Some(self.q(&p("indexer.k_proj.weight"))?))
            };
            Mixer::Attn(AttnLayer {
                q: self.q(&p("attn_q.weight"))?,
                kvi,
                k,
                v,
                o: self.q(&p("attn_output.weight"))?,
                q_norm: self.f32(&p("attn_q_norm.weight"), &[cfg.head_dim as i32])?,
                k_norm: self.f32(&p("attn_k_norm.weight"), &[cfg.head_dim as i32])?,
                idx_q: self.q(&p("indexer.q_proj.weight"))?,
                idx_k,
                idx_q_norm: self.f32(&p("indexer.q_norm.weight"), &[cfg.idx_dim as i32])?,
                idx_k_norm: self.f32(&p("indexer.k_norm.weight"), &[cfg.idx_dim as i32])?,
            })
        };
        let (router, sh_gate) = match self.q_cat(&[&p("ffn_gate_inp.weight"), &p("ffn_gate_inp_shexp.weight")])? {
            Some(m) => (m, None),
            None => (self.q(&p("ffn_gate_inp.weight"))?, Some(self.q(&p("ffn_gate_inp_shexp.weight"))?)),
        };
        let moe = Moe {
            router,
            sh_gate,
            gate_up_exps: self.gate_up(&p("ffn_gate_exps.weight"), &p("ffn_up_exps.weight"))?,
            down_exps: self.q(&p("ffn_down_exps.weight"))?,
            gate_up_sh: self.gate_up(&p("ffn_gate_shexp.weight"), &p("ffn_up_shexp.weight"))?,
            down_sh: self.q(&p("ffn_down_shexp.weight"))?,
        };
        let ple = if cfg.ple_layer == Some(il) {
            let hd = [cfg.hc as i32, cfg.n_embd as i32];
            Some(Ple {
                key: self.q(&p("ple_key.weight"))?,
                value: self.q(&p("ple_value.weight"))?,
                norm_key: self.f32(&p("ple_norm_key.weight"), &hd)?,
                norm_query: self.f32(&p("ple_norm_query.weight"), &hd)?,
                norm_conv: self.f32(&p("ple_norm_conv.weight"), &hd)?,
                conv_w: self.taps(&p("ple_conv1d.weight"))?,
            })
        } else {
            None
        };
        Ok(Layer { attn_mix, ffn_mix, mixer, moe, ple })
    }
}

impl Model {
    /// Loads the model. `ngram` is the n-gram table GGUF (required for exact outputs; without it
    /// the PLE branch is skipped). `load_mtp` also loads the MTP layer for speculative decoding.
    pub fn load(path: &Path, ngram: Option<&Path>, load_mtp: bool) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        let tok_embd = gguf.tensor("token_embd.weight")?.clone();
        let mut ld = Loader { g: &gguf, rd: gguf.uncached()?, bytes: 0 };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(ld.layer(&cfg, il)?);
            // materialize as we go so the copies do not pile up as lazy graph nodes
            if il % 4 == 3 {
                eprint!("\r  loading layers {}/{}", il + 1, cfg.n_layer);
            }
        }
        eprintln!();
        let head_mix = ld.hc_mix(&cfg, "output_hc_norm.weight", "output_hc_down.weight", "-", "output_hc_up.weight")?;
        let output = ld.q("output.weight")?;
        let mtp = if load_mtp && cfg.has_mtp {
            let il = cfg.n_layer;
            let p = |s: &str| format!("blk.{il}.{s}");
            let layer = ld.layer(&cfg, il)?;
            Some(Mtp {
                layer,
                eh_proj: ld.q(&p("nextn.eh_proj.weight"))?,
                enorm: ld.f32(&p("nextn.enorm.weight"), &[cfg.n_embd as i32])?,
                hnorm: ld.f32(&p("nextn.hnorm.weight"), &[cfg.hc_dim() as i32])?,
                head_mix: ld.hc_mix(&cfg, &p("nextn.hc_head_norm.weight"), &p("nextn.hc_head_down.weight"), "-", &p("nextn.hc_head_up.weight"))?,
            })
        } else {
            None
        };
        let bytes = ld.bytes;
        let ngram = match ngram {
            Some(p) if cfg.ple_layer.is_some() => Some(NgramTable::open(p, &cfg)?),
            _ => None,
        };
        eprintln!(
            "  loaded {:.2} GB of weights in {:.1}s{}{}",
            bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            if mtp.is_some() { ", MTP head on" } else { "" },
            match &ngram {
                Some(t) => format!(", n-gram table {} (SSD, memory-mapped)", t.type_name()),
                None => ", NO n-gram table (outputs will degrade)".into(),
            }
        );
        Ok(Model { cfg, tok_embd, layers, head_mix, output, mtp, ngram, gguf })
    }
}
