//! Per-sequence state: KV + indexer caches of the QSA layers (supporting FP16 and Q8_0 INT8 KV
//! quantization), DeltaNet conv/recurrent state, the PLE conv history, and the checkpoint used
//! to roll a verified batch back to its accepted prefix.

use anyhow::{Result, anyhow};
use mlx_rs::{Array, Dtype, ops};

use crate::kernels::gdn;
use crate::model::config::Config;
use crate::mx::{self, astype, concat, scalar, slice};

const GROW: usize = 2048;

/// KV cache precision for QSA attention layers (and MTP layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// Lossless FP16 K/V storage (~29.5 KB/token across 10 QSA + 1 MTP layers).
    F16,
    /// Symmetric per-head-token INT8 K/V + FP16 scale (~48% smaller KV RAM & FlashKV SSD).
    #[default]
    Q8,
}

impl KvQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "none" | "off" => Ok(Self::F16),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8),
            _ => Err(anyhow!("unknown kv quant {s:?} (f16, q8)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::F16 => "FP16 (原精度)",
            Self::Q8 => "Q8_0 (省 48% 显存)",
        }
    }
}

/// Quantizes `x` (`[1, H, T, D]` f16/f32) to `(Int8[1, H, T, D], Float16[1, H, T, 1])` symmetric Q8.
fn quantize_kv_q8(x: &Array) -> Result<(Array, Array)> {
    let xf = astype(x, Dtype::Float32)?;
    let max_abs = ops::max_axis(&ops::abs(&xf)?, -1, true)?;
    let scale = ops::maximum(&ops::divide(&max_abs, &scalar(127.0))?, &scalar(1e-6))?;
    let q = ops::clip(&ops::round(&ops::divide(&xf, &scale)?, None)?, (-127.0f32, 127.0f32))?;
    Ok((astype(&q, Dtype::Int8)?, astype(&scale, Dtype::Float16)?))
}

fn dequantize_kv_q8(q: &Array, s: &Array) -> Result<Array> {
    Ok(ops::multiply(&astype(q, Dtype::Float16)?, s)?)
}

pub struct GdnState {
    /// last (kernel-1) pre-conv qkv rows, [K-1, conv_dim]
    pub conv: Array,
    /// [HV, DV, DK]
    pub ssm: Array,
}

pub struct AttnCache {
    pub quant: KvQuant,
    /// [1, n_kv_heads, cap, head_dim] f16 (F16) or int8 (Q8)
    pub k: Array,
    pub v: Array,
    /// Per-head-token scale [1, n_kv_heads, cap, 1] f16 when `quant == KvQuant::Q8`
    pub k_s: Option<Array>,
    pub v_s: Option<Array>,
    /// raw indexer keys, [cap, idx_dim] f32
    pub idx_raw: Array,
    /// pooled (normed, rotated) indexer keys, [pool_cap, idx_dim] f32
    pub pooled: Array,
    pub n_pooled: usize,
    pub len: usize,
    pub cap: usize,
    pool_cap: usize,
    n_kv_heads: i32,
    head_dim: i32,
    idx_dim: i32,
}

impl AttnCache {
    pub fn new(cfg: &Config) -> Result<Self> {
        Self::new_with_quant(cfg, KvQuant::F16)
    }

    pub fn new_with_quant(cfg: &Config, quant: KvQuant) -> Result<Self> {
        let (h, d, id) = (cfg.n_head_kv as i32, cfg.head_dim as i32, cfg.idx_dim as i32);
        let kv_dt = match quant {
            KvQuant::F16 => Dtype::Float16,
            KvQuant::Q8 => Dtype::Int8,
        };
        let (k_s, v_s) = match quant {
            KvQuant::F16 => (None, None),
            KvQuant::Q8 => (
                Some(ops::ones_dtype(&[1, h, GROW as i32, 1], Dtype::Float16)?),
                Some(ops::ones_dtype(&[1, h, GROW as i32, 1], Dtype::Float16)?),
            ),
        };
        Ok(Self {
            quant,
            k: ops::zeros_dtype(&[1, h, GROW as i32, d], kv_dt)?,
            v: ops::zeros_dtype(&[1, h, GROW as i32, d], kv_dt)?,
            k_s,
            v_s,
            idx_raw: ops::zeros_dtype(&[GROW as i32, id], Dtype::Float32)?,
            pooled: ops::zeros_dtype(&[(GROW / 4) as i32, id], Dtype::Float32)?,
            n_pooled: 0,
            len: 0,
            cap: GROW,
            pool_cap: GROW / 4,
            n_kv_heads: h,
            head_dim: d,
            idx_dim: id,
        })
    }

    pub fn ensure_capacity(&mut self, n: usize) -> Result<()> {
        if n <= self.cap {
            return Ok(());
        }
        let new_cap = n.div_ceil(GROW) * GROW;
        let extra = (new_cap - self.cap) as i32;
        let kv_dt = match self.quant {
            KvQuant::F16 => Dtype::Float16,
            KvQuant::Q8 => Dtype::Int8,
        };
        let kz = ops::zeros_dtype(&[1, self.n_kv_heads, extra, self.head_dim], kv_dt)?;
        self.k = concat(&[&self.k, &kz], 2)?;
        self.v = concat(&[&self.v, &kz], 2)?;
        if let (Some(ks), Some(vs)) = (&mut self.k_s, &mut self.v_s) {
            let sz = ops::ones_dtype(&[1, self.n_kv_heads, extra, 1], Dtype::Float16)?;
            *ks = concat(&[ks, &sz], 2)?;
            *vs = concat(&[vs, &sz], 2)?;
        }
        let iz = ops::zeros_dtype(&[extra, self.idx_dim], Dtype::Float32)?;
        self.idx_raw = concat(&[&self.idx_raw, &iz], 0)?;
        self.cap = new_cap;
        Ok(())
    }

    pub fn ensure_pool_capacity(&mut self, n: usize) -> Result<()> {
        if n <= self.pool_cap {
            return Ok(());
        }
        let new_cap = n.div_ceil(GROW) * GROW;
        let z = ops::zeros_dtype(&[(new_cap - self.pool_cap) as i32, self.idx_dim], Dtype::Float32)?;
        self.pooled = concat(&[&self.pooled, &z], 0)?;
        self.pool_cap = new_cap;
        Ok(())
    }

    /// Writes `kh`, `vh` (`[1, n_kv, T, D]` f16) and `k_raw` (`[T, idx_dim]` f32) starting at `pos0`.
    pub fn update_kv(&mut self, kh: &Array, vh: &Array, k_raw: &Array, pos0: usize) -> Result<()> {
        let t = kh.shape()[2] as usize;
        let n_kv = pos0 + t;
        self.ensure_capacity(n_kv)?;
        match self.quant {
            KvQuant::F16 => {
                self.k = mx::slice_update(&self.k, kh, 2, pos0 as i32)?;
                self.v = mx::slice_update(&self.v, vh, 2, pos0 as i32)?;
            }
            KvQuant::Q8 => {
                let (kq, ks) = quantize_kv_q8(kh)?;
                let (vq, vs) = quantize_kv_q8(vh)?;
                self.k = mx::slice_update(&self.k, &kq, 2, pos0 as i32)?;
                self.v = mx::slice_update(&self.v, &vq, 2, pos0 as i32)?;
                self.k_s = Some(mx::slice_update(self.k_s.as_ref().unwrap(), &ks, 2, pos0 as i32)?);
                self.v_s = Some(mx::slice_update(self.v_s.as_ref().unwrap(), &vs, 2, pos0 as i32)?);
            }
        }
        self.idx_raw = mx::slice_update(&self.idx_raw, k_raw, 0, pos0 as i32)?;
        self.len = n_kv;
        Ok(())
    }

    /// Returns dense FP16 `(keys, vals)` for `[0..n_kv]` (dequantizing if `Q8`).
    pub fn get_kv_dense(&self, n_kv: usize) -> Result<(Array, Array)> {
        let k_sl = slice(&self.k, 2, 0, n_kv as i32)?;
        let v_sl = slice(&self.v, 2, 0, n_kv as i32)?;
        match self.quant {
            KvQuant::F16 => Ok((k_sl, v_sl)),
            KvQuant::Q8 => {
                let ks = slice(self.k_s.as_ref().unwrap(), 2, 0, n_kv as i32)?;
                let vs = slice(self.v_s.as_ref().unwrap(), 2, 0, n_kv as i32)?;
                Ok((dequantize_kv_q8(&k_sl, &ks)?, dequantize_kv_q8(&v_sl, &vs)?))
            }
        }
    }

    /// QSA sparse gather: selects `cells` FIRST from compressed INT8 storage, then dequantizes
    /// ONLY the gathered sparse subset (~2048 tokens) to FP16!
    pub fn gather_kv(&self, cells: &Array) -> Result<(Array, Array)> {
        let k_g = self.k.take_axis(cells, 2)?;
        let v_g = self.v.take_axis(cells, 2)?;
        match self.quant {
            KvQuant::F16 => Ok((k_g, v_g)),
            KvQuant::Q8 => {
                let ks = self.k_s.as_ref().unwrap().take_axis(cells, 2)?;
                let vs = self.v_s.as_ref().unwrap().take_axis(cells, 2)?;
                Ok((dequantize_kv_q8(&k_g, &ks)?, dequantize_kv_q8(&v_g, &vs)?))
            }
        }
    }

    pub fn truncate(&mut self, len: usize, kpool: usize) {
        self.len = self.len.min(len);
        self.n_pooled = self.n_pooled.min(self.len / kpool);
    }

    pub fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.k, &self.v, &self.idx_raw, &self.pooled];
        if let Some(ks) = &self.k_s {
            v.push(ks);
        }
        if let Some(vs) = &self.v_s {
            v.push(vs);
        }
        v
    }

    /// Approximate allocated GPU/RAM bytes for this attention cache buffer.
    pub fn allocated_bytes(&self) -> usize {
        let kv_elem = match self.quant {
            KvQuant::F16 => 2usize,
            KvQuant::Q8 => 1usize,
        };
        let kv_bytes = 2 * self.n_kv_heads as usize * self.cap * self.head_dim as usize * kv_elem;
        let scale_bytes = match self.quant {
            KvQuant::F16 => 0,
            KvQuant::Q8 => 2 * self.n_kv_heads as usize * self.cap * 2,
        };
        let idx_bytes = self.cap * self.idx_dim as usize * 4 + self.pool_cap * self.idx_dim as usize * 4;
        kv_bytes + scale_bytes + idx_bytes
    }
}

pub struct PleState {
    /// last (kernel-1)*dilation normalized rows, [hist, hc*D]
    pub conv: Array,
}

pub struct Cache {
    pub quant: KvQuant,
    /// number of tokens processed
    pub pos: usize,
    /// every token processed (the n-gram hash needs the history)
    pub tokens: Vec<u32>,
    pub gdn: Vec<Option<GdnState>>,
    pub attn: Vec<Option<AttnCache>>,
    pub ple: Option<PleState>,
    kpool: usize,
}

impl Cache {
    pub fn new(cfg: &Config) -> Result<Self> {
        Self::new_with_quant(cfg, KvQuant::F16)
    }

    pub fn new_with_quant(cfg: &Config, quant: KvQuant) -> Result<Self> {
        let mut gdn = Vec::with_capacity(cfg.n_layer);
        let mut attn = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_recurrent[il] {
                gdn.push(Some(GdnState {
                    conv: ops::zeros_dtype(&[cfg.ssm_conv as i32 - 1, cfg.ssm_conv_dim() as i32], Dtype::Float32)?,
                    ssm: ops::zeros_dtype(&[cfg.ssm_v_heads as i32, cfg.ssm_state as i32, cfg.ssm_state as i32], Dtype::Float32)?,
                }));
                attn.push(None);
            } else {
                gdn.push(None);
                attn.push(Some(AttnCache::new_with_quant(cfg, quant)?));
            }
        }
        let ple = cfg.ple_layer.map(|_| {
            let hist = (cfg.ple_conv - 1) * cfg.ple_ngram;
            ops::zeros_dtype(&[hist as i32, cfg.hc_dim() as i32], Dtype::Float32).map(|conv| PleState { conv })
        });
        Ok(Self { quant, pos: 0, tokens: Vec::new(), gdn, attn, ple: ple.transpose()?, kpool: cfg.kpool })
    }

    /// Total allocated RAM/GPU bytes for this sequence cache (GDN + QSA + PLE).
    pub fn allocated_bytes(&self) -> usize {
        let mut total = 0usize;
        for g in self.gdn.iter().flatten() {
            let c: usize = g.conv.shape().iter().map(|&d| d as usize).product();
            let s: usize = g.ssm.shape().iter().map(|&d| d as usize).product();
            total += (c + s) * 4;
        }
        for a in self.attn.iter().flatten() {
            total += a.allocated_bytes();
        }
        if let Some(p) = &self.ple {
            let elems: usize = p.conv.shape().iter().map(|&d| d as usize).product();
            total += elems * 4;
        }
        total
    }

    /// Maximum allocated KV token capacity across attention layers (used to detect oversized stale slots).
    pub fn max_attn_cap(&self) -> usize {
        self.attn.iter().flatten().map(|a| a.cap).max().unwrap_or(0)
    }

    /// All state arrays, for evaluation.
    pub fn arrays(&self) -> Vec<&Array> {
        let mut v = Vec::new();
        for g in self.gdn.iter().flatten() {
            v.push(&g.conv);
            v.push(&g.ssm);
        }
        for a in self.attn.iter().flatten() {
            v.extend(a.arrays());
        }
        if let Some(p) = &self.ple {
            v.push(&p.conv);
        }
        v
    }

    /// The recurrent state after the first `pos` tokens (KV caches only need truncating).
    /// Holding it costs no copies: state arrays are replaced, never updated in place.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            pos: self.pos,
            gdn: self.gdn.iter().map(|g| g.as_ref().map(|g| (g.conv.clone(), g.ssm.clone()))).collect(),
            ple: self.ple.as_ref().map(|p| p.conv.clone()),
        }
    }

    /// Returns to a snapshot taken earlier on this cache (the tokens up to it must be unchanged).
    pub fn restore(&mut self, snap: &Snapshot) {
        for (g, s) in self.gdn.iter_mut().zip(&snap.gdn) {
            if let (Some(g), Some((conv, ssm))) = (g.as_mut(), s) {
                g.conv = conv.clone();
                g.ssm = ssm.clone();
            }
        }
        if let (Some(p), Some(c)) = (self.ple.as_mut(), &snap.ple) {
            p.conv = c.clone();
        }
        for a in self.attn.iter_mut().flatten() {
            a.truncate(snap.pos, self.kpool);
        }
        self.tokens.truncate(snap.pos);
        self.pos = snap.pos;
    }

    /// Keeps only the first `n_keep` tokens of the batch the checkpoint was taken for.
    pub fn rollback(&mut self, ck: Checkpoint, n_keep: usize) -> Result<()> {
        let n_batch = self.pos - ck.pos0;
        if n_keep >= n_batch {
            return Ok(());
        }
        let new_pos = ck.pos0 + n_keep;
        let n = n_keep as i32;
        for (il, r) in ck.gdn.into_iter().enumerate() {
            let Some(r) = r else { continue };
            let st = self.gdn[il].as_mut().unwrap();
            if n == 0 {
                st.conv = r.conv;
                st.ssm = r.ssm;
                continue;
            }
            let (_, ssm) = gdn::gated_delta_fused_gates(
                &slice(&r.q, 0, 0, n)?,
                &slice(&r.k, 0, 0, n)?,
                &slice(&r.v, 0, 0, n)?,
                &slice(&r.ba, 0, 0, n)?,
                &r.dt_bias,
                &r.a,
                &r.ssm,
            )?;
            st.ssm = ssm;
            let (kc, ch) = (r.conv.shape()[0], r.conv.shape()[1]);
            let padded = concat(&[&r.conv, &slice(&slice(&r.qkv, 0, 0, n)?, 1, 0, ch)?], 0)?;
            st.conv = slice(&padded, 0, n, n + kc)?;
        }
        if let (Some((old, normalized)), Some(st)) = (ck.ple, self.ple.as_mut()) {
            let hist = old.shape()[0];
            let padded = concat(&[&old, &slice(&normalized, 0, 0, n)?], 0)?;
            st.conv = slice(&padded, 0, n, n + hist)?;
        }
        for a in self.attn.iter_mut().flatten() {
            a.truncate(new_pos, self.kpool);
        }
        self.tokens.truncate(new_pos);
        self.pos = new_pos;
        Ok(())
    }
}

pub struct Snapshot {
    pub pos: usize,
    gdn: Vec<Option<(Array, Array)>>,
    ple: Option<Array>,
}

/// What the DeltaNet layers need to replay a prefix of a batch from the state before it.
pub struct GdnReplay {
    pub conv: Array,
    pub ssm: Array,
    pub qkv: Array,
    pub q: Array,
    pub k: Array,
    pub v: Array,
    pub ba: Array,
    pub dt_bias: Array,
    pub a: Array,
}

pub struct Checkpoint {
    pub pos0: usize,
    pub gdn: Vec<Option<GdnReplay>>,
    /// (conv history before the batch, normalized rows of the batch)
    pub ple: Option<(Array, Array)>,
}

impl Checkpoint {
    pub fn new(pos0: usize, n_layer: usize) -> Self {
        Self { pos0, gdn: (0..n_layer).map(|_| None).collect(), ple: None }
    }
}

/// KV cache of the MTP layer (a single QSA block).
pub struct MtpCache {
    pub attn: AttnCache,
    pub pos: usize,
}

impl MtpCache {
    pub fn new(cfg: &Config) -> Result<Self> {
        Self::new_with_quant(cfg, KvQuant::F16)
    }
    pub fn new_with_quant(cfg: &Config, quant: KvQuant) -> Result<Self> {
        Ok(Self { attn: AttnCache::new_with_quant(cfg, quant)?, pos: 0 })
    }
    pub fn truncate(&mut self, len: usize, kpool: usize) {
        self.attn.truncate(len, kpool);
        self.pos = self.pos.min(len);
    }
}
