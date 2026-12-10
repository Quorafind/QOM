//! Per-sequence state: KV + indexer caches of the QSA layers, DeltaNet conv/recurrent state, the
//! PLE conv history, and the checkpoint used to roll a verified batch back to its accepted prefix.

use anyhow::Result;
use mlx_rs::{Array, Dtype, ops};

use crate::kernels::gdn;
use crate::model::config::Config;
use crate::mx::{concat, slice};

const GROW: usize = 2048;

pub struct GdnState {
    /// last (kernel-1) pre-conv qkv rows, [K-1, conv_dim]
    pub conv: Array,
    /// [HV, DV, DK]
    pub ssm: Array,
}

pub struct AttnCache {
    /// [1, n_kv_heads, cap, head_dim] f16
    pub k: Array,
    pub v: Array,
    /// raw indexer keys, [cap, idx_dim] f32
    pub idx_raw: Array,
    /// pooled (normed, rotated) indexer keys, [pool_cap, idx_dim] f32
    pub pooled: Array,
    pub n_pooled: usize,
    pub len: usize,
    cap: usize,
    pool_cap: usize,
    n_kv_heads: i32,
    head_dim: i32,
    idx_dim: i32,
}

impl AttnCache {
    pub fn new(cfg: &Config) -> Result<Self> {
        let (h, d, id) = (cfg.n_head_kv as i32, cfg.head_dim as i32, cfg.idx_dim as i32);
        Ok(Self {
            k: ops::zeros_dtype(&[1, h, GROW as i32, d], Dtype::Float16)?,
            v: ops::zeros_dtype(&[1, h, GROW as i32, d], Dtype::Float16)?,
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
        let kz = ops::zeros_dtype(&[1, self.n_kv_heads, extra, self.head_dim], Dtype::Float16)?;
        self.k = concat(&[&self.k, &kz], 2)?;
        self.v = concat(&[&self.v, &kz], 2)?;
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

    pub fn truncate(&mut self, len: usize, kpool: usize) {
        self.len = self.len.min(len);
        self.n_pooled = self.n_pooled.min(self.len / kpool);
    }

    pub fn arrays(&self) -> [&Array; 4] {
        [&self.k, &self.v, &self.idx_raw, &self.pooled]
    }
}

pub struct PleState {
    /// last (kernel-1)*dilation normalized rows, [hist, hc*D]
    pub conv: Array,
}

pub struct Cache {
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
                attn.push(Some(AttnCache::new(cfg)?));
            }
        }
        let ple = cfg.ple_layer.map(|_| {
            let hist = (cfg.ple_conv - 1) * cfg.ple_ngram;
            ops::zeros_dtype(&[hist as i32, cfg.hc_dim() as i32], Dtype::Float32).map(|conv| PleState { conv })
        });
        Ok(Self { pos: 0, tokens: Vec::new(), gdn, attn, ple: ple.transpose()?, kpool: cfg.kpool })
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
        Ok(Self { attn: AttnCache::new(cfg)?, pos: 0 })
    }
    pub fn truncate(&mut self, len: usize, kpool: usize) {
        self.attn.truncate(len, kpool);
        self.pos = self.pos.min(len);
    }
}
