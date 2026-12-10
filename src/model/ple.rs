//! PLE n-gram hash embedding: every token gathers `ple_heads` rows of a 20B-parameter table
//! that stays on the SSD (memory-mapped), so it never takes GPU memory.
//!
//!   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);   row = mixed_n % vocab[h] + offset[h]
//!
//! An EOS (or a missing predecessor) cuts the window: it and everything older read as EOS.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::gguf::{GgufFile, TensorInfo};
use crate::model::config::Config;
use crate::quant::{GgmlType, cpu};

pub struct NgramTable {
    file: GgufFile,
    info: TensorInfo,
    row_bytes: usize,
    row_elems: usize,
    n_rows: u64,
}

impl NgramTable {
    pub fn open(path: &Path, cfg: &Config) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let info = file
            .tensors
            .get("per_layer_token_embd.weight")
            .or_else(|| file.tensors.values().find(|t| t.dims.len() == 2 && t.dims[0] as usize == cfg.ple_dim))
            .cloned()
            .with_context(|| format!("no n-gram table tensor in {}", path.display()))?;
        ensure!(info.dims[0] as usize == cfg.ple_dim, "n-gram table row width {} != {}", info.dims[0], cfg.ple_dim);
        ensure!(
            matches!(info.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32 | GgmlType::Q8_0),
            "unsupported n-gram table type {}",
            info.ty.name()
        );
        let max_row = (0..cfg.ple_heads()).map(|h| cfg.ple_offsets[h] + cfg.ple_vocab[h]).max().unwrap_or(0);
        ensure!(info.dims[1] >= max_row, "n-gram table has {} rows, needs {max_row}", info.dims[1]);
        let row_elems = info.dims[0] as usize;
        Ok(Self { row_bytes: info.ty.row_bytes(row_elems), row_elems, n_rows: info.dims[1], file, info })
    }

    pub fn type_name(&self) -> &'static str {
        self.info.ty.name()
    }

    fn row(&self, r: u64, out: &mut [f32]) {
        debug_assert!(r < self.n_rows);
        let off = self.info.offset as usize + r as usize * self.row_bytes;
        cpu::dequantize_row(self.info.ty, &self.file.mmap[off..off + self.row_bytes], out);
    }

    /// Gathers the embedding rows for `rows` (n_tokens * ple_heads indices) into a flat buffer of
    /// n_tokens * ple_heads * ple_dim floats, reading from the SSD in parallel.
    pub fn gather(&self, rows: &[u64]) -> Vec<f32> {
        let d = self.row_elems;
        let mut out = vec![0f32; rows.len() * d];
        out.par_chunks_mut(d).zip(rows.par_iter()).for_each(|(dst, &r)| self.row(r, dst));
        out
    }
}

/// Computes the table rows for `tokens`, given the tokens that precede them (`history`, oldest
/// first). Returns n_tokens * ple_heads row indices, token-major.
pub fn ngram_rows(cfg: &Config, history: &[u32], tokens: &[u32]) -> Vec<u64> {
    let n_gram = cfg.ple_ngram;
    let per = cfg.ple_heads_per_ngram;
    let n_heads = cfg.ple_heads();
    let eos = cfg.ple_eos as u64;
    let mut out = Vec::with_capacity(tokens.len() * n_heads);
    let mut ctx = vec![0u64; n_gram];
    for (i, &t) in tokens.iter().enumerate() {
        ctx[0] = t as u64;
        let mut cut = false;
        for s in 1..n_gram {
            // predecessor s positions back
            let prev = if s <= i {
                Some(tokens[i - s])
            } else {
                let back = s - i; // how far into history
                history.len().checked_sub(back).map(|j| history[j])
            };
            let p = if cut { None } else { prev };
            cut = cut || p.is_none() || p.map(|x| x as u64) == Some(eos);
            ctx[s] = if cut { eos } else { p.unwrap() as u64 };
        }
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(cfg.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(cfg.ple_multipliers[j]);
            }
            let base = (n - 2) * per;
            for g in 0..per {
                let h = base + g;
                out.push(mixed % cfg.ple_vocab[h] + cfg.ple_offsets[h]);
            }
        }
    }
    out
}
