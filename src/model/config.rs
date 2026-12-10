//! Hyperparameters of the qwen4exp architecture, read from GGUF metadata.

use anyhow::{Result, ensure};

use crate::gguf::GgufFile;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,       // trunk layers (40)
    pub n_layer_all: usize,   // trunk + MTP (41)
    pub n_embd: usize,        // 2048
    pub n_vocab: usize,       // 248320
    pub eps: f32,

    // hyper-connections
    pub hc: usize,      // 4 streams
    pub hc_rank: usize, // 256

    // attention (QSA layers)
    pub n_head: usize,    // 16
    pub n_head_kv: usize, // 2
    pub head_dim: usize,  // 256
    pub n_rot: usize,     // 64
    pub rope_base: f32,   // 1e7
    pub is_recurrent: Vec<bool>,

    // QSA indexer
    pub idx_heads: usize,   // 4
    pub idx_dim: usize,     // 128
    pub idx_budget: usize,  // 2048 tokens
    pub kpool: usize,       // 4

    // gated delta net
    pub ssm_conv: usize,   // 4
    pub ssm_state: usize,  // 128 (head dim of k and v)
    pub ssm_k_heads: usize, // 16
    pub ssm_v_heads: usize, // 32

    // MoE
    pub n_expert: usize,      // 256
    pub n_expert_used: usize, // 8
    pub n_ff_exp: usize,      // 512
    pub n_ff_shexp: usize,    // 512
    pub expert_weights_scale: f32,

    // PLE n-gram embedding
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,          // 3
    pub ple_heads_per_ngram: usize, // 8
    pub ple_conv: usize,           // 4
    pub ple_dim: usize,            // 128 per head
    pub ple_eos: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,

    pub has_mtp: bool,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.str("general.architecture")?.to_string();
        ensure!(arch == "qwen4exp", "unsupported architecture {arch} (need qwen4exp)");
        let k = |s: &str| format!("{arch}.{s}");
        let n_layer_all = g.u64(&k("block_count"))? as usize;
        let n_nextn = g.u64_or(&k("nextn_predict_layers"), 0) as usize;
        let n_layer = n_layer_all - n_nextn;
        let recurrent: Vec<bool> = match g.get(&k("attention.recurrent_layers")).ok().and_then(|v| v.as_arr()) {
            Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect(),
            None => {
                let iv = g.u64_or(&k("full_attention_interval"), 4) as usize;
                (0..n_layer_all).map(|i| i < n_layer && (i + 1) % iv != 0).collect()
            }
        };
        let ratios = g.u64_arr(&k("attention.compress_ratios")).unwrap_or_default();
        let kpool = ratios.iter().copied().find(|&r| r > 0).unwrap_or(4) as usize;

        let ple_layers = g.u64_arr(&k("ple.layers")).unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&l| l as usize);

        let cfg = Config {
            n_layer,
            n_layer_all,
            n_embd: g.u64(&k("embedding_length"))? as usize,
            n_vocab: g.tensor("token_embd.weight")?.dims[1] as usize,
            eps: g.f64(&k("attention.layer_norm_rms_epsilon"))? as f32,
            hc: g.u64(&k("hyper_connection.count"))? as usize,
            hc_rank: g.u64(&k("hyper_connection.low_rank"))? as usize,
            n_head: g.u64(&k("attention.head_count"))? as usize,
            n_head_kv: g.u64(&k("attention.head_count_kv"))? as usize,
            head_dim: g.u64(&k("attention.key_length"))? as usize,
            n_rot: g.u64(&k("rope.dimension_count"))? as usize,
            rope_base: g.f64(&k("rope.freq_base"))? as f32,
            is_recurrent: recurrent,
            idx_heads: g.u64(&k("attention.indexer.head_count"))? as usize,
            idx_dim: g.u64(&k("attention.indexer.key_length"))? as usize,
            idx_budget: g.u64(&k("attention.indexer.top_k"))? as usize,
            kpool,
            ssm_conv: g.u64(&k("ssm.conv_kernel"))? as usize,
            ssm_state: g.u64(&k("ssm.state_size"))? as usize,
            ssm_k_heads: g.u64(&k("ssm.group_count"))? as usize,
            ssm_v_heads: g.u64(&k("ssm.time_step_rank"))? as usize,
            n_expert: g.u64(&k("expert_count"))? as usize,
            n_expert_used: g.u64(&k("expert_used_count"))? as usize,
            n_ff_exp: g.u64(&k("expert_feed_forward_length"))? as usize,
            n_ff_shexp: g.u64(&k("expert_shared_feed_forward_length"))? as usize,
            expert_weights_scale: g.f64_or(&k("expert_weights_scale"), 0.0) as f32,
            ple_layer,
            ple_ngram: g.u64_or(&k("ple.ngram_size"), 3) as usize,
            ple_heads_per_ngram: g.u64_or(&k("ple.heads_per_ngram"), 8) as usize,
            ple_conv: g.u64_or(&k("ple.conv_kernel"), 4) as usize,
            ple_dim: g.u64_or(&k("embedding_length_per_layer_input"), 128) as usize,
            ple_eos: g.u64_or(&k("ple.eos_token_id"), 248044) as u32,
            ple_multipliers: g.u64_arr(&k("ple.layer_multipliers")).unwrap_or_default(),
            ple_offsets: g.u64_arr(&k("ple.head_offsets")).unwrap_or_default(),
            ple_vocab: g.u64_arr(&k("ple.head_vocab_sizes")).unwrap_or_default(),
            has_mtp: n_nextn > 0 && g.tensors.contains_key(&format!("blk.{n_layer}.nextn.eh_proj.weight")),
        };
        if cfg.ple_layer.is_some() {
            ensure!(cfg.ple_multipliers.len() >= cfg.ple_ngram, "PLE multipliers missing");
            ensure!(cfg.ple_offsets.len() >= cfg.ple_heads(), "PLE head offsets missing");
            ensure!(cfg.ple_vocab.len() >= cfg.ple_heads(), "PLE vocab sizes missing");
        }
        ensure!(cfg.idx_budget % cfg.kpool == 0, "indexer budget must be a multiple of the pool size");
        Ok(cfg)
    }

    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
    pub fn ple_heads(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_heads_per_ngram
    }
    pub fn ssm_key_dim(&self) -> usize {
        self.ssm_state * self.ssm_k_heads
    }
    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_state * self.ssm_v_heads
    }
    pub fn ssm_conv_dim(&self) -> usize {
        2 * self.ssm_key_dim() + self.ssm_value_dim()
    }
    /// Pools picked by the indexer per query.
    pub fn idx_top_pools(&self) -> usize {
        self.idx_budget / self.kpool
    }
}
