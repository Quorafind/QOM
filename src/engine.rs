//! Generation: chunked prefill with multi-slot prefix reuse, plain decode, and lossless hybrid
//! speculative decoding combining `SamLookup` (Suffix Automaton burst drafting) + native MTP head.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow};
use mlx_rs::{Array, Dtype, ops};

use crate::grammar::JsonGrammar;
use crate::kv_store::{self, FlashKvStore};
use crate::model::cache::{KvQuant, MtpCache, Snapshot};
use crate::model::dflash2::{DFlash2, DFlash2Cache};
use crate::model::{Cache, Logits, Model};
use crate::mx::{self, concat, slice};
use crate::sam::SamLookup;
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::Tok;
use crate::vision::{EncodedImage, VisionEncoder};

/// Speculative decoding strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMode {
    /// Disable speculative decoding (1 token / step baseline).
    Off,
    /// Native Qwen4 MTP draft head only.
    Mtp,
    /// Zero-weight Suffix Automaton (`SamLookup`) burst drafting only.
    Sam,
    /// DFlash2 block-diffusion drafter (7 parallel draft tokens per pass).
    DFlash2,
    /// Hybrid (`SamLookup` + `DFlash2` when loaded, else `SamLookup` + `MTP`, 100% lossless).
    Hybrid,
}

impl SpecMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Ok(Self::Off),
            "mtp" => Ok(Self::Mtp),
            "sam" | "samlookup" => Ok(Self::Sam),
            "dflash" | "dflash2" => Ok(Self::DFlash2),
            "hybrid" | "auto" | "both" | "sam+mtp" | "sam+dflash2" => Ok(Self::Hybrid),
            _ => Err(anyhow!("unknown spec mode {s:?} (off, mtp, sam, dflash2, hybrid)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::Sam => "sam",
            Self::DFlash2 => "dflash2",
            Self::Hybrid => "hybrid",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Off => "关闭",
            Self::Mtp => "原生 MTP",
            Self::Sam => "SamLookup",
            Self::DFlash2 => "DFlash2",
            Self::Hybrid => "混合加速",
        }
    }

    pub fn uses_mtp(self) -> bool {
        matches!(self, Self::Mtp | Self::Hybrid)
    }

    pub fn uses_sam(self) -> bool {
        matches!(self, Self::Sam | Self::Hybrid)
    }

    pub fn uses_dflash2(self) -> bool {
        matches!(self, Self::DFlash2 | Self::Hybrid)
    }
}

#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub prefill_chunk: usize,
    /// MTP draft tokens per step (0 disables MTP head even in Mtp/Hybrid mode)
    pub draft: usize,
    /// Speculative decoding mode (Hybrid = SamLookup burst + MTP fallback)
    pub spec_mode: SpecMode,
    /// Max draft tokens proposed per SamLookup hit (e.g. 8)
    pub sam_draft: usize,
    /// Minimum suffix match length before triggering a SamLookup burst (e.g. 4)
    pub sam_min_match: usize,
    /// KV cache precision (`Q8` saves ~48% KV RAM & SSD, `F16` keeps lossless FP16)
    pub kv_quant: KvQuant,
    /// Hard maximum context length guard (protects 32 GB Macs from runaway OOM prompts)
    pub max_ctx: usize,
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            prefill_chunk: 512,
            draft: 1,
            spec_mode: SpecMode::Hybrid,
            sam_draft: 8,
            sam_min_match: 4,
            kv_quant: KvQuant::Q8,
            max_ctx: 32768,
        }
    }
}

pub struct Engine {
    pub model: Model,
    pub tok: Tok,
    pub tok_path: std::path::PathBuf,
    pub opts: EngineOpts,
    /// Optional pure-CPU `mmproj` vision encoder (0 GPU VRAM).
    pub vision: Option<Arc<VisionEncoder>>,
    /// Optional DFlash2 block-diffusion drafter (7 parallel draft tokens per step).
    pub dflash2: Option<DFlash2>,
}

pub struct Session {
    pub cache: Cache,
    pub mtp: Option<MtpCache>,
    pub dflash: Option<DFlash2Cache>,
    /// trunk residual of the last processed position, [1, hc*D] (the MTP head's next h)
    last_h: Option<Array>,
    /// state at the end of the last prompt: a follow-up turn resumes from it even when the
    /// re-encoded reply differs from the tokens that were generated (includes DFlash2 KV snapshot)
    snap: Option<(Snapshot, Option<Array>, Option<DFlash2Cache>)>,
    /// state at the shared `system + tools` boundary so sibling multi-agent sessions can branch
    /// directly off the shared prefix in Hot RAM with zero re-prefill!
    shared_snap: Option<(Snapshot, Option<Array>, Option<DFlash2Cache>)>,
}

impl Session {
    pub fn from_restored(cache: Cache, last_h: Option<Array>, mtp: Option<MtpCache>) -> Self {
        let snap = if cache.pos > 0 { Some((cache.snapshot(), last_h.clone(), None)) } else { None };
        Self { cache, mtp, dflash: None, last_h, snap, shared_snap: None }
    }

    pub fn last_h(&self) -> Option<&Array> {
        self.last_h.as_ref()
    }

    /// Returns the number of tokens from `prompt` that this session can reuse without recomputation.
    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        let cached = self.cache.tokens.len();
        let mut best = 0usize;
        if cached > 0 && cached < prompt.len() && prompt[..cached] == self.cache.tokens[..] {
            best = best.max(cached);
        }
        if let Some((snap, _, _)) = &self.snap {
            let p = snap.pos;
            if p > best && p < prompt.len() && p <= cached && prompt[..p] == self.cache.tokens[..p] {
                best = p;
            }
        }
        if let Some((snap, _, _)) = &self.shared_snap {
            let p = snap.pos;
            if p > best && p < prompt.len() && p <= cached && prompt[..p] == self.cache.tokens[..p] {
                best = p;
            }
        }
        best
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CacheTier {
    #[default]
    None,
    HotRam,
    ColdSsd,
}

#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    /// Optional RFC 8259 JSON grammar constraint (`response_format: json_object | json_schema`).
    pub json_grammar: Option<JsonGrammar>,
    /// Optional CPU-encoded visual embeddings to inject at `<|image_pad|>` token positions.
    pub images: Vec<EncodedImage>,
}

#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_tier: CacheTier,
    pub ssd_restore_ms: f64,
    pub gen_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub drafted: usize,
    pub accepted: usize,
    pub sam_drafted: usize,
    pub sam_accepted: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    pub dflash_drafted: usize,
    pub dflash_accepted: usize,
    pub decode_steps: usize,
    pub finish: &'static str,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        (self.prompt_tokens - self.cached_tokens) as f64 / self.prefill_s.max(1e-9)
    }
    pub fn decode_tps(&self) -> f64 {
        self.gen_tokens.saturating_sub(1) as f64 / self.decode_s.max(1e-9)
    }
    pub fn tokens_per_step(&self) -> f64 {
        if self.decode_steps == 0 {
            1.0
        } else {
            self.gen_tokens.saturating_sub(1) as f64 / self.decode_steps as f64
        }
    }
}

/// What the token callback wants next.
#[derive(PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

fn eval_all(xs: &[&Array]) -> Result<()> {
    mlx_rs::transforms::eval(xs.iter().copied())?;
    Ok(())
}

fn logits_row(logits: &Array, row: i32) -> Result<Vec<f32>> {
    mx::to_vec_f32(&slice(logits, 0, row, row + 1)?)
}

impl Engine {
    pub fn new_session(&self) -> Result<Session> {
        let want_spec = (self.opts.spec_mode.uses_mtp() && self.opts.draft > 0)
            || (self.opts.spec_mode.uses_dflash2() && self.dflash2.is_some());
        self.new_session_with(want_spec)
    }

    /// A session that decodes with MTP/DFlash2 speculation when `speculative`.
    pub fn new_session_with(&self, speculative: bool) -> Result<Session> {
        let cfg = &self.model.cfg;
        let q = self.opts.kv_quant;
        let dflash = if speculative && self.opts.spec_mode.uses_dflash2() {
            self.dflash2.as_ref().map(|df| df.new_cache())
        } else {
            None
        };
        Ok(Session {
            cache: Cache::new_with_quant(cfg, q)?,
            mtp: if self.model.mtp.is_some() && speculative && (self.opts.spec_mode.uses_mtp() || dflash.is_none()) {
                Some(MtpCache::new_with_quant(cfg, q)?)
            } else {
                None
            },
            dflash,
            last_h: None,
            snap: None,
            shared_snap: None,
        })
    }

    fn eval_session(&self, s: &Session, extra: &[&Array]) -> Result<()> {
        let mut v: Vec<&Array> = s.cache.arrays();
        if let Some(m) = &s.mtp {
            v.extend(m.attn.arrays());
        }
        if let Some(df) = &s.dflash {
            v.extend(df.arrays());
        }
        if let Some(h) = &s.last_h {
            v.push(h);
        }
        v.extend_from_slice(extra);
        eval_all(&v)
    }

    /// Feeds `tokens` to the trunk (and the MTP / DFlash2 caches), returning the logits of the last one.
    /// When `vision` is `Some((img_tok, flat_embeds, cursor))`, visual embeddings are spliced into
    /// every `img_tok` position across prefill chunks.
    fn feed(
        &self,
        s: &mut Session,
        tokens: &[u32],
        want_logits: bool,
        mut vision: Option<(u32, &[f32], &mut usize)>,
    ) -> Result<Option<Array>> {
        let m = &self.model;
        let d = m.cfg.n_embd;
        let chunk = self.opts.prefill_chunk.max(1);
        let mut last = None;
        let n_chunks = tokens.len().div_ceil(chunk);
        let cap_layers: &[usize] = match (&self.dflash2, &s.dflash) {
            (Some(df), Some(dc)) if dc.pos == s.cache.pos => &df.cfg.capture_layers,
            _ => &[],
        };
        for (ci, c) in tokens.chunks(chunk).enumerate() {
            let is_last = ci + 1 == n_chunks;
            let want = if is_last && want_logits { Logits::Last } else { Logits::None };
            let chunk_pos0 = s.cache.pos;
            let chunk_vis = if let Some((img_tok, flat, ref mut cursor)) = vision {
                let n_img = c.iter().filter(|&&t| t == img_tok).count();
                if n_img > 0 {
                    let start = **cursor * d;
                    let end = ((**cursor + n_img) * d).min(flat.len());
                    **cursor += n_img;
                    Some((img_tok, &flat[start.min(end)..end]))
                } else {
                    None
                }
            } else {
                None
            };
            let (out, _) = m.forward_full(&mut s.cache, c, chunk_vis, cap_layers, want, false)?;
            let t = c.len() as i32;
            if let (Some(df), Some(dc), Some(aux)) = (&self.dflash2, s.dflash.as_mut(), out.aux.as_ref()) {
                df.append_context(dc, aux, chunk_pos0)?;
            }
            if let Some(mtp) = s.mtp.as_mut() {
                // pair each token with the trunk h of the position before it
                let prev = match &s.last_h {
                    Some(h) => h.clone(),
                    None => ops::zeros_dtype(&[1, (m.cfg.hc_dim()) as i32], Dtype::Float32)?,
                };
                let h_prev = if t > 1 { concat(&[&prev, &slice(&out.h, 0, 0, t - 1)?], 0)? } else { prev };
                let _ = m.mtp_forward(mtp, c, &h_prev, Logits::None)?;
            }
            s.last_h = Some(slice(&out.h, 0, t - 1, t)?);
            match &out.logits {
                Some(l) => self.eval_session(s, &[l])?,
                None => self.eval_session(s, &[])?,
            }
            last = out.logits;
        }
        Ok(last)
    }

    /// Positions the session at the longest reusable prefix of `prompt`; returns its length.
    fn reuse_prefix(&self, s: &mut Session, prompt: &[u32]) -> Result<usize> {
        let cached = s.cache.tokens.len();
        if cached > 0 && cached < prompt.len() && prompt[..cached] == s.cache.tokens[..] {
            return Ok(cached);
        }
        // Check `snap` (prompt_end) first, then `shared_snap` (system+tools boundary) — pick longest!
        let mut best_snap: Option<(usize, bool)> = None;
        if let Some((snap, _, _)) = &s.snap {
            let p = snap.pos;
            if p > 0 && p < prompt.len() && p <= cached && prompt[..p] == s.cache.tokens[..p] {
                best_snap = Some((p, false));
            }
        }
        if let Some((snap, _, _)) = &s.shared_snap {
            let p = snap.pos;
            if p > 0
                && p < prompt.len()
                && p <= cached
                && prompt[..p] == s.cache.tokens[..p]
                && best_snap.map_or(true, |(bp, _)| p > bp)
            {
                best_snap = Some((p, true));
            }
        }
        if let Some((p, is_shared)) = best_snap {
            let chosen = if is_shared { s.shared_snap.as_ref() } else { s.snap.as_ref() };
            if let Some((snap, h, saved_df)) = chosen {
                let saved_df = saved_df.clone();
                let h = h.clone();
                s.cache.restore(snap);
                if let Some(m) = s.mtp.as_mut() {
                    m.truncate(p, self.model.cfg.kpool);
                }
                if let Some(df_snap) = saved_df {
                    // Restores exact DFlash2 sliding-window KV at `p` even after a >2048-token turn!
                    s.dflash = Some(df_snap);
                } else if let Some(dc) = s.dflash.as_mut() {
                    let _ = dc.truncate(p);
                }
                s.last_h = h;
            }
            return Ok(p);
        }
        if cached > 0 {
            *s = self.new_session_with(s.mtp.is_some() || s.dflash.is_some())?;
        }
        Ok(0)
    }

    /// Finds the end of the leading `system` / `tools` header block in a Qwen4 chat prompt
    /// (right after the `<|im_end|>\n` preceding the first `user` turn).
    /// Returns `Some(pos)` when the shared prefix is substantial (>= 48 tokens) and leaves room for user input.
    fn find_shared_prefix_boundary(&self, prompt: &[u32]) -> Option<usize> {
        let user_prefix = self.tok.encode_scaffold_prefix("<|im_start|>user\n")?;
        if user_prefix.is_empty() || prompt.len() < user_prefix.len() + 64 {
            return None;
        }
        // Locate the first `<|im_start|>user\n` sequence in `prompt`.
        let pos = prompt.windows(user_prefix.len()).position(|w| w == user_prefix.as_slice())?;
        if pos >= 48 && pos + 8 < prompt.len() {
            Some(pos)
        } else {
            None
        }
    }

    /// Generates a completion of `prompt`, calling `on_token` for every new token.
    /// Reuses the session's state when its tokens are a prefix of `prompt`.
    pub fn generate(
        &self,
        s: &mut Session,
        prompt: &[u32],
        params: &GenParams,
        on_token: impl FnMut(u32) -> Flow,
    ) -> Result<GenStats> {
        self.generate_with_kv(s, prompt, params, None, 0, on_token)
    }

    /// Like [`generate`], with optional `FlashKvStore` NVMe SSD checkpointing at both the shared
    /// `system + tools` boundary (for multi-agent fanout) and `prompt_end` (for paused-agent wakeups).
    pub fn generate_with_kv(
        &self,
        s: &mut Session,
        prompt: &[u32],
        params: &GenParams,
        kv_store: Option<&FlashKvStore>,
        model_sig: u64,
        mut on_token: impl FnMut(u32) -> Flow,
    ) -> Result<GenStats> {
        if self.opts.max_ctx > 0 && prompt.len() >= self.opts.max_ctx {
            return Err(anyhow!(
                "context_length_exceeded: prompt has {} tokens, exceeds max_ctx ({})",
                prompt.len(),
                self.opts.max_ctx
            ));
        }
        let max_gen = if self.opts.max_ctx > 0 {
            params.max_tokens.min(self.opts.max_ctx.saturating_sub(prompt.len())).max(1)
        } else {
            params.max_tokens
        };
        let has_images = !params.images.is_empty();
        let img_tok = self.tok.image_pad.unwrap_or(248056);
        let flat_img: Vec<f32> = if has_images {
            let total: usize = params.images.iter().map(|im| im.embeds.len()).sum();
            let mut v = Vec::with_capacity(total);
            for im in &params.images {
                v.extend_from_slice(&im.embeds);
            }
            v
        } else {
            Vec::new()
        };
        let mut img_cursor = 0usize;

        let mut st = GenStats { prompt_tokens: prompt.len(), ..Default::default() };
        if has_images {
            // Never reuse a KV prefix that contains `<|image_pad|>` tokens from a different image!
            let reusable = self.reuse_prefix(s, prompt)?;
            if reusable > 0 && prompt[..reusable].contains(&img_tok) {
                *s = self.new_session_with(s.mtp.is_some() || s.dflash.is_some())?;
                st.cached_tokens = 0;
            } else {
                st.cached_tokens = reusable;
            }
        } else {
            st.cached_tokens = self.reuse_prefix(s, prompt)?;
        }
        if st.cached_tokens > 0 {
            st.cache_tier = CacheTier::HotRam;
        }

        let t0 = Instant::now();
        let shared_split = self
            .find_shared_prefix_boundary(prompt)
            .filter(|&b| b > st.cached_tokens && b < prompt.len() && !prompt[..b].contains(&img_tok));

        let logits = if let Some(split) = shared_split {
            // Split prefill cleanly at the shared `system + tools` boundary (0 extra FLOPs) so we
            // capture a reusable branch point for sibling subagents in both Hot RAM and Cold SSD!
            let _ = self.feed(s, &prompt[st.cached_tokens..split], false, None)?;
            s.shared_snap = Some((s.cache.snapshot(), s.last_h.clone(), s.dflash.clone()));
            if let Some(store) = kv_store {
                if store.is_enabled() && !store.contains_exact(&prompt[..split]) {
                    if let Ok(ck) = kv_store::capture_state(model_sig, &s.cache, s.last_h.as_ref(), s.mtp.as_ref()) {
                        store.store_async(ck);
                    }
                }
            }
            let vis = has_images.then_some((img_tok, flat_img.as_slice(), &mut img_cursor));
            self.feed(s, &prompt[split..], true, vis)?.expect("logits")
        } else {
            let vis = has_images.then_some((img_tok, flat_img.as_slice(), &mut img_cursor));
            self.feed(s, &prompt[st.cached_tokens..], true, vis)?.expect("logits")
        };

        if !has_images {
            s.snap = Some((s.cache.snapshot(), s.last_h.clone(), s.dflash.clone()));
            // Asynchronously persist the prompt_end checkpoint to Cold NVMe SSD when worth caching (>= 64 tok).
            if let Some(store) = kv_store {
                if store.is_enabled() && prompt.len() >= 64 && !store.contains_exact(prompt) {
                    if let Ok(ck) = kv_store::capture_state(model_sig, &s.cache, s.last_h.as_ref(), s.mtp.as_ref()) {
                        store.store_async(ck);
                    }
                }
            }
        } else {
            // Do not snapshot post-image state into `snap` so subsequent requests won't collide on `<|image_pad|>`.
            s.snap = None;
        }
        let mut sampler = Sampler::new(params.sampling.clone());
        let mut seen: Vec<u32> = Vec::new();
        let mut grammar = params.json_grammar.clone();
        let vocab_bytes = grammar.as_ref().map(|_| self.tok.vocab_bytes(self.model.cfg.n_vocab));
        let greedy_fast = sampler.is_greedy() && sampler.p.presence_penalty == 0.0;

        let mut row = logits_row(&logits, 0)?;
        if let (Some(g), Some(vb)) = (&grammar, vocab_bytes) {
            g.mask_logits(&mut row, vb, greedy_fast);
        }
        let mut x = sampler.sample(&row, &seen);
        if let (Some(g), Some(vb)) = (&mut grammar, vocab_bytes) {
            g.advance_token(x, vb, self.tok.think_close);
        }
        st.prefill_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        st.finish = "length";
        let mut emit = |t: u32, st: &mut GenStats, seen: &mut Vec<u32>| -> bool {
            st.gen_tokens += 1;
            seen.push(t);
            if self.tok.is_stop(t) {
                st.finish = "stop";
                return false;
            }
            if on_token(t) == Flow::Stop {
                st.finish = "stop";
                return false;
            }
            st.gen_tokens < max_gen
        };
        if !emit(x, &mut st, &mut seen) {
            st.decode_s = t1.elapsed().as_secs_f64();
            return Ok(st);
        }

        // When JSON grammar constraint is active, run clean single-step grammar-masked decoding so
        // every token strictly obeys RFC 8259 JSON without malformed speculative bursts.
        if let (Some(mut g), Some(vb)) = (grammar, vocab_bytes) {
            loop {
                st.decode_steps += 1;
                let (out, _) = self.model.forward(&mut s.cache, &[x], Logits::Last, false)?;
                let l = out.logits.unwrap();
                s.last_h = Some(out.h);
                self.eval_session(s, &[&l])?;
                let mut r = logits_row(&l, 0)?;
                g.mask_logits(&mut r, vb, greedy_fast);
                x = sampler.sample(&r, &seen);
                g.advance_token(x, vb, self.tok.think_close);
                if !emit(x, &mut st, &mut seen) {
                    break;
                }
            }
            st.decode_s = t1.elapsed().as_secs_f64();
            return Ok(st);
        }

        let use_sam = self.opts.spec_mode.uses_sam() && self.opts.sam_draft > 0;
        let use_dflash = self.dflash2.is_some()
            && self.opts.spec_mode.uses_dflash2()
            && s.dflash.as_ref().is_some_and(|dc| dc.pos == s.cache.pos);
        // Keep MTP enabled as a live fallback in Hybrid mode (for SSD-restored sessions AND low-acceptance stop-loss!).
        let use_mtp = s.mtp.is_some() && self.opts.spec_mode.uses_mtp() && self.opts.draft > 0;

        if use_sam || use_dflash || use_mtp {
            let sam = if use_sam {
                let mut sm = SamLookup::from_tokens(prompt);
                sm.push_and_advance(x);
                Some(sm)
            } else {
                None
            };
            self.decode_speculative(s, &mut st, &mut sampler, &mut seen, x, sam, use_dflash, use_mtp, &mut emit)?;
        } else if sampler.is_greedy() && sampler.p.presence_penalty == 0.0 {
            loop {
                st.decode_steps += 1;
                let (out, _) = self.model.forward(&mut s.cache, &[x], Logits::Last, false)?;
                let l = out.logits.unwrap();
                let tok_gpu = ops::indexing::argmax_axis(&l, -1, false)?;
                s.last_h = Some(out.h);
                self.eval_session(s, &[&tok_gpu])?;
                x = mx::to_vec_i32(&tok_gpu)?[0] as u32;
                if !emit(x, &mut st, &mut seen) {
                    break;
                }
            }
        } else {
            loop {
                st.decode_steps += 1;
                let (out, _) = self.model.forward(&mut s.cache, &[x], Logits::Last, false)?;
                let l = out.logits.unwrap();
                s.last_h = Some(out.h);
                self.eval_session(s, &[&l])?;
                x = sampler.sample(&logits_row(&l, 0)?, &seen);
                if !emit(x, &mut st, &mut seen) {
                    break;
                }
            }
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        Ok(st)
    }

    /// Unified lossless speculative decoder supporting:
    /// - `SamLookup` (Suffix Automaton burst drafting, 0 GPU draft cost)
    /// - `DFlash2` (5-layer block-diffusion parallel drafter, 7 draft tokens per pass)
    /// - Native MTP head (single-call fused catchup + prefetch)
    /// - `Hybrid` (`SamLookup` + `DFlash2` when loaded, else `SamLookup` + `MTP`)
    #[allow(clippy::too_many_arguments)]
    fn decode_speculative(
        &self,
        s: &mut Session,
        st: &mut GenStats,
        sampler: &mut Sampler,
        seen: &mut Vec<u32>,
        mut x: u32,
        mut sam: Option<SamLookup>,
        use_dflash: bool,
        use_mtp: bool,
        emit: &mut impl FnMut(u32, &mut GenStats, &mut Vec<u32>) -> bool,
    ) -> Result<()> {
        let m = &self.model;
        let k_mtp = self.opts.draft.max(1);
        let sam_draft = self.opts.sam_draft;
        let sam_min = self.opts.sam_min_match.max(1);
        let pure_greedy = sampler.is_greedy() && sampler.p.presence_penalty == 0.0;
        let v = m.cfg.n_vocab;
        let dflash_cap: &[usize] = if use_dflash {
            &self.dflash2.as_ref().unwrap().cfg.capture_layers
        } else {
            &[]
        };

        // Prefetched 1st MTP draft token & its MTP hidden state (when MTP already processed `x`).
        let mut prefetched: Option<(u32, Array)> = None;
        // Deferred `(tokens, h_prev)` batches skipped during consecutive SAM bursts so MTP runs
        // ZERO times during SAM bursts and catches up in ONE batched pass on miss / finish.
        let mut pending_mtp_toks: Vec<u32> = Vec::new();
        let mut pending_mtp_h: Vec<Array> = Vec::new();
        // Adaptive SAM cooldown: after a 0-accept SAM miss, skip short incidental matches briefly
        // so novel prose stays at full MTP speed without false-positive batched passes.
        let mut sam_cooldown: usize = 0;

        let pick_sam = |sm: &SamLookup, cooldown: usize, with_dflash: bool| -> Option<Vec<u32>> {
            let base_min = if with_dflash { sam_min.max(6) } else { sam_min };
            let eff_min = if cooldown > 0 { base_min + 2 } else { base_min };
            let (mlen, mut d) = sm.draft(eff_min, sam_draft)?;
            let cap = if mlen <= base_min { sam_draft.min(4) } else { sam_draft };
            d.truncate(cap);
            if d.is_empty() || (with_dflash && d.len() < 6) { None } else { Some(d) }
        };

        // Adaptive DFlash2 verify width (2..=7) + low-acceptance stop-loss:
        // - High acceptance (code/math): runs full DFlash2 (up to 7 drafts/step).
        // - Moderate low acceptance (`< 1.35` after 6 steps): falls back to MTP (`d=1`) in Hybrid.
        // - Very low acceptance (`< 1.05`, e.g. high-entropy prose): exponential backoff to fast
        //   1-token trunk decode so throughput never degrades meaningfully below baseline.
        let max_df_k = self.dflash2.as_ref().map_or(7, |df| df.cfg.block_size.saturating_sub(1).max(1));
        let mut df_ema_acc: f32 = max_df_k as f32 * 0.60;
        let mut df_steps: usize = 0;
        let mut df_paused_steps: usize = 0;
        let mut df_pause_plain: bool = false;
        let mut df_backoff: usize = 24;

        let flush_pending_mtp = |s: &mut Session,
                                 ptoks: &mut Vec<u32>,
                                 ph: &mut Vec<Array>,
                                 extra_tok: Option<(u32, Array)>,
                                 want: Logits|
         -> Result<Option<(Option<Array>, Array)>> {
            if let Some((t, h)) = extra_tok {
                ptoks.push(t);
                ph.push(h);
            }
            if ptoks.is_empty() {
                return Ok(None);
            }
            let mtp = s.mtp.as_mut().unwrap();
            let refs: Vec<&Array> = ph.iter().collect();
            let h_all = if refs.len() == 1 { refs[0].clone() } else { concat(&refs, 0)? };
            let res = m.mtp_forward(mtp, ptoks, &h_all, want)?;
            ptoks.clear();
            ph.clear();
            Ok(Some(res))
        };

        loop {
            st.decode_steps += 1;
            let p = s.cache.pos;
            let df_active = use_dflash && df_paused_steps == 0;
            let allow_mtp_step = use_mtp && !(use_dflash && df_paused_steps > 0 && df_pause_plain);
            if df_paused_steps > 0 {
                df_paused_steps -= 1;
                if df_paused_steps == 0 {
                    df_steps = 0;
                    df_pause_plain = false;
                    df_ema_acc = max_df_k as f32 * 0.50;
                }
            }

            // 1. Check SamLookup first (< 5 µs on CPU). When DFlash2 is active, only let SAM
            //    override DFlash2 on strong >=6-token suffix matches with >=6 draft tokens.
            let sam_hit = sam.as_ref().and_then(|sm| pick_sam(sm, sam_cooldown, df_active));

            // Draft source: 0 = SAM, 1 = DFlash2, 2 = MTP
            let (drafts, draft_src) = if let Some(d) = sam_hit {
                (d, 0u8)
            } else if df_active {
                let df = self.dflash2.as_ref().unwrap();
                let dc = s.dflash.as_ref().unwrap();
                let target_k = ((df_ema_acc + 1.8).ceil() as usize).clamp(2.min(max_df_k), max_df_k);
                let d_vec = df.draft_block(dc, m, x, target_k)?;
                (d_vec, 1u8)
            } else if allow_mtp_step {
                let mut d_vec = Vec::with_capacity(k_mtp);
                let (mut td, mut h, start_i) = if let Some((d0, h0)) = prefetched.take() {
                    debug_assert!(pending_mtp_toks.is_empty());
                    debug_assert_eq!(s.mtp.as_ref().unwrap().pos, p + 1);
                    d_vec.push(d0);
                    (d0, h0, 1)
                } else {
                    // Flush any deferred SAM/DFlash2 tokens + `x` in ONE batched MTP pass!
                    let (lg, h_mtp) = flush_pending_mtp(
                        s,
                        &mut pending_mtp_toks,
                        &mut pending_mtp_h,
                        Some((x, s.last_h.clone().unwrap())),
                        Logits::Last,
                    )?
                    .expect("extra_tok guarantees non-empty");
                    let d0_gpu = ops::indexing::argmax_axis(lg.as_ref().unwrap(), -1, false)?;
                    let rows = h_mtp.shape()[0];
                    let h0 = slice(&h_mtp, 0, rows - 1, rows)?;
                    eval_all(&[&d0_gpu, &h0])?;
                    let d0 = mx::to_vec_i32(&d0_gpu)?[0] as u32;
                    d_vec.push(d0);
                    (d0, h0, 1)
                };
                let mtp = s.mtp.as_mut().unwrap();
                for _ in start_i..k_mtp {
                    let (lg, h2) = m.mtp_forward(mtp, &[td], &h, Logits::Last)?;
                    let d = ops::indexing::argmax_axis(lg.as_ref().unwrap(), -1, false)?;
                    d.eval()?;
                    td = mx::to_vec_i32(&d)?[0] as u32;
                    d_vec.push(td);
                    h = h2;
                }
                (d_vec, 2u8)
            } else {
                // Fast 1-token trunk step (Sam-only miss OR pure-DFlash2 low-acceptance stop-loss).
                let old_h = s.last_h.clone().unwrap();
                let (out, _) = m.forward_full(&mut s.cache, &[x], None, dflash_cap, Logits::Last, false)?;
                let l = out.logits.unwrap();
                s.last_h = Some(out.h);
                if use_dflash {
                    if let (Some(df), Some(dc), Some(aux)) = (&self.dflash2, s.dflash.as_mut(), out.aux.as_ref()) {
                        df.append_context(dc, aux, p)?;
                    }
                }
                if use_mtp && s.mtp.is_some() {
                    pending_mtp_toks.push(x);
                    pending_mtp_h.push(old_h);
                }
                let next = if pure_greedy {
                    let tok_gpu = ops::indexing::argmax_axis(&l, -1, false)?;
                    self.eval_session(s, &[&tok_gpu])?;
                    mx::to_vec_i32(&tok_gpu)?[0] as u32
                } else {
                    self.eval_session(s, &[&l])?;
                    sampler.sample(&logits_row(&l, 0)?, seen)
                };
                if !emit(next, st, seen) {
                    if use_mtp && s.mtp.is_some() {
                        let _ = flush_pending_mtp(s, &mut pending_mtp_toks, &mut pending_mtp_h, None, Logits::None)?;
                        self.eval_session(s, &[])?;
                    }
                    return Ok(());
                }
                if let Some(sm) = sam.as_mut() {
                    sm.push_and_advance(next);
                }
                x = next;
                continue;
            };

            let k = drafts.len();
            st.drafted += k;
            match draft_src {
                0 => st.sam_drafted += k,
                1 => st.dflash_drafted += k,
                _ => st.mtp_drafted += k,
            }

            // 2. Single-pass batched trunk verification of `[x, drafts...]`.
            let old_h = s.last_h.clone().unwrap();
            let mut batch = Vec::with_capacity(k + 1);
            batch.push(x);
            batch.extend_from_slice(&drafts);
            let (out, ck) = m.forward_full(&mut s.cache, &batch, None, dflash_cap, Logits::All, true)?;
            let logits = out.logits.unwrap();

            let mut n_acc = 0;
            let mut next = 0;
            let mut done = false;
            if pure_greedy {
                let toks_gpu = ops::indexing::argmax_axis(&logits, -1, false)?;
                if let Some(aux) = out.aux.as_ref() {
                    eval_all(&[&toks_gpu, &out.h, aux])?;
                } else {
                    eval_all(&[&toks_gpu, &out.h])?;
                }
                let toks = mx::to_vec_i32(&toks_gpu)?;
                for i in 0..=k {
                    let t = toks[i] as u32;
                    if i < k && t == drafts[i] {
                        n_acc += 1;
                        if !emit(t, st, seen) {
                            done = true;
                            break;
                        }
                        continue;
                    }
                    next = t;
                    break;
                }
            } else {
                if let Some(aux) = out.aux.as_ref() {
                    eval_all(&[&logits, &out.h, aux])?;
                } else {
                    eval_all(&[&logits, &out.h])?;
                }
                let host = mx::to_vec_f32(&logits)?;
                for i in 0..=k {
                    let t = sampler.sample(&host[i * v..(i + 1) * v], seen);
                    if i < k && t == drafts[i] {
                        n_acc += 1;
                        if !emit(t, st, seen) {
                            done = true;
                            break;
                        }
                        continue;
                    }
                    next = t;
                    break;
                }
            }
            st.accepted += n_acc;
            match draft_src {
                0 => {
                    st.sam_accepted += n_acc;
                    sam_cooldown = if n_acc == 0 { 4 } else { 0 };
                }
                1 => {
                    st.dflash_accepted += n_acc;
                    df_steps += 1;
                    df_ema_acc = 0.72 * df_ema_acc + 0.28 * (n_acc as f32);
                    if df_steps >= 6 {
                        if df_ema_acc < 1.05 {
                            // Very low acceptance (high-entropy prose): exponential backoff to fast 1-token decode
                            df_paused_steps = df_backoff;
                            df_pause_plain = true;
                            df_backoff = (df_backoff * 2).min(96);
                        } else if use_mtp && df_ema_acc < 1.35 {
                            // Moderate low acceptance in Hybrid: switch to SAM + MTP for 24 steps
                            df_paused_steps = 24;
                            df_pause_plain = false;
                        } else if df_ema_acc >= 2.0 {
                            df_backoff = 24;
                        }
                    }
                    sam_cooldown = sam_cooldown.saturating_sub(1);
                }
                _ => {
                    st.mtp_accepted += n_acc;
                    sam_cooldown = sam_cooldown.saturating_sub(1);
                }
            }

            // Update SAM with every accepted draft token.
            if let Some(sm) = sam.as_mut() {
                for &t in &drafts[..n_acc] {
                    sm.push_and_advance(t);
                }
            }

            // 3. Exact cache rollback to accepted prefix (`1 + n_acc`).
            let n_keep = 1 + n_acc;
            s.cache.rollback(ck.unwrap(), n_keep)?;
            s.last_h = Some(slice(&out.h, 0, n_keep as i32 - 1, n_keep as i32)?);

            // Sync DFlash2 sliding-window context KV with the committed `n_keep` tokens!
            if use_dflash {
                if let (Some(df), Some(dc), Some(aux)) = (&self.dflash2, s.dflash.as_mut(), out.aux.as_ref()) {
                    let aux_keep = slice(aux, 0, 0, n_keep as i32)?;
                    df.append_context(dc, &aux_keep, p)?;
                }
            }

            // Track whether MTP cache already contains `x` at position `p`.
            let mtp_had_x = if draft_src != 2 {
                prefetched.take().is_some()
            } else {
                // MTP branch truncated back to `p + 1` (keeping `x` paired with trunk `old_h`).
                if let Some(mtp) = s.mtp.as_mut() {
                    mtp.truncate(p + 1, m.cfg.kpool);
                }
                true
            };

            let keep_going = !done && emit(next, st, seen);
            if keep_going {
                if let Some(sm) = sam.as_mut() {
                    sm.push_and_advance(next);
                }
            }

            // Queue newly committed trunk tokens for MTP catchup if MTP cache is active (skipped when DFlash2 drives).
            if use_mtp && s.mtp.is_some() {
                if !mtp_had_x {
                    pending_mtp_toks.push(x);
                    pending_mtp_h.push(old_h);
                }
                if n_acc > 0 {
                    pending_mtp_toks.extend_from_slice(&drafts[..n_acc]);
                    pending_mtp_h.push(slice(&out.h, 0, 0, n_acc as i32)?);
                }
            }

            if !keep_going {
                // Stopping: flush any deferred MTP catchup so `mtp.pos == s.cache.pos` for next turn.
                if use_mtp && s.mtp.is_some() {
                    let _ = flush_pending_mtp(s, &mut pending_mtp_toks, &mut pending_mtp_h, None, Logits::None)?;
                }
                self.eval_session(s, &[])?;
                return Ok(());
            }

            // 4. Peek whether the next step will hit DFlash2, SAM, plain stop-loss, or MTP:
            let next_df_active = use_dflash && df_paused_steps == 0;
            let next_plain = use_dflash && df_paused_steps > 0 && df_pause_plain;
            let next_is_sam = sam.as_ref().and_then(|sm| pick_sam(sm, sam_cooldown, next_df_active)).is_some();
            if next_df_active || next_plain {
                // Keep lazy graph fused into next step!
            } else if use_mtp && !next_is_sam {
                let h_for_next = s.last_h.clone().unwrap();
                let (lg, h_mtp) = flush_pending_mtp(
                    s,
                    &mut pending_mtp_toks,
                    &mut pending_mtp_h,
                    Some((next, h_for_next)),
                    Logits::Last,
                )?
                .expect("extra_tok guarantees non-empty");
                let d0_gpu = ops::indexing::argmax_axis(lg.as_ref().unwrap(), -1, false)?;
                let rows = h_mtp.shape()[0];
                let h0 = slice(&h_mtp, 0, rows - 1, rows)?;
                self.eval_session(s, &[&d0_gpu, &h0])?;
                let d0 = mx::to_vec_i32(&d0_gpu)?[0] as u32;
                prefetched = Some((d0, h0));
            } else {
                self.eval_session(s, &[])?;
            }
            x = next;
        }
    }
}
