use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand};

use qwen4::discover::ModelFiles;
use qwen4::engine::{Engine, EngineOpts, Flow, GenParams, SpecMode};
use qwen4::gui::GuiConfig;
use qwen4::model::Model;
use qwen4::model::cache::KvQuant;
use qwen4::model::dflash2::DFlash2;
use qwen4::sampler::SamplingParams;
use qwen4::tokenizer::{Effort, Message, StreamDecoder, Tok};
use qwen4::vision::VisionEncoder;

#[derive(Parser)]
#[command(name = "qwen4", version, about = "Qwen4-35B-A3B (GSQ-RCO IQ3_XXS GGUF) on Apple Silicon: Rust + MLX + Metal + CPUI")]
struct Cli {
    #[command(flatten)]
    common: Common,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Args, Clone)]
struct Common {
    /// Model directory (default: auto-discover next to the app, ./models, or ~/models)
    #[arg(long, env = "QWEN4_MODEL_DIR", global = true)]
    model_dir: Option<PathBuf>,
    /// Model GGUF (default: auto-detected in --model-dir)
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    /// N-gram table GGUF (default: ngram/*.gguf in --model-dir)
    #[arg(long, global = true)]
    ngram: Option<PathBuf>,
    /// tokenizer.json (default: tokenizer/tokenizer.json in --model-dir)
    #[arg(long, global = true)]
    tokenizer: Option<PathBuf>,
    /// Optional mmproj GGUF for pure-CPU vision encoding (default: auto-detected mmproj*.gguf, 0 GPU VRAM)
    #[arg(long, global = true)]
    mmproj: Option<PathBuf>,
    /// Disable automatic loading of CPU mmproj vision encoder
    #[arg(long, global = true, default_value_t = false)]
    no_vision: bool,
    /// Optional DFlash2 draft model directory (default: auto-detected dflash2/ in --model-dir)
    #[arg(long, global = true)]
    dflash2: Option<PathBuf>,
    /// Disable automatic loading of DFlash2 block-diffusion drafter
    #[arg(long, global = true, default_value_t = false)]
    no_dflash2: bool,
    /// KV cache quantization: q8 (default, ~48% less KV RAM & SSD) or f16
    #[arg(long, global = true, default_value = "q8")]
    kv_quant: String,
    /// Hard maximum context length guard (default: 32768, 0 = unlimited)
    #[arg(long, global = true, default_value_t = 32768)]
    max_ctx: usize,
    /// MTP draft tokens per step for speculative decoding (0 = off). 1 is never slower than off;
    /// 2-3 is faster on code and math
    #[arg(long, global = true, default_value_t = 1)]
    draft: usize,
    /// Speculative decoding mode: off, mtp, sam, dflash2, hybrid (default: hybrid = SamLookup + DFlash2/MTP)
    #[arg(long, global = true, default_value = "hybrid")]
    spec: String,
    /// Max draft tokens per SamLookup suffix-automaton hit (default: 8)
    #[arg(long, global = true, default_value_t = 8)]
    sam_draft: usize,
    /// Multi-session LRU prefix cache slots in Hot RAM for serve/GUI (1-4, default: 3)
    #[arg(long, global = true, default_value_t = 3)]
    cache_slots: usize,
    /// Cold NVMe SSD FlashKV cache budget in GB (0 = off, default: 4)
    #[arg(long, global = true, default_value_t = 4)]
    ssd_cache_gb: usize,
    /// Prefill chunk size
    #[arg(long, global = true, default_value_t = 512)]
    chunk: usize,
    /// Reasoning effort: xhigh, high, low, off
    #[arg(long, global = true, default_value = "high")]
    effort: String,
    #[arg(long, global = true)]
    temp: Option<f32>,
    #[arg(long, global = true)]
    top_p: Option<f32>,
    #[arg(long, global = true)]
    top_k: Option<usize>,
    #[arg(long, global = true)]
    seed: Option<u64>,
    /// Maximum new tokens per reply
    #[arg(long, global = true, default_value_t = 32768)]
    max_tokens: usize,
}

#[derive(Subcommand)]
enum Cmd {
    /// Launch native CPUI desktop app + auto-start 3-in-1 API server (default)
    #[command(alias = "gui")]
    App {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Interactive chat in the terminal
    Chat,
    /// One prompt, streamed to stdout
    Run {
        prompt: String,
        /// Treat the prompt as raw text (no chat template)
        #[arg(long)]
        raw: bool,
    },
    /// Headless 3-in-1 HTTP API server (OpenAI Chat, Anthropic Messages, OpenAI Responses)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Correctness checks against the loaded model (kernel, chunking, rollback, perplexity, MTP)
    Selftest {
        /// Only the Metal kernel checks (no model needed)
        #[arg(long)]
        kernels: bool,
    },
    /// Measure prefill and decode speed
    Bench {
        #[arg(long, default_value_t = 512)]
        prompt_len: usize,
        #[arg(long = "gen", default_value_t = 128)]
        n_gen: usize,
    },
}

impl Common {
    fn sampling(&self, effort: Effort) -> SamplingParams {
        let mut p = SamplingParams::default();
        if effort == Effort::Off {
            // the model card's non-thinking defaults
            p.temperature = 0.7;
            p.top_p = 0.8;
        }
        if let Some(t) = self.temp {
            p.temperature = t;
        }
        if let Some(t) = self.top_p {
            p.top_p = t;
        }
        if let Some(k) = self.top_k {
            p.top_k = k;
        }
        p.seed = self.seed;
        p
    }

    fn load_with_sig(&self) -> Result<(Engine, u64)> {
        let mf = ModelFiles::resolve(
            self.model_dir.as_deref(),
            self.model.as_deref(),
            self.ngram.as_deref(),
            self.tokenizer.as_deref(),
        )?;
        if mf.ngram.is_none() {
            eprintln!("warning: no n-gram table found; the PLE branch is skipped and quality drops");
        }
        let spec_mode = SpecMode::parse(&self.spec)?;
        let kv_quant = KvQuant::parse(&self.kv_quant)?;
        let tok = Tok::load(&mf.tokenizer)?;
        eprintln!("loading {}", mf.model.display());
        let dflash2 = if self.no_dflash2 || !spec_mode.uses_dflash2() {
            None
        } else {
            let df_path = self.dflash2.clone().or(mf.dflash2.clone());
            match df_path {
                Some(p) => match DFlash2::load(&p) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("warning: failed to load DFlash2 drafter {}: {e:#}", p.display());
                        None
                    }
                },
                None => None,
            }
        };
        let load_mtp = spec_mode.uses_mtp() && self.draft > 0;
        let model = Model::load(&mf.model, mf.ngram.as_deref(), load_mtp)?;
        let vision = if self.no_vision {
            None
        } else {
            let mm_path = self.mmproj.clone().or(mf.mmproj.clone());
            match mm_path {
                Some(p) => match VisionEncoder::load(&p) {
                    Ok(v) => Some(Arc::new(v)),
                    Err(e) => {
                        eprintln!("warning: failed to load CPU vision mmproj {}: {e:#}", p.display());
                        None
                    }
                },
                None => None,
            }
        };
        let sig = qwen4::kv_store::model_fingerprint(&mf.model, &model.cfg, mf.ngram.is_some());
        let _ = qwen4::mx::pin_weights();
        Ok((
            Engine {
                model,
                tok,
                tok_path: mf.tokenizer,
                opts: EngineOpts {
                    prefill_chunk: self.chunk,
                    draft: self.draft,
                    spec_mode,
                    sam_draft: self.sam_draft,
                    sam_min_match: 4,
                    kv_quant,
                    max_ctx: self.max_ctx,
                },
                vision,
                dflash2,
            },
            sig,
        ))
    }

    fn load(&self) -> Result<Engine> {
        Ok(self.load_with_sig()?.0)
    }
}

/// Inside `QOM.app`, MLX's Metal kernel library ships as `Contents/Resources/mlx.metallib`.
/// MLX otherwise falls back to the path baked in at build time (`~/.mlx/lib/<key>/` on the build
/// machine), which other Macs do not have, so point it at the bundled copy before Metal starts.
fn use_bundled_metallib() {
    let Some(macos) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) else {
        return;
    };
    let lib = macos.join("../Resources/mlx.metallib");
    if !macos.ends_with("Contents/MacOS") || !lib.is_file() {
        return;
    }
    let lib = lib.canonicalize().unwrap_or(lib);
    if let Err(e) = mlx_rs::metal::set_metallib_path(lib.to_string_lossy()) {
        eprintln!("warning: could not use bundled {}: {e}", lib.display());
    }
}

fn main() -> Result<()> {
    use_bundled_metallib();
    let cli = Cli::parse();
    let c = &cli.common;
    let effort = Effort::parse(&c.effort)?;
    let spec_mode = SpecMode::parse(&c.spec)?;
    let kv_quant = KvQuant::parse(&c.kv_quant)?;
    match cli.cmd.unwrap_or(Cmd::App { host: "127.0.0.1".into(), port: 8080 }) {
        Cmd::App { host, port } => qwen4::gui::run(GuiConfig {
            initial_model_dir: c.model_dir.clone(),
            host,
            port,
            draft: c.draft,
            spec_mode,
            sam_draft: c.sam_draft,
            cache_slots: c.cache_slots.clamp(1, 4),
            ssd_cache_gb: c.ssd_cache_gb,
            kv_quant,
            max_ctx: c.max_ctx,
            chunk: c.chunk,
            effort,
            max_tokens: c.max_tokens,
        }),
        Cmd::Chat => chat(c, effort),
        Cmd::Run { prompt, raw } => run(c, effort, &prompt, raw),
        Cmd::Serve { host, port } => {
            let (engine, sig) = c.load_with_sig()?;
            qwen4::server::serve(
                engine,
                &host,
                port,
                c.sampling(effort),
                effort,
                c.max_tokens,
                c.cache_slots.clamp(1, 4),
                c.ssd_cache_gb,
                sig,
            )
        }
        Cmd::Bench { prompt_len, n_gen } => bench(c, prompt_len, n_gen),
        Cmd::Selftest { kernels: true } => {
            qwen4::selftest::check_fused()?;
            qwen4::selftest::check_gdn()
        }
        Cmd::Selftest { kernels: false } => {
            let mut c = c.clone();
            c.draft = c.draft.max(2);
            let engine = c.load()?;
            qwen4::selftest::run(&engine)
        }
    }
}

/// Streams a reply, dimming the reasoning. Returns (reasoning, content, generated ids).
fn stream_reply(engine: &Engine, session: &mut qwen4::engine::Session, prompt: &[u32], params: &GenParams, thinking: bool) -> Result<(String, String, qwen4::engine::GenStats)> {
    let tok = &engine.tok;
    let mut dec = StreamDecoder::new();
    let mut in_think = thinking;
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut out = std::io::stdout();
    if in_think {
        print!("\x1b[2m");
    }
    let stats = engine.generate(session, prompt, params, |id| {
        if id == tok.think_close && in_think {
            in_think = false;
            print!("\x1b[0m\n");
            return Flow::Continue;
        }
        let s = dec.push(tok, id);
        if in_think {
            reasoning.push_str(&s);
            print!("{s}");
        } else {
            let s = if content.is_empty() { s.trim_start().to_string() } else { s };
            content.push_str(&s);
            print!("{s}");
        }
        let _ = out.flush();
        Flow::Continue
    })?;
    if in_think {
        print!("\x1b[0m");
    }
    println!();
    Ok((reasoning, content, stats))
}

fn print_stats(st: &qwen4::engine::GenStats) {
    let mut line = format!(
        "[{} prompt tok ({} cached), prefill {:.0} tok/s | {} tok, decode {:.1} tok/s ({:.2} tok/step)",
        st.prompt_tokens,
        st.cached_tokens,
        st.prefill_tps(),
        st.gen_tokens,
        st.decode_tps(),
        st.tokens_per_step()
    );
    if st.sam_drafted > 0 {
        line += &format!(" | SAM {}/{}", st.sam_accepted, st.sam_drafted);
    }
    if st.dflash_drafted > 0 {
        line += &format!(
            " | DFlash2 {}/{} ({:.0}%)",
            st.dflash_accepted,
            st.dflash_drafted,
            100.0 * st.dflash_accepted as f64 / st.dflash_drafted as f64
        );
    }
    if st.mtp_drafted > 0 {
        line += &format!(
            " | MTP {}/{} ({:.0}%)",
            st.mtp_accepted,
            st.mtp_drafted,
            100.0 * st.mtp_accepted as f64 / st.mtp_drafted as f64
        );
    }
    eprintln!("\x1b[2m{line}]\x1b[0m");
}

fn chat(c: &Common, effort: Effort) -> Result<()> {
    let engine = c.load()?;
    let params = GenParams {
        max_tokens: c.max_tokens,
        sampling: c.sampling(effort),
        json_grammar: None,
        images: Vec::new(),
    };
    let mut session = engine.new_session()?;
    let mut history: Vec<Message> = Vec::new();
    let mut effort = effort;
    eprintln!("ready. /clear resets the conversation, /effort <xhigh|high|low|off> sets the reasoning effort, /exit quits.");
    let stdin = std::io::stdin();
    loop {
        print!("\n\x1b[1m> \x1b[0m");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() {
            continue;
        }
        match line.trim() {
            "/exit" | "/quit" => break,
            "/clear" => {
                history.clear();
                session = engine.new_session()?;
                eprintln!("(cleared)");
                continue;
            }
            l if l.starts_with("/effort") => {
                match Effort::parse(l.trim_start_matches("/effort").trim()) {
                    Ok(e) => {
                        effort = e;
                        eprintln!("(reasoning effort: {})", e.as_str());
                    }
                    Err(e) => eprintln!("{e}"),
                }
                continue;
            }
            _ => {}
        }
        history.push(Message::new("user", line));
        let prompt = engine.tok.encode_chat(&history, effort)?;
        let (reasoning, content, st) = stream_reply(&engine, &mut session, &prompt, &params, effort != Effort::Off)?;
        print_stats(&st);
        history.push(Message {
            role: "assistant".into(),
            content,
            reasoning_content: Some(reasoning),
            tool_calls: Vec::new(),
            tool_call_id: None,
            image_tokens: Vec::new(),
        });
    }
    Ok(())
}

fn run(c: &Common, effort: Effort, prompt: &str, raw: bool) -> Result<()> {
    let engine = c.load()?;
    let params = GenParams {
        max_tokens: c.max_tokens,
        sampling: c.sampling(effort),
        json_grammar: None,
        images: Vec::new(),
    };
    let mut session = engine.new_session()?;
    let (ids, thinking) = if raw {
        (engine.tok.encode_text(prompt)?, false)
    } else {
        (engine.tok.encode_chat(&[Message::new("user", prompt)], effort)?, effort != Effort::Off)
    };
    let (_, _, st) = stream_reply(&engine, &mut session, &ids, &params, thinking)?;
    print_stats(&st);
    Ok(())
}

fn bench(c: &Common, prompt_len: usize, n_gen: usize) -> Result<()> {
    let engine = c.load()?;
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(prompt_len / 8 + 8);
    let mut ids = engine.tok.encode_text(&text)?;
    ids.truncate(prompt_len);
    if ids.len() < prompt_len {
        bail!("prompt too short");
    }
    // warm-up compiles every kernel
    {
        let mut s = engine.new_session()?;
        let p = GenParams {
            max_tokens: 4,
            sampling: SamplingParams { temperature: 0.0, ..Default::default() },
            json_grammar: None,
            images: Vec::new(),
        };
        engine.generate(&mut s, &ids[..64.min(ids.len())], &p, |_| Flow::Continue)?;
    }
    let mut s = engine.new_session()?;
    let p = GenParams {
        max_tokens: n_gen,
        sampling: SamplingParams { temperature: 0.0, ..Default::default() },
        json_grammar: None,
        images: Vec::new(),
    };
    let t = Instant::now();
    let st = engine.generate(&mut s, &ids, &p, |_| Flow::Continue)?;
    eprintln!("total {:.2}s", t.elapsed().as_secs_f64());
    println!(
        "prefill: {} tokens in {:.2}s = {:.1} tok/s\ndecode:  {} tokens in {:.2}s = {:.1} tok/s{}",
        st.prompt_tokens,
        st.prefill_s,
        st.prefill_tps(),
        st.gen_tokens,
        st.decode_s,
        st.decode_tps(),
        if st.drafted > 0 {
            format!(
                " ({:.2} tok/step, accepted {}/{}; SAM {}/{}, DFlash2 {}/{}, MTP {}/{})",
                st.tokens_per_step(),
                st.accepted,
                st.drafted,
                st.sam_accepted,
                st.sam_drafted,
                st.dflash_accepted,
                st.dflash_drafted,
                st.mtp_accepted,
                st.mtp_drafted,
            )
        } else {
            String::new()
        }
    );
    Ok(())
}
