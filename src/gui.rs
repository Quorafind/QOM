//! Native CPU-rendered desktop interface using `cpui` (zero GPU memory / compute overhead).
//!
//! Open the app, pick any local Qwen4 model folder or `.gguf` file (or drag & drop),
//! and immediately serve OpenAI Chat, Anthropic Messages, and OpenAI Responses APIs.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::Result;
use cpui::{
    App, Appearance, Color, FileDialog, IconName, Options, Style, Theme, Tone, Ui, Waker,
};
use tokio::sync::mpsc;

use crate::discover::{self, AppPrefs, ModelFiles};
use crate::engine::{CacheTier, Engine, EngineOpts, SpecMode};
use crate::kv_store::{self, FlashKvStore};
use crate::model::Model;
use crate::model::cache::KvQuant;
use crate::model::dflash2::DFlash2;
use crate::mx;
use crate::sampler::SamplingParams;
use crate::server::{MODEL_ID, Piece, RunningServer, ServerPhase, SharedTelemetry, Telemetry};
use crate::tokenizer::{Effort, Message, Tok};
use crate::vision::VisionEncoder;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Overview,
    Playground,
    Logs,
    Settings,
}

#[derive(Clone, Debug)]
pub struct GuiConfig {
    pub initial_model_dir: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub draft: usize,
    pub spec_mode: SpecMode,
    pub sam_draft: usize,
    pub cache_slots: usize,
    pub ssd_cache_gb: usize,
    pub kv_quant: KvQuant,
    pub max_ctx: usize,
    pub chunk: usize,
    pub effort: Effort,
    pub max_tokens: usize,
}

struct ChatEntry {
    role: &'static str,
    reasoning: String,
    content: String,
    stats_line: Option<String>,
}

enum LoaderMsg {
    Ready(RunningServer),
    Failed(String),
}

struct QwenApp {
    page: Page,
    telemetry: SharedTelemetry,
    server: Option<RunningServer>,
    loader_rx: Option<std_mpsc::Receiver<LoaderMsg>>,
    prefs: AppPrefs,
    known_models: Vec<ModelFiles>,
    selected_model: Option<ModelFiles>,

    // Settings inputs
    host_input: String,
    port_input: String,
    draft: usize,
    spec_mode: SpecMode,
    sam_draft: usize,
    cache_slots: usize,
    ssd_cache_gb: usize,
    kv_quant: KvQuant,
    max_ctx: usize,
    chunk: usize,
    effort: Effort,
    max_tokens: usize,

    // Playground state
    chat_history: Vec<ChatEntry>,
    chat_input: String,
    chat_effort: Effort,
    chat_rx: Option<mpsc::UnboundedReceiver<Piece>>,
    chat_generating: bool,

    // UI feedback
    toast_msg: Option<(String, Instant)>,
    waker_installed: bool,
    waker_slot: Arc<Mutex<Option<Waker>>>,
    auto_started: bool,
}

impl QwenApp {
    fn new(cfg: GuiConfig) -> Self {
        let prefs = AppPrefs::load();
        let mut known_models = discover::known_models(&prefs);

        // Only auto-select & auto-start on launch when the user explicitly passed `--model-dir` on CLI;
        // otherwise open cleanly and let the user pick a model directly.
        let selected_model = cfg.initial_model_dir.as_ref().and_then(|dir| {
            ModelFiles::from_path(dir).map(|mf| {
                if !known_models.iter().any(|d| d.model == mf.model) {
                    known_models.insert(0, mf.clone());
                }
                mf
            })
        });

        let host = prefs.host.clone().unwrap_or(cfg.host);
        let port = prefs.port.unwrap_or(cfg.port);
        let draft = prefs.draft.unwrap_or(cfg.draft);
        let spec_mode = prefs
            .spec_mode
            .as_deref()
            .and_then(|s| SpecMode::parse(s).ok())
            .unwrap_or(cfg.spec_mode);
        let sam_draft = prefs.sam_draft.unwrap_or(cfg.sam_draft).clamp(4, 16);
        let cache_slots = prefs.cache_slots.unwrap_or(cfg.cache_slots).clamp(1, 4);
        let ssd_cache_gb = prefs.ssd_cache_gb.unwrap_or(cfg.ssd_cache_gb);
        let kv_quant = prefs
            .kv_quant
            .as_deref()
            .and_then(|s| KvQuant::parse(s).ok())
            .unwrap_or(cfg.kv_quant);
        let max_ctx = prefs.max_ctx.unwrap_or(cfg.max_ctx);
        let (init_ssd_entries, init_ssd_bytes) = kv_store::inspect_default_disk_cache();
        let effort = prefs
            .effort
            .as_deref()
            .and_then(|s| Effort::parse(s).ok())
            .unwrap_or(cfg.effort);

        let mut init_tele = Telemetry::default();
        init_tele.host = host.clone();
        init_tele.port = port;
        init_tele.draft = draft;
        init_tele.spec_mode = spec_mode;
        init_tele.sam_draft = sam_draft;
        init_tele.cache_slots = cache_slots;
        init_tele.ssd_cache_gb = ssd_cache_gb;
        init_tele.kv_quant = kv_quant;
        init_tele.max_ctx = max_ctx;
        init_tele.ssd_entries = init_ssd_entries;
        init_tele.ssd_used_bytes = init_ssd_bytes;
        init_tele.effort = effort;
        init_tele.phase = if selected_model.is_some() { ServerPhase::Stopped } else { ServerPhase::NoModel };
        if let Some(mf) = &selected_model {
            init_tele.model_name = mf.display_name.clone();
            init_tele.model_dir = mf.dir.display().to_string();
            init_tele.has_ngram = mf.ngram.is_some();
            init_tele.has_vision = mf.mmproj.is_some();
            init_tele.has_dflash2 = mf.dflash2.is_some();
            init_tele.model_gb = mf.model_bytes as f64 / 1e9;
        }

        Self {
            page: Page::Overview,
            telemetry: SharedTelemetry::new(init_tele),
            server: None,
            loader_rx: None,
            prefs,
            known_models,
            selected_model,
            host_input: host,
            port_input: port.to_string(),
            draft,
            spec_mode,
            sam_draft,
            cache_slots,
            ssd_cache_gb,
            kv_quant,
            max_ctx,
            chunk: cfg.chunk,
            effort,
            max_tokens: cfg.max_tokens,
            chat_history: Vec::new(),
            chat_input: String::new(),
            chat_effort: effort,
            chat_rx: None,
            chat_generating: false,
            toast_msg: None,
            waker_installed: false,
            waker_slot: Arc::new(Mutex::new(None)),
            auto_started: false,
        }
    }

    fn save_prefs(&mut self) {
        self.prefs.host = Some(self.host_input.trim().to_string());
        if let Ok(p) = self.port_input.trim().parse::<u16>() {
            if p > 0 {
                self.prefs.port = Some(p);
            }
        }
        self.prefs.draft = Some(self.draft);
        self.prefs.spec_mode = Some(self.spec_mode.as_str().to_string());
        self.prefs.sam_draft = Some(self.sam_draft);
        self.prefs.cache_slots = Some(self.cache_slots);
        self.prefs.ssd_cache_gb = Some(self.ssd_cache_gb);
        self.prefs.kv_quant = Some(self.kv_quant.as_str().to_string());
        self.prefs.max_ctx = Some(self.max_ctx);
        self.prefs.effort = Some(self.effort.as_str().to_string());
        self.prefs.save();
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), Instant::now()));
    }

    fn base_url(&self, snap: &Telemetry) -> String {
        let h = if snap.host == "0.0.0.0" { "127.0.0.1" } else { snap.host.as_str() };
        format!("http://{h}:{}", snap.port)
    }

    fn refresh_models(&mut self) {
        self.known_models = discover::known_models(&self.prefs);
    }

    fn stop_server(&mut self) {
        if let Some(srv) = self.server.take() {
            srv.stop();
        }
        self.loader_rx = None;
        self.chat_rx = None;
        self.chat_generating = false;
        self.telemetry.update(|s| {
            s.phase = if self.selected_model.is_some() { ServerPhase::Stopped } else { ServerPhase::NoModel };
            s.active_endpoint = None;
        });
    }

    fn start_server(&mut self) {
        let Some(mf) = self.selected_model.clone() else {
            self.show_toast("请先选择模型目录或 .gguf 文件");
            self.telemetry.update(|s| s.phase = ServerPhase::NoModel);
            return;
        };
        let port: u16 = match self.port_input.trim().parse() {
            Ok(p) if p > 0 => p,
            _ => {
                self.show_toast("端口号无效（请输入 1-65535）");
                return;
            }
        };
        let host = if self.host_input.trim().is_empty() {
            "127.0.0.1".to_string()
        } else {
            self.host_input.trim().to_string()
        };

        self.save_prefs();
        self.stop_server();

        let draft = self.draft;
        let spec_mode = self.spec_mode;
        let sam_draft = self.sam_draft;
        let cache_slots = self.cache_slots;
        let ssd_cache_gb = self.ssd_cache_gb;
        let kv_quant = self.kv_quant;
        let max_ctx = self.max_ctx;
        let chunk = self.chunk;
        let effort = self.effort;
        let max_tokens = self.max_tokens;
        let tele = self.telemetry.clone();
        let waker_slot = self.waker_slot.clone();

        tele.update(|s| {
            s.phase = ServerPhase::Loading(format!("正在加载 {} ...", mf.display_name));
            s.model_name = mf.display_name.clone();
            s.model_dir = mf.dir.display().to_string();
            s.has_ngram = mf.ngram.is_some();
            s.has_vision = mf.mmproj.is_some();
            s.has_dflash2 = mf.dflash2.is_some();
            s.model_gb = mf.model_bytes as f64 / 1e9;
            s.host = host.clone();
            s.port = port;
            s.draft = draft;
            s.spec_mode = spec_mode;
            s.sam_draft = sam_draft;
            s.cache_slots = cache_slots;
            s.ssd_cache_gb = ssd_cache_gb;
            s.kv_quant = kv_quant;
            s.max_ctx = max_ctx;
            s.active_cache_slots = 0;
            s.effort = effort;
        });

        let (tx, rx) = std_mpsc::channel::<LoaderMsg>();
        self.loader_rx = Some(rx);

        std::thread::Builder::new()
            .name("mlx-engine".into())
            .spawn(move || {
                let res = (|| -> Result<(Engine, RunningServer, crate::server::EngineJobs, f64, FlashKvStore, u64, bool, bool)> {
                    let tok = Tok::load(&mf.tokenizer)?;
                    let dflash2 = if spec_mode.uses_dflash2() {
                        match mf.dflash2.as_deref() {
                            Some(p) => match DFlash2::load(p) {
                                Ok(d) => Some(d),
                                Err(e) => {
                                    eprintln!("warning: failed to load DFlash2 drafter {}: {e:#}", p.display());
                                    None
                                }
                            },
                            None => None,
                        }
                    } else {
                        None
                    };
                    let load_mtp = spec_mode.uses_mtp() && draft > 0 && dflash2.is_none();
                    let model = Model::load(&mf.model, mf.ngram.as_deref(), load_mtp)?;
                    let vision = match mf.mmproj.as_deref() {
                        Some(p) => match VisionEncoder::load(p) {
                            Ok(v) => Some(Arc::new(v)),
                            Err(e) => {
                                eprintln!("warning: failed to load CPU vision mmproj {}: {e:#}", p.display());
                                None
                            }
                        },
                        None => None,
                    };
                    let has_vision = vision.is_some();
                    let has_dflash2 = dflash2.is_some();
                    let model_sig = kv_store::model_fingerprint(&mf.model, &model.cfg, mf.ngram.is_some());
                    let kv_store = FlashKvStore::open(
                        kv_store::default_cache_dir(),
                        model_sig,
                        (ssd_cache_gb as u64) * (1024 * 1024 * 1024),
                    );
                    let wired_gb = mx::pin_weights().unwrap_or(0.0);
                    let engine = Engine {
                        model,
                        tok,
                        tok_path: mf.tokenizer.clone(),
                        opts: EngineOpts {
                            prefill_chunk: chunk,
                            draft,
                            spec_mode,
                            sam_draft,
                            sam_min_match: 4,
                            kv_quant,
                            max_ctx,
                        },
                        vision: vision.clone(),
                        dflash2,
                    };
                    let mut sampling = SamplingParams::default();
                    if effort == Effort::Off {
                        sampling.temperature = 0.7;
                        sampling.top_p = 0.8;
                    }
                    let (srv, jrx) = crate::server::start_http_server(
                        &mf.tokenizer,
                        vision,
                        &host,
                        port,
                        sampling,
                        effort,
                        max_tokens,
                        tele.clone(),
                        kv_store.clone(),
                    )?;
                    Ok((engine, srv, jrx, wired_gb, kv_store, model_sig, has_vision, has_dflash2))
                })();
                match res {
                    Ok((engine, srv, jrx, wired_gb, kv_store, model_sig, has_vision, has_dflash2)) => {
                        let ks = kv_store.stats();
                        tele.update(|s| {
                            s.wired_gb = wired_gb;
                            s.has_vision = has_vision;
                            s.has_dflash2 = has_dflash2;
                            s.ssd_entries = ks.entries;
                            s.ssd_used_bytes = ks.total_bytes;
                        });
                        let _ = tx.send(LoaderMsg::Ready(srv));
                        if let Some(w) = waker_slot.lock().unwrap().as_ref() {
                            w.wake();
                        }
                        crate::server::run_engine_on_current_thread(
                            engine,
                            jrx,
                            tele,
                            cache_slots,
                            kv_store,
                            model_sig,
                        );
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        tele.update(|s| s.phase = ServerPhase::Error(msg.clone()));
                        let _ = tx.send(LoaderMsg::Failed(msg));
                        if let Some(w) = waker_slot.lock().unwrap().as_ref() {
                            w.wake();
                        }
                    }
                }
            })
            .ok();
    }

    fn poll_background(&mut self) {
        if let Some(rx) = &self.loader_rx {
            if let Ok(msg) = rx.try_recv() {
                self.loader_rx = None;
                match msg {
                    LoaderMsg::Ready(srv) => {
                        self.server = Some(srv);
                        self.show_toast("模型已就绪，三合一 API 服务已启动");
                    }
                    LoaderMsg::Failed(e) => {
                        self.show_toast(format!("启动失败: {e}"));
                    }
                }
            }
        }

        if let Some(rx) = &mut self.chat_rx {
            let mut finished = false;
            while let Ok(piece) = rx.try_recv() {
                if let Some(last) = self.chat_history.last_mut().filter(|m| m.role == "assistant") {
                    match piece {
                        Piece::Reasoning(s) => last.reasoning.push_str(&s),
                        Piece::Content(s) => {
                            if last.content.is_empty() {
                                last.content.push_str(s.trim_start());
                            } else {
                                last.content.push_str(&s);
                            }
                        }
                        Piece::ToolCall(tc) => {
                            last.content.push_str(&format!("\n[tool_call: {}({})]", tc.name, tc.arguments));
                        }
                        Piece::Done(st) => {
                            let mut extra = String::new();
                            if st.sam_drafted > 0 {
                                extra.push_str(&format!(" · SAM {}/{}", st.sam_accepted, st.sam_drafted));
                            }
                            if st.mtp_drafted > 0 {
                                extra.push_str(&format!(
                                    " · MTP {:.0}%",
                                    100.0 * st.mtp_accepted as f64 / st.mtp_drafted as f64
                                ));
                            }
                            last.stats_line = Some(format!(
                                "Prefill {:.0} tok/s · Decode {:.1} tok/s ({:.2} tok/step) · {} tok{}",
                                st.prefill_tps(),
                                st.decode_tps(),
                                st.tokens_per_step(),
                                st.gen_tokens,
                                extra
                            ));
                            finished = true;
                        }
                        Piece::Error(e) => {
                            last.content.push_str(&format!("\n[Error: {e}]"));
                            finished = true;
                        }
                    }
                }
            }
            if finished {
                self.chat_rx = None;
                self.chat_generating = false;
            }
        }
    }

    fn send_chat(&mut self) {
        let prompt = self.chat_input.trim().to_string();
        if prompt.is_empty() || self.chat_generating {
            return;
        }
        let Some(srv) = &self.server else {
            self.show_toast("请先启动推理服务");
            return;
        };
        self.chat_input.clear();
        self.chat_history.push(ChatEntry {
            role: "user",
            reasoning: String::new(),
            content: prompt,
            stats_line: None,
        });
        let msgs: Vec<Message> = self
            .chat_history
            .iter()
            .map(|e| Message {
                role: e.role.into(),
                content: e.content.clone(),
                reasoning_content: if e.reasoning.is_empty() { None } else { Some(e.reasoning.clone()) },
                tool_calls: Vec::new(),
                tool_call_id: None,
                image_tokens: Vec::new(),
            })
            .collect();
        match srv.submit_local_chat(&msgs, self.chat_effort, Some(4096)) {
            Ok(rx) => {
                self.chat_history.push(ChatEntry {
                    role: "assistant",
                    reasoning: String::new(),
                    content: String::new(),
                    stats_line: None,
                });
                self.chat_rx = Some(rx);
                self.chat_generating = true;
            }
            Err(e) => self.show_toast(format!("发送失败: {e}")),
        }
    }

    fn select_path(&mut self, path: PathBuf, auto_start: bool) {
        if let Some(mf) = ModelFiles::from_path(&path) {
            self.prefs.remember_model(&mf.model);
            self.known_models.retain(|d| d.model != mf.model);
            self.known_models.insert(0, mf.clone());
            self.selected_model = Some(mf.clone());
            self.show_toast(format!("已选择模型: {}", mf.display_name));
            if auto_start {
                self.start_server();
            }
        } else {
            self.show_toast(format!("未检测到完整的 .gguf + tokenizer.json: {}", path.display()));
        }
    }
}

impl App for QwenApp {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        if !self.waker_installed {
            let w = ui.waker();
            *self.waker_slot.lock().unwrap() = Some(w.clone());
            let w2 = w.clone();
            self.telemetry.set_waker(Arc::new(move || w2.wake()));
            self.waker_installed = true;
        }
        if !self.auto_started {
            self.auto_started = true;
            if self.selected_model.is_some() {
                self.start_server();
            }
        }

        // Handle drag-and-drop model folders / GGUF files
        let dropped: Vec<PathBuf> = ui.dropped_files().to_vec();
        if let Some(first) = dropped.into_iter().next() {
            self.select_path(first, true);
        }

        // Handle native folder / .gguf file chooser results
        if let Some(paths) = ui.file_dialog_result("pick_model_dir").map(|p| p.to_vec()) {
            if let Some(first) = paths.into_iter().next() {
                self.select_path(first, true);
            }
        }
        if let Some(paths) = ui.file_dialog_result("pick_model_file").map(|p| p.to_vec()) {
            if let Some(first) = paths.into_iter().next() {
                self.select_path(first, true);
            }
        }

        self.poll_background();
        if self.chat_generating || matches!(self.telemetry.snapshot().phase, ServerPhase::Loading(_)) {
            ui.request_repaint_after(Duration::from_millis(50));
        }

        let snap = self.telemetry.snapshot();
        let theme = ui.theme();
        let hovering_files = ui.files_hovering();
        let bar = ui.title_bar_insets();
        let title_h = bar.height.max(28.0);

        ui.container(Style::row().w_fill().h_fill().bg(theme.background)).children(|ui| {
            // Left Sidebar (extends seamlessly behind macOS traffic lights)
            ui.container(
                Style::column()
                    .w(224)
                    .h_fill()
                    .bg(theme.surface)
                    .px(16)
                    .pb(16)
                    .gap(8),
            )
            .children(|ui| {
                // Draggable traffic-light safe area
                ui.row().w_fill().h(title_h).drag_window().children(|_| {});

                // Minimal brand header: QOM / Qwen 4 on MAC
                ui.column().w_fill().gap(2).pt(4).pb(8).drag_window().children(|ui| {
                    ui.row().items_center().gap(8).children(|ui| {
                        ui.heading("QOM");
                    });
                    ui.text("Qwen 4 on MAC").text_sm().text_color(theme.muted_foreground);
                });

                // Status pill
                ui.row().pb(8).children(|ui| match &snap.phase {
                    ServerPhase::Running => {
                        ui.badge(format!("运行中 · :{}", snap.port)).tone(Tone::Success);
                    }
                    ServerPhase::Loading(_) => {
                        ui.row().gap(6).items_center().children(|ui| {
                            ui.spinner();
                            ui.badge("加载模型中…").tone(Tone::Warning);
                        });
                    }
                    ServerPhase::NoModel => {
                        ui.badge("请选择模型").tone(Tone::Neutral);
                    }
                    ServerPhase::Stopped => {
                        ui.badge("已停止").tone(Tone::Neutral);
                    }
                    ServerPhase::Error(_) => {
                        ui.badge("启动异常").tone(Tone::Danger);
                    }
                });

                ui.separator();

                ui.sidebar_label("导航");
                ui.sidebar_item(&mut self.page, Page::Overview, "服务与 API").icon(IconName::Server);
                ui.sidebar_item(&mut self.page, Page::Playground, "对话测试").icon(IconName::MessageSquare);
                let log_count = snap.logs.len();
                if log_count > 0 {
                    ui.sidebar_item(&mut self.page, Page::Logs, "请求日志")
                        .icon(IconName::Terminal)
                        .badge(log_count.to_string());
                } else {
                    ui.sidebar_item(&mut self.page, Page::Logs, "请求日志").icon(IconName::Terminal);
                }
                ui.sidebar_item(&mut self.page, Page::Settings, "模型与配置").icon(IconName::Settings);

                ui.spacer();
                ui.separator();

                // Quick footer metrics
                ui.column().gap(4).pt(6).children(|ui| {
                    ui.row().items_center().children(|ui| {
                        ui.text("CPU UI 渲染").text_sm().text_color(theme.muted_foreground);
                        ui.spacer();
                        ui.text("0 GPU 占用").text_sm().text_color(theme.success);
                    });
                    if snap.wired_gb > 0.0 {
                        ui.row().items_center().children(|ui| {
                            ui.text("已锁定内存").text_sm().text_color(theme.muted_foreground);
                            ui.spacer();
                            ui.text(format!("{:.1} GB", snap.wired_gb)).text_sm();
                        });
                    }
                });
            });

            ui.vertical_separator();

            // Main content area with seamless top drag strip
            ui.container(Style::column().fill()).children(|ui| {
                ui.row().w_fill().h(title_h.max(20.0)).drag_window().children(|_| {});
                ui.container(Style::column().fill().px(24).pb(24).gap(16)).children(|ui| {
                    if hovering_files {
                        ui.alert("松开鼠标即可加载拖入的模型目录或 .gguf 文件")
                            .tone(Tone::Accent);
                    }
                    match self.page {
                        Page::Overview => self.render_overview(ui, &snap, theme),
                        Page::Playground => self.render_playground(ui, &snap, theme),
                        Page::Logs => self.render_logs(ui, &snap, theme),
                        Page::Settings => self.render_settings(ui, &snap, theme),
                    }
                });
            });
        });

        // Ephemeral toast banner (auto-dismiss after 2.6s)
        if let Some((msg, t0)) = &self.toast_msg {
            if t0.elapsed() < Duration::from_millis(2600) {
                ui.toast(msg.as_str()).icon(IconName::Check);
                ui.request_repaint_after(Duration::from_millis(200));
            } else {
                self.toast_msg = None;
            }
        }
    }
}

impl QwenApp {
    fn render_overview(&mut self, ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
        let base = self.base_url(snap);

        // Header bar
        ui.row().w_fill().items_center().gap(12).children(|ui| {
            ui.column().gap(2).children(|ui| {
                ui.heading("本地推理网关（三合一 API）");
                ui.text(format!("打开后选择本地模型即可启动 · 默认模型 ID: {}", snap.model_id))
                    .text_sm()
                    .text_color(theme.muted_foreground);
            });
            ui.spacer();
            match &snap.phase {
                ServerPhase::Running => {
                    if ui.button("切换模型…").outline().icon(IconName::FolderOpen).clicked() {
                        ui.show_file_dialog(
                            "pick_model_dir",
                            FileDialog::open_folder().title("选择 Qwen4 模型目录"),
                        );
                    }
                    if ui.button("停止服务").outline().clicked() {
                        self.stop_server();
                        self.show_toast("服务已停止");
                    }
                    if ui.button("重载").outline().icon(IconName::Refresh).clicked() {
                        self.start_server();
                    }
                }
                ServerPhase::Loading(_) => {
                    ui.button("正在加载…").primary().disabled(true);
                }
                ServerPhase::NoModel => {
                    if ui.button("选择模型目录…").primary().icon(IconName::FolderOpen).clicked() {
                        ui.show_file_dialog(
                            "pick_model_dir",
                            FileDialog::open_folder().title("选择 Qwen4 模型目录"),
                        );
                    }
                }
                _ => {
                    if ui.button("切换模型…").outline().icon(IconName::FolderOpen).clicked() {
                        ui.show_file_dialog(
                            "pick_model_dir",
                            FileDialog::open_folder().title("选择 Qwen4 模型目录"),
                        );
                    }
                    if ui.button("启动服务").primary().icon(IconName::Play).clicked() {
                        self.start_server();
                    }
                }
            }
        });

        // Model picker / loading / error banner
        match &snap.phase {
            ServerPhase::NoModel => {
                ui.card().w_fill().p(16).gap(12).children(|ui| {
                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text("选择要加载的 Qwen4 模型").font_semibold();
                        ui.text("选择包含 .gguf 与 tokenizer/tokenizer.json 的文件夹，或直接选择 .gguf 文件 / 拖入此窗口。")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                    });
                    ui.row().gap(8).children(|ui| {
                        if ui.button("选择模型目录…").primary().icon(IconName::FolderOpen).clicked() {
                            ui.show_file_dialog(
                                "pick_model_dir",
                                FileDialog::open_folder().title("选择 Qwen4 模型目录"),
                            );
                        }
                        if ui.button("选择 .gguf 文件…").outline().icon(IconName::File).clicked() {
                            ui.show_file_dialog(
                                "pick_model_file",
                                FileDialog::open_file()
                                    .title("选择 Qwen4 .gguf 模型文件")
                                    .filter("GGUF 模型", &["gguf"]),
                            );
                        }
                    });
                    if !self.known_models.is_empty() {
                        ui.separator();
                        ui.text("最近使用 / 本机模型（点击直接加载）")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                        let list: Vec<ModelFiles> = self.known_models.iter().take(4).cloned().collect();
                        for (i, mf) in list.iter().enumerate() {
                            ui.key(i, |ui| {
                                ui.container(
                                    Style::row()
                                        .w_fill()
                                        .p(10)
                                        .gap(10)
                                        .items_center()
                                        .bg(theme.background)
                                        .border(1.0, theme.border)
                                        .rounded(6.0),
                                )
                                .children(|ui| {
                                    ui.column().w_fill().gap(2).children(|ui| {
                                        ui.text(format!(
                                            "{} ({:.2} GB{})",
                                            mf.display_name,
                                            mf.model_bytes as f64 / 1e9,
                                            if mf.ngram.is_some() { " + PLE" } else { "" }
                                        ))
                                        .font_semibold()
                                        .text_sm();
                                        ui.text(mf.dir.display().to_string())
                                            .text_sm()
                                            .text_color(theme.muted_foreground);
                                    });
                                    if ui.button("加载并启动").primary().small().icon(IconName::Play).clicked() {
                                        self.select_path(mf.model.clone(), true);
                                    }
                                });
                            });
                        }
                    }
                });
            }
            ServerPhase::Loading(msg) => {
                ui.alert(msg.as_str()).tone(Tone::Warning);
            }
            ServerPhase::Error(err) => {
                ui.alert(err.as_str()).tone(Tone::Danger);
            }
            _ => {}
        }

        // 4 live metric cards
        ui.grid_cols(4).w_fill().gap(12).children(|ui| {
            metric_card(
                ui,
                theme,
                "解码速度",
                if snap.last_decode_tps > 0.0 {
                    format!("{:.1} tok/s", snap.last_decode_tps)
                } else {
                    "-- tok/s".into()
                },
                if snap.last_decode_tps > 0.0 {
                    format!("{:.2} tok/step · {}", snap.last_tokens_per_step, snap.spec_mode.label_zh())
                } else {
                    snap.spec_mode.label_zh().into()
                },
            );
            let kv_sub = match snap.last_cache_tier {
                CacheTier::ColdSsd => format!(
                    "SSD 恢复 {} tok ({:.0}ms) · 命中 R:{}/S:{}",
                    snap.last_cached_tokens, snap.last_ssd_restore_ms, snap.ram_cache_hits, snap.ssd_cache_hits
                ),
                CacheTier::HotRam => format!(
                    "RAM 命中 {} tok · 命中 R:{}/S:{}",
                    snap.last_cached_tokens, snap.ram_cache_hits, snap.ssd_cache_hits
                ),
                CacheTier::None => format!(
                    "RAM {}/{} 槽 · SSD {} 快照 ({:.0} MB)",
                    snap.active_cache_slots,
                    snap.cache_slots,
                    snap.ssd_entries,
                    snap.ssd_used_bytes as f64 / 1e6
                ),
            };
            metric_card(
                ui,
                theme,
                "首字填充 / FlashKV",
                if snap.last_prefill_tps > 0.0 {
                    format!("{:.0} tok/s", snap.last_prefill_tps)
                } else {
                    "-- tok/s".into()
                },
                kv_sub,
            );
            let spec_val = if snap.last_sam_drafted > 0 || snap.last_mtp_drafted > 0 || snap.last_dflash_drafted > 0 {
                let total_d = snap.last_sam_drafted + snap.last_mtp_drafted + snap.last_dflash_drafted;
                let total_a = snap.last_sam_accepted + snap.last_mtp_accepted + snap.last_dflash_accepted;
                format!("{:.0}%", 100.0 * total_a as f64 / total_d as f64)
            } else if snap.spec_mode == SpecMode::Off {
                "关闭".into()
            } else {
                "待测".into()
            };
            let spec_sub = if snap.last_dflash_drafted > 0 {
                format!(
                    "DFlash2 {}/{} · SAM {}/{}",
                    snap.last_dflash_accepted, snap.last_dflash_drafted, snap.last_sam_accepted, snap.last_sam_drafted
                )
            } else if snap.last_sam_drafted > 0 || snap.last_mtp_drafted > 0 {
                format!(
                    "SAM {}/{} · MTP {}/{}",
                    snap.last_sam_accepted, snap.last_sam_drafted, snap.last_mtp_accepted, snap.last_mtp_drafted
                )
            } else {
                format!("SAM={} · MTP={} · {}", snap.sam_draft, snap.draft, snap.effort.as_str())
            };
            metric_card(ui, theme, "投机加速命中", spec_val, spec_sub);
            metric_card(
                ui,
                theme,
                "请求计数",
                snap.total_requests.to_string(),
                snap.active_endpoint.clone().unwrap_or_else(|| "空闲待命".into()),
            );
        });

        // 3-in-1 API Endpoints & Acceleration bar
        ui.scroll().fill().children(|ui| {
            ui.column().w_fill().gap(12).children(|ui| {
                // Quick acceleration scheme bar
                ui.card().w_fill().p(14).gap(10).children(|ui| {
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        ui.icon(IconName::Zap).text_color(theme.accent);
                        ui.text("融合加速引擎 + FlashKV 多 Agent 分层缓存").font_semibold();
                        ui.spacer();
                        if snap.has_dflash2 {
                            ui.badge("DFlash2 已挂载").tone(Tone::Accent);
                        }
                        if snap.has_vision {
                            ui.badge("CPU 视觉 mmproj · 0 显存").tone(Tone::Accent);
                        }
                        let kv_badge = if self.ssd_cache_gb > 0 {
                            format!(
                                "KV:{} · RAM {:.0}MB ({}槽) + SSD {}GB",
                                snap.kv_quant.label_zh(),
                                snap.hot_ram_kv_bytes as f64 / 1e6,
                                self.cache_slots,
                                self.ssd_cache_gb,
                            )
                        } else {
                            format!(
                                "KV:{} · RAM {:.0}MB ({}槽)",
                                snap.kv_quant.label_zh(),
                                snap.hot_ram_kv_bytes as f64 / 1e6,
                                self.cache_slots,
                            )
                        };
                        ui.badge(kv_badge).tone(Tone::Success);
                    });
                    ui.row().w_fill().items_center().gap(10).children(|ui| {
                        ui.segmented(&mut self.spec_mode).small().children(|g| {
                            g.item(SpecMode::Off, "关闭");
                            g.item(SpecMode::Mtp, "MTP");
                            g.item(SpecMode::Sam, "SAM");
                            g.item(SpecMode::DFlash2, "DFlash2");
                            g.item(SpecMode::Hybrid, "混合加速");
                        });
                        ui.spacer();
                        let dirty = self.spec_mode != snap.spec_mode
                            || self.sam_draft != snap.sam_draft
                            || self.draft != snap.draft
                            || self.cache_slots != snap.cache_slots
                            || self.ssd_cache_gb != snap.ssd_cache_gb
                            || self.kv_quant != snap.kv_quant
                            || self.max_ctx != snap.max_ctx;
                        if dirty && snap.phase == ServerPhase::Running {
                            if ui.button("应用加速配置").primary().small().icon(IconName::Refresh).clicked() {
                                self.start_server();
                            }
                        } else {
                            ui.text(format!(
                                "SAM={} · MTP={} · 上限 {}K",
                                self.sam_draft,
                                self.draft,
                                self.max_ctx / 1024
                            ))
                            .text_sm()
                            .text_color(theme.muted_foreground);
                        }
                    });
                });
                ui.card().w_fill().p(16).gap(12).children(|ui| {
                    ui.row().w_fill().items_center().children(|ui| {
                        ui.text("三合一 API 接口（同时生效）").font_semibold();
                        ui.spacer();
                        ui.badge(if snap.has_vision {
                            "Streaming + Tools + JSON + Vision"
                        } else {
                            "Streaming + Tools + JSON Grammar"
                        })
                        .tone(Tone::Accent);
                    });

                    let oai_url = format!("{base}/v1/chat/completions");
                    let ant_url = format!("{base}/v1/messages");
                    let rsp_url = format!("{base}/v1/responses");

                    let oai_curl = format!(
                        "curl {oai_url} -H 'Content-Type: application/json' -d '{{\"model\":\"{MODEL_ID}\",\"messages\":[{{\"role\":\"user\",\"content\":\"你好\"}}],\"stream\":true}}'"
                    );
                    let ant_env = format!("ANTHROPIC_BASE_URL={base} ANTHROPIC_API_KEY=local");
                    let rsp_curl = format!(
                        "curl {rsp_url} -H 'Content-Type: application/json' -d '{{\"model\":\"{MODEL_ID}\",\"input\":\"你好\",\"stream\":true}}'"
                    );

                    if let Some(toast) = endpoint_row(
                        ui,
                        theme,
                        "OpenAI Chat",
                        "兼容 OpenAI SDK / Cursor / OpenCode",
                        &oai_url,
                        "复制 curl",
                        &oai_curl,
                    ) {
                        self.show_toast(toast);
                    }
                    ui.separator();
                    if let Some(toast) = endpoint_row(
                        ui,
                        theme,
                        "Anthropic",
                        "兼容 Claude Code / Anthropic SDK（含 count_tokens）",
                        &ant_url,
                        "复制 Claude Code 变量",
                        &ant_env,
                    ) {
                        self.show_toast(toast);
                    }
                    ui.separator();
                    if let Some(toast) = endpoint_row(
                        ui,
                        theme,
                        "OpenAI Responses",
                        "兼容 Codex CLI / Responses SDK（支持 previous_response_id）",
                        &rsp_url,
                        "复制 curl",
                        &rsp_curl,
                    ) {
                        self.show_toast(toast);
                    }
                });

                // Model info card
                if !snap.model_name.is_empty() {
                    ui.card().w_fill().p(16).gap(8).children(|ui| {
                        ui.row().w_fill().items_center().children(|ui| {
                            ui.icon(IconName::Cpu);
                            ui.text("当前加载模型").font_semibold();
                            ui.spacer();
                            if snap.has_ngram {
                                ui.badge("PLE N-gram 表已挂载").tone(Tone::Success);
                            } else {
                                ui.badge("无 PLE N-gram 表").tone(Tone::Warning);
                            }
                        });
                        ui.text(format!("{}  ({:.2} GB GGUF)", snap.model_name, snap.model_gb));
                        ui.text(snap.model_dir.as_str())
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .selectable();
                    });
                }
            });
        });
    }

    fn render_playground(&mut self, ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
        ui.row().w_fill().items_center().gap(12).children(|ui| {
            ui.heading("本地对话测试");
            ui.spacer();
            if ui
                .button("代码改写测速")
                .outline()
                .small()
                .icon(IconName::Zap)
                .disabled(self.chat_generating || snap.phase != ServerPhase::Running)
                .clicked()
            {
                self.chat_effort = Effort::Off;
                self.chat_input = "把下面这段 Rust 代码里的 `i32` 全部改成 `i64`，保持其它代码和注释原封不动直接输出：\n```rust\npub struct RingBuffer {\n    buf: Vec<i32>,\n    head: usize,\n    tail: usize,\n    len: usize,\n}\nimpl RingBuffer {\n    pub fn with_capacity(cap: usize) -> Self {\n        Self { buf: vec![0i32; cap.max(1)], head: 0, tail: 0, len: 0 }\n    }\n    pub fn push(&mut self, val: i32) -> Option<i32> {\n        let evicted = if self.len == self.buf.len() {\n            let old = self.buf[self.head];\n            self.head = (self.head + 1) % self.buf.len();\n            Some(old)\n        } else {\n            self.len += 1;\n            None\n        };\n        self.buf[self.tail] = val;\n        self.tail = (self.tail + 1) % self.buf.len();\n        evicted\n    }\n    pub fn pop(&mut self) -> Option<i32> {\n        if self.len == 0 { return None; }\n        let v = self.buf[self.head];\n        self.head = (self.head + 1) % self.buf.len();\n        self.len -= 1;\n        Some(v)\n    }\n}\n```".into();
                self.send_chat();
            }
            ui.segmented(&mut self.chat_effort).small().children(|g| {
                g.item(Effort::Off, "关闭思考");
                g.item(Effort::Low, "Low");
                g.item(Effort::High, "High");
                g.item(Effort::XHigh, "XHigh");
            });
            if ui.button("清空").outline().small().icon(IconName::Trash).clicked() {
                self.chat_history.clear();
            }
        });

        if snap.phase != ServerPhase::Running {
            ui.alert("请先等待模型加载完成或点击“启动服务”后再开始对话。")
                .tone(Tone::Warning);
        }

        // Message list
        ui.scroll()
            .stick_to_end()
            .fill()
            .bg(theme.surface)
            .bordered()
            .rounded_lg()
            .p(16)
            .children(|ui| {
                if self.chat_history.is_empty() {
                    ui.column().w_fill().p(32).gap(8).items_center().children(|ui| {
                        ui.icon(IconName::MessageSquare).text_color(theme.muted_foreground);
                        ui.text("在下方输入消息，直接调用本地 MLX 引擎流式推理")
                            .text_color(theme.muted_foreground);
                    });
                } else {
                    ui.column().w_fill().gap(12).children(|ui| {
                        for (idx, msg) in self.chat_history.iter().enumerate() {
                            ui.key(idx, |ui| {
                                let is_user = msg.role == "user";
                                let bg = if is_user { theme.muted } else { theme.background };
                                ui.container(
                                    Style::column()
                                        .w_fill()
                                        .bg(bg)
                                        .border(1.0, theme.border)
                                        .rounded(8.0)
                                        .p(12)
                                        .gap(6),
                                )
                                .children(|ui| {
                                    ui.row().w_fill().items_center().children(|ui| {
                                        ui.text(if is_user { "你" } else { "Qwen4" }).font_semibold().text_sm();
                                        ui.spacer();
                                        if let Some(st) = &msg.stats_line {
                                            ui.text(st.as_str()).text_sm().text_color(theme.muted_foreground);
                                        }
                                    });
                                    if !msg.reasoning.is_empty() {
                                        ui.container(
                                            Style::column()
                                                .w_fill()
                                                .bg(theme.muted)
                                                .rounded(6.0)
                                                .p(8)
                                                .gap(4),
                                        )
                                        .children(|ui| {
                                            ui.text("思考过程").text_sm().text_color(theme.muted_foreground);
                                            ui.text(msg.reasoning.as_str())
                                                .text_sm()
                                                .text_color(theme.muted_foreground)
                                                .selectable();
                                        });
                                    }
                                    if !msg.content.is_empty() {
                                        ui.text(msg.content.as_str()).selectable();
                                    } else if !is_user && self.chat_generating && idx + 1 == self.chat_history.len() {
                                        ui.row().gap(6).items_center().children(|ui| {
                                            ui.spinner();
                                            ui.text("生成中…").text_sm().text_color(theme.muted_foreground);
                                        });
                                    }
                                });
                            });
                        }
                    });
                }
            });

        // Input row
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            let resp = ui
                .text_input(&mut self.chat_input)
                .placeholder("输入问题，按 Enter 发送…")
                .w_fill()
                .disabled(self.chat_generating || snap.phase != ServerPhase::Running);
            let submitted = resp.submitted();
            let clicked = ui
                .button(if self.chat_generating { "生成中…" } else { "发送" })
                .primary()
                .icon(IconName::Send)
                .disabled(self.chat_generating || snap.phase != ServerPhase::Running)
                .clicked();
            if submitted || clicked {
                self.send_chat();
            }
        });
    }

    fn render_logs(&mut self, ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
        ui.row().w_fill().items_center().children(|ui| {
            ui.heading("实时请求日志");
            ui.spacer();
            ui.text(format!("最近 {} 条", snap.logs.len()))
                .text_sm()
                .text_color(theme.muted_foreground);
        });

        ui.scroll()
            .fill()
            .bg(theme.surface)
            .bordered()
            .rounded_lg()
            .p(12)
            .children(|ui| {
                if snap.logs.is_empty() {
                    ui.column().w_fill().p(32).items_center().children(|ui| {
                        ui.text("暂无请求记录。发送任意 OpenAI / Anthropic / Responses 请求后将实时显示在这里。")
                            .text_color(theme.muted_foreground);
                    });
                } else {
                    ui.column().w_fill().gap(8).children(|ui| {
                        for (i, log) in snap.logs.iter().enumerate() {
                            ui.key(i, |ui| {
                                ui.container(
                                    Style::row()
                                        .w_fill()
                                        .p(10)
                                        .gap(10)
                                        .items_center()
                                        .bg(theme.background)
                                        .border(1.0, theme.border)
                                        .rounded(6.0),
                                )
                                .children(|ui| {
                                    let tone = if log.error.is_some() { Tone::Danger } else { Tone::Success };
                                    ui.badge(log.endpoint.as_str()).tone(tone);
                                    if let Some(err) = &log.error {
                                        ui.text(err.as_str()).text_sm().text_color(theme.danger);
                                    } else {
                                        let mut spec = String::new();
                                        if log.sam_drafted > 0 {
                                            spec.push_str(&format!(" · SAM {}/{}", log.sam_accepted, log.sam_drafted));
                                        }
                                        if log.mtp_drafted > 0 {
                                            spec.push_str(&format!(
                                                " · MTP {:.0}%",
                                                100.0 * log.mtp_accepted as f64 / log.mtp_drafted as f64
                                            ));
                                        }
                                        let cache_tag = match log.cache_tier {
                                            CacheTier::ColdSsd => format!("+{} SSD {:.0}ms", log.cached_tokens, log.ssd_restore_ms),
                                            CacheTier::HotRam => format!("+{} RAM", log.cached_tokens),
                                            CacheTier::None => "+0".into(),
                                        };
                                        ui.text(format!(
                                            "prompt {} ({}) · gen {} · prefill {:.0} tok/s · decode {:.1} tok/s ({:.2} tok/step){}",
                                            log.prompt_tokens.saturating_sub(log.cached_tokens),
                                            cache_tag,
                                            log.gen_tokens,
                                            log.prefill_tps,
                                            log.decode_tps,
                                            log.tokens_per_step,
                                            spec
                                        ))
                                        .text_sm();
                                    }
                                });
                            });
                        }
                    });
                }
            });
    }

    fn render_settings(&mut self, ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
        ui.heading("模型与服务配置");

        ui.scroll().fill().children(|ui| {
            ui.column().w_fill().gap(14).children(|ui| {
                // Model picker card
                ui.card().w_fill().p(16).gap(10).children(|ui| {
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        ui.text("本地与最近模型").font_semibold();
                        ui.spacer();
                        if ui.button("选择目录…").outline().small().icon(IconName::FolderOpen).clicked() {
                            ui.show_file_dialog(
                                "pick_model_dir",
                                FileDialog::open_folder().title("选择 Qwen4 模型目录"),
                            );
                        }
                        if ui.button("选择 .gguf…").outline().small().icon(IconName::File).clicked() {
                            ui.show_file_dialog(
                                "pick_model_file",
                                FileDialog::open_file()
                                    .title("选择 Qwen4 .gguf 模型文件")
                                    .filter("GGUF 模型", &["gguf"]),
                            );
                        }
                        if ui.button("刷新").outline().small().icon(IconName::Refresh).clicked() {
                            self.refresh_models();
                            self.show_toast(format!("已刷新，共 {} 个可用模型", self.known_models.len()));
                        }
                    });
                    if self.known_models.is_empty() {
                        ui.text("暂无记录。点击上方「选择目录…」/「选择 .gguf…」，或将模型文件夹直接拖入窗口。")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                    } else {
                        let list = self.known_models.clone();
                        for (i, mf) in list.iter().enumerate() {
                            ui.key(i, |ui| {
                                let is_sel = self.selected_model.as_ref().is_some_and(|s| s.model == mf.model);
                                ui.container(
                                    Style::row()
                                        .w_fill()
                                        .p(10)
                                        .gap(10)
                                        .items_center()
                                        .bg(if is_sel { theme.muted } else { theme.background })
                                        .border(1.0, if is_sel { theme.accent } else { theme.border })
                                        .rounded(6.0),
                                )
                                .children(|ui| {
                                    ui.column().w_fill().gap(2).children(|ui| {
                                        ui.text(format!(
                                            "{} ({:.2} GB{})",
                                            mf.display_name,
                                            mf.model_bytes as f64 / 1e9,
                                            if mf.ngram.is_some() { " + PLE" } else { "" }
                                        ))
                                        .font_semibold()
                                        .text_sm();
                                        ui.text(mf.dir.display().to_string())
                                            .text_sm()
                                            .text_color(theme.muted_foreground);
                                    });
                                    if is_sel {
                                        ui.badge("当前选中").tone(Tone::Accent);
                                    } else if ui.button("切换").outline().small().clicked() {
                                        self.select_path(mf.model.clone(), true);
                                    }
                                });
                            });
                        }
                    }
                });

                // Network & Inference settings card
                ui.card().w_fill().p(16).gap(12).children(|ui| {
                    ui.text("服务与推理参数").font_semibold();

                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                        ui.column().w_fill().gap(4).children(|ui| {
                            ui.text("监听地址").text_sm().text_color(theme.muted_foreground);
                            ui.text_input(&mut self.host_input).placeholder("127.0.0.1").w_fill();
                        });
                        ui.column().w(140).gap(4).children(|ui| {
                            ui.text("端口").text_sm().text_color(theme.muted_foreground);
                            ui.text_input(&mut self.port_input).placeholder("8080").w_fill();
                        });
                    });

                    ui.column().gap(4).children(|ui| {
                        ui.text("投机解码加速方案（100% 无损，推荐 SAM + MTP 混合）")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                        ui.segmented(&mut self.spec_mode).children(|g| {
                            g.item(SpecMode::Off, "关闭");
                            g.item(SpecMode::Mtp, "原生 MTP");
                            g.item(SpecMode::Sam, "SamLookup");
                            g.item(SpecMode::DFlash2, "DFlash2");
                            g.item(SpecMode::Hybrid, "混合加速");
                        });
                    });

                    ui.row().w_fill().gap(16).children(|ui| {
                        ui.column().gap(4).children(|ui| {
                            ui.text("SamLookup 单次爆发步数（代码改写/JSON 更快）")
                                .text_sm()
                                .text_color(theme.muted_foreground);
                            ui.segmented(&mut self.sam_draft).children(|g| {
                                g.item(4usize, "4");
                                g.item(8usize, "8 (默认)");
                                g.item(12usize, "12");
                            });
                        });
                        ui.column().gap(4).children(|ui| {
                            ui.text("多会话 LRU 前缀缓存槽位")
                                .text_sm()
                                .text_color(theme.muted_foreground);
                            ui.segmented(&mut self.cache_slots).children(|g| {
                                g.item(1usize, "1");
                                g.item(2usize, "2");
                                g.item(3usize, "3 (默认)");
                                g.item(4usize, "4");
                            });
                        });
                    });

                    ui.column().gap(4).children(|ui| {
                        ui.row().w_fill().items_center().gap(8).children(|ui| {
                            ui.text(format!(
                                "FlashKV NVMe 磁盘缓存上限（多 Agent 冷热分层 · 当前 {} 快照 / {:.1} MB）",
                                snap.ssd_entries,
                                snap.ssd_used_bytes as f64 / 1e6
                            ))
                            .text_sm()
                            .text_color(theme.muted_foreground);
                            ui.spacer();
                            if ui.button("清空 SSD 缓存").outline().small().icon(IconName::Trash).clicked() {
                                if let Some(srv) = &self.server {
                                    srv.clear_ssd_cache();
                                } else {
                                    let _ = kv_store::clear_default_disk_cache();
                                }
                                self.telemetry.update(|s| {
                                    s.ssd_entries = 0;
                                    s.ssd_used_bytes = 0;
                                });
                                self.show_toast("已清空 FlashKV SSD 缓存");
                            }
                        });
                        ui.segmented(&mut self.ssd_cache_gb).children(|g| {
                            g.item(0usize, "关闭");
                            g.item(2usize, "2 GB");
                            g.item(4usize, "4 GB (默认)");
                            g.item(8usize, "8 GB");
                            g.item(16usize, "16 GB");
                        });
                    });

                    ui.row().w_fill().gap(16).children(|ui| {
                        ui.column().gap(4).children(|ui| {
                            ui.text("KV Cache 量化精度（Q8_0 省 ~48% 显存与 SSD，32GB 强烈推荐）")
                                .text_sm()
                                .text_color(theme.muted_foreground);
                            ui.segmented(&mut self.kv_quant).children(|g| {
                                g.item(KvQuant::Q8, "Q8_0 (推荐)");
                                g.item(KvQuant::F16, "FP16 (无损)");
                            });
                        });
                        ui.column().gap(4).children(|ui| {
                            ui.text("上下文上限防爆保护（防超长请求 OOM）")
                                .text_sm()
                                .text_color(theme.muted_foreground);
                            ui.segmented(&mut self.max_ctx).children(|g| {
                                g.item(16384usize, "16K");
                                g.item(32768usize, "32K (默认)");
                                g.item(65536usize, "64K");
                                g.item(131072usize, "128K");
                            });
                        });
                    });

                    ui.column().gap(4).children(|ui| {
                        ui.text("MTP 投机解码草稿步数（0 关闭 / 1 通用最快 / 2-3 代码数学更快）")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                        ui.segmented(&mut self.draft).children(|g| {
                            g.item(0usize, "0 (关闭)");
                            g.item(1usize, "1 (默认)");
                            g.item(2usize, "2");
                            g.item(3usize, "3");
                        });
                    });

                    ui.column().gap(4).children(|ui| {
                        ui.text("默认思考强度（Reasoning Effort）")
                            .text_sm()
                            .text_color(theme.muted_foreground);
                        ui.segmented(&mut self.effort).children(|g| {
                            g.item(Effort::Off, "Off");
                            g.item(Effort::Low, "Low");
                            g.item(Effort::High, "High");
                            g.item(Effort::XHigh, "XHigh");
                        });
                    });

                    ui.row().pt(4).gap(8).children(|ui| {
                        let loading = matches!(snap.phase, ServerPhase::Loading(_));
                        if ui
                            .button("应用并重启服务")
                            .primary()
                            .icon(IconName::Play)
                            .disabled(loading)
                            .clicked()
                        {
                            self.chat_effort = self.effort;
                            self.start_server();
                        }
                    });
                });
            });
        });
    }
}

fn metric_card(ui: &mut Ui<'_>, theme: Theme, label: &str, value: String, sub: String) {
    ui.card().p(14).gap(4).children(|ui| {
        ui.text(label).text_sm().text_color(theme.muted_foreground);
        ui.heading(value);
        ui.text(sub).text_sm().text_color(theme.muted_foreground);
    });
}

fn endpoint_row(
    ui: &mut Ui<'_>,
    theme: Theme,
    title: &str,
    desc: &str,
    url: &str,
    snippet_label: &str,
    snippet: &str,
) -> Option<String> {
    let mut copied = None;
    ui.row().w_fill().items_center().gap(12).children(|ui| {
        ui.column().w_fill().gap(2).children(|ui| {
            ui.row().gap(8).items_center().children(|ui| {
                ui.text(title).font_semibold();
                ui.text(desc).text_sm().text_color(theme.muted_foreground);
            });
            ui.text(url).text_sm().text_color(theme.accent).selectable();
        });
        if ui.button("复制地址").outline().small().icon(IconName::Copy).clicked() {
            ui.copy_text(url);
            copied = Some(format!("已复制 {title} 地址"));
        }
        if ui.button(snippet_label).ghost().small().icon(IconName::Code).clicked() {
            ui.copy_text(snippet);
            copied = Some(format!("已复制 {snippet_label}"));
        }
    });
    copied
}

pub fn run(cfg: GuiConfig) -> Result<()> {
    let light = Theme::light().with_accent(Color::hex(0x2563eb));
    let dark = Theme::dark().with_accent(Color::hex(0x3b82f6));
    let opts = Options::new("QOM")
        .size(1080, 720)
        .min_size(840, 560)
        .centered()
        .integrated_title_bar(true)
        .appearance(Appearance::System)
        .themes(light, dark);
    cpui::run(opts, QwenApp::new(cfg)).map_err(|e| anyhow::anyhow!("cpui error: {e}"))
}
