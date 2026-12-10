//! Unified 3-in-1 HTTP API server for Qwen4-MLX:
//!   - OpenAI Chat Completions: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`
//!   - Anthropic Messages:      `POST /v1/messages`, `POST /v1/messages/count_tokens`
//!   - OpenAI Responses:        `POST /v1/responses`
//!
//! Supports streaming SSE, reasoning/thinking blocks, Qwen4 native tool calling, CORS,
//! prefix-cache reuse, and live telemetry hooks for the CPUI desktop app.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderValue, Method, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::engine::{CacheTier, Engine, Flow, GenParams, GenStats, Session, SpecMode};
use crate::grammar::JsonGrammar;
use crate::kv_store::{self, FlashKvStore};
use crate::model::cache::KvQuant;
use crate::sampler::SamplingParams;
use crate::tokenizer::{Effort, Message, StreamDecoder, ToolCall, ToolChoice, ToolDef, parse_tool_calls_body};
use crate::vision::{EncodedImage, VisionEncoder, decode_base64_image};

pub const MODEL_ID: &str = "qwen4-35b-a3b-gsq-rco-iq3_xxs";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerPhase {
    NoModel,
    Loading(String),
    Running,
    Stopped,
    Error(String),
}

/// One finished API call; persisted to `calls.jsonl` (see [`crate::usage::load_calls`]).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RequestLog {
    pub timestamp: u64,
    pub endpoint: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_tier: CacheTier,
    pub ssd_restore_ms: f64,
    pub gen_tokens: usize,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub mtp_accept_pct: Option<f64>,
    pub sam_accepted: usize,
    pub sam_drafted: usize,
    pub mtp_accepted: usize,
    pub mtp_drafted: usize,
    pub dflash_accepted: usize,
    pub dflash_drafted: usize,
    pub tokens_per_step: f64,
    /// Time to first token (prefix reuse + prefill + first sample), ms. 0 for failed requests.
    pub ttft_ms: f64,
    /// Prefill + decode wall time, ms. 0 for failed requests.
    pub total_ms: f64,
    /// Why generation ended (`stop`, `length`, …); empty for failed requests.
    pub finish: String,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Telemetry {
    pub phase: ServerPhase,
    pub model_id: String,
    pub model_name: String,
    pub model_dir: String,
    pub has_ngram: bool,
    pub has_vision: bool,
    pub has_dflash2: bool,
    pub model_gb: f64,
    pub wired_gb: f64,
    pub host: String,
    pub port: u16,
    pub draft: usize,
    pub spec_mode: SpecMode,
    pub sam_draft: usize,
    pub cache_slots: usize,
    pub active_cache_slots: usize,
    pub kv_quant: KvQuant,
    pub max_ctx: usize,
    pub hot_ram_kv_bytes: usize,
    pub ssd_cache_gb: usize,
    pub ssd_entries: usize,
    pub ssd_used_bytes: u64,
    pub ram_cache_hits: u64,
    pub ssd_cache_hits: u64,
    pub last_ssd_restore_ms: f64,
    pub effort: Effort,
    pub total_requests: u64,
    /// Persistent per-day usage, endpoint and heatmap tallies (seeded from disk by the GUI).
    pub usage: Arc<crate::usage::UsageBook>,
    pub active_endpoint: Option<String>,
    pub last_prefill_tps: f64,
    pub last_decode_tps: f64,
    pub last_mtp_accept_pct: Option<f64>,
    pub last_sam_accepted: usize,
    pub last_sam_drafted: usize,
    pub last_mtp_accepted: usize,
    pub last_mtp_drafted: usize,
    pub last_dflash_accepted: usize,
    pub last_dflash_drafted: usize,
    pub last_tokens_per_step: f64,
    pub last_cached_tokens: usize,
    pub last_cache_tier: CacheTier,
    pub last_prompt_tokens: usize,
    pub last_gen_tokens: usize,
    /// Newest first, at most [`crate::usage::CALL_HISTORY`]; behind an `Arc` so a frame's snapshot
    /// does not copy thousands of entries.
    pub logs: Arc<VecDeque<RequestLog>>,
    /// Calls pushed to `logs` since start, so the UI knows which ones to persist.
    pub log_seq: u64,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            phase: ServerPhase::Stopped,
            model_id: MODEL_ID.to_string(),
            model_name: String::new(),
            model_dir: String::new(),
            has_ngram: false,
            has_vision: false,
            has_dflash2: false,
            model_gb: 0.0,
            wired_gb: 0.0,
            host: "127.0.0.1".into(),
            port: 8080,
            draft: 1,
            spec_mode: SpecMode::Hybrid,
            sam_draft: 8,
            cache_slots: 3,
            active_cache_slots: 0,
            kv_quant: KvQuant::Q8,
            max_ctx: 32768,
            hot_ram_kv_bytes: 0,
            ssd_cache_gb: 4,
            ssd_entries: 0,
            ssd_used_bytes: 0,
            ram_cache_hits: 0,
            ssd_cache_hits: 0,
            last_ssd_restore_ms: 0.0,
            effort: Effort::High,
            total_requests: 0,
            usage: Arc::default(),
            log_seq: 0,
            active_endpoint: None,
            last_prefill_tps: 0.0,
            last_decode_tps: 0.0,
            last_mtp_accept_pct: None,
            last_sam_accepted: 0,
            last_sam_drafted: 0,
            last_mtp_accepted: 0,
            last_mtp_drafted: 0,
            last_dflash_accepted: 0,
            last_dflash_drafted: 0,
            last_tokens_per_step: 1.0,
            last_cached_tokens: 0,
            last_cache_tier: CacheTier::None,
            last_prompt_tokens: 0,
            last_gen_tokens: 0,
            logs: Arc::default(),
        }
    }
}

impl Telemetry {
    /// Adds a finished call to the front of `logs`, dropping the oldest beyond the cap.
    pub fn push_log(&mut self, log: RequestLog) {
        let logs = Arc::make_mut(&mut self.logs);
        while logs.len() >= crate::usage::CALL_HISTORY {
            logs.pop_back();
        }
        logs.push_front(log);
        self.log_seq += 1;
    }
}

pub type WakeFn = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone)]
pub struct SharedTelemetry {
    pub inner: Arc<Mutex<Telemetry>>,
    wake: Arc<Mutex<Option<WakeFn>>>,
}

impl SharedTelemetry {
    pub fn new(initial: Telemetry) -> Self {
        Self { inner: Arc::new(Mutex::new(initial)), wake: Arc::new(Mutex::new(None)) }
    }

    pub fn set_waker(&self, w: WakeFn) {
        *self.wake.lock().unwrap() = Some(w);
    }

    pub fn update(&self, f: impl FnOnce(&mut Telemetry)) {
        {
            let mut g = self.inner.lock().unwrap();
            f(&mut g);
        }
        if let Some(w) = self.wake.lock().unwrap().as_ref() {
            w();
        }
    }

    pub fn snapshot(&self) -> Telemetry {
        self.inner.lock().unwrap().clone()
    }
}

#[derive(Clone, Debug)]
pub enum Piece {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
    Done(GenStats),
    Error(String),
}

struct Job {
    endpoint: String,
    prompt: Vec<u32>,
    params: GenParams,
    /// the prompt ends inside an open <think> block
    thinking: bool,
    /// parse `<tool_call>...</tool_call>` tokens into `Piece::ToolCall`
    parse_tools: bool,
    /// true when `tool_choice` forced `<tool_call>\n` directly in the assistant prompt
    starts_in_tool: bool,
    /// pre-seeded prefix inside `<tool_call>` (e.g. `"<function=get_weather>\n"`)
    initial_tool_prefix: String,
    tx: mpsc::UnboundedSender<Piece>,
}

/// Handle to a running background server + engine, allowing clean shutdown and local UI chat.
pub struct RunningServer {
    jobs: std_mpsc::Sender<Job>,
    tok: Arc<crate::tokenizer::Tok>,
    shutdown_http: Option<oneshot::Sender<()>>,
    defaults: SamplingParams,
    default_effort: Effort,
    max_tokens: usize,
    kv_store: Option<FlashKvStore>,
}

impl RunningServer {
    pub fn clear_ssd_cache(&self) {
        if let Some(kv) = &self.kv_store {
            kv.clear_all();
        }
    }

    pub fn ssd_stats(&self) -> Option<kv_store::FlashKvStats> {
        self.kv_store.as_ref().map(|kv| kv.stats())
    }
    /// Submits a local chat job directly to the engine (used by the built-in CPUI playground).
    pub fn submit_local_chat(
        &self,
        messages: &[Message],
        effort: Effort,
        max_tokens: Option<usize>,
    ) -> Result<mpsc::UnboundedReceiver<Piece>> {
        let prompt = self.tok.encode_chat(messages, effort)?;
        let mut sampling = self.defaults.clone();
        if effort == Effort::Off {
            sampling.temperature = 0.7;
            sampling.top_p = 0.8;
        }
        let params = GenParams {
            max_tokens: max_tokens.unwrap_or(self.max_tokens),
            sampling,
            json_grammar: None,
            images: Vec::new(),
        };
        let (tx, rx) = mpsc::unbounded_channel();
        self.jobs
            .send(Job {
                endpoint: "UI Playground".into(),
                prompt,
                params,
                thinking: effort != Effort::Off,
                parse_tools: false,
                starts_in_tool: false,
                initial_tool_prefix: String::new(),
                tx,
            })
            .map_err(|_| anyhow::anyhow!("engine stopped"))?;
        Ok(rx)
    }

    pub fn default_effort(&self) -> Effort {
        self.default_effort
    }

    /// Gracefully stops the HTTP listener and signals the engine thread to exit.
    pub fn stop(self) {
        drop(self);
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_http.take() {
            let _ = tx.send(());
        }
    }
}

#[derive(Clone)]
struct AppState {
    jobs: std_mpsc::Sender<Job>,
    tok: Arc<crate::tokenizer::Tok>,
    vision: Option<Arc<VisionEncoder>>,
    model_id: String,
    defaults: SamplingParams,
    default_effort: Effort,
    max_tokens: usize,
    /// Stateful conversation store for OpenAI Responses `previous_response_id`
    responses_store: Arc<Mutex<HashMap<String, Vec<Message>>>>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn rand_hex() -> String {
    format!("{:016x}", rand::random::<u64>())
}

fn openai_err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn anthropic_err(code: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (code, Json(json!({"type": "error", "error": {"type": kind, "message": msg.into()}}))).into_response()
}

async fn cors_middleware(req: Request<axum::body::Body>, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        add_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    add_cors_headers(resp.headers_mut());
    resp
}

fn add_cors_headers(h: &mut axum::http::HeaderMap) {
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("authorization, content-type, x-api-key, anthropic-version, anthropic-beta"),
    );
}

// =============================================================================================
// Shared content / tool parsing helpers
// =============================================================================================

fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.clone()),
                Value::Object(o) => match o.get("type").and_then(|t| t.as_str()) {
                    Some("text" | "input_text" | "output_text") => {
                        o.get("text").and_then(|t| t.as_str()).map(str::to_string)
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_openai_tools(raw: Option<&[Value]>) -> Vec<ToolDef> {
    let Some(items) = raw else { return Vec::new() };
    items
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(|n| n.as_str())?.to_string();
            let description = f.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
            let parameters = f.get("parameters").cloned().unwrap_or(Value::Null);
            Some(ToolDef { name, description, parameters })
        })
        .collect()
}

fn extract_images_from_content(v: &Value) -> Vec<Vec<u8>> {
    let mut imgs = Vec::new();
    let Some(parts) = v.as_array() else { return imgs };
    for p in parts {
        let Some(o) = p.as_object() else { continue };
        let ptype = o.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ptype {
            // OpenAI Chat: {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}
            // OpenAI Responses: {"type":"input_image","image_url":"data:image/png;base64,..."}
            "image_url" | "input_image" => {
                let url = o
                    .get("image_url")
                    .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|s| s.as_str())));
                if let Some(u) = url {
                    if let Some(bytes) = decode_base64_image(u) {
                        imgs.push(bytes);
                    }
                }
            }
            // Anthropic Messages: {"type":"image","source":{"type":"base64","media_type":"...","data":"..."}}
            "image" => {
                if let Some(src) = o.get("source").and_then(|s| s.as_object()) {
                    if src.get("type").and_then(|t| t.as_str()) == Some("base64") {
                        if let Some(data) = src.get("data").and_then(|d| d.as_str()) {
                            if let Some(bytes) = decode_base64_image(data) {
                                imgs.push(bytes);
                            }
                        }
                    }
                } else if let Some(u) = o.get("image_url").and_then(|u| u.as_str()) {
                    if let Some(bytes) = decode_base64_image(u) {
                        imgs.push(bytes);
                    }
                }
            }
            _ => {}
        }
    }
    imgs
}

async fn encode_message_images(
    vision: Option<Arc<VisionEncoder>>,
    mut msgs: Vec<Message>,
    raw_per_msg: Vec<Vec<Vec<u8>>>,
) -> std::result::Result<(Vec<Message>, Vec<EncodedImage>), String> {
    let total_imgs: usize = raw_per_msg.iter().map(|v| v.len()).sum();
    if total_imgs == 0 {
        return Ok((msgs, Vec::new()));
    }
    let Some(enc) = vision else {
        return Err(
            "CPU vision encoder (mmproj) is not loaded; place mmproj-Qwen4-35B-A3B-BF16.gguf in the model folder"
                .into(),
        );
    };
    tokio::task::spawn_blocking(move || {
        let mut encoded = Vec::with_capacity(total_imgs);
        for (m, raw_list) in msgs.iter_mut().zip(raw_per_msg.into_iter()) {
            for raw in raw_list {
                let im = enc.encode_image_bytes(&raw).map_err(|e| format!("vision encode failed: {e:#}"))?;
                m.image_tokens.push(im.n_tokens);
                encoded.push(im);
            }
        }
        Ok((msgs, encoded))
    })
    .await
    .map_err(|e| format!("vision worker join error: {e}"))?
}

fn parse_openai_messages(raw: &[Value]) -> (Vec<Message>, Vec<Vec<Vec<u8>>>) {
    let mut msgs = Vec::with_capacity(raw.len());
    let mut imgs = Vec::with_capacity(raw.len());
    for m in raw {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        let raw_content = m.get("content").unwrap_or(&Value::Null);
        let content = content_text(raw_content);
        let msg_imgs = extract_images_from_content(raw_content);
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .map(content_text)
            .filter(|s| !s.is_empty());
        let tool_call_id = m.get("tool_call_id").and_then(|s| s.as_str()).map(str::to_string);
        let tool_calls = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|tc| {
                        let id = tc.get("id").and_then(|x| x.as_str()).unwrap_or("call_0").to_string();
                        let f = tc.get("function")?;
                        let name = f.get("name").and_then(|x| x.as_str())?.to_string();
                        let arguments = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".into(),
                        };
                        Some(ToolCall { id, name, arguments })
                    })
                    .collect()
            })
            .unwrap_or_default();
        msgs.push(Message { role, content, reasoning_content, tool_calls, tool_call_id, image_tokens: Vec::new() });
        imgs.push(msg_imgs);
    }
    (msgs, imgs)
}

// =============================================================================================
// 1. OpenAI Chat Completions & Completions (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
// =============================================================================================

fn parse_openai_tool_choice(v: Option<&Value>) -> ToolChoice {
    match v {
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(Value::Object(o)) => {
            if let Some(name) = o
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| o.get("name"))
                .and_then(|n| n.as_str())
            {
                ToolChoice::Specific(name.to_string())
            } else {
                ToolChoice::Auto
            }
        }
        _ => ToolChoice::Auto,
    }
}

fn parse_anthropic_tool_choice(v: Option<&Value>) -> ToolChoice {
    let Some(Value::Object(o)) = v else { return ToolChoice::Auto };
    match o.get("type").and_then(|t| t.as_str()) {
        Some("none") => ToolChoice::None,
        Some("any") => ToolChoice::Required,
        Some("tool") => o
            .get("name")
            .and_then(|n| n.as_str())
            .map(|n| ToolChoice::Specific(n.to_string()))
            .unwrap_or(ToolChoice::Required),
        _ => ToolChoice::Auto,
    }
}

fn parse_json_format(fmt: Option<&Value>) -> (bool, Option<String>) {
    let Some(Value::Object(o)) = fmt else { return (false, None) };
    match o.get("type").and_then(|t| t.as_str()) {
        Some("json_object") => (true, Some(String::new())),
        Some("json_schema") => {
            let schema = o
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| o.get("schema"))
                .and_then(|s| serde_json::to_string_pretty(s).ok())
                .unwrap_or_default();
            (true, Some(schema))
        }
        _ => (false, None),
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    messages: Vec<Value>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
}

async fn openai_chat(State(st): State<AppState>, Json(req): Json<ChatRequest>) -> Response {
    let effort = match (req.enable_thinking, req.reasoning_effort.as_deref()) {
        (Some(false), _) => Effort::Off,
        (_, Some(e)) => match Effort::parse(e) {
            Ok(e) => e,
            Err(e) => return openai_err(StatusCode::BAD_REQUEST, e.to_string()),
        },
        _ => st.default_effort,
    };
    let tools = parse_openai_tools(req.tools.as_deref());
    let tool_choice = parse_openai_tool_choice(req.tool_choice.as_ref());
    let parse_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
    let (want_json, json_hint) = parse_json_format(req.response_format.as_ref());

    let (prompt, thinking, starts_in_tool, initial_tool_prefix, images) = if let Some(p) = &req.prompt {
        match st.tok.encode_text(p) {
            Ok(ids) => (ids, false, false, String::new(), Vec::new()),
            Err(e) => return openai_err(StatusCode::BAD_REQUEST, e.to_string()),
        }
    } else {
        let (raw_msgs, raw_imgs) = parse_openai_messages(&req.messages);
        if raw_msgs.is_empty() {
            return openai_err(StatusCode::BAD_REQUEST, "messages is empty");
        }
        let (msgs, encoded_imgs) = match encode_message_images(st.vision.clone(), raw_msgs, raw_imgs).await {
            Ok(v) => v,
            Err(e) => return openai_err(StatusCode::BAD_REQUEST, e),
        };
        match st
            .tok
            .encode_chat_full(&msgs, effort, &tools, &tool_choice, json_hint.as_deref())
        {
            Ok(bp) => (bp.ids, effort != Effort::Off, bp.starts_in_tool, bp.initial_tool_prefix, encoded_imgs),
            Err(e) => return openai_err(StatusCode::BAD_REQUEST, e.to_string()),
        }
    };
    let json_grammar = (want_json && !starts_in_tool).then(|| JsonGrammar::new(true, thinking));
    let d = &st.defaults;
    let params = GenParams {
        max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(st.max_tokens),
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(d.temperature),
            top_p: req.top_p.unwrap_or(d.top_p),
            top_k: req.top_k.unwrap_or(d.top_k),
            min_p: req.min_p.unwrap_or(d.min_p),
            presence_penalty: req.presence_penalty.unwrap_or(d.presence_penalty),
            seed: req.seed.or(d.seed),
        },
        json_grammar,
        images,
    };
    let is_completion = req.prompt.is_some();
    let endpoint = if is_completion { "POST /v1/completions" } else { "POST /v1/chat/completions" }.to_string();
    let (tx, mut rx) = mpsc::unbounded_channel();
    if st
        .jobs
        .send(Job {
            endpoint,
            prompt,
            params,
            thinking,
            parse_tools,
            starts_in_tool,
            initial_tool_prefix,
            tx,
        })
        .is_err()
    {
        return openai_err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let id = format!("chatcmpl-{}", rand_hex());
    let created = now();
    let model_id = st.model_id.clone();

    if req.stream {
        let stream = openai_stream(rx, id, created, model_id, is_completion);
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut stats = GenStats::default();
    while let Some(p) = rx.recv().await {
        match p {
            Piece::Reasoning(s) => reasoning.push_str(&s),
            Piece::Content(s) => content.push_str(&s),
            Piece::ToolCall(tc) => tool_calls.push(tc),
            Piece::Done(s) => stats = s,
            Piece::Error(e) => {
                let code = if e.starts_with("context_length_exceeded") {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return openai_err(code, e);
            }
        }
    }
    let usage = json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.gen_tokens,
        "total_tokens": stats.prompt_tokens + stats.gen_tokens,
        "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
    });
    let timings = json!({
        "prefill_tokens_per_second": stats.prefill_tps(),
        "decode_tokens_per_second": stats.decode_tps(),
        "draft_tokens": stats.drafted,
        "draft_accepted": stats.accepted,
        // Per-source split, so clients and `scripts/bench_suite.py` can tell DFlash2 from MTP/SAM.
        "sam_drafted": stats.sam_drafted,
        "sam_accepted": stats.sam_accepted,
        "dflash_drafted": stats.dflash_drafted,
        "dflash_accepted": stats.dflash_accepted,
        "mtp_drafted": stats.mtp_drafted,
        "mtp_accepted": stats.mtp_accepted,
    });
    if is_completion {
        return Json(json!({
            "id": id, "object": "text_completion", "created": created, "model": model_id,
            "choices": [{"index": 0, "text": content, "finish_reason": stats.finish}],
            "usage": usage, "timings": timings,
        }))
        .into_response();
    }
    let finish = if !tool_calls.is_empty() { "tool_calls" } else { stats.finish };
    let mut message = json!({
        "role": "assistant",
        "content": if content.trim().is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content.trim_start()) },
    });
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning.trim());
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = json!(tool_calls.iter().map(|tc| json!({
            "id": tc.id,
            "type": "function",
            "function": {"name": tc.name, "arguments": tc.arguments},
        })).collect::<Vec<_>>());
    }
    Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model_id,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage, "timings": timings,
    }))
    .into_response()
}

fn openai_stream(
    mut rx: mpsc::UnboundedReceiver<Piece>,
    id: String,
    created: u64,
    model_id: String,
    is_completion: bool,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let (etx, erx) = mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Value| {
            if is_completion {
                let text = delta.get("content").cloned().unwrap_or(json!(""));
                json!({"id": id, "object": "text_completion", "created": created, "model": model_id,
                       "choices": [{"index": 0, "text": text, "finish_reason": finish}]})
            } else {
                json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            }
        };
        let send = |v: Value| etx.send(Ok(Event::default().data(v.to_string()))).is_ok();
        if !is_completion && !send(chunk(json!({"role": "assistant", "content": ""}), Value::Null)) {
            return;
        }
        let mut tc_index = 0usize;
        while let Some(p) = rx.recv().await {
            let ok = match p {
                Piece::Reasoning(s) => send(chunk(json!({"reasoning_content": s}), Value::Null)),
                Piece::Content(s) => send(chunk(json!({"content": s}), Value::Null)),
                Piece::ToolCall(tc) => {
                    let idx = tc_index;
                    tc_index += 1;
                    send(chunk(
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                            }]
                        }),
                        Value::Null,
                    ))
                }
                Piece::Done(stats) => {
                    let finish = if tc_index > 0 { "tool_calls" } else { stats.finish };
                    let mut last = chunk(json!({}), json!(finish));
                    last["usage"] = json!({
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.gen_tokens,
                        "total_tokens": stats.prompt_tokens + stats.gen_tokens,
                    });
                    send(last)
                }
                Piece::Error(e) => send(json!({"error": {"message": e}})),
            };
            if !ok {
                return;
            }
        }
        let _ = etx.send(Ok(Event::default().data("[DONE]")));
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(erx)
}

async fn models(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "created": now(),
            "owned_by": "local",
        }]
    }))
}

// =============================================================================================
// 2. Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)
// =============================================================================================

#[derive(Deserialize)]
struct AnthropicThinking {
    #[serde(rename = "type", default)]
    kind: String,
    budget_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct AnthropicRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<AnthropicThinking>,
    #[serde(default)]
    tool_choice: Option<Value>,
}

fn parse_anthropic_tools(raw: Option<&[Value]>) -> Vec<ToolDef> {
    let Some(items) = raw else { return Vec::new() };
    items
        .iter()
        .filter_map(|t| {
            let name = t.get("name").and_then(|n| n.as_str())?.to_string();
            let description = t.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
            let parameters = t.get("input_schema").cloned().unwrap_or(Value::Null);
            Some(ToolDef { name, description, parameters })
        })
        .collect()
}

fn parse_anthropic_messages(system: Option<&Value>, raw: &[Value]) -> (Vec<Message>, Vec<Vec<Vec<u8>>>) {
    let mut out = Vec::new();
    let mut imgs = Vec::new();
    if let Some(sys) = system {
        let t = content_text(sys);
        if !t.is_empty() {
            out.push(Message::new("system", t));
            imgs.push(Vec::new());
        }
    }
    for m in raw {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = m.get("content").unwrap_or(&Value::Null);
        match content {
            Value::String(s) => {
                out.push(Message::new(role, s.clone()));
                imgs.push(Vec::new());
            }
            Value::Array(blocks) => {
                let mut text_parts = Vec::new();
                let mut think_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                let msg_imgs = extract_images_from_content(content);
                for b in blocks {
                    let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|x| x.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|x| x.as_str()) {
                                think_parts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = b.get("id").and_then(|x| x.as_str()).unwrap_or("toolu_0").to_string();
                            let name = b.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                            let arguments = b.get("input").map(|v| v.to_string()).unwrap_or_else(|| "{}".into());
                            tool_calls.push(ToolCall { id, name, arguments });
                        }
                        "tool_result" => {
                            let tid = b.get("tool_use_id").and_then(|x| x.as_str()).map(str::to_string);
                            let txt = content_text(b.get("content").unwrap_or(&Value::Null));
                            tool_results.push((tid, txt));
                        }
                        _ => {}
                    }
                }
                if role == "user" && !tool_results.is_empty() {
                    for (tid, txt) in tool_results {
                        out.push(Message {
                            role: "tool".into(),
                            content: txt,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: tid,
                            image_tokens: Vec::new(),
                        });
                        imgs.push(Vec::new());
                    }
                    if !text_parts.is_empty() || !msg_imgs.is_empty() {
                        out.push(Message::new("user", text_parts.join("\n")));
                        imgs.push(msg_imgs);
                    }
                } else {
                    out.push(Message {
                        role: role.to_string(),
                        content: text_parts.join(""),
                        reasoning_content: if think_parts.is_empty() { None } else { Some(think_parts.join("\n")) },
                        tool_calls,
                        tool_call_id: None,
                        image_tokens: Vec::new(),
                    });
                    imgs.push(msg_imgs);
                }
            }
            _ => {}
        }
    }
    (out, imgs)
}

fn anthropic_effort(thinking: Option<&AnthropicThinking>, default: Effort) -> Effort {
    match thinking {
        Some(t) if t.kind == "disabled" => Effort::Off,
        Some(t) if t.kind == "enabled" || t.kind == "adaptive" => match t.budget_tokens {
            Some(b) if b <= 2048 => Effort::Low,
            Some(b) if b >= 16384 => Effort::XHigh,
            _ => Effort::High,
        },
        _ => default,
    }
}

fn anthropic_stop_reason(finish: &str, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_use"
    } else if finish == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

async fn anthropic_count_tokens(State(st): State<AppState>, Json(req): Json<AnthropicRequest>) -> Response {
    let effort = anthropic_effort(req.thinking.as_ref(), st.default_effort);
    let tools = parse_anthropic_tools(req.tools.as_deref());
    let (msgs, _) = parse_anthropic_messages(req.system.as_ref(), &req.messages);
    match st.tok.encode_chat_with_tools(&msgs, effort, &tools) {
        Ok(ids) => Json(json!({ "input_tokens": ids.len() })).into_response(),
        Err(e) => anthropic_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    }
}

async fn anthropic_messages(State(st): State<AppState>, Json(req): Json<AnthropicRequest>) -> Response {
    let effort = anthropic_effort(req.thinking.as_ref(), st.default_effort);
    let tools = parse_anthropic_tools(req.tools.as_deref());
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice.as_ref());
    let parse_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
    let (raw_msgs, raw_imgs) = parse_anthropic_messages(req.system.as_ref(), &req.messages);
    if raw_msgs.is_empty() {
        return anthropic_err(StatusCode::BAD_REQUEST, "invalid_request_error", "messages is empty");
    }
    let (msgs, images) = match encode_message_images(st.vision.clone(), raw_msgs, raw_imgs).await {
        Ok(v) => v,
        Err(e) => return anthropic_err(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let bp = match st.tok.encode_chat_full(&msgs, effort, &tools, &tool_choice, None) {
        Ok(bp) => bp,
        Err(e) => return anthropic_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let input_tokens_est = bp.ids.len();
    let d = &st.defaults;
    let params = GenParams {
        max_tokens: req.max_tokens.unwrap_or(st.max_tokens),
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(d.temperature),
            top_p: req.top_p.unwrap_or(d.top_p),
            top_k: req.top_k.unwrap_or(d.top_k),
            min_p: d.min_p,
            presence_penalty: d.presence_penalty,
            seed: d.seed,
        },
        json_grammar: None,
        images,
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    if st
        .jobs
        .send(Job {
            endpoint: "POST /v1/messages".into(),
            prompt: bp.ids,
            params,
            thinking: effort != Effort::Off,
            parse_tools,
            starts_in_tool: bp.starts_in_tool,
            initial_tool_prefix: bp.initial_tool_prefix,
            tx,
        })
        .is_err()
    {
        return anthropic_err(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", "engine stopped");
    }
    let msg_id = format!("msg_{}", rand_hex());
    let model = req.model.unwrap_or_else(|| st.model_id.clone());

    if req.stream {
        let stream = anthropic_stream(rx, msg_id, model, input_tokens_est);
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut stats = GenStats::default();
    while let Some(p) = rx.recv().await {
        match p {
            Piece::Reasoning(s) => reasoning.push_str(&s),
            Piece::Content(s) => content.push_str(&s),
            Piece::ToolCall(tc) => tool_calls.push(tc),
            Piece::Done(s) => stats = s,
            Piece::Error(e) => {
                let (code, kind) = if e.starts_with("context_length_exceeded") {
                    (StatusCode::BAD_REQUEST, "invalid_request_error")
                } else {
                    (StatusCode::INTERNAL_SERVER_ERROR, "api_error")
                };
                return anthropic_err(code, kind, e);
            }
        }
    }
    let mut blocks: Vec<Value> = Vec::new();
    if !reasoning.trim().is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning.trim()}));
    }
    if !content.trim().is_empty() || tool_calls.is_empty() {
        blocks.push(json!({"type": "text", "text": content.trim_start()}));
    }
    for tc in &tool_calls {
        let input_val: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input_val,
        }));
    }
    let stop_reason = anthropic_stop_reason(stats.finish, !tool_calls.is_empty());
    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": stats.prompt_tokens,
            "output_tokens": stats.gen_tokens,
            "cache_read_input_tokens": stats.cached_tokens,
        }
    }))
    .into_response()
}

fn anthropic_stream(
    mut rx: mpsc::UnboundedReceiver<Piece>,
    msg_id: String,
    model: String,
    input_tokens_est: usize,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let (etx, erx) = mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let emit = |ev: &str, v: Value| etx.send(Ok(Event::default().event(ev).data(v.to_string()))).is_ok();
        if !emit(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": input_tokens_est, "output_tokens": 0}
                }
            }),
        ) {
            return;
        }
        let mut next_idx = 0usize;
        let mut open_block: Option<(usize, &'static str)> = None;
        let mut has_tools = false;
        let mut final_stats = GenStats::default();

        let close_open = |open: &mut Option<(usize, &'static str)>| -> bool {
            if let Some((idx, _)) = open.take() {
                return emit("content_block_stop", json!({"type": "content_block_stop", "index": idx}));
            }
            true
        };

        while let Some(p) = rx.recv().await {
            match p {
                Piece::Reasoning(s) => {
                    if !matches!(open_block, Some((_, "thinking"))) {
                        if !close_open(&mut open_block) {
                            return;
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        if !emit(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}),
                        ) {
                            return;
                        }
                        open_block = Some((idx, "thinking"));
                    }
                    let idx = open_block.unwrap().0;
                    if !emit(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": s}}),
                    ) {
                        return;
                    }
                }
                Piece::Content(s) => {
                    if !matches!(open_block, Some((_, "text"))) {
                        if !close_open(&mut open_block) {
                            return;
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        if !emit(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}),
                        ) {
                            return;
                        }
                        open_block = Some((idx, "text"));
                    }
                    let idx = open_block.unwrap().0;
                    if !emit(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": s}}),
                    ) {
                        return;
                    }
                }
                Piece::ToolCall(tc) => {
                    if !close_open(&mut open_block) {
                        return;
                    }
                    has_tools = true;
                    let idx = next_idx;
                    next_idx += 1;
                    if !emit(
                        "content_block_start",
                        json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "tool_use", "id": tc.id, "name": tc.name, "input": {}}
                        }),
                    ) {
                        return;
                    }
                    if !emit(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": tc.arguments}
                        }),
                    ) {
                        return;
                    }
                    if !emit("content_block_stop", json!({"type": "content_block_stop", "index": idx})) {
                        return;
                    }
                }
                Piece::Done(stats) => {
                    final_stats = stats;
                    break;
                }
                Piece::Error(e) => {
                    let _ = emit("error", json!({"type": "error", "error": {"type": "api_error", "message": e}}));
                    return;
                }
            }
        }
        if !close_open(&mut open_block) {
            return;
        }
        let stop_reason = anthropic_stop_reason(final_stats.finish, has_tools);
        if !emit(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                "usage": {"output_tokens": final_stats.gen_tokens}
            }),
        ) {
            return;
        }
        let _ = emit("message_stop", json!({"type": "message_stop"}));
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(erx)
}

// =============================================================================================
// 3. OpenAI Responses API (`/v1/responses`)
// =============================================================================================

#[derive(Deserialize)]
struct ResponsesReasoning {
    effort: Option<String>,
}

#[derive(Deserialize)]
struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoning>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    previous_response_id: Option<String>,
}

fn parse_responses_input(
    instructions: Option<&str>,
    input: &Value,
    prev_history: Option<Vec<Message>>,
) -> (Vec<Message>, Vec<Vec<Vec<u8>>>) {
    let mut out = prev_history.unwrap_or_default();
    let mut imgs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); out.len()];
    if let Some(inst) = instructions {
        if !inst.is_empty() {
            if out.first().is_some_and(|m| m.role == "system") {
                out[0].content = inst.to_string();
            } else {
                out.insert(0, Message::new("system", inst));
                imgs.insert(0, Vec::new());
            }
        }
    }
    match input {
        Value::String(s) => {
            out.push(Message::new("user", s.clone()));
            imgs.push(Vec::new());
        }
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push(Message::new("user", s));
                    imgs.push(Vec::new());
                    continue;
                }
                let itype = item.get("type").and_then(|t| t.as_str()).unwrap_or("message");
                match itype {
                    "function_call" => {
                        let id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|x| x.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".into(),
                        };
                        if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                            last.tool_calls.push(ToolCall { id, name, arguments });
                        } else {
                            out.push(Message {
                                role: "assistant".into(),
                                content: String::new(),
                                reasoning_content: None,
                                tool_calls: vec![ToolCall { id, name, arguments }],
                                tool_call_id: None,
                                image_tokens: Vec::new(),
                            });
                            imgs.push(Vec::new());
                        }
                    }
                    "function_call_output" => {
                        let tid = item.get("call_id").and_then(|x| x.as_str()).map(str::to_string);
                        let txt = content_text(item.get("output").unwrap_or(&Value::Null));
                        out.push(Message {
                            role: "tool".into(),
                            content: txt,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: tid,
                            image_tokens: Vec::new(),
                        });
                        imgs.push(Vec::new());
                    }
                    "reasoning" => {
                        let summary = item
                            .get("summary")
                            .map(content_text)
                            .unwrap_or_default();
                        if !summary.is_empty() {
                            if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                                last.reasoning_content = Some(summary);
                            }
                        }
                    }
                    _ => {
                        let role = item.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                        let raw_content = item.get("content").unwrap_or(&Value::Null);
                        let txt = content_text(raw_content);
                        let msg_imgs = extract_images_from_content(raw_content);
                        out.push(Message::new(role, txt));
                        imgs.push(msg_imgs);
                    }
                }
            }
        }
        _ => {}
    }
    (out, imgs)
}

fn build_response_object(
    resp_id: &str,
    created: u64,
    model: &str,
    status: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCall],
    stats: Option<&GenStats>,
) -> Value {
    let mut output = Vec::new();
    if !reasoning.trim().is_empty() {
        output.push(json!({
            "id": format!("rs_{}", rand_hex()),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning.trim()}],
        }));
    }
    if !content.trim().is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", rand_hex()),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content.trim_start(), "annotations": []}],
        }));
    }
    for tc in tool_calls {
        output.push(json!({
            "id": format!("fc_{}", rand_hex()),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }
    let mut obj = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
        "output_text": content.trim_start(),
    });
    if let Some(s) = stats {
        obj["usage"] = json!({
            "input_tokens": s.prompt_tokens,
            "input_tokens_details": {"cached_tokens": s.cached_tokens},
            "output_tokens": s.gen_tokens,
            "total_tokens": s.prompt_tokens + s.gen_tokens,
        });
    }
    obj
}

async fn openai_responses(State(st): State<AppState>, Json(req): Json<ResponsesRequest>) -> Response {
    let effort = match req.reasoning.as_ref().and_then(|r| r.effort.as_deref()) {
        Some(e) => match Effort::parse(e) {
            Ok(e) => e,
            Err(e) => return openai_err(StatusCode::BAD_REQUEST, e.to_string()),
        },
        None => st.default_effort,
    };
    let prev = req
        .previous_response_id
        .as_deref()
        .and_then(|id| st.responses_store.lock().unwrap().get(id).cloned());
    let tools = parse_openai_tools(req.tools.as_deref());
    let tool_choice = parse_openai_tool_choice(req.tool_choice.as_ref());
    let parse_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
    let (want_json, json_hint) = parse_json_format(req.text.as_ref().and_then(|t| t.get("format")));
    let (raw_msgs, raw_imgs) = parse_responses_input(req.instructions.as_deref(), &req.input, prev);
    if raw_msgs.is_empty() {
        return openai_err(StatusCode::BAD_REQUEST, "input is empty");
    }
    let (msgs, images) = match encode_message_images(st.vision.clone(), raw_msgs, raw_imgs).await {
        Ok(v) => v,
        Err(e) => return openai_err(StatusCode::BAD_REQUEST, e),
    };
    let bp = match st
        .tok
        .encode_chat_full(&msgs, effort, &tools, &tool_choice, json_hint.as_deref())
    {
        Ok(bp) => bp,
        Err(e) => return openai_err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let thinking = effort != Effort::Off;
    let json_grammar = (want_json && !bp.starts_in_tool).then(|| JsonGrammar::new(true, thinking));
    let d = &st.defaults;
    let params = GenParams {
        max_tokens: req.max_output_tokens.unwrap_or(st.max_tokens),
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(d.temperature),
            top_p: req.top_p.unwrap_or(d.top_p),
            top_k: d.top_k,
            min_p: d.min_p,
            presence_penalty: d.presence_penalty,
            seed: d.seed,
        },
        json_grammar,
        images,
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    if st
        .jobs
        .send(Job {
            endpoint: "POST /v1/responses".into(),
            prompt: bp.ids,
            params,
            thinking,
            parse_tools,
            starts_in_tool: bp.starts_in_tool,
            initial_tool_prefix: bp.initial_tool_prefix,
            tx,
        })
        .is_err()
    {
        return openai_err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let resp_id = format!("resp_{}", rand_hex());
    let created = now();
    let model = req.model.unwrap_or_else(|| st.model_id.clone());

    if req.stream {
        let stream = responses_stream(rx, resp_id, created, model, msgs, st.responses_store.clone());
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut stats = GenStats::default();
    while let Some(p) = rx.recv().await {
        match p {
            Piece::Reasoning(s) => reasoning.push_str(&s),
            Piece::Content(s) => content.push_str(&s),
            Piece::ToolCall(tc) => tool_calls.push(tc),
            Piece::Done(s) => stats = s,
            Piece::Error(e) => {
                let code = if e.starts_with("context_length_exceeded") {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return openai_err(code, e);
            }
        }
    }
    save_response_history(&st.responses_store, &resp_id, msgs, &reasoning, &content, &tool_calls);
    Json(build_response_object(&resp_id, created, &model, "completed", &reasoning, &content, &tool_calls, Some(&stats)))
        .into_response()
}

fn save_response_history(
    store: &Arc<Mutex<HashMap<String, Vec<Message>>>>,
    resp_id: &str,
    mut msgs: Vec<Message>,
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCall],
) {
    msgs.push(Message {
        role: "assistant".into(),
        content: content.trim_start().to_string(),
        reasoning_content: if reasoning.trim().is_empty() { None } else { Some(reasoning.trim().to_string()) },
        tool_calls: tool_calls.to_vec(),
        tool_call_id: None,
        image_tokens: Vec::new(),
    });
    let mut g = store.lock().unwrap();
    if g.len() > 64 {
        g.clear();
    }
    g.insert(resp_id.to_string(), msgs);
}

fn responses_stream(
    mut rx: mpsc::UnboundedReceiver<Piece>,
    resp_id: String,
    created: u64,
    model: String,
    msgs: Vec<Message>,
    store: Arc<Mutex<HashMap<String, Vec<Message>>>>,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let (etx, erx) = mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let mut seq = 0u64;
        let mut emit = |ev: &str, mut v: Value| -> bool {
            if let Some(o) = v.as_object_mut() {
                o.insert("type".into(), json!(ev));
                o.insert("sequence_number".into(), json!(seq));
            }
            seq += 1;
            etx.send(Ok(Event::default().event(ev).data(v.to_string()))).is_ok()
        };

        let init = build_response_object(&resp_id, created, &model, "in_progress", "", "", &[], None);
        if !emit("response.created", json!({"response": init})) {
            return;
        }
        if !emit("response.in_progress", json!({"response": init})) {
            return;
        }

        let mut out_idx = 0usize;
        let mut reasoning = String::new();
        let mut rs_item: Option<(usize, String)> = None;
        let mut content = String::new();
        let mut msg_item: Option<(usize, String)> = None;
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut final_stats = GenStats::default();

        while let Some(p) = rx.recv().await {
            match p {
                Piece::Reasoning(s) => {
                    if rs_item.is_none() {
                        let idx = out_idx;
                        out_idx += 1;
                        let item_id = format!("rs_{}", rand_hex());
                        if !emit(
                            "response.output_item.added",
                            json!({"output_index": idx, "item": {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": []}}),
                        ) {
                            return;
                        }
                        if !emit(
                            "response.reasoning_summary_part.added",
                            json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "part": {"type": "summary_text", "text": ""}}),
                        ) {
                            return;
                        }
                        rs_item = Some((idx, item_id));
                    }
                    reasoning.push_str(&s);
                    let (idx, item_id) = rs_item.as_ref().unwrap();
                    if !emit(
                        "response.reasoning_summary_text.delta",
                        json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "delta": s}),
                    ) {
                        return;
                    }
                }
                Piece::Content(s) => {
                    // Close reasoning item if open
                    if let Some((idx, item_id)) = rs_item.take() {
                        let _ = emit(
                            "response.reasoning_summary_text.done",
                            json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "text": reasoning.trim()}),
                        );
                        let _ = emit(
                            "response.reasoning_summary_part.done",
                            json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "part": {"type": "summary_text", "text": reasoning.trim()}}),
                        );
                        let _ = emit(
                            "response.output_item.done",
                            json!({"output_index": idx, "item": {"id": item_id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": reasoning.trim()}]}}),
                        );
                    }
                    if msg_item.is_none() {
                        let idx = out_idx;
                        out_idx += 1;
                        let item_id = format!("msg_{}", rand_hex());
                        if !emit(
                            "response.output_item.added",
                            json!({"output_index": idx, "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}),
                        ) {
                            return;
                        }
                        if !emit(
                            "response.content_part.added",
                            json!({"item_id": item_id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
                        ) {
                            return;
                        }
                        msg_item = Some((idx, item_id));
                    }
                    content.push_str(&s);
                    let (idx, item_id) = msg_item.as_ref().unwrap();
                    if !emit(
                        "response.output_text.delta",
                        json!({"item_id": item_id, "output_index": idx, "content_index": 0, "delta": s}),
                    ) {
                        return;
                    }
                }
                Piece::ToolCall(tc) => {
                    if let Some((idx, item_id)) = rs_item.take() {
                        let _ = emit(
                            "response.output_item.done",
                            json!({"output_index": idx, "item": {"id": item_id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": reasoning.trim()}]}}),
                        );
                    }
                    if let Some((idx, item_id)) = msg_item.take() {
                        let _ = emit(
                            "response.output_text.done",
                            json!({"item_id": item_id, "output_index": idx, "content_index": 0, "text": content.trim_start()}),
                        );
                        let _ = emit(
                            "response.content_part.done",
                            json!({"item_id": item_id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": content.trim_start(), "annotations": []}}),
                        );
                        let _ = emit(
                            "response.output_item.done",
                            json!({"output_index": idx, "item": {"id": item_id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": content.trim_start(), "annotations": []}]}}),
                        );
                    }
                    let idx = out_idx;
                    out_idx += 1;
                    let fc_id = format!("fc_{}", rand_hex());
                    let _ = emit(
                        "response.output_item.added",
                        json!({"output_index": idx, "item": {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": tc.id, "name": tc.name, "arguments": ""}}),
                    );
                    let _ = emit(
                        "response.function_call_arguments.delta",
                        json!({"item_id": fc_id, "output_index": idx, "delta": tc.arguments}),
                    );
                    let _ = emit(
                        "response.function_call_arguments.done",
                        json!({"item_id": fc_id, "output_index": idx, "arguments": tc.arguments}),
                    );
                    let _ = emit(
                        "response.output_item.done",
                        json!({"output_index": idx, "item": {"id": fc_id, "type": "function_call", "status": "completed", "call_id": tc.id, "name": tc.name, "arguments": tc.arguments}}),
                    );
                    tool_calls.push(tc);
                }
                Piece::Done(stats) => {
                    final_stats = stats;
                    break;
                }
                Piece::Error(e) => {
                    let _ = emit("response.failed", json!({"error": {"message": e}}));
                    return;
                }
            }
        }
        if let Some((idx, item_id)) = rs_item.take() {
            let _ = emit(
                "response.reasoning_summary_text.done",
                json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "text": reasoning.trim()}),
            );
            let _ = emit(
                "response.reasoning_summary_part.done",
                json!({"item_id": item_id, "output_index": idx, "summary_index": 0, "part": {"type": "summary_text", "text": reasoning.trim()}}),
            );
            let _ = emit(
                "response.output_item.done",
                json!({"output_index": idx, "item": {"id": item_id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": reasoning.trim()}]}}),
            );
        }
        if let Some((idx, item_id)) = msg_item.take() {
            let _ = emit(
                "response.output_text.done",
                json!({"item_id": item_id, "output_index": idx, "content_index": 0, "text": content.trim_start()}),
            );
            let _ = emit(
                "response.content_part.done",
                json!({"item_id": item_id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": content.trim_start(), "annotations": []}}),
            );
            let _ = emit(
                "response.output_item.done",
                json!({"output_index": idx, "item": {"id": item_id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": content.trim_start(), "annotations": []}]}}),
            );
        }
        save_response_history(&store, &resp_id, msgs, &reasoning, &content, &tool_calls);
        let completed = build_response_object(
            &resp_id,
            created,
            &model,
            "completed",
            &reasoning,
            &content,
            &tool_calls,
            Some(&final_stats),
        );
        let _ = emit("response.completed", json!({"response": completed}));
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(erx)
}

async fn root_info(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "name": "qwen4-mlx",
        "model": st.model_id,
        "vision_cpu": st.vision.is_some(),
        "endpoints": {
            "openai_chat": "/v1/chat/completions",
            "openai_completions": "/v1/completions",
            "openai_responses": "/v1/responses",
            "anthropic_messages": "/v1/messages",
            "anthropic_count_tokens": "/v1/messages/count_tokens",
            "models": "/v1/models",
            "health": "/health"
        }
    }))
}

// =============================================================================================
// Engine loop & Server entrypoints
// =============================================================================================

struct PrefixSlot {
    session: Session,
    last_used: u64,
}

/// Multi-Agent Tiered Prefix Cache (`Hot RAM LRU Pool` + `Cold NVMe SSD FlashKV`).
///
/// Inspired by MiniMax `MFlashKV`:
/// - Active agents stay hot in RAM (1–4 slots, zero-copy instant prefix reuse).
/// - Evicted agents & shared `system + tools` prefixes asynchronously offload to 4 KiB-aligned
///   `.fkv` snapshots on NVMe SSD so paused subagents wake up in ~20-35 ms instead of re-prefilling.
struct PrefixPool {
    slots: Vec<PrefixSlot>,
    max_slots: usize,
    ram_kv_budget_bytes: usize,
    tick: u64,
    kv_store: FlashKvStore,
    model_sig: u64,
}

/// Auto-sizes the Hot RAM KV cache watermark based on physical unified memory so 32 GB Macs never OOM
/// under long multi-agent contexts (while 64 GB+ Macs keep larger multi-slot KV resident).
fn default_ram_kv_budget_bytes() -> usize {
    let mem_bytes = crate::mx::max_working_set().unwrap_or(24 * 1024 * 1024 * 1024);
    if mem_bytes >= 48 * 1024 * 1024 * 1024 {
        4 * 1024 * 1024 * 1024 // 4 GB Hot RAM KV on 64 GB+ Macs
    } else if mem_bytes >= 28 * 1024 * 1024 * 1024 {
        2 * 1024 * 1024 * 1024 // 2 GB Hot RAM KV on 36-48 GB Macs
    } else {
        1536 * 1024 * 1024 // 1.5 GB Hot RAM KV on 24-32 GB Macs (leaves ample wired headroom)
    }
}

impl PrefixPool {
    fn new(max_slots: usize, kv_store: FlashKvStore, model_sig: u64) -> Self {
        Self {
            slots: Vec::new(),
            max_slots: max_slots.max(1),
            ram_kv_budget_bytes: default_ram_kv_budget_bytes(),
            tick: 0,
            kv_store,
            model_sig,
        }
    }

    fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| !s.session.cache.tokens.is_empty()).count()
    }

    fn total_ram_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.session.cache.allocated_bytes()).sum()
    }

    /// High-availability memory watermark guard: if Hot RAM KV across slots exceeds the budget,
    /// asynchronously offload and drop the oldest inactive slot(s) and purge Metal buffer cache!
    fn enforce_ram_watermark(&mut self, keep_idx: usize) {
        let mut freed = false;
        while self.slots.len() > 1 && self.total_ram_bytes() > self.ram_kv_budget_bytes {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != keep_idx)
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i);
            let Some(v) = victim else { break };
            self.offload_slot(&self.slots[v].session);
            self.slots.remove(v);
            freed = true;
            // Adjust keep_idx only locally if needed (we re-check by last_used below)
            break;
        }
        if freed {
            let _ = mlx_rs::memory::clear_cache();
        }
    }

    fn offload_slot(&self, s: &Session) {
        if !self.kv_store.is_enabled() || s.cache.pos < 64 || s.cache.tokens.len() < s.cache.pos {
            return;
        }
        let toks = &s.cache.tokens[..s.cache.pos];
        if self.kv_store.contains_exact(toks) {
            return;
        }
        if let Ok(ck) = kv_store::capture_state(self.model_sig, &s.cache, s.last_h(), s.mtp.as_ref()) {
            self.kv_store.store_async(ck);
        }
    }

    /// Acquires the optimal slot for `prompt`, checking BOTH Hot RAM slots AND Cold NVMe SSD `FlashKV`.
    /// Returns `(slot_idx, restored_from_ssd_ms)`.
    fn acquire(&mut self, engine: &Engine, prompt: &[u32]) -> Result<(usize, Option<f64>)> {
        self.tick += 1;

        // 1. Best match in Hot RAM
        let mut ram_best: Option<(usize, usize, bool)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let m = slot.session.reusable_prefix_len(prompt);
            let is_exact_end = m == slot.session.cache.tokens.len();
            if m > 0 && ram_best.map_or(true, |(_, bm, _)| m > bm) {
                ram_best = Some((i, m, is_exact_end));
            }
        }
        let ram_len = ram_best.map_or(0, |(_, m, _)| m);

        // 2. Best match in Cold NVMe SSD FlashKV
        let ssd_best = self.kv_store.find_longest_prefix(prompt);
        let ssd_len = ssd_best.as_ref().map_or(0, |(m, _)| *m);

        // Prefer Cold SSD when:
        // (a) SSD has a strictly longer prefix match than Hot RAM (e.g., an evicted agent waking up!), OR
        // (b) SSD matches the exact same shared prefix as a Hot RAM slot that holds another agent's
        //     longer turn, AND we have a free slot (so both agents stay hot in RAM concurrently!).
        let branch_into_free_slot = ssd_len > 0
            && ssd_len == ram_len
            && ram_best.is_some_and(|(_, _, exact)| !exact)
            && self.slots.len() < self.max_slots;

        if ssd_len > ram_len || branch_into_free_slot {
            if let Some((_, path)) = ssd_best {
                let t0 = std::time::Instant::now();
                let want_mtp = engine.opts.spec_mode.uses_mtp() && engine.opts.draft > 0;
                if let Ok((cache, last_h, mtp)) =
                    kv_store::restore_state_from_file(&path, &engine.model.cfg, want_mtp, engine.opts.kv_quant)
                {
                    let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let restored = Session::from_restored(cache, last_h, mtp);
                    let idx = if self.slots.len() < self.max_slots {
                        self.slots.push(PrefixSlot { session: restored, last_used: self.tick });
                        self.slots.len() - 1
                    } else {
                        let lru = self
                            .slots
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, s)| s.last_used)
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                        // Asynchronously offload the evicted agent to Cold NVMe SSD before replacing!
                        self.offload_slot(&self.slots[lru].session);
                        self.slots[lru].session = restored;
                        self.slots[lru].last_used = self.tick;
                        lru
                    };
                    return Ok((idx, Some(restore_ms)));
                }
            }
        }

        // 3. Hot RAM hit
        if let Some((idx, _, _)) = ram_best {
            self.slots[idx].last_used = self.tick;
            return Ok((idx, None));
        }

        // 4. Cold miss: allocate free slot or evict LRU slot (offloading evicted agent to SSD first!)
        if self.slots.len() < self.max_slots {
            let s = engine.new_session()?;
            self.slots.push(PrefixSlot { session: s, last_used: self.tick });
            return Ok((self.slots.len() - 1, None));
        }
        let lru = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_used)
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.offload_slot(&self.slots[lru].session);
        // If the evicted slot grew huge (> 16K capacity), replace it with a clean 2K-cap session to reclaim RAM.
        if self.slots[lru].session.cache.max_attn_cap() > 16384 {
            self.slots[lru].session = engine.new_session()?;
            let _ = mlx_rs::memory::clear_cache();
        }
        self.slots[lru].last_used = self.tick;
        Ok((lru, None))
    }

    fn reset_slot(&mut self, engine: &Engine, idx: usize) -> Result<()> {
        if let Some(slot) = self.slots.get_mut(idx) {
            slot.session = engine.new_session()?;
            slot.last_used = 0;
        }
        Ok(())
    }
}

fn engine_loop(
    engine: Engine,
    jobs: std_mpsc::Receiver<Job>,
    telemetry: Option<SharedTelemetry>,
    cache_slots: usize,
    kv_store: FlashKvStore,
    model_sig: u64,
) {
    let mut pool = PrefixPool::new(cache_slots, kv_store.clone(), model_sig);
    if let Some(t) = &telemetry {
        let ks = kv_store.stats();
        t.update(|s| {
            s.ssd_entries = ks.entries;
            s.ssd_used_bytes = ks.total_bytes;
        });
    }
    if let Err(e) = pool.acquire(&engine, &[]) {
        eprintln!("failed to create a session: {e:#}");
        if let Some(t) = &telemetry {
            t.update(|s| s.phase = ServerPhase::Error(format!("{e:#}")));
        }
        return;
    }
    while let Ok(job) = jobs.recv() {
        if let Some(t) = &telemetry {
            let ep = job.endpoint.clone();
            t.update(|s| s.active_endpoint = Some(ep));
        }
        let has_images = !job.params.images.is_empty();
        let (slot_idx, ssd_restore_ms) = if has_images {
            // For multimodal turns, acquire a clean slot (or reuse only non-image system prefix inside generate_with_kv)
            match pool.acquire(&engine, &[]) {
                Ok(v) => v,
                Err(e) => {
                    let _ = job.tx.send(Piece::Error(format!("{e:#}")));
                    continue;
                }
            }
        } else {
            match pool.acquire(&engine, &job.prompt) {
                Ok(v) => v,
                Err(e) => {
                    let _ = job.tx.send(Piece::Error(format!("{e:#}")));
                    continue;
                }
            }
        };
        let session = &mut pool.slots[slot_idx].session;
        let tok = &engine.tok;
        let mut dec = StreamDecoder::new();
        let mut in_think = job.thinking;
        let mut in_tool = job.starts_in_tool;
        let mut tool_buf = job.initial_tool_prefix.clone();
        let mut pending = String::new();
        let tx = job.tx.clone();
        let parse_tools = job.parse_tools;
        let tc_open = tok.tool_call_open;
        let tc_close = tok.tool_call_close;

        let emit_tool_buf = |buf: &mut String, tx: &mpsc::UnboundedSender<Piece>| -> bool {
            let calls = parse_tool_calls_body(buf, || format!("call_{}", &rand_hex()[..12]));
            let ok = if !calls.is_empty() {
                calls.into_iter().all(|tc| tx.send(Piece::ToolCall(tc)).is_ok())
            } else if !buf.is_empty() {
                tx.send(Piece::Content(buf.clone())).is_ok()
            } else {
                true
            };
            buf.clear();
            ok
        };

        let res = engine.generate_with_kv(session, &job.prompt, &job.params, Some(&kv_store), model_sig, |id| {
            if id == tok.think_close && in_think {
                in_think = false;
                return Flow::Continue;
            }
            if parse_tools && Some(id) == tc_open && !in_think {
                if !pending.is_empty() {
                    let prefix = std::mem::take(&mut pending);
                    if tx.send(Piece::Content(prefix)).is_err() {
                        return Flow::Stop;
                    }
                }
                in_tool = true;
                tool_buf.clear();
                return Flow::Continue;
            }
            if parse_tools && Some(id) == tc_close && in_tool {
                in_tool = false;
                if !emit_tool_buf(&mut tool_buf, &tx) {
                    return Flow::Stop;
                }
                return Flow::Continue;
            }
            let text = dec.push(tok, id);
            if text.is_empty() {
                return Flow::Continue;
            }
            if in_think {
                return if tx.send(Piece::Reasoning(text)).is_ok() { Flow::Continue } else { Flow::Stop };
            }
            if !parse_tools {
                return if tx.send(Piece::Content(text)).is_ok() { Flow::Continue } else { Flow::Stop };
            }
            // Streaming text-level interception for `<tool_call>...</tool_call>`
            // (handles both special token IDs and plain-text subword emission).
            if in_tool {
                tool_buf.push_str(&text);
            } else {
                pending.push_str(&text);
            }
            loop {
                if in_tool {
                    if let Some(end_pos) = tool_buf.find("</tool_call>") {
                        let tail = tool_buf[end_pos + "</tool_call>".len()..].to_string();
                        tool_buf.truncate(end_pos);
                        in_tool = false;
                        if !emit_tool_buf(&mut tool_buf, &tx) {
                            return Flow::Stop;
                        }
                        if !tail.is_empty() {
                            pending.push_str(&tail);
                            continue;
                        }
                    }
                    break;
                } else if let Some(start_pos) = pending.find("<tool_call>") {
                    if start_pos > 0 && tx.send(Piece::Content(pending[..start_pos].to_string())).is_err() {
                        return Flow::Stop;
                    }
                    let rest = pending[start_pos + "<tool_call>".len()..].to_string();
                    pending.clear();
                    in_tool = true;
                    tool_buf.push_str(&rest);
                    continue;
                } else {
                    let keep = suffix_prefix_len(&pending, "<tool_call>");
                    let flush_len = pending.len() - keep;
                    if flush_len > 0 {
                        let out = pending[..flush_len].to_string();
                        pending.drain(..flush_len);
                        if tx.send(Piece::Content(out)).is_err() {
                            return Flow::Stop;
                        }
                    }
                    break;
                }
            }
            Flow::Continue
        });
        if !pending.is_empty() {
            let _ = tx.send(Piece::Content(std::mem::take(&mut pending)));
        }
        if in_tool && !tool_buf.is_empty() {
            let _ = emit_tool_buf(&mut tool_buf, &tx);
        }
        match res {
            Ok(mut stats) => {
                if let Some(ms) = ssd_restore_ms {
                    stats.cache_tier = CacheTier::ColdSsd;
                    stats.ssd_restore_ms = ms;
                }
                // Offload full post-turn state asynchronously so multi-agent continuations survive eviction/restarts.
                if !has_images {
                    pool.offload_slot(&pool.slots[slot_idx].session);
                }
                pool.enforce_ram_watermark(slot_idx);

                let mtp_pct = (stats.drafted > 0).then(|| 100.0 * stats.accepted as f64 / stats.drafted as f64);
                let active_slots = pool.active_slots();
                let hot_ram_kv = pool.total_ram_bytes();
                let ks = kv_store.stats();
                let tier_note = match stats.cache_tier {
                    CacheTier::ColdSsd => format!("SSD {:.1}ms", stats.ssd_restore_ms),
                    CacheTier::HotRam => "RAM".into(),
                    CacheTier::None => "cold".into(),
                };
                let mut spec_note = String::new();
                if stats.sam_drafted > 0 {
                    spec_note.push_str(&format!(" | SAM {}/{}", stats.sam_accepted, stats.sam_drafted));
                }
                if stats.dflash_drafted > 0 {
                    spec_note.push_str(&format!(
                        " | DFlash2 {}/{} ({:.0}%)",
                        stats.dflash_accepted,
                        stats.dflash_drafted,
                        100.0 * stats.dflash_accepted as f64 / stats.dflash_drafted as f64
                    ));
                }
                if stats.mtp_drafted > 0 {
                    spec_note.push_str(&format!(
                        " | MTP {}/{} ({:.0}%)",
                        stats.mtp_accepted,
                        stats.mtp_drafted,
                        100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
                    ));
                }
                eprintln!(
                    "[{}] prompt {} (+{} cached via {}, slot {}/{}) | gen {} | prefill {:.0} tok/s | decode {:.1} tok/s ({:.2} tok/step){}",
                    job.endpoint,
                    stats.prompt_tokens - stats.cached_tokens,
                    stats.cached_tokens,
                    tier_note,
                    slot_idx + 1,
                    pool.max_slots,
                    stats.gen_tokens,
                    stats.prefill_tps(),
                    stats.decode_tps(),
                    stats.tokens_per_step(),
                    spec_note,
                );
                if let Some(t) = &telemetry {
                    let log = RequestLog {
                        timestamp: now(),
                        endpoint: job.endpoint.clone(),
                        prompt_tokens: stats.prompt_tokens,
                        cached_tokens: stats.cached_tokens,
                        cache_tier: stats.cache_tier,
                        ssd_restore_ms: stats.ssd_restore_ms,
                        gen_tokens: stats.gen_tokens,
                        prefill_tps: stats.prefill_tps(),
                        decode_tps: stats.decode_tps(),
                        mtp_accept_pct: mtp_pct,
                        sam_accepted: stats.sam_accepted,
                        sam_drafted: stats.sam_drafted,
                        mtp_accepted: stats.mtp_accepted,
                        mtp_drafted: stats.mtp_drafted,
                        dflash_accepted: stats.dflash_accepted,
                        dflash_drafted: stats.dflash_drafted,
                        tokens_per_step: stats.tokens_per_step(),
                        ttft_ms: stats.prefill_s * 1000.0,
                        total_ms: (stats.prefill_s + stats.decode_s) * 1000.0,
                        finish: stats.finish.to_string(),
                        error: None,
                    };
                    t.update(|s| {
                        s.active_endpoint = None;
                        s.total_requests += 1;
                        Arc::make_mut(&mut s.usage).record(
                            log.timestamp,
                            &log.endpoint,
                            true,
                            log.prompt_tokens,
                            log.cached_tokens,
                            log.gen_tokens,
                            log.ttft_ms,
                        );
                        s.active_cache_slots = active_slots;
                        s.hot_ram_kv_bytes = hot_ram_kv;
                        s.ssd_entries = ks.entries;
                        s.ssd_used_bytes = ks.total_bytes;
                        match stats.cache_tier {
                            CacheTier::HotRam => s.ram_cache_hits += 1,
                            CacheTier::ColdSsd => s.ssd_cache_hits += 1,
                            CacheTier::None => {}
                        }
                        s.last_ssd_restore_ms = stats.ssd_restore_ms;
                        s.last_cache_tier = stats.cache_tier;
                        s.last_prefill_tps = log.prefill_tps;
                        s.last_decode_tps = log.decode_tps;
                        s.last_mtp_accept_pct = log.mtp_accept_pct;
                        s.last_sam_accepted = log.sam_accepted;
                        s.last_sam_drafted = log.sam_drafted;
                        s.last_mtp_accepted = log.mtp_accepted;
                        s.last_mtp_drafted = log.mtp_drafted;
                        s.last_dflash_accepted = log.dflash_accepted;
                        s.last_dflash_drafted = log.dflash_drafted;
                        s.last_tokens_per_step = log.tokens_per_step;
                        s.last_cached_tokens = log.cached_tokens;
                        s.last_prompt_tokens = log.prompt_tokens;
                        s.last_gen_tokens = log.gen_tokens;
                        s.push_log(log);
                    });
                }
                let _ = job.tx.send(Piece::Done(stats));
            }
            Err(e) => {
                let msg = format!("{e:#}");
                eprintln!("[{}] error: {msg}", job.endpoint);
                if let Some(t) = &telemetry {
                    t.update(|s| {
                        s.active_endpoint = None;
                        s.push_log(RequestLog {
                            timestamp: now(),
                            endpoint: job.endpoint.clone(),
                            tokens_per_step: 1.0,
                            error: Some(msg.clone()),
                            ..Default::default()
                        });
                        Arc::make_mut(&mut s.usage).record(now(), &job.endpoint, false, 0, 0, 0, 0.0);
                    });
                }
                let _ = job.tx.send(Piece::Error(msg));
                if pool.reset_slot(&engine, slot_idx).is_err() {
                    return;
                }
            }
        }
    }
    if let Some(t) = &telemetry {
        t.update(|s| {
            s.active_endpoint = None;
            if s.phase == ServerPhase::Running {
                s.phase = ServerPhase::Stopped;
            }
        });
    }
}

fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(root_info))
        .route("/health", get(|| async { "ok" }))
        // OpenAI Chat & Completions
        .route("/v1/chat/completions", post(openai_chat))
        .route("/v1/completions", post(openai_chat))
        .route("/v1/models", get(models))
        // Anthropic Messages
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        // OpenAI Responses
        .route("/v1/responses", post(openai_responses))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

/// Opaque queue of inference jobs passed to [`run_engine_on_current_thread`].
pub struct EngineJobs(std_mpsc::Receiver<Job>);

/// Starts the 3-in-1 HTTP server on a background thread and returns `(RunningServer, EngineJobs)`.
/// Call [`run_engine_on_current_thread`] on the thread that loaded `Engine` (MLX arrays are `!Send`).
pub fn start_http_server(
    tok_path: &std::path::Path,
    vision: Option<Arc<VisionEncoder>>,
    host: &str,
    port: u16,
    defaults: SamplingParams,
    effort: Effort,
    max_tokens: usize,
    telemetry: SharedTelemetry,
    kv_store: FlashKvStore,
) -> Result<(RunningServer, EngineJobs)> {
    let (jtx, jrx) = std_mpsc::channel::<Job>();
    let tok = Arc::new(crate::tokenizer::Tok::load(tok_path)?);
    let model_id = MODEL_ID.to_string();
    let state = AppState {
        jobs: jtx.clone(),
        tok: tok.clone(),
        vision,
        model_id,
        defaults: defaults.clone(),
        default_effort: effort,
        max_tokens,
        responses_store: Arc::new(Mutex::new(HashMap::new())),
    };
    let addr = format!("{host}:{port}");
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();
    let (shut_tx, shut_rx) = oneshot::channel::<()>();

    std::thread::Builder::new().name("http".into()).spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("tokio");
        rt.block_on(async move {
            let listener = match tokio::net::TcpListener::bind(&addr).await {
                Ok(l) => {
                    let _ = ready_tx.send(Ok(()));
                    l
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("bind {addr} failed: {e}")));
                    return;
                }
            };
            let app = build_router(state);
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shut_rx.await;
                })
                .await;
        });
    })?;

    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => anyhow::bail!("{e}"),
        Err(_) => anyhow::bail!("HTTP server thread exited unexpectedly"),
    }

    telemetry.update(|s| {
        s.phase = ServerPhase::Running;
        s.host = host.to_string();
        s.port = port;
        s.effort = effort;
    });

    let srv = RunningServer {
        jobs: jtx,
        tok,
        shutdown_http: Some(shut_tx),
        defaults,
        default_effort: effort,
        max_tokens,
        kv_store: Some(kv_store),
    };
    Ok((srv, EngineJobs(jrx)))
}

/// Runs the MLX engine job loop on the calling thread until `RunningServer` is dropped/stopped.
pub fn run_engine_on_current_thread(
    engine: Engine,
    jobs: EngineJobs,
    telemetry: SharedTelemetry,
    cache_slots: usize,
    kv_store: FlashKvStore,
    model_sig: u64,
) {
    engine_loop(engine, jobs.0, Some(telemetry), cache_slots, kv_store, model_sig);
}

/// Blocking CLI `qwen4 serve`: serves all 3 APIs on `host:port` and runs MLX on the calling thread.
pub fn serve(
    engine: Engine,
    host: &str,
    port: u16,
    defaults: SamplingParams,
    effort: Effort,
    max_tokens: usize,
    cache_slots: usize,
    ssd_cache_gb: usize,
    model_sig: u64,
) -> Result<()> {
    let (jtx, jrx) = std_mpsc::channel::<Job>();
    let tok = Arc::new(crate::tokenizer::Tok::load(&engine.tok_path)?);
    let has_vision = engine.vision.is_some();
    let has_dflash2 = engine.dflash2.is_some();
    let spec_mode = engine.opts.spec_mode;
    let kv_quant_str = engine.opts.kv_quant.as_str();
    let max_ctx = engine.opts.max_ctx;
    let state = AppState {
        jobs: jtx,
        tok,
        vision: engine.vision.clone(),
        model_id: MODEL_ID.to_string(),
        defaults,
        default_effort: effort,
        max_tokens,
        responses_store: Arc::new(Mutex::new(HashMap::new())),
    };
    let kv_store = FlashKvStore::open(
        kv_store::default_cache_dir(),
        model_sig,
        (ssd_cache_gb as u64) * (1024 * 1024 * 1024),
    );
    let ks = kv_store.stats();
    let addr = format!("{host}:{port}");
    std::thread::Builder::new()
        .name("http".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("tokio");
            rt.block_on(async move {
                let app = build_router(state);
                let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
                eprintln!("serving 3-in-1 API on http://{addr}  (model id: {MODEL_ID})");
                eprintln!("  • OpenAI Chat:      http://{addr}/v1/chat/completions");
                eprintln!("  • Anthropic:        http://{addr}/v1/messages");
                eprintln!("  • OpenAI Responses: http://{addr}/v1/responses");
                eprintln!(
                    "  • FlashKV Engine:   {} Hot RAM slots + {} GB NVMe SSD ({} warm snapshots, {:.1} MB) | KV={} | max_ctx={}",
                    cache_slots.max(1),
                    ssd_cache_gb,
                    ks.entries,
                    ks.total_bytes as f64 / 1e6,
                    kv_quant_str,
                    max_ctx,
                );
                eprintln!(
                    "  • CPU Vision:       {}",
                    if has_vision { "ENABLED (mmproj on Apple AMX CPU, 0 GPU VRAM)" } else { "disabled (no mmproj GGUF found)" }
                );
                eprintln!(
                    "  • DFlash2 Drafter:  {}",
                    if has_dflash2 {
                        "ENABLED (5-layer block diffusion, adaptive 2-7 drafts/step)"
                    } else if !spec_mode.uses_dflash2() {
                        match spec_mode {
                            SpecMode::Off => "disabled (--spec off)",
                            SpecMode::Mtp => "disabled (--spec mtp)",
                            SpecMode::Sam => "disabled (--spec sam)",
                            _ => "disabled",
                        }
                    } else {
                        "disabled (no dflash2/ folder found)"
                    }
                );
                axum::serve(listener, app).await.expect("server");
            });
        })?;
    engine_loop(engine, jrx, None, cache_slots, kv_store, model_sig);
    Ok(())
}

/// Length (in bytes) of the longest suffix of `haystack` that is a proper prefix of `needle`.
/// `needle` is ASCII (e.g. `"<tool_call>"`), so byte slicing at `haystack.len() - k` is always a valid UTF-8 boundary.
fn suffix_prefix_len(haystack: &str, needle: &str) -> usize {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let max_k = hb.len().min(nb.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if hb[hb.len() - k..] == nb[..k] {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_prefix_len_matches_partial_tag() {
        assert_eq!(suffix_prefix_len("hello world", "<tool_call>"), 0);
        assert_eq!(suffix_prefix_len("hello <", "<tool_call>"), 1);
        assert_eq!(suffix_prefix_len("hello <tool_", "<tool_call>"), 6);
        assert_eq!(suffix_prefix_len("中文<tool_call", "<tool_call>"), 10);
    }
}
