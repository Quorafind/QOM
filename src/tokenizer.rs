//! Tokenizer and chat encoding, following Qwen4's `encoding_qwen4.py`: protocol scaffolding is
//! tokenized with special tokens recognized, message data without (so data can never inject a
//! control token), and the segments are tokenized separately and concatenated.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::grammar::VocabBytes;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const TOOL_RESP_O: &str = "<tool_response>";
pub const TOOL_RESP_C: &str = "</tool_response>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";

/// Tool calling policy parsed from OpenAI Chat / Anthropic Messages / OpenAI Responses requests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Specific(String),
}

/// Output of chat prompt encoding when `tool_choice` prefix forcing is active.
#[derive(Clone, Debug)]
pub struct BuiltPrompt {
    pub ids: Vec<u32>,
    /// True when the prompt ends inside `<tool_call>\n` (deterministic tool forcing).
    pub starts_in_tool: bool,
    /// Optional pre-seeded prefix already inside `<tool_call>` (e.g. `"<function=get_weather>\n"`).
    pub initial_tool_prefix: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON-serialized arguments object string (e.g. `{"city":"Beijing"}`).
    pub arguments: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Number of `<|image_pad|>` tokens for each attached image in this message (populated after CPU vision encoding).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_tokens: Vec<usize>,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            image_tokens: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "off" | "none" | "false" => Self::Off,
            "low" | "minimal" => Self::Low,
            "high" | "medium" | "true" => Self::High,
            "xhigh" | "max" => Self::XHigh,
            _ => return Err(anyhow!("unknown reasoning effort {s:?} (xhigh, high, low, off)")),
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

pub struct Tok {
    scaffold: tokenizers::Tokenizer,
    data: tokenizers::Tokenizer,
    vocab_bytes: OnceLock<VocabBytes>,
    pub im_end: u32,
    pub endoftext: u32,
    pub think_open: u32,
    pub think_close: u32,
    pub tool_call_open: Option<u32>,
    pub tool_call_close: Option<u32>,
    pub vision_start: Option<u32>,
    pub vision_end: Option<u32>,
    pub image_pad: Option<u32>,
}

impl Tok {
    pub fn load(path: &Path) -> Result<Self> {
        let scaffold = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        let mut data = scaffold.clone();
        data.set_encode_special_tokens(true);
        let id = |s: &str| scaffold.token_to_id(s).with_context(|| format!("token {s} missing from the vocabulary"));
        Ok(Self {
            im_end: id(IM_END)?,
            endoftext: id("<|endoftext|>")?,
            think_open: id(THINK_O)?,
            think_close: id(THINK_C)?,
            tool_call_open: scaffold.token_to_id(TOOL_CALL_O),
            tool_call_close: scaffold.token_to_id(TOOL_CALL_C),
            vision_start: scaffold.token_to_id(VISION_START),
            vision_end: scaffold.token_to_id(VISION_END),
            image_pad: scaffold.token_to_id(IMAGE_PAD),
            vocab_bytes: OnceLock::new(),
            scaffold,
            data,
        })
    }

    /// Lazily builds and caches the byte representation of every vocab token for JSON grammar masking.
    pub fn vocab_bytes(&self, vocab_size: usize) -> &VocabBytes {
        self.vocab_bytes.get_or_init(|| VocabBytes::build(self, vocab_size))
    }

    fn sp(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        if !text.is_empty() {
            let e = self.scaffold.encode(text, false).map_err(|e| anyhow!("{e}"))?;
            out.extend_from_slice(e.get_ids());
        }
        Ok(())
    }

    fn dt(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        if !text.is_empty() {
            let e = self.data.encode(text, false).map_err(|e| anyhow!("{e}"))?;
            out.extend_from_slice(e.get_ids());
        }
        Ok(())
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let mut v = Vec::new();
        self.dt(&mut v, text)?;
        Ok(v)
    }

    /// Encodes a short protocol scaffold marker (e.g. `"<|im_start|>user\n"`) with special tokens enabled.
    pub fn encode_scaffold_prefix(&self, text: &str) -> Option<Vec<u32>> {
        let mut v = Vec::new();
        self.sp(&mut v, text).ok()?;
        Some(v)
    }

    /// Token ids for a whole conversation, with the generation prompt appended.
    pub fn encode_chat(&self, messages: &[Message], effort: Effort) -> Result<Vec<u32>> {
        self.encode_chat_with_tools(messages, effort, &[])
    }

    /// Token ids for a whole conversation with optional tool definitions (Qwen4 XML tool-call format).
    pub fn encode_chat_with_tools(&self, messages: &[Message], effort: Effort, tools: &[ToolDef]) -> Result<Vec<u32>> {
        Ok(self.encode_chat_full(messages, effort, tools, &ToolChoice::Auto, None)?.ids)
    }

    /// Full chat encoder supporting `ToolChoice` (`none`/`auto`/`required`/`specific`) and optional
    /// JSON schema instructions, plus deterministic assistant-prefix forcing when `effort == Off`.
    pub fn encode_chat_full(
        &self,
        messages: &[Message],
        effort: Effort,
        tools: &[ToolDef],
        tool_choice: &ToolChoice,
        json_schema_hint: Option<&str>,
    ) -> Result<BuiltPrompt> {
        let mut ids = Vec::new();
        self.sp(&mut ids, &format!("{IM_START}system\n"))?;
        self.dt(&mut ids, &format!("Reasoning effort is set to {}.", effort.as_str()))?;
        let active_tools: &[ToolDef] = if *tool_choice == ToolChoice::None { &[] } else { tools };
        if !active_tools.is_empty() {
            self.encode_tools_prompt(&mut ids, active_tools, tool_choice)?;
        }
        if let Some(hint) = json_schema_hint {
            self.dt(&mut ids, "\n\nRespond ONLY with a valid RFC 8259 JSON object. Do not wrap in markdown fences or add extra text.")?;
            if !hint.is_empty() {
                self.dt(&mut ids, "\nTarget JSON Schema:\n")?;
                self.dt(&mut ids, hint)?;
            }
        }
        self.sp(&mut ids, &format!("{IM_END}\n"))?;
        for m in messages {
            self.encode_message(&mut ids, m, effort)?;
        }
        self.encode_generation_prompt(&mut ids, effort)?;

        let mut starts_in_tool = false;
        let mut initial_tool_prefix = String::new();
        // When thinking is disabled and tool_choice forces a tool call, pre-seed the exact protocol prefix
        // so the model is 100% guaranteed to emit the required function call!
        if effort == Effort::Off && !active_tools.is_empty() {
            match tool_choice {
                ToolChoice::Required => {
                    self.sp(&mut ids, &format!("{TOOL_CALL_O}\n"))?;
                    starts_in_tool = true;
                }
                ToolChoice::Specific(name) => {
                    self.sp(&mut ids, &format!("{TOOL_CALL_O}\n"))?;
                    let pref = format!("<function={name}>\n");
                    self.dt(&mut ids, &pref)?;
                    starts_in_tool = true;
                    initial_tool_prefix = pref;
                }
                _ => {}
            }
        }
        Ok(BuiltPrompt { ids, starts_in_tool, initial_tool_prefix })
    }

    pub fn encode_message(&self, ids: &mut Vec<u32>, m: &Message, effort: Effort) -> Result<()> {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        match role {
            "system" | "user" => {
                self.sp(ids, &format!("{IM_START}{role}\n"))?;
                if !m.image_tokens.is_empty() {
                    let vs = self.vision_start.unwrap_or(248053);
                    let ve = self.vision_end.unwrap_or(248054);
                    let pad = self.image_pad.unwrap_or(248056);
                    for &n_img in &m.image_tokens {
                        ids.push(vs);
                        ids.extend(std::iter::repeat_n(pad, n_img));
                        ids.push(ve);
                    }
                }
                self.dt(ids, &m.content)?;
                self.sp(ids, &format!("{IM_END}\n"))?;
            }
            "tool" => {
                self.sp(ids, &format!("{IM_START}tool\n"))?;
                self.sp(ids, &format!("{TOOL_RESP_O}\n"))?;
                self.dt(ids, &m.content)?;
                self.sp(ids, &format!("\n{TOOL_RESP_C}\n{IM_END}\n"))?;
            }
            "assistant" => {
                let _ = effort;
                self.sp(ids, &format!("{IM_START}assistant\n"))?;
                self.sp(ids, THINK_O)?;
                self.dt(ids, m.reasoning_content.as_deref().unwrap_or("").trim())?;
                self.sp(ids, THINK_C)?;
                if !m.content.trim().is_empty() {
                    self.dt(ids, m.content.trim())?;
                }
                for tc in &m.tool_calls {
                    if !m.content.trim().is_empty() {
                        self.sp(ids, "\n")?;
                    }
                    self.sp(ids, &format!("{TOOL_CALL_O}\n"))?;
                    self.dt(ids, &format_tool_call_xml(tc))?;
                    self.sp(ids, &format!("\n{TOOL_CALL_C}"))?;
                }
                self.sp(ids, IM_END)?;
                self.sp(ids, "\n")?;
            }
            r => return Err(anyhow!("unsupported role {r:?}")),
        }
        Ok(())
    }

    pub fn encode_generation_prompt(&self, ids: &mut Vec<u32>, effort: Effort) -> Result<()> {
        self.sp(ids, &format!("{IM_START}assistant\n"))?;
        self.sp(ids, THINK_O)?;
        if effort == Effort::Off {
            self.sp(ids, THINK_C)?;
        }
        Ok(())
    }

    pub fn newline(&self) -> Result<Vec<u32>> {
        let mut v = Vec::new();
        self.sp(&mut v, "\n")?;
        Ok(v)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.scaffold.decode(ids, false).unwrap_or_default()
    }

    pub fn is_stop(&self, id: u32) -> bool {
        id == self.im_end || id == self.endoftext
    }
    fn encode_tools_prompt(&self, ids: &mut Vec<u32>, tools: &[ToolDef], choice: &ToolChoice) -> Result<()> {
        self.dt(ids, "\n\n# Tools\n\nYou have access to the following functions:\n\n")?;
        self.sp(ids, "<tools>\n")?;
        for t in tools {
            let mut block = String::from("<function>\n<name>");
            block.push_str(&t.name);
            block.push_str("</name>\n");
            if !t.description.is_empty() {
                block.push_str("<description>");
                block.push_str(&t.description);
                block.push_str("</description>\n");
            }
            if !t.parameters.is_null() {
                block.push_str("<parameters>\n");
                block.push_str(&serde_json::to_string_pretty(&t.parameters).unwrap_or_else(|_| "{}".into()));
                block.push_str("\n</parameters>\n");
            }
            block.push_str("</function>\n");
            self.dt(ids, &block)?;
        }
        self.sp(ids, "</tools>")?;
        match choice {
            ToolChoice::Required => {
                self.dt(
                    ids,
                    "\n\nYou MUST call at least one of the available functions using the following format with NO suffix:\n\n",
                )?;
            }
            ToolChoice::Specific(name) => {
                self.dt(
                    ids,
                    &format!("\n\nYou MUST call the function `{name}` using the following format with NO suffix:\n\n"),
                )?;
            }
            _ => {
                self.dt(
                    ids,
                    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
                )?;
            }
        }
        self.sp(ids, TOOL_CALL_O)?;
        self.dt(ids, "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n")?;
        self.sp(ids, TOOL_CALL_C)?;
        self.dt(ids, "\n")?;
        Ok(())
    }
}

/// Incremental detokenizer: emits text only once it is valid UTF-8 and stable.
pub struct StreamDecoder {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { ids: Vec::new(), prefix: 0, read: 0 }
    }
    pub fn push(&mut self, tok: &Tok, id: u32) -> String {
        self.ids.push(id);
        let prefix_text = tok.decode(&self.ids[self.prefix..self.read]);
        let new_text = tok.decode(&self.ids[self.prefix..]);
        if new_text.len() > prefix_text.len() && !new_text.ends_with('\u{FFFD}') && new_text.is_char_boundary(prefix_text.len()) {
            let delta = new_text[prefix_text.len()..].to_string();
            self.prefix = self.read;
            self.read = self.ids.len();
            delta
        } else {
            String::new()
        }
    }
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

fn format_tool_call_xml(tc: &ToolCall) -> String {
    let mut s = format!("<function={}>\n", tc.name);
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&tc.arguments) {
        for (k, v) in map {
            s.push_str(&format!("<parameter={k}>\n"));
            match v {
                serde_json::Value::String(st) => s.push_str(&st),
                other => s.push_str(&other.to_string()),
            }
            s.push_str("\n</parameter>\n");
        }
    }
    s.push_str("</function>");
    s
}

/// Parses ONE or MULTIPLE tool calls inside a `<tool_call>...</tool_call>` body.
/// Supports:
/// 1. Multiple Qwen4 native `<function=NAME>...</function>` XML blocks (parallel calls)
/// 2. JSON object `{"name": ..., "arguments": ...}` OR JSON array `[{...}, {...}]` (parallel calls)
/// 3. Multiple Pythonic call lines `func_name(k="v", ...)`
pub fn parse_tool_calls_body(body: &str, mut next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    let trimmed = body.trim();
    let mut out = Vec::new();

    // 1. Qwen4 native XML format (supports multiple parallel `<function=...>` blocks)
    if trimmed.contains("<function=") {
        let mut scan = trimmed;
        while let Some(fn_start) = scan.find("<function=") {
            let after_fn = &scan[fn_start + "<function=".len()..];
            let Some(gt) = after_fn.find('>') else { break };
            let name = after_fn[..gt].trim().to_string();
            let rest = &after_fn[gt + 1..];
            let (body_inner, next_scan) = match rest.find("</function>") {
                Some(end) => (&rest[..end], &rest[end + "</function>".len()..]),
                None => (rest, ""),
            };
            let mut args = serde_json::Map::new();
            let mut cursor = body_inner;
            while let Some(p_start) = cursor.find("<parameter=") {
                let after_p = &cursor[p_start + "<parameter=".len()..];
                let Some(p_gt) = after_p.find('>') else { break };
                let key = after_p[..p_gt].trim().to_string();
                let val_rest = &after_p[p_gt + 1..];
                let Some(p_end) = val_rest.find("</parameter>") else { break };
                let raw_val = &val_rest[..p_end];
                let val = raw_val.strip_prefix('\n').or_else(|| raw_val.strip_prefix("\r\n")).unwrap_or(raw_val);
                let val = val.strip_suffix('\n').or_else(|| val.strip_suffix("\r\n")).unwrap_or(val);
                let json_val = match serde_json::from_str::<serde_json::Value>(val) {
                    Ok(v @ (serde_json::Value::Object(_) | serde_json::Value::Array(_) | serde_json::Value::Bool(_) | serde_json::Value::Number(_) | serde_json::Value::Null)) => v,
                    _ => serde_json::Value::String(val.to_string()),
                };
                args.insert(key, json_val);
                cursor = &val_rest[p_end + "</parameter>".len()..];
            }
            if !name.is_empty() {
                out.push(ToolCall {
                    id: next_id(),
                    name,
                    arguments: serde_json::Value::Object(args).to_string(),
                });
            }
            scan = next_scan;
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2. Fallback JSON format: single object or array of objects
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let items: Vec<&serde_json::Value> = match &v {
            serde_json::Value::Array(arr) => arr.iter().collect(),
            other => vec![other],
        };
        for obj in items {
            if let Some(name) = obj.get("name").and_then(|n| n.as_str()) {
                let arguments = match obj.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".into(),
                };
                out.push(ToolCall { id: next_id(), name: name.to_string(), arguments });
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 3. Fallback Pythonic call format (supports multiple lines): func_name(key="value", num=3)
    for line in trimmed.lines() {
        let line = line.trim();
        if let Some((fn_part, args_part)) = line.split_once('(') {
            let name = fn_part.trim();
            let rest = args_part.trim();
            if !name.is_empty()
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
                && rest.ends_with(')')
            {
                let inner = rest[..rest.len() - 1].trim();
                let mut args = serde_json::Map::new();
                if !inner.is_empty() {
                    for item in split_top_level_commas(inner) {
                        if let Some((k, v)) = item.split_once('=') {
                            args.insert(k.trim().to_string(), parse_pythonic_value(v.trim()));
                        }
                    }
                }
                out.push(ToolCall {
                    id: next_id(),
                    name: name.to_string(),
                    arguments: serde_json::Value::Object(args).to_string(),
                });
            }
        }
    }
    out
}

/// Convenience wrapper for parsing a single tool call body.
pub fn parse_tool_call_body(body: &str, id: String) -> Option<ToolCall> {
    let mut id_opt = Some(id);
    parse_tool_calls_body(body, || id_opt.take().unwrap_or_else(|| "call_extra".into())).into_iter().next()
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut esc = false;
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if esc {
            esc = false;
            continue;
        }
        if let Some(q) = quote {
            if b == b'\\' {
                esc = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

fn parse_pythonic_value(raw: &str) -> serde_json::Value {
    match raw {
        "True" | "true" => return serde_json::Value::Bool(true),
        "False" | "false" => return serde_json::Value::Bool(false),
        "None" | "null" => return serde_json::Value::Null,
        _ => {}
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
        return v;
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return serde_json::Value::String(raw[1..raw.len() - 1].to_string());
    }
    serde_json::Value::String(raw.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen4_xml_tool_call() {
        let body = "\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n";
        let tc = parse_tool_call_body(body, "call_1".into()).expect("should parse xml tool call");
        assert_eq!(tc.id, "call_1");
        assert_eq!(tc.name, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["city"], "Beijing");
        assert_eq!(v["days"], 3);
        assert_eq!(v["metric"], true);
    }

    #[test]
    fn parse_json_fallback_tool_call() {
        let body = r#"{"name": "read_file", "arguments": {"path": "/tmp/a.txt", "limit": 20}}"#;
        let tc = parse_tool_call_body(body, "call_2".into()).expect("should parse json tool call");
        assert_eq!(tc.name, "read_file");
        let v: serde_json::Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["path"], "/tmp/a.txt");
        assert_eq!(v["limit"], 20);
    }

    #[test]
    fn parse_pythonic_fallback_tool_call() {
        let body = r#"get_weather(city="Paris, FR", days=2, metric=True)"#;
        let tc = parse_tool_call_body(body, "call_py".into()).expect("should parse pythonic tool call");
        assert_eq!(tc.name, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["city"], "Paris, FR");
        assert_eq!(v["days"], 2);
        assert_eq!(v["metric"], true);
    }

    #[test]
    fn parse_invalid_tool_call_returns_none() {
        assert!(parse_tool_call_body("just plain text", "call_3".into()).is_none());
    }
}
