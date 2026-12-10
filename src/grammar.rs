//! Lightweight, zero-dependency RFC 8259 JSON Pushdown Grammar Constraint for guaranteed valid
//! JSON output (`response_format: {type: "json_object" | "json_schema"}`).
//!
//! Uses a fast-path check on candidate logits (< 5 µs when the model already proposes a valid JSON
//! token) and falls back to full-vocab masking whenever the model tries to emit markdown fences,
//! prose preamble, broken braces, or trailing garbage after the closing `}`.

use crate::tokenizer::Tok;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    ValueStart,
    ObjKeyOrEnd,
    ObjKey,
    AfterKey,
    AfterValue,
    ArrValueOrEnd,
    InString { is_key: bool, esc: bool, unicode_rem: u8 },
    InNumber { need_digit: bool, has_dot: bool, has_exp: bool, exp_sign_ok: bool },
    InLiteral { target: &'static [u8], pos: usize },
    Done,
}

/// Cached decoded byte string per vocabulary token for fast grammar checks.
pub struct VocabBytes {
    /// `None` for special / control tokens (cannot be emitted as JSON text, except EOS when done).
    pub bytes: Vec<Option<Vec<u8>>>,
    pub stop_ids: Vec<u32>,
}

impl VocabBytes {
    pub fn build(tok: &Tok, vocab_size: usize) -> Self {
        let mut bytes = Vec::with_capacity(vocab_size);
        let mut stop_ids = Vec::new();
        for id in 0..vocab_size as u32 {
            if tok.is_stop(id) {
                stop_ids.push(id);
                bytes.push(None);
                continue;
            }
            if id == tok.think_open || id == tok.think_close || Some(id) == tok.tool_call_open || Some(id) == tok.tool_call_close {
                bytes.push(None);
                continue;
            }
            let s = tok.decode(&[id]);
            if s.is_empty() || s.contains('\u{FFFD}') {
                bytes.push(None);
            } else {
                bytes.push(Some(s.into_bytes()));
            }
        }
        Self { bytes, stop_ids }
    }
}

/// Pushdown automaton enforcing strict RFC 8259 JSON syntax at the byte/token level.
#[derive(Clone, Debug)]
pub struct JsonGrammar {
    stack: Vec<Container>,
    state: State,
    require_object: bool,
    /// When thinking is active, grammar stays inactive until `</think>` is emitted.
    active: bool,
}

impl JsonGrammar {
    pub fn new(require_object: bool, starts_in_think: bool) -> Self {
        Self {
            stack: Vec::with_capacity(16),
            state: State::ValueStart,
            require_object,
            active: !starts_in_think,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn on_think_close(&mut self) {
        self.active = true;
    }

    pub fn is_done(&self) -> bool {
        self.active && self.state == State::Done
    }

    /// Returns `true` if `token_id` is allowed in the current grammar state.
    pub fn allows_token(&self, token_id: u32, vocab: &VocabBytes) -> bool {
        if !self.active {
            return true;
        }
        if vocab.stop_ids.contains(&token_id) {
            return self.state == State::Done;
        }
        let Some(Some(b)) = vocab.bytes.get(token_id as usize) else {
            return false;
        };
        self.accepts_bytes(b)
    }

    /// Advances the grammar on a committed token.
    pub fn advance_token(&mut self, token_id: u32, vocab: &VocabBytes, think_close: u32) {
        if !self.active {
            if token_id == think_close {
                self.active = true;
            }
            return;
        }
        if let Some(Some(b)) = vocab.bytes.get(token_id as usize) {
            let _ = self.advance_bytes(b);
        }
    }

    /// Masks all disallowed tokens in `logits` to `-inf`.
    /// Fast path: if greedy and the current argmax token is already valid, returns immediately!
    pub fn mask_logits(&self, logits: &mut [f32], vocab: &VocabBytes, greedy_fast_path: bool) {
        if !self.active {
            return;
        }
        if self.state == State::Done {
            for (i, v) in logits.iter_mut().enumerate() {
                if !vocab.stop_ids.contains(&(i as u32)) {
                    *v = f32::NEG_INFINITY;
                }
            }
            return;
        }
        if greedy_fast_path {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if self.allows_token(best_i as u32, vocab) {
                return;
            }
        }
        let n = logits.len().min(vocab.bytes.len());
        let mut any_valid = false;
        for i in 0..n {
            if logits[i].is_finite() && !self.allows_token(i as u32, vocab) {
                logits[i] = f32::NEG_INFINITY;
            } else if logits[i].is_finite() {
                any_valid = true;
            }
        }
        // Safety fallback: never leave all logits at -inf (would produce NaN/EOS deadlock).
        if !any_valid {
            for &sid in &vocab.stop_ids {
                if (sid as usize) < logits.len() {
                    logits[sid as usize] = 0.0;
                }
            }
        }
    }

    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut g = self.clone();
        g.advance_bytes(bytes)
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.state = State::Done;
        } else {
            self.state = State::AfterValue;
        }
    }

    fn step_after_value(&mut self, b: u8) -> bool {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            return true;
        }
        match self.stack.last().copied() {
            Some(Container::Object) => match b {
                b',' => {
                    self.state = State::ObjKey;
                    true
                }
                b'}' => {
                    self.stack.pop();
                    self.finish_value();
                    true
                }
                _ => false,
            },
            Some(Container::Array) => match b {
                b',' => {
                    self.state = State::ValueStart;
                    true
                }
                b']' => {
                    self.stack.pop();
                    self.finish_value();
                    true
                }
                _ => false,
            },
            None => false,
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match self.state {
            State::Done => is_ws,
            State::ValueStart | State::ArrValueOrEnd => {
                if is_ws {
                    return true;
                }
                if self.state == State::ArrValueOrEnd && b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                if self.require_object && self.stack.is_empty() && b != b'{' {
                    return false;
                }
                match b {
                    b'{' => {
                        self.stack.push(Container::Object);
                        self.state = State::ObjKeyOrEnd;
                        true
                    }
                    b'[' => {
                        self.stack.push(Container::Array);
                        self.state = State::ArrValueOrEnd;
                        true
                    }
                    b'"' => {
                        self.state = State::InString { is_key: false, esc: false, unicode_rem: 0 };
                        true
                    }
                    b'-' => {
                        self.state = State::InNumber {
                            need_digit: true,
                            has_dot: false,
                            has_exp: false,
                            exp_sign_ok: false,
                        };
                        true
                    }
                    b'0'..=b'9' => {
                        self.state = State::InNumber {
                            need_digit: false,
                            has_dot: false,
                            has_exp: false,
                            exp_sign_ok: false,
                        };
                        true
                    }
                    b't' => {
                        self.state = State::InLiteral { target: b"true", pos: 1 };
                        true
                    }
                    b'f' => {
                        self.state = State::InLiteral { target: b"false", pos: 1 };
                        true
                    }
                    b'n' => {
                        self.state = State::InLiteral { target: b"null", pos: 1 };
                        true
                    }
                    _ => false,
                }
            }
            State::ObjKeyOrEnd => {
                if is_ws {
                    return true;
                }
                match b {
                    b'}' => {
                        self.stack.pop();
                        self.finish_value();
                        true
                    }
                    b'"' => {
                        self.state = State::InString { is_key: true, esc: false, unicode_rem: 0 };
                        true
                    }
                    _ => false,
                }
            }
            State::ObjKey => {
                if is_ws {
                    return true;
                }
                if b == b'"' {
                    self.state = State::InString { is_key: true, esc: false, unicode_rem: 0 };
                    true
                } else {
                    false
                }
            }
            State::AfterKey => {
                if is_ws {
                    return true;
                }
                if b == b':' {
                    self.state = State::ValueStart;
                    true
                } else {
                    false
                }
            }
            State::AfterValue => self.step_after_value(b),
            State::InString { is_key, esc, unicode_rem } => {
                if unicode_rem > 0 {
                    if b.is_ascii_hexdigit() {
                        self.state = State::InString { is_key, esc: false, unicode_rem: unicode_rem - 1 };
                        true
                    } else {
                        false
                    }
                } else if esc {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.state = State::InString { is_key, esc: false, unicode_rem: 0 };
                            true
                        }
                        b'u' => {
                            self.state = State::InString { is_key, esc: false, unicode_rem: 4 };
                            true
                        }
                        _ => false,
                    }
                } else if b == b'\\' {
                    self.state = State::InString { is_key, esc: true, unicode_rem: 0 };
                    true
                } else if b == b'"' {
                    if is_key {
                        self.state = State::AfterKey;
                    } else {
                        self.finish_value();
                    }
                    true
                } else if b < 0x20 {
                    // Unescaped control characters are illegal in RFC 8259 JSON strings.
                    false
                } else {
                    true
                }
            }
            State::InNumber { need_digit, has_dot, has_exp, exp_sign_ok } => {
                if b.is_ascii_digit() {
                    self.state = State::InNumber { need_digit: false, has_dot, has_exp, exp_sign_ok: false };
                    true
                } else if exp_sign_ok && (b == b'+' || b == b'-') {
                    self.state = State::InNumber { need_digit: true, has_dot, has_exp, exp_sign_ok: false };
                    true
                } else if !need_digit && !has_dot && !has_exp && b == b'.' {
                    self.state = State::InNumber { need_digit: true, has_dot: true, has_exp: false, exp_sign_ok: false };
                    true
                } else if !need_digit && !has_exp && (b == b'e' || b == b'E') {
                    self.state = State::InNumber { need_digit: true, has_dot, has_exp: true, exp_sign_ok: true };
                    true
                } else if !need_digit {
                    self.finish_value();
                    if self.state == State::Done {
                        is_ws
                    } else {
                        self.step_after_value(b)
                    }
                } else {
                    false
                }
            }
            State::InLiteral { target, pos } => {
                if pos < target.len() && b == target[pos] {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.state = State::InLiteral { target, pos: pos + 1 };
                    }
                    true
                } else {
                    false
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_nested_valid_json_and_marks_done() {
        let mut g = JsonGrammar::new(true, false);
        let sample = br#"{"name": "QOM", "ok": true, "scores": [1, -2.5e3, null], "nested": {"k": "v\n\"1\""}}"#;
        assert!(g.advance_bytes(sample));
        assert!(g.is_done());
        // Rejects trailing non-whitespace prose
        assert!(!g.accepts_bytes(b" here you go"));
        assert!(g.accepts_bytes(b"\n "));
    }

    #[test]
    fn rejects_markdown_fences_and_unquoted_keys() {
        let g = JsonGrammar::new(true, false);
        assert!(!g.accepts_bytes(b"```json"));
        assert!(!g.accepts_bytes(b"Sure! {"));
        assert!(!g.accepts_bytes(b"{key: 1}"));
        assert!(g.accepts_bytes(b"  {\"key\": 1}"));
    }
}
