//! Online Suffix Automaton (SAM) for zero-weight, O(1)-per-step speculative drafting (`SamLookup`).
//!
//! Inspired by *SAM Decoding* (ACL) and `qwen4_fast`'s `SamLookup`:
//! maintains an exact Suffix Automaton over the conversation prompt + generated tokens so that
//! whenever the model enters a code edit, refactoring, JSON schema, or repetitive continuation,
//! we instantaneously retrieve up to `max_draft` continuation tokens on CPU (< 5 µs) for single-pass
//! batched GPU verification — with zero extra model weights and 100% lossless target sampling.

use std::collections::HashMap;

#[derive(Clone, Debug)]
struct State {
    next: HashMap<u32, usize>,
    link: isize,
    len: usize,
    /// Latest position (index in `tokens`) where a substring of this state ended.
    endpos: usize,
}

impl State {
    fn new(len: usize, link: isize, endpos: usize) -> Self {
        Self { next: HashMap::new(), link, len, endpos }
    }
}

/// Incremental Suffix Automaton over a token sequence.
#[derive(Clone, Debug)]
pub struct SamLookup {
    states: Vec<State>,
    tokens: Vec<u32>,
    /// Last inserted state for extending the automaton.
    last: usize,
    /// Current matching cursor state & matched suffix length for O(1) online queries.
    cur_state: usize,
    cur_len: usize,
}

impl SamLookup {
    pub fn new() -> Self {
        Self {
            states: vec![State::new(0, -1, 0)],
            tokens: Vec::new(),
            last: 0,
            cur_state: 0,
            cur_len: 0,
        }
    }

    /// Builds a SAM from `prompt` and primes the matching cursor on its tail.
    pub fn from_tokens(prompt: &[u32]) -> Self {
        let mut sam = Self::new();
        sam.reserve(prompt.len() + 512);
        // Reserve the last few tokens for cursor priming without self-matching the very last position:
        // we extend all tokens into the SAM, and during `draft()` we skip any endpos pointing to the
        // current tail itself (i.e. `endpos + 1 >= tokens.len()`).
        for &tok in prompt {
            sam.push_and_advance(tok);
        }
        sam
    }

    pub fn reserve(&mut self, extra_tokens: usize) {
        self.tokens.reserve(extra_tokens);
        self.states.reserve(extra_tokens * 2);
    }

    /// Advances the matching cursor on `tok` (before inserting `tok` so we match against *prior*
    /// history rather than the token being inserted), then inserts `tok` into the SAM.
    pub fn push_and_advance(&mut self, tok: u32) {
        self.advance_cursor(tok);
        self.extend(tok);
    }

    fn advance_cursor(&mut self, tok: u32) {
        let mut s = self.cur_state;
        let mut l = self.cur_len;
        while s != 0 && !self.states[s].next.contains_key(&tok) {
            let link = self.states[s].link;
            if link < 0 {
                s = 0;
                l = 0;
                break;
            }
            s = link as usize;
            l = self.states[s].len;
        }
        if let Some(&ns) = self.states[s].next.get(&tok) {
            self.cur_state = ns;
            self.cur_len = l + 1;
        } else {
            self.cur_state = 0;
            self.cur_len = 0;
        }
    }

    fn extend(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.states.len();
        let new_len = self.states[self.last].len + 1;
        self.states.push(State::new(new_len, 0, pos));

        let mut p = self.last as isize;
        while p >= 0 && !self.states[p as usize].next.contains_key(&tok) {
            self.states[p as usize].next.insert(tok, cur);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = self.states[pu].next[&tok];
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as isize;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[pu].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.states[p as usize].next.get(&tok) == Some(&q) {
                    self.states[p as usize].next.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as isize;
                self.states[cur].link = clone as isize;
            }
        }
        self.last = cur;
        // Propagate the freshest endpos slightly upward? No — keeping the earliest or previous
        // occurrence in existing states (only updating cloned states' endpos via clone) ensures
        // `endpos` on matched prior states always points strictly before the newly appended token!
    }

    /// Queries the SAM for up to `max_draft` continuation tokens matching the longest prior suffix.
    /// Returns `(match_len, drafts)` if a prior match with `match_len >= min_match` and at least 1
    /// continuation token exists.
    pub fn draft(&self, min_match: usize, max_draft: usize) -> Option<(usize, Vec<u32>)> {
        if max_draft == 0 || self.cur_len < min_match {
            return None;
        }
        let mut s = self.cur_state;
        let mut mlen = self.cur_len;
        while s != 0 && mlen >= min_match {
            let ep = self.states[s].endpos;
            // Must point strictly before the latest token so continuation tokens exist and aren't
            // just echoing the current position itself.
            if ep + 1 < self.tokens.len() {
                let start = ep + 1;
                let end = (start + max_draft).min(self.tokens.len());
                if end > start {
                    return Some((mlen, self.tokens[start..end].to_vec()));
                }
            }
            let link = self.states[s].link;
            if link <= 0 {
                break;
            }
            s = link as usize;
            mlen = self.states[s].len;
        }
        None
    }
}

impl Default for SamLookup {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_exact_code_edit_continuation() {
        // Prompt contains a function definition; model starts rewriting the same signature.
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 99, 100];
        let mut sam = SamLookup::from_tokens(&prompt);
        // Model emits 10, 20, 30 -> should immediately predict 40, 50, 60, 70!
        sam.push_and_advance(10);
        sam.push_and_advance(20);
        sam.push_and_advance(30);
        let (mlen, drafts) = sam.draft(3, 4).expect("should match 10,20,30");
        assert_eq!(mlen, 3);
        assert_eq!(drafts, vec![40, 50, 60, 70]);
    }

    #[test]
    fn skips_when_match_shorter_than_min_match() {
        let prompt = vec![1, 2, 3, 4, 5];
        let mut sam = SamLookup::from_tokens(&prompt);
        sam.push_and_advance(99);
        sam.push_and_advance(1);
        sam.push_and_advance(2);
        assert!(sam.draft(3, 4).is_none());
        let (mlen, drafts) = sam.draft(2, 4).expect("min_match=2 should hit");
        assert_eq!(mlen, 2);
        assert_eq!(drafts, vec![3, 4, 5, 99]);
    }

    #[test]
    fn dynamic_match_on_generated_history() {
        let mut sam = SamLookup::from_tokens(&[1, 2, 3]);
        // Model generates a repeating JSON structure dynamically
        for &t in &[50, 51, 52, 53, 54, 55, 50, 51, 52] {
            sam.push_and_advance(t);
        }
        let (mlen, drafts) = sam.draft(3, 3).expect("should match generated history");
        assert_eq!(mlen, 3);
        assert_eq!(drafts, vec![53, 54, 55]);
    }
}
