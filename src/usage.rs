//! Persistent usage ledger behind the dashboard: per-day token and request totals, calls per
//! endpoint group, and a weekday x hour call heatmap, kept in
//! `~/Library/Application Support/Qwen4 MLX/usage.json`.

use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Endpoint groups for the call chart, in display order.
pub const ENDPOINT_GROUPS: [&str; 4] = ["OpenAI Chat", "Anthropic", "Responses", "本地对话"];

/// Days of history kept on disk.
const KEEP_DAYS: usize = 400;

/// Calls kept in memory and in `calls.jsonl`.
pub const CALL_HISTORY: usize = 5000;

fn support_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("Library/Application Support/Qwen4 MLX")
}

/// `calls.jsonl`: one [`RequestLog`](crate::server::RequestLog) per line, oldest first.
pub fn calls_path() -> PathBuf {
    support_dir().join("calls.jsonl")
}

/// The last [`CALL_HISTORY`] persisted calls, newest first (unreadable lines are skipped).
pub fn load_calls() -> VecDeque<crate::server::RequestLog> {
    let Ok(text) = std::fs::read_to_string(calls_path()) else {
        return VecDeque::new();
    };
    let mut out: VecDeque<crate::server::RequestLog> = VecDeque::new();
    for line in text.lines() {
        if let Ok(log) = serde_json::from_str(line) {
            if out.len() == CALL_HISTORY {
                out.pop_back();
            }
            out.push_front(log);
        }
    }
    out
}

/// Appends `new` (oldest first) to `calls.jsonl`. Once the file holds about twice the history,
/// rewrites it from `all` (newest first, as kept in memory).
pub fn append_calls<'a>(
    new: impl Iterator<Item = &'a crate::server::RequestLog>,
    all: &VecDeque<crate::server::RequestLog>,
) {
    let p = calls_path();
    let _ = std::fs::create_dir_all(support_dir());
    let mut buf = String::new();
    for log in new {
        if let Ok(line) = serde_json::to_string(log) {
            buf.push_str(&line);
            buf.push('\n');
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = f.write_all(buf.as_bytes());
    }
    // ~400 bytes a line: compact past roughly 2x CALL_HISTORY lines.
    if std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) > (CALL_HISTORY * 800) as u64 {
        let mut text = String::new();
        for log in all.iter().rev() {
            if let Ok(line) = serde_json::to_string(log) {
                text.push_str(&line);
                text.push('\n');
            }
        }
        let tmp = p.with_extension("jsonl.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(tmp, p);
        }
    }
}

/// Maps a job's endpoint label (e.g. `POST /v1/messages`) to an index into [`ENDPOINT_GROUPS`].
pub fn endpoint_group(endpoint: &str) -> usize {
    if endpoint.contains("/messages") {
        1
    } else if endpoint.contains("/responses") {
        2
    } else if endpoint.contains("Playground") {
        3
    } else {
        0
    }
}

/// A Unix timestamp in local time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    /// 1-12
    pub month: u32,
    /// 1-31
    pub day: u32,
    /// 0 = Monday … 6 = Sunday
    pub weekday: usize,
    /// 0-23
    pub hour: usize,
    /// 0-59
    pub minute: u32,
    /// 0-60
    pub second: u32,
}

impl LocalTime {
    pub fn at(ts: u64) -> Self {
        let t = ts as libc::time_t;
        // SAFETY: `localtime_r` only writes the `tm` we pass it.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        unsafe { libc::localtime_r(&t, &mut tm) };
        Self {
            year: tm.tm_year + 1900,
            month: (tm.tm_mon + 1) as u32,
            day: tm.tm_mday as u32,
            weekday: ((tm.tm_wday + 6) % 7) as usize,
            hour: tm.tm_hour.clamp(0, 23) as usize,
            minute: tm.tm_min.clamp(0, 59) as u32,
            second: tm.tm_sec.clamp(0, 60) as u32,
        }
    }

    pub fn now() -> Self {
        Self::at(now_ts())
    }

    /// `YYYY-MM-DD`, which sorts in date order.
    pub fn day_key(&self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

pub fn now_ts() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Totals for one day (or summed over a range of days).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DayUsage {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub errors: u64,
    /// Prompt tokens, cached ones included.
    #[serde(default)]
    pub input_tokens: u64,
    /// Prompt tokens served from the RAM / SSD prefix cache.
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub ttft_ms_sum: f64,
}

impl DayUsage {
    fn add(&mut self, o: &DayUsage) {
        self.requests += o.requests;
        self.errors += o.errors;
        self.input_tokens += o.input_tokens;
        self.cached_tokens += o.cached_tokens;
        self.output_tokens += o.output_tokens;
        self.ttft_ms_sum += o.ttft_ms_sum;
    }

    /// Requests that ended in an error, 0-1.
    pub fn error_rate(&self) -> f64 {
        let all = self.requests + self.errors;
        if all == 0 { 0.0 } else { self.errors as f64 / all as f64 }
    }

    /// Prompt tokens served from cache, 0-1.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.input_tokens == 0 { 0.0 } else { self.cached_tokens as f64 / self.input_tokens as f64 }
    }

    /// Mean time to first token over successful requests, ms.
    pub fn avg_ttft_ms(&self) -> f64 {
        if self.requests == 0 { 0.0 } else { self.ttft_ms_sum / self.requests as f64 }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UsageBook {
    /// Keyed by [`LocalTime::day_key`].
    #[serde(default)]
    pub days: BTreeMap<String, DayUsage>,
    /// Calls by local weekday x hour, `[weekday * 24 + hour]` (168 cells).
    #[serde(default)]
    pub heat: Vec<u32>,
    /// Calls per [`ENDPOINT_GROUPS`] entry: `[succeeded, failed]`.
    #[serde(default)]
    pub endpoints: Vec<[u64; 2]>,
    /// Bumped on every change, so the UI knows when to save.
    #[serde(skip)]
    pub revision: u64,
}

impl UsageBook {
    pub fn path() -> PathBuf {
        support_dir().join("usage.json")
    }

    pub fn load() -> Self {
        let mut book: UsageBook = std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        book.normalize();
        book
    }

    pub fn save(&self) {
        let p = Self::path();
        let _ = std::fs::create_dir_all(support_dir());
        if let Ok(json) = serde_json::to_string(self) {
            let tmp = p.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(tmp, p);
            }
        }
    }

    fn normalize(&mut self) {
        self.heat.resize(168, 0);
        self.endpoints.resize(ENDPOINT_GROUPS.len(), [0, 0]);
    }

    /// Records one finished request at `ts`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        ts: u64,
        endpoint: &str,
        ok: bool,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        ttft_ms: f64,
    ) {
        self.normalize();
        let lt = LocalTime::at(ts);
        let d = self.days.entry(lt.day_key()).or_default();
        if ok {
            d.requests += 1;
            d.input_tokens += input_tokens as u64;
            d.cached_tokens += cached_tokens as u64;
            d.output_tokens += output_tokens as u64;
            d.ttft_ms_sum += ttft_ms;
        } else {
            d.errors += 1;
        }
        let cell = &mut self.heat[lt.weekday * 24 + lt.hour];
        *cell = cell.saturating_add(1);
        self.endpoints[endpoint_group(endpoint)][usize::from(!ok)] += 1;
        while self.days.len() > KEEP_DAYS {
            let oldest = self.days.keys().next().cloned().unwrap();
            self.days.remove(&oldest);
        }
        self.revision += 1;
    }

    /// Totals over day keys in `from..=to`.
    pub fn sum(&self, from: &str, to: &str) -> DayUsage {
        let mut t = DayUsage::default();
        for d in self.days.range(from.to_string()..=to.to_string()).map(|(_, d)| d) {
            t.add(d);
        }
        t
    }

    pub fn today(&self) -> DayUsage {
        let k = LocalTime::now().day_key();
        self.days.get(&k).copied().unwrap_or_default()
    }

    /// The last `n` days ending today, oldest first, as `(LocalTime, totals)`.
    pub fn last_days(&self, n: usize) -> Vec<(LocalTime, DayUsage)> {
        // Step back from today's noon so DST changes never skip or repeat a day.
        let now = now_ts();
        let lt = LocalTime::at(now);
        let noon = now as i64 - (lt.hour as i64 - 12) * 3600;
        (0..n)
            .rev()
            .map(|i| {
                let day = LocalTime::at((noon - i as i64 * 86_400).max(0) as u64);
                (day, self.days.get(&day.day_key()).copied().unwrap_or_default())
            })
            .collect()
    }

    /// Totals for a calendar month.
    pub fn month(&self, year: i32, month: u32) -> DayUsage {
        self.sum(&format!("{year:04}-{month:02}-01"), &format!("{year:04}-{month:02}-31"))
    }

    /// Totals for the last `n` days ending today.
    pub fn recent(&self, n: usize) -> DayUsage {
        let days = self.last_days(n);
        match (days.first(), days.last()) {
            (Some((a, _)), Some((b, _))) => self.sum(&a.day_key(), &b.day_key()),
            _ => DayUsage::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_sums_by_day_and_month() {
        let mut b = UsageBook::default();
        let ts = now_ts();
        b.record(ts, "POST /v1/messages", true, 1000, 400, 50, 120.0);
        b.record(ts, "POST /v1/chat/completions", false, 0, 0, 0, 0.0);
        let today = b.today();
        assert_eq!((today.requests, today.errors, today.input_tokens, today.output_tokens), (1, 1, 1000, 50));
        assert!((today.cache_hit_rate() - 0.4).abs() < 1e-9);
        assert!((today.error_rate() - 0.5).abs() < 1e-9);
        let lt = LocalTime::at(ts);
        assert_eq!(b.month(lt.year, lt.month), today);
        assert_eq!(b.recent(7), today);
        assert_eq!(b.endpoints[1], [1, 0]);
        assert_eq!(b.endpoints[0], [0, 1]);
        assert_eq!(b.heat.iter().sum::<u32>(), 2);
        let days = b.last_days(30);
        assert_eq!(days.len(), 30);
        assert_eq!(days.last().unwrap().1, today);
    }

    #[test]
    fn call_records_round_trip_and_tolerate_missing_fields() {
        let log = crate::server::RequestLog {
            timestamp: 1_765_000_000,
            endpoint: "POST /v1/messages".into(),
            prompt_tokens: 1200,
            cached_tokens: 800,
            cache_tier: crate::engine::CacheTier::ColdSsd,
            ttft_ms: 210.0,
            total_ms: 4100.0,
            finish: "stop".into(),
            ..Default::default()
        };
        let line = serde_json::to_string(&log).unwrap();
        let back: crate::server::RequestLog = serde_json::from_str(&line).unwrap();
        assert_eq!((back.cached_tokens, back.cache_tier, back.finish.as_str()), (800, crate::engine::CacheTier::ColdSsd, "stop"));
        let old: crate::server::RequestLog = serde_json::from_str(r#"{"timestamp":5,"endpoint":"UI Playground"}"#).unwrap();
        assert_eq!((old.timestamp, old.total_ms, old.error), (5, 0.0, None));
    }
}
