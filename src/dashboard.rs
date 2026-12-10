//! Overview dashboard: KPI cards, period usage tiles and painter-drawn charts (30-day token
//! columns, decode-speed line, per-endpoint calls, weekday x hour heatmap).
//!
//! Colors follow the dataviz reference palette: series slots 1-3 (blue, orange, aqua) for
//! data, the status "critical" red only for failed calls (always with an icon and label), and
//! the blue sequential ramp for the heatmap. Text always uses theme inks, never series colors.

use cpui::{
    Align, Color, ColorStop, Corners, FillRule, Font, GradientShape, IconName, LineCap, LineJoin, Painter, Path,
    Rect, Sizing, Sort, StrokeStyle, Style, TableColumn, Theme, Tone, Ui,
};

use crate::engine::CacheTier;
use crate::server::{RequestLog, Telemetry};
use crate::usage::{CALL_HISTORY, DayUsage, ENDPOINT_GROUPS, LocalTime, endpoint_group};

#[derive(Clone, Copy)]
struct Pal {
    s1: Color,
    s2: Color,
    s3: Color,
    critical: Color,
    /// Sequential blue, low -> high magnitude for the current mode.
    seq: [Color; 6],
    ink: Color,
    ink2: Color,
    grid: Color,
    surface: Color,
    empty: Color,
}

fn pal(t: &Theme) -> Pal {
    let dark = t.is_dark();
    let (s1, s2, s3) = if dark {
        (Color::hex(0x338ced), Color::hex(0xe76624), Color::hex(0x00a888))
    } else {
        (Color::hex(0x257de0), Color::hex(0xf47230), Color::hex(0x00b894))
    };
    let seq = if dark {
        [0x0f4a96, 0x1b64be, 0x257de0, 0x519ced, 0x84b9f3, 0xb6d5f8].map(Color::hex)
    } else {
        [0xcce3fd, 0x9dc8f7, 0x6aabf1, 0x338ced, 0x2370cd, 0x1757ac].map(Color::hex)
    };
    Pal {
        s1,
        s2,
        s3,
        critical: Color::hex(0xdc3c3d),
        seq,
        ink: t.foreground,
        ink2: t.muted_foreground,
        grid: t.border,
        surface: t.surface,
        empty: t.muted,
    }
}

// ---------------------------------------------------------------------------------------------
// Number formatting

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// 1,234 under 10,000; 12.3K / 4.2M / 1.1B above.
fn compact(v: f64) -> String {
    let v = v.max(0.0);
    let (x, unit) = if v < 10_000.0 {
        return thousands(v.round() as u64);
    } else if v < 1e6 {
        (v / 1e3, "K")
    } else if v < 1e9 {
        (v / 1e6, "M")
    } else {
        (v / 1e9, "B")
    };
    let s = if x >= 100.0 { format!("{x:.0}") } else { format!("{x:.1}") };
    format!("{}{unit}", s.trim_end_matches(".0"))
}

fn pct(f: f64) -> String {
    if f <= 0.0 {
        "0%".into()
    } else if f < 0.1 {
        format!("{:.1}%", f * 100.0)
    } else {
        format!("{:.0}%", f * 100.0)
    }
}

fn ms(v: f64) -> String {
    if v >= 1000.0 { format!("{:.2} s", v / 1000.0) } else { format!("{v:.0} ms") }
}

/// A clean axis maximum and step (3-5 ticks) covering `v`.
fn nice_axis(v: f64) -> (f64, f64) {
    if v <= 0.0 {
        return (4.0, 1.0);
    }
    let raw = v / 4.0;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let max = (v / step).ceil() * step;
    (max, step)
}

// ---------------------------------------------------------------------------------------------
// Small painter helpers

const AXIS: Font = Font::ui(11.0);

fn dot(p: &mut Painter<'_>, (x, y): (f32, f32), r: f32, color: Color, ring: Color) {
    p.rounded(Rect::new(x - r - 2.0, y - r - 2.0, 2.0 * (r + 2.0), 2.0 * (r + 2.0)), r + 2.0, ring);
    p.rounded(Rect::new(x - r, y - r, 2.0 * r, 2.0 * r), r, color);
}

fn top_rounded(r: f32) -> Corners {
    Corners { top_left: r, top_right: r, bottom_right: 0.0, bottom_left: 0.0 }
}

fn right_rounded(r: f32) -> Corners {
    Corners { top_left: 0.0, top_right: r, bottom_right: r, bottom_left: 0.0 }
}

fn empty_note(p: &mut Painter<'_>, c: &Pal, text: &str) {
    let (w, h) = p.size();
    let f = Font::ui(12.0);
    let tw = p.measure(f, text);
    p.text(f, ((w - tw) / 2.0, h / 2.0 - 8.0), text, c.ink2);
}

/// Local pointer position inside the canvas being painted, when it is hovered.
fn local_pointer(p: &Painter<'_>, ptr: Option<(f32, f32)>) -> Option<(f32, f32)> {
    let r = p.response();
    if !r.hovered() {
        return None;
    }
    let rect = r.rect();
    ptr.map(|(x, y)| (x - rect.x, y - rect.y))
}

/// Y gridlines + tick labels for a 0..max axis; returns the left plot edge.
fn y_axis(p: &mut Painter<'_>, c: &Pal, max: f64, step: f64, top: f32, bottom: f32, fmt: impl Fn(f64) -> String) -> f32 {
    let (w, _) = p.size();
    if max <= 0.0 {
        p.line((0.0, bottom), (w, bottom), 1.0, c.grid);
        return 0.0;
    }
    let mut labels = Vec::new();
    let mut v = 0.0;
    while v <= max + step * 0.01 {
        labels.push((v, fmt(v)));
        v += step;
    }
    let left = labels.iter().map(|(_, s)| p.measure(AXIS, s)).fold(0.0, f32::max) + 8.0;
    for (v, s) in &labels {
        let y = bottom - (*v / max) as f32 * (bottom - top);
        p.line((left, y), (w, y), 1.0, c.grid);
        let tw = p.measure(AXIS, s);
        p.text(AXIS, (left - 6.0 - tw, y - 7.0), s, c.ink2);
    }
    left
}

// ---------------------------------------------------------------------------------------------
// Layout pieces

fn card_style(theme: &Theme) -> Style {
    Style::column()
        .w_fill()
        .p(14)
        .gap(8)
        .bg(theme.surface)
        .border(1, theme.border)
        .rounded(theme.radius_lg)
        .shadow(12, 2, theme.shadow)
}

fn icon_chip(ui: &mut Ui<'_>, theme: &Theme, icon: IconName) {
    let (bg, fg) = (theme.accent.alpha(0.12), theme.accent);
    ui.canvas(28, 28).paint(move |p| {
        p.rounded(Rect::new(0.0, 0.0, 28.0, 28.0), 8.0, bg);
        p.icon(icon, Rect::new(6.0, 6.0, 16.0, 16.0), fg);
    });
}

/// Sparkline in the de-emphasis ink with the latest point in the accent (empty: a baseline).
fn sparkline(ui: &mut Ui<'_>, theme: &Theme, values: &[f64]) {
    let c = pal(theme);
    let accent = theme.accent;
    let values = values.to_vec();
    ui.canvas(Sizing::FILL, 30).paint(move |p| {
        let (w, h) = p.size();
        let (top, bottom) = (5.0, h - 5.0);
        if values.len() < 2 || values.iter().all(|&v| v == 0.0) {
            p.line((0.0, bottom), (w, bottom), 1.0, c.grid);
            if values.len() == 1 && values[0] > 0.0 {
                dot(p, (w - 5.0, bottom), 3.0, accent, c.surface);
            }
            return;
        }
        let max = values.iter().cloned().fold(f64::MIN, f64::max);
        let min = values.iter().cloned().fold(f64::MAX, f64::min);
        let span = if (max - min).abs() < 1e-9 { 1.0 } else { max - min };
        let n = values.len();
        let pts: Vec<(f32, f32)> = values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let x = 4.0 + i as f32 / (n - 1) as f32 * (w - 8.0);
                let y = bottom - ((v - min) / span) as f32 * (bottom - top);
                (x, y)
            })
            .collect();
        let mut path = Path::new();
        path.move_to(pts[0].0, pts[0].1);
        for &(x, y) in &pts[1..] {
            path.line_to(x, y);
        }
        p.stroke_path(&path, StrokeStyle::new(1.5).cap(LineCap::Round).join(LineJoin::Round), c.ink2.alpha(0.55));
        dot(p, *pts.last().unwrap(), 3.0, accent, c.surface);
    });
}

#[allow(clippy::too_many_arguments)]
fn kpi_card(ui: &mut Ui<'_>, theme: &Theme, icon: IconName, label: &str, value: String, sub: String, spark: &[f64]) {
    ui.container(card_style(theme).self_stretch().gap(6)).children(|ui| {
        ui.row().w_fill().items_center().gap(8).children(|ui| {
            icon_chip(ui, theme, icon);
            ui.text(label).text_sm().text_color(theme.muted_foreground).truncate();
        });
        ui.heading(value).truncate();
        ui.text(sub).text_sm().text_color(theme.muted_foreground).truncate();
        sparkline(ui, theme, spark);
    });
}

/// Successful requests, oldest first, at most `n`.
fn recent_ok(snap: &Telemetry, n: usize) -> Vec<&RequestLog> {
    let mut v: Vec<&RequestLog> = snap.logs.iter().filter(|l| l.error.is_none()).take(n).collect();
    v.reverse();
    v
}

/// The four equal-height KPI cards: TTFT, decode speed, cache hit rate, requests / errors.
pub fn kpi_row(ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
    let recent = recent_ok(snap, 16);
    let today = snap.usage.today();
    let last = recent.last().copied();

    ui.grid_cols(4).w_fill().gap(12).children(|ui| {
        // 1. Time to first token
        let ttft: Vec<f64> = recent.iter().map(|l| l.ttft_ms).collect();
        kpi_card(
            ui,
            &theme,
            IconName::Timer,
            "首字延迟",
            last.map_or("--".into(), |l| ms(l.ttft_ms)),
            match last {
                Some(l) => format!("均值 {} · 预填充 {}/s", ms(today.avg_ttft_ms()), compact(l.prefill_tps)),
                None => "等待第一个请求".into(),
            },
            &ttft,
        );

        // 2. Decode speed
        let tps: Vec<f64> = recent.iter().map(|l| l.decode_tps).collect();
        kpi_card(
            ui,
            &theme,
            IconName::Zap,
            "解码速度",
            last.map_or("-- tok/s".into(), |l| format!("{:.1} tok/s", l.decode_tps)),
            match last {
                Some(l) => format!("{:.2} tok/step · {}", l.tokens_per_step, snap.spec_mode.label_zh()),
                None => snap.spec_mode.label_zh().into(),
            },
            &tps,
        );

        // 3. Prefix-cache hit rate (share of today's prompt tokens served from RAM / SSD)
        let hits: Vec<f64> = recent
            .iter()
            .filter(|l| l.prompt_tokens > 0)
            .map(|l| l.cached_tokens as f64 / l.prompt_tokens as f64)
            .collect();
        let tier = match snap.last_cache_tier {
            CacheTier::HotRam => "RAM",
            CacheTier::ColdSsd => "SSD",
            CacheTier::None => "未命中",
        };
        kpi_card(
            ui,
            &theme,
            IconName::Database,
            "今日缓存命中",
            if today.input_tokens > 0 { pct(today.cache_hit_rate()) } else { "--".into() },
            if today.input_tokens > 0 {
                format!("{} / {} tokens · {tier}", compact(today.cached_tokens as f64), compact(today.input_tokens as f64))
            } else {
                format!("RAM {}/{} 槽 · SSD {} 快照", snap.active_cache_slots, snap.cache_slots, snap.ssd_entries)
            },
            &hits,
        );

        // 4. Requests today + error rate
        let daily: Vec<f64> = snap.usage.last_days(14).iter().map(|(_, d)| (d.requests + d.errors) as f64).collect();
        let status = snap.active_endpoint.clone().unwrap_or_else(|| "空闲待命".into());
        kpi_card(
            ui,
            &theme,
            IconName::Server,
            "今日请求",
            thousands(today.requests + today.errors),
            format!("错误率 {} · {status}", pct(today.error_rate())),
            &daily,
        );
    });
}

fn period_tile(ui: &mut Ui<'_>, theme: &Theme, label: &str, d: &DayUsage) {
    ui.container(
        Style::column()
            .w_fill()
            .self_stretch()
            .p(12)
            .gap(4)
            .bg(theme.background)
            .border(1, theme.border)
            .rounded(theme.radius),
    )
    .children(|ui| {
        ui.text(label).text_sm().text_color(theme.muted_foreground).truncate();
        ui.row().items_center().gap(6).children(|ui| {
            ui.heading(compact((d.input_tokens + d.output_tokens) as f64));
            ui.text("tokens").text_sm().text_color(theme.muted_foreground);
        });
        ui.text(format!("输入 {} · 输出 {}", compact(d.input_tokens as f64), compact(d.output_tokens as f64)))
            .text_sm()
            .truncate();
        ui.text(format!("{} 次请求 · 命中率 {}", thousands(d.requests + d.errors), pct(d.cache_hit_rate())))
        .text_sm()
        .text_color(theme.muted_foreground)
        .truncate();
    });
}

fn chart_card(ui: &mut Ui<'_>, theme: &Theme, span: u32, title: &str, subtitle: &str, body: impl FnOnce(&mut Ui<'_>)) {
    ui.container(card_style(theme).self_stretch().col_span(span).gap(10)).children(|ui| {
        ui.column().w_fill().gap(2).children(|ui| {
            ui.text(title).font_semibold();
            ui.text(subtitle).text_sm().text_color(theme.muted_foreground).truncate();
        });
        body(ui);
    });
}

fn legend(ui: &mut Ui<'_>, theme: &Theme, items: &[(Color, &str, Option<IconName>)]) {
    let ink2 = theme.muted_foreground;
    ui.row().gap(14).items_center().children(|ui| {
        for &(color, name, icon) in items {
            ui.row().gap(6).items_center().children(|ui| {
                ui.canvas(10, 10).paint(move |p| p.rounded(Rect::new(0.0, 0.0, 10.0, 10.0), 3.0, color));
                if let Some(icon) = icon {
                    ui.canvas(12, 12).paint(move |p| p.icon(icon, Rect::new(0.0, 0.0, 12.0, 12.0), ink2));
                }
                ui.text(name).text_sm().text_color(ink2);
            });
        }
    });
}

/// Period usage tiles plus the chart grid.
pub fn usage_section(ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) {
    let now = LocalTime::now();
    let (py, pm) = if now.month == 1 { (now.year - 1, 12) } else { (now.year, now.month - 1) };
    let periods: [(String, DayUsage); 4] = [
        ("今日".into(), snap.usage.today()),
        ("近 7 天".into(), snap.usage.recent(7)),
        (format!("本月（{} 月）", now.month), snap.usage.month(now.year, now.month)),
        (format!("上月（{pm} 月）"), snap.usage.month(py, pm)),
    ];

    ui.container(card_style(&theme).gap(10)).children(|ui| {
        ui.row().w_fill().items_center().gap(8).children(|ui| {
            ui.text("Token 用量").font_semibold();
            ui.spacer();
            ui.text("输入含缓存命中部分 · 本机统计，保存在 usage.json").text_sm().text_color(theme.muted_foreground);
        });
        ui.grid_cols(4).w_fill().gap(10).children(|ui| {
            for (label, d) in &periods {
                period_tile(ui, &theme, label, d);
            }
        });
    });

    ui.grid_cols(2).w_fill().gap(12).children(|ui| {
        let c = pal(&theme);
        chart_card(ui, &theme, 2, "近 30 天每日 Token 用量", "按天堆叠：新输入 / 缓存命中输入 / 输出", |ui| {
            legend(ui, &theme, &[(c.s1, "新输入", None), (c.s2, "缓存命中输入", None), (c.s3, "输出", None)]);
            daily_tokens_chart(ui, &theme, &snap.usage.last_days(30));
        });
        chart_card(ui, &theme, 1, "解码速度", "最近 32 次成功请求，tok/s", |ui| {
            decode_line_chart(ui, &theme, &recent_ok(snap, 32));
        });
        chart_card(ui, &theme, 1, "接口调用分布", "累计调用次数，按接口", |ui| {
            legend(ui, &theme, &[(c.s1, "成功", None), (c.critical, "失败", Some(IconName::Error))]);
            endpoint_bars(ui, &theme, &snap.usage.endpoints);
        });
        chart_card(ui, &theme, 2, "调用热力", "累计调用次数，按本地时间的星期 × 小时", |ui| {
            heatmap(ui, &theme, &snap.usage.heat);
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Charts

fn daily_tokens_chart(ui: &mut Ui<'_>, theme: &Theme, days: &[(LocalTime, DayUsage)]) {
    let c = pal(theme);
    let ptr = ui.pointer();
    let mut tip: Option<String> = None;
    let resp = ui.canvas(Sizing::FILL, 190).paint(|p| {
        let (w, h) = p.size();
        let (top, bottom) = (8.0, h - 20.0);
        let max_v = days.iter().map(|(_, d)| (d.input_tokens + d.output_tokens) as f64).fold(0.0, f64::max);
        let (max, step) = nice_axis(max_v);
        let left = y_axis(p, &c, if max_v > 0.0 { max } else { 0.0 }, step, top, bottom, compact);
        if max_v == 0.0 {
            empty_note(p, &c, "暂无用量 · 发起请求后显示");
        }
        let n = days.len().max(1);
        let slot = (w - left - 4.0) / n as f32;
        let bw = (slot * 0.62).clamp(3.0, 24.0);
        let hover = local_pointer(p, ptr)
            .filter(|&(x, y)| x >= left && y <= bottom)
            .map(|(x, _)| (((x - left) / slot) as usize).min(n - 1));
        if let Some(i) = hover {
            p.rect(Rect::new(left + i as f32 * slot, top, slot, bottom - top), c.empty.alpha(0.6));
        }
        let scale = |v: f64| (v / max) as f32 * (bottom - top);
        for (i, (day, d)) in days.iter().enumerate() {
            let x = left + i as f32 * slot + (slot - bw) / 2.0;
            let segs = [
                (d.input_tokens.saturating_sub(d.cached_tokens) as f64, c.s1),
                (d.cached_tokens as f64, c.s2),
                (d.output_tokens as f64, c.s3),
            ];
            let last_nonzero = segs.iter().rposition(|(v, _)| *v > 0.0);
            let mut y = bottom;
            for (k, (v, color)) in segs.iter().enumerate() {
                let hgt = scale(*v);
                if hgt <= 0.0 {
                    continue;
                }
                let gap = if y < bottom { 2.0 } else { 0.0 };
                let seg_h = (hgt - gap).max(1.0);
                let r = if Some(k) == last_nonzero { top_rounded(bw.min(8.0) / 2.0) } else { Corners::all(0.0) };
                p.rounded(Rect::new(x, y - gap - seg_h, bw, seg_h), r, *color);
                y -= hgt;
            }
            if i % 5 == 0 || i + 1 == days.len() {
                let s = format!("{}/{}", day.month, day.day);
                let tw = p.measure(AXIS, &s);
                p.text(AXIS, (x + bw / 2.0 - tw / 2.0, bottom + 5.0), &s, c.ink2);
            }
        }
        if let Some(i) = hover {
            let (day, d) = &days[i];
            tip = Some(format!(
                "{} 月 {} 日\n新输入 {} · 缓存命中 {} · 输出 {}\n{} 次请求 · 错误 {}",
                day.month,
                day.day,
                compact(d.input_tokens.saturating_sub(d.cached_tokens) as f64),
                compact(d.cached_tokens as f64),
                compact(d.output_tokens as f64),
                thousands(d.requests),
                d.errors
            ));
        }
    });
    if let Some(t) = tip {
        ui.tooltip(&resp, t);
    }
}

fn decode_line_chart(ui: &mut Ui<'_>, theme: &Theme, logs: &[&RequestLog]) {
    let c = pal(theme);
    let ptr = ui.pointer();
    let mut tip: Option<String> = None;
    let resp = ui.canvas(Sizing::FILL, 170).paint(|p| {
        let (w, h) = p.size();
        let (top, bottom) = (10.0, h - 20.0);
        let max_v = logs.iter().map(|l| l.decode_tps).fold(0.0, f64::max);
        if logs.is_empty() {
            y_axis(p, &c, 0.0, 1.0, top, bottom, compact);
            empty_note(p, &c, "暂无请求 · 发起请求后显示");
            return;
        }
        let (max, step) = nice_axis(max_v.max(10.0));
        let left = y_axis(p, &c, max, step, top, bottom, |v| format!("{v:.0}"));
        // Room on the right for the end label.
        let label = format!("{:.1}", logs[logs.len() - 1].decode_tps);
        let right = w - p.measure(AXIS, &label) - 14.0;
        let n = logs.len();
        let x_of = |i: usize| if n == 1 { (left + right) / 2.0 } else { left + 6.0 + i as f32 / (n - 1) as f32 * (right - left - 6.0) };
        let y_of = |v: f64| bottom - (v / max) as f32 * (bottom - top);
        let pts: Vec<(f32, f32)> = logs.iter().enumerate().map(|(i, l)| (x_of(i), y_of(l.decode_tps))).collect();
        p.text(AXIS, (left, bottom + 5.0), "较早", c.ink2);
        let tw = p.measure(AXIS, "最新");
        p.text(AXIS, (right - tw, bottom + 5.0), "最新", c.ink2);
        if n > 1 {
            let mut area = Path::new();
            area.move_to(pts[0].0, bottom);
            for &(x, y) in &pts {
                area.line_to(x, y);
            }
            area.line_to(pts[n - 1].0, bottom).close();
            let wash = [ColorStop::new(c.s1.alpha(0.16), 0.0), ColorStop::new(c.s1.alpha(0.02), 1.0)];
            p.fill_path_gradient(&area, FillRule::NonZero, GradientShape::Linear(180.0), &wash, Rect::new(0.0, top, w, bottom - top));
            let mut line = Path::new();
            line.move_to(pts[0].0, pts[0].1);
            for &(x, y) in &pts[1..] {
                line.line_to(x, y);
            }
            p.stroke_path(&line, StrokeStyle::new(2.0).cap(LineCap::Round).join(LineJoin::Round), c.s1);
        }
        let hover = local_pointer(p, ptr).filter(|&(x, y)| x >= left && y <= bottom).map(|(x, _)| {
            (0..n).min_by(|&a, &b| (x_of(a) - x).abs().total_cmp(&(x_of(b) - x).abs())).unwrap()
        });
        let end = pts[n - 1];
        // Selective direct label: the latest value at the line end.
        p.text(AXIS, (end.0 + 8.0, end.1 - 7.0), &label, c.ink);
        if let Some(i) = hover {
            p.line((pts[i].0, top), (pts[i].0, bottom), 1.0, c.ink2.alpha(0.5));
            dot(p, pts[i], 4.0, c.s1, c.surface);
            let l = logs[i];
            let lt = LocalTime::at(l.timestamp);
            tip = Some(format!(
                "{:.1} tok/s · {:.2} tok/step\n{} · {:02}:{:02}\n输入 {} · 输出 {} · 首字 {}",
                l.decode_tps,
                l.tokens_per_step,
                ENDPOINT_GROUPS[crate::usage::endpoint_group(&l.endpoint)],
                lt.hour,
                lt.minute,
                compact(l.prompt_tokens as f64),
                compact(l.gen_tokens as f64),
                ms(l.ttft_ms)
            ));
        }
        if hover != Some(n - 1) {
            dot(p, end, 4.0, c.s1, c.surface);
        }
    });
    if let Some(t) = tip {
        ui.tooltip(&resp, t);
    }
}

fn endpoint_bars(ui: &mut Ui<'_>, theme: &Theme, calls: &[[u64; 2]]) {
    let c = pal(theme);
    let ptr = ui.pointer();
    let mut tip: Option<String> = None;
    let resp = ui.canvas(Sizing::FILL, 146).paint(|p| {
        let (w, h) = p.size();
        let rows = ENDPOINT_GROUPS.len();
        let row_h = h / rows as f32;
        let bar_h = 16.0f32.min(row_h - 10.0);
        let label_w = ENDPOINT_GROUPS.iter().map(|s| p.measure(AXIS.weight(cpui::FontWeight(500)), s)).fold(0.0, f32::max) + 12.0;
        let max = calls.iter().map(|[a, b]| a + b).max().unwrap_or(0);
        let value_w = p.measure(AXIS, &thousands(max.max(1))) + 10.0;
        let plot_w = (w - label_w - value_w).max(10.0);
        let hover = local_pointer(p, ptr).map(|(_, y)| ((y / row_h) as usize).min(rows - 1));
        for (i, name) in ENDPOINT_GROUPS.iter().enumerate() {
            let [ok, err] = calls.get(i).copied().unwrap_or([0, 0]);
            let cy = i as f32 * row_h + row_h / 2.0;
            if hover == Some(i) {
                p.rounded(Rect::new(0.0, i as f32 * row_h + 2.0, w, row_h - 4.0), 6.0, c.empty.alpha(0.6));
            }
            p.text(AXIS.weight(cpui::FontWeight(500)), (0.0, cy - 7.0), name, c.ink);
            let total = ok + err;
            if total > 0 && max > 0 {
                let full = total as f32 / max as f32 * plot_w;
                let ok_w = ok as f32 / total as f32 * full;
                let err_w = full - ok_w;
                let y = cy - bar_h / 2.0;
                if ok > 0 {
                    let r = if err == 0 { right_rounded(4.0) } else { Corners::all(0.0) };
                    p.rounded(Rect::new(label_w, y, ok_w.max(2.0), bar_h), r, c.s1);
                }
                if err > 0 {
                    let gap = if ok > 0 { 2.0 } else { 0.0 };
                    p.rounded(Rect::new(label_w + ok_w + gap, y, (err_w - gap).max(2.0), bar_h), right_rounded(4.0), c.critical);
                }
                p.text(AXIS, (label_w + full + 6.0, cy - 7.0), &thousands(total), c.ink);
            } else {
                p.text(AXIS, (label_w + 6.0, cy - 7.0), "0", c.ink2);
            }
            if hover == Some(i) {
                tip = Some(format!(
                    "{name}\n成功 {} · 失败 {}（{}）",
                    thousands(ok),
                    thousands(err),
                    pct(if total == 0 { 0.0 } else { err as f64 / total as f64 })
                ));
            }
        }
    });
    if let Some(t) = tip {
        ui.tooltip(&resp, t);
    }
}

fn heatmap(ui: &mut Ui<'_>, theme: &Theme, heat: &[u32]) {
    const DAYS: [&str; 7] = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"];
    let c = pal(theme);
    let ptr = ui.pointer();
    let now = LocalTime::now();
    let mut tip: Option<String> = None;
    let resp = ui.canvas(Sizing::FILL, 186).paint(|p| {
        let (w, _) = p.size();
        let left = DAYS.iter().map(|s| p.measure(AXIS, s)).fold(0.0, f32::max) + 10.0;
        let legend_h = 22.0;
        let cell_w = (w - left) / 24.0;
        let cell_h = 20.0f32;
        let max = heat.iter().copied().max().unwrap_or(0);
        let hover = local_pointer(p, ptr).and_then(|(x, y)| {
            let (col, row) = (((x - left) / cell_w).floor(), (y / cell_h).floor());
            (x >= left && (0.0..24.0).contains(&col) && (0.0..7.0).contains(&row)).then_some((row as usize, col as usize))
        });
        for (d, name) in DAYS.iter().enumerate() {
            let y = d as f32 * cell_h;
            p.text(AXIS, (0.0, y + cell_h / 2.0 - 7.0), name, if d == now.weekday { c.ink } else { c.ink2 });
            for hr in 0..24 {
                let v = heat.get(d * 24 + hr).copied().unwrap_or(0);
                let color = if v == 0 || max == 0 {
                    c.empty
                } else {
                    let k = ((v as f64 / max as f64) * 6.0).ceil() as usize;
                    c.seq[k.clamp(1, 6) - 1]
                };
                let x = left + hr as f32 * cell_w;
                p.rounded(Rect::new(x + 1.0, y + 1.0, cell_w - 2.0, cell_h - 2.0), 3.0, color);
                if hover == Some((d, hr)) {
                    tip = Some(format!("{name} {hr:02}:00–{:02}:00 · {} 次调用", hr + 1, thousands(v as u64)));
                }
            }
        }
        if let Some((d, hr)) = hover {
            let x = left + hr as f32 * cell_w;
            let mut ring = Path::new();
            ring.rounded_rect(Rect::new(x + 0.5, d as f32 * cell_h + 0.5, cell_w - 1.0, cell_h - 1.0), 3.5);
            p.stroke_path(&ring, StrokeStyle::new(1.5), c.ink);
        }
        let y_hours = 7.0 * cell_h + 4.0;
        for hr in (0..24).step_by(3) {
            let s = format!("{hr}");
            let tw = p.measure(AXIS, &s);
            p.text(AXIS, (left + hr as f32 * cell_w + cell_w / 2.0 - tw / 2.0, y_hours), &s, c.ink2);
        }
        // Legend: 0, then the six ramp steps, "少 … 多".
        let ly = y_hours + legend_h - 2.0;
        let sw = 12.0;
        let mut x = w - (7.0 * (sw + 3.0)) - p.measure(AXIS, "多") - 8.0;
        let less_w = p.measure(AXIS, "少");
        p.text(AXIS, (x - less_w - 6.0, ly - 2.0), "少", c.ink2);
        for color in std::iter::once(c.empty).chain(c.seq) {
            p.rounded(Rect::new(x, ly, sw, sw), 3.0, color);
            x += sw + 3.0;
        }
        p.text(AXIS, (x + 3.0, ly - 2.0), "多", c.ink2);
        if max > 0 {
            p.text(AXIS, (left, ly - 2.0), &format!("单格最多 {} 次", thousands(max as u64)), c.ink2);
        } else {
            p.text(AXIS, (left, ly - 2.0), "暂无调用记录", c.ink2);
        }
    });
    if let Some(t) = tip {
        ui.tooltip(&resp, t);
    }
}

// ---------------------------------------------------------------------------------------------
// Tables: recent calls on the overview, and the paginated call / daily tables on the log page

/// Page sizes offered under the log tables.
pub const PAGE_SIZES: [usize; 4] = [10, 50, 100, 1000];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogView {
    #[default]
    Calls,
    Daily,
}

/// UI state of the log page.
#[derive(Clone, Debug)]
pub struct LogTableState {
    pub view: LogView,
    pub page: usize,
    pub page_size: usize,
    pub call_sort: Option<Sort>,
    pub day_sort: Option<Sort>,
}

impl Default for LogTableState {
    fn default() -> Self {
        Self { view: LogView::Calls, page: 0, page_size: 50, call_sort: None, day_sort: None }
    }
}

fn secs(ms_v: f64) -> String {
    if ms_v < 1000.0 { format!("{ms_v:.0} ms") } else { format!("{:.2} s", ms_v / 1000.0) }
}

/// `14:03:22` today, `12/09 14:03` on other days.
fn time_label(ts: u64, today: &LocalTime) -> String {
    let t = LocalTime::at(ts);
    if (t.year, t.month, t.day) == (today.year, today.month, today.day) {
        format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)
    } else if t.year == today.year {
        format!("{:02}/{:02} {:02}:{:02}", t.month, t.day, t.hour, t.minute)
    } else {
        format!("{}/{:02}/{:02}", t.year, t.month, t.day)
    }
}

fn tier_label(l: &RequestLog) -> &'static str {
    match l.cache_tier {
        CacheTier::HotRam => "RAM",
        CacheTier::ColdSsd => "SSD",
        CacheTier::None => "",
    }
}

/// Full detail of one call, for the row tooltip.
fn call_detail(l: &RequestLog) -> String {
    let t = LocalTime::at(l.timestamp);
    let head = format!(
        "{} · {}-{:02}-{:02} {:02}:{:02}:{:02}",
        l.endpoint, t.year, t.month, t.day, t.hour, t.minute, t.second
    );
    if let Some(e) = &l.error {
        return format!("{head}\n失败：{e}");
    }
    let cache = match l.cache_tier {
        CacheTier::HotRam => format!("缓存命中 {} · RAM", thousands(l.cached_tokens as u64)),
        CacheTier::ColdSsd => {
            format!("缓存命中 {} · SSD 恢复 {:.0} ms", thousands(l.cached_tokens as u64), l.ssd_restore_ms)
        }
        CacheTier::None => "未命中缓存".into(),
    };
    let mut drafts = Vec::new();
    for (name, a, d) in [
        ("SAM", l.sam_accepted, l.sam_drafted),
        ("DFlash2", l.dflash_accepted, l.dflash_drafted),
        ("MTP", l.mtp_accepted, l.mtp_drafted),
    ] {
        if d > 0 {
            drafts.push(format!("{name} {a}/{d}（{:.0}%）", 100.0 * a as f64 / d as f64));
        }
    }
    let finish = if l.finish.is_empty() { String::new() } else { format!(" · 结束 {}", l.finish) };
    let mut out = format!(
        "{head}\n输入 {}（{cache}）· 输出 {}{finish}\n首字 {} · 预填充 {} tok/s · 解码 {:.1} tok/s（{:.2} tok/step）",
        thousands(l.prompt_tokens as u64),
        thousands(l.gen_tokens as u64),
        ms(l.ttft_ms),
        thousands(l.prefill_tps as u64),
        l.decode_tps,
        l.tokens_per_step
    );
    if l.total_ms > 0.0 {
        out.push_str(&format!(" · 耗时 {}", secs(l.total_ms)));
    }
    if !drafts.is_empty() {
        out.push_str(&format!("\n草稿接受：{}", drafts.join(" · ")));
    }
    out
}

fn call_columns(sortable: bool) -> [TableColumn<'static>; 9] {
    let s = |c: TableColumn<'static>| if sortable { c.sortable() } else { c };
    [
        s(TableColumn::new("时间").w(88)),
        TableColumn::new("接口").w_fill(),
        TableColumn::new("状态").w(64),
        s(TableColumn::new("输入").w(64).align(Align::End)),
        s(TableColumn::new("缓存命中").w(80).align(Align::End)),
        s(TableColumn::new("输出").w(56).align(Align::End)),
        s(TableColumn::new("首字").w(68).align(Align::End)),
        s(TableColumn::new("tok/s").w(56).align(Align::End)),
        s(TableColumn::new("耗时").w(64).align(Align::End)),
    ]
}

fn call_key(l: &RequestLog, column: usize) -> f64 {
    match column {
        0 => l.timestamp as f64,
        3 => l.prompt_tokens as f64,
        4 => l.cached_tokens as f64,
        5 => l.gen_tokens as f64,
        6 => l.ttft_ms,
        7 => l.decode_tps,
        8 => l.total_ms,
        _ => 0.0,
    }
}

/// cpui's `TableRow` padding on each side of a row (its `COLUMN_GAP`).
const ROW_PAD_X: f32 = 12.0;

/// First cell of table row `i` with zebra striping: a row-tall box whose odd rows carry a
/// translucent stripe, placed behind the cell and stretched across the whole row (the table's
/// viewport clips what overhangs). The theme has no row-stripe option, so it is drawn here.
fn striped_first_cell(ui: &mut Ui<'_>, theme: &Theme, i: usize, text: String) {
    let row_h = theme.row_height;
    // A few percent of the ink, so it also shades the hover background drawn beneath it.
    let stripe = theme.foreground.alpha(if theme.is_dark() { 0.05 } else { 0.03 });
    ui.container(Style::row().w_fill().h(row_h).items_center()).children(|ui| {
        if i % 2 == 1 {
            ui.container(Style::row().absolute().top(0).bottom(0).left(-ROW_PAD_X).w(8000).bg(stripe))
                .children(|_| {});
        }
        ui.text(text).tabular_nums(true).truncate();
    });
}

fn status_badge(ui: &mut Ui<'_>, ok: bool) {
    if ok {
        ui.badge("成功").tone(Tone::Success).icon(IconName::Check);
    } else {
        ui.badge("失败").tone(Tone::Danger).icon(IconName::Error);
    }
}

/// Places a call table showing `rows` (indices into `logs`).
fn call_table(
    ui: &mut Ui<'_>,
    logs: &std::collections::VecDeque<RequestLog>,
    rows: &[usize],
    sort: Option<&mut Option<Sort>>,
    height: Sizing,
) {
    let today = LocalTime::now();
    let theme = ui.theme();
    let columns = call_columns(sort.is_some());
    let table = ui.table(&columns, rows.len()).h(height);
    let table = match sort {
        Some(s) => table.sort(s),
        None => table,
    };
    table.show(|row, i| {
        let l = &logs[rows[i]];
        row.cell(|ui| striped_first_cell(ui, &theme, i, time_label(l.timestamp, &today)));
        let group = ENDPOINT_GROUPS[endpoint_group(&l.endpoint)];
        match &l.error {
            None => {
                row.text(group);
            }
            Some(e) => {
                row.text(format!("{group} · {e}")).muted();
            }
        }
        let ok = l.error.is_none();
        row.cell(|ui| status_badge(ui, ok));
        if ok {
            row.text(thousands(l.prompt_tokens as u64)).tabular_nums(true);
            let hit = if l.prompt_tokens == 0 {
                "—".to_string()
            } else {
                let p = pct(l.cached_tokens as f64 / l.prompt_tokens as f64);
                match tier_label(l) {
                    "" => p,
                    t => format!("{p} {t}"),
                }
            };
            row.text(hit).tabular_nums(true);
            row.text(thousands(l.gen_tokens as u64)).tabular_nums(true);
            row.text(ms(l.ttft_ms)).tabular_nums(true);
            row.text(format!("{:.1}", l.decode_tps)).tabular_nums(true);
            row.text(if l.total_ms > 0.0 { secs(l.total_ms) } else { "—".into() }).tabular_nums(true);
        } else {
            for _ in 0..6 {
                row.text("—").muted();
            }
        }
        row.tooltip(call_detail(l));
    });
}

/// "最近调用" card for the overview: the latest 10 calls. Returns true when "查看全部" is clicked.
pub fn recent_calls_card(ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme) -> bool {
    const N: usize = 10;
    let mut view_all = false;
    ui.container(card_style(&theme).gap(10)).children(|ui| {
        ui.row().w_fill().items_center().gap(8).children(|ui| {
            ui.column().gap(2).children(|ui| {
                ui.text("最近调用").font_semibold();
                ui.text("最新 10 条 · 悬停一行查看明细").text_sm().text_color(theme.muted_foreground);
            });
            ui.spacer();
            if ui.button("查看全部").ghost().small().icon(IconName::ArrowRight).clicked() {
                view_all = true;
            }
        });
        if snap.logs.is_empty() {
            ui.column().w_fill().p(20).items_center().children(|ui| {
                ui.text("暂无调用 · 发送 OpenAI / Anthropic / Responses 请求后显示在这里")
                    .text_sm()
                    .text_color(theme.muted_foreground);
            });
        } else {
            let rows: Vec<usize> = (0..snap.logs.len().min(N)).collect();
            let h = (rows.len() as f32 + 1.0) * theme.row_height + 2.0;
            call_table(ui, &snap.logs, &rows, None, Sizing::from(h));
        }
    });
    view_all
}

fn day_columns() -> [TableColumn<'static>; 8] {
    [
        TableColumn::new("日期").w_fill().sortable(),
        TableColumn::new("请求").w(72).align(Align::End).sortable(),
        TableColumn::new("失败").w(64).align(Align::End).sortable(),
        TableColumn::new("错误率").w(72).align(Align::End).sortable(),
        TableColumn::new("输入 tokens").w(104).align(Align::End).sortable(),
        TableColumn::new("缓存命中率").w(92).align(Align::End).sortable(),
        TableColumn::new("输出 tokens").w(104).align(Align::End).sortable(),
        TableColumn::new("平均首字").w(88).align(Align::End).sortable(),
    ]
}

fn day_key(d: &DayUsage, column: usize) -> f64 {
    match column {
        1 => (d.requests + d.errors) as f64,
        2 => d.errors as f64,
        3 => d.error_rate(),
        4 => d.input_tokens as f64,
        5 => d.cache_hit_rate(),
        6 => d.output_tokens as f64,
        7 => d.avg_ttft_ms(),
        _ => 0.0,
    }
}

/// Page footer: range shown, page-size select, previous / next. Returns true when the size changed.
fn pager(ui: &mut Ui<'_>, theme: &Theme, total: usize, unit: &str, page: &mut usize, page_size: &mut usize) -> bool {
    let mut size_changed = false;
    let pages = total.div_ceil((*page_size).max(1)).max(1);
    *page = (*page).min(pages - 1);
    ui.row().w_fill().items_center().gap(8).children(|ui| {
        let from = *page * *page_size;
        let label = if total == 0 {
            format!("共 0 {unit}")
        } else {
            format!("第 {}–{} {unit}，共 {} {unit}", from + 1, (from + *page_size).min(total), thousands(total as u64))
        };
        ui.text(label).text_sm().text_color(theme.muted_foreground).tabular_nums(true);
        ui.spacer();
        ui.text("每页").text_sm().text_color(theme.muted_foreground);
        let options = PAGE_SIZES.map(|n| (n, format!("{n} {unit}")));
        if ui.select(page_size, &options).small().changed() {
            *page = 0;
            size_changed = true;
        }
        if ui
            .button("上一页")
            .icon(IconName::ChevronLeft)
            .outline()
            .small()
            .icon_only()
            .disabled(*page == 0)
            .tooltip("上一页")
            .clicked()
        {
            *page -= 1;
        }
        ui.text(format!("{} / {}", *page + 1, pages)).text_sm().tabular_nums(true);
        if ui
            .button("下一页")
            .icon(IconName::ChevronRight)
            .outline()
            .small()
            .icon_only()
            .disabled(*page + 1 >= pages)
            .tooltip("下一页")
            .clicked()
        {
            *page += 1;
        }
    });
    size_changed
}

/// The log page: paginated call table or daily summary. Returns true when the page size changed.
pub fn logs_page(ui: &mut Ui<'_>, snap: &Telemetry, theme: Theme, st: &mut LogTableState) -> bool {
    let mut size_changed = false;
    let prev_view = st.view;
    ui.row().w_fill().items_center().gap(12).children(|ui| {
        ui.column().gap(2).children(|ui| {
            ui.heading("调用记录");
            let sub = match st.view {
                LogView::Calls => format!("本机保存最近 {} 次调用 · 点击表头排序 · 悬停一行查看明细", thousands(CALL_HISTORY as u64)),
                LogView::Daily => "按本地日期汇总 · 输入含缓存命中部分 · 保存约 400 天".to_string(),
            };
            ui.text(sub).text_sm().text_color(theme.muted_foreground);
        });
        ui.spacer();
        ui.segmented(&mut st.view).small().children(|g| {
            g.item(LogView::Calls, "调用明细");
            g.item(LogView::Daily, "每日汇总");
        });
    });
    if st.view != prev_view {
        st.page = 0;
    }

    ui.container(card_style(&theme).h_fill().gap(10)).children(|ui| match st.view {
        LogView::Calls => {
            let logs = &snap.logs;
            if logs.is_empty() {
                ui.column().w_fill().h_fill().items_center().justify_center().children(|ui| {
                    ui.text("暂无调用记录。发送任意 OpenAI / Anthropic / Responses 请求后将实时显示在这里。")
                        .text_color(theme.muted_foreground);
                });
            }
            let mut order: Vec<usize> = (0..logs.len()).collect();
            if let Some(s) = st.call_sort {
                order.sort_by(|&a, &b| s.order(call_key(&logs[a], s.column).total_cmp(&call_key(&logs[b], s.column))));
            }
            let pages = order.len().div_ceil(st.page_size.max(1)).max(1);
            st.page = st.page.min(pages - 1);
            let from = st.page * st.page_size;
            let rows = &order[from.min(order.len())..(from + st.page_size).min(order.len())];
            if !logs.is_empty() {
                call_table(ui, logs, rows, Some(&mut st.call_sort), Sizing::FILL);
            }
            size_changed = pager(ui, &theme, logs.len(), "条", &mut st.page, &mut st.page_size);
        }
        LogView::Daily => {
            let days: Vec<(&String, &DayUsage)> =
                snap.usage.days.iter().rev().filter(|(_, d)| d.requests + d.errors > 0).collect();
            if days.is_empty() {
                ui.column().w_fill().h_fill().items_center().justify_center().children(|ui| {
                    ui.text("暂无用量记录。").text_color(theme.muted_foreground);
                });
            }
            let mut order: Vec<usize> = (0..days.len()).collect();
            if let Some(s) = st.day_sort {
                order.sort_by(|&a, &b| {
                    let o = if s.column == 0 {
                        days[a].0.cmp(days[b].0)
                    } else {
                        day_key(days[a].1, s.column).total_cmp(&day_key(days[b].1, s.column))
                    };
                    s.order(o)
                });
            }
            let pages = order.len().div_ceil(st.page_size.max(1)).max(1);
            st.page = st.page.min(pages - 1);
            let from = st.page * st.page_size;
            let rows = &order[from.min(order.len())..(from + st.page_size).min(order.len())];
            if !days.is_empty() {
                let columns = day_columns();
                ui.table(&columns, rows.len()).h_fill().sort(&mut st.day_sort).show(|row, i| {
                    let (key, d) = days[rows[i]];
                    row.cell(|ui| striped_first_cell(ui, &theme, i, key.clone()));
                    row.text(thousands(d.requests + d.errors)).tabular_nums(true);
                    if d.errors > 0 {
                        row.text(thousands(d.errors)).tabular_nums(true);
                    } else {
                        row.text("0").muted();
                    }
                    row.text(pct(d.error_rate())).tabular_nums(true);
                    row.text(compact(d.input_tokens as f64)).tabular_nums(true);
                    row.text(pct(d.cache_hit_rate())).tabular_nums(true);
                    row.text(compact(d.output_tokens as f64)).tabular_nums(true);
                    row.text(if d.requests > 0 { ms(d.avg_ttft_ms()) } else { "—".into() }).tabular_nums(true);
                    row.tooltip(format!(
                        "{key}\n成功 {} · 失败 {}\n输入 {}（缓存命中 {}）· 输出 {}",
                        thousands(d.requests),
                        thousands(d.errors),
                        thousands(d.input_tokens),
                        thousands(d.cached_tokens),
                        thousands(d.output_tokens)
                    ));
                });
            }
            size_changed = pager(ui, &theme, days.len(), "天", &mut st.page, &mut st.page_size);
        }
    });
    size_changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_numbers() {
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(compact(9_999.0), "9,999");
        assert_eq!(compact(12_340.0), "12.3K");
        assert_eq!(compact(4_200_000.0), "4.2M");
        assert_eq!(compact(150_000_000.0), "150M");
        assert_eq!(compact(2_000_000.0), "2M");
        assert_eq!(nice_axis(73.0), (80.0, 20.0));
        assert_eq!(nice_axis(10.0), (10.0, 5.0));
        assert_eq!(nice_axis(0.0), (4.0, 1.0));
        assert_eq!(pct(0.0), "0%");
        assert_eq!(pct(0.0123), "1.2%");
        assert_eq!(pct(0.64), "64%");
    }
}
