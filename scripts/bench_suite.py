#!/usr/bin/env python3
"""Reproducible benchmark & regression suite for QOM (Qwen 4 on MAC).

Covers:
  1. Single-turn throughput across 4 representative prompts (Rust code, Math, Chinese QA, Chinese prose)
     comparing `off`, `mtp`, `dflash2`, and `hybrid` (SAM + DFlash2 + MTP fallback), with the
     per-source draft split and each mode's gap to the `off` baseline.
  2. Multi-turn thinking-stripped regression (>2200 tokens on Turn 1 -> Turn 2 & Turn 3 follow-ups)
     asserting DFlash2 itself (not just the MTP fallback) still drafts after the snapshot rollback.
  3. Image turn + text follow-up in `--spec dflash2` mode (no MTP loaded), asserting DFlash2 still drafts
     on the follow-up. (The image-prefix session reset in `Engine::generate_with_kv` only runs when the
     whole previous turn re-encodes token-for-token, which a test cannot force; that line is covered by
     code review, not here.)
  4. Process memory footprint per mode (`top -stats mem`, includes Metal buffers).

Server logs go to --log-dir (default: a fresh temp directory) instead of an unread pipe.

Usage:
  python3 scripts/bench_suite.py [--model-dir PATH] [--bin PATH] [--temp 0.0]
                                 [--skip-single] [--skip-multiturn] [--log-dir DIR]
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import tempfile
import time
import urllib.request
import zlib

PROMPTS = [
    ("rust_code", "Write a clean Rust implementation of a generic thread-safe bounded ring buffer with push and pop methods."),
    ("math", "Solve step by step: prove that for every positive integer n, n^3 - n is divisible by 6, then compute the sum of the first 20 squares."),
    ("zh_qa", "请详细解释操作系统中的虚拟内存、多级页表和 TLB 是如何协同工作的。"),
    ("zh_prose", "请用散文笔法写一段描写江南梅雨季节老街巷清晨景象的文字，要求画面细腻、避免套话。"),
]


def http_json(port, path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def proc_mem_footprint(pid):
    """Returns macOS Activity-Monitor physical memory footprint (including Metal GPU buffers)."""
    out = subprocess.check_output(["top", "-l", "1", "-pid", str(pid), "-stats", "mem"], text=True)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    return lines[-1] if lines else "unknown"


def make_tiny_png():
    w, h = 64, 64
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(bytes([30, 60, 120]) * w)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


class Server:
    """One `qwen4 serve` process whose output goes to a log file (never an unread pipe)."""

    def __init__(self, args, name, spec, port, extra=None):
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        self.port = port
        self.log_path = os.path.join(args.log_dir, f"{name}.server.log")
        self.log = open(self.log_path, "w")
        cmd = [
            args.bin, "serve",
            "--model-dir", args.model_dir,
            "--port", str(port),
            "--spec", spec,
            "--ssd-cache-gb", "0",
            "--effort", "off",
        ] + (extra or [])
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                self.close()
                raise RuntimeError(f"server exited early ({name}):\n{self.tail()}")
            try:
                self.info = http_json(port, "/", timeout=2)
                return
            except Exception:
                time.sleep(0.4)
        self.close()
        raise RuntimeError(f"server timed out ({name}):\n{self.tail()}")

    def tail(self, n=20):
        with open(self.log_path, errors="replace") as f:
            return "".join(f.readlines()[-n:])

    def chat(self, payload, timeout=300):
        return http_json(self.port, "/v1/chat/completions", payload, timeout=timeout)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def split_note(t):
    """Per-source draft split from a response's `timings`."""
    parts = []
    for key, label in (("sam", "SAM"), ("dflash", "DFlash2"), ("mtp", "MTP")):
        if t.get(f"{key}_drafted", 0) > 0:
            parts.append(f"{label} {t[f'{key}_accepted']}/{t[f'{key}_drafted']}")
    return " | ".join(parts) if parts else "no drafts"


def has_dflash2(args):
    d = os.path.join(args.model_dir, "dflash2")
    return os.path.isfile(os.path.join(d, "config.json")) and os.path.isfile(os.path.join(d, "model.safetensors"))


def run_single_turn_bench(args):
    modes = [
        ("off", 18110, ["--no-vision", "--no-dflash2"]),
        ("mtp", 18111, ["--no-vision", "--no-dflash2", "--draft", "2"]),
        ("dflash2", 18112, ["--no-vision"]),
        ("hybrid", 18113, ["--no-vision"]),
    ]
    all_res = {}
    mem_map = {}
    for spec, port, extra in modes:
        with Server(args, spec, spec, port, extra) as srv:
            # Warm up Metal kernels
            srv.chat({
                "model": "qwen4", "temperature": args.temp, "max_tokens": 32,
                "messages": [{"role": "user", "content": "Count from 1 to 15."}],
            })
            res = {}
            for name, prompt in PROMPTS:
                r = srv.chat({
                    "model": "qwen4", "temperature": args.temp, "max_tokens": 256,
                    "messages": [{"role": "user", "content": prompt}],
                })
                t = r["timings"]
                tps = t["decode_tokens_per_second"]
                gen = r["usage"]["completion_tokens"]
                res[name] = tps
                print(f"  [{spec:8s}] {name:10s}: {tps:6.1f} tok/s | gen={gen:3d} | {split_note(t)}", flush=True)
            mem_map[spec] = proc_mem_footprint(srv.proc.pid)
            all_res[spec] = res
    print(f"\n=== Single-Turn Summary (temp={args.temp}, 256 tok; % = change vs off) ===")
    print(f"{'Prompt':12s} | {'Off':>8s} | {'MTP(d=2)':>15s} | {'DFlash2':>15s} | {'Hybrid':>15s}")
    for name, _ in PROMPTS:
        base = all_res["off"][name]
        cells = [f"{all_res[m][name]:6.1f} ({(all_res[m][name] / base - 1) * 100:+4.0f}%)" for m in ("mtp", "dflash2", "hybrid")]
        print(f"{name:12s} | {base:8.1f} | {cells[0]:>15s} | {cells[1]:>15s} | {cells[2]:>15s}")
    print("Actual process memory footprint (top mem):", mem_map, flush=True)


def run_multiturn_regression(args):
    print("\n=== Multi-Turn >2200 Token Regression (Hybrid SAM+DFlash2+MTP) ===", flush=True)
    want_df = has_dflash2(args)
    with Server(args, "multiturn", "hybrid", 18114, ["--no-vision"]) as srv:
        # Turn 1: thinking enabled (low), generate >2200 tokens (past DFlash2 2048 sliding window!)
        sys_msg = {"role": "system", "content": "You are a thorough systems programming assistant. Explain in rich detail with full code."}
        u1 = {"role": "user", "content": "Design a complete lock-free SPSC ring buffer and a multi-threaded work-stealing scheduler in Rust. Include full code, memory ordering proofs, and edge cases."}
        r1 = srv.chat({
            "model": "qwen4", "temperature": 0.0, "max_tokens": 2250, "reasoning_effort": "low",
            "messages": [sys_msg, u1],
        })
        c1 = r1["choices"][0]["message"]["content"] or ""
        t = r1["timings"]
        print(f"  Turn 1 (thinking, long): gen={r1['usage']['completion_tokens']} tok | decode={t['decode_tokens_per_second']:.1f} tok/s | {split_note(t)}", flush=True)

        # Turn 2: strip reasoning_content (just like Claude Code / Codex) -> forces a snapshot rollback
        u2 = {"role": "user", "content": "Now write unit tests for the ring buffer wrap-around and full/empty conditions in Rust."}
        msgs = [sys_msg, u1, {"role": "assistant", "content": c1}, u2]
        for turn, follow_up in ((2, "Add a benchmark using std::time::Instant to measure push/pop throughput."), (3, None)):
            r = srv.chat({"model": "qwen4", "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low", "messages": msgs})
            t = r["timings"]
            cached = r["usage"]["prompt_tokens_details"]["cached_tokens"]
            tps = t["decode_tokens_per_second"]
            print(f"  Turn {turn}:                  cached={cached} | decode={tps:.1f} tok/s | {split_note(t)}", flush=True)
            assert cached > 0, f"Turn {turn}: expected a cached prefix, got {cached}"
            assert t["draft_tokens"] > 0 and tps > 50.0, f"Turn {turn} lost speculative acceleration: {tps:.1f} tok/s, {split_note(t)}"
            if want_df:
                assert t["dflash_drafted"] > 0, f"Turn {turn}: DFlash2 stopped drafting (only {split_note(t)})"
            if follow_up:
                msgs += [{"role": "assistant", "content": r["choices"][0]["message"]["content"] or ""},
                         {"role": "user", "content": follow_up}]
        print("  Process memory footprint after multi-turn:", proc_mem_footprint(srv.proc.pid), flush=True)


def run_image_regression(args):
    print("\n=== Image Turn + Text Follow-Up (--spec dflash2, no MTP) ===", flush=True)
    if not has_dflash2(args):
        print("  skipped: no dflash2/ in the model directory", flush=True)
        return
    with Server(args, "image", "dflash2", 18115) as srv:
        if not srv.info.get("vision_cpu"):
            print("  skipped: no mmproj vision encoder loaded", flush=True)
            return
        b64 = base64.b64encode(make_tiny_png()).decode()
        u1 = {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What color is this image? Answer in one sentence."},
        ]}
        r1 = srv.chat({"model": "qwen4", "temperature": 0.0, "max_tokens": 64, "messages": [u1]})
        t = r1["timings"]
        print(f"  Image turn:     decode={t['decode_tokens_per_second']:.1f} tok/s | {split_note(t)}", flush=True)
        # Follow-up on the same conversation (it carries the image again, so it must not reuse a stale image KV).
        msgs = [u1, {"role": "assistant", "content": r1["choices"][0]["message"]["content"] or ""},
                {"role": "user", "content": "Now write a short Rust function that returns this color as an RGB tuple, with a doc comment."}]
        r2 = srv.chat({"model": "qwen4", "temperature": 0.0, "max_tokens": 128, "messages": msgs})
        t = r2["timings"]
        print(f"  Follow-up turn: decode={t['decode_tokens_per_second']:.1f} tok/s | {split_note(t)}", flush=True)
        assert t["dflash_drafted"] > 0, f"Follow-up after an image turn did not draft with DFlash2 ({split_note(t)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="dist/QOM.app/Contents/MacOS/qwen4")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF"))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--skip-single", action="store_true", help="skip the single-turn throughput table")
    ap.add_argument("--skip-multiturn", action="store_true", help="skip the multi-turn and image regressions")
    ap.add_argument("--log-dir", default=None, help="where server logs go (default: a new temp directory)")
    args = ap.parse_args()
    args.log_dir = args.log_dir or tempfile.mkdtemp(prefix="qom-bench-")
    os.makedirs(args.log_dir, exist_ok=True)
    print(f"server logs: {args.log_dir}", flush=True)

    if not args.skip_single:
        run_single_turn_bench(args)
    if not args.skip_multiturn:
        run_multiturn_regression(args)
        run_image_regression(args)


if __name__ == "__main__":
    main()
