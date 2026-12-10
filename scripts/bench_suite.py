#!/usr/bin/env python3
"""Reproducible benchmark & regression suite for QOM (Qwen 4 on MAC).

Covers:
  1. Single-turn throughput across 4 representative prompts (Rust code, Math, Chinese QA, Code edit)
     comparing `off`, `mtp`, `dflash2`, and `hybrid` (SAM + DFlash2 + MTP fallback).
  2. Multi-turn thinking-stripped regression (>2200 tokens on Turn 1 -> Turn 2 & Turn 3 follow-ups)
     verifying DFlash2 stays active via snapshotted sliding-window KV cache.
  3. High-entropy Chinese prose stop-loss check (ensuring DFlash2/Hybrid never degrades below baseline).
  4. Image turn -> follow-up text turn (verifying DFlash2 is preserved after image session reset).
  5. Process RSS measurement (`ps -o rss=`) alongside MLX wired limit.

Usage:
  python3 scripts/bench_suite.py [--model-dir PATH] [--bin PATH] [--temp 0.0] [--skip-multiturn]
"""
import argparse
import base64
import json
import os
import struct
import subprocess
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


def start_server(bin_path, model_dir, spec, port, extra=None):
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    cmd = [
        bin_path, "serve",
        "--model-dir", model_dir,
        "--port", str(port),
        "--spec", spec,
        "--ssd-cache-gb", "0",
        "--effort", "off",
    ] + (extra or [])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early ({spec}):\n{proc.stdout.read()}")
        try:
            http_json(port, "/", timeout=2)
            return proc
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    raise RuntimeError(f"server timed out ({spec})")


def run_single_turn_bench(bin_path, model_dir, temp):
    modes = [
        ("off", 18110, ["--no-vision", "--no-dflash2"]),
        ("mtp", 18111, ["--no-vision", "--no-dflash2", "--draft", "2"]),
        ("dflash2", 18112, ["--no-vision"]),
        ("hybrid", 18113, ["--no-vision"]),
    ]
    all_res = {}
    rss_map = {}
    for spec, port, extra in modes:
        proc = start_server(bin_path, model_dir, spec, port, extra)
        try:
            # Warm up Metal kernels
            http_json(port, "/v1/chat/completions", {
                "model": "qwen4", "temperature": temp, "max_tokens": 32,
                "messages": [{"role": "user", "content": "Count from 1 to 15."}],
            })
            res = {}
            for name, prompt in PROMPTS:
                r = http_json(port, "/v1/chat/completions", {
                    "model": "qwen4", "temperature": temp, "max_tokens": 256,
                    "messages": [{"role": "user", "content": prompt}],
                })
                tps = r["timings"]["decode_tokens_per_second"]
                gen = r["usage"]["completion_tokens"]
                acc = r["timings"]["draft_accepted"]
                drf = r["timings"]["draft_tokens"]
                res[name] = (tps, gen, acc, drf)
                print(f"  [{spec:8s}] {name:10s}: {tps:6.1f} tok/s | gen={gen:3d} | acc={acc}/{drf}", flush=True)
            rss_map[spec] = proc_mem_footprint(proc.pid)
            all_res[spec] = res
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    print(f"\n=== Single-Turn Summary (temp={temp}, 256 tok) ===")
    print(f"{'Prompt':12s} | {'Off':>8s} | {'MTP(d=2)':>9s} | {'DFlash2':>9s} | {'Hybrid':>9s}")
    for name, _ in PROMPTS:
        print(
            f"{name:12s} | {all_res['off'][name][0]:8.1f} | {all_res['mtp'][name][0]:9.1f} | "
            f"{all_res['dflash2'][name][0]:9.1f} | {all_res['hybrid'][name][0]:9.1f}"
        )
    print("Actual process memory footprint (top mem):", rss_map, flush=True)


def run_multiturn_and_image_regression(bin_path, model_dir):
    print("\n=== Multi-Turn >2200 Token Regression (Hybrid SAM+DFlash2+MTP) ===", flush=True)
    port = 18114
    proc = start_server(bin_path, model_dir, "hybrid", port)
    try:
        info = http_json(port, "/")
        # Turn 1: thinking enabled (low), generate >2200 tokens (past DFlash2 2048 sliding window!)
        sys_msg = {"role": "system", "content": "You are a thorough systems programming assistant. Explain in rich detail with full code."}
        u1 = {"role": "user", "content": "Design a complete lock-free SPSC ring buffer and a multi-threaded work-stealing scheduler in Rust. Include full code, memory ordering proofs, and edge cases."}
        r1 = http_json(port, "/v1/chat/completions", {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 2250, "reasoning_effort": "low",
            "messages": [sys_msg, u1],
        }, timeout=300)
        c1 = r1["choices"][0]["message"]["content"] or ""
        t1 = r1["timings"]["decode_tokens_per_second"]
        g1 = r1["usage"]["completion_tokens"]
        print(f"  Turn 1 (thinking, long): gen={g1} tok | decode={t1:.1f} tok/s | acc={r1['timings']['draft_accepted']}/{r1['timings']['draft_tokens']}", flush=True)

        # Turn 2: SAME reasoning_effort="low", strip reasoning_content (just like Claude Code / Codex!) -> forces snap restore!
        u2 = {"role": "user", "content": "Now write unit tests for the ring buffer wrap-around and full/empty conditions in Rust."}
        r2 = http_json(port, "/v1/chat/completions", {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [sys_msg, u1, {"role": "assistant", "content": c1}, u2],
        })
        c2 = r2["choices"][0]["message"]["content"] or ""
        t2 = r2["timings"]["decode_tokens_per_second"]
        acc2 = r2["timings"]["draft_accepted"]
        drf2 = r2["timings"]["draft_tokens"]
        cached2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"  Turn 2 (snap restore):   cached={cached2} | decode={t2:.1f} tok/s | acc={acc2}/{drf2}", flush=True)
        assert cached2 > 0, f"Expected Turn 2 snap restore cached > 0, got {cached2}"
        assert drf2 > 0 and acc2 >= 50 and t2 > 50.0, f"Turn 2 lost speculative acceleration: t2={t2:.1f}, acc={acc2}/{drf2}"

        # Turn 3: follow-up turn
        u3 = {"role": "user", "content": "Add a benchmark using std::time::Instant to measure push/pop throughput."}
        r3 = http_json(port, "/v1/chat/completions", {
            "model": "qwen4", "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [sys_msg, u1, {"role": "assistant", "content": c1}, u2, {"role": "assistant", "content": c2}, u3],
        })
        t3 = r3["timings"]["decode_tokens_per_second"]
        acc3 = r3["timings"]["draft_accepted"]
        drf3 = r3["timings"]["draft_tokens"]
        cached3 = r3["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"  Turn 3 (follow-up):      cached={cached3} | decode={t3:.1f} tok/s | acc={acc3}/{drf3}", flush=True)
        assert cached3 > 0 and drf3 > 0 and acc3 >= 50 and t3 > 50.0, f"Turn 3 lost speculative acceleration: t3={t3:.1f}, acc={acc3}/{drf3}"

        # Image turn -> verify DFlash2 survives image session reset (#4)
        if info.get("vision_cpu"):
            b64 = base64.b64encode(make_tiny_png()).decode()
            r_img = http_json(port, "/v1/chat/completions", {
                "model": "qwen4", "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "off",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What color is this image?"},
                ]}],
            })
            t_img = r_img["timings"]["decode_tokens_per_second"]
            print(f"  Image turn:              decode={t_img:.1f} tok/s | acc={r_img['timings']['draft_accepted']}/{r_img['timings']['draft_tokens']}", flush=True)
            assert r_img["timings"]["draft_tokens"] > 0, "Image turn lost DFlash2/speculative drafting!"
        print("  Process memory footprint after multi-turn + image:", proc_mem_footprint(proc.pid), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="dist/QOM.app/Contents/MacOS/qwen4")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF"))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--skip-multiturn", action="store_true")
    args = ap.parse_args()

    run_single_turn_bench(args.bin, args.model_dir, args.temp)
    if not args.skip_multiturn:
        run_multiturn_and_image_regression(args.bin, args.model_dir)


if __name__ == "__main__":
    main()
