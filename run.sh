#!/usr/bin/env bash
# One-click launcher: checks the toolchain, downloads the model (first run only), builds, runs.
#
#   ./run.sh                 launch native cpui desktop app + 3-in-1 API server
#   ./run.sh chat            interactive terminal chat
#   ./run.sh serve           3-in-1 API server (OpenAI / Anthropic / Responses) on http://127.0.0.1:8080
#   ./run.sh run "prompt"    one prompt
#   ./run.sh bench           speed test
#   ./run.sh selftest        correctness self-test
#   any other flags go to the binary, e.g.  ./run.sh --draft 2 --effort off  (MTP drafts: default 1, 0 = off)
#
# Environment: MODEL_DIR (default ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF), HF_BASE (a Hugging Face
# mirror, e.g. https://hf-mirror.com), NGRAM=BF16 for the 41 GB n-gram table instead of Q8_0.
set -euo pipefail
cd "$(dirname "$0")"

export MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO-GGUF}"
export QWEN4_MODEL_DIR="$MODEL_DIR"

die() { echo "error: $*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || die "needs an Apple Silicon Mac"

mem_gb=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
(( mem_gb >= 24 )) || echo "warning: ${mem_gb} GB of memory; 32 GB is recommended (the weights take ~15 GB)" >&2

xcrun -f metal >/dev/null 2>&1 || die "the Metal compiler is missing: install Xcode (or run: xcodebuild -downloadComponent MetalToolchain)"
command -v cmake >/dev/null || die "cmake is missing: brew install cmake"
if ! command -v cargo >/dev/null; then
  [[ -x "$HOME/.cargo/bin/cargo" ]] && export PATH="$HOME/.cargo/bin:$PATH" || die "Rust is missing: https://rustup.rs (or brew install rust)"
fi

# Use the macOS system proxy for downloads and the first build when none is set.
if [[ -z "${https_proxy:-}${HTTPS_PROXY:-}" ]]; then
  if [[ "$(scutil --proxy | awk '/HTTPSEnable/ {print $3}')" == "1" ]]; then
    host=$(scutil --proxy | awk '/HTTPSProxy/ {print $3}')
    port=$(scutil --proxy | awk '/HTTPSPort/ {print $3}')
    export https_proxy="http://$host:$port" http_proxy="http://$host:$port"
  fi
fi

# 1. model files (resumable; skipped once complete)
main="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if [[ ! -f "$main" || -f "$main.aria2" || -z "$(ls "$MODEL_DIR"/ngram/*.gguf 2>/dev/null)" || -n "$(ls "$MODEL_DIR"/ngram/*.aria2 2>/dev/null)" || ! -f "$MODEL_DIR/tokenizer/tokenizer.json" ]]; then
  free=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  (( free >= 40 )) || echo "warning: ${free} GB free; the download needs ~38 GB (model 15.5 GB + n-gram table 21.8 GB)" >&2
  ./scripts/download.sh
fi

# 2. build (the first build also compiles MLX, a few minutes)
bin=target/release/qwen4
if [[ ! -x "$bin" || -n "$(find src Cargo.toml -newer "$bin" 2>/dev/null | head -1)" ]]; then
  echo "building..."
  cargo build --release --bin qwen4 || die "build failed"
fi

# 3. run
exec "$bin" "$@"
