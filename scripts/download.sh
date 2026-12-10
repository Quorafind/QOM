#!/usr/bin/env bash
# Download the GSQ-RCO IQ3_XXS build of Qwen4-35B-A3B plus the Q8_0 n-gram table.
# Resumable: re-running continues partial downloads.
#
#   MODEL_DIR   where to put the files (default: ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF)
#   NGRAM       Q8_0 (default, 21.8 GB) or BF16 (41.0 GB)
#   MMPROJ      1 (default, download 860 MB CPU mmproj vision encoder) or 0 (skip)
#   DFLASH2     1 (default, download 790 MB incoai DFlash2 block-diffusion drafter) or 0 (skip)
#   HF_BASE     https://huggingface.co (default) or a mirror such as https://hf-mirror.com
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO-GGUF}"
NGRAM="${NGRAM:-Q8_0}"
MMPROJ="${MMPROJ:-1}"
DFLASH2="${DFLASH2:-1}"
HF_BASE="${HF_BASE:-https://huggingface.co}"
REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
TOKREPO="Qwen/Qwen4-35B-A3B"
MMPROJ_REPO="unsloth/Qwen4-35B-A3B-GGUF"
DFLASH2_REPO="incoai/Qwen4-35B-A3B-DFlash2"

# Use the macOS system proxy when none is set in the environment.
if [[ -z "${https_proxy:-}${HTTPS_PROXY:-}" ]] && command -v scutil >/dev/null; then
  host=$(scutil --proxy | awk '/HTTPSProxy/ {print $3}')
  port=$(scutil --proxy | awk '/HTTPSPort/ {print $3}')
  enabled=$(scutil --proxy | awk '/HTTPSEnable/ {print $3}')
  if [[ "$enabled" == "1" && -n "$host" && -n "$port" ]]; then
    export https_proxy="http://$host:$port" http_proxy="http://$host:$port"
    echo "using system proxy $https_proxy"
  fi
fi

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

fetch() { # url dest expected_size
  local url="$1" dest="$2" size="${3:-}"
  if [[ -n "$size" && -f "$dest" ]] && [[ "$(stat -f%z "$dest")" == "$size" ]]; then
    echo "ok   $dest"
    return
  fi
  echo "get  $dest"
  if command -v aria2c >/dev/null && [[ -n "$size" ]]; then
    aria2c --continue=true --max-connection-per-server=8 --split=8 --min-split-size=64M \
      --file-allocation=none --retry-wait=5 --max-tries=0 --console-log-level=warn \
      --summary-interval=30 ${https_proxy:+--all-proxy="$https_proxy"} \
      -d "$(dirname "$dest")" -o "$(basename "$dest")" "$url"
  else
    curl -fL --retry 20 --retry-all-errors -C - -o "$dest" "$url"
  fi
  if [[ -n "$size" ]] && [[ "$(stat -f%z "$dest")" != "$size" ]]; then
    echo "size mismatch for $dest" >&2
    exit 1
  fi
}

MAIN="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if [[ "$NGRAM" == "BF16" ]]; then
  NG="Qwen4-35B-A3B-ngram-BF16.gguf"; NGSIZE=40960917696
else
  NG="Qwen4-35B-A3B-ngram-Q8_0.gguf"; NGSIZE=21760487616
fi

mkdir -p tokenizer
fetch "$HF_BASE/$TOKREPO/resolve/main/tokenizer-compat/tokenizer.json" tokenizer/tokenizer.json
fetch "$HF_BASE/$TOKREPO/resolve/main/tokenizer-compat/tokenizer_config.json" tokenizer/tokenizer_config.json
fetch "$HF_BASE/$TOKREPO/resolve/main/config.json" config.json
fetch "$HF_BASE/$REPO/resolve/main/$MAIN" "$MAIN" 15537914144
mkdir -p ngram
fetch "$HF_BASE/$REPO/resolve/main/ngram/$NG" "ngram/$NG" "$NGSIZE"
if [[ "$MMPROJ" == "1" ]]; then
  fetch "$HF_BASE/$MMPROJ_REPO/resolve/main/mmproj-BF16.gguf" "mmproj-Qwen4-35B-A3B-BF16.gguf"
fi
if [[ "$DFLASH2" == "1" ]]; then
  mkdir -p dflash2
  fetch "$HF_BASE/$DFLASH2_REPO/resolve/main/config.json" "dflash2/config.json"
  fetch "$HF_BASE/$DFLASH2_REPO/resolve/main/model.safetensors" "dflash2/model.safetensors" 790326328
fi
echo "done: $MODEL_DIR"
