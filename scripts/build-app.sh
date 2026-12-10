#!/usr/bin/env bash
# Package Qwen4 MLX as a double-click macOS .app bundle ("dist/Qwen4 MLX.app").
#
# Usage after building:
#   Double-click "dist/Qwen4 MLX.app", pick any local Qwen4 model folder or .gguf file
#   (or drag & drop into the window), and immediately serve OpenAI (/v1/chat/completions),
#   Anthropic (/v1/messages), and OpenAI Responses (/v1/responses) on http://127.0.0.1:8080.
set -euo pipefail
cd "$(dirname "$0")/.."

APP_NAME="QOM"
BUNDLE_ID="io.qom.app"
VERSION="$(awk -F'"' '/^version = / {print $2; exit}' Cargo.toml)"
DIST_DIR="${DIST_DIR:-dist}"
APP_DIR="$DIST_DIR/$APP_NAME.app"
CONTENTS="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"

echo "==> Building release binary (qwen4)..."
cargo build --release --bin qwen4

echo "==> Creating macOS bundle at $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"
cp target/release/qwen4 "$MACOS_DIR/qwen4"
chmod +x "$MACOS_DIR/qwen4"

# MLX's Metal kernel library. The binary only knows where it sat on the build machine
# (~/.mlx/lib/<key>/mlx.metallib), so ship it in the bundle; main() points MLX at this copy.
METALLIB="${MLX_METALLIB:-}"
if [[ -z "$METALLIB" ]]; then
  for p in $(strings -n 8 target/release/qwen4 | grep -o '/[^[:space:]]*/mlx\.metallib' || true); do
    if [[ -f "$p" ]]; then METALLIB="$p"; break; fi
  done
fi
if [[ -z "$METALLIB" || ! -f "$METALLIB" ]]; then
  echo "error: mlx.metallib not found; set MLX_METALLIB=/path/to/mlx.metallib" >&2
  exit 1
fi
echo "==> Bundling $(basename "$METALLIB") ($(du -h "$METALLIB" | cut -f1))..."
cp "$METALLIB" "$RES_DIR/mlx.metallib"

# Embed pre-compiled macOS AppIcon.icns (with iconutil fallback if rebuilt from assets/AppIcon.png)
ICON_ENTRY=""
if [[ -f "assets/AppIcon.icns" ]]; then
  cp "assets/AppIcon.icns" "$RES_DIR/AppIcon.icns"
  ICON_ENTRY="  <key>CFBundleIconFile</key>
  <string>AppIcon</string>"
elif [[ -f "assets/AppIcon.png" ]] && command -v iconutil >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
  ICONSET="$(mktemp -d)/AppIcon.iconset"
  mkdir -p "$ICONSET"
  for sz in 16 32 128 256 512; do
    sips -s format png -z "$sz" "$sz" "assets/AppIcon.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -s format png -z "$sz2" "$sz2" "assets/AppIcon.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  if iconutil -c icns "$ICONSET" -o "$RES_DIR/AppIcon.icns"; then
    ICON_ENTRY="  <key>CFBundleIconFile</key>
  <string>AppIcon</string>"
  fi
  rm -rf "$(dirname "$ICONSET")"
fi

cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>zh_CN</string>
  <key>CFBundleExecutable</key>
  <string>qwen4</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
${ICON_ENTRY}
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>NSSupportsAutomaticGraphicsSwitching</key>
  <true/>
</dict>
</plist>
EOF

# Ad-hoc codesign so macOS launches smoothly on Apple Silicon
if command -v codesign >/dev/null 2>&1; then
  echo "==> Ad-hoc signing $APP_DIR..."
  codesign --force --deep --sign - "$APP_DIR"
fi

echo ""
echo "✅ Built: $APP_DIR"
echo ""
echo "使用方式："
echo "  1. 双击打开 \"$APP_DIR\""
echo "  2. 在窗口中直接选择任意本地模型目录或 .gguf 文件（也支持直接拖入窗口，自动记住最近使用记录）"
echo "  3. 选中后立即开启三合一 API："
echo "       - OpenAI Chat:      http://127.0.0.1:8080/v1/chat/completions"
echo "       - Anthropic:        http://127.0.0.1:8080/v1/messages"
echo "       - OpenAI Responses: http://127.0.0.1:8080/v1/responses"
