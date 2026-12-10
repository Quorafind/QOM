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

# Generate a crisp macOS .icns icon if iconutil + python3 are available
ICON_ENTRY=""
if command -v iconutil >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  ICONSET="$(mktemp -d)/AppIcon.iconset"
  mkdir -p "$ICONSET"
  python3 - "$ICONSET" <<'PY'
import os, struct, sys, zlib, math

out_dir = sys.argv[1]

def write_png(path, size):
    w = h = size
    rows = bytearray()
    cx = cy = (size - 1) / 2.0
    r_outer = size * 0.44
    corner = size * 0.22
    half = size * 0.44
    for y in range(h):
        rows.append(0)
        dy = abs(y - cy)
        for x in range(w):
            dx = abs(x - cx)
            # Rounded square SDF
            qx = max(dx - (half - corner), 0.0)
            qy = max(dy - (half - corner), 0.0)
            dist = math.hypot(qx, qy) - corner
            if dist > 1.0:
                rows.extend((0, 0, 0, 0))
                continue
            alpha = 1.0 if dist <= -0.5 else max(0.0, min(1.0, 0.5 - dist / 1.5))
            # Deep sapphire-to-indigo gradient
            t = (x + y) / (2.0 * size)
            r = int(20 + 28 * t)
            g = int(42 + 62 * t)
            b = int(128 + 112 * t)

            # Stylized lightning / Q ring highlight in center
            nx = (x - cx) / (size * 0.28)
            ny = (y - cy) / (size * 0.28)
            rad = math.hypot(nx, ny)
            ring = abs(rad - 0.72)
            # Tail of "Q"
            tail = abs((nx - ny) - 0.0) < 0.16 and nx > 0.25 and nx < 1.05 and ny > 0.25 and ny < 1.05
            if ring < 0.17 or tail:
                r, g, b = 248, 250, 255
            elif rad < 0.30:
                r, g, b = 96, 165, 250

            rows.extend((r, g, b, int(alpha * 255)))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(raw)

for sz in (16, 32, 128, 256, 512):
    write_png(os.path.join(out_dir, f"icon_{sz}x{sz}.png"), sz)
    write_png(os.path.join(out_dir, f"icon_{sz}x{sz}@2x.png"), sz * 2)
PY
  if iconutil -c icns "$ICONSET" -o "$RES_DIR/AppIcon.icns" 2>/dev/null; then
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
