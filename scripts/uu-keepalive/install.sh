#!/bin/bash
# Builds uu-keepalive and installs it as a root LaunchDaemon (starts now and at every boot).
#   sudo ./install.sh        install or update (rerun after editing the .c or the .plist)
set -euo pipefail
cd "$(dirname "$0")"
[[ $EUID -eq 0 ]] || { echo "needs root: sudo $0" >&2; exit 1; }

LABEL=local.uu-keepalive
BIN=/usr/local/sbin/uu-keepalive
PLIST=/Library/LaunchDaemons/$LABEL.plist

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
clang -O2 -Wall -Wextra -o "$tmp/uu-keepalive" uu-keepalive.c
plutil -lint "$LABEL.plist" >/dev/null

mkdir -p /usr/local/sbin
install -o root -g wheel -m 755 "$tmp/uu-keepalive" "$BIN"
install -o root -g wheel -m 644 "$LABEL.plist" "$PLIST"

launchctl bootout "system/$LABEL" 2>/dev/null || true
launchctl bootstrap system "$PLIST"
launchctl enable "system/$LABEL"
sleep 2

echo "== launchd"
launchctl print "system/$LABEL" | grep -E "^\s+(state|pid) =" || true
echo "== status"
"$BIN" --status
echo "== log (/var/log/uu-keepalive.log)"
tail -5 /var/log/uu-keepalive.log || true
