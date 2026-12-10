#!/bin/bash
# Stops and removes uu-keepalive and its swap reserve file; the logs in /var/log stay.
#   sudo ./uninstall.sh
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "needs root: sudo $0" >&2; exit 1; }

LABEL=local.uu-keepalive
launchctl bootout "system/$LABEL" 2>/dev/null || true
rm -f "/Library/LaunchDaemons/$LABEL.plist" /usr/local/sbin/uu-keepalive
rm -rf /var/db/uu-keepalive
echo "removed (logs kept: /var/log/uu-keepalive.log*)"
