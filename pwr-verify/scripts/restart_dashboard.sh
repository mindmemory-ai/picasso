#!/bin/bash
# restart_dashboard.sh — 重启 Picasso 仪表盘
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$SCRIPT_DIR/stop_dashboard.sh"
sleep 1
bash "$SCRIPT_DIR/start_dashboard.sh"
