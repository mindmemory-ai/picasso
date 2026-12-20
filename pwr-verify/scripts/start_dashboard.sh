#!/bin/bash
# start_dashboard.sh — 启动 Picasso 仪表盘
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

PORT="${PICASSO_PORT:-8050}"
HOST="${PICASSO_HOST:-127.0.0.1}"
PID_FILE="$PROJECT_ROOT/.dashboard.pid"
LOG_FILE="$PROJECT_ROOT/.dashboard.log"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[DASHBOARD]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }

# --- Already running? ---
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    warn "仪表盘已在运行 (PID: $(cat "$PID_FILE"))"
    echo "  访问地址: http://${HOST}:${PORT}"
    echo "  停止: bash scripts/stop_dashboard.sh"
    exit 0
fi
rm -f "$PID_FILE"

# --- Check port ---
if ss -tlnp 2>/dev/null | grep -q ":${PORT}\s"; then
    warn "端口 ${PORT} 已被占用"
    ss -tlnp | grep ":${PORT}"
    echo ""
    read -rp "是否强制终止占用进程并继续? [y/N] " reply
    if [[ "$reply" =~ ^[Yy]$ ]]; then
        PID=$(ss -tlnp | grep ":${PORT}" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
        kill "$PID" 2>/dev/null && log "已终止 PID: $PID"
        sleep 1
    else
        exit 1
    fi
fi

# --- Activate conda env ---
if command -v conda &>/dev/null; then
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
        conda activate "${PICASSO_ENV:-picasso}" 2>/dev/null || true
    fi
fi

# --- Start ---
log "启动 Picasso 仪表盘..."
cd "$PROJECT_ROOT"

nohup python -u src/dashboard/dashboard.py > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"

# Wait for startup
sleep 2
if kill -0 "$PID" 2>/dev/null; then
    log "仪表盘已启动 (PID: $PID)"
    echo "  访问地址: http://${HOST}:${PORT}"
    echo "  日志文件: ${LOG_FILE}"
    echo "  停止命令: bash scripts/stop_dashboard.sh"
else
    rm -f "$PID_FILE"
    echo -e "${RED}[ERROR]${NC} 启动失败，查看日志: ${LOG_FILE}"
    tail -20 "$LOG_FILE"
    exit 1
fi
