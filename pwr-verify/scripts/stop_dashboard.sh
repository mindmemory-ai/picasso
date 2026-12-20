#!/bin/bash
# stop_dashboard.sh — 停止 Picasso 仪表盘
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

PID_FILE="$PROJECT_ROOT/.dashboard.pid"
PORT="${PICASSO_PORT:-8050}"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[STOP]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }

STOPPED=false

# --- Stop by PID file ---
if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        log "正在停止仪表盘 (PID: $PID)..."
        kill "$PID" 2>/dev/null || true
        # Graceful shutdown
        for i in $(seq 1 10); do
            if ! kill -0 "$PID" 2>/dev/null; then
                log "仪表盘已停止"
                STOPPED=true
                break
            fi
            sleep 0.5
        done
        # Force kill if still alive
        if ! $STOPPED && kill -0 "$PID" 2>/dev/null; then
            warn "强制终止..."
            kill -9 "$PID" 2>/dev/null || true
            log "仪表盘已强制停止"
        fi
    else
        warn "PID 文件存在但进程已不存在 (PID: $PID)"
    fi
    rm -f "$PID_FILE"
else
    warn "未找到 PID 文件，尝试通过端口查找..."
fi

# --- Stop by port ---
if ss -tlnp 2>/dev/null | grep -q ":${PORT}\s"; then
    PID=$(ss -tlnp | grep ":${PORT}" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
    if [ -n "$PID" ]; then
        log "通过端口 ${PORT} 找到进程 PID: $PID，正在停止..."
        kill "$PID" 2>/dev/null || true
        sleep 1
        if kill -0 "$PID" 2>/dev/null; then
            kill -9 "$PID" 2>/dev/null || true
        fi
        log "已停止"
    fi
else
    if ! $STOPPED; then
        log "端口 ${PORT} 上没有运行中的仪表盘"
    fi
fi
