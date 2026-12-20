#!/bin/bash
# status.sh — 查看 Picasso 所有服务状态
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

PID_FILE="$PROJECT_ROOT/.dashboard.pid"
PORT="${PICASSO_PORT:-8050}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

echo "============================================"
echo "  Picasso — 服务状态"
echo "============================================"
echo ""

# --- Conda env ---
echo -n "Conda 环境 (picasso):  "
if command -v conda &>/dev/null && conda env list 2>/dev/null | grep -q "^picasso\s"; then
    echo -e "${GREEN}已安装${NC}"
else
    echo -e "${RED}未安装${NC} (运行 bash scripts/setup.sh)"
fi

# --- Python ---
echo -n "Python 解释器:          "
if command -v python &>/dev/null; then
    PY=$(python --version 2>&1)
    echo -e "${GREEN}${PY}${NC}  ($(which python))"
else
    echo -e "${RED}未找到${NC}"
fi

# --- Dashboard ---
echo -n "仪表盘 (port ${PORT}):    "
RUNNING=false
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    PID=$(cat "$PID_FILE")
    echo -e "${GREEN}运行中${NC}  (PID: $PID, http://127.0.0.1:${PORT})"
    RUNNING=true
elif ss -tlnp 2>/dev/null | grep -q ":${PORT}\s"; then
    PID=$(ss -tlnp | grep ":${PORT}" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
    echo -e "${YELLOW}运行中（无 PID 文件）${NC}  (PID: ${PID:-?})"
else
    echo -e "${RED}未运行${NC}"
fi

# --- PINN checkpoint ---
echo -n "PINN checkpoint:        "
CKPT="$PROJECT_ROOT/src/pinn/checkpoint.pth"
if [ -f "$CKPT" ]; then
    SIZE=$(du -h "$CKPT" | cut -f1)
    echo -e "${GREEN}已就绪${NC}  (${SIZE})"
else
    echo -e "${YELLOW}未训练${NC}  (首次运行实验时自动训练 ~8.5 min GPU)"
fi

# --- Experiment results ---
echo ""
echo "--- 实验结果 ---"
RESULTS_DIR="$PROJECT_ROOT/results"
if [ -d "$RESULTS_DIR" ]; then
    for exp_dir in "$RESULTS_DIR"/exp_*/; do
        EXP_NAME=$(basename "$exp_dir")
        if [ -f "$exp_dir/summary.json" ]; then
            echo -e "  ${EXP_NAME}: ${GREEN}已完成${NC}"
        else
            echo -e "  ${EXP_NAME}: ${YELLOW}部分完成${NC}"
        fi
    done
else
    echo -e "  ${RED}无实验结果${NC} (运行 bash scripts/run_experiments.sh)"
fi

echo ""
echo "--- 快捷命令 ---"
echo "  启动仪表盘: bash scripts/start_dashboard.sh"
echo "  停止仪表盘: bash scripts/stop_dashboard.sh"
echo "  运行实验:   bash scripts/run_experiments.sh"
echo "  查看日志:   tail -f .dashboard.log"
echo "============================================"
