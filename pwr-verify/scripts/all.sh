#!/bin/bash
# all.sh — 一键流程: 环境检查 → 实验 → 启动仪表盘
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'

echo "============================================"
echo "  Picasso — 一键启动"
echo "============================================"
echo ""

# Step 1: check environment
echo -e "${CYAN}[1/3]${NC} 检查环境..."
if ! conda env list 2>/dev/null | grep -q "^picasso\s"; then
    echo "  环境未安装，正在运行 setup.sh..."
    bash "$SCRIPT_DIR/setup.sh"
else
    echo -e "  ${GREEN}环境已就绪${NC}"
fi

# Step 2: run experiments (skip if results exist)
echo ""
echo -e "${CYAN}[2/3]${NC} 实验..."
if [ -f "$(dirname "$SCRIPT_DIR")/results/exp_baseline/summary.json" ]; then
    echo -e "  ${GREEN}实验结果已存在，跳过${NC} (如需重新运行: bash scripts/run_experiments.sh)"
else
    bash "$SCRIPT_DIR/run_experiments.sh" all
fi

# Step 3: start dashboard
echo ""
echo -e "${CYAN}[3/3]${NC} 启动仪表盘..."
bash "$SCRIPT_DIR/start_dashboard.sh"

echo ""
echo "============================================"
echo "  Picasso 已就绪"
echo "  仪表盘: http://127.0.0.1:8050"
echo "  状态:   bash scripts/status.sh"
echo "============================================"
