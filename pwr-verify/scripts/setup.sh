#!/bin/bash
# setup.sh — Picasso 环境初始化脚本
# 创建 conda 环境并安装所有依赖
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ENV_NAME="${PICASSO_ENV:-picasso}"
PYTHON_VERSION="3.10"

# Colors
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

log()  { echo -e "${GREEN}[SETUP]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
err()  { echo -e "${RED}[ERROR]${NC} $*"; }

echo "============================================"
echo "  Picasso — 环境初始化"
echo "============================================"
echo ""

# --- Check conda ---
if ! command -v conda &>/dev/null; then
    err "conda 未安装，请先安装 Miniconda: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# --- Create conda env if needed ---
if conda env list | grep -q "^${ENV_NAME}\s"; then
    warn "conda 环境 '${ENV_NAME}' 已存在，跳过创建"
else
    log "创建 conda 环境: ${ENV_NAME} (Python ${PYTHON_VERSION})"
    conda create -y -n "${ENV_NAME}" python="${PYTHON_VERSION}"
fi

# --- Activate and install ---
log "安装 Python 依赖..."
CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

cd "$PROJECT_ROOT"
pip install -r requirements.txt --quiet

# --- Verify key packages ---
log "验证关键依赖..."
python -c "import numpy; print(f'  numpy   {numpy.__version__}')"
python -c "import scipy; print(f'  scipy   {scipy.__version__}')"
python -c "import pandas; print(f'  pandas  {pandas.__version__}')"
python -c "import casadi; print(f'  casadi  {casadi.__version__}')"
python -c "import dash; print(f'  dash    {dash.__version__}')"
python -c "import torch; print(f'  torch   {torch.__version__}')"

# --- Check PINN checkpoint ---
if [ -f "$PROJECT_ROOT/src/pinn/checkpoint.pth" ]; then
    log "PINN checkpoint 已就绪: src/pinn/checkpoint.pth"
else
    warn "PINN checkpoint 未找到，首次运行实验时自动训练（约 8.5 min GPU）"
fi

echo ""
echo "============================================"
echo "  环境初始化完成"
echo "  激活环境: conda activate ${ENV_NAME}"
echo "  启动仪表盘: bash scripts/start_dashboard.sh"
echo "  运行实验:   bash scripts/run_experiments.sh"
echo "============================================"
