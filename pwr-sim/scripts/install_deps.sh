#!/bin/bash
# ============================================================
# pwr-sim — 依赖安装脚本
# 用法: bash scripts/install_deps.sh [--skip-openfoam] [--skip-openmodelica] [--skip-openmc]
# ============================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
log()    { echo -e "${GREEN}[OK]${NC} $1"; }
warn()   { echo -e "${YELLOW}[!]${NC} $1"; }
err()    { echo -e "${RED}[ERROR]${NC} $1"; }
info()   { echo -e "${CYAN}[..]${NC} $1"; }
skip()   { echo -e "${YELLOW}[SKIP]${NC} $1"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="$(dirname "$SCRIPT_DIR")"

SKIP_OPENFOAM=false
SKIP_OPENMODELICA=false
SKIP_OPENMC=false

for arg in "$@"; do
    case "$arg" in
        --skip-openfoam)     SKIP_OPENFOAM=true ;;
        --skip-openmodelica) SKIP_OPENMODELICA=true ;;
        --skip-openmc)       SKIP_OPENMC=true ;;
        *) warn "Unknown option: $arg" ;;
    esac
done

echo "============================================================"
echo " pwr-sim 依赖安装"
echo "============================================================"
echo ""

# ---- 基础检查 ----
if ! command -v python3 &>/dev/null; then
    err "python3 未安装"; exit 1
fi
info "Python: $(python3 --version)"

if ! command -v conda &>/dev/null; then
    warn "conda 未安装，某些包可能无法通过 conda-forge 安装"
    USE_CONDA=false
else
    info "Conda: $(conda --version 2>/dev/null | head -1)"
    USE_CONDA=true
fi

# ---- 1. Python 依赖 ----
echo ""
echo -e "${CYAN}==== Step 1/5: Python 包 (pip) ====${NC}"
info "从 $PROJ_DIR/requirements.txt 安装 (跳过 conda-only 包)..."

# openmc 和 OMPython 不在 PyPI 上，只能通过 conda 安装
pip3 install -r <(grep -v -E '^(openmc|OMPython)' "$PROJ_DIR/requirements.txt") 2>&1 | tail -5
log "Python 包安装完成"

# 验证核心包
echo ""
info "验证核心 Python 包..."
for pkg in deepxde numpy scipy pandas h5py iapws pymodbus; do
    if python3 -c "import $pkg" 2>/dev/null; then
        # get version
        ver=$(python3 -c "import $pkg; print(getattr($pkg, '__version__', 'ok'))" 2>/dev/null)
        log "  $pkg: $ver"
    else
        err "  $pkg: 安装失败"
    fi
done

# PyTorch CUDA 验证
if python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q 'True'; then
    cuda_ver=$(python3 -c "import torch; print(torch.version.cuda)" 2>/dev/null)
    log "  torch: CUDA $cuda_ver 可用"
else
    warn "  torch: CUDA 不可用，PINN 训练将使用 CPU（会很慢）"
fi

# ---- 2. OpenMC (中子学数据生成) ----
echo ""
echo -e "${CYAN}==== Step 2/5: OpenMC (中子学蒙特卡洛) ====${NC}"

if $SKIP_OPENMC; then
    skip "OpenMC (--skip-openmc)"
elif python3 -c "import openmc" 2>/dev/null; then
    log "OpenMC 已安装: $(python3 -c 'import openmc; print(openmc.__version__)')"
else
    if $USE_CONDA; then
        info "通过 conda-forge 安装 OpenMC..."
        conda install -y -c conda-forge openmc 2>&1 | tail -5
        if python3 -c "import openmc" 2>/dev/null; then
            log "OpenMC 安装完成"
        else
            warn "OpenMC 安装失败，请手动安装: https://docs.openmc.org/en/latest/quickinstall.html"
        fi
    else
        info "通过 pip 安装 OpenMC (需要预先编译的 wheel)..."
        pip3 install openmc 2>&1 | tail -3
        if python3 -c "import openmc" 2>/dev/null; then
            log "OpenMC 安装完成"
        else
            warn "OpenMC pip 安装失败，请通过 conda 安装: conda install -c conda-forge openmc"
        fi
    fi
fi

# ---- 3. OpenFOAM (热工水力/热传导数据生成) ----
echo ""
echo -e "${CYAN}==== Step 3/5: OpenFOAM (CFD 求解器) ====${NC}"

if $SKIP_OPENFOAM; then
    skip "OpenFOAM (--skip-openfoam)"
elif command -v simpleFoam &>/dev/null; then
    log "OpenFOAM 已安装: $(simpleFoam -help 2>&1 | head -1 || echo 'found')"
else
    if $USE_CONDA; then
        info "通过 conda-forge 安装 OpenFOAM 2412 (约 500MB, 需要几分钟)..."
        conda install -y -c conda-forge openfoam=2412 2>&1 | tail -5
        if command -v simpleFoam &>/dev/null; then
            log "OpenFOAM 安装完成"
        else
            warn "OpenFOAM 安装完成但 simpleFoam 未在 PATH 中"
            warn "conda 环境中的可执行文件可能在: $CONDA_PREFIX/bin/"
        fi
    else
        warn "conda 不可用，无法自动安装 OpenFOAM"
        warn "请手动安装: https://openfoam.org/download/11-ubuntu/"
    fi
fi

# ---- 4. OpenModelica (SG/汽轮机数据生成) ----
echo ""
echo -e "${CYAN}==== Step 4/5: OpenModelica (热力系统建模) ====${NC}"

if $SKIP_OPENMODELICA; then
    skip "OpenModelica (--skip-openmodelica)"
elif command -v omc &>/dev/null; then
    log "OpenModelica 已安装: $(omc --version 2>&1 | head -1 || echo 'found')"
else
    if $USE_CONDA; then
        info "通过 conda-forge 安装 OpenModelica 1.26.7..."
        conda install -y -c conda-forge openmodelica 2>&1 | tail -5
        if command -v omc &>/dev/null; then
            log "OpenModelica 安装完成"
        else
            warn "OpenModelica 安装完成但 omc 未在 PATH 中"
            warn "conda 环境中的可执行文件可能在: $CONDA_PREFIX/bin/"
        fi
    else
        warn "conda 不可用，无法自动安装 OpenModelica"
        warn "请手动安装: https://openmodelica.org/download/download-linux/"
    fi
fi

# OMPython 是独立的 Python 包，conda 的 openmodelica 不包含
if python3 -c "import OMPython" 2>/dev/null; then
    log "OMPython 已安装: $(python3 -c 'import OMPython; print(OMPython.__version__)')"
else
    info "通过 pip 安装 OMPython (OpenModelica Python API)..."
    pip3 install OMPython 2>&1 | tail -2
    if python3 -c "import OMPython" 2>/dev/null; then
        log "OMPython 安装完成"
    else
        warn "OMPython 安装失败"
    fi
fi

# ---- 5. 验证总览 ----
echo ""
echo -e "${CYAN}==== Step 5/5: 安装验证 ====${NC}"

check_py() {
    if python3 -c "import $1" 2>/dev/null; then
        echo -e "  ${GREEN}[OK]${NC} $1"
    else
        echo -e "  ${RED}[MISS]${NC} $1"
    fi
}

check_cmd() {
    if command -v "$1" &>/dev/null; then
        echo -e "  ${GREEN}[OK]${NC} $1"
    else
        echo -e "  ${RED}[MISS]${NC} $1"
    fi
}

echo "Python 包:"
check_py deepxde
check_py torch
check_py numpy
check_py scipy
check_py pandas
check_py h5py
check_py iapws
check_py pymodbus
check_py openmc
check_py OMPython
check_py sklearn
check_py yaml

echo ""
echo "外部工具:"
check_cmd simpleFoam
check_cmd omc

echo ""
echo "============================================================"
echo " 安装完成"
echo "============================================================"
echo ""
echo "后续步骤:"
echo "  1. 验证 PINN 框架:  python3 -c 'import deepxde; print(deepxde.__version__)'"
echo "  2. 验证 OpenMC:     python3 -c 'import openmc; print(openmc.__version__)'"
echo "  3. 验证 OpenFOAM:   simpleFoam -help"
echo "  4. 验证 OpenModelica: omc --version"
echo ""
echo "数据生成工具的注意事项:"
echo "  OpenFOAM 首次运行需 source 环境:"
echo "    source /usr/lib/openfoam/openfoam2412/etc/bashrc"
echo "  OpenModelica 安装 ThermoSysPro 库:"
echo "    python3 -c \"import OMPython; OMPython.installPackage('ThermoSysPro')\"  # 待验证"
