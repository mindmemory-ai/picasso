#!/bin/bash
# run_experiments.sh — 运行 Picasso 全部或指定实验
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

RESULTS_DIR="$PROJECT_ROOT/results"
LOG_DIR="$PROJECT_ROOT/.exp_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
log()  { echo -e "${GREEN}[EXP]${NC} $*"; }
err()  { echo -e "${RED}[FAIL]${NC} $*"; }
info() { echo -e "${CYAN}[INFO]${NC} $*"; }

# Experiment definitions: name -> script path
declare -A EXPERIMENTS=(
    ["baseline"]="src/evaluation/exp_baseline_comparison.py"
    ["ablation"]="src/evaluation/exp_ablation.py"
    ["sensitivity"]="src/evaluation/exp_sensitivity.py"
    ["evasion"]="src/evaluation/exp_evasion.py"
    ["robustness"]="src/evaluation/exp_robustness.py"
    ["attribution"]="src/evaluation/exp_attribution.py"
    ["pinn"]="src/evaluation/exp_pinn.py"
    ["classification"]="src/evaluation/exp_classification.py"
)

declare -A ESTIMATED_TIMES=(
    ["baseline"]="~2 min"
    ["ablation"]="~5 min"
    ["sensitivity"]="~8 min"
    ["evasion"]="~3 min"
    ["robustness"]="~3 min"
    ["attribution"]="~2 min"
    ["pinn"]="~1 min"
    ["classification"]="~1 min"
)

print_usage() {
    echo "用法: bash scripts/run_experiments.sh [all|实验名...]"
    echo ""
    echo "可用实验:"
    for exp in "${!EXPERIMENTS[@]}"; do
        printf "  %-16s ${ESTIMATED_TIMES[$exp]}\n" "$exp"
    done
    echo ""
    echo "示例:"
    echo "  bash scripts/run_experiments.sh all          # 运行全部"
    echo "  bash scripts/run_experiments.sh baseline     # 仅运行基线对比"
    echo "  bash scripts/run_experiments.sh baseline pinn ablation"
}

# --- Activate conda ---
if command -v conda &>/dev/null; then
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
        conda activate "${PICASSO_ENV:-picasso}" 2>/dev/null || true
    fi
fi

# --- Parse args ---
SELECTED=()
if [ $# -eq 0 ] || [ "$1" = "all" ]; then
    SELECTED=("${!EXPERIMENTS[@]}")
elif [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    print_usage
    exit 0
else
    for arg in "$@"; do
        if [ -n "${EXPERIMENTS[$arg]+x}" ]; then
            SELECTED+=("$arg")
        else
            err "未知实验: $arg"
            print_usage
            exit 1
        fi
    done
fi

mkdir -p "$LOG_DIR" "$RESULTS_DIR"

# --- Run ---
START_TIME=$(date +%s)
PASS=0; FAIL=0

echo "============================================"
echo "  Picasso — 实验执行"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  实验数: ${#SELECTED[@]}"
echo "============================================"
echo ""

cd "$PROJECT_ROOT"

for exp_name in "${SELECTED[@]}"; do
    script="${EXPERIMENTS[$exp_name]}"
    log_file="$LOG_DIR/${exp_name}_${TIMESTAMP}.log"

    info "[$((PASS+FAIL+1))/${#SELECTED[@]}] ${exp_name} (预计 ${ESTIMATED_TIMES[$exp_name]})"

    if python "$script" > "$log_file" 2>&1; then
        log "  ${exp_name} — 通过"
        PASS=$((PASS + 1))
    else
        err "  ${exp_name} — 失败 (日志: ${log_file})"
        tail -5 "$log_file"
        FAIL=$((FAIL + 1))
    fi
    echo ""
done

ELAPSED=$(($(date +%s) - START_TIME))

echo "============================================"
printf "  完成: ${GREEN}%d 通过${NC}" "$PASS"
if [ $FAIL -gt 0 ]; then
    printf ", ${RED}%d 失败${NC}" "$FAIL"
fi
printf "  (耗时 %dm %ds)\n" $((ELAPSED/60)) $((ELAPSED%60))
echo "============================================"

exit $FAIL
