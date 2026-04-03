#!/usr/bin/env bash
#
# run_pipeline.sh — EN→HI Machine Translation Evaluation Pipeline
# =================================================================
# Usage:
#   chmod +x run_pipeline.sh
#   ./run_pipeline.sh              # Run everything
#   ./run_pipeline.sh --step 1     # Generate translations
#   ./run_pipeline.sh --step 2     # Compute automatic metrics
#   ./run_pipeline.sh --step 3g    # Generate human eval sheets
#   ./run_pipeline.sh --step 3p    # Process completed human eval sheets
#   ./run_pipeline.sh --step 4     # Correlation analysis
#   ./run_pipeline.sh --skip-human # Steps 1, 2 only (skip human eval)
#   ./run_pipeline.sh --cpu        # Force CPU mode
#

set -euo pipefail

# ─── Configuration ─────────────────────────────────────────────
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="${PROJECT_DIR}/outputs"
CONDA_ENV="pyg"
LOG_DIR="${PROJECT_DIR}/logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

NUM_SENTENCES=15
USE_CPU=false
SKIP_HUMAN=false
RUN_STEP="all"

# ─── Colors ────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# ─── Parse Arguments ──────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --step)     RUN_STEP="$2"; shift 2 ;;
        --cpu)      USE_CPU=true; shift ;;
        --skip-human) SKIP_HUMAN=true; shift ;;
        --sentences) NUM_SENTENCES="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo "  --step STEP       Run specific step: 1, 2, 3g, 3p, 4, or all"
            echo "  --cpu             Force CPU mode"
            echo "  --skip-human      Skip human evaluation"
            echo "  --sentences N     Number of sentences to translate (default: 15)"
            echo "  -h, --help        Show this help"
            exit 0 ;;
        *) echo -e "${RED}Unknown option: $1${NC}"; exit 1 ;;
    esac
done

# ─── Helpers ──────────────────────────────────────────────────
log_header() {
    echo ""
    echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║${BOLD}  $1${NC}"
    echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}
log_info()    { echo -e "${CYAN}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[  OK]${NC} $1"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error()   { echo -e "${RED}[FAIL]${NC} $1"; }

check_file() {
    if [[ -f "$1" ]]; then log_success "Found: $1"; return 0
    else log_error "Missing: $1"; return 1; fi
}

elapsed() {
    local diff=$(( $(date +%s) - $1 ))
    echo "$((diff/60))m $((diff%60))s"
}

# ─── Pre-flight ───────────────────────────────────────────────
log_header "PRE-FLIGHT CHECKS"

# Activate conda env
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "/opt/conda/etc/profile.d/conda.sh" ]]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    log_error "Could not find conda.sh. Edit this script with your conda path."
    exit 1
fi

conda activate "$CONDA_ENV"
log_success "Conda env: $CONDA_ENV ($(which python))"

PYTHON=python
PY_VERSION=$($PYTHON --version 2>&1)
log_info "Python: $PY_VERSION"

# GPU check
if $USE_CPU; then
    log_warn "CPU mode forced via --cpu"
    HAS_GPU=false
else
    if $PYTHON -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
        GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
        GPU_MEM=$($PYTHON -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_mem/1e9:.1f} GB')" 2>/dev/null || echo "unknown")
        log_success "GPU: $GPU_NAME ($GPU_MEM)"
        HAS_GPU=true
    else
        log_warn "No GPU detected. Using CPU."
        HAS_GPU=false
        USE_CPU=true
    fi
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
log_success "Output: $OUTPUT_DIR"
log_success "Logs:   $LOG_DIR"

# ─── Install any missing packages ─────────────────────────────
log_info "Checking dependencies..."
for pkg in sacrebleu bert_score nltk; do
    if ! $PYTHON -c "import $pkg" 2>/dev/null; then
        log_warn "$pkg not found — installing..."
        pip install "$pkg" -q
    fi
done
log_success "All dependencies available."


# ═══════════════════════════════════════════════════════════════
# STEP 1: GENERATE TRANSLATIONS
# ═══════════════════════════════════════════════════════════════
run_step1() {
    log_header "STEP 1/4 — GENERATING EN→HI TRANSLATIONS"
    log_info "Models: OPUS-MT, NLLB, mBART-50, M2M-100"
    log_info "Sentences: ${NUM_SENTENCES}"
    echo ""

    local start=$(date +%s)

    # Patch sentence count if needed
    if [[ "$NUM_SENTENCES" != "15" ]]; then
        sed "s|NUM_SENTENCES = 15|NUM_SENTENCES = ${NUM_SENTENCES}|g" \
            "${PROJECT_DIR}/step1_generate_translations.py" \
            > "${PROJECT_DIR}/_step1_patched.py"
        $PYTHON "${PROJECT_DIR}/_step1_patched.py" 2>&1 | tee "${LOG_DIR}/step1_${TIMESTAMP}.log"
        rm -f "${PROJECT_DIR}/_step1_patched.py"
    else
        $PYTHON "${PROJECT_DIR}/step1_generate_translations.py" 2>&1 | tee "${LOG_DIR}/step1_${TIMESTAMP}.log"
    fi

    log_success "Step 1 complete in $(elapsed $start)"
    check_file "${OUTPUT_DIR}/translations.json"
    check_file "${OUTPUT_DIR}/source_sentences.json"
}


# ═══════════════════════════════════════════════════════════════
# STEP 2: AUTOMATIC METRICS
# ═══════════════════════════════════════════════════════════════
run_step2() {
    log_header "STEP 2/4 — COMPUTING AUTOMATIC METRICS"
    log_info "Metrics: BLEU, chrF, TER, METEOR, BERTScore"
    echo ""

    if ! check_file "${OUTPUT_DIR}/translations.json"; then
        log_error "Run step 1 first."; return 1
    fi

    local start=$(date +%s)
    $PYTHON "${PROJECT_DIR}/step2_automatic_metrics.py" 2>&1 | tee "${LOG_DIR}/step2_${TIMESTAMP}.log"

    log_success "Step 2 complete in $(elapsed $start)"
    check_file "${OUTPUT_DIR}/automatic_scores.csv"
    check_file "${OUTPUT_DIR}/automatic_scores_by_model.csv"
}


# ═══════════════════════════════════════════════════════════════
# STEP 3: HUMAN EVALUATION
# ═══════════════════════════════════════════════════════════════
run_step3_generate() {
    log_header "STEP 3a/4 — GENERATING HUMAN EVALUATION SHEETS"

    if ! check_file "${OUTPUT_DIR}/translations.json"; then
        log_error "Run step 1 first."; return 1
    fi

    $PYTHON "${PROJECT_DIR}/step3_human_evaluation.py" generate 2>&1 | tee "${LOG_DIR}/step3g_${TIMESTAMP}.log"

    log_success "Annotation sheets generated."
    echo ""
    echo -e "${YELLOW}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${YELLOW}║  ACTION REQUIRED:                                          ║${NC}"
    echo -e "${YELLOW}║                                                            ║${NC}"
    echo -e "${YELLOW}║  1. Distribute annotation_evaluator_[1-5].xlsx to          ║${NC}"
    echo -e "${YELLOW}║     5 evaluators who know both English and Hindi.           ║${NC}"
    echo -e "${YELLOW}║                                                            ║${NC}"
    echo -e "${YELLOW}║  2. They rate: Fluency, Adequacy, Terminology (1-5)        ║${NC}"
    echo -e "${YELLOW}║                                                            ║${NC}"
    echo -e "${YELLOW}║  3. Collect files back into outputs/                       ║${NC}"
    echo -e "${YELLOW}║                                                            ║${NC}"
    echo -e "${YELLOW}║  4. Run: ./run_pipeline.sh --step 3p                       ║${NC}"
    echo -e "${YELLOW}╚══════════════════════════════════════════════════════════════╝${NC}"
}

run_step3_process() {
    log_header "STEP 3b/4 — PROCESSING HUMAN EVALUATIONS"

    local found=0
    for i in 1 2 3 4 5; do
        [[ -f "${OUTPUT_DIR}/annotation_evaluator_${i}.xlsx" ]] && ((found++))
    done

    if [[ $found -eq 0 ]]; then
        log_error "No completed annotation files found."; return 1
    fi
    log_info "Found $found / 5 annotation files."

    $PYTHON "${PROJECT_DIR}/step3_human_evaluation.py" process 2>&1 | tee "${LOG_DIR}/step3p_${TIMESTAMP}.log"

    log_success "Human evaluation processing complete."
    check_file "${OUTPUT_DIR}/human_scores_by_model.csv"
    check_file "${OUTPUT_DIR}/human_scores_per_summary.csv"
}


# ═══════════════════════════════════════════════════════════════
# STEP 4: CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════
run_step4() {
    log_header "STEP 4/4 — CORRELATION ANALYSIS"
    log_info "Pearson (system-level) + Spearman (sentence-level)"
    echo ""

    if ! check_file "${OUTPUT_DIR}/automatic_scores.csv"; then
        log_error "Run step 2 first."; return 1
    fi
    if ! check_file "${OUTPUT_DIR}/human_scores_per_summary.csv"; then
        log_error "Run step 3p first."; return 1
    fi

    local start=$(date +%s)
    $PYTHON "${PROJECT_DIR}/step4_correlation_analysis.py" 2>&1 | tee "${LOG_DIR}/step4_${TIMESTAMP}.log"

    log_success "Step 4 complete in $(elapsed $start)"
    check_file "${OUTPUT_DIR}/system_level_correlations.csv"
    check_file "${OUTPUT_DIR}/summary_level_correlations.csv"
    [[ -f "${OUTPUT_DIR}/correlation_heatmaps.png" ]] && log_success "Heatmap: correlation_heatmaps.png"
    [[ -f "${OUTPUT_DIR}/scatter_grid.png" ]] && log_success "Scatter: scatter_grid.png"
}


# ═══════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════
print_summary() {
    log_header "PIPELINE COMPLETE"
    echo -e "${BOLD}Output files:${NC}"
    if [[ -d "$OUTPUT_DIR" ]]; then
        ls -lh "$OUTPUT_DIR"/ 2>/dev/null | grep -v "^total" | awk '{printf "  %-50s %s\n", $NF, $5}'
    fi
    echo ""
    log_success "All results in: ${OUTPUT_DIR}/"
}


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
PIPELINE_START=$(date +%s)

case "$RUN_STEP" in
    1)  run_step1 ;;
    2)  run_step2 ;;
    3g) run_step3_generate ;;
    3p) run_step3_process ;;
    4)  run_step4 ;;
    all)
        run_step1
        run_step2
        if $SKIP_HUMAN; then
            log_warn "Skipping human evaluation (--skip-human)"
        else
            run_step3_generate
            echo ""
            log_warn "Pipeline paused. Complete human evaluation, then:"
            echo "  ./run_pipeline.sh --step 3p"
            echo "  ./run_pipeline.sh --step 4"
        fi
        ;;
    *)  log_error "Unknown step: $RUN_STEP (valid: 1, 2, 3g, 3p, 4, all)"; exit 1 ;;
esac

echo ""
log_info "Total elapsed: $(elapsed $PIPELINE_START)"
print_summary
conda deactivate 2>/dev/null || true
