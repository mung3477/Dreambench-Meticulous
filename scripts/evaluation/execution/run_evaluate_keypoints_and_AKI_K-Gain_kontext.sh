#!/bin/bash
set -e

# ==============================================================================
# Base Configuration & Paths
# ==============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"


DATA_DIR="/dataset/woosung/Dreambench-Meticulous/assets/data/amzn"
DATA_ROOT="${DATA_ROOT:-/dataset/woosung/Dreambench-Meticulous}"

REF_DIR="${REF_DIR:-${DATA_ROOT}/assets/data/amzn}"
SAMPLING_MODEL_DIR="${SAMPLING_MODEL_DIR:-amzn_distorted/flux-kontext}"
SAMPLES_BASE_DIR="${SAMPLES_BASE_DIR:-${DATA_ROOT}/samples/${SAMPLING_MODEL_DIR}}"
RATING_BASE_DIR="${RATING_BASE_DIR:-${PROJECT_ROOT}/rating/${SAMPLING_MODEL_DIR}}"

# OmniGlue weights paths
DEFAULT_MODELS_DIR="${PROJECT_ROOT}/models"
if [ ! -d "${DEFAULT_MODELS_DIR}" ] && [ -d "/dataset/woosung/models" ]; then
    DEFAULT_MODELS_DIR="/dataset/woosung/models"
fi
OG_EXPORT="${OG_EXPORT:-${DEFAULT_MODELS_DIR}/og_export}"
SP_EXPORT="${SP_EXPORT:-${DEFAULT_MODELS_DIR}/sp_v6}"
DINO_EXPORT="${DINO_EXPORT:-${DEFAULT_MODELS_DIR}/dinov2_vitb14_pretrain.pth}"

# Resolve Python executable with environment fallbacks
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
    for candidate in \
        "${PROJECT_ROOT}/.venv-AKI/bin/python" \
        "${PROJECT_ROOT}/.venv-omniglue/bin/python" \
        "${PROJECT_ROOT}/.venv/bin/python" \
        "/home/gpuuser/miniforge3/envs/smolvla/bin/python" \
        "$(command -v python3)"; do
        if [ -x "${candidate}" ]; then
            PYTHON_BIN="${candidate}"
            break
        fi
    done
fi

# Default evaluation settings
CUDA_DEVICE="${CUDA_DEVICE:-4}"
BASELINE_MODEL="${BASELINE_MODEL:-original}"
TAU="${TAU:-0.0}"
MATCH_THRESHOLD="${MATCH_THRESHOLD:-0.02}"
SKIP_IF_DONE=true
MOCK=false
ALL_PAIRS=false
SAVE_PAIRWISE_JSON=true
MODELS=()
EXTRA_EVAL_ARGS=()

# ==============================================================================
# Parse Command-Line Arguments
# ==============================================================================
print_usage() {
    cat << EOF
Usage: $(basename "$0") [OPTIONS]

Sequential orchestrator for keypoint evaluation (eval_AKI.py) and pairwise AKI / K_Gain calculation (calculate_aki.py).

Options:
  --samples_dir DIR        Directory containing sample model folders (default: \${SAMPLES_BASE_DIR})
  --rating_dir DIR         Directory to save rating results (default: \${RATING_BASE_DIR})
  --data_dir DIR           Directory containing reference images (default: \${REF_DIR})
  --models M1 M2 ...       Specific models to evaluate (default: all subdirectories in samples_dir)
  --baseline_model MODEL   Baseline model for AKI / K_Gain comparison (default: original)
  --all_pairs              Calculate AKI & K_Gain for all model permutations
  --cuda INT               CUDA device index (default: 0)
  --tau FLOAT              Threshold tau for K_Gain (default: 0.0)
  --match_threshold FLOAT  OmniGlue confidence threshold (default: 0.02)
  --og_export PATH         Path to OmniGlue weights export (default: ./models/og_export)
  --sp_export PATH         Path to SuperPoint export (default: ./models/sp_v6)
  --dino_export PATH       Path to DINOv2 weights (default: ./models/dinov2_vitb14_pretrain.pth)
  --python_bin PATH        Python binary to use
  --skip_if_done           Skip keypoint extraction if JSON already exists
  --mock                   Run in mock mode (dry run without weights/GPU)
  -h, --help               Show this help message and exit
EOF
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --samples_dir|--samples-dir)
            SAMPLES_BASE_DIR="$2"
            shift 2
            ;;
        --rating_dir|--rating-dir)
            RATING_BASE_DIR="$2"
            shift 2
            ;;
        --data_dir|--data-dir)
            REF_DIR="$2"
            shift 2
            ;;
        --models)
            shift
            while [[ "$#" -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS+=("$1")
                shift
            done
            ;;
        --baseline_model|--baseline-model)
            BASELINE_MODEL="$2"
            shift 2
            ;;
        --all_pairs|--all-pairs)
            ALL_PAIRS=true
            shift
            ;;
        --cuda|--cuda_device)
            CUDA_DEVICE="$2"
            shift 2
            ;;
        --tau)
            TAU="$2"
            shift 2
            ;;
        --match_threshold|--match-threshold)
            MATCH_THRESHOLD="$2"
            shift 2
            ;;
        --og_export|--og-export)
            OG_EXPORT="$2"
            shift 2
            ;;
        --sp_export|--sp-export)
            SP_EXPORT="$2"
            shift 2
            ;;
        --dino_export|--dino-export)
            DINO_EXPORT="$2"
            shift 2
            ;;
        --python_bin|--python-bin)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --skip_if_done|--skip-if-done)
            SKIP_IF_DONE=true
            shift
            ;;
        --mock)
            MOCK=true
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            EXTRA_EVAL_ARGS+=("$1")
            shift
            ;;
    esac
done

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"

mkdir -p "${RATING_BASE_DIR}"

echo "======================================================================"
echo " Sequential Keypoint & AKI / K-Gain Evaluation Orchestrator"
echo "======================================================================"
echo " Project Root:       ${PROJECT_ROOT}"
echo " Python Binary:      ${PYTHON_BIN}"
echo " CUDA Device:        ${CUDA_DEVICE}"
echo " Samples Base Dir:   ${SAMPLES_BASE_DIR}"
echo " Rating Base Dir:    ${RATING_BASE_DIR}"
echo " Reference Dir:      ${REF_DIR}"
echo " Baseline Model:     ${BASELINE_MODEL}"
echo " Tau Threshold:      ${TAU}"
echo " Match Threshold:    ${MATCH_THRESHOLD}"
echo " Mock Mode:          ${MOCK}"
echo " Models to evaluate: ${MODELS[*]:-All in samples_dir}"
echo "======================================================================"

# ==============================================================================
# Step 1: Sequential Keypoint Extraction (eval_AKI.py)
# ==============================================================================
echo ""
echo ">> [Step 1/2] Running Reference Keypoint Extraction via eval_AKI.py..."

EVAL_CMD=(
    "${PYTHON_BIN}"
    "${PROJECT_ROOT}/scripts/evaluation/eval_AKI.py"
    "--samples_dir" "${SAMPLES_BASE_DIR}"
    "--rating_dir" "${RATING_BASE_DIR}"
    "--data_dir" "${REF_DIR}"
    "--match_threshold" "${MATCH_THRESHOLD}"
    "--og_export" "${OG_EXPORT}"
    "--sp_export" "${SP_EXPORT}"
    "--dino_export" "${DINO_EXPORT}"
)

if [ "${#MODELS[@]}" -gt 0 ]; then
    EVAL_CMD+=("--model" "${MODELS[@]}")
fi

if [ "${SKIP_IF_DONE}" = true ]; then
    EVAL_CMD+=("--skip_if_done")
fi

if [ "${MOCK}" = true ]; then
    EVAL_CMD+=("--mock")
fi

if [ "${#EXTRA_EVAL_ARGS[@]}" -gt 0 ]; then
    EVAL_CMD+=("${EXTRA_EVAL_ARGS[@]}")
fi

"${EVAL_CMD[@]}"

echo ">> [Step 1/2] Keypoint extraction finished successfully."

# ==============================================================================
# Step 2: Downstream Pairwise AKI & K_Gain Calculation (calculate_aki.py)
# ==============================================================================
echo ""
echo ">> [Step 2/2] Running Pairwise AKI and K_Gain Calculation via calculate_aki.py..."

CALC_CMD=(
    "${PYTHON_BIN}"
    "${PROJECT_ROOT}/scripts/evaluation/utils/calculate_aki.py"
    "--rating_dir" "${RATING_BASE_DIR}"
    "--tau" "${TAU}"
)

if [ "${ALL_PAIRS}" = true ]; then
    CALC_CMD+=("--all_pairs")
else
    CALC_CMD+=("--baseline_model" "${BASELINE_MODEL}")
fi

if [ "${SAVE_PAIRWISE_JSON}" = true ]; then
    CALC_CMD+=("--save_pairwise_json")
fi

"${CALC_CMD[@]}"

echo ""
echo "======================================================================"
echo " Evaluation Pipeline Completed Successfully!"
echo " Summary CSV: ${RATING_BASE_DIR}/aki_summary/aki_gain_summary.csv"
echo " Summary Log: ${RATING_BASE_DIR}/aki_summary/log/aki_gain_summary.log"
echo "======================================================================"

