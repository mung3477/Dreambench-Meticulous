#!/bin/bash
# Resolve checkpoint paths portably: keep the absolute H100 checkpoint path when
# it exists on this host; otherwise fall back to the HF hub name (resolved via
# HF_HOME / HF_HUB_CACHE, e.g. offline from a local hub cache).
_resolve_model() { if [ -d "$1" ]; then echo "$1"; else echo "$2"; fi; }
set -e


# ==============================================================================
# Base Configuration & Paths
# ==============================================================================
DATA_ROOT="/dataset/woosung/Dreambench-Meticulous"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

DATA_DIR="${DATA_DIR:-${DATA_ROOT}/assets/data/amzn}"
RUBRICS_DIR="${RUBRICS_DIR:-${DATA_ROOT}/assets/rubrics/amzn}"

SAMPLING_MODEL_DIR="${SAMPLING_MODEL_DIR:-amzn_distorted/flux-klein}"
SAMPLES_DIR="${SAMPLES_DIR:-${DATA_ROOT}/samples/${SAMPLING_MODEL_DIR}}"
RATING_DIR="${RATING_DIR:-${PROJECT_ROOT}/rating/${SAMPLING_MODEL_DIR}}"

SCRIPT_PATH="${SCRIPT_PATH:-${PROJECT_ROOT}/scripts/evaluation/evaluate_compositional_efficient.py}"
EVALUATION_PROMPT="${EVALUATION_PROMPT:-${PROJECT_ROOT}/prompts/user_prompt_evaluate_with_rubric_wo-importance_integer-scale.txt}"

# Virtual environment python resolution with fallback
VENV_VLLM="${VENV_VLLM:-${PROJECT_ROOT}/.venv-vllm}"
PYTHON_BIN="${VENV_VLLM}/bin/python"
if [ ! -f "${PYTHON_BIN}" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

# Models/Distortions to evaluate
SAMPLING_MODELS=(original noised-{0.625,0.25}x_masked-dino-adaptive_height-ratio-1.0_timestep-10)
MODES=${MODES:-"each_item"}
CUDA_DEVICE="${CUDA_DEVICE:-4}"
JUDGE_MODEL="${JUDGE_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct)}"

# Parse CLI arguments
EXTRA_ARGS=()
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --judge_model|--judge-model|-m)
            JUDGE_MODEL="$2"
            shift 2
            ;;
        --cuda|--cuda_device|-d)
            CUDA_DEVICE="$2"
            shift 2
            ;;
        --mode)
            MODES="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

mkdir -p "${RATING_DIR}"

for MODE in $MODES; do
    echo "=========================================="
    echo "Running evaluation for mode: $MODE across models: ${SAMPLING_MODELS[*]}"
    echo "Device: CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} | Model: ${JUDGE_MODEL}"
    echo "=========================================="
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "$PYTHON_BIN" "$SCRIPT_PATH" \
        --data_dir "$DATA_DIR" \
        --samples_dir "$SAMPLES_DIR" \
        --rubrics_dir "$RUBRICS_DIR" \
        --rating_dir "$RATING_DIR" \
        --root_dir "$PROJECT_ROOT" \
        --evaluation_prompt "$EVALUATION_PROMPT" \
        --mode "$MODE" \
        --model "${SAMPLING_MODELS[@]}" \
        -m "$JUDGE_MODEL" \
        --device "cuda:0" \
        --use_vllm \
        --skip_if_done \
        "${EXTRA_ARGS[@]}"
done
