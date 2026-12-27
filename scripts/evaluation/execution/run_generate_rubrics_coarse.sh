#!/bin/bash
# Resolve checkpoint paths portably: keep the absolute H100 checkpoint path when
# it exists on this host; otherwise fall back to the HF hub name (resolved via
# HF_HOME / HF_HUB_CACHE, e.g. offline from a local hub cache).
_resolve_model() { if [ -d "$1" ]; then echo "$1"; else echo "$2"; fi; }
set -e


# ==============================================================================
# Base Configuration & Paths
# ==============================================================================
DATA_ROOT="${DATA_ROOT:-/dataset/woosung/Dreambench-Meticulous}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

DATA_DIR="${DATA_DIR:-${DATA_ROOT}/assets/data/amzn}"

# Virtual environment python resolution with fallback
VENV_VLLM="${VENV_VLLM:-${PROJECT_ROOT}/.venv-vllm}"
PYTHON_BIN="${VENV_VLLM}/bin/python"
if [ ! -f "${PYTHON_BIN}" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

# Target generation script
GENERATE_SCRIPT="${PROJECT_ROOT}/scripts/evaluation/generate_rubrics_efficient.py"

# Default Execution Configuration
CUDA_DEVICE="${CUDA_DEVICE:-6}"
MODEL_NAME="${MODEL_NAME:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-32B-Instruct)}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GPU_MEM="${GPU_MEM:-0.9}"
GRANULARITIES="${GRANULARITIES:-coarse}"

# Parse CLI arguments
EXTRA_ARGS=()
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --granularity|-g)
            GRANULARITIES="$2"
            shift 2
            ;;
        --cuda|--cuda_device|-d)
            CUDA_DEVICE="$2"
            shift 2
            ;;
        --model|-m)
            MODEL_NAME="$2"
            shift 2
            ;;
        --batch_size|-b)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --data_root)
            DATA_ROOT="$2"
            DATA_DIR="${DATA_ROOT}/assets/data/amzn"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

for GRANULARITY in $GRANULARITIES; do
    echo "=============================================================================="
    echo "Running Rubric Generation for Granularity: [${GRANULARITY}]"
    echo "=============================================================================="

    case "${GRANULARITY}" in
        coarse)
            PROMPT_FILE="user_prompt_generate_rubric_comprehensive_bbox-titles-coarse.txt"
            TARGET_RUBRICS_DIR="${DATA_ROOT}/assets/rubrics/amzn-coarse"
            ;;
        fine)
            PROMPT_FILE="user_prompt_generate_rubric_comprehensive_bbox-titles-fine.txt"
            TARGET_RUBRICS_DIR="${DATA_ROOT}/assets/rubrics/amzn-fine"
            ;;
        both|*)
            PROMPT_FILE="user_prompt_generate_rubric_comprehensive_bbox-titles-coarseNfine.txt"
            TARGET_RUBRICS_DIR="${DATA_ROOT}/assets/rubrics/amzn"
            ;;
    esac

    mkdir -p "${TARGET_RUBRICS_DIR}"

    echo "Using Prompt File : ${PROMPT_FILE}"
    echo "Saving Rubrics To : ${TARGET_RUBRICS_DIR}"
    echo "CUDA Device       : ${CUDA_DEVICE}"
    echo "Model             : ${MODEL_NAME}"
    echo "Python Executable : ${PYTHON_BIN}"
    echo "------------------------------------------------------------------------------"

    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" "${GENERATE_SCRIPT}" \
        --granularity "${GRANULARITY}" \
        --rubrics_dir "${TARGET_RUBRICS_DIR}" \
        --prompt_file "${PROMPT_FILE}" \
        --data_dir "${DATA_DIR}" \
        --root_dir "${PROJECT_ROOT}" \
        --model_name "${MODEL_NAME}" \
        --batch_size "${BATCH_SIZE}" \
        --gpu_memory_utilization "${GPU_MEM}" \
        --use_vllm \
        "${EXTRA_ARGS[@]}"

    echo "Finished Rubric Generation for Granularity: [${GRANULARITY}]"
    echo ""
done

echo "All rubric generations completed successfully."

