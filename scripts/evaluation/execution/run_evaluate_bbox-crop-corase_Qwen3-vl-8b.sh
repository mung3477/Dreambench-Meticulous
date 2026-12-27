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


REF_DIR="${REF_DIR:-${DATA_ROOT}/assets/data/amzn}"

# Resolve coarse rubrics directory (checks amzn-coarse, fallback to amzn_coarse if created with underscore)
if [ -d "${DATA_ROOT}/assets/rubrics/amzn_coarse" ] && [ ! -d "${DATA_ROOT}/assets/rubrics/amzn-coarse" ]; then
    DEFAULT_RUBRICS_DIR="${DATA_ROOT}/assets/rubrics/amzn_coarse"
else
    DEFAULT_RUBRICS_DIR="${DATA_ROOT}/assets/rubrics/amzn-coarse"
fi
RUBRICS_DIR="${RUBRICS_DIR:-${DEFAULT_RUBRICS_DIR}}"

SAMPLING_MODEL_DIR="${SAMPLING_MODEL_DIR:-amzn_distorted/flux-klein}"
SAMPLES_BASE_DIR="${SAMPLES_BASE_DIR:-${DATA_ROOT}/samples/${SAMPLING_MODEL_DIR}}"

OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-${PROJECT_ROOT}/outputs/bbox_crop_coarse_eval/${SAMPLING_MODEL_DIR}}"
RATING_BASE_DIR="${RATING_BASE_DIR:-${PROJECT_ROOT}/rating/${SAMPLING_MODEL_DIR}}"

# Shared cache file across all models (isolates coarse Reference image detections)
SHARED_CACHE_FILE="${SHARED_CACHE_FILE:-${OUTPUT_BASE_DIR}/bbox_detections_cache_coarse.json}"

# Virtual environments with fallback
VENV_VLLM="${VENV_VLLM:-${PROJECT_ROOT}/.venv-vllm}"
VENV_RERANKER="${VENV_RERANKER:-${PROJECT_ROOT}/.venv-qwen-reranker}"

# Resolve Python executables with fallbacks
VLLM_PY="${VENV_VLLM}/bin/python"
if [ ! -f "${VLLM_PY}" ]; then
    VLLM_PY="$(command -v python3)"
fi

RERANKER_PY="${VENV_RERANKER}/bin/python"
if [ ! -f "${RERANKER_PY}" ]; then
    if [ -f "${VENV_VLLM}/bin/python" ]; then
        RERANKER_PY="${VENV_VLLM}/bin/python"
    else
        RERANKER_PY="$(command -v python3)"
    fi
fi

# Models/Distortions to evaluate
SAMPLING_MODELS=(original noised-{0.625,0.25}x_masked-dino-adaptive_height-ratio-1.0_timestep-10)

BBOX_MARGIN=0.15
MIN_CROP_SIZES=224
METRICS=${METRICS:-"ours"}
CUDA_DEVICE="${CUDA_DEVICE:-6}"
JUDGE_MODEL="${JUDGE_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct)}"
DETECTOR_MODEL="${DETECTOR_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-32B-Instruct)}"

# Parse CLI arguments
EXTRA_ARGS=()
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --judge_model|--judge-model)
            JUDGE_MODEL="$2"
            shift 2
            ;;
        --detector_model|--detector-model)
            DETECTOR_MODEL="$2"
            shift 2
            ;;
        --cuda|--cuda_device)
            CUDA_DEVICE="$2"
            shift 2
            ;;
        --metrics)
            METRICS="$2"
            shift 2
            ;;
        --crop_sizes|--crop-sizes|--min_crop_sizes|--min-crop-sizes)
            IFS=',' read -r -a MIN_CROP_SIZES <<< "$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

mkdir -p "${OUTPUT_BASE_DIR}" "${RATING_BASE_DIR}"

# ==============================================================================
# Metric Partitioning across Virtual Environments
# ==============================================================================
VLLM_METRICS=()
EMBED_METRICS=()

for m in $METRICS; do
    if [[ "$m" =~ ^(ours|visual-likert-scale_vlm)$ ]]; then
        VLLM_METRICS+=("$m")
    elif [[ "$m" =~ ^(clip|dino|qwen_reranker|visual-likert-scale_.*)$ ]]; then
        EMBED_METRICS+=("$m")
    fi
done

echo "======================================================================"
echo " BBox-Crop Unified Evaluation Orchestrator (Crop Size Ablation)"
echo " CUDA Device:             ${CUDA_DEVICE}"
echo " Judge Model:             ${JUDGE_MODEL}"
echo " Detector Model:          ${DETECTOR_MODEL}"
echo " Models to evaluate:      ${SAMPLING_MODELS[*]}"
echo " Crop Sizes:              ${MIN_CROP_SIZES[*]}"
echo " VLM Metrics (.venv-vllm): ${VLLM_METRICS[*]:-None}"
echo " Embedding Metrics:       ${EMBED_METRICS[*]:-None}"
echo "======================================================================"

# ==============================================================================
# Multi-Model Evaluation Loop
# ==============================================================================
for MODEL in "${SAMPLING_MODELS[@]}"; do
    SDG_DIR="${SAMPLES_BASE_DIR}/${MODEL}"
    MODEL_OUTPUT_DIR="${OUTPUT_BASE_DIR}/${MODEL}"
    MODEL_RATING_DIR="${RATING_BASE_DIR}/${MODEL}"

    if [ ! -d "${SDG_DIR}" ]; then
        echo "[Warning] SDG directory not found: ${SDG_DIR}. Skipping..."
        continue
    fi

    mkdir -p "${MODEL_OUTPUT_DIR}" "${MODEL_RATING_DIR}"

    echo ""
    echo "======================================================================"
    echo " Evaluating Model/Distortion: ${MODEL}"
    echo " SDG Directory:    ${SDG_DIR}"
    echo " Output Directory: ${MODEL_OUTPUT_DIR}"
    echo " Rating Directory: ${MODEL_RATING_DIR}"
    echo "======================================================================"

    # --------------------------------------------------------------------------
    # Step 1: High-Throughput BBox Detection (vLLM) -> Populates Shared Cache
    # --------------------------------------------------------------------------
    echo ">>> [Step 1/2] Running BBox Detection via vLLM for ${MODEL}..."
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${VLLM_PY}" "${PROJECT_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py" \
        --ref_dir "${REF_DIR}" \
        --sdg_dir "${SDG_DIR}" \
        --rubrics_dir "${RUBRICS_DIR}" \
        --output_dir "${MODEL_OUTPUT_DIR}" \
        --rating_dir "${MODEL_RATING_DIR}" \
        --cache_file "${SHARED_CACHE_FILE}" \
        --detector_model "${DETECTOR_MODEL}" \
        --backend vllm \
        --metrics none \
        "${EXTRA_ARGS[@]}"

    # --------------------------------------------------------------------------
    # Step 2: Multi-Crop-Size Evaluation Loop
    # --------------------------------------------------------------------------
    for MIN_CROP_SIZE in "${MIN_CROP_SIZES[@]}"; do
        echo ""
        echo "----------------------------------------------------------------------"
        echo " Model: ${MODEL} | Crop Size: ${MIN_CROP_SIZE}"
        echo "----------------------------------------------------------------------"

        # ----------------------------------------------------------------------
        # Step 2a: VLM-based Evaluation (Ours, Visual-Likert-VLM via .venv-vllm)
        # ----------------------------------------------------------------------
        if [ ${#VLLM_METRICS[@]} -gt 0 ]; then
            echo ">>> [Step 2a/2] Running VLM Metrics (${VLLM_METRICS[*]}) with judge ${JUDGE_MODEL} for ${MODEL} (crop size ${MIN_CROP_SIZE}, suffix: coarse)..."
            CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${VLLM_PY}" "${PROJECT_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py" \
                --ref_dir "${REF_DIR}" \
                --sdg_dir "${SDG_DIR}" \
                --rubrics_dir "${RUBRICS_DIR}" \
                --output_dir "${MODEL_OUTPUT_DIR}" \
                --rating_dir "${MODEL_RATING_DIR}" \
                --cache_file "${SHARED_CACHE_FILE}" \
                --judge_model "${JUDGE_MODEL}" \
                --backend vllm \
                --metrics "${VLLM_METRICS[@]}" \
                --bbox_margin "${BBOX_MARGIN}" \
                --min_crop_size "${MIN_CROP_SIZE}" \
                --output_tag_suffix "coarse" \
                --append_crop_size \
                --save_visualizations \
                --skip_if_done \
                "${EXTRA_ARGS[@]}"
        fi

        # ----------------------------------------------------------------------
        # Step 2b: Embedding & CrossEncoder Evaluation (CLIP / DINO / Qwen-Reranker)
        # ----------------------------------------------------------------------
        if [ ${#EMBED_METRICS[@]} -gt 0 ]; then
            echo ">>> [Step 2b/2] Running Embedding/Reranker Metrics (${EMBED_METRICS[*]}) for ${MODEL} (crop size ${MIN_CROP_SIZE}, suffix: coarse)..."
            CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${RERANKER_PY}" "${PROJECT_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py" \
                --ref_dir "${REF_DIR}" \
                --sdg_dir "${SDG_DIR}" \
                --rubrics_dir "${RUBRICS_DIR}" \
                --output_dir "${MODEL_OUTPUT_DIR}" \
                --rating_dir "${MODEL_RATING_DIR}" \
                --cache_file "${SHARED_CACHE_FILE}" \
                --metrics "${EMBED_METRICS[@]}" \
                --bbox_margin "${BBOX_MARGIN}" \
                --min_crop_size "${MIN_CROP_SIZE}" \
                --output_tag_suffix "coarse" \
                --append_crop_size \
                --save_visualizations \
                --skip_if_done \
                "${EXTRA_ARGS[@]}"
        fi

        echo ">>> Finished evaluation for ${MODEL} with crop size ${MIN_CROP_SIZE}. Ratings saved to ${MODEL_RATING_DIR}/*_coarse_bbox-crop_results.json"
    done
done

echo ""
echo "======================================================================"
echo " All evaluations completed across models: ${SAMPLING_MODELS[*]}"
echo " Crop sizes evaluated: ${MIN_CROP_SIZES[*]}"
echo " Rating outputs stored under: ${RATING_BASE_DIR}"
echo "======================================================================"
