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

EVAL_SCRIPT="${PROJECT_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py"

REF_DIR="${REF_DIR:-${DATA_ROOT}/assets/data/amzn}"
RUBRICS_DIR="${RUBRICS_DIR:-${DATA_ROOT}/assets/rubrics/amzn}"

SAMPLES_BASE_DIR="${SAMPLES_BASE_DIR:-${DATA_ROOT}/samples/amzn}"

OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-${PROJECT_ROOT}/outputs/bbox_crop_eval/amzn}"
RATING_BASE_DIR="${RATING_BASE_DIR:-${PROJECT_ROOT}/rating/amzn}"

# Shared detection cache sits at MODEL level (NOT variation level):
#   ${OUTPUT_BASE_DIR}/${MODEL}/bbox_detections_cache.json
# Override SHARED_CACHE_FILE in the environment to force one file for all models.
SHARED_CACHE_FILE="${SHARED_CACHE_FILE:-}"

# v2: shared REFERENCE-only detection cache. Reference images live in a shared
# assets tree, so their cache keys are identical across models. Each model SEEDS
# its cache from this file before Step 1 (skipping re-detection of ~450 shared
# reference images) and PROMOTES newly detected refs back into it after Step 1.
# Keys are restricted to reference-image entries only; SDG/variation keys are
# never moved across models. Failures are non-fatal (fall back to self-detect).
SHARED_REF_CACHE="${SHARED_REF_CACHE:-${OUTPUT_BASE_DIR}/shared_reference_detections_cache.json}"
REF_MERGE_TOOL="${SCRIPT_DIR}/merge_ref_detection_cache.py"

run_ref_merge() {
    local label="$1"
    shift
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[DRY_RUN] ref-cache ${label}"
        echo "    ${VLLM_PY} ${REF_MERGE_TOOL} $*"
        return 0
    fi
    local out
    if ! out="$("${VLLM_PY}" "${REF_MERGE_TOOL}" "$@" 2>&1)"; then
        echo "[Warning] ref-cache ${label} failed (non-fatal, model falls back to self-detection):"
        echo "${out}"
        return 0
    fi
    echo "${out}"
}

# Virtual environment with fallback
VENV_VLLM="${VENV_VLLM:-${PROJECT_ROOT}/.venv-vllm}"

# Resolve Python executable with fallback
VLLM_PY="${VENV_VLLM}/bin/python"
if [ ! -f "${VLLM_PY}" ]; then
    VLLM_PY="$(command -v python3)"
fi

# The variation tag is ALWAYS 'original' (downstream of SDG_DIR if present)
VARIATION_TAG="original"

BBOX_MARGIN="${BBOX_MARGIN:-0.15}"
MIN_CROP_SIZE="${MIN_CROP_SIZE:-224}"
METRICS="${METRICS:-ours}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
JUDGE_MODEL="${JUDGE_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct)}"
DETECTOR_MODEL="${DETECTOR_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-32B-Instruct)}"

# Parse CLI arguments (unknown args pass through to the inner script)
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
        --models)
            MODELS_FILTER="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# ==============================================================================
# Model Auto-Discovery (sorted, never hardcoded)
# ==============================================================================
shopt -s nullglob
MODEL_CANDIDATES=("${SAMPLES_BASE_DIR}"/*/)
shopt -u nullglob

MODELS=()
for CAND in "${MODEL_CANDIDATES[@]}"; do
    MODELS+=("$(basename "${CAND}")")
done

if [ ${#MODELS[@]} -eq 0 ]; then
    echo "[Warning] No model directories discovered under ${SAMPLES_BASE_DIR}. Nothing to evaluate."
    exit 0
fi

# Optional comma-separated whitelist to shard the batch across GPUs.
if [ -n "${MODELS_FILTER:-}" ]; then
    IFS=',' read -r -a FILTER_ARR <<< "${MODELS_FILTER}"
    FILTERED=()
    for MODEL in "${MODELS[@]}"; do
        for WANT in "${FILTER_ARR[@]}"; do
            if [ "${MODEL}" = "${WANT}" ]; then
                FILTERED+=("${MODEL}")
            fi
        done
    done
    if [ ${#FILTERED[@]} -eq 0 ]; then
        echo "[Warning] None of the requested models (${MODELS_FILTER}) were found under ${SAMPLES_BASE_DIR}. Nothing to evaluate."
        exit 0
    fi
    MODELS=("${FILTERED[@]}")
fi

if [ "${DRY_RUN:-0}" != "1" ]; then
    mkdir -p "${OUTPUT_BASE_DIR}" "${RATING_BASE_DIR}"
fi

echo "======================================================================"
echo " BBox-Crop Batch 'ours' Evaluator (all models under samples/amzn)"
echo " Project Root:          ${PROJECT_ROOT}"
echo " Samples Base:          ${SAMPLES_BASE_DIR}"
echo " Models discovered:     ${#MODELS[@]} -> ${MODELS[*]}"
echo " Models filter:         ${MODELS_FILTER:-<none>}"
echo " Variation Tag:         ${VARIATION_TAG}"
echo " Output Base:           ${OUTPUT_BASE_DIR}"
echo " Rating Base:           ${RATING_BASE_DIR}"
echo " CUDA Device:           ${CUDA_DEVICE}"
echo " Judge Model:           ${JUDGE_MODEL}"
echo " Detector Model:        ${DETECTOR_MODEL}"
echo " Metrics:               ${METRICS}"
echo " BBox Margin / Crop:    ${BBOX_MARGIN} / ${MIN_CROP_SIZE}"
echo " DRY_RUN:               ${DRY_RUN:-0}"
echo "======================================================================"

# ==============================================================================
# Step Invocation Helper (DRY_RUN prints the command instead of running it)
# ==============================================================================
run_step() {
    local label="$1"
    shift

    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[DRY_RUN] ${label}"
        echo "    CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} $(printf '%q ' "$@")"
        return 0
    fi

    echo ">>> ${label}"
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "$@"
}

# ==============================================================================
# Per-Model Evaluation (two separated vLLM processes: detector 32B / judge 8B)
# ==============================================================================
EVALUATED=()
SKIPPED=()
FAILED=()

evaluate_model() {
    local model="$1"

    local sdg_dir
    local model_output_dir="${OUTPUT_BASE_DIR}/${model}/${VARIATION_TAG}"
    local model_rating_dir="${RATING_BASE_DIR}/${model}/${VARIATION_TAG}"
    local model_cache_file="${SHARED_CACHE_FILE:-${OUTPUT_BASE_DIR}/${model}/bbox_detections_cache.json}"

    # Variation-level fallback: some models keep raw_meta_* directly under M.
    if [ -d "${SAMPLES_BASE_DIR}/${model}/${VARIATION_TAG}" ]; then
        sdg_dir="${SAMPLES_BASE_DIR}/${model}/${VARIATION_TAG}"
    else
        sdg_dir="${SAMPLES_BASE_DIR}/${model}"
    fi

    if [ ! -d "${sdg_dir}" ]; then
        echo "[Warning] SDG directory not found: ${sdg_dir}. Skipping..."
        return 2
    fi

    echo ""
    echo "======================================================================"
    echo " Evaluating Model: ${model}"
    echo " SDG Directory:    ${sdg_dir}"
    echo " Output Directory: ${model_output_dir}"
    echo " Rating Directory: ${model_rating_dir}"
    echo " Shared Cache:     ${model_cache_file}"
    echo "======================================================================"

    if [ "${DRY_RUN:-0}" != "1" ]; then
        mkdir -p "${model_output_dir}" "${model_rating_dir}" "$(dirname "${model_cache_file}")"
    fi

    # --------------------------------------------------------------------------
    # Step 0: Seed reference detections from the shared reference cache
    # --------------------------------------------------------------------------
    run_ref_merge "seed (${model})" \
        --mode seed \
        --shared "${SHARED_REF_CACHE}" \
        --model-cache "${model_cache_file}"

    # --------------------------------------------------------------------------
    # Step 1: BBox Detection only (vLLM detector) -> Populates Shared Cache
    # --------------------------------------------------------------------------
    if ! run_step "[Step 1/2] BBox Detection for ${model}" \
        "${VLLM_PY}" "${EVAL_SCRIPT}" \
        --ref_dir "${REF_DIR}" \
        --sdg_dir "${sdg_dir}" \
        --rubrics_dir "${RUBRICS_DIR}" \
        --output_dir "${model_output_dir}" \
        --rating_dir "${model_rating_dir}" \
        --cache_file "${model_cache_file}" \
        --detector_model "${DETECTOR_MODEL}" \
        --backend vllm \
        --metrics none \
        "${EXTRA_ARGS[@]}"; then
        echo "[Error] Step 1 (BBox detection) failed for ${model}."
        return 1
    fi

    # --------------------------------------------------------------------------
    # Step 1b: Promote this model's newly detected reference entries to shared cache
    # --------------------------------------------------------------------------
    run_ref_merge "promote (${model})" \
        --mode promote \
        --shared "${SHARED_REF_CACHE}" \
        --model-cache "${model_cache_file}"

    # --------------------------------------------------------------------------
    # Step 2: "ours" Judging (vLLM judge) -> Results + Visualizations
    # --------------------------------------------------------------------------
    if ! run_step "[Step 2/2] 'ours' Judging for ${model}" \
        "${VLLM_PY}" "${EVAL_SCRIPT}" \
        --ref_dir "${REF_DIR}" \
        --sdg_dir "${sdg_dir}" \
        --rubrics_dir "${RUBRICS_DIR}" \
        --output_dir "${model_output_dir}" \
        --rating_dir "${model_rating_dir}" \
        --cache_file "${model_cache_file}" \
        --judge_model "${JUDGE_MODEL}" \
        --backend vllm \
        --metrics "${METRICS}" \
        --bbox_margin "${BBOX_MARGIN}" \
        --min_crop_size "${MIN_CROP_SIZE}" \
        --save_visualizations \
        --skip_if_done \
        "${EXTRA_ARGS[@]}"; then
        echo "[Error] Step 2 ('ours' judging) failed for ${model}."
        return 1
    fi

    if [ "${DRY_RUN:-0}" != "1" ]; then
        echo ">>> Finished evaluation for ${model}. Ratings saved to ${model_rating_dir}/"
    fi
    return 0
}

# ==============================================================================
# Multi-Model Evaluation Loop
# ==============================================================================
for MODEL in "${MODELS[@]}"; do
    rc=0
    evaluate_model "${MODEL}" || rc=$?
    case "${rc}" in
        0)
            EVALUATED+=("${MODEL}")
            echo "[OK] ${MODEL}: both steps completed."
            ;;
        2)
            SKIPPED+=("${MODEL}")
            ;;
        *)
            FAILED+=("${MODEL}")
            echo "[FAIL] ${MODEL}: evaluation failed (exit ${rc}); continuing with remaining models."
            ;;
    esac
done

# ==============================================================================
# Summary
# ==============================================================================
echo ""
echo "======================================================================"
echo " Batch evaluation summary"
echo " Evaluated (${#EVALUATED[@]}): ${EVALUATED[*]:-None}"
echo " Skipped  (${#SKIPPED[@]}): ${SKIPPED[*]:-None}"
echo " Failed   (${#FAILED[@]}): ${FAILED[*]:-None}"
echo " Rating outputs stored under: ${RATING_BASE_DIR}"
echo "======================================================================"

if [ ${#FAILED[@]} -gt 0 ]; then
    exit 1
fi

exit 0
