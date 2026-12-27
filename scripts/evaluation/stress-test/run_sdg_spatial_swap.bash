#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:?Usage: run_sdg_spatial_swap.bash RUN_DIR}"
GPU_DEVICE="${GPU_DEVICE:-5}"
DATA_ROOT="${DATA_ROOT:-/dataset/woosung/Dreambench-Meticulous}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)"
PYTHON="${VLLM_PYTHON:-${REPO_ROOT}/.venv-vllm/bin/python}"
EVALUATOR="${REPO_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py"
PAIR_FILE="${RUN_DIR}/pairs.json"
[[ -f "$PAIR_FILE" ]] || { echo "[Error] Pair file not found: $PAIR_FILE" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "[Error] Python executable not found: $PYTHON" >&2; exit 2; }

# vLLM at 0.88 utilization needs ~71350 MiB free on an 80 GB card; if it cannot
# get that at startup it silently falls back to Transformers, which is ~40x slower.
require_free_gpu_memory() {
    local needed_mib="${1:-71350}" free_mib deadline=$((SECONDS + 600))
    while :; do
        free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_DEVICE")
        (( free_mib >= needed_mib )) && return 0
        if (( SECONDS >= deadline )); then
            echo "[Error] GPU ${GPU_DEVICE} has only ${free_mib} MiB free (need ${needed_mib}); refusing to start (slow Transformers fallback avoided)" >&2
            return 1
        fi
        echo "[Wait] GPU ${GPU_DEVICE} has ${free_mib} MiB free, waiting for ${needed_mib} MiB..." >&2
        sleep 15
    done
}

for mode in fine both; do
    if [[ "$mode" == fine ]]; then
        rubrics="${DATA_ROOT}/assets/rubrics/amzn-fine"
    else
        rubrics="${DATA_ROOT}/assets/rubrics/amzn"
    fi
    out_dir="${RUN_DIR}/eval-${mode}"
    mkdir -p "${out_dir}/ratings"
    echo "=== ${mode}: detection on original and swapped SDGs (GPU ${GPU_DEVICE}) ==="
    require_free_gpu_memory
    CUDA_VISIBLE_DEVICES="$GPU_DEVICE" "$PYTHON" "$EVALUATOR" \
        --pairs_json "$PAIR_FILE" --rubrics_dir "$rubrics" \
        --output_dir "$out_dir" --rating_dir "${out_dir}/ratings" \
        --cache_file "${out_dir}/bbox_detections_cache.json" \
        --detector_model /dataset/kwon/model/Qwen3-VL-32B-Instruct \
        --backend vllm --gpu_memory_utilization 0.88 --metrics none

    echo "=== ${mode}: ours scoring (GPU ${GPU_DEVICE}) ==="
    require_free_gpu_memory
    CUDA_VISIBLE_DEVICES="$GPU_DEVICE" "$PYTHON" "$EVALUATOR" \
        --pairs_json "$PAIR_FILE" --rubrics_dir "$rubrics" \
        --output_dir "$out_dir" --rating_dir "${out_dir}/ratings" \
        --cache_file "${out_dir}/bbox_detections_cache.json" \
        --detector_model /dataset/kwon/model/Qwen3-VL-32B-Instruct \
        --judge_model /dataset/kwon/model/Qwen3-VL-8B-Instruct \
        --backend vllm --gpu_memory_utilization 0.88 --metrics ours --skip_if_done
done

"${REPO_ROOT}/.venv-build-dataset/bin/python" \
    "${REPO_ROOT}/scripts/evaluation/stress-test/analyze_sdg_spatial_swap.py" \
    --run-dir "$RUN_DIR"
"${REPO_ROOT}/.venv-build-dataset/bin/python" \
    "${REPO_ROOT}/scripts/evaluation/stress-test/analyze_sdg_spatial_swap_bootstrap.py" \
    --run-dir "$RUN_DIR"
echo "SDG_SPATIAL_SWAP_DONE"
