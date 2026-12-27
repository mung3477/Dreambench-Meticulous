#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:?Usage: run_spatial_patch_swap_smoke.sh RUN_DIR}"
GPU_DEVICE="${GPU_DEVICE:-5}"
DATA_ROOT="${DATA_ROOT:-/dataset/woosung/Dreambench-Meticulous}"
PYTHON="${VLLM_PYTHON:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../" && pwd)/.venv-vllm/bin/python}"
EVALUATOR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/evaluate_bbox-crop_efficient.py"
PAIR_FILE="${RUN_DIR}/pairs.json"

if [[ ! -f "${PAIR_FILE}" ]]; then
    echo "[Error] Pair list not found: ${PAIR_FILE}" >&2
    exit 2
fi
for mode in fine both; do
    if [[ "${mode}" == fine ]]; then
        rubrics="${DATA_ROOT}/assets/rubrics/amzn-fine"
    else
        rubrics="${DATA_ROOT}/assets/rubrics/amzn"
    fi
    [[ -d "${rubrics}" ]] || { echo "[Error] Rubrics not found: ${rubrics}" >&2; exit 2; }
done
[[ -x "${PYTHON}" ]] || { echo "[Error] Python executable not found: ${PYTHON}" >&2; exit 2; }

for mode in fine both; do
    if [[ "${mode}" == fine ]]; then
        rubrics="${DATA_ROOT}/assets/rubrics/amzn-fine"
    else
        rubrics="${DATA_ROOT}/assets/rubrics/amzn"
    fi
    out_dir="${RUN_DIR}/eval-${mode}"
    cache_file="${out_dir}/bbox_detections_cache.json"
    mkdir -p "${out_dir}/ratings"
    echo "=== ${mode}: fresh bbox detection on clean + swapped images (GPU ${GPU_DEVICE}) ==="
    CUDA_VISIBLE_DEVICES="${GPU_DEVICE}" "${PYTHON}" "${EVALUATOR}" \
        --pairs_json "${PAIR_FILE}" --rubrics_dir "${rubrics}" \
        --output_dir "${out_dir}" --rating_dir "${out_dir}/ratings" \
        --cache_file "${cache_file}" --detector_model /dataset/kwon/model/Qwen3-VL-32B-Instruct \
        --backend vllm --gpu_memory_utilization 0.88 --metrics none

    echo "=== ${mode}: subject-consistency judgement using cached fresh detections (GPU ${GPU_DEVICE}) ==="
    CUDA_VISIBLE_DEVICES="${GPU_DEVICE}" "${PYTHON}" "${EVALUATOR}" \
        --pairs_json "${PAIR_FILE}" --rubrics_dir "${rubrics}" \
        --output_dir "${out_dir}" --rating_dir "${out_dir}/ratings" \
        --cache_file "${cache_file}" --detector_model /dataset/kwon/model/Qwen3-VL-32B-Instruct \
        --judge_model /dataset/kwon/model/Qwen3-VL-8B-Instruct \
        --backend vllm --gpu_memory_utilization 0.88 --metrics ours --skip_if_done
done

echo "SPATIAL_PATCH_SWAP_SMOKE_DONE"
