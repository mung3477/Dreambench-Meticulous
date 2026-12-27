#!/bin/bash
# Keep an absolute default when it exists on this host; else use the fallback.
_resolve_dir() { if [ -d "$1" ]; then echo "$1"; else echo "$2"; fi; }
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

# Default values
GPU_NUM=4
RATING_DIR="${RATING_DIR:-$(_resolve_dir /home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn/GPT-image-2 "${PROJECT_ROOT}/rating/amzn/GPT-image-2")}"
DATA_DIR="/dataset/woosung/Dreambench-Meticulous/assets/data/amzn"
SAMPLES_DIR="/dataset/woosung/Dreambench-Meticulous/samples/amzn/GPT-image-2"
# SAMPLES_DIR="/root/Desktop/workspace/woosung/flowfixer/temp"
CATEGORY="raw_meta_Health_and_Personal_Care"
SUBJECT=""
# MODELS=(noised-0.5x_masked-dino-adaptive_height-ratio-{1.0,0.875,0.75,0.625,0.5,0.375,0.25}_timestep-10)
MODELS=(original)
# MODELS="original"
REMOVE_BG="False"

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --gpu) GPU_NUM="$2"; shift ;;
        --samples_dir) SAMPLES_DIR="$2"; shift ;;
        --rating_dir) RATING_DIR="$2"; shift ;;
        --data_dir) DATA_DIR="$2"; shift ;;
        --category) CATEGORY="$2"; shift ;;
        --subject) SUBJECT="$2"; shift ;;
        --model)
            if [ -n "$2" ]; then
                CLEANED=$(echo "$2" | tr ',' ' ')
                MODELS=($CLEANED)
            else
                MODELS=()
            fi
            shift
            ;;
        --remove_bg) REMOVE_BG="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$SAMPLES_DIR" ]; then
    echo "Error: --samples_dir is required."
    exit 1
fi

# Resolve absolute path for samples_dir
SAMPLES_DIR=$(realpath "$SAMPLES_DIR")

# Resolve rating_dir
if [ -z "$RATING_DIR" ]; then
    if [[ "$SAMPLES_DIR" == *"/samples/"* ]]; then
        RATING_DIR="${SAMPLES_DIR/\/samples\//\/rating\/}"
    else
        RATING_DIR="$(dirname "$SAMPLES_DIR")/rating/$(basename "$SAMPLES_DIR")"
    fi
else
    RATING_DIR=$(realpath "$RATING_DIR")
fi

# Resolve absolute path for data_dir if provided
if [ -n "$DATA_DIR" ]; then
    DATA_DIR=$(realpath "$DATA_DIR")
fi

# Build arguments for Python script calls
PY_ARGS=(--samples_dir "$SAMPLES_DIR" --rating_dir "$RATING_DIR" --remove_bg "$REMOVE_BG" --skip_if_done)
if [ -n "$DATA_DIR" ]; then
    PY_ARGS+=("--data_dir" "$DATA_DIR")
fi
if [ -n "$CATEGORY" ]; then
    PY_ARGS+=("--category" "$CATEGORY")
fi
if [ -n "$SUBJECT" ]; then
    PY_ARGS+=("--subject" "$SUBJECT")
fi
if [ ${#MODELS[@]} -gt 0 ]; then
    PY_ARGS+=("--model" "${MODELS[@]}")
fi

echo "=========================================================="
echo "Starting orchestrated evaluation pipeline on GPU ${GPU_NUM}"
echo "Samples directory: ${SAMPLES_DIR}"
echo "Ratings directory: ${RATING_DIR}"
echo "=========================================================="

# # 1. Run Background Removal Preprocessing if requested
# if [ "$REMOVE_BG" = "True" ]; then
#     echo "----------------------------------------------------------"
#     echo "Step 1/6: Preprocessing reference images (removing background)..."
#     echo "----------------------------------------------------------"
#     source deactivate 2>/dev/null || true
#     source /root/Desktop/workspace/woosung/DiptychPrompting/.venv-niihau-11112/bin/activate
#     CUDA_VISIBLE_DEVICES="${GPU_NUM}" python3 /root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/preprocess_reference.py "${PY_ARGS[@]}"
# else
#     echo "Skipping Step 1/6: Background removal (remove_bg is False)."
# fi

# 2. Run CLIP Similarity Evaluation
# echo "----------------------------------------------------------"
# echo "Step 2/6: Running CLIP similarity evaluation..."
# echo "----------------------------------------------------------"
# source deactivate 2>/dev/null || true
# source /home/gpuuser/woosung/.venv-clip-dino/bin/activate
# CUDA_VISIBLE_DEVICES="${GPU_NUM}" python3 /home/gpuuser/woosung/Dreambench-Meticulous/scripts/evaluation/eval_clip.py "${PY_ARGS[@]}"

# # 3. Run DINO Similarity Evaluation
# echo "----------------------------------------------------------"
# echo "Step 3/6: Running DINO similarity evaluation..."
# echo "----------------------------------------------------------"
# # Already in the correct CLIP-DINO virtual environment
# CUDA_VISIBLE_DEVICES="${GPU_NUM}" python3 /home/gpuuser/woosung/Dreambench-Meticulous/scripts/evaluation/eval_dino.py "${PY_ARGS[@]}"

# 4. Run DreamBench++ VLM Evaluation (Efficient vLLM)
echo "----------------------------------------------------------"
echo "Step 4/6: Running DreamBench++ VLM evaluation \(vLLM\)..."
echo "----------------------------------------------------------"
source deactivate 2>/dev/null || true
source /home/gpuuser/woosung/Dreambench-Meticulous/.venv-vllm/bin/activate
CUDA_VISIBLE_DEVICES="${GPU_NUM}" python3 /home/gpuuser/woosung/Dreambench-Meticulous/scripts/evaluation/eval_dreambench_plus_efficient.py "${PY_ARGS[@]}" --use_vllm

# # 5. Run VIEScore VLM Evaluation (Efficient vLLM)
# echo "----------------------------------------------------------"
# echo "Step 5/6: Running VIEScore VLM evaluation \(vLLM\)..."
# echo "----------------------------------------------------------"
# # Already in .venv-vllm environment
# CUDA_VISIBLE_DEVICES="${GPU_NUM}" python3 /root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_viescore_efficient.py "${PY_ARGS[@]}" --use_vllm
