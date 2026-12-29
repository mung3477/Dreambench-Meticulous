#!/bin/bash
# ============================================================================
# Stress-test runner: reference-image bbox localization errors on the
# flux-klein amzn_distorted 3-rung ladder (original / noised-0.625x / noised-0.25x).
#
# Job matrix: 3 rungs x 17 bbox-localization conditions + 6 crop-content
# conditions on the ORIGINAL rung only (single-axis sweep: the crop-content
# axis is never crossed with the noised rungs; --crop_all_rungs lifts this and
# crosses the 6 crop-content conditions with all 3 rungs -> 69 jobs), rung-major
# then condition order, sharded round-robin: job_index % K == i.
#
# 17 bbox-localization conditions run against a per-condition merged cache
# (outputs/bbox_crop_eval/stress-test/flux-klein/cache_<cond>.json) so that only
# the 89 reference boxes are perturbed; every SDG detection is reused and the 32B
# detector never loads.
#
# 6 crop-content conditions (occl-side-10/30/50, contrast-80/60/40)
# reuse cache_original.json (no new detection cache, boxes are the untouched
# originals) and pass --crop_perturb <cond> --crop_perturb_target sdg to the
# evaluator, which perturbs the SDG (generated-image) crop only: a black strip
# over pct% of the matched bbox area (side seeded per box) or a PIL ImageEnhance
# factor of pct/100 on the whole crop. They run on the original rung ONLY
# (single-axis sweep, no crop x noise combinations).
#
# Usage:
#   run_stress-test_bbox-crop.sh --gpu 4 --dry_run
#   run_stress-test_bbox-crop.sh --gpu 4 --smoke          # acceptance: 1 job, 3 ASINs
#   run_stress-test_bbox-crop.sh --gpu 5 --shard 0/3
#   run_stress-test_bbox-crop.sh --gpu 4 --smoke --metrics clip          # CLIP-only
#   run_stress-test_bbox-crop.sh --gpu 4 --smoke --metrics ours clip viescore
#
# The 17-condition bbox-localization sweep (the original stress experiment;
# the 6 crop-content conditions below are excluded):
#   run_stress-test_bbox-crop.sh --gpu 7 --shard i/K \
#       --conds original iou-90 iou-80 iou-70 iou-60 iou-50 iou-40 \
#              wide-10 wide-20 wide-30 wide-40 wide-50 \
#              drop-1 drop-2 drop-3 drop-4 drop-5
#
# Full-pool track (439 ASINs instead of the 89-ASIN vetted list):
#   run_stress-test_bbox-crop.sh --gpu 7 \
#       --rating_root rating/stress-test-fullpool/flux-klein \
#       --output_root outputs/bbox_crop_eval/stress-test-fullpool/flux-klein \
#       --asins_file none
# The evaluator MERGES ratings per tag into one filename, so the two tracks must
# use disjoint rating/output roots or they contaminate each other. Every derived
# path (cache_file, rating_dir, output_dir, STOP, job_manifest.jsonl, smoke log)
# follows the roots below.
#
# --metrics <space-separated list> (default: ours; env METRICS) picks the scoring
#   metrics passed to the evaluator's --metrics: ours, clip, dino, qwen_reranker,
#   viescore (0-10 VIEScore resemblance from a VLM judge). Each metric writes its
#   own {tag}_bbox-crop_results.json, so metrics never overwrite each other.
# --viescore_model <path|name> (default: /dataset/kwon/model/Qwen3-VL-32B-Instruct;
#   env VIESCORE_MODEL) sets the VIEScore VLM judge. It is appended to the command
#   line only when viescore is among --metrics, so ours-only runs are unchanged.
#
# HF hub cache (HUB_CACHE, env HF_HUB_CACHE, default /dataset/chanyeong/hf_home/hub)
# is loaded with HF_HUB_OFFLINE=1. The default cache holds NO CLIP weights, so any
# run that includes 'clip' must override it:
#   HF_HUB_CACHE=/home/gpuuser/.cache/huggingface/hub \
#       run_stress-test_bbox-crop.sh --gpu 4 --smoke --metrics clip
# Without the override every clip job dies at model load
# (LocalEntryNotFoundError: openai/clip-vit-base-patch32), loudly (rc=1 in the
# manifest), before any crop is scored.
#
# --asins_file <path|none> (default: the 89-ASIN vetted list):
#   'none'      -> omit --asins entirely: every ASIN directory under each rung
#                 is paired (the full 439-ASIN pool).
#   <path>      -> pass --asins with that file's contents on EVERY job.
#                 A missing/unreadable/empty file aborts before any job runs.
#   <default>   -> asins_89.txt.
# --conds <space-separated slugs | all> (default: the full CONDS array below)
#   filters the condition list to the given slugs; unknown slugs abort before any
#   job. Omit --conds (or pass 'all') for the full default array.
# --crop_all_rungs lifts the single-axis restriction on the 6 crop-content
#   conditions (occl-side-*, contrast-*): by default they run on the original
#   rung only; with this flag they are crossed with ALL 3 rungs (6 x 3 = 18 jobs
#   in the default matrix), e.g. to measure pairwise accuracy / AUC_z of the
#   crop axis across the noise ladder.
# --smoke always overrides --asins (and --asins_file) with 3 ASINs, and --conds
# with its own 2-condition smoke pair.
#
# Graceful stop: touch <output_root_parent>/STOP before/while a shard runs; the
# runner exits 0 before starting the next job. Completed jobs and merged rating
# files stay on disk and --skip_if_done makes reruns resumable.
# ============================================================================
# Resolve checkpoint paths portably: keep the absolute H100 checkpoint path when
# it exists on this host; otherwise fall back to the HF hub name (resolved via
# HF_HOME / HF_HUB_CACHE, e.g. offline from a local hub cache).
_resolve_model() { if [ -d "$1" ]; then echo "$1"; else echo "$2"; fi; }
# HF hub cache: keep the shared H100 cache when present, else derive from HF_HOME.
_default_hub_cache() {
    if [ -d /dataset/chanyeong/hf_home/hub ]; then
        echo /dataset/chanyeong/hf_home/hub
    else
        echo "${HF_HOME:-$HOME/.cache/huggingface}/hub"
    fi
}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
cd "${PROJECT_ROOT}"

DATA_ROOT="${DATA_ROOT:-/dataset/woosung/Dreambench-Meticulous}"
STRESS_DIR="${PROJECT_ROOT}/outputs/bbox_crop_eval/stress-test"   # 89-track root
RUNGS_DIR="${DATA_ROOT}/samples/amzn_distorted/flux-klein"
EVAL_SCRIPT="${PROJECT_ROOT}/scripts/evaluation/evaluate_bbox-crop_efficient.py"
VLLM_PY="${PROJECT_ROOT}/.venv-vllm/bin/python"
ASINS_FILE="${PROJECT_ROOT}/scripts/evaluation/stress-test/asins_89.txt"
MANIFEST="${STRESS_DIR}/job_manifest.jsonl"
SMOKE_LOG_BASE="${STRESS_DIR}/smoke.log"
STOP_FILE="${STRESS_DIR}/STOP"
# Track roots. Defaults reproduce the 89-ASIN track exactly; --rating_root /
# --output_root / --asins_file switch to the full-pool track. CACHE_DIR, the STOP
# file, job_manifest.jsonl and the smoke log all derive from OUTPUT_ROOT below.
RATING_ROOT="${PROJECT_ROOT}/rating/stress-test/flux-klein"
OUTPUT_ROOT="${PROJECT_ROOT}/outputs/bbox_crop_eval/stress-test/flux-klein"

JUDGE_MODEL="${JUDGE_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct)}"
# Metrics to score each crop pair with; space-separated and passed straight to the
# evaluator's --metrics. Default 'ours' reproduces the legacy run byte-for-byte.
# Add 'clip' and/or 'viescore' for additional scores (e.g. "ours clip viescore");
# each metric gets its own rating/diagnostic file per condition, so metrics never
# overwrite each other.
METRICS="${METRICS:-ours}"
# VLM judge for the VIEScore metric (only used when 'viescore' is in METRICS).
VIESCORE_MODEL="${VIESCORE_MODEL:-$(_resolve_model /dataset/kwon/model/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-32B-Instruct)}"
HUB_CACHE="${HF_HUB_CACHE:-$(_default_hub_cache)}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
GPU=""
SHARD_I=0
SHARD_K=1
DRY_RUN=0
SMOKE=0
CROP_ALL_RUNGS=0
TAG_SUFFIX_EXTRA=""
JUDGE_OCCLUSION_NOTE=0
ASINS_OVERRIDE=""
# Optional condition filter (space-separated slugs). Empty = the full CONDS array
# (legacy default); see the ALL_CONDS/CONDS split right after the CONDS block.
CONDS_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)          GPU="${2:?--gpu requires N}"; shift 2 ;;
        --shard)        IFS='/' read -r SHARD_I SHARD_K <<< "${2:?--shard requires i/K}"; shift 2 ;;
        --dry_run)      DRY_RUN=1; shift ;;
        --smoke)        SMOKE=1; shift ;;
        --rating_root)  RATING_ROOT="${2:?--rating_root requires DIR}"; shift 2 ;;
        --output_root)  OUTPUT_ROOT="${2:?--output_root requires DIR}"; shift 2 ;;
        --asins_file)   ASINS_OVERRIDE="${2:?--asins_file requires PATH|none}"; shift 2 ;;
        --metrics)      shift; METRICS=""; while [[ $# -gt 0 && "$1" != --* ]]; do
                            METRICS="${METRICS:+${METRICS} }$1"; shift
                        done
                        [[ -n "${METRICS}" ]] || { echo "[Error] --metrics requires a space-separated list" >&2; exit 2; } ;;
        --viescore_model) VIESCORE_MODEL="${2:?--viescore_model requires PATH}"; shift 2 ;;
        --conds)        CONDS_OVERRIDE="${2:?--conds requires a space-separated list (or 'all')}"; shift 2 ;;
        --crop_all_rungs) CROP_ALL_RUNGS=1; shift ;;
        --tag_suffix_extra) TAG_SUFFIX_EXTRA="${2:?--tag_suffix_extra requires STR}"; shift 2 ;;
        --judge_occlusion_note) JUDGE_OCCLUSION_NOTE=1; shift ;;
        *) echo "[Error] unknown argument: $1" >&2; exit 2 ;;
    esac
done

# Roots may be given relative to the project root; make them absolute so every
# derived path (and the dry-run output a human reads) is unambiguous.
case "${RATING_ROOT}" in
    /*) ;;
    *) RATING_ROOT="${PROJECT_ROOT}/${RATING_ROOT}" ;;
esac
case "${OUTPUT_ROOT}" in
    /*) ;;
    *) OUTPUT_ROOT="${PROJECT_ROOT}/${OUTPUT_ROOT}" ;;
esac
case "${ASINS_OVERRIDE}" in
    ""|"none") ;;
    /*) ASINS_FILE="${ASINS_OVERRIDE}" ;;
    *) ASINS_FILE="${PROJECT_ROOT}/${ASINS_OVERRIDE}" ;;
esac

# Caches live beside the ratings/outputs of their own track: <output_root>/cache_<cond>.json.
# For the 89 track output_root is outputs/bbox_crop_eval/stress-test/flux-klein, which is
# exactly where build_stress_runtime_caches.py already writes them (backward compatible).
CACHE_DIR="${OUTPUT_ROOT}"
# STOP, manifest and smoke log live at the track root (the parent of <...>/flux-klein).
STRESS_DIR="$(dirname "${OUTPUT_ROOT}")"
MANIFEST="${STRESS_DIR}/job_manifest.jsonl"
SMOKE_LOG_BASE="${STRESS_DIR}/smoke.log"
STOP_FILE="${STRESS_DIR}/STOP"

# Metric membership, resolved AFTER CLI parsing (env or --metrics may set METRICS):
# drives the header echo and whether --viescore_model reaches the command line.
VIESCORE_IN_METRICS=""
JUDGE_IN_METRICS=""
case " ${METRICS} " in
    *" viescore "*) VIESCORE_IN_METRICS=1 ;;
esac
case " ${METRICS} " in
    *" ours "*) JUDGE_IN_METRICS=1 ;;
esac

# ----------------------------------------------------------------------------
# Metric slug validation. Every token of METRICS must be one of the evaluator's
# --metrics choices; an unknown token (a stray number, a typo) previously reached
# each job and aborted it with rc=2 from argparse. Aborting here once, before any
# job starts, names the valid slugs instead.
# ----------------------------------------------------------------------------
VALID_METRICS=(ours clip dino qwen_reranker viescore none
    visual-likert-scale_qwen_reranker
    visual-likert-scale_ref-distorted_qwen_reranker
    visual-likert-scale_crop-distorted_qwen_reranker
    visual-likert-scale_vlm)
read -r -a REQUESTED_METRICS <<< "${METRICS}"
if (( ${#REQUESTED_METRICS[@]} == 0 )); then
    echo "[Error] --metrics: no metric slugs given (use e.g. 'ours' or 'ours clip viescore')." >&2
    exit 2
fi
for req in "${REQUESTED_METRICS[@]}"; do
    found=0
    for v in "${VALID_METRICS[@]}"; do
        [[ "${v}" == "${req}" ]] && found=1 && break
    done
    if (( found == 0 )); then
        echo "[Error] --metrics: unknown metric '${req}'." >&2
        echo "        Valid metrics: ${VALID_METRICS[*]}" >&2
        exit 2
    fi
done

# GPU allowlist (portable): explicit ALLOWED_GPUS wins; else the H100 convention
# (4-7 reserved for this experiment) when those indices exist; else every
# physically present GPU.
if [[ -n "${ALLOWED_GPUS:-}" ]]; then
    read -r -a ALLOWED_GPU_ARR <<< "${ALLOWED_GPUS}"
elif nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -qx '4'; then
    ALLOWED_GPU_ARR=(4 5 6 7)
else
    mapfile -t ALLOWED_GPU_ARR < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)
    [[ "${#ALLOWED_GPU_ARR[@]}" -gt 0 ]] || ALLOWED_GPU_ARR=(0)
fi

if [[ -z "${GPU}" ]]; then
    echo "[Error] --gpu N is required (allowed: ${ALLOWED_GPU_ARR[*]})." >&2
    exit 2
fi
_gpu_ok=0
for _g in "${ALLOWED_GPU_ARR[@]}"; do [[ "${GPU}" == "${_g}" ]] && _gpu_ok=1; done
if [[ "${_gpu_ok}" -ne 1 ]]; then
    echo "[Error] GPU ${GPU} is off-limits for this experiment (allowed: ${ALLOWED_GPU_ARR[*]})." >&2
    exit 2
fi
if ! [[ "${SHARD_I}" =~ ^[0-9]+$ ]] || ! [[ "${SHARD_K}" =~ ^[0-9]+$ ]] || (( SHARD_K < 1 )) || (( SHARD_I >= SHARD_K )); then
    echo "[Error] --shard must be i/K with 0 <= i < K (got ${SHARD_I}/${SHARD_K})." >&2
    exit 2
fi

# ----------------------------------------------------------------------------
# Job matrix (stable: rung-major, then condition order)
# ----------------------------------------------------------------------------
RUNGS=(
    "original"
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10"
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10"
)
CONDS=(
    "original" "iou-90" "iou-80" "iou-70" "iou-60" "iou-50" "iou-40"
    "wide-10" "wide-20" "wide-30" "wide-40" "wide-50"
    "drop-1" "drop-2" "drop-3" "drop-4" "drop-5"
    # Crop-content stress (SDG crop only): no per-condition detection cache
    # exists (the 32B detector is never run); these reuse cache_original.json and
    # are realized by the evaluator's --crop_perturb flag instead.
    "occl-side-10" "occl-side-20" "occl-side-30" "occl-side-50"
    "contrast-80" "contrast-60" "contrast-40"
)
# Conditions whose detector boxes are the unperturbed originals (crop-content stress):
# they point at cache_original.json and pass --crop_perturb to the evaluator.
CACHE_PERTURB_CONDS=(
    "occl-side-10" "occl-side-20" "occl-side-30" "occl-side-50"
    "contrast-80" "contrast-60" "contrast-40"
)

# ----------------------------------------------------------------------------
# Condition filter. --conds <space-separated slugs|all> narrows the CONDS array
# to the given conditions. The result keeps CONDS's own order (so rung-major
# iteration and the job index sequence stay stable and reproducible); the
# requirement list only selects. Unknown slugs abort before any job. Omitting
# --conds (or 'all') keeps the full default array, so the legacy behaviour is
# byte-for-byte unchanged.
# ----------------------------------------------------------------------------
if [[ -n "${CONDS_OVERRIDE}" && "${CONDS_OVERRIDE}" != "all" ]]; then
    # Word-split the request; drop blanks (double spaces, leading/trailing).
    read -r -a REQUESTED_CONDS <<< "${CONDS_OVERRIDE}"
    if (( ${#REQUESTED_CONDS[@]} == 0 )); then
        echo "[Error] --conds: no condition slugs given (use e.g. 'original iou-90 drop-1' or 'all')." >&2
        exit 2
    fi
    for req in "${REQUESTED_CONDS[@]}"; do
        found=0
        for c in "${CONDS[@]}"; do
            [[ "${c}" == "${req}" ]] && found=1
        done
        if (( found == 0 )); then
            echo "[Error] --conds: unknown condition '${req}'." >&2
            echo "        Valid conditions: ${CONDS[*]}" >&2
            exit 2
        fi
    done
    # Filter the array in CONDS order so rung-major iteration stays stable; a
    # repeated slug collapses to one entry.
    FILTERED=()
    for c in "${CONDS[@]}"; do
        for req in "${REQUESTED_CONDS[@]}"; do
            [[ "${c}" == "${req}" ]] && FILTERED+=("${c}") && break
        done
    done
    CONDS=("${FILTERED[@]}")
    echo "[Conds] filter active: ${#CONDS[@]} condition(s): ${CONDS[*]}"
fi
# No --conds (or 'all') is silent: the legacy dry-run output must stay byte-identical.

# ----------------------------------------------------------------------------
# CPU core map. One 24-core strip per GPU.
# ----------------------------------------------------------------------------
core_range() {
    case "$1" in
        4) echo "24-47" ;;
        5) echo "48-71" ;;
        6) echo "0-23" ;;
        7) echo "72-95" ;;
        *) echo "0-23" ;;
    esac
}
CORES="$(core_range "${GPU}")"

# ----------------------------------------------------------------------------
# ASIN scope. The 89-ASIN stress track is defined on the perturbation index
# (images_index.csv) -> asins_89.txt; without --asins the evaluator pairs every
# ASIN directory under the rung (643/643/644 pairs) and dilutes every degradation
# statistic. --asins_file none omits --asins entirely (the full 439-ASIN pool).
# --asins_file <path> uses that list instead of asins_89.txt.
# ----------------------------------------------------------------------------
# Abort before any job when a requested --asins_file cannot be used: an unreadable
# or empty list would silently fall back to the full pool behind the runner's back.
require_readable_asins() {
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        echo "[Error] --asins_file: file not found: ${path}" >&2
        exit 2
    fi
    if [[ ! -r "${path}" ]]; then
        echo "[Error] --asins_file: file is not readable: ${path}" >&2
        exit 2
    fi
    if [[ ! -s "${path}" ]]; then
        echo "[Error] --asins_file: file is empty (0 bytes): ${path}" >&2
        exit 2
    fi
}

ASIN_ARGS=()
SCOPE_ARGS=()
if [[ -z "${ASINS_OVERRIDE}" ]]; then
    # Default: the 89-ASIN vetted stress list.
    if [[ ! -f "${ASINS_FILE}" ]]; then
        echo "[Error] ASIN list not found: ${ASINS_FILE} (run rekey_errorwise_bbox.py)." >&2
        exit 2
    fi
    mapfile -t STRESS_ASINS < "${ASINS_FILE}"
    echo "[Scope] ${#STRESS_ASINS[@]} ASIN(s) from ${ASINS_FILE}"
    ASIN_ARGS=(--asins "${STRESS_ASINS[@]}")
elif [[ "${ASINS_OVERRIDE}" == "none" ]]; then
    echo "[Scope] full pool: --asins omitted, every ASIN directory under each rung is paired"
else
    require_readable_asins "${ASINS_FILE}"
    # Read non-blank lines only (mapfile preserves blanks, which would become
    # empty --asins values and break the evaluator's ASIN filter).
    STRESS_ASINS=()
    while IFS= read -r _line || [[ -n "${_line}" ]]; do
        _line="${_line%%$'\r'}"          # tolerate CRLF files
        _line="${_line#"${_line%%[![:space:]]*}"}"
        _line="${_line%"${_line##*[![:space:]]}"}"
        [[ -n "${_line}" ]] && STRESS_ASINS+=("${_line}")
    done < "${ASINS_FILE}"
    if (( ${#STRESS_ASINS[@]} == 0 )); then
        echo "[Error] --asins_file: no non-empty lines in ${ASINS_FILE}" >&2
        exit 2
    fi
    if (( ${#STRESS_ASINS[@]} != $(wc -l < "${ASINS_FILE}") )); then
        echo "[Warn] --asins_file: ${#STRESS_ASINS[@]} usable ASIN(s) read from ${ASINS_FILE} ($(wc -l < "${ASINS_FILE}") raw lines; blank/whitespace lines dropped)"
    fi
    ASIN_ARGS=(--asins "${STRESS_ASINS[@]}")
    echo "[Scope] ${#STRESS_ASINS[@]} ASIN(s) from ${ASINS_FILE} (passed to every job)"
fi
SCOPE_ARGS=("${ASIN_ARGS[@]}")

# One smoke log per invocation, so the acceptance evidence always reflects a real run
# (a --skip_if_done skip would otherwise overwrite it with a no-op log).
SMOKE_LOG="${SMOKE_LOG_BASE}.$(date -u +%Y%m%dT%H%M%SZ).log"

if (( SMOKE )); then
    RUNGS=("original")
    # One bbox-localization family (drop-1) plus one crop-content family (occl-side-30)
    # so the acceptance run exercises both parent paths.
    CONDS=("drop-1" "occl-side-30")
    # Smoke narrows to 3 ASINs. For --asins_file none those come from the rung
    # directories (the full-pool track), otherwise from the ASIN list head.
    if [[ "${ASINS_OVERRIDE}" == "none" ]]; then
        mapfile -t SMOKE_ASINS < <(find "${RUNGS_DIR}/original" -mindepth 2 -maxdepth 2 -type d \
            -name 'B*' -printf '%f\n' | sort | head -n 3)
    else
        mapfile -t SMOKE_ASINS < <(head -n 3 "${ASINS_FILE}")
    fi
    SCOPE_ARGS=(--asins "${SMOKE_ASINS[@]}")
    echo "[Smoke] rung=original conds=${CONDS[*]} asins=${SMOKE_ASINS[*]} gpu=${GPU} cores=${CORES}"
fi

JOBS=()
for rung in "${RUNGS[@]}"; do
    for cond in "${CONDS[@]}"; do
        # Single-axis sweep (default): crop-content conditions run on the original
        # rung only -- never crossed with the noised rungs. --crop_all_rungs lifts
        # the restriction so occl-side-*/contrast-* also run on both noised rungs
        # (the crop axis measured across the noise ladder).
        if (( ! CROP_ALL_RUNGS )) \
           && [[ "${rung}" != "original" ]] \
           && [[ " ${CACHE_PERTURB_CONDS[*]} " == *" ${cond} "* ]]; then
            continue
        fi
        JOBS+=("${rung}|${cond}")
    done
done

echo "======================================================================"
echo " Stress-test bbox-crop runner"
echo " Project root : ${PROJECT_ROOT}"
echo " GPU / cores  : ${GPU} / ${CORES}"
echo " Shard        : ${SHARD_I} / ${SHARD_K}"
echo " Jobs total   : ${#JOBS[@]}"
echo " Metric       : ${METRICS}${VIESCORE_IN_METRICS:+ (viescore judge: ${VIESCORE_MODEL})}${JUDGE_IN_METRICS:+ (ours judge: ${JUDGE_MODEL})}"
echo " Dry run / smoke: ${DRY_RUN} / ${SMOKE}"
echo " Output root  : ${OUTPUT_ROOT}"
echo " Rating root  : ${RATING_ROOT}"
echo " ASIN file    : ${ASINS_OVERRIDE:-<default asins_89.txt>}"
echo "======================================================================"

if (( DRY_RUN == 0 )) && (( SMOKE == 0 )); then
    mkdir -p "${STRESS_DIR}" "${CACHE_DIR}"
fi
if (( DRY_RUN == 0 )); then
    mkdir -p "${STRESS_DIR}"
fi

# Informed-occlusion experiment hooks (default OFF: empty suffix + no note flag,
# so legacy command lines stay byte-identical). --tag_suffix_extra appends to the
# per-condition tag (e.g. "-informed" -> stress-occl-side-30-informed ratings);
# --judge_occlusion_note makes the evaluator append the occlusion-exception note
# to the 'ours' judge prompt (valid only for occl-side-* specs, enforced there).
OCCL_NOTE_ARGS=()
if (( JUDGE_OCCLUSION_NOTE )); then
    OCCL_NOTE_ARGS=(--judge_occlusion_note)
fi

selected=()
for idx in "${!JOBS[@]}"; do
    if (( idx % SHARD_K == SHARD_I )); then
        selected+=("${idx}|${JOBS[$idx]}")
    fi
done
echo "[Shard] ${#selected[@]} of ${#JOBS[@]} jobs selected"

stop_requested() { [[ -f "${STOP_FILE}" ]]; }

if stop_requested; then
    echo "[Stop] ${STOP_FILE} present before any job; exiting 0 (nothing run)."
    exit 0
fi

job_id() { printf 'job_%03d' "$1"; }

for entry in "${selected[@]}"; do
    idx="${entry%%|*}"
    spec="${entry#*|}"
    rung="${spec%%|*}"
    cond="${spec#*|}"

    if stop_requested; then
        echo "[Stop] ${STOP_FILE} present before job $(job_id "${idx}") (${rung} / ${cond}); exiting 0."
        exit 0
    fi

    # Crop-content conditions (occl/contrast/bright) have no per-condition cache:
    # they reuse cache_original.json and drive the evaluator's perturbation hook.
    if [[ " ${CACHE_PERTURB_CONDS[*]} " == *" ${cond} "* ]]; then
        cache_file="${CACHE_DIR}/cache_original.json"
        PERTURB_ARGS=(--crop_perturb "${cond}" --crop_perturb_target sdg)
    else
        cache_file="${CACHE_DIR}/cache_${cond}.json"
        PERTURB_ARGS=()
    fi
    out_dir="${OUTPUT_ROOT}/${rung}"
    rating_dir="${RATING_ROOT}/${rung}"
    tag_suffix="stress-${cond}${TAG_SUFFIX_EXTRA}"

    # --viescore_model only when viescore is scored, so legacy (ours-only) command
    # lines stay byte-identical.
    VIESCORE_ARGS=()
    case " ${METRICS} " in
        *" viescore "*) VIESCORE_ARGS=(--viescore_model "${VIESCORE_MODEL}") ;;
    esac

    CMD=(
        "${VLLM_PY}" "${EVAL_SCRIPT}"
        --ref_dir "${DATA_ROOT}/assets/data/amzn"
        --sdg_dir "${RUNGS_DIR}/${rung}"
        --rubrics_dir "${DATA_ROOT}/assets/rubrics/amzn"
        --cache_file "${cache_file}"
        --metrics ${METRICS}
        --judge_model "${JUDGE_MODEL}"
        --backend vllm
        --output_dir "${out_dir}"
        --rating_dir "${rating_dir}"
        --output_tag_suffix "${tag_suffix}"
        --skip_if_done
        "${PERTURB_ARGS[@]}"
        "${OCCL_NOTE_ARGS[@]}"
        "${VIESCORE_ARGS[@]}"
        "${SCOPE_ARGS[@]}"
    )

    ENV_PREFIX=(
        "CUDA_VISIBLE_DEVICES=${GPU}"
        "OMP_NUM_THREADS=8"
        "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
        "HF_HUB_CACHE=${HUB_CACHE}"
    )

    if [[ ! -f "${cache_file}" ]]; then
        if [[ " ${CACHE_PERTURB_CONDS[*]} " == *" ${cond} "* ]]; then
            echo "[Error] missing cache ${cache_file} (crop-content conditions need the unperturbed cache_original.json). Skipping job."
        else
            echo "[Error] missing cache ${cache_file} (run build_stress_runtime_caches.py). Skipping job."
        fi
        continue
    fi

    if (( DRY_RUN )); then
        printf '[DRY_RUN] job_id=%s idx=%s rung=%s cond=%s\n' "$(job_id "${idx}")" "${idx}" "${rung}" "${cond}"
        printf '    CUDA_VISIBLE_DEVICES=%s OMP_NUM_THREADS=8 HF_HUB_OFFLINE=%s HF_HUB_CACHE=%s taskset -c %s ' \
            "${GPU}" "${HF_HUB_OFFLINE}" "${HUB_CACHE}" "${CORES}"
        printf '%q ' "${CMD[@]}"
        printf '\n'
        continue
    fi

    mkdir -p "${out_dir}" "${rating_dir}"
    start_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo ""
    echo ">>> [${rung} / ${cond}] job_id=$(job_id "${idx}") gpu=${GPU} cores=${CORES}"
    echo "    cache=${cache_file}"
    echo "    out=${out_dir}"
    echo "    rating=${rating_dir}"

    set +e
    if (( SMOKE )); then
        # Smoke: capture the full log so the acceptance can prove zero VLM detection.
        CUDA_VISIBLE_DEVICES="${GPU}" OMP_NUM_THREADS=8 HF_HUB_OFFLINE="${HF_HUB_OFFLINE}" HF_HUB_CACHE="${HUB_CACHE}" \
            taskset -c "${CORES}" "${CMD[@]}" > "${SMOKE_LOG}" 2>&1
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="${GPU}" OMP_NUM_THREADS=8 HF_HUB_OFFLINE="${HF_HUB_OFFLINE}" HF_HUB_CACHE="${HUB_CACHE}" \
            taskset -c "${CORES}" "${CMD[@]}"
        rc=$?
    fi
    set -e


    end_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    python3 - "$MANIFEST" "$(job_id "${idx}")" "${GPU}" "${SHARD_I}" "${SHARD_K}" "${rung}" "${cond}" \
        "${start_ts}" "${end_ts}" "${rc}" "${CMD[*]}" <<'PY'
import json, sys
(manifest, job_id, gpu, si, sk, rung, cond, start, end, rc, cmd) = sys.argv[1:]
rec = {"job_id": job_id, "gpu": int(gpu), "shard": f"{si}/{sk}", "rung": rung, "cond": cond,
       "cmd": cmd, "start": start, "end": end, "exit_code": int(rc)}
with open(manifest, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
PY

    if (( rc != 0 )); then
        echo "[Error] job $(job_id "${idx}") (${rung} / ${cond}) exited ${rc}; manifest appended. Continuing."
        continue
    fi
    echo "[OK] ${rung} / ${cond} finished"
done

echo ""
echo "======================================================================"
echo " Runner finished (shard ${SHARD_I}/${SHARD_K}, gpu ${GPU})"
echo " Manifest: ${MANIFEST}"
echo " Ratings : ${RATING_ROOT}/<rung>/"
echo "======================================================================"
exit 0
