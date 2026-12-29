#!/usr/bin/env python3
"""
calculate_ocr_word_acc.py

Computes OCR(Acc): word-level EXACT-MATCH accuracy from the existing OCR caches
(no re-OCR). A detected word counts as correct only if it exactly matches a GT
keyword (strip + lowercase, multiset matching so duplicates count individually):

    Acc = (# GT keywords exactly matched) / (# GT keywords)

Edge cases follow the suite conventions: both texts empty -> 1.0; exactly one
empty -> 0.0; read_error entries excluded from results (listed in details),
mirroring eval_ocr.py's N9c contract. The official TextDiffuser sentence-level
all-or-nothing acc (1 only if every keyword is exactly matched) is stored in the
details file as "sentence_acc".

Writes ocr_word_acc_results.json (+ details) per ladder step into the rating dir,
then reports 3-ladder Pairwise Acc / AUCC (Z) summaries for the full 643-key set
and the text-explicit subset (non-empty OCR GT subjects), reusing the sensitivity
module's math verbatim.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def _resolve(default_path: str, repo_relative: str) -> str:
    """Use the H100 absolute default when it exists on this host; otherwise
    fall back to the repo-relative path (resolved against the repo root)."""
    return default_path if os.path.exists(default_path) else os.path.join(REPO_ROOT, repo_relative)

from calculate_textonly_alignment import (  # noqa: E402
    METRIC_FILES as BASE_METRIC_FILES,
    build_filtered_dataset,
    key_to_gt_cache_key,
    load_sensitivity_module,
    load_text_subjects,
)

# Ours(Crop-224), OCR(F1), NED (AnyText) + the exact-match accuracy below.
# OCR(CharAcc) intentionally excluded from reported tables per user request.
METRIC_FILES = dict(BASE_METRIC_FILES)
METRIC_FILES["OCR(Acc)"] = "ocr_word_acc_results.json"

KEY_RE = re.compile(
    r"^(?P<category>raw_meta_.+)_(?P<asin>[A-Z0-9]{10})_(?P<variation>variation_\d+)$"
)


def load_human_aligned_keys(path):
    """Translate category/ASIN/variation entries to rating JSON keys."""
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    keys = set()
    for entry in entries:
        parts = entry.split("/")
        if len(parts) != 3 or not parts[2].startswith("variation_"):
            raise ValueError(f"Invalid human-aligned key: {entry!r}")
        category, asin, variation = parts
        keys.add(f"raw_meta_{category}_{asin}_{variation}")
    return keys


def load_sdg_logged_keys(path):
    """Read SDG sample keys and normalize them to human-aligned key format."""
    keys = set()
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sample_key = row["sample_key"]
            match = KEY_RE.match(sample_key)
            if not match:
                raise ValueError(f"Invalid sample_key in SDG CSV: {sample_key!r}")
            category = match.group("category").removeprefix("raw_meta_")
            keys.add(f"{category}/{match.group('asin')}/{match.group('variation')}")
    return keys

DEFAULT_STEPS = [
    "original",
    "noised-0.875x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.375x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]


def tokenize(text):
    return [w.strip().lower() for w in text.split() if w.strip()]


def word_exact_acc(pred, gt):
    """Graded exact-match accuracy: fraction of GT keywords exactly matched (multiset)."""
    pw, gw = tokenize(pred), tokenize(gt)
    if not gw and not pw:
        return 1.0, 1.0
    if not gw or not pw:
        return 0.0, 0.0
    common = sum((Counter(pw) & Counter(gw)).values())
    sentence_acc = 1.0 if Counter(pw) == Counter(gw) else 0.0
    return common / len(gw), sentence_acc


def compute_step_word_acc(gt_by_key, gen_cache):
    """Returns (results {key: float}, details dict) for one ladder step."""
    results = {}
    details = {"per_key": {}, "excluded_read_error": []}
    for key, gen in gen_cache.items():
        if gen.get("read_error"):
            details["excluded_read_error"].append(key)
            continue
        gt = gt_by_key.get(key, {})
        if gt.get("read_error"):
            details["excluded_read_error"].append(key)
            continue
        pred_text = gen.get("text") or ""
        gt_text = gt.get("text") or ""
        acc, sentence_acc = word_exact_acc(pred_text, gt_text)
        results[key] = round(acc, 4)
        pw, gw = tokenize(pred_text), tokenize(gt_text)
        details["per_key"][key] = {
            "word_acc": round(acc, 4),
            "sentence_acc": sentence_acc,
            "matched": int(round(acc * len(gw))) if gw else 0,
            "gt_words": len(gw),
            "pred_words": len(pw),
        }
    return results, details


def _load_step_cache(ocr_cache_dir, step):
    path = os.path.join(ocr_cache_dir, f"flux-klein__{step}__duguang.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="OCR word-level exact-match accuracy from OCR caches + alignment summaries."
    )
    parser.add_argument(
        "--rating_dir",
        type=str,
        default=_resolve("/home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn_distorted/flux-klein",
                         "rating/amzn_distorted/flux-klein"),
    )
    parser.add_argument(
        "--ocr_cache_dir",
        type=str,
        default=_resolve("/home/gpuuser/woosung/Dreambench-Meticulous/rating/ocr_cache",
                         "rating/ocr_cache"),
    )
    parser.add_argument(
        "--gt_cache",
        type=str,
        default=_resolve("/home/gpuuser/woosung/Dreambench-Meticulous/rating/ocr_cache/amzn_references__duguang.json",
                         "rating/ocr_cache/amzn_references__duguang.json"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=_resolve("/home/gpuuser/woosung/Dreambench-Meticulous/scripts/evaluation/log",
                         "scripts/evaluation/log"),
    )
    parser.add_argument("--preset", type=str, default="3-step",
                        choices=["3-step", "5-step", "8-step", "area-all", "custom"])
    parser.add_argument(
        "--include_keys",
        type=str,
        default=None,
        help="JSON list of human-aligned category/ASIN/variation keys; filters exact variations.",
    )
    parser.add_argument(
        "--sdg_pairs_csv",
        type=str,
        default=None,
        help="CSV of SDG-logged sample_key rows; these keys are excluded (remaining keys are textual-dominant).",
    )
    parser.add_argument("--steps", nargs="+", default=None,
                        help="Ladder step dirs to score (default: the 5 known flux-klein SDG steps).")
    parser.add_argument(
        "--sensitivity_script",
        type=str,
        default=os.path.join(HERE, "calculate_rank_alignment_with_sensitivity.py"),
    )
    args = parser.parse_args()

    steps = args.steps or [s for s in DEFAULT_STEPS if os.path.exists(
        os.path.join(args.ocr_cache_dir, f"flux-klein__{s}__duguang.json"))]

    text_subjects = load_text_subjects(args.gt_cache)
    include_keys = load_human_aligned_keys(args.include_keys) if args.include_keys else None
    if include_keys is not None:
        print(f"Human-aligned variation keys requested: {len(include_keys)}")
    if args.sdg_pairs_csv:
        if include_keys is None:
            parser.error("--sdg_pairs_csv requires --include_keys to define the human-aligned set")
        sdg_keys = load_sdg_logged_keys(args.sdg_pairs_csv)
        sdg_exclusions = {
            f"raw_meta_{category}_{asin}_{variation}"
            for category, asin, variation in (entry.split("/") for entry in sdg_keys)
        }
        before = len(include_keys)
        excluded_overlap = len(include_keys & sdg_exclusions)
        include_keys -= sdg_exclusions
        print(
            f"SDG-logged human-aligned keys excluded: {excluded_overlap}; "
            f"textual-dominant human-aligned keys: {len(include_keys)} (from {before})"
        )
        METRIC_FILES["OCR(Acc)"] = "ocr_word_acc_results_text_dominant_human_aligned.json"
    with open(args.gt_cache, "r", encoding="utf-8") as f:
        gt_cache_all = json.load(f)
    gt_by_key = {}
    for step in steps:
        for key in _load_step_cache(args.ocr_cache_dir, step).keys():
            gt_key = key_to_gt_cache_key(key)
            if gt_key and gt_key in gt_cache_all:
                gt_by_key[key] = gt_cache_all[gt_key]

    mod = load_sensitivity_module(args.sensitivity_script)
    sequence = mod.PRESET_SEQUENCES.get(args.preset, mod.PRESET_SEQUENCES["3-step"])
    preset_steps = [m for m, _ in sequence]

    # 1) Compute + write word-acc results per step
    for step in steps:
        gen_cache = _load_step_cache(args.ocr_cache_dir, step)
        if not gen_cache:
            print(f"[warn] no generated cache for step {step}; skipping", file=sys.stderr)
            continue
        if include_keys is not None:
            gen_cache = {key: value for key, value in gen_cache.items() if key in include_keys}
        results, details = compute_step_word_acc(gt_by_key, gen_cache)
        n_err = len(details["excluded_read_error"])
        print(
            f"[wordacc] step {step}: {len(results)} entries, "
            f"{n_err} read_error excluded ({100.0 * n_err / max(1, len(results) + n_err):.1f}%)"
        )
        out_dir = os.path.join(args.rating_dir, step)
        os.makedirs(out_dir, exist_ok=True)
        result_filename = METRIC_FILES["OCR(Acc)"]
        details_filename = result_filename.replace("_results", "_details", 1)
        with open(os.path.join(out_dir, result_filename), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        with open(os.path.join(out_dir, details_filename), "w", encoding="utf-8") as f:
            json.dump(details, f, indent=1)

    # 2) Alignment summaries (full + text-explicit), reusing the sensitivity math
    def summarize(scope_name, key_filter):
        dataset = {}
        for metric, filename in METRIC_FILES.items():
            dataset[metric] = {}
            for step in preset_steps:
                path = os.path.join(args.rating_dir, step, filename)
                if not os.path.exists(path):
                    print(f"[warn] missing {path}", file=sys.stderr)
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                raw.pop("overall_mean", None)
                kept = {}
                for key, val in raw.items():
                    if include_keys is not None and key not in include_keys:
                        continue
                    if key_filter and key_to_gt_cache_key(key) not in key_filter:
                        continue
                    kept[key] = val
                dataset[metric][step] = kept
        rows = []
        for metric in METRIC_FILES:
            if not any(dataset[metric].values()):
                continue
            res = mod.evaluate_sequence_with_sweeps(
                dataset, metric, sequence,
                dimension_name=f"Noise Strength ({scope_name})",
            )
            rows.append({
                "Metric": metric,
                "Images": res["num_images"],
                "Pairs": res["total_pairs"],
                "Pairwise Acc %": res["strict_concordance"],
                "Tie Rate %": res["tie_rate_mean"],
                "AUCC (Z)": res["aucc_zscore"],
                "Cohen's d (Mild)": res["cohens_d_subtle"],
            })
        return rows

    import pandas as pd

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    rows_full = summarize("text-dominant + human-aligned", None)
    rows_text = summarize("text-dominant + human-aligned + OCR-GT-text", text_subjects)

    os.makedirs(args.output_dir, exist_ok=True)
    for scope_name, rows in (("TEXT-DOMINANT + HUMAN-ALIGNED", rows_full),
                             ("TEXT-DOMINANT + HUMAN-ALIGNED + OCR-GT-TEXT", rows_text)):
        df = pd.DataFrame(rows)
        print("\n" + "=" * 100)
        print(f"{scope_name} - 3-step ladder")
        print("=" * 100)
        print(df.to_string(index=False))

    pd.DataFrame(rows_full).to_csv(
        os.path.join(args.output_dir, "ocracc_alignment_summary_text_dominant_human_aligned.csv"), index=False)
    pd.DataFrame(rows_text).to_csv(
        os.path.join(args.output_dir, "ocracc_alignment_summary_text_dominant_human_aligned_gttext.csv"), index=False)
    print(f"\nSaved CSVs: ocracc_alignment_summary_text_dominant_human_aligned.csv, "
          f"ocracc_alignment_summary_text_dominant_human_aligned_gttext.csv "
          f"-> {args.output_dir}")


if __name__ == "__main__":
    main()
