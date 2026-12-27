#!/usr/bin/env python3
"""
calculate_char_accuracy.py

Computes Character Accuracy for the DuGuangOCR baselines from the existing OCR
caches (no re-OCR), writes char_acc_results.json (+ details) per ladder step into
the rating dir, and reports 3-ladder Pairwise Acc / AUCC (Z) summaries for the
full 643-key set and the text-explicit subset (non-empty OCR GT subjects).

Definition (character-level, GT-length normalized — distinct from NED):
    CharAcc = clamp(1 - Levenshtein(pred, gt) / len(gt), 0, 1)
      - both texts empty      -> 1.0  (suite convention: perfect match)
      - exactly one empty     -> 0.0
      - read_error entries    -> excluded from results (listed in details),
                                 mirroring eval_ocr.py's N9c contract.
NED (AnyText) normalizes by max(len_pred, len_gt); the two coincide unless the
prediction is LONGER than the GT (hallucinated extra characters).
"""

import argparse
import importlib.util
import json
import os
import sys

import Levenshtein

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from calculate_textonly_alignment import (  # noqa: E402
    METRIC_FILES as BASE_METRIC_FILES,
    build_filtered_dataset,
    key_to_gt_cache_key,
    load_sensitivity_module,
    load_text_subjects,
)

METRIC_FILES = dict(BASE_METRIC_FILES)
METRIC_FILES["OCR(CharAcc)"] = "char_acc_results.json"

DEFAULT_STEPS = [
    "original",
    "noised-0.875x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.375x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]


def char_accuracy(pred, gt):
    if not gt and not pred:
        return 1.0
    if not gt or not pred:
        return 0.0
    ed = Levenshtein.distance(pred, gt)
    return max(0.0, min(1.0, 1.0 - ed / len(gt)))


def compute_step_char_acc(gt_cache, gen_cache):
    """Returns (results {key: float}, details dict) for one ladder step."""
    results = {}
    details = {"per_key": {}, "excluded_read_error": []}
    for key, gen in gen_cache.items():
        if gen.get("read_error"):
            details["excluded_read_error"].append(key)
            continue
        gt = gt_cache.get(key, {})
        if gt.get("read_error"):
            details["excluded_read_error"].append(key)
            continue
        pred_text = gen.get("text") or ""
        gt_text = gt.get("text") or ""
        acc = char_accuracy(pred_text, gt_text)
        results[key] = round(acc, 4)
        details["per_key"][key] = {
            "char_acc": round(acc, 4),
            "ed": Levenshtein.distance(pred_text, gt_text) if (gt_text and pred_text) else None,
            "gt_len": len(gt_text),
            "pred_len": len(pred_text),
        }
    return results, details


def main():
    parser = argparse.ArgumentParser(
        description="Character Accuracy (1 - ed/len(gt)) from OCR caches + alignment summaries."
    )
    parser.add_argument(
        "--rating_dir",
        type=str,
        default="/home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn_distorted/flux-klein",
    )
    parser.add_argument(
        "--ocr_cache_dir",
        type=str,
        default="/home/gpuuser/woosung/Dreambench-Meticulous/rating/ocr_cache",
    )
    parser.add_argument(
        "--gt_cache",
        type=str,
        default="/home/gpuuser/woosung/Dreambench-Meticulous/rating/ocr_cache/amzn_references__duguang.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/gpuuser/woosung/Dreambench-Meticulous/scripts/evaluation/log",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="3-step",
        choices=["3-step", "5-step", "8-step", "area-all", "custom"],
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="Ladder step dirs to score (default: the 5 known flux-klein SDG steps present in the cache dir).",
    )
    parser.add_argument(
        "--sensitivity_script",
        type=str,
        default=os.path.join(HERE, "calculate_rank_alignment_with_sensitivity.py"),
    )
    args = parser.parse_args()

    steps = args.steps or [s for s in DEFAULT_STEPS if os.path.exists(
        os.path.join(args.ocr_cache_dir, f"flux-klein__{s}__duguang.json"))]

    with open(args.gt_cache, "r", encoding="utf-8") as f:
        gt_cache_all = json.load(f)
    # Index GT cache by rating key as well: "<cat>/<asin>/reference.jpg" -> key lookup
    gt_by_key = {}
    for key in set(k for s in steps for k in _gen_keys(args.ocr_cache_dir, s)):
        gt_key = key_to_gt_cache_key(key)
        if gt_key and gt_key in gt_cache_all:
            gt_by_key[key] = gt_cache_all[gt_key]

    mod = load_sensitivity_module(args.sensitivity_script)
    sequence = mod.PRESET_SEQUENCES.get(args.preset, mod.PRESET_SEQUENCES["3-step"])
    preset_steps = [m for m, _ in sequence]

    # 1) Compute + write char_acc results per step
    for step in steps:
        gen_cache = _load_step_cache(args.ocr_cache_dir, step)
        if not gen_cache:
            print(f"[warn] no generated cache for step {step}; skipping", file=sys.stderr)
            continue
        results, details = compute_step_char_acc(gt_by_key, gen_cache)
        n_err = len(details["excluded_read_error"])
        print(
            f"[characc] step {step}: {len(results)} entries, "
            f"{n_err} read_error excluded ({100.0 * n_err / max(1, len(results) + n_err):.1f}%)"
        )
        out_dir = os.path.join(args.rating_dir, step)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "char_acc_results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        with open(os.path.join(out_dir, "char_acc_details.json"), "w", encoding="utf-8") as f:
            json.dump(details, f, indent=1)

    # 2) Alignment summaries (full + text-explicit), reusing the sensitivity math
    text_subjects = load_text_subjects(args.gt_cache)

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

    rows_full = summarize("full", None)
    rows_text = summarize("text-only", text_subjects)

    os.makedirs(args.output_dir, exist_ok=True)

    for scope_name, rows in (("FULL (643 keys)", rows_full), ("TEXT-EXPLICIT (non-empty OCR GT)", rows_text)):
        df = pd.DataFrame(rows)
        print("\n" + "=" * 100)
        print(f"{scope_name} - 3-step ladder")
        print("=" * 100)
        print(df.to_string(index=False))

    pd.DataFrame(rows_full).to_csv(
        os.path.join(args.output_dir, "characc_alignment_summary_full.csv"), index=False)
    pd.DataFrame(rows_text).to_csv(
        os.path.join(args.output_dir, "characc_alignment_summary_textonly.csv"), index=False)
    print(f"\nSaved CSVs: characc_alignment_summary_full.csv, characc_alignment_summary_textonly.csv "
          f"-> {args.output_dir}")

    # 3) Quick eyeball examples
    print("\nExample char-acc computations (step=original):")
    example_cache = _load_step_cache(args.ocr_cache_dir, "original")
    shown = 0
    for key, gen in example_cache.items():
        gt = gt_by_key.get(key, {})
        gt_text = (gt.get("text") or "")
        pred_text = (gen.get("text") or "")
        if gt_text and pred_text and shown < 2:
            acc = char_accuracy(pred_text, gt_text)
            print(f"  {key}\n    GT  ({len(gt_text)} ch): {gt_text[:80]!r}")
            print(f"    PRED({len(pred_text)} ch): {pred_text[:80]!r}\n    CharAcc={acc:.4f}")
            shown += 1


def _gen_keys(ocr_cache_dir, step):
    path = os.path.join(ocr_cache_dir, f"flux-klein__{step}__duguang.json")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).keys()


def _load_step_cache(ocr_cache_dir, step):
    path = os.path.join(ocr_cache_dir, f"flux-klein__{step}__duguang.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()
