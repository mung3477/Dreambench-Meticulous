#!/usr/bin/env python3
"""
calculate_textonly_alignment.py

Recomputes 3-ladder Pairwise Accuracy (strict concordance) and AUCC (Z-Score)
restricted to subjects whose OCR ground-truth text is non-empty ("text explicitly
included" subset). The categorization rule is the existence of OCR GT: a subject
(category/ASIN) is included iff the OCR of its reference.jpg (cached by eval_ocr.py)
contains non-empty text.

Math is reused verbatim from calculate_rank_alignment_with_sensitivity.py via
importlib so concordance / z-sweep / AUCC numbers are bit-identical to the full-set run.

Reported metrics (row display names):
  Ours(Crop-224)  <- ours-Qwen3-VL-8B-Instruct_crop-224_bbox-crop_results.json
  OCR(F1)         <- ocr_results.json  (MARIO-Eval word-level F1; renamed per request)
  NED (AnyText)   <- ned_results.json  (stored as 1 - NED, higher = better)
"""

import argparse
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def _resolve(default_path: str, repo_relative: str) -> str:
    """Use the H100 absolute default when it exists on this host; otherwise
    fall back to the repo-relative path (resolved against the repo root)."""
    return default_path if os.path.exists(default_path) else os.path.join(REPO_ROOT, repo_relative)


METRIC_FILES = {
    "Ours(Crop-224)": "ours-Qwen3-VL-8B-Instruct_crop-224_bbox-crop_results.json",
    "OCR(F1)": "ocr_results.json",
    "NED (AnyText)": "ned_results.json",
}

KEY_RE = re.compile(r"^(?P<cat>raw_meta_.+)_(?P<asin>[A-Z0-9]{10})_(?P<var>variation_\d+)$")


def load_sensitivity_module(path):
    spec = importlib.util.spec_from_file_location(
        "calculate_rank_alignment_with_sensitivity", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_text_subjects(gt_cache_path):
    """Return set of '<category>/<asin>/reference.jpg' whose OCR GT text is non-empty."""
    with open(gt_cache_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    return {k for k, v in gt.items() if (v.get("text") or "").strip()}


def key_to_gt_cache_key(key):
    m = KEY_RE.match(key)
    if not m:
        return None
    return f"{m.group('cat')}/{m.group('asin')}/reference.jpg"


def build_filtered_dataset(rating_dir, steps, text_subjects):
    dataset = {m: {} for m in METRIC_FILES}
    stats = {}
    for metric, filename in METRIC_FILES.items():
        for step in steps:
            path = os.path.join(rating_dir, step, filename)
            if not os.path.exists(path):
                print(f"[warn] missing results file: {path}", file=sys.stderr)
                continue
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            raw.pop("overall_mean", None)
            kept = {}
            for key, val in raw.items():
                gt_key = key_to_gt_cache_key(key)
                if gt_key is not None and gt_key in text_subjects:
                    kept[key] = val
            dataset[metric][step] = kept
            stats[(metric, step)] = (len(raw), len(kept))
    return dataset, stats


def main():
    parser = argparse.ArgumentParser(
        description="Pairwise Acc / AUCC on text-bearing subjects only (OCR-GT-exists rule)."
    )
    parser.add_argument(
        "--rating_dir",
        type=str,
        default=_resolve("/home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn_distorted/flux-klein",
                         "rating/amzn_distorted/flux-klein"),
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
    parser.add_argument(
        "--preset",
        type=str,
        default="3-step",
        choices=["3-step", "5-step", "8-step", "area-all", "custom"],
    )
    parser.add_argument(
        "--sensitivity_script",
        type=str,
        default=os.path.join(HERE, "calculate_rank_alignment_with_sensitivity.py"),
    )
    args = parser.parse_args()

    mod = load_sensitivity_module(args.sensitivity_script)
    sequence = mod.PRESET_SEQUENCES.get(args.preset, mod.PRESET_SEQUENCES["3-step"])
    steps = [m for m, _ in sequence]

    text_subjects = load_text_subjects(args.gt_cache)
    print(f"Text-bearing subjects (non-empty OCR GT): {len(text_subjects)}")

    dataset, stats = build_filtered_dataset(args.rating_dir, steps, text_subjects)
    for (metric, step), (total, kept) in sorted(stats.items()):
        print(f"  {metric:<16} {step[:28]:<30} {kept}/{total} keys kept")

    results = []
    decomp_rows = []
    for metric in METRIC_FILES:
        if not dataset[metric]:
            continue
        res = mod.evaluate_sequence_with_sweeps(
            dataset, metric, sequence, dimension_name="Noise Strength (text-only)"
        )
        results.append(
            {
                "Metric": metric,
                "Images": res["num_images"],
                "Pairs": res["total_pairs"],
                "Pairwise Acc %": res["strict_concordance"],
                "Tie Rate %": res["tie_rate_mean"],
                "AUCC (Z)": res["aucc_zscore"],
                "Cohen's d (Mild)": res["cohens_d_subtle"],
            }
        )
        for (i, j), pd in res.get("pair_decomposition", {}).items():
            decomp_rows.append(
                {
                    "Metric": metric,
                    "Pair": f"{steps[i]} -> {steps[j]}",
                    "Conc %": pd["conc"],
                    "AUCC_z": pd["aucc"],
                }
            )

    import pandas as pd

    df = pd.DataFrame(results)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print(f"TEXT-EXPLICIT SUBSET RANK ALIGNMENT ({len(sequence)}-step ladder, subjects with non-empty OCR GT)")
    print("=" * 100)
    print(df.to_string(index=False))

    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = os.path.join(args.output_dir, "textonly_alignment_summary.csv")
    df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary CSV: {summary_csv}")

    if decomp_rows:
        df_decomp = pd.DataFrame(decomp_rows)
        print("\nPAIRWISE DECOMPOSITION (text-explicit subset)")
        print(df_decomp.to_string(index=False))
        decomp_csv = os.path.join(args.output_dir, "textonly_pairwise_decomposition.csv")
        df_decomp.to_csv(decomp_csv, index=False)
        print(f"Saved decomposition CSV: {decomp_csv}")


if __name__ == "__main__":
    main()
