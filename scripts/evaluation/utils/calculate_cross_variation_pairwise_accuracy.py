#!/usr/bin/env python3
"""
calculate_cross_variation_pairwise_accuracy.py

Calculates pairwise accuracy and rank alignment statistics of metric models
for SDG image pairs that share the same SDG model and reference ASIN,
but are generated from different prompts (different variations) and different
distortion scales.

Restricted to ASINs with >= 2 variations, evaluated globally across the entire dataset.

Supported CLI Options:
  --preset [3-step | refined | 5-step | 8-step | area-all | custom]
  --scales original 0.875x 0.625x 0.375x 0.25x
  --dimension ["Noise Strength" | "Noise Area"]
  --plot_curves (generates high-DPI publication comparison plots)

Outputs:
  - cross_variation_pairwise_summary.csv (main summary table with AUCC and concordance scores)
  - cross_variation_epsilon_sweep_curves.csv (dense curve data points)
  - cross_variation_epsilon_sweep_zscore.png (Z-score sweep comparison plot)
  - discordant_pairs_cross_variation.csv (logged discordant pairs)
"""

import argparse
import glob
import json
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Full Dictionary of Noise Strength Steps (Ordered Weakest Noise -> Strongest Noise)
NOISE_STRENGTH_DICT = {
    "refined": ("refined", 0),
    "original": ("original", 1),
    "1.0x": ("noised-1.0x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 2),
    "1.0": ("noised-1.0x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 2),
    "0.875x": ("noised-0.875x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 3),
    "0.875": ("noised-0.875x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 3),
    "0.75x": ("noised-0.75x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 4),
    "0.75": ("noised-0.75x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 4),
    "0.625x": ("noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 5),
    "0.625": ("noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 5),
    "0.5x": ("noised-0.5x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 6),
    "0.5": ("noised-0.5x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 6),
    "0.375x": ("noised-0.375x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 7),
    "0.375": ("noised-0.375x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 7),
    "0.25x": ("noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 8),
    "0.25": ("noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 8),
}

# Full Dictionary of Noise Area Steps (Ordered Smallest Area -> Largest Area)
NOISE_AREA_DICT = {
    "original": ("original", 0),
    "0.25": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.25_timestep-10", 1),
    "0.375": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.375_timestep-10", 2),
    "0.5": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.5_timestep-10", 3),
    "0.625": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.625_timestep-10", 4),
    "0.75": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.75_timestep-10", 5),
    "0.875": ("noised-0.5x_masked-dino-adaptive_height-ratio-0.875_timestep-10", 6),
    "1.0": ("noised-0.5x_masked-dino-adaptive_height-ratio-1.0_timestep-10", 7),
}

PRESET_SEQUENCES = {
    "3-step": [
        NOISE_STRENGTH_DICT["original"],
        NOISE_STRENGTH_DICT["0.625x"],
        NOISE_STRENGTH_DICT["0.25x"],
    ],
    "refined": [
        NOISE_STRENGTH_DICT["refined"],
        NOISE_STRENGTH_DICT["original"],
        NOISE_STRENGTH_DICT["0.625x"],
        NOISE_STRENGTH_DICT["0.25x"],
    ],
    "5-step": [
        NOISE_STRENGTH_DICT["original"],
        NOISE_STRENGTH_DICT["0.875x"],
        NOISE_STRENGTH_DICT["0.625x"],
        NOISE_STRENGTH_DICT["0.375x"],
        NOISE_STRENGTH_DICT["0.25x"],
    ],
    "8-step": [
        NOISE_STRENGTH_DICT["original"],
        NOISE_STRENGTH_DICT["1.0x"],
        NOISE_STRENGTH_DICT["0.875x"],
        NOISE_STRENGTH_DICT["0.75x"],
        NOISE_STRENGTH_DICT["0.625x"],
        NOISE_STRENGTH_DICT["0.5x"],
        NOISE_STRENGTH_DICT["0.375x"],
        NOISE_STRENGTH_DICT["0.25x"],
    ],
    "area-all": [
        NOISE_AREA_DICT["original"],
        NOISE_AREA_DICT["0.25"],
        NOISE_AREA_DICT["0.375"],
        NOISE_AREA_DICT["0.5"],
        NOISE_AREA_DICT["0.625"],
        NOISE_AREA_DICT["0.75"],
        NOISE_AREA_DICT["0.875"],
        NOISE_AREA_DICT["1.0"],
    ],
}

metric_files = {
    "CLIP": "clip_results.json",
    "DINO": "dino_results.json",
    "DreamBench++": "dreambench_plus_results.json",
    "VIEScore": "viescore_results.json",
    "keypoints": "keypoints_results.json",
    "Qwen3-VL-8B_bbox-crop": "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json",
    "ID-Sim": "idsim_results.json",
}

# Regex for parsing image keys into (category, asin, variation)
# Standard format: raw_meta_{category}_{asin}_variation_{id}
KEY_REGEX = re.compile(r"^(.*)_([A-Z0-9]{10})_(variation_.*)$")

# Dense sweep vectors
ZSCORE_THRESHOLDS_K = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate cross-variation pairwise accuracy across distortion scales for ASINs with >= 2 variations."
    )
    parser.add_argument(
        "--rating_dir",
        type=str,
        default="/root/Desktop/workspace/woosung/commercial-dreambench/rating/amzn_distorted/flux-klein",
        help="Path to rating directory containing model subfolders with JSON evaluation results.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/log",
        help="Directory to save output CSV summary and plots.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="cross_variation_pairwise_summary.csv",
        help="Filename for sensitivity summary CSV.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=["3-step", "refined", "5-step", "8-step", "area-all", "custom"],
        default="3-step",
        help="Predefined distortion ladder preset (default: 3-step).",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        default=None,
        help="Custom list of noise scale keys (e.g. --scales original 0.875x 0.625x 0.25x).",
    )
    parser.add_argument(
        "--dimension",
        type=str,
        default="Noise Strength",
        help="Name of distortion dimension.",
    )
    parser.add_argument(
        "--exclude_file",
        type=str,
        default="/root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/filtering/excluded_keys.json",
        help="Path to JSON file containing list of image keys to exclude from evaluation.",
    )
    parser.add_argument(
        "--discordant_file",
        type=str,
        default="discordant_pairs_cross_variation.csv",
        help="Filename for logging discordant pairs in output_dir.",
    )
    parser.add_argument(
        "--plot_curves",
        action="store_true",
        default=True,
        help="Generate and save PNG plots for Z-Score sweep curves.",
    )
    return parser.parse_args()


def resolve_sequence(args):
    if args.scales:
        seq = []
        mapping = NOISE_AREA_DICT if "area" in args.dimension.lower() else NOISE_STRENGTH_DICT
        for s in args.scales:
            cleaned_s = s.strip().lower()
            if cleaned_s in mapping:
                seq.append(mapping[cleaned_s])
            else:
                seq.append((s, len(seq) + 1))
        return seq

    if args.preset in PRESET_SEQUENCES:
        return PRESET_SEQUENCES[args.preset]

    return PRESET_SEQUENCES["3-step"]


def load_all_data(rating_dir):
    dataset = {}
    for metric_name in metric_files:
        dataset[metric_name] = {}

    for model_dir in os.listdir(rating_dir):
        full_dir = os.path.join(rating_dir, model_dir)
        if not os.path.isdir(full_dir):
            continue

        for metric_name, filename in metric_files.items():
            json_path = os.path.join(full_dir, filename)
            if not os.path.exists(json_path):
                found_paths = glob.glob(os.path.join(full_dir, "**", filename), recursive=True)
                if found_paths:
                    json_path = found_paths[0]

            if os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    dataset[metric_name][model_dir] = json.load(f)

    return dataset


def load_exclusion_file(path):
    if not path or not os.path.exists(path):
        return set(), {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return set(data), {}
        elif isinstance(data, dict):
            ex_keys = set(data.get("excluded_keys", []))
            ex_scales = {k: set(v) for k, v in data.get("excluded_scales", {}).items()}
            return ex_keys, ex_scales
    except Exception as e:
        print(f"Warning: Could not load exclude file {path}: {e}")
    return set(), {}


def parse_image_key(key):
    """
    Decomposes an image key like 'raw_meta_All_Beauty_B00YE966A6_variation_1'
    into (category, asin, variation).
    """
    match = KEY_REGEX.match(key)
    if match:
        return match.group(1), match.group(2), match.group(3)

    # Fallback splitting from right
    parts = key.rsplit("_", 2)
    if len(parts) == 3 and parts[1] == "variation":
        prefix, var_word, var_id = parts
        cat_asin = prefix.rsplit("_", 1)
        if len(cat_asin) == 2:
            return cat_asin[0], cat_asin[1], f"{var_word}_{var_id}"
    return None, None, None


def compute_cohens_d(group1, group2):
    g1 = np.array(group1, dtype=float)
    g2 = np.array(group2, dtype=float)
    if len(g1) < 2 or len(g2) < 2:
        return np.nan
    n1, n2 = len(g1), len(g2)
    var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0 or np.isnan(pooled_sd):
        return 0.0
    return (np.mean(g1) - np.mean(g2)) / pooled_sd


def compute_aucc(x_vals, y_vals):
    """Computes Area Under the Concordance Curve normalized by x_max."""
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)
    if len(x) < 2 or (x[-1] - x[0]) == 0:
        return np.nan
    area = np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)
    return area / (x[-1] - x[0])


def evaluate_cross_variation_pairs(
    dataset,
    metric_name,
    sequence,
    dimension_name="Noise Strength",
    excluded_keys=None,
    excluded_scales=None,
):
    """
    Evaluates cross-variation pairwise accuracy for a single metric.

    Pairs are formed from images sharing the same ASIN, but having different variations
    and different distortion ladder steps.
    """
    ladder_models = [m for m, _ in sequence]

    # Organize metric data: asin -> variation -> ladder_index -> score
    asin_data = {}
    all_scores_flat = []

    for ladder_idx, (model_name, _) in enumerate(sequence):
        model_scores = dataset[metric_name].get(model_name, {})
        for img_key, score in model_scores.items():
            if excluded_keys and img_key in excluded_keys:
                continue
            if excluded_scales and img_key in excluded_scales and model_name in excluded_scales[img_key]:
                continue

            category, asin, variation = parse_image_key(img_key)
            if not asin or not variation:
                continue

            val = round(float(score), 4)
            all_scores_flat.append(val)

            if asin not in asin_data:
                asin_data[asin] = {
                    "category": category,
                    "variations": {},
                }
            if variation not in asin_data[asin]["variations"]:
                asin_data[asin]["variations"][variation] = {}

            asin_data[asin]["variations"][variation][ladder_idx] = {
                "score": val,
                "img_key": img_key,
                "model_name": model_name,
            }

    # Filter for ASINs that have >= 2 variations
    qualified_asins = {
        asin: info for asin, info in asin_data.items() if len(info["variations"]) >= 2
    }

    if not qualified_asins:
        return {
            "num_asins": 0,
            "total_pairs": 0,
            "metric_sigma": np.nan,
            "strict_concordance": np.nan,
            "aucc_zscore": np.nan,
            "tie_rate_mean": np.nan,
            "discordant_rate_mean": np.nan,
            "somers_d_mean": np.nan,
            "zscore_curve_k": [],
            "pair_decomposition": {},
            "discordant_records": [],
        }

    # Metric standard deviation for normalized Z-score sweep
    metric_sigma = np.std(all_scores_flat, ddof=1) if len(all_scores_flat) > 1 else 1.0
    if metric_sigma == 0 or np.isnan(metric_sigma):
        metric_sigma = 1.0

    # Accumulators
    zscore_margin_counts = {k: 0 for k in ZSCORE_THRESHOLDS_K}
    pair_stats = {}
    for i_idx in range(len(sequence)):
        for j_idx in range(i_idx + 1, len(sequence)):
            pair_stats[(i_idx, j_idx)] = {
                "total": 0,
                "conc": 0,
                "zscore_counts": {k: 0 for k in ZSCORE_THRESHOLDS_K},
            }

    P_total = 0  # Concordant (weaker distortion > stronger distortion)
    Q_total = 0  # Discordant (weaker distortion < stronger distortion)
    T_total = 0  # Tie (weaker distortion == stronger distortion)
    step0_scores = []
    step1_scores = []
    discordant_records = []

    # Iterate over qualified ASINs and form all cross-variation pairs
    for asin, info in sorted(qualified_asins.items()):
        category = info["category"]
        vars_dict = info["variations"]
        var_names = sorted(vars_dict.keys())

        # For every ordered pair of distinct variations (v_A, v_B) with v_A != v_B
        for v_a in var_names:
            for v_b in var_names:
                if v_a == v_b:
                    continue

                # For every pair of ladder steps (i, j) where i < j (step i is weaker distortion than step j)
                for i_idx in range(len(sequence)):
                    for j_idx in range(i_idx + 1, len(sequence)):
                        if i_idx not in vars_dict[v_a] or j_idx not in vars_dict[v_b]:
                            continue

                        item_i = vars_dict[v_a][i_idx]
                        item_j = vars_dict[v_b][j_idx]

                        score_i = item_i["score"]  # Expected higher (weaker distortion)
                        score_j = item_j["score"]  # Expected lower (stronger distortion)
                        abs_diff = score_i - score_j

                        if i_idx == 0 and j_idx == 1:
                            step0_scores.append(score_i)
                            step1_scores.append(score_j)

                        pair_key = (i_idx, j_idx)
                        pair_stats[pair_key]["total"] += 1

                        if score_i > score_j:
                            P_total += 1
                            pair_stats[pair_key]["conc"] += 1
                            for k in ZSCORE_THRESHOLDS_K:
                                if abs_diff >= (k * metric_sigma):
                                    zscore_margin_counts[k] += 1
                                    pair_stats[pair_key]["zscore_counts"][k] += 1

                        elif score_i < score_j:
                            Q_total += 1
                            discordant_records.append({
                                "Metric": metric_name,
                                "Dimension": dimension_name,
                                "ASIN": asin,
                                "Category": category,
                                "Step 1 (Weaker Distortion)": item_i["model_name"],
                                "Step 1 Variation": v_a,
                                "Step 1 Key": item_i["img_key"],
                                "Score 1": score_i,
                                "Step 2 (Stronger Distortion)": item_j["model_name"],
                                "Step 2 Variation": v_b,
                                "Step 2 Key": item_j["img_key"],
                                "Score 2": score_j,
                                "Score Diff (S2 - S1)": round(score_j - score_i, 4),
                            })
                        else:
                            T_total += 1

    total_pairs = P_total + Q_total + T_total

    # Compute continuous Z-score sweep curve
    zscore_curve_k = []
    for k in ZSCORE_THRESHOLDS_K:
        conc_pct = (zscore_margin_counts[k] / total_pairs * 100.0) if total_pairs > 0 else 0.0
        zscore_curve_k.append((k, conc_pct))

    x_z = [pt[0] for pt in zscore_curve_k]
    y_z = [pt[1] for pt in zscore_curve_k]
    aucc_z = compute_aucc(x_z, y_z)

    # Per-ladder-pair decomposition
    pair_decomposition = {}
    for pair_key, pdata in pair_stats.items():
        p_tot = pdata["total"]
        p_conc = (pdata["conc"] / p_tot * 100.0) if p_tot > 0 else 0.0
        p_z_curve = []
        for k in ZSCORE_THRESHOLDS_K:
            pct = (pdata["zscore_counts"][k] / p_tot * 100.0) if p_tot > 0 else 0.0
            p_z_curve.append((k, pct))
        p_aucc = compute_aucc([p[0] for p in p_z_curve], [p[1] for p in p_z_curve])
        pair_decomposition[pair_key] = {
            "total": p_tot,
            "conc": float(p_conc),
            "aucc": float(p_aucc),
        }

    strict_conc = (P_total / total_pairs * 100.0) if total_pairs > 0 else 0.0
    disc_rate = (Q_total / total_pairs * 100.0) if total_pairs > 0 else 0.0
    tie_rate = (T_total / total_pairs * 100.0) if total_pairs > 0 else 0.0
    somers_d = (P_total - Q_total) / total_pairs if total_pairs > 0 else 0.0
    cohens_d = compute_cohens_d(step0_scores, step1_scores)

    return {
        "num_asins": len(qualified_asins),
        "total_pairs": total_pairs,
        "metric_sigma": float(metric_sigma),
        "strict_concordance": float(strict_conc),
        "aucc_zscore": float(aucc_z),
        "tie_rate_mean": float(tie_rate),
        "discordant_rate_mean": float(disc_rate),
        "somers_d_mean": float(somers_d),
        "cohens_d": float(cohens_d) if not np.isnan(cohens_d) else np.nan,
        "zscore_curve_k": zscore_curve_k,
        "pair_decomposition": pair_decomposition,
        "discordant_records": discordant_records,
    }


def generate_publication_plots(curve_records_z, output_dir, dimension_name):
    """Generates clean publication comparison plots for Z-score sweep."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    color_map = {
        "CLIP": "#7f7f7f",
        "CLIP_bbox-crop": "#1f77b4",
        "DINO": "#bcbd22",
        "DINO_bbox-crop": "#2ca02c",
        "DreamBench++": "#8c564b",
        "VIEScore": "#e377c2",
        "keypoints": "#ff7f0e",
        "Ours-GLM-4.6V-Flash_bbox-crop": "#9467bd",
        "Qwen3-VL-8B_bbox-crop": "#d62728",
        "Ours-Qwen3-VL-8B-Instruct_bbox-crop": "#d62728",
        "Ours-Qwen3-VL-32B-Instruct_image-reversed_bbox-crop": "#8c2d04",
    }

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    for metric_name, pts in curve_records_z.items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = color_map.get(metric_name, None)
        lw = 2.5 if "Ours" in metric_name or "Qwen3" in metric_name else 1.8
        ls = "-" if "crop" in metric_name.lower() or "Ours" in metric_name else "--"
        label = metric_name.replace("_bbox-crop", " (Crop)").replace("Ours-", "Ours: ")
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="s" if "Ours" in metric_name else None,
            markersize=4,
        )

    ax.set_title(
        f"Cross-Variation Pairwise Stability Curve ({dimension_name})\nConcordance vs. Z-Score Margin Threshold ($k\\cdot\\sigma$)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Normalized Margin Threshold $k \\cdot \\sigma$", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pairwise Concordance Rate (%)", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle=":", linewidth=1.2, label="Random Chance (50%)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

    plot_path_z = os.path.join(output_dir, "cross_variation_epsilon_sweep_zscore.png")
    fig.savefig(plot_path_z, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Z-Score Sweep Plot: {plot_path_z}")


def main():
    args = parse_args()
    sequence = resolve_sequence(args)

    print(f"Loading data from: {args.rating_dir}")
    print(f"Active Sequence ({len(sequence)} steps): {[m for m, _ in sequence]}")

    dataset = load_all_data(args.rating_dir)
    excluded_keys, excluded_scales = load_exclusion_file(args.exclude_file)
    print(f"Loaded {len(excluded_keys)} excluded keys, {len(excluded_scales)} items with dropped scales.")

    results = []
    all_discordant_records = []
    curve_records_z = {}
    dense_curve_rows = []
    pairwise_records = {}

    metrics = [m for m in metric_files.keys() if m in dataset and len(dataset[m]) > 0]

    for metric_name in metrics:
        print(f"\n--- Evaluating Metric: {metric_name} ---")
        eval_dict = evaluate_cross_variation_pairs(
            dataset,
            metric_name,
            sequence,
            dimension_name=args.dimension,
            excluded_keys=excluded_keys,
            excluded_scales=excluded_scales,
        )

        num_asins = eval_dict["num_asins"]
        total_pairs = eval_dict["total_pairs"]
        print(f"  Qualified ASINs (>=2 variations): {num_asins}")
        print(f"  Total Cross-Variation Pairs: {total_pairs}")
        print(f"  Strict Pairwise Accuracy: {eval_dict['strict_concordance']:.2f}%")
        print(f"  Tie Rate: {eval_dict['tie_rate_mean']:.2f}%")
        print(f"  Cohen's d (Step 0 vs 1): {eval_dict['cohens_d']:.4f}")
        print(f"  AUC_z: {eval_dict['aucc_zscore']:.2f}")

        results.append({
            "Metric": metric_name,
            "Qualified ASINs": num_asins,
            "Total Pairs": total_pairs,
            "Strict Pairwise Accuracy (%)": round(eval_dict["strict_concordance"], 2),
            "Discordant Rate (%)": round(eval_dict["discordant_rate_mean"], 2),
            "Tie Rate (%)": round(eval_dict["tie_rate_mean"], 2),
            "Cohen's d": round(eval_dict["cohens_d"], 4) if not np.isnan(eval_dict["cohens_d"]) else np.nan,
            "AUC_z": round(eval_dict["aucc_zscore"], 2),
        })

        if eval_dict["zscore_curve_k"]:
            curve_records_z[metric_name] = eval_dict["zscore_curve_k"]
            for k_val, pct_val in eval_dict["zscore_curve_k"]:
                dense_curve_rows.append({
                    "Metric": metric_name,
                    "Dimension": args.dimension,
                    "k_sigma_margin": k_val,
                    "Concordance_Pct": pct_val,
                })

        pairwise_records[metric_name] = eval_dict["pair_decomposition"]
        all_discordant_records.extend(eval_dict["discordant_records"])

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Main summary table
    df_summary = pd.DataFrame(results)
    out_csv_path = os.path.join(args.output_dir, args.output_csv)
    df_summary.to_csv(out_csv_path, index=False)
    print("\n" + "=" * 80)
    print("CROSS-VARIATION PAIRWISE ACCURACY SUMMARY TABLE")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("=" * 80)
    print(f"\nSaved Main Summary Table: {out_csv_path}")

    # 2. Pairwise decomposition table
    pair_rows = []
    for metric_name, p_decomp in pairwise_records.items():
        for (i_idx, j_idx), stats in p_decomp.items():
            step_i_name = sequence[i_idx][0]
            step_j_name = sequence[j_idx][0]
            pair_rows.append({
                "Metric": metric_name,
                "Pair": f"Step {i_idx} vs Step {j_idx}",
                "Step_Weaker": step_i_name,
                "Step_Stronger": step_j_name,
                "Total Pairs": stats["total"],
                "Pairwise Concordance (%)": round(stats["conc"], 2),
                "AUCC (Z-Score)": round(stats["aucc"], 2),
            })
    if pair_rows:
        df_pairwise = pd.DataFrame(pair_rows)
        decomp_csv_path = os.path.join(
            args.output_dir,
            f"cross_variation_pairwise_decomposition_{args.preset}.csv",
        )
        df_pairwise.to_csv(decomp_csv_path, index=False)
        print(f"Saved Pairwise Decomposition Table: {decomp_csv_path}")

    # 3. Dense sweep curves
    if dense_curve_rows:
        df_curves = pd.DataFrame(dense_curve_rows)
        curves_csv_path = os.path.join(args.output_dir, "cross_variation_epsilon_sweep_curves.csv")
        df_curves.to_csv(curves_csv_path, index=False)
        print(f"Saved Dense Curves CSV: {curves_csv_path}")

    # 4. Discordant pairs logging
    if all_discordant_records:
        df_disc = pd.DataFrame(all_discordant_records)
        disc_path = os.path.join(args.output_dir, args.discordant_file)
        df_disc.to_csv(disc_path, index=False)
        print(f"Saved Discordant Pairs Log ({len(all_discordant_records)} rows): {disc_path}")

    # 5. Publication plot
    if args.plot_curves and curve_records_z:
        generate_publication_plots(curve_records_z, args.output_dir, args.dimension)


if __name__ == "__main__":
    main()
