#!/usr/bin/env python3
"""Subject-clustered bootstrap CIs and 100-subject subsampling for the SDG swap experiment.

Statistics follow scripts/evaluation/utils/calculate_rank_alignment_with_sensitivity.py:
  - scores rounded to 4 decimals before any comparison;
  - strict pairwise accuracy: a pair is concordant iff original > swapped; ties
    stay in the denominator and never earn credit (strict_concordance);
  - AUC_z: concordance % over the fixed k-grid ZSCORE_THRESHOLDS_K with margin
    k * sigma (sigma = std(ddof=1) of the mode's full 810-score pool, fixed
    across resamples so curves stay on one scale), area by trapezoid divided by
    the k-range.

Resampling follows scripts/evaluation/stress-test/pairacc_subject_bootstrap.py:
  - bootstrap: B=2000, seed 42; clusters = ASINs (subjects), resampled with
    replacement via multinomial counts; both modes are recomputed on the SAME
    resampled clusters so the mode difference is paired; 95% CI = 2.5/97.5
    percentiles, "meaningful" when the difference CI excludes 0;
  - subsample: S draws of 100 unique ASINs without replacement (seed 43),
    all comparisons of the drawn subjects pooled, same draw used for both modes.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ZSCORE_THRESHOLDS_K = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
METRIC = "ours-Qwen3-VL-8B-Instruct"
B_BOOTSTRAP = 2000
B_SUBSAMPLE = 2000
SUBSAMPLE_N = 100
SEED_BOOTSTRAP = 42
SEED_SUBSAMPLE = 43


def load_deltas(run_dir: Path):
    """Per-comparison (original - swapped) 4dp-rounded deltas, aligned across modes."""
    deltas, asins = {}, {}
    for mode in ("fine", "both"):
        data = json.loads((run_dir / f"eval-{mode}" / f"evaluation_results_{METRIC}.json").read_text())
        rows = {}
        for item in data.get("pair_details", []):
            key = item.get("sample_key", "")
            if key.endswith("__original"):
                rows.setdefault(key[: -len("__original")], {})["original"] = item["aggregated_scores"].get("ours")
            elif key.endswith("__swapped"):
                rows.setdefault(key[: -len("__swapped")], {})["swapped"] = item["aggregated_scores"].get("ours")
        for key, scores in rows.items():
            o, s = scores.get("original"), scores.get("swapped")
            if isinstance(o, (int, float)) and isinstance(s, (int, float)):
                deltas.setdefault(key, {})[mode] = round(float(o), 4) - round(float(s), 4)
                asins[key] = key.split("_", 1)[1].rsplit("_", 1)[0]
    keys = sorted(k for k, v in deltas.items() if "fine" in v and "both" in v)
    return (
        np.array([deltas[k]["fine"] for k in keys]),
        np.array([deltas[k]["both"] for k in keys]),
        np.array([asins[k] for k in keys]),
        keys,
    )


def pool_sigma(scores: np.ndarray) -> float:
    sigma = float(np.std(scores, ddof=1)) if len(scores) > 1 else 1.0
    return sigma if sigma > 0 else 1.0


def margin_matrix(delta: np.ndarray, sigma: float) -> np.ndarray:
    """(n, k) indicator: concordant AND delta >= k * sigma (k=0 reduces to delta>0)."""
    return ((delta[:, None] > 0) & (delta[:, None] >= np.array(ZSCORE_THRESHOLDS_K)[None, :] * sigma)).astype(float)


def auc_z_from_weights(margins: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted AUC_z per resample; weights shape (B, n) or (n,)."""
    w = weights if weights.ndim == 2 else weights[None, :]
    totals = w.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(totals > 0, (w @ margins) / np.maximum(totals, 1) * 100.0, 0.0)
    x = np.array(ZSCORE_THRESHOLDS_K, dtype=float)
    area = np.trapezoid(y, x, axis=1)
    return area / (x[-1] - x[0])


def point_estimates(delta: np.ndarray, margins: np.ndarray) -> tuple[float, float]:
    n = len(delta)
    acc = float((delta > 0).sum() / n * 100.0)
    auc = float(auc_z_from_weights(margins, np.ones(n))[0])
    return acc, auc


def cluster_weights(clusters: np.ndarray, n_draws: int, seed: int, with_replacement: bool,
                    n_pick: int | None = None) -> np.ndarray:
    """(draws, n) weights: multinomial cluster counts (bootstrap) or 0/1 subsample masks."""
    unique, codes = np.unique(clusters, return_inverse=True)
    n_clusters = len(unique)
    rng = np.random.default_rng(seed)
    onehot = np.zeros((n_clusters, len(clusters)))
    onehot[codes, np.arange(len(clusters))] = 1.0
    if with_replacement:
        counts = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_draws)
        return counts @ onehot
    picks = n_pick or len(unique)
    weights = np.zeros((n_draws, len(clusters)))
    for b in range(n_draws):
        chosen = rng.choice(n_clusters, size=picks, replace=False)
        weights[b] = onehot[chosen].sum(axis=0)
    return weights


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "p2.5": float(np.percentile(values, 2.5)),
        "p97.5": float(np.percentile(values, 97.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--subsample-n", type=int, default=SUBSAMPLE_N)
    args = parser.parse_args()
    run_dir = args.run_dir

    delta_fine, delta_both, clusters, keys = load_deltas(run_dir)
    n = len(keys)
    unique_subjects = len(np.unique(clusters))
    score_pool = {}
    for mode in ("fine", "both"):
        data = json.loads((run_dir / f"eval-{mode}" / f"evaluation_results_{METRIC}.json").read_text())
        vals = [round(float(it["aggregated_scores"]["ours"]), 4)
                for it in data.get("pair_details", []) if isinstance(it.get("aggregated_scores", {}).get("ours"), (int, float))]
        score_pool[mode] = np.array(vals)
    sigma = {m: pool_sigma(score_pool[m]) for m in score_pool}
    margins = {"fine": margin_matrix(delta_fine, sigma["fine"]),
               "both": margin_matrix(delta_both, sigma["both"])}

    acc_pt = {m: point_estimates(d, margins[m])[0] for m, d in (("fine", delta_fine), ("both", delta_both))}
    auc_pt = {m: point_estimates(d, margins[m])[1] for m, d in (("fine", delta_fine), ("both", delta_both))}

    W = cluster_weights(clusters, B_BOOTSTRAP, SEED_BOOTSTRAP, with_replacement=True)
    boot = {}
    for mode, delta in (("fine", delta_fine), ("both", delta_both)):
        conc = (delta > 0).astype(float)
        boot[f"acc_{mode}"] = (W @ conc) / W.sum(axis=1) * 100.0
        boot[f"auc_{mode}"] = auc_z_from_weights(margins[mode], W)
    boot["diff_acc"] = boot["acc_both"] - boot["acc_fine"]
    boot["diff_auc"] = boot["auc_both"] - boot["auc_fine"]

    rows = []
    for name, label in (("acc_fine", "strict_pairacc_fine_%"), ("acc_both", "strict_pairacc_both_%"),
                        ("auc_fine", "auc_z_fine"), ("auc_both", "auc_z_both"),
                        ("diff_acc", "diff_pairacc_both_minus_fine_pp"), ("diff_auc", "diff_auc_z_both_minus_fine")):
        stat = summarize(boot[name])
        point = {"acc_fine": acc_pt["fine"], "acc_both": acc_pt["both"], "auc_fine": auc_pt["fine"],
                 "auc_both": auc_pt["both"], "diff_acc": acc_pt["both"] - acc_pt["fine"],
                 "diff_auc": auc_pt["both"] - auc_pt["fine"]}[name]
        rows.append({"statistic": label, "point": point, **stat})
    with (run_dir / "bootstrap_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["statistic", "point", "mean", "std", "p2.5", "p97.5"])
        writer.writeheader()
        writer.writerows(rows)

    S = cluster_weights(clusters, B_SUBSAMPLE, SEED_SUBSAMPLE, with_replacement=False, n_pick=args.subsample_n)
    sub = {}
    for mode, delta in (("fine", delta_fine), ("both", delta_both)):
        conc = (delta > 0).astype(float)
        sub[f"acc_{mode}"] = (S @ conc) / S.sum(axis=1) * 100.0
        sub[f"auc_{mode}"] = auc_z_from_weights(margins[mode], S)
    sub["diff_acc"] = sub["acc_both"] - sub["acc_fine"]
    sub["diff_auc"] = sub["auc_both"] - sub["auc_fine"]

    sub_rows = []
    for name, label in (("acc_fine", "strict_pairacc_fine_%"), ("acc_both", "strict_pairacc_both_%"),
                        ("auc_fine", "auc_z_fine"), ("auc_both", "auc_z_both"),
                        ("diff_acc", "diff_pairacc_both_minus_fine_pp"), ("diff_auc", "diff_auc_z_both_minus_fine")):
        sub_rows.append({"statistic": label, **summarize(sub[name])})
    with (run_dir / f"subsample{args.subsample_n}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["statistic", "mean", "std", "p2.5", "p97.5"])
        writer.writeheader()
        writer.writerows(sub_rows)

    p_boot_positive = float((boot["diff_acc"] > 0).mean())
    p_sub_positive = float((sub["diff_acc"] > 0).mean())
    print(f"samples={n} unique_subjects(ASINs)={unique_subjects} "
          f"sigma(fine)={sigma['fine']:.4f} sigma(both)={sigma['both']:.4f}")
    print("\n[Full-pool point estimates]")
    print(f"  strict PairAcc %: fine={acc_pt['fine']:.2f} both={acc_pt['both']:.2f} diff={acc_pt['both']-acc_pt['fine']:+.2f}pp")
    print(f"  AUC_z:            fine={auc_pt['fine']:.2f} both={auc_pt['both']:.2f} diff={auc_pt['both']-auc_pt['fine']:+.2f}")
    print(f"\n[ASIN-clustered bootstrap B={B_BOOTSTRAP}, seed={SEED_BOOTSTRAP}]  (95% CI = 2.5/97.5 pct)")
    for row in rows:
        print(f"  {row['statistic']:<36} point={row['point']:+8.2f}  mean={row['mean']:+8.2f}  "
              f"95% CI=[{row['p2.5']:+.2f}, {row['p97.5']:+.2f}]  std={row['std']:.2f}")
    print(f"  P(diff_pairacc > 0) under bootstrap = {p_boot_positive:.3f}")
    meaningful = "excludes 0" if boot["diff_acc"].min() > 0 or boot["diff_acc"].max() < 0 else "includes 0"
    print(f"  diff_pairacc 95% CI {meaningful} -> "
          f"{'MEANINGFUL' if 'excludes' in meaningful else 'not meaningful at 95%'}")
    print(f"\n[Subject subsample n={args.subsample_n} ASINs, S={B_SUBSAMPLE} draws, seed={SEED_SUBSAMPLE}]")
    for row in sub_rows:
        print(f"  {row['statistic']:<36} mean={row['mean']:+8.2f}  95% CI=[{row['p2.5']:+.2f}, {row['p97.5']:+.2f}]  std={row['std']:.2f}")
    print(f"  P(diff_pairacc > 0) across subsamples = {p_sub_positive:.3f}")
    print(f"\nSaved: {run_dir/'bootstrap_summary.csv'}")
    print(f"Saved: {run_dir/f'subsample{args.subsample_n}_summary.csv'}")


if __name__ == "__main__":
    main()
