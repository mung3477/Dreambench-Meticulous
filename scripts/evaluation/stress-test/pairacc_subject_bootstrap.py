#!/usr/bin/env python3
"""Subject-clustered bootstrap CIs for delta Pairwise Accuracy of the stress sweep.

Replicates the pairwise-accuracy statistic of
scripts/evaluation/utils/calculate_rank_alignment_with_sensitivity.py EXACTLY:
  - per sample, scores on the 3-step ladder (original -> 0.625x -> 0.25x), each
    value rounded to 4 decimals (the utils round(val, 4));
  - valid sample = scores present for >= 2 of the 3 steps;
  - pairs formed among present steps in ladder order; pair is CONCORDANT iff
    s_i > s_j strictly (earlier/stronger rung must score higher); ties count in
    the denominator but never as concordant;
  - PairAcc % = 100 * P_total / total_pairs (pooled over samples).
Point estimates are validated against
outputs/bbox_crop_eval/stress-test-fullpool/analysis/stress_condition_rank_alignment.csv
before any bootstrap.

CI: subject-clustered bootstrap - clusters are ASINs (subjects); resample
clusters with replacement (B=2000, seed 42, multinomial counts), recompute
PairAcc for the condition AND for the original baseline on the SAME resampled
cluster set, and take the 2.5/97.5 percentiles of the difference. Meaningful =
95% CI excludes 0.
"""
from __future__ import annotations
import csv, json, re
import numpy as np
from pathlib import Path

REPO = Path("/home/gpuuser/woosung/Dreambench-Meticulous")
RATING_ROOT = REPO / "rating/stress-test-fullpool/flux-klein"
ANALYSIS = REPO / "outputs/bbox_crop_eval/stress-test-fullpool/analysis"
OURS_TAG = "ours-Qwen3-VL-8B-Instruct"
RUNGS = ["original",
         "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
         "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10"]
CONDS = ["original", "iou-80", "iou-60", "iou-40", "wide-10", "wide-30", "wide-50",
         "drop-1", "drop-3", "drop-5",
         "occl-side-10", "occl-side-30", "occl-side-50",
         "contrast-80", "contrast-60", "contrast-40"]
AXES = [
    ("truncated (IoU)", ["iou-80", "iou-60", "iou-40"]),
    ("too-wide (+%)",   ["wide-10", "wide-30", "wide-50"]),
    ("missing (drop)",  ["drop-1", "drop-3", "drop-5"]),
    ("occlusion (side, SDG)", ["occl-side-10", "occl-side-30", "occl-side-50"]),
    ("contrast (SDG)",  ["contrast-80", "contrast-60", "contrast-40"]),
]
B = 2000
SEED = 42

def asin_of(sample_key: str):
    """sample_key = '<category>_<asin>_variation_N' (categories contain underscores)."""
    head, _, _ = sample_key.rpartition("_variation_")
    cands = [p for p in head.split("_") if p.startswith("B") and len(p) == 10]
    return cands[-1] if cands else None

def load_scores(cond: str, metric_tag: str):
    """{sample_key: {rung_idx: score rounded to 4dp}} for one condition."""
    out = {}
    for ri, rung in enumerate(RUNGS):
        p = RATING_ROOT / rung / f"{metric_tag}_stress-{cond}_bbox-crop_results.json"
        for k, v in json.load(open(p)).items():
            try:
                out.setdefault(k, {})[ri] = round(float(v), 4)
            except (TypeError, ValueError):
                pass
    return out

def pair_stats(scores_by_key):
    """Per-sample (conc, total) over present step-pairs in ladder order."""
    samples = []  # (asin, [(i, j, conc)]) with pair totals folded in
    for key, step_scores in scores_by_key.items():
        present = sorted(step_scores)  # rung indices, ladder order
        if len(present) < 2:
            continue
        pairs = []
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                si, sj = step_scores[present[a]], step_scores[present[b]]
                pairs.append(1 if si > sj else 0)  # tie => not concordant, still counts
        samples.append((asin_of(key), pairs))
    return samples

def pooled_ratio(samples, w=None):
    """Pooled PairAcc over samples (weights = bootstrap multinomial counts)."""
    num = den = 0
    if w is None:
        for _, pairs in samples:
            num += sum(pairs); den += len(pairs)
    else:
        for (asin, pairs), wi in zip(samples, w):
            if wi:
                num += wi * sum(pairs); den += wi * len(pairs)
    return (num / den) if den else float("nan")

def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric_tag", default=OURS_TAG,
                    help="rating/diagnostic tag prefix, e.g. ours-Qwen3-VL-8B-Instruct, clip, dino, viescore")
    ap.add_argument("--rank_csv", default=None,
                    help="aggregated rank-alignment CSV (default: <analysis>/stress_condition_rank_alignment.csv)")
    ap.add_argument("--out_prefix", default="axis_pairacc_ci")
    args = ap.parse_args()
    metric_tag = args.metric_tag
    rank_csv_path = Path(args.rank_csv) if args.rank_csv else ANALYSIS / "stress_condition_rank_alignment.csv"
    rank_csv = {r["condition"]: r for r in csv.DictReader(open(rank_csv_path))}

    # Load + precompute per-sample pair stats per condition
    # (scoped to conditions the rank-alignment aggregation actually covered -
    # e.g. the clip/viescore/dino sweeps only ran the crop-content set + baseline)
    avail = [c for c in CONDS if c in rank_csv]
    missing = [c for c in CONDS if c not in rank_csv]
    if missing:
        print(f"[Note] skipping conditions without rank-alignment rows: {missing}")
    stats, by_asin = {}, {}
    for c in avail:
        s = pair_stats(load_scores(c, metric_tag))
        stats[c] = s
        clusters = {}
        for asin, pairs in s:
            clusters.setdefault(asin, []).append(pairs)
        by_asin[c] = clusters
    cluster_list = sorted({a for c in avail for a in by_asin[c] if a})
    cidx = {a: i for i, a in enumerate(cluster_list)}

    # Validate point estimates against the published CSV
    print("== point-estimate validation vs stress_condition_rank_alignment.csv ==")
    worst = 0.0
    point = {}
    for c in avail:
        mine = 100.0 * pooled_ratio(stats[c])
        pub = float(rank_csv[c]["pairwise_accuracy_pct"])
        point[c] = mine
        worst = max(worst, abs(mine - pub))
        flag = "OK" if abs(mine - pub) < 1e-6 else "MISMATCH"
        print(f"  {c:<14} mine={mine:.10f} published={pub:.10f} {flag}")
    if worst > 1e-6:
        print(f"[Error] replication failed (max abs diff {worst:.3e}) - aborting before bootstrap")
        return 1
    print(f"  max abs diff = {worst:.3e} -> replication exact")

    # Per-cluster pair sums per condition (for the multinomial bootstrap)
    conc_mat = {c: np.zeros(len(cluster_list)) for c in avail}
    tot_mat = {c: np.zeros(len(cluster_list)) for c in avail}
    for c in avail:
        for asin, pairs in by_asin[c].items():
            if asin is None:
                continue
            i = cidx[asin]
            conc_mat[c][i] += sum(sum(p) for p in pairs)
            tot_mat[c][i] += sum(len(p) for p in pairs)

    rng = np.random.default_rng(SEED)
    n_cl = len(cluster_list)
    draws = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B)  # (B, n_cl)

    base = stats["original"]
    rows_ci = {}
    print(f"== subject-clustered bootstrap (clusters=ASINs, B={B}, seed={SEED}, n_clusters={n_cl}) ==")
    for c in avail:
        if c == "original":
            continue
        deltas = np.empty(B)
        bc, bt = conc_mat[c], tot_mat[c]
        oc, ot = conc_mat["original"], tot_mat["original"]
        for b in range(B):
            w = draws[b]
            pc = w @ bc / (w @ bt)
            po = w @ oc / (w @ ot)
            deltas[b] = 100.0 * (pc - po)
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        rows_ci[c] = (100.0 * (pooled_ratio(stats[c]) - pooled_ratio(base)), lo, hi)
        sig = "*" if (lo > 0 or hi < 0) else " "
        print(f"  {c:<14} dPairAcc={rows_ci[c][0]:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]{sig}")

    # Emit the trimmed five-axis tables (PairAcc %, dPairAcc [CI], AUC_z)
    md = [f"# Stress-test per-axis PairAcc tables with subject-clustered CIs (full pool, metric: {metric_tag})", "",
          f"- baseline `original`: PairAcc {float(rank_csv['original']['pairwise_accuracy_pct']):.2f}%, AUC_z {float(rank_csv['original']['auc_z']):.2f}",
          f"- ΔPairAcc = PairAcc(cond) − PairAcc(original); 95% CI from subject-clustered bootstrap (clusters = ASINs, B={B}, seed {SEED}, percentile).",
          "- `*` = 95% CI excludes 0 (meaningful at the 5% level). AUC_z point estimates from the rank-alignment run (no CI requested).",
          ""]
    out_csv = [["axis", "cond", "pairacc_pct", "delta_pairacc_pct", "ci_lo", "ci_hi", "significant_5pct", "auc_z"]]
    for axis, conds in AXES:
        md += [f"## Axis: {axis}", "",
               "| level | PairAcc % | ΔPairAcc [95% CI] | AUC_z |", "|---|---|---|---|"]
        b = rank_csv["original"]
        md.append(f"| **baseline (original)** | {float(b['pairwise_accuracy_pct']):.2f} | – (ref) | {float(b['auc_z']):.2f} |")
        out_csv.append([axis, "original (baseline)", b["pairwise_accuracy_pct"], "", "", "", "", b["auc_z"]])
        for c in conds:
            if c not in rank_csv:
                continue
            r = rank_csv[c]
            d, lo, hi = rows_ci[c]
            sig = "*" if (lo > 0 or hi < 0) else ""
            md.append(f"| {c} | {float(r['pairwise_accuracy_pct']):.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}]{sig} | {float(r['auc_z']):.2f} |")
            out_csv.append([axis, c, r["pairwise_accuracy_pct"], f"{d:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                            "yes" if sig else "no", r["auc_z"]])
        md += [""]

    out_md = ANALYSIS / f"{args.out_prefix}.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(ANALYSIS / f"{args.out_prefix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerows(out_csv)
    print(f"[Boot] wrote {out_md} + {ANALYSIS / (args.out_prefix + '.csv')}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
