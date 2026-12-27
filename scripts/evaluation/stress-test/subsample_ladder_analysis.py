#!/usr/bin/env python3
"""Subsample ladder analysis for the full-pool post-verifier run.

Re-aggregates saved verifier score maps on draws of N entries (default 100):
 - one fixed-seed draw, reported in full;
 - repeated draws for the sampling distribution of the raw-vs-adjusted deltas;
 - per-category deltas to expose subject-composition effects.
No model calls and no writes outside --out-dir.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("runner", HERE / "post_verifier_fullpool_ladders.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CONDITIONS = tuple(f"occl-side-{p}" for p in runner.OCCLUSIONS)
RUNGS = tuple(runner.RUNG_DIRS)


def load_inputs(score_maps_path: Path, manifest_path: Path):
    score_maps = json.loads(score_maps_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    for metric in ("raw", "adjusted"):
        assert metric in score_maps, f"missing '{metric}' in {score_maps_path}"
        for condition in CONDITIONS:
            for rung in RUNGS:
                assert rung in score_maps[metric][condition], f"missing {metric}/{condition}/{rung}"
    keys = set(score_maps["raw"][CONDITIONS[0]]["original"])
    assert keys == set(manifest), "score maps and manifest cover different entries"
    assert all(set(score_maps[m][c][r]) == keys for m in score_maps for c in CONDITIONS for r in RUNGS)
    return score_maps, manifest, sorted(keys)


def metrics_for(score_maps: dict, metric: str, condition: str, chosen: list[str]) -> dict:
    rung_scores = {rung: {k: score_maps[metric][condition][rung][k] for k in chosen} for rung in RUNGS}
    return runner.ladder_metrics(rung_scores)


def draw_stats(score_maps: dict, all_keys: list[str], seeds: list[int], n: int) -> list[dict]:
    rows = []
    for seed in seeds:
        chosen = sorted(random.Random(seed).sample(all_keys, n))
        row = {"seed": seed, "n": n}
        for condition in CONDITIONS:
            raw = metrics_for(score_maps, "raw", condition, chosen)
            adj = metrics_for(score_maps, "adjusted", condition, chosen)
            row[condition] = {
                "raw_pairacc": raw["pairwise_accuracy_pct"],
                "adj_pairacc": adj["pairwise_accuracy_pct"],
                "delta_pairacc_pp": adj["pairwise_accuracy_pct"] - raw["pairwise_accuracy_pct"],
                "raw_tie": raw["tie_rate_pct"],
                "adj_tie": adj["tie_rate_pct"],
                "delta_tie_pp": adj["tie_rate_pct"] - raw["tie_rate_pct"],
                "raw_auc_z": raw["auc_z"],
                "adj_auc_z": adj["auc_z"],
                "delta_auc_z": adj["auc_z"] - raw["auc_z"],
            }
        rows.append(row)
    return rows


def category_deltas(score_maps: dict, manifest: dict, min_entries: int) -> list[dict]:
    by_category = defaultdict(list)
    for key, meta in manifest.items():
        by_category[meta["category"]].append(key)
    rows = []
    for category in sorted(by_category):
        keys = sorted(by_category[category])
        if len(keys) < min_entries:
            continue
        row = {"category": category, "entries": len(keys)}
        for condition in CONDITIONS:
            raw = metrics_for(score_maps, "raw", condition, keys)
            adj = metrics_for(score_maps, "adjusted", condition, keys)
            row[condition] = {
                "delta_pairacc_pp": adj["pairwise_accuracy_pct"] - raw["pairwise_accuracy_pct"],
                "delta_auc_z": adj["auc_z"] - raw["auc_z"],
            }
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, required=True,
                        help="full-pool verifier output dir containing verifier_score_maps.json")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261115, help="fixed reported draw")
    parser.add_argument("--extra-draws", type=int, default=20)
    parser.add_argument("--min-category-entries", type=int, default=5)
    args = parser.parse_args()

    out_dir = args.experiment_dir / f"subsample-{args.n}-analysis"
    out_dir.mkdir(parents=True, exist_ok=False)
    score_maps, manifest, all_keys = load_inputs(
        args.experiment_dir / "verifier_score_maps.json",
        args.experiment_dir / "include_manifest.json",
    )

    seeds = [args.seed] + [args.seed + 1 + i for i in range(args.extra_draws)]
    rows = draw_stats(score_maps, all_keys, seeds, args.n)
    fixed = rows[0]
    repeats = rows[1:]

    distribution = {}
    for condition in CONDITIONS:
        deltas = [r[condition]["delta_pairacc_pp"] for r in repeats]
        auc_deltas = [r[condition]["delta_auc_z"] for r in repeats]
        deltas_sorted = sorted(deltas)
        distribution[condition] = {
            "draws": len(repeats),
            "positive_delta_draws": sum(d > 0 for d in deltas),
            "delta_pairacc_min": min(deltas),
            "delta_pairacc_median": deltas_sorted[len(deltas_sorted) // 2],
            "delta_pairacc_max": max(deltas),
            "delta_auc_z_min": min(auc_deltas),
            "delta_auc_z_median": sorted(auc_deltas)[len(auc_deltas) // 2],
            "delta_auc_z_max": max(auc_deltas),
        }
        best = max(repeats, key=lambda r: r[condition]["delta_pairacc_pp"])
        distribution[condition]["best_seed"] = best["seed"]
        distribution[condition]["best_delta_pairacc_pp"] = best[condition]["delta_pairacc_pp"]

    categories = category_deltas(score_maps, manifest, args.min_category_entries)

    summary = {
        "n_entries_total": len(all_keys),
        "subsample_n": args.n,
        "fixed_seed": args.seed,
        "extra_draws": args.extra_draws,
        "comparisons_per_condition": args.n * 3,
        "fixed_draw": fixed,
        "draw_distribution": distribution,
        "category_deltas": categories,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "draws.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        f"# {args.n}-entry subsample ladder analysis", "",
        f"Source: {args.experiment_dir} ({len(all_keys)} entries). Each draw uses {args.n} entries "
        f"({args.n * 3} ladder comparisons per condition); full-555 uses 1,665, so single draws are noisy.", "",
        f"## Fixed draw (seed {args.seed})", "",
        "| Occlusion | Raw PairAcc | Verifier PairAcc | Δ pp | Raw tie | Verifier tie | Δ pp | Raw AUC-z | Verifier AUC-z | Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        c = fixed[condition]
        lines.append(
            f"| {condition} | {c['raw_pairacc']:.2f}% | {c['adj_pairacc']:.2f}% | {c['delta_pairacc_pp']:+.2f} "
            f"| {c['raw_tie']:.2f}% | {c['adj_tie']:.2f}% | {c['delta_tie_pp']:+.2f} "
            f"| {c['raw_auc_z']:.4f} | {c['adj_auc_z']:.4f} | {c['delta_auc_z']:+.4f} |"
        )
    lines += ["", f"## Sampling distribution over {args.extra_draws} extra draws", "",
              "| Occlusion | Draws with ΔPairAcc > 0 | ΔPairAcc min / median / max (pp) | ΔAUC-z min / median / max |", "|---|---:|---|---|"]
    for condition in CONDITIONS:
        d = distribution[condition]
        lines.append(
            f"| {condition} | {d['positive_delta_draws']} / {d['draws']} "
            f"| {d['delta_pairacc_min']:+.2f} / {d['delta_pairacc_median']:+.2f} / {d['delta_pairacc_max']:+.2f} "
            f"| {d['delta_auc_z_min']:+.3f} / {d['delta_auc_z_median']:+.3f} / {d['delta_auc_z_max']:+.3f} |"
        )
    lines += ["", f"## Per-category deltas (categories with ≥ {args.min_category_entries} entries)", "",
              "| Category | Entries | ΔPairAcc 10% | ΔPairAcc 20% | ΔPairAcc 30% |", "|---|---:|---:|---:|---:|"]
    for row in categories:
        lines.append(
            f"| {row['category']} | {row['entries']} "
            f"| {row['occl-side-10']['delta_pairacc_pp']:+.2f} | {row['occl-side-20']['delta_pairacc_pp']:+.2f} "
            f"| {row['occl-side-30']['delta_pairacc_pp']:+.2f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_dir}/summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
