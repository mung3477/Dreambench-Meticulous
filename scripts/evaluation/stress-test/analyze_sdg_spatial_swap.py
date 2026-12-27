#!/usr/bin/env python3
"""Summarize paired original-vs-swapped SDG Ours ratings for both rubric modes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

METRIC = "ours-Qwen3-VL-8B-Instruct"


def read_scores(path: Path) -> dict[str, tuple[str, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[str, tuple[str, float]] = {}
    for item in data.get("pair_details", []):
        key = item.get("sample_key", "")
        marker = "__original" if key.endswith("__original") else "__swapped" if key.endswith("__swapped") else None
        if marker is None:
            continue
        comparison = key[:-len(marker)]
        score = item.get("aggregated_scores", {}).get("ours")
        if score is None:
            continue
        rows[f"{comparison}{marker}"] = (comparison, float(score))
    return rows


def summarize(run_dir: Path) -> dict[str, Any]:
    summaries = {}
    for mode in ("fine", "both"):
        path = run_dir / f"eval-{mode}" / f"evaluation_results_{METRIC}.json"
        scores = read_scores(path)
        comparison_keys = sorted({key.rsplit("__", 1)[0] for key in scores})
        details = []
        wins = ties = losses = 0
        for key in comparison_keys:
            original = scores.get(f"{key}__original")
            swapped = scores.get(f"{key}__swapped")
            if original is None or swapped is None:
                continue
            original_score, swapped_score = original[1], swapped[1]
            if original_score > swapped_score:
                wins += 1
                outcome = "original_higher"
            elif original_score < swapped_score:
                losses += 1
                outcome = "swapped_higher"
            else:
                ties += 1
                outcome = "tie"
            details.append({
                "comparison_key": key,
                "original_ours": original_score,
                "swapped_ours": swapped_score,
                "original_minus_swapped": original_score - swapped_score,
                "outcome": outcome,
            })
        n = len(details)
        # Strict pairwise accuracy (calculate_rank_alignment_with_sensitivity.py's
        # strict_concordance): ties remain in the denominator but earn no credit.
        accuracy = wins / n if n else float("nan")
        summaries[mode] = {"pairs": n, "wins": wins, "ties": ties, "losses": losses,
                           "pairwise_accuracy": accuracy, "details": details}
        with (run_dir / f"pairwise-{mode}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["comparison_key", "original_ours", "swapped_ours", "original_minus_swapped", "outcome"])
            writer.writeheader()
            writer.writerows(details)
    (run_dir / "pairwise_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(args.run_dir)
    print("mode,pairs,original_higher,ties,swapped_higher,pairwise_accuracy")
    for mode in ("fine", "both"):
        item = summary[mode]
        print(f"{mode},{item['pairs']},{item['wins']},{item['ties']},{item['losses']},{item['pairwise_accuracy']:.4f}")


if __name__ == "__main__":
    main()
