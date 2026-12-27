#!/usr/bin/env python3
"""Add the `boxes_dedupped` column to the ios-dup rank-alignment table.

Reads the aggregated rank-alignment CSV produced by
    run_condition_rank_alignment.py --conditions original ios-dup-rm-small ios-dup-rm-large ...
and inserts one column, `boxes_dedupped`, right after `condition`:
    original          -> 0    (unperturbed reference box lists)
    ios-dup-rm-<pol>  -> the number of reference boxes removed by that policy,
                         taken from errorwise_bbox/overlapping/ios_dup_stats.json
                         (policies.<pol>.boxes_removed).

Any condition the stats file cannot account for is a hard error, so the table
can never silently mix accounted and unaccounted rows. All other columns and
row values are preserved byte-for-byte.

usage:
    python ios_dup_enrich_table.py \
        [--alignment_csv outputs/bbox_crop_eval/stress-test/analysis/ios_dup_rank_alignment.csv] \
        [--stats_json   scripts/evaluation/stress-test/errorwise_bbox/overlapping/ios_dup_stats.json]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CSV = REPO / "outputs/bbox_crop_eval/stress-test/analysis/ios_dup_rank_alignment.csv"
DEFAULT_STATS = REPO / "scripts/evaluation/stress-test/errorwise_bbox/overlapping/ios_dup_stats.json"
PREFIX = "ios-dup-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alignment_csv", type=str, default=str(DEFAULT_CSV))
    ap.add_argument("--stats_json", type=str, default=str(DEFAULT_STATS))
    args = ap.parse_args()

    csv_path = Path(args.alignment_csv)
    stats_path = Path(args.stats_json)
    if not csv_path.exists():
        print(f"[Error] alignment CSV not found: {csv_path}")
        return 1
    if not stats_path.exists():
        print(f"[Error] stats JSON not found: {stats_path} (run build_ios_dup_stress.py first)")
        return 1

    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    policies = stats.get("policies", {})

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"[Error] no rows in {csv_path}")
        return 1
    fieldnames = list(rows[0].keys())
    if "boxes_dedupped" in fieldnames:
        print(f"[Error] {csv_path.name} already has a boxes_dedupped column")
        return 1

    counts = {}
    for row in rows:
        cond = row["condition"]
        if cond == "original":
            counts[cond] = 0
        elif cond.startswith(PREFIX):
            policy = cond[len(PREFIX):]
            entry = policies.get(policy, {}).get("boxes_removed")
            if entry is None:
                print(f"[Error] condition '{cond}' has no policies.{policy}.boxes_removed entry "
                      f"in {stats_path.name}; refusing to guess")
                return 1
            counts[cond] = int(entry)
        else:
            print(f"[Error] unaccounted condition '{cond}' (not 'original' nor '{PREFIX}*'); "
                  f"refusing to guess")
            return 1

    new_fields = [fieldnames[0], "boxes_dedupped"] + fieldnames[1:]
    total_boxes = stats.get("pool", {}).get("total_ref_boxes")
    if total_boxes is not None:
        # full-pool stats carry the pool size: expose it plus the per-row ratio
        insert_at = new_fields.index("boxes_dedupped") + 1
        new_fields[insert_at:insert_at] = ["dedup_ratio_pct", "total_ref_boxes"]
    out_rows = []
    for row in rows:
        new_row = {}
        for f in fieldnames:
            new_row[f] = row[f]
            if f == "condition":
                new_row["boxes_dedupped"] = counts[row["condition"]]
                if total_boxes is not None:
                    new_row["dedup_ratio_pct"] = round(100.0 * counts[row["condition"]] / int(total_boxes), 2)
                    new_row["total_ref_boxes"] = int(total_boxes)
        out_rows.append(new_row)

    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_fields)
        w.writeheader()
        w.writerows(out_rows)
    tmp.replace(csv_path)

    print(f"[OK] added boxes_dedupped -> {csv_path}")
    hdr = f"{'condition':<16} {'boxes_dedupped':>14} {'PairAcc%':>9} {'Tie%':>7} {'AUC_z':>8}"
    print(hdr)
    for r in out_rows:
        print(f"{r['condition']:<16} {int(r['boxes_dedupped']):>14} "
              f"{float(r['pairwise_accuracy_pct']):>9.2f} {float(r['tie_rate_pct']):>7.2f} "
              f"{float(r['auc_z']):>8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
