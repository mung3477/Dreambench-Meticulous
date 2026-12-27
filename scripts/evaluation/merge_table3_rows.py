#!/usr/bin/env python3
"""merge_table3_rows.py

Merges a partial Table 3 artifact (a rerun that measured one variant of one
composition, e.g. `--variant M1 --reuse_comps 70:100:45`) into the canonical
Table 3 row set, so a rerun repairs the table instead of sitting beside it.

The merge is cell-by-cell and provenance-tracked: for each (composition,
variant) pair, a cell is taken from the rerun only when the rerun measured it,
and every such cell records the artifact it came from plus the engine setting
that artifact declares. Nothing is recomputed and no measured value is
overwritten by an unmeasured one.

Usage:
    python scripts/evaluation/merge_table3_rows.py \
        --base logs/benchmark/runtime-full/table3_reference_reuse_20261107_153642.json \
        --rerun <rerun-table3-artifact>.json \
        --out_dir logs/benchmark/runtime-full
"""

import argparse
import copy
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_runtime_full import stamp  # noqa: E402

CELL_SUFFIXES = ("total_s", "ref_s", "gen_s", "judge_s", "swap_s",
                 "ref_reqs", "gen_reqs", "judge_reqs", "distinct_refs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="canonical Table 3 artifact to repair")
    ap.add_argument("--rerun", required=True,
                    help="partial Table 3 artifact (one composition/variant)")
    ap.add_argument("--out_dir", default="logs/benchmark/runtime-full")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    with open(args.base) as f:
        base = json.load(f)
    with open(args.rerun) as f:
        rerun = json.load(f)

    rerun_name = os.path.basename(args.rerun)
    rows = copy.deepcopy(base["rows"])

    # Index the rerun by (unique_refs, variant); a run measures one variant per
    # composition, so at most one entry per key is expected.
    rr = {}
    for r in rerun["rows"]:
        for variant in ("M1", "M2"):
            key = (r["unique_refs"], variant)
            val = r.get(f"{variant}_total_s")
            if val not in (None, ""):
                rr[key] = r

    merged = []
    for row in rows:
        for variant in ("M1", "M2"):
            src = rr.get((row["unique_refs"], variant))
            if src is None:
                continue
            changed = []
            for suffix in CELL_SUFFIXES:
                col = f"{variant}_{suffix}"
                new = src.get(col)
                if new in (None, ""):
                    continue
                old = row.get(col)
                # A cell is replaced only when the base has no measurement for
                # it. `swap_s` needs one more rule: a swap that never ran
                # because the run failed is recorded as 0.0, so a base 0.0 is a
                # placeholder, not a measurement — the rerun's real value wins.
                placeholder = (suffix == "swap_s" and old == 0.0)
                if old in (None, "") or placeholder:
                    row[col] = new
                    changed.append(suffix)
            # Engine setting declared by the rerun, so the row states which
            # prefix-caching regime produced these numbers.
            pc = src.get(f"{variant}_prefix_caching")
            if pc:
                row[f"{variant}_prefix_caching"] = pc
            if changed:
                merged.append({"unique_refs": row["unique_refs"],
                               "variant": variant, "cells": changed,
                               "engine": pc or "default", "source": rerun_name})
    if not merged:
        sys.exit(f"nothing in {rerun_name} repairs {os.path.basename(args.base)}; "
                 "check the composition seeds match (the rerun must reuse the "
                 "same `manifest_reuse-<refs>-<pairs>.json`).")

    # Recompute `speedup` only where both variants are now measured.
    for row in rows:
        m1, m2 = row.get("M1_total_s"), row.get("M2_total_s")
        if isinstance(m1, float) and isinstance(m2, float):
            row["speedup"] = round(m1 / m2, 2) if m2 else ""
        else:
            row["speedup"] = ""

    st = stamp()
    keys = list(base["rows"][0].keys())
    csv_p = os.path.join(out_dir, f"table3_reference_reuse_{st}.csv")
    with open(csv_p, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

    md_p = os.path.join(out_dir, f"table3_reference_reuse_{st}.md")
    with open(md_p, "w") as f:
        f.write("# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)\n\n")
        f.write(f"- Base artifact: `{os.path.basename(args.base)}`; "
                f"rerun merged: `{rerun_name}`.\n")
        f.write("- Every row: 100 (reference, generated) pairs; only the number\n"
                "of distinct reference images changes. `rubric_items` is the\n"
                "average rubric-item count per pair, held fixed across rows.\n\n")
        for variant, label in (("M1", "M1 — no reference reuse"),
                               ("M2", "M2 — in-run reference reuse")):
            f.write(f"#### {label}\n\n")
            f.write("| unique refs | pairs | total (s) | ref det (s) | ref det req | "
                    "engine | merged |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in rows:
                m = next((x for x in merged if x["unique_refs"] == r["unique_refs"]
                          and x["variant"] == variant), None)
                f.write(f"| {r['unique_refs']} | {r['pairs']} | "
                        f"{r.get(f'{variant}_total_s', '')} | "
                        f"{r.get(f'{variant}_ref_s', '')} | "
                        f"{r.get(f'{variant}_ref_reqs', '')} | "
                        f"{r.get(f'{variant}_prefix_caching', 'default')} | "
                        f"{'from ' + m['source'] if m else 'base'} |\n")
            f.write("\n")
        f.write("### Speedup (M1 total / M2 total)\n\n")
        f.write("| unique refs | M1 total (s) | M2 total (s) | speedup |\n")
        f.write("|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['unique_refs']} | {r.get('M1_total_s', '')} | "
                    f"{r.get('M2_total_s', '')} | {r.get('speedup', '')} |\n")

    js_p = os.path.join(out_dir, f"table3_reference_reuse_{st}.json")
    payload = dict(base)
    payload["rows"] = rows
    payload["merged"] = {"base": os.path.basename(args.base), "rerun": rerun_name,
                         "cells": merged}
    with open(js_p, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[merged] {os.path.basename(args.base)} + {rerun_name} -> {st}")
    for m in merged:
        print(f"          {m['unique_refs']} refs, {m['variant']}: "
              f"{', '.join(m['cells'])} (engine={m['engine']})")
    print(f"          {csv_p}")
    print(f"          {md_p}")
    print(f"          {js_p}")


if __name__ == "__main__":
    main()
