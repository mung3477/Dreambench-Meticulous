#!/usr/bin/env python3
"""backfill_table1_rows.py

Merges missing Table 1 rows from sibling benchmark artifacts into the canonical
Table 1 row set.

Two rows of the full sweep could not be measured in the sweep process itself:

* **metmag** aborted mid-run with a vLLM `EngineCore` fatal error after its load
  phase had already been timed. Table 1 MetMag *is* the deployed pipeline, so
  the row can be sourced from a Table 2 M2 run of the identical policy (batched
  detection, in-run reference-detection reuse, chunked crop judging) over the
  same 643-pair manifest at the same seed. This only substitutes values, never
  the already-measured Table 1 `load_s`.
* **keypoint** needs the `omniglue` weights, which only `.venv-AKI` provides, so
  a separate process measures it and its row is merged in.

Both merges keep the original Table 1 row set and stamp a fresh, self-describing
artifact; the result records where each patched value came from.

Usage:
    python scripts/evaluation/backfill_table1_rows.py \
        --table1 logs/benchmark/runtime-full/table1_runtime_20261106_233340.json \
        --table2 logs/benchmark/runtime-full/table2_ablation_20261107_233527.json
    python scripts/evaluation/backfill_table1_rows.py \
        --table1 ... --table2 ... --keypoint logs/benchmark/runtime-full/table1_runtime_<stamp>.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_runtime_full import stamp  # noqa: E402


def _load(path):
    with open(path) as f:
        return json.load(f)


def _projected_h(load_s, total_s):
    return round(((load_s or 0) + (total_s or 0)) / 3600, 3)


def merge_metmag(t1, t2, t2_path):
    """Patch the Table 1 metmag row from the Table 2 M2 row.

    Table 1's own `load_s` is kept: it was measured, and M2's separate load
    timing is a different process run."""
    row = next((r for r in t1["rows"] if r["method"] == "metmag"), None)
    if row is None:
        sys.exit("no metmag row in the Table 1 row set")
    m2 = next((r for r in t2["rows"] if r["variant"] == "M2"), None)
    if m2 is None:
        sys.exit(f"no M2 row in {t2_path}")
    if not m2.get("total_s"):
        sys.exit(f"the M2 row in {t2_path} has no total_s; nothing to merge")

    entry = t1["results"]["metmag"]
    src = t2["results"]["M2"]
    entry["total_s"] = m2["total_s"]
    # A completed M2 pass over the whole manifest scored every pair; Table 1's
    # `n` is the scored-pair count, and the sweep run aborted before scoring.
    entry["scores_note"] = "scores not carried over from the Table 2 source row"
    # `phases` lives in the results entry (`results.M2.phases`), not in the
    # summary row — the summary row is a flat {variant, total_s, ...} dict.
    entry["phases"] = src.get("phases", {})
    entry["gpu"] = src.get("gpu", {})
    entry["load_gpu"] = entry.get("load_gpu") or {}
    entry["errors"] = []  # the source row completed cleanly

    row["total_s"] = m2["total_s"]
    row["n"] = t1["meta"]["n_pairs"]
    row["mean_s_per_pair"] = round(m2["total_s"] / t1["meta"]["n_pairs"], 4)
    row["peak_gpu_mib"] = max(
        v for v in (row.get("peak_gpu_mib"), m2.get("peak_gpu_mib")) if v)
    row["projected_total_h"] = _projected_h(row["load_s"], row["total_s"])
    row["errors"] = 0
    entry["provenance"] = {
        "row": "metmag",
        "source": os.path.basename(t2_path),
        "source_row": "variant=M2",
        "source_fields": ["total_s", "n", "mean_s_per_pair", "peak_gpu_mib",
                          "projected_total_h", "phases", "gpu"],
        "kept_from_table1": ["load_s"],
        "note": ("Table 1 MetMag is the deployed pipeline = Table 2 M2 policy; "
                 "the values are the same measurement, not a rerun."),
    }
    return row


def merge_keypoint(t1, kp, kp_path):
    """Merge the keypoint row measured by a separate `.venv-AKI` process."""
    kp_entry = kp["results"].get("keypoint") or kp["results"].get("keypoint_method")
    if kp_entry is None:
        sys.exit(f"no keypoint result in {kp_path}")
    if not kp_entry.get("total_s"):
        errs = kp_entry.get("errors") or []
        sys.exit(f"the keypoint run in {kp_path} has no total_s "
                 f"({'; '.join(errs) or 'no error recorded'})")

    # `gpu` / `load_gpu` carry the peak as `peak_mib` inside the phase stats,
    # exactly as `summary_rows_table1` reads it; the top-level `peak_gpu_mib`
    # is unset for a method that was measured as a single pass.
    peak = kp_entry.get("peak_gpu_mib")
    if not peak:
        cands = [d.get("peak_mib") for d in (kp_entry.get("load_gpu"),
                                             kp_entry.get("gpu"))
                 if isinstance(d, dict) and d.get("peak_mib")]
        peak = max(cands) if cands else None

    entry = t1["results"]["keypoint"] = dict(kp_entry)
    entry["provenance"] = {
        "row": "keypoint",
        "source": os.path.basename(kp_path),
        "note": ("measured under .venv-AKI (omniglue weights), same manifest "
                 "and seed as the sweep"),
    }
    row = next((r for r in t1["rows"] if r["method"] == "keypoint"), None)
    if row is None:
        row = {"method": "keypoint"}
        t1["rows"].append(row)
    row["load_s"] = kp_entry.get("load_s")
    row["total_s"] = kp_entry.get("total_s")
    row["n"] = kp_entry.get("n") or t1["meta"]["n_pairs"]
    row["mean_s_per_pair"] = round(kp_entry["total_s"] / row["n"], 4)
    row["peak_gpu_mib"] = peak
    row["projected_total_h"] = _projected_h(row["load_s"], row["total_s"])
    row["errors"] = len(kp_entry.get("errors") or [])
    t1["rows"].sort(key=lambda r: r["method"])
    return row


def write_out(t1, out_dir, provenance_lines):
    st = stamp()
    keys = ["method", "load_s", "total_s", "n", "mean_s_per_pair", "peak_gpu_mib",
            "projected_total_h", "errors"]
    csv_path = os.path.join(out_dir, f"table1_runtime_{st}.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in t1["rows"]:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    md_path = os.path.join(out_dir, f"table1_runtime_{st}.md")
    with open(md_path, "w") as f:
        f.write("# Table 1 — Runtime comparison (full pair pool)\n\n")
        m = t1["meta"]
        f.write(f"- Pairs: {m['n_pairs']} | pool: {m.get('pool_size', '')} | "
                f"seed: {m['seed']} | manifest {m['tag']}\n")
        f.write(f"- samples_dir: `{m['samples_dir']}`\n")
        f.write("- `total_s` = wall clock of one contiguous whole-manifest pass at "
                "production batching (model load excluded); "
                "`load_s` is timed separately and is excluded from both.\n")
        f.write("- `peak_gpu_mib` = max `nvidia-smi` memory.used observed while "
                "polling (0.2 s), including the load phase for that method.\n")
        f.write("- MetMag is the deployed bbox-crop pipeline: batched vLLM detection, "
                "in-run reference-detection reuse, chunked Ours-VLM crop judging.\n\n")
        f.write("| method | load (s) | total (s) | n | mean (s/pair) | "
                "peak GPU (MiB) | projected total (h) | errors |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in t1["rows"]:
            f.write(f"| {r['method']} | {r['load_s']} | {r['total_s']} | {r['n']} | "
                    f"{r['mean_s_per_pair']} | {r['peak_gpu_mib']} | "
                    f"{r['projected_total_h']} | {r['errors']} |\n")
        if provenance_lines:
            f.write("\n### Row provenance\n\n")
            f.write("\n".join(f"- {ln}" for ln in provenance_lines) + "\n")

    json_path = os.path.join(out_dir, f"table1_runtime_{st}.json")
    with open(json_path, "w") as f:
        json.dump(t1, f, indent=2)
    return st, csv_path, md_path, json_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table1", required=True,
                    help="canonical Table 1 artifact to start from")
    ap.add_argument("--table2", default="",
                    help="Table 2 ablation artifact (metmag source)")
    ap.add_argument("--keypoint", default="",
                    help="keypoint Table 1 artifact to merge")
    ap.add_argument("--out_dir", default="logs/benchmark/runtime-full")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    t1 = _load(args.table1)
    t1["meta"]["merged_from"] = os.path.basename(args.table1)
    lines = []

    if args.table2:
        row = merge_metmag(t1, _load(args.table2), args.table2)
        lines.append(
            f"`metmag` total/n/mean/peak sourced from the Table 2 M2 row of "
            f"`{os.path.basename(args.table2)}` (same 643-pair manifest, seed "
            f"{t1['meta']['seed']}, deployed pipeline policy); the Table 1 "
            f"`load_s`={row['load_s']} was kept as measured.")
    if args.keypoint:
        merge_keypoint(t1, _load(args.keypoint), args.keypoint)
        lines.append(
            f"`keypoint` merged from `{os.path.basename(args.keypoint)}`, "
            f"measured under `.venv-AKI` on the same manifest/seed.")

    st, csv_path, md_path, json_path = write_out(t1, out_dir, lines)
    print(f"[merged] wrote {st}")
    print(f"          {csv_path}")
    print(f"          {md_path}")
    print(f"          {json_path}")
    for r in t1["rows"]:
        print(f"          {r['method']:14} load_s={r['load_s']!s:8} "
              f"total_s={r['total_s']!s:10} n={r['n']!s:4} "
              f"mean={r['mean_s_per_pair']!s:8} peak={r['peak_gpu_mib']!s:9} "
              f"errors={r['errors']}")


if __name__ == "__main__":
    main()
