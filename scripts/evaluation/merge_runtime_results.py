#!/usr/bin/env python3
"""
merge_runtime_results.py

Consolidates per-method benchmark runs into one summary. Because
bench_runtime.py is invoked once per method (separate processes/envs), each
run overwrites the local summary.csv with its own row; raw per-method results
are preserved in runtime_results_<stamp>.json files. This script:

  1. scans one or more benchmark output directories for runtime_results_*.json
  2. keeps the newest result per (method, cache_policy, timing_mode)
  3. rebuilds a consolidated summary (CSV + Markdown + figure)

Usage:
    python scripts/evaluation/merge_runtime_results.py \
        --src logs/benchmark/runtime logs/benchmark/runtime-batched logs/benchmark/runtime-batched-cached \
        --out logs/benchmark/runtime/merged
"""

import os
import sys
import json
import glob
import argparse
from types import SimpleNamespace
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from bench_runtime import summarize, write_summary_csv, write_summary_md, plot_runtime  # noqa: E402


def load_all_results(src_dirs):
    entries = {}  # (method, policy, mode) -> (stamp, entry)
    for src in src_dirs:
        for path in sorted(glob.glob(os.path.join(src, "runtime_results_*.json"))):
            stamp = os.path.basename(path).replace("runtime_results_", "").replace(".json", "")
            try:
                with open(path) as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[warn] unreadable {path}: {e}")
                continue
            meta = data.get("meta", {})
            policy = meta.get("cache_policy", "cold")
            for method, res in data.get("results", {}).items():
                if not res.get("times") and not res.get("total_seconds"):
                    continue  # failed/empty runs are not reportable
                mode = res.get("mode", "perpair")
                key = (method, policy, mode)
                if key not in entries or stamp > entries[key][0]:
                    entries[key] = (stamp, {
                        "runner": SimpleNamespace(name=method, description=""),
                        "res": res,
                        "meta": meta,
                        "src": src,
                    })
    return [e for _, e in entries.values()]


def main():
    p = argparse.ArgumentParser(description="Consolidate per-method runtime benchmark results")
    p.add_argument("--src", type=str, nargs="+",
                   default=[os.path.join(str(Path(__file__).resolve().parent.parent.parent),
                                         "logs", "benchmark", "runtime")],
                   help="Benchmark output dirs to scan")
    p.add_argument("--out", type=str, default=None, help="Output dir (default: first --src dir)")
    args = p.parse_args()

    out_dir = args.out or args.src[0]
    entries = load_all_results(args.src)
    if not entries:
        raise SystemExit("No reportable runtime_results found.")
    print(f"[merge] {len(entries)} method-result(s) kept:")

    rows = []
    for e in sorted(entries, key=lambda e: (e["res"].get("mode", "perpair"), e["runner"].name)):
        meta = e["meta"]
        project_n = meta.get("project_n") or meta.get("pool_size") or 466
        row = summarize([e], project_n,
                        meta.get("cache_policy", e["res"].get("mode", "perpair") and "cold" ) or "cold",
                        e["res"].get("mode", "perpair"))[0]
        rows.append(row)
        print(f"  - {row['policy']}/{row['mode']}/{row['method']}: "
              f"total_s={row['total_s']} mean_ms={row['mean_ms']} n={row['n_timed']}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows, os.path.join(out_dir, "summary.csv"))
    meta_for_md = {"n_pairs": meta.get("n_pairs", 100), "pool_size": meta.get("pool_size", ""),
                   "seed": meta.get("seed", ""), "max_per_subject": meta.get("max_per_subject", 1),
                   "created": meta.get("created", "")}
    write_summary_md(rows, os.path.join(out_dir, "summary.md"), meta_for_md)
    try:
        plot_runtime(rows, os.path.join(out_dir, "fig_runtime.pdf"), os.path.join(out_dir, "fig_runtime.png"))
    except Exception as e:
        print(f"[warn] plot skipped: {e}")
    print(f"[merge] consolidated summaries -> {out_dir}/summary.{{csv,md}} + fig_runtime.*")


if __name__ == "__main__":
    main()
