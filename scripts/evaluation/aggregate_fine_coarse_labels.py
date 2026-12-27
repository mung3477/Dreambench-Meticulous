#!/usr/bin/env python3
"""
aggregate_fine_coarse_labels.py

Joins the LLM granularity labels (classify_llm_fine_coarse.py output) back onto
every rubric item of the Amazon product rubrics (assets/rubrics/amzn/raw_meta_*)
and produces:

  labeled_rubrics/<category>/<asin>.json
      the original rubric list with granularity attached:
      [{"title": ..., "granularity": "fine"|"coarse"}, ...] (original order)
  summary_fine_coarse.md
      overall + per-category counts and the coarse/fine ratio, plus any
      missing/errored labels

Usage:
  .venv-llm-errors/bin/python3 scripts/evaluation/aggregate_fine_coarse_labels.py [--run-dir DIR]
"""

import argparse
import collections
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = REPO_ROOT / "outputs" / "fine-coarse-llm-classification" / "2026-11-09" / "run1"
DEFAULT_RUBRICS_DIR = REPO_ROOT / "assets" / "rubrics" / "amzn"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--rubrics-dir", type=Path, default=DEFAULT_RUBRICS_DIR)
    args = ap.parse_args()

    tasks = {json.loads(l)["id"]: json.loads(l)
             for l in open(args.run_dir / "tasks.jsonl") if l.strip()}
    index_rows = [json.loads(l) for l in open(args.run_dir / "index.jsonl") if l.strip()]

    label_by_id = {}
    for l in open(args.run_dir / "results_fine_coarse.jsonl"):
        if l.strip():
            row = json.loads(l)
            label_by_id[row["id"]] = row.get("label")  # latest row wins

    labeled = {tid: label for tid, label in label_by_id.items() if label in ("fine", "coarse")}
    missing_ids = [tid for tid in tasks if tid not in labeled]
    print(f"unique titles: {len(tasks)}  labeled: {len(labeled)}  missing/error: {len(missing_ids)}")

    # ---- per-product labeled rubrics (original order) ----
    out_rubrics = args.run_dir / "labeled_rubrics"
    n_files = 0
    by_key = collections.defaultdict(list)
    for r in index_rows:
        by_key[(r["category"], r["asin"])].append(r)
    for (category, asin), rows in sorted(by_key.items()):
        src = args.rubrics_dir / category / f"{asin}.json"
        rubric = json.load(open(src, encoding="utf-8"))
        # map via id per row to be robust to duplicate titles within a file
        out = []
        id_by_idx = {r["title_idx"]: r["id"] for r in rows}
        for idx, e in enumerate(rubric):
            title = (e or {}).get("title", "")
            tid = id_by_idx.get(idx)
            gran = labeled.get(tid, "unlabeled")
            out.append({"title": title, "granularity": gran})
        dst = out_rubrics / category / f"{asin}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=4, ensure_ascii=False)
        n_files += 1
    print(f"wrote {n_files} labeled rubric files -> {out_rubrics}")

    # ---- summary ----
    overall = collections.Counter(labeled.values())
    per_cat = collections.defaultdict(collections.Counter)
    for r in index_rows:
        lab = labeled.get(r["id"])
        if lab:
            per_cat[r["category"]][lab] += 1

    lines = [
        "# Fine vs Coarse rubric-title classification (GLM-5.3-Flash)",
        "",
        "Granularity labels per prompt definitions: `coarse` = high-level "
        "functional/semantic zone enclosing multiple components; `fine` = distinct "
        "local component/detail.",
        "",
        f"- unique titles: {len(tasks)}",
        f"- labeled ok: {len(labeled)} ({overall['coarse']} coarse / {overall['fine']} fine)",
        f"- overall share: coarse {overall['coarse']/max(len(labeled),1):.1%}, "
        f"fine {overall['fine']/max(len(labeled),1):.1%}",
        f"- missing/errored: {len(missing_ids)}",
        "",
        "## Per category",
        "",
        "| category | titles | coarse | fine | % coarse |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat in sorted(per_cat, key=lambda c: -sum(per_cat[c].values())):
        c = per_cat[cat]
        n = c["coarse"] + c["fine"]
        lines.append(f"| {cat} | {n} | {c['coarse']} | {c['fine']} | "
                     f"{c['coarse']/max(n,1):.1%} |")

    if missing_ids:
        lines += ["", "## Missing/errored ids", ""]
        for tid in missing_ids[:50]:
            lines.append(f"- {tid} {tasks[tid]['title']}")
        if len(missing_ids) > 50:
            lines.append(f"- ... {len(missing_ids) - 50} more")

    md = args.run_dir / "summary_fine_coarse.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
