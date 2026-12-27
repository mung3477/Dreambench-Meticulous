#!/usr/bin/env python3
"""
extract_fine_coarse_tasks.py

Builds the task files for LLM-based granularity (fine vs coarse) classification
of the Amazon product rubric titles under assets/rubrics/amzn/raw_meta_*/<asin>.json.

Outputs (into --out-dir):
  tasks.jsonl   one row per UNIQUE rubric title: {"id", "title"}
                (id = sha1(title)[:16]; identical titles across products share one id
                because the granularity decision depends only on the title text)
  index.jsonl   maps each unique id back to every (category, asin, title_idx)
                that contains it: {"id", "category", "asin", "title_idx"}

The definitions follow the two-level scheme of
prompts/user_prompt_generate_rubric_human_coarseNfine.txt generalized to products:
  coarse = high-level functional/semantic zone performing a shared role,
           typically enclosing multiple distinct components
  fine   = distinct local component, control, marking, or detail

Usage:
  .venv-llm-errors/bin/python3 scripts/evaluation/extract_fine_coarse_tasks.py
"""

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RUBRICS_DIR = REPO_ROOT / "assets" / "rubrics" / "amzn"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "fine-coarse-llm-classification" / "2026-11-09" / "run1"


def title_id(title: str) -> str:
    return hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics-dir", type=Path, default=DEFAULT_RUBRICS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_titles = {}   # title -> id
    tasks = []         # [{"id", "title"}] unique
    index_rows = []    # [{"id", "category", "asin", "title_idx"}]
    n_files = 0
    n_instances = 0

    rubric_files = sorted(args.rubrics_dir.glob("raw_meta_*/*.json"))
    if not rubric_files:
        raise SystemExit(f"no rubric files found under {args.rubrics_dir}")

    for f in rubric_files:
        category = f.parent.name
        asin = f.stem
        try:
            rubric = json.load(open(f, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"[Warning] skipping unparseable {f}: {e}")
            continue
        if not isinstance(rubric, list):
            print(f"[Warning] skipping non-list rubric {f}")
            continue
        n_files += 1
        for idx, entry in enumerate(rubric):
            title = (entry or {}).get("title", "")
            if not title:
                continue
            n_instances += 1
            tid = seen_titles.get(title)
            if tid is None:
                tid = title_id(title)
                seen_titles[title] = tid
                tasks.append({"id": tid, "title": title})
            index_rows.append({"id": tid, "category": category, "asin": asin,
                               "title_idx": idx})

    with open(out_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(out_dir / "index.jsonl", "w", encoding="utf-8") as f:
        for r in index_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"rubric files: {n_files}  title instances: {n_instances}  "
          f"unique titles: {len(tasks)}")
    print(f"wrote {out_dir / 'tasks.jsonl'} ({len(tasks)} rows)")
    print(f"wrote {out_dir / 'index.jsonl'} ({len(index_rows)} rows)")


if __name__ == "__main__":
    main()
