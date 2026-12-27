#!/usr/bin/env python3
"""Re-key the errorwise-bbox perturbation files with evaluator cache keys.

The perturbation files in ``errorwise_bbox/`` are keyed by the OLD detector-cache
hash (md5 over an absolute path + rubric titles) recorded in ``images_index.csv``.
``scripts/evaluation/evaluate_bbox-crop_efficient.py`` instead keys every cache
lookup with the PORTABLE key::

    '<image_filename>_' + md5(rel_path + '_' + '_'.join(sorted(rubric_titles)))

where ``rel_path`` is the path reduced by ``VLMDetector._get_rel_path``. For a
reference image that is::

    assets/data/amzn/raw_meta_<category>/<asin>/reference.jpg

This script maps every old key to the evaluator key and writes one re-keyed JSON
per perturbation condition, with the box lists (order preserved) untouched.

Usage:
    python scripts/evaluation/stress-test/rekey_errorwise_bbox.py --cond all
    python scripts/evaluation/stress-test/rekey_errorwise_bbox.py --cond drop-3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

# Dataset/asset/model roots live outside this worktree; override via env if moved.
DATA_ROOT = Path(os.environ.get("STRESS_DATA_ROOT", "/dataset/woosung/Dreambench-Meticulous"))

INDEX_CSV = THIS_DIR / "errorwise_bbox" / "images_index.csv"
SRC_DIR = THIS_DIR / "errorwise_bbox"
OUT_DIR = THIS_DIR / "errorwise_bbox" / "rekeyed"
ASINS_FILE = THIS_DIR / "asins_89.txt"

# (slug used everywhere downstream, relative source path under errorwise_bbox/)
CONDITIONS: List[tuple] = [
    ("original", "original.json"),
    ("iou-90", "truncated/iou_90.json"),
    ("iou-80", "truncated/iou_80.json"),
    ("iou-70", "truncated/iou_70.json"),
    ("iou-60", "truncated/iou_60.json"),
    ("iou-50", "truncated/iou_50.json"),
    ("iou-40", "truncated/iou_40.json"),
    ("wide-10", "too_wide/plus_10.json"),
    ("wide-20", "too_wide/plus_20.json"),
    ("wide-30", "too_wide/plus_30.json"),
    ("wide-40", "too_wide/plus_40.json"),
    ("wide-50", "too_wide/plus_50.json"),
    ("drop-1", "missing/drop_1.json"),
    ("drop-2", "missing/drop_2.json"),
    ("drop-3", "missing/drop_3.json"),
    ("drop-4", "missing/drop_4.json"),
    ("drop-5", "missing/drop_5.json"),
]

# Rubric titles per (category, asin), loaded from the asset tree.
RUBRIC_BASE = DATA_ROOT / "assets" / "rubrics" / "amzn"

EXPECTED_KEYS = 89


def load_rubric_titles(category: str, asin: str) -> List[str]:
    """Mirror ``load_rubric`` + ``[r['title'] for r in rubrics]`` of the evaluator."""
    path = RUBRIC_BASE / f"raw_meta_{category}" / f"{asin}.json"
    if not path.exists():
        raise FileNotFoundError(f"Rubric file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "rubrics" in data:
        rubrics = data["rubrics"]
    elif isinstance(data, list):
        rubrics = data
    else:
        rubrics = [{"title": k, "description": v} for k, v in data.items()]
    return [r["title"] for r in rubrics if "title" in r]


def evaluator_cache_key(rel_path: str, rubric_titles: List[str]) -> str:
    """Portable key exactly as computed by ``VLMDetector.get_cache_key``."""
    titles_str = "_".join(sorted(rubric_titles))
    digest = hashlib.md5((rel_path + "_" + titles_str).encode("utf-8")).hexdigest()
    return f"{Path(rel_path).name}_{digest}"


def read_index() -> List[Dict[str, str]]:
    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"images index not found: {INDEX_CSV}")
    with open(INDEX_CSV, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("asin")]
    if not rows:
        raise ValueError(f"No rows read from {INDEX_CSV}")
    return rows


def build_key_map(rows: List[Dict[str, str]]) -> Dict[str, str]:
    """old cache_key (from images_index.csv) -> evaluator cache key."""
    key_map: Dict[str, str] = {}
    seen_asins = set()
    for row in rows:
        category, asin = row["category"], row["asin"]
        seen_asins.add(asin)
        titles = load_rubric_titles(category, asin)
        rel_path = f"assets/data/amzn/raw_meta_{category}/{asin}/reference.jpg"
        key_map[row["cache_key"]] = evaluator_cache_key(rel_path, titles)
    if len(seen_asins) != len(rows):
        raise ValueError("images_index.csv contains duplicate ASINs")
    return key_map


def rekey_condition(old_key: str, boxes: list) -> dict:
    """Not used for I/O; kept explicit about the payload shape (list order preserved)."""
    return {"bbox": None, "boxes": boxes}


def write_asins(rows: List[Dict[str, str]]) -> List[str]:
    asins = [r["asin"] for r in rows]
    ASINS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ASINS_FILE, "w", encoding="utf-8") as f:
        for a in asins:
            f.write(f"{a}\n")
    return asins


def rekey_one(cond: str, rel_src: str, key_map: Dict[str, str],
              items_in_index_order: List[tuple]) -> Dict[str, list]:
    """Build {evaluator_key: [box dicts]} for one condition, in index order."""
    src = SRC_DIR / rel_src
    if not src.exists():
        raise FileNotFoundError(f"condition file not found: {src}")
    with open(src, "r", encoding="utf-8") as f:
        old = json.load(f)

    missing_src = [ok for ok, _ in items_in_index_order if ok not in old]
    if missing_src:
        raise KeyError(f"{cond}: {len(missing_src)} indexed items absent from {src.name}")

    out: Dict[str, list] = {}
    for old_key, new_key in items_in_index_order:
        boxes = old[old_key]
        if not isinstance(boxes, list):
            raise ValueError(f"{cond}: entry for {old_key} is not a list")
        out[new_key] = boxes
    if len(out) != EXPECTED_KEYS:
        raise ValueError(f"{cond}: produced {len(out)} keys, expected {EXPECTED_KEYS}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-key errorwise bbox condition files with evaluator portable cache keys")
    parser.add_argument("--cond", default="all",
                        help="condition slug ('all', or e.g. 'drop-3')")
    parser.add_argument("--out_dir", default=str(OUT_DIR), help="destination directory")
    args = parser.parse_args()

    slugs = [c for c, _ in CONDITIONS]
    if args.cond == "all":
        selected = slugs
    else:
        if args.cond not in slugs:
            print(f"[Error] unknown --cond '{args.cond}'. Valid: {', '.join(slugs)} (or 'all')")
            return 2
        selected = [args.cond]

    rows = read_index()
    key_map = build_key_map(rows)
    write_asins(list(rows))
    # Deterministic ordering: images_index.csv order, for every condition.
    ordered_items = [(r["cache_key"], key_map[r["cache_key"]]) for r in rows]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Rekey] items={len(rows)}  conditions={len(selected)}  out={out_dir}")
    print(f"[Rekey] wrote ASIN list -> {ASINS_FILE}")

    failures = 0
    for cond in selected:
        rel_src = dict(CONDITIONS)[cond]
        try:
            rekeyed = rekey_one(cond, rel_src, key_map, ordered_items)
        except Exception as e:
            print(f"[FAIL] {cond}: {e}")
            failures += 1
            continue

        dest = out_dir / f"{cond}.json"
        tmp = dest.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rekeyed, f)
        tmp.replace(dest)

        n_boxes = sum(len(v) for v in rekeyed.values())
        n_empty = sum(1 for v in rekeyed.values() if not v)
        status = "OK" if len(rekeyed) == EXPECTED_KEYS else "BAD"
        print(f"[{status}] {cond:9s} keys={len(rekeyed):3d}/{EXPECTED_KEYS} "
              f"boxes={n_boxes:5d} empty_entries={n_empty} -> {dest.name}")
        if len(rekeyed) != EXPECTED_KEYS:
            failures += 1

    if failures:
        print(f"[Error] {failures} condition(s) failed key-coverage check.")
        return 1
    print(f"[Done] {len(selected)} re-keyed file(s) written with {EXPECTED_KEYS} evaluator keys each.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
