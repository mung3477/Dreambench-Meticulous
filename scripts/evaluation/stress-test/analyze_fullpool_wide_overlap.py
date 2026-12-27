#!/usr/bin/env python3
"""Full-pool target-bbox pairwise IoS along the too-wide ladder, per SDG image.

Extends analyze_wide_overlap.py (89-ASIN subset) to the FULL-POOL stress test:
439 reference items (6,270 ref boxes) serving 643/643/644 variation pairs per
rung (original / noised-0.625x / noised-0.25x).

What moves along the ladder: in the full-pool stress caches only the 439
REFERENCE entries are perturbed (verified: all SDG entries are byte-identical
between cache_original.json and cache_wide-50.json). The SDG side of every crop
pair is fixed. So the ladder-dependent quantity is the pairwise IoS of the
PERTURBED REFERENCE boxes of each pair:

    IoS = intersection_area / min(area_a, area_b)   on [y0, x0, y1, x1] boxes

Each output row is one SDG image (the evaluation unit) carrying the IoS stats
of its paired reference image's boxes in every ladder condition. Box order is
preserved across conditions (the cache builder perturbs lists in place), so
pair (i, j) is the same two targets everywhere and "new overlaps" (IoS = 0 in
original, > 0 in the condition) are counted per pair.

Sources:
  caches    outputs/bbox_crop_eval/stress-test-fullpool/flux-klein/cache_<cond>.json
  pool      assets/data/amzn/raw_meta_<cat>/<asin>/reference.jpg  (439 ASINs)
  sdg tree  samples/amzn_distorted/flux-klein/<rung>/raw_meta_<cat>/<asin>/variation_*.jpg
  keys      evaluator_ref_key / evaluator_sdg_key imported from build_fullpool_stress_caches
            (single source of truth; needs PIL -> run with .venv-vllm/bin/python)

Outputs (default under outputs/bbox_crop_eval/stress-test/wide_ios/):
  fullpool_ref_ios_per_image.csv   one row per SDG image (1,930) x per-condition ref stats
  fullpool_ref_ios_by_rung_cond.csv  SDG-image-weighted ladder table per rung
  fullpool_ref_ios_by_condition.csv  unique-ref-image ladder table (439)
  fullpool_ref_ios_summary.md        both tables rendered
  fullpool_ref_ios_pairs.csv         optional (--dump_pairs): per-pair IoS in every condition

Usage:
    .venv-vllm/bin/python scripts/evaluation/stress-test/analyze_fullpool_wide_overlap.py
    .venv-vllm/bin/python scripts/evaluation/stress-test/analyze_fullpool_wide_overlap.py --dump_pairs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(THIS_DIR))

import rekey_errorwise_bbox as rk                                # noqa: E402
from build_fullpool_stress_caches import (                        # noqa: E402
    discover_pool, evaluator_ref_key, evaluator_sdg_key,
)
from analyze_wide_overlap import ios, mean                        # noqa: E402

DATA_ROOT = rk.DATA_ROOT
SDG_BASE = DATA_ROOT / "samples" / "amzn_distorted" / "flux-klein"
DEFAULT_CACHE_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "stress-test-fullpool" / "flux-klein"

LADDER = ["original", "wide-10", "wide-20", "wide-30", "wide-40", "wide-50"]
# (short label, sdg tree dir)
RUNG_DIRS = [
    ("original", "original"),
    ("noised-0.625x", "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10"),
    ("noised-0.25x", "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10"),
]
EXPECTED_SDG = {"original": 643, "noised-0.625x": 643, "noised-0.25x": 644}
DUP_THRESHOLDS = (0.5, 0.8)


def load_condition_caches(cache_dir: Path) -> dict:
    caches = {}
    for cond in LADDER:
        path = cache_dir / f"cache_{cond}.json"
        if not path.exists():
            print(f"[Error] missing cache: {path}")
            raise SystemExit(1)
        caches[cond] = json.load(open(path))
        if cond != "original":
            # Only ref entries are perturbed per condition; SDG/historical entries are
            # byte-identical to cache_original (verified) -> keep ref keys only (memory).
            caches[cond] = {k: v for k, v in caches[cond].items() if k.startswith("reference")}
        print(f"[Load] cache_{cond}.json: {len(caches[cond])} keys kept")
    return caches


def enumerate_sdg_images() -> list:
    """(rung_label, category, asin, fname) for every variation image in the 3-rung ladder."""
    rows = []
    for rung_label, rung_dir in RUNG_DIRS:
        base = SDG_BASE / rung_dir
        if not base.exists():
            print(f"[Error] sdg rung dir missing: {base}")
            raise SystemExit(1)
        for cat_dir in sorted(base.iterdir()):
            if not cat_dir.is_dir() or not cat_dir.name.startswith("raw_meta_"):
                continue
            category = cat_dir.name[len("raw_meta_"):]
            for asin_dir in sorted(cat_dir.iterdir()):
                if not asin_dir.is_dir():
                    continue
                for f in sorted(asin_dir.glob("variation_*.jpg")):
                    rows.append((rung_label, category, asin_dir.name, f.name))
    return rows


def ref_image_pair_stats(boxes_by_cond: dict) -> dict | None:
    """Per-condition pairwise IoS stats for one reference image.

    Returns {cond: {n_pairs, sum_ios, n_gt_50, n_gt_80, n_new_overlaps, mean_all,
                    mean_overlapping}} or None if the original entry is unusable.
    """
    base = boxes_by_cond.get("original")
    if not base:
        return None
    n = len(base)
    idx = list(combinations(range(n), 2))
    per_cond_vals = {}
    for cond, boxes in boxes_by_cond.items():
        if len(boxes) != n:
            print(f"[warn] {cond}: box count changed for a ref image "
                  f"({len(boxes)} vs {n}); condition skipped for it")
            continue
        per_cond_vals[cond] = [ios(boxes[i]["bbox"], boxes[j]["bbox"]) for i, j in idx]

    orig_vals = per_cond_vals.get("original", [])
    out = {}
    for cond, vals in per_cond_vals.items():
        clean = [v for v in vals if v is not None]
        overlaps = [v for v in clean if v > 0.0]
        orig_clean = {k: v for k, v in zip(idx, orig_vals) if v is not None}
        n_new = sum(1 for (pair, v) in zip(idx, vals)
                    if v is not None and v > 0.0 and orig_clean.get(pair, 0.0) <= 0.0)
        out[cond] = {
            "n_boxes": n,
            "n_pairs": len(clean),
            "sum_ios": sum(clean),
            "n_gt_50": sum(1 for v in clean if v > 0.5),
            "n_gt_80": sum(1 for v in clean if v > 0.8),
            "n_new_overlaps": n_new,
            "mean_all": mean(clean),
            "mean_overlapping": mean(overlaps),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Full-pool per-SDG-image pairwise IoS of perturbed ref boxes along the wide ladder")
    ap.add_argument("--cache_dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--out_dir", default="outputs/bbox_crop_eval/stress-test/wide_ios")
    ap.add_argument("--dump_pairs", action="store_true",
                    help="also write fullpool_ref_ios_pairs.csv (one row per ref box pair)")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    caches = load_condition_caches(cache_dir)
    base_cache = caches["original"]

    # Pool: 439 ASINs -> rubric titles -> evaluator ref key
    pool = discover_pool()
    ref_meta = {}
    for it in pool:
        titles = rk.load_rubric_titles(it["category"], it["asin"])
        ref_meta[(it["category"], it["asin"])] = {
            "ref_key": evaluator_ref_key(it["category"], it["asin"], titles),
            "ref_dir": it["ref_dir"],
        }
    missing_ref = [k for k, m in ref_meta.items() if m["ref_key"] not in base_cache]
    if missing_ref:
        print(f"[warn] {len(missing_ref)} pool ASINs have no ref entry in cache_original (skipped)")
    n_ref_boxes = sum(len(base_cache[m["ref_key"]]) for m in ref_meta.values() if m["ref_key"] in base_cache)
    print(f"[Pool] {len(ref_meta)} ref images, {n_ref_boxes} ref boxes")

    # Per unique ref image: per-condition pairwise stats (computed once, reused by all its SDG rows)
    ref_stats: dict[str, dict] = {}
    for (category, asin), m in sorted(ref_meta.items()):
        key = m["ref_key"]
        if key not in base_cache:
            continue
        boxes_by_cond = {cond: c[key] for cond, c in caches.items() if key in c}
        stats = ref_image_pair_stats(boxes_by_cond)
        if stats is not None:
            ref_stats[key] = stats

    # SDG images -> rows (ref-side stats joined via the pair's ASIN)
    sdg_images = enumerate_sdg_images()
    print(f"[Pool] {len(sdg_images)} SDG variation images across {len(RUNG_DIRS)} rungs "
          f"(expected {EXPECTED_SDG}, total {sum(EXPECTED_SDG.values())})")

    per_image_rows = []
    for rung_label, category, asin, fname in sdg_images:
        m = ref_meta.get((category, asin))
        if m is None or m["ref_key"] not in ref_stats:
            continue  # warned above
        rung_dir = dict(RUNG_DIRS)[rung_label]
        titles = rk.load_rubric_titles(category, asin)
        sdg_key = evaluator_sdg_key(rung_dir, category, asin, fname, titles)
        row = {
            "rung": rung_label, "category": category, "asin": asin, "fname": fname,
            "sdg_key": sdg_key, "sdg_key_in_cache": sdg_key in base_cache,
            "ref_key": m["ref_key"],
        }
        stats = ref_stats[m["ref_key"]]
        row["n_ref_boxes"] = stats["original"]["n_boxes"]
        for cond in LADDER:
            s = stats.get(cond)
            row[f"ios_{cond}"] = round(s["mean_all"], 6) if s else ""
            row[f"pct08_{cond}"] = round(100.0 * s["n_gt_80"] / s["n_pairs"], 2) if s and s["n_pairs"] else ""
            row[f"newov_{cond}"] = s["n_new_overlaps"] if s else ""
        per_image_rows.append(row)
    n_no_sdg_key = sum(1 for r in per_image_rows if not r["sdg_key_in_cache"])
    if n_no_sdg_key:
        print(f"[warn] {n_no_sdg_key}/{len(per_image_rows)} SDG keys absent from cache_original")

    # ---- summary tables -------------------------------------------------
    # T1: SDG-image-weighted (each of the 643/643/644 pairs counts once)
    t1 = []
    for rung_label, _ in RUNG_DIRS:
        rows = [r for r in per_image_rows if r["rung"] == rung_label]
        for cond in LADDER:
            ss = [ref_stats[r["ref_key"]][cond] for r in rows if cond in ref_stats[r["ref_key"]]]
            n_pairs = sum(s["n_pairs"] for s in ss)
            t1.append({
                "rung": rung_label, "cond": cond, "n_sdg_images": len(ss),
                "mean_ios_per_sdg_image": mean([s["mean_all"] for s in ss]),
                "mean_ios_pooled": sum(s["sum_ios"] for s in ss) / n_pairs if n_pairs else float("nan"),
                "pct_pairs_gt_80": 100.0 * sum(s["n_gt_80"] for s in ss) / n_pairs if n_pairs else float("nan"),
                "pct_pairs_gt_50": 100.0 * sum(s["n_gt_50"] for s in ss) / n_pairs if n_pairs else float("nan"),
                "n_new_overlaps": sum(s["n_new_overlaps"] for s in ss),
                "pct_new_overlaps": 100.0 * sum(s["n_new_overlaps"] for s in ss) / n_pairs if n_pairs else float("nan"),
            })

    # T2: unique ref images (439), same methodology as the 89-track table
    t2 = []
    for cond in LADDER:
        ss = [st[cond] for st in ref_stats.values() if cond in st]
        n_pairs = sum(s["n_pairs"] for s in ss)
        t2.append({
            "cond": cond, "n_ref_images": len(ss), "n_pairs": n_pairs,
            "mean_ios_all": sum(s["sum_ios"] for s in ss) / n_pairs if n_pairs else float("nan"),
            "mean_ios_per_image": mean([s["mean_all"] for s in ss]),
            "mean_ios_overlapping": mean([s["mean_overlapping"] for s in ss]),
            "pct_pairs_gt_50": 100.0 * sum(s["n_gt_50"] for s in ss) / n_pairs if n_pairs else float("nan"),
            "pct_pairs_gt_80": 100.0 * sum(s["n_gt_80"] for s in ss) / n_pairs if n_pairs else float("nan"),
            "n_new_overlaps": sum(s["n_new_overlaps"] for s in ss),
            "pct_new_overlaps": 100.0 * sum(s["n_new_overlaps"] for s in ss) / n_pairs if n_pairs else float("nan"),
        })

    # ---- outputs ---------------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "fullpool_ref_ios_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        w.writeheader()
        w.writerows(per_image_rows)

    with open(out_dir / "fullpool_ref_ios_by_rung_cond.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t1[0].keys()))
        w.writeheader()
        w.writerows(t1)

    with open(out_dir / "fullpool_ref_ios_by_condition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t2[0].keys()))
        w.writeheader()
        w.writerows(t2)

    if args.dump_pairs:
        with open(out_dir / "fullpool_ref_ios_pairs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ref_key", "i", "j", "label_i", "label_j"] + [f"ios_{c}" for c in LADDER])
            for key, boxes in sorted(base_cache.items()):
                if not key.startswith("reference") or key not in ref_stats:
                    continue
                n = len(boxes)
                cond_boxes = {c: caches[c][key] for c in LADDER
                              if key in caches[c] and len(caches[c][key]) == n}
                for i, j in combinations(range(n), 2):
                    w.writerow([key, i, j, boxes[i].get("label", ""), boxes[j].get("label", "")]
                               + ["" if c not in cond_boxes
                                  else f"{ios(cond_boxes[c][i]['bbox'], cond_boxes[c][j]['bbox']):.4f}"
                                  for c in LADDER])

    def fnum(v, nd=4):
        return "-" if v != v else f"{v:.{nd}f}"

    md = ["# Full-pool ref-side pairwise IoS along the too-wide ladder", "",
          f"{len(ref_stats)} ref images · {n_ref_boxes} ref boxes · "
          f"{len(per_image_rows)} SDG images (643/643/644) · IoS = intersection / smaller box",
          "Only the reference entries are perturbed in the stress caches; SDG-side boxes are",
          "identical in every condition, so the ladder movement below is entirely ref-side.", "",
          "## T1 — SDG-image-weighted (each pair counts once)", "",
          "| rung | cond | mean IoS | %IoS>0.5 | %IoS>0.8 | new overlaps |",
          "|---|---|---|---|---|---|"]
    for r in t1:
        md.append(f"| {r['rung']} | {r['cond']} | {fnum(r['mean_ios_per_sdg_image'])} | "
                  f"{r['pct_pairs_gt_50']:.1f}% | {r['pct_pairs_gt_80']:.1f}% | "
                  f"{r['n_new_overlaps']} ({r['pct_new_overlaps']:.1f}%) |")
    md += ["", "## T2 — unique reference images", "",
           "| cond | mean IoS (all) | mean IoS (per-image) | mean IoS (overlapping) | %IoS>0.5 | %IoS>0.8 | new overlaps |",
           "|---|---|---|---|---|---|---|"]
    for r in t2:
        md.append(f"| {r['cond']} | {fnum(r['mean_ios_all'])} | {fnum(r['mean_ios_per_image'])} | "
                  f"{fnum(r['mean_ios_overlapping'])} | {r['pct_pairs_gt_50']:.1f}% | {r['pct_pairs_gt_80']:.1f}% | "
                  f"{r['n_new_overlaps']} ({r['pct_new_overlaps']:.1f}%) |")
    md.append("")
    (out_dir / "fullpool_ref_ios_summary.md").write_text("\n".join(md))

    print("\n".join(md))
    for name in ("fullpool_ref_ios_per_image.csv", "fullpool_ref_ios_by_rung_cond.csv",
                 "fullpool_ref_ios_by_condition.csv", "fullpool_ref_ios_summary.md"):
        print(f"[out] {out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
