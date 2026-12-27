#!/usr/bin/env python3
"""Target-bbox pairwise IoS (Intersection over Smaller box) along the too-wide ladder.

Question answered: as the "Too Wide" stress test inflates box area (plus_10 .. plus_50,
center-scaled), how much do evaluation targets start overlapping each other, i.e. how
duplicative do the SDG crops become?

Metric per unordered box pair within the same image (same cache key):

    IoS = intersection_area / min(area_a, area_b)

Asymmetric on purpose: unlike IoU it is not diluted by the larger box, so a small
detail box swallowed by an inflated neighbour still scores ~1.0.

Source: ``errorwise_bbox/rekeyed/`` (evaluator runtime keys) by default; boxes are
byte-identical to ``errorwise_bbox/too_wide/`` so ``--src raw`` gives the same numbers.
Box order is preserved across rungs (verified against labels), so each pair
(image, i, j) is tracked across the whole ladder and can be compared to its original
IoS.

Outputs (default under outputs/bbox_crop_eval/stress-test/wide_ios/):
  wide_ios_summary.md + .csv  one row per rung: pooled / per-image / overlap-only mean
                              IoS, %-of-pairs above 0.5 / 0.8, newly-overlapping pairs,
                              mean IoS by smaller-box original-size tercile
  wide_ios_pairs.csv          one row per (image, i, j): labels + IoS in every rung

Usage:
    python3 scripts/evaluation/stress-test/analyze_wide_overlap.py
    python3 scripts/evaluation/stress-test/analyze_wide_overlap.py --src raw
"""

from __future__ import annotations

import argparse
import csv
import json
import itertools
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

# (rung slug, filename under --src dir); original first = baseline
RUNGS = [("original", "original.json")] + [
    (f"wide-{p}", f"wide-{p}.json") for p in (10, 20, 30, 40, 50)
]
RAW_SUBDIR = {"original.json": "original.json",
              **{f"wide-{p}.json": f"too_wide/plus_{p}.json" for p in (10, 20, 30, 40, 50)}}

DUP_THRESHOLDS = (0.5, 0.8)  # %-of-pairs reported as "duplicative"
SIZE_BUCKETS = ("small", "medium", "large")


def load_boxes(path: Path) -> dict:
    """{cache_key: [ {"bbox": [y0, x0, y1, x1], "label", ...} ]} — records kept intact."""
    with open(path) as f:
        return json.load(f)


def ios(a, b) -> float | None:
    """IoS for [y0, x0, y1, x1] float boxes; None if either box is degenerate."""
    iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    if smaller <= 0.0:
        return None
    return (ix * iy) / smaller


def mean(vals) -> float:
    vals = list(vals)
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pairwise target-bbox IoS along the too-wide ladder")
    ap.add_argument("--src", choices=["rekeyed", "raw"], default="rekeyed",
                    help="rekeyed/ (evaluator keys, default) or the raw too_wide files")
    ap.add_argument("--out_dir", default="outputs/bbox_crop_eval/stress-test/wide_ios")
    args = ap.parse_args()

    src_dir = THIS_DIR / "errorwise_bbox" / ("" if args.src == "raw" else "rekeyed")
    rungs = {slug: load_boxes(src_dir / (RAW_SUBDIR[fname] if args.src == "raw" else fname))
             for slug, fname in RUNGS}

    base = rungs["original"]
    for slug, _ in RUNGS[1:]:
        missing = set(base) - set(rungs[slug])
        if missing:
            print(f"[warn] {slug}: {len(missing)} images missing vs original")
        n_mismatch = sum(1 for k in base
                         if k in rungs[slug] and len(rungs[slug][k]) != len(base[k]))
        if n_mismatch:
            print(f"[warn] {slug}: {n_mismatch} images with different box counts (excluded from tracking)")

    # Pair table: (key, i, j) -> labels + smaller-box original area + {rung: ios}
    # Box order is preserved across rungs, so (key, i, j) identifies the same two
    # targets in every rung.
    pairs: dict[tuple, dict] = {}
    for key, boxes in base.items():
        for i, j in itertools.combinations(range(len(boxes)), 2):
            a, b = boxes[i]["bbox"], boxes[j]["bbox"]
            min_area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            entry = {"key": key, "i": i, "j": j, "min_area": min_area, "ios": {}}
            for slug, _ in RUNGS:
                rung_boxes = rungs[slug].get(key)
                if rung_boxes is None or len(rung_boxes) != len(boxes):
                    continue
                entry["ios"][slug] = ios(rung_boxes[i]["bbox"], rung_boxes[j]["bbox"])
            pairs[(key, i, j)] = entry

    # Size terciles over the smaller-box ORIGINAL area (fixed bucket edges across rungs)
    areas_sorted = sorted(e["min_area"] for e in pairs.values())
    q1, q2 = areas_sorted[len(areas_sorted) // 3], areas_sorted[2 * len(areas_sorted) // 3]

    def size_bucket(v: float) -> str:
        return "small" if v <= q1 else ("medium" if v <= q2 else "large")

    slugs = [s for s, _ in RUNGS]
    summary = []
    for slug in slugs:
        vals = [e["ios"][slug] for e in pairs.values() if e["ios"].get(slug) is not None]
        overlaps = [v for v in vals if v > 0.0]
        n_new = sum(1 for e in pairs.values()
                    if (e["ios"].get("original") or 0.0) <= 0.0
                    and (e["ios"].get(slug) or 0.0) > 0.0)
        row = {
            "rung": slug,
            "n_images": len(base),
            "n_pairs": len(vals),
            "mean_ios_all": mean(vals),
            # per-image mean: images weighted equally (pooled mean weights dense images more)
            "mean_ios_per_image": mean(
                mean([e["ios"][slug] for e in pairs.values()
                      if e["key"] == key and e["ios"].get(slug) is not None])
                for key in base
                if any(e["key"] == key and e["ios"].get(slug) is not None for e in pairs.values())),
            "mean_ios_overlapping": mean(overlaps),
            "n_new_overlaps": n_new,
            "pct_new_overlaps": 100.0 * n_new / len(vals) if vals else float("nan"),
        }
        for t in DUP_THRESHOLDS:
            row[f"pct_ios_gt_{int(t * 100)}"] = 100.0 * sum(1 for v in vals if v > t) / len(vals)
        for bucket in SIZE_BUCKETS:
            row[f"mean_ios_{bucket}"] = mean(
                e["ios"][slug] for e in pairs.values()
                if e["ios"].get(slug) is not None and size_bucket(e["min_area"]) == bucket)
        summary.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "wide_ios_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    with open(out_dir / "wide_ios_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cache_key", "i", "j", "label_i", "label_j", "min_area_orig", "size"]
                   + [f"ios_{s}" for s in slugs])
        for (key, i, j), e in sorted(pairs.items()):
            boxes = base[key]
            w.writerow([key, i, j, boxes[i].get("label", ""), boxes[j].get("label", ""),
                        f"{e['min_area']:.1f}", size_bucket(e["min_area"])]
                       + ["" if e["ios"].get(s) is None else f"{e['ios'][s]:.4f}" for s in slugs])

    def fnum(v, nd=4):
        return "-" if v != v else f"{v:.{nd}f}"

    src_label = "errorwise_bbox/rekeyed/" if args.src == "rekeyed" else "errorwise_bbox/ (too_wide)"
    md = ["# Target-bbox pairwise IoS along the too-wide ladder", "",
          f"Source: `{src_label}` · {len(base)} images · {len(pairs)} pairs · "
          "IoS = intersection / smaller box", "",
          "| rung | mean IoS (all) | mean IoS (per-image) | mean IoS (overlapping) | %IoS>0.5 | %IoS>0.8 | new overlaps | small | medium | large |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(
            f"| {r['rung']} | {fnum(r['mean_ios_all'])} | {fnum(r['mean_ios_per_image'])} | "
            f"{fnum(r['mean_ios_overlapping'])} | {r['pct_ios_gt_50']:.1f}% | {r['pct_ios_gt_80']:.1f}% | "
            f"{r['n_new_overlaps']} ({r['pct_new_overlaps']:.1f}%) | "
            f"{fnum(r['mean_ios_small'])} | {fnum(r['mean_ios_medium'])} | {fnum(r['mean_ios_large'])} |")
    md += ["", "small/medium/large = terciles of the pair's smaller-box **original** area.", ""]
    (out_dir / "wide_ios_summary.md").write_text("\n".join(md))

    print("\n".join(md))
    print(f"[out] {out_dir / 'wide_ios_summary.md'}")
    print(f"[out] {out_dir / 'wide_ios_summary.csv'}")
    print(f"[out] {out_dir / 'wide_ios_pairs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
