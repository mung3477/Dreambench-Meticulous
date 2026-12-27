#!/usr/bin/env python3
"""Summarize normalized areas of matched, non-overlapping fine-only targets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from build_spatial_patch_swap import evaluator_cache_key, load_rubrics, matched_targets


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile with the (n-1)*q convention."""
    if not values:
        raise ValueError("Cannot compute a quantile from no values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def analyze(ref_dir: Path, rubrics_dir: Path, cache_path: Path) -> dict[str, Any]:
    with cache_path.open(encoding="utf-8") as f:
        cache = json.load(f)
    if not isinstance(cache, dict):
        raise ValueError("BBox cache must be a JSON object")

    values: list[float] = []
    counts = Counter()
    skipped = Counter()
    for ref_path in sorted(ref_dir.glob("raw_meta_*/*/reference.jpg")):
        category_dir, asin = ref_path.parent.parent.name, ref_path.parent.name
        rubric_path = rubrics_dir / category_dir / f"{asin}.json"
        if not rubric_path.is_file():
            skipped["missing_rubric"] += 1
            continue
        rubrics = load_rubrics(rubric_path)
        titles = [str(r["title"]) for r in rubrics]
        rel_path = f"assets/data/amzn/{category_dir}/{asin}/reference.jpg"
        key = evaluator_cache_key(rel_path, titles)
        if key not in cache:
            skipped["missing_cache_entry"] += 1
            continue
        with Image.open(ref_path) as image:
            width, height = image.size
        # max_area_fraction=1.0 removes the size cutoff while retaining the builder's
        # title matching, valid-box, duplicate-box, and overlap filtering semantics.
        targets = matched_targets(rubrics, cache[key], width, height, max_area_fraction=1.0)
        counts["references_with_cache"] += 1
        for target in targets:
            x0, y0, x1, y1 = target["xyxy"]
            fraction = ((x1 - x0) * (y1 - y0)) / (width * height)
            values.append(fraction)

    if not values:
        raise ValueError("No valid fine-only target boxes matched the reference cache")

    bins = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
    histogram = {}
    lower = 0.0
    for upper in bins:
        histogram[f"{lower:.3%}–{upper:.3%}"] = sum(lower <= v < upper for v in values)
        lower = upper
    histogram[f">={lower:.3%}"] = sum(v >= lower for v in values)
    summary = {
        "box_count": len(values),
        "reference_count": counts["references_with_cache"],
        "area_fraction_quantiles": {
            f"p{int(q * 100)}": quantile(values, q) for q in (0.25, 0.50, 0.75, 0.90, 0.95)
        },
        "proposed_max_area_fraction_p75": quantile(values, 0.75),
        "histogram_area_fraction": histogram,
        "skipped_references": dict(skipped),
        "definition": (
            "bbox pixel area / reference image pixel area; first rubric-matched box, exact duplicate "
            "boxes removed, and overlapping candidates excluded in rubric order"
        ),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--rubrics-dir", type=Path, required=True)
    parser.add_argument("--bbox-cache", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.ref_dir, args.rubrics_dir, args.bbox_cache):
        if not path.exists():
            parser.error(f"Input does not exist: {path}")
    result = analyze(args.ref_dir, args.rubrics_dir, args.bbox_cache)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
