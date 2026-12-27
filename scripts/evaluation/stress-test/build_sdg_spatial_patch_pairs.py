#!/usr/bin/env python3
"""Build original-vs-swapped SDG evaluation pairs from human-approved sample IDs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_spatial_patch_swap import (  # noqa: E402
    _overlay_pair_from_source,
    evaluator_cache_key,
    load_rubrics,
    matched_targets,
    sha256_file,
    stable_rng,
)


def build(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    include_path, sdg_root, data_root = map(Path, (args.include_file, args.sdg_root, args.data_root))
    rubric_root, cache_path, out_dir = map(Path, (args.rubrics_dir, args.bbox_cache, args.output_dir))
    for path in (include_path, sdg_root, data_root, rubric_root, cache_path):
        if not path.exists():
            raise FileNotFoundError(path)
    include = json.loads(include_path.read_text(encoding="utf-8"))
    if not isinstance(include, list) or any(not isinstance(item, str) for item in include):
        raise ValueError("include file must be a JSON list of category/ASIN/variation IDs")
    if len(set(include)) != len(include):
        raise ValueError("include file contains duplicate IDs")
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(cache, dict):
        raise ValueError("bbox cache must be a JSON object")

    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    for sample_id in include:
        bits = sample_id.split("/")
        if len(bits) != 3 or not all(bits):
            raise ValueError(f"invalid sample ID: {sample_id}")
        category, asin, variation = bits
        cat_dir = f"raw_meta_{category}"
        sdg_path = sdg_root / cat_dir / asin / f"{variation}.jpg"
        ref_path = data_root / "assets/data/amzn" / cat_dir / asin / "reference.jpg"
        rubric_path = rubric_root / cat_dir / f"{asin}.json"
        if not sdg_path.is_file() or not ref_path.is_file():
            manifest.append({"sample_id": sample_id, "status": "skipped", "reason": "missing SDG or reference image"})
            continue
        if not rubric_path.is_file():
            manifest.append({"sample_id": sample_id, "status": "skipped", "reason": "missing fine rubric"})
            continue
        rubrics = load_rubrics(rubric_path)
        titles = [str(r["title"]) for r in rubrics]
        rel_path = f"samples/amzn_distorted/flux-klein/original/{cat_dir}/{asin}/{variation}.jpg"
        key = evaluator_cache_key(rel_path, titles)
        boxes = cache.get(key)
        if boxes is None:
            manifest.append({"sample_id": sample_id, "status": "skipped", "reason": "missing original-SDG fine detections"})
            continue
        with Image.open(sdg_path) as opened:
            source = opened.convert("RGB")
        targets = matched_targets(rubrics, boxes, *source.size, args.max_area_fraction)
        if args.swap_selection == "smallest-pair":
            targets = sorted(
                targets,
                key=lambda t: (
                    (t["xyxy"][2] - t["xyxy"][0]) * (t["xyxy"][3] - t["xyxy"][1]),
                    t["title"].casefold(),
                ),
            )[:2]
        else:
            rng = stable_rng(args.seed, sample_id)
            rng.shuffle(targets)
            targets = targets[: (len(targets) // 2) * 2]
        if len(targets) < 2:
            manifest.append({"sample_id": sample_id, "status": "skipped", "reason": "fewer than two eligible non-overlapping fine targets", "eligible_targets": len(targets)})
            continue

        swapped = source.copy()
        overlay_groups = []
        for i in range(0, len(targets), 2):
            first, second = targets[i], targets[i + 1]
            pos_first_at_second, pos_second_at_first = _overlay_pair_from_source(
                source, swapped, first["xyxy"], second["xyxy"]
            )
            overlay_groups.append({
                "first_title": first["title"], "second_title": second["title"],
                "first_bbox": first["xyxy"], "second_bbox": second["xyxy"],
                "first_patch_at_second": pos_first_at_second,
                "second_patch_at_first": pos_second_at_first,
            })

        relative_output = Path(cat_dir) / asin / f"{variation}_spatial_overlay.png"
        swapped_path = out_dir / "swapped" / relative_output
        swapped_path.parent.mkdir(parents=True, exist_ok=True)
        swapped.save(swapped_path)
        comparison_key = sample_id.replace("/", "_")
        common = {
            "category": category, "asin": asin, "rubric_key": asin,
            "comparison_key": comparison_key, "sample_id": sample_id,
        }
        pairs.extend([
            {**common, "ref_image": str(ref_path), "sdg_image": str(sdg_path), "sample_key": f"{comparison_key}__original", "condition": "original"},
            {**common, "ref_image": str(ref_path), "sdg_image": str(swapped_path), "sample_key": f"{comparison_key}__swapped", "condition": "swapped"},
        ])
        manifest.append({
            "sample_id": sample_id, "status": "created", "original_sdg": str(sdg_path),
            "swapped_sdg": str(swapped_path), "eligible_target_count": len(targets),
            "overlay_pairs": overlay_groups, "bboxes_exchanged": 2 * len(overlay_groups),
        })

    if not pairs:
        raise ValueError("No eligible SDG images produced swap pairs")
    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    config = {
        "protocol": "bidirectional_center_overlay_native_size_on_original_sdg",
        "swap_selection": args.swap_selection,
        "seed": args.seed, "max_area_fraction": args.max_area_fraction,
        "include_file": str(include_path.resolve()), "include_sha256": sha256_file(include_path),
        "sdg_root": str(sdg_root.resolve()), "rubrics_dir": str(rubric_root.resolve()),
        "bbox_cache": str(cache_path.resolve()), "bbox_cache_sha256": sha256_file(cache_path),
        "included_ids": len(include), "created_images": len(pairs) // 2,
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Flux-Klein SDG spatial-swap experiment\n\n"
        "Original SDGs on the human-approved include list are compared with deterministic, "
        "native-size bidirectional patch overlays. Swap boxes are matched from fine-rubric "
        "detections on each original SDG; both original and swapped images are scored against "
        "the same product reference in fine-only and coarse-and-fine modes. Pairwise accuracy "
        "is strict (as in calculate_rank_alignment_with_sensitivity.py): original-higher wins, "
        "ties stay in the denominator but earn no credit.\n\n"
        "Build command:\n\n"
        f"`{Path(__file__).name} --include-file {include_path} --sdg-root {sdg_root} "
        f"--data-root {data_root} --rubrics-dir {rubric_root} --bbox-cache {cache_path} "
        f"--output-dir {out_dir} --seed {args.seed} --max-area-fraction {args.max_area_fraction} "
        f"--swap-selection {args.swap_selection}`\n\n"
        "Run `run_sdg_spatial_swap.bash <this-directory>` to evaluate and write the per-image "
        "CSVs plus `pairwise_summary.json`.\n",
        encoding="utf-8",
    )
    print(f"Created {len(pairs) // 2} original/swapped comparisons from {len(include)} approved IDs; pair list: {out_dir / 'pairs.json'}")
    return pairs, manifest, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-file", required=True)
    parser.add_argument("--sdg-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--rubrics-dir", required=True)
    parser.add_argument("--bbox-cache", required=True, help="fine-rubric detections on the original SDG images")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-area-fraction", type=float, default=0.00384)
    parser.add_argument(
        "--swap-selection", choices=("all", "smallest-pair"), default="all",
        help="Swap all randomized eligible pairs, or only the two smallest eligible bboxes.",
    )
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
