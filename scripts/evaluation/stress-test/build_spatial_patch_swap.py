#!/usr/bin/env python3
"""Create deterministic reference-image patch swaps for spatial-relation stress tests.

Example:
  python scripts/evaluation/stress-test/build_spatial_patch_swap.py \
    --ref-dir /dataset/woosung/Dreambench-Meticulous/assets/data/amzn \
    --rubrics-dir /dataset/woosung/Dreambench-Meticulous/assets/rubrics/amzn-fine \
    --bbox-cache /path/to/fine_bbox_detections_cache.json \
    --output-dir outputs/spatial-patch-swap_2026-11-15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

from PIL import Image


def load_rubrics(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "rubrics" in data:
        data = data["rubrics"]
    elif isinstance(data, dict):
        data = [{"title": key, "description": value} for key, value in data.items()]
    if not isinstance(data, list):
        raise ValueError(f"Expected rubric list in {path}")
    return [item for item in data if isinstance(item, dict) and item.get("title")]


def evaluator_cache_key(rel_path: str, titles: list[str]) -> str:
    """Match VLMDetector's portable key format."""
    digest = hashlib.md5((rel_path + "_" + "_".join(sorted(titles))).encode("utf-8")).hexdigest()
    return f"{Path(rel_path).name}_{digest}"


def normalized_box(box: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int] | None:
    """Convert evaluator [y0,x0,y1,x1] pixels to clamped integer xyxy coordinates."""
    coords = box.get("bbox")
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    try:
        y0, x0, y1, x1 = (float(v) for v in coords)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((max(0, min(width, round(x0))), max(0, min(width, round(x1)))))
    y0, y1 = sorted((max(0, min(height, round(y0))), max(0, min(height, round(y1)))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def matched_targets(
    rubrics: list[dict[str, Any]], boxes: list[dict[str, Any]], width: int, height: int,
    max_area_fraction: float,
) -> list[dict[str, Any]]:
    targets = []
    seen_boxes = set()
    for rubric in rubrics:
        title = str(rubric["title"]).strip()
        needle = title.casefold()
        match = next((b for b in boxes if str(b.get("label", "")).strip().casefold() == needle
                      or needle in str(b.get("description", "")).casefold()), None)
        if match is None:
            continue
        coords = normalized_box(match, width, height)
        if coords is None or coords in seen_boxes:
            continue
        x0, y0, x1, y1 = coords
        if ((x1 - x0) * (y1 - y0)) / (width * height) > max_area_fraction:
            continue
        # Overlapping detections make rectangular patch replacement ambiguous.
        if any(boxes_overlap(coords, t["xyxy"]) for t in targets):
            continue
        seen_boxes.add(coords)
        targets.append({"title": title, "xyxy": coords})
    return targets


def _paste_centered_native_size(
    source: Image.Image,
    destination: Image.Image,
    source_box: tuple[int, int, int, int],
    destination_box: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Overlay a source crop at the destination-box center without resizing."""
    patch = source.crop(source_box)
    dest_x0, dest_y0, dest_x1, dest_y1 = destination_box
    left = round((dest_x0 + dest_x1 - patch.width) / 2)
    top = round((dest_y0 + dest_y1 - patch.height) / 2)
    left = max(0, min(destination.width - patch.width, left))
    top = max(0, min(destination.height - patch.height, top))
    destination.paste(patch, (left, top))
    return left, top


def _overlay_pair_from_source(
    source: Image.Image,
    destination: Image.Image,
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Overlay both clean-image patches on the opposite bbox, preserving native size."""
    first_at_second = _paste_centered_native_size(source, destination, first, second)
    second_at_first = _paste_centered_native_size(source, destination, second, first)
    return first_at_second, second_at_first


def stable_rng(seed: int, sample_key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{sample_key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_extendable(out_dir: Path, run_config: dict[str, Any], new_limit: int) -> int:
    """Validates an existing artifact set for --extend-existing; returns the old pair count.

    Extension is only legal when everything except the eligible-reference limit is unchanged
    (placement mode, seed, area cutoff, filters, and the bbox-cache fingerprint), the new limit
    is strictly larger (or omitted, meaning every eligible reference), and every previously
    generated image is still on disk. The deterministic per-reference RNG guarantees the
    recomputed prefix matches the existing artifacts, so the already-evaluated first N pairs
    keep their sample keys and pixels.
    """
    config_path, pairs_path, manifest_path = (out_dir / name for name in ("run_config.json", "pairs.json", "manifest.json"))
    if not all(p.is_file() for p in (config_path, pairs_path, manifest_path)):
        raise ValueError(f"Cannot extend incomplete output directory: {out_dir}")
    with config_path.open(encoding="utf-8") as f:
        old_config = json.load(f)
    comparable = lambda cfg: {k: v for k, v in cfg.items() if k != "limit"}
    if comparable(old_config) != comparable(run_config):
        raise ValueError("Existing spatial-swap artifacts do not match current inputs/options")
    old_limit = old_config.get("limit")
    if not isinstance(old_limit, int):
        raise ValueError(
            f"--extend-existing requires the existing run to have an integer limit (found: {old_limit!r}); "
            "an unlimited set already covers every eligible reference"
        )
    if new_limit is not None and (not isinstance(new_limit, int) or new_limit <= old_limit):
        raise ValueError(
            f"--extend-existing requires a --limit larger than the existing one, or no --limit for all "
            f"eligible references (existing: {old_limit}, requested: {new_limit})"
        )
    with pairs_path.open(encoding="utf-8") as f:
        old_pairs = json.load(f)
    if not isinstance(old_pairs, list) or not old_pairs:
        raise ValueError("Existing pairs.json is invalid or empty")
    missing = [p.get("sdg_image") for p in old_pairs if not Path(p.get("sdg_image", "")).is_file()]
    if missing:
        raise ValueError(f"Cannot extend artifacts; {len(missing)} perturbed image(s) are missing")
    new_limit_label = "every eligible reference" if new_limit is None else str(new_limit)
    print(f"[Extend] Verified {len(old_pairs)} existing image(s); extending limit {old_limit} -> {new_limit_label}")
    return len(old_pairs)


def build(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ref_dir, rubrics_dir, out_dir = map(Path, (args.ref_dir, args.rubrics_dir, args.output_dir))
    cache_path = Path(args.bbox_cache)
    for path in (ref_dir, rubrics_dir, cache_path):
        if not path.exists():
            raise FileNotFoundError(f"Input does not exist: {path}")
    if not (0 < args.max_area_fraction <= 1):
        raise ValueError("--max-area-fraction must be in (0, 1]")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    with cache_path.open(encoding="utf-8") as f:
        cache = json.load(f)
    if not isinstance(cache, dict):
        raise ValueError("BBox cache must be a JSON object")

    references = sorted(ref_dir.glob("raw_meta_*/*/reference.jpg"))
    if args.categories:
        references = [p for p in references if p.parent.parent.name.removeprefix("raw_meta_") in args.categories]
    if args.asins:
        references = [p for p in references if p.parent.name in args.asins]
    if not references:
        raise ValueError(f"No reference.jpg files found under {ref_dir} after filters")

    run_config = {
        "placement_mode": "bidirectional_center_overlay_native_size",
        "seed": args.seed,
        "max_area_fraction": args.max_area_fraction,
        "limit": args.limit,
        "categories": sorted(args.categories or []),
        "asins": sorted(args.asins or []),
        "bbox_cache": str(cache_path.resolve()),
        "bbox_cache_sha256": sha256_file(cache_path),
        "rubrics_dir": str(rubrics_dir.resolve()),
    }
    if out_dir.exists() and any(out_dir.iterdir()):
        if args.reuse_existing and args.extend_existing:
            raise ValueError("Use only one of --reuse-existing or --extend-existing")
        if args.reuse_existing:
            config_path = out_dir / "run_config.json"
            pairs_path = out_dir / "pairs.json"
            manifest_path = out_dir / "manifest.json"
            if not all(p.is_file() for p in (config_path, pairs_path, manifest_path)):
                raise ValueError(f"Cannot reuse incomplete output directory: {out_dir}")
            with config_path.open(encoding="utf-8") as f:
                old_config = json.load(f)
            if old_config != run_config:
                raise ValueError("Existing spatial-swap artifacts do not match current inputs/options")
            with pairs_path.open(encoding="utf-8") as f:
                old_pairs = json.load(f)
            with manifest_path.open(encoding="utf-8") as f:
                old_manifest = json.load(f)
            missing = [p.get("sdg_image") for p in old_pairs if not Path(p.get("sdg_image", "")).is_file()]
            if missing:
                raise ValueError(f"Cannot reuse artifacts; {len(missing)} perturbed image(s) are missing")
            if not old_pairs or not isinstance(old_manifest, list):
                raise ValueError("Existing spatial-swap pair/manifest files are invalid or empty")
            print(f"[Reuse] Verified {len(old_pairs)} cached patch-swap image(s) in {out_dir}")
            return old_pairs, old_manifest
        if args.extend_existing:
            # Validation only; the full recomputation below rewrites the metadata and
            # keeps on-disk images for the already-generated prefix (see save loop).
            verify_extendable(out_dir, run_config, args.limit)
        else:
            raise FileExistsError(
                f"Output directory is not empty: {out_dir}. Use --reuse-existing to verify and reuse "
                f"its artifacts, or --extend-existing to append more references."
            )

    pairs: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    # Validate all inputs and prepare images before creating outputs.
    prepared = []
    for ref_path in references:
        if args.limit is not None and len(prepared) >= args.limit:
            break
        category_dir, asin = ref_path.parent.parent.name, ref_path.parent.name
        category = category_dir.removeprefix("raw_meta_")
        rubric_path = rubrics_dir / category_dir / f"{asin}.json"
        if not rubric_path.exists():
            manifest.append({"category": category, "asin": asin, "status": "skipped", "reason": f"missing rubric: {rubric_path}"})
            continue
        rubrics = load_rubrics(rubric_path)
        titles = [str(r["title"]) for r in rubrics]
        rel_path = f"assets/data/amzn/{category_dir}/{asin}/reference.jpg"
        cache_key = evaluator_cache_key(rel_path, titles)
        if cache_key not in cache:
            manifest.append({"category": category, "asin": asin, "status": "skipped", "reason": "reference not found in bbox cache"})
            continue
        with Image.open(ref_path) as opened:
            width, height = opened.size
        candidates = matched_targets(rubrics, cache[cache_key], width, height, args.max_area_fraction)
        rng = stable_rng(args.seed, f"{category}/{asin}")
        rng.shuffle(candidates)
        candidates = candidates[:(len(candidates) // 2) * 2]
        if len(candidates) < 2:
            manifest.append({"category": category, "asin": asin, "status": "skipped", "reason": "fewer than two eligible non-overlapping fine targets"})
            continue
        output_rel = Path(category_dir) / asin / "spatial_overlay.png"
        prepared.append((ref_path, candidates, output_rel, category, asin))

    if not prepared:
        raise ValueError("No references had at least two eligible fine targets; no outputs written")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ref_path, candidates, output_rel, category, asin in prepared:
        with Image.open(ref_path) as opened:
            image = opened.convert("RGB")
        perturbed = image.copy()
        overlays = []
        for i in range(0, len(candidates), 2):
            a, b = candidates[i], candidates[i + 1]
            a_at_b, b_at_a = _overlay_pair_from_source(image, perturbed, a["xyxy"], b["xyxy"])
            overlays.append({
                "target_a": a["title"], "source_bbox_a_xyxy": list(a["xyxy"]),
                "target_b": b["title"], "source_bbox_b_xyxy": list(b["xyxy"]),
                "target_a_overlay_xy_on_b": list(a_at_b),
                "target_b_overlay_xy_on_a": list(b_at_a),
            })
        target_path = out_dir / output_rel
        if args.extend_existing and target_path.is_file():
            # Extension prefix: keep the already-generated (and already-evaluated) PNG as-is.
            pass
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            # PNG preserves decoded reference pixels outside the pasted patch rectangles.
            perturbed.save(target_path)
        image.close()
        perturbed.close()
        sample_key = f"spatial_overlay_{category}_{asin}"
        pairs.append({
            "ref_image": str(ref_path.resolve()), "sdg_image": str(target_path.resolve()),
            "category": category_dir, "asin": asin, "sample_key": sample_key, "rubric_key": asin,
        })
        manifest.append({
            "category": category, "asin": asin, "status": "created",
            "reference": str(ref_path.resolve()), "perturbed": str(target_path.resolve()),
            "seed": args.seed, "max_area_fraction": args.max_area_fraction,
            "placement_mode": "bidirectional_center_overlay_native_size",
            "overlays": overlays,
        })

    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Spatial patch-overlay outputs\n\n"
        "Generated reference-versus-perturbed pairs by overlaying each target patch, at native pixel "
        "size, centered on its paired target bbox. Source details are not removed. See `manifest.json` "
        "for overlay coordinates and `pairs.json` for evaluator inputs.\n\n"
        f"Seed: `{args.seed}`; max target area fraction: `{args.max_area_fraction}`.\n",
        encoding="utf-8",
    )
    return pairs, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", required=True, help="assets/data/amzn reference tree")
    parser.add_argument("--rubrics-dir", required=True, help="Fine-only rubric tree (e.g. assets/rubrics/amzn-fine)")
    parser.add_argument("--bbox-cache", required=True, help="Evaluator bbox cache generated with the same fine-only rubrics")
    parser.add_argument("--output-dir", required=True, help="New, empty destination directory")
    parser.add_argument("--max-area-fraction", type=float, default=0.10, help="Maximum target bbox area / image area")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of eligible references to perturb")
    parser.add_argument("--categories", nargs="*")
    parser.add_argument("--asins", nargs="*")
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse completed outputs only when config and cache fingerprint match")
    parser.add_argument("--extend-existing", action="store_true", help="Extend a completed cache with more references; requires a larger --limit and matching config")
    return parser.parse_args()


def main() -> int:
    try:
        pairs, manifest = build(parse_args())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2
    print(f"Created {len(pairs)} perturbed pairs; skipped {sum(x['status'] == 'skipped' for x in manifest)} references.")
    print(f"Pair list: {Path(pairs[0]['sdg_image']).parents[2] / 'pairs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
