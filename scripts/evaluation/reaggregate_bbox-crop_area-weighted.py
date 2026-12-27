#!/usr/bin/env python3
"""
Re-aggregate existing bbox-crop evaluation results with AREA-WEIGHTED aggregation
================================================================================
CPU-only post-processor: recomputes the area-weighted aggregation for bbox-crop
evaluation runs that were executed with uniform (per-rubric mean) aggregation,
WITHOUT any GPU re-scoring.

How it works
------------
1. Discovers `outputs/bbox_crop_eval/<benchmark>/<model>/<variant>/<diagnostics_name>`
   files (the per-metric diagnostics written by the bbox-crop pipeline).
2. For every pair in `pair_details`, resolves the rubric set exactly like the
   evaluation pipeline does (`rubrics_map[f"{category}/{asin}"]` ->
   `rubrics_map[asin]` -> default single "main object" rubric) and REQUIRES the
   resolved rubric count to match the persisted `rubric_scores` count.
3. Recovers the per-crop weight from the bbox detection cache, using the very
   same cache keys (`VLMDetector.get_cache_key`) and the very same rubric ->
   bbox matching rule the evaluation pipeline used:
       weight      = (x2 - x1) * (y2 - y1)   with bbox = [y1, x1, y2, x2]
                     (fallback: reference image width * height)
       weight_basis= "ref_bbox" | "full_image"
   The SDG bbox never influences the weight; `missing_in_sdg` entries are
   weighted the same way (they simply carry score 0.0).
4. Aggregates with the pipeline's Section 4 rules:
       per pair : sum(w_i * s_i) / sum(w_i), fallback sum(s_i) / n_rubrics
       global   : sum(w_i * s_i) / sum(w_i), fallback sum(s_i) / n_entries
5. Writes (a) a diagnostics JSON with the same shape the pipeline writes plus
   `weight` / `weight_basis` per rubric entry and `"aggregation":
   "area-weighted"`, and (b) a flat rating JSON `{sample_key: round(score, 6)}`.

Notes
-----
* Weights are metric-independent: the recovered weight is applied to every
  metric key present in a rubric entry's `scores`.
* `mean_scores` / `aggregated_scores` are keyed by metric name (exactly what
  `run_bbox_crop_evaluation` returns); the tag-aware name lives in `metric`.
* No GPU, no model download, no vLLM/Transformers engine init: the detection
  engine of `VLMDetector` is lazy and is never triggered here.
* Everything is imported from the evaluation module itself (rubrics loader,
  cache-key logic, output-tag helper) so this tool can never drift from it.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PIPELINE_MODULE_NAME = "evaluate_bbox-crop_area-weighted.py"
DEFAULT_RUBRIC: List[Dict[str, str]] = [{"title": "main object", "description": "primary subject"}]
DIAGNOSTICS_PREFIX = "evaluation_results_"
DIAGNOSTICS_SUFFIX = ".json"


# ==============================================================================
# Pipeline module loading (hyphen/underscore filename is not importable directly)
# ==============================================================================

def load_pipeline_module() -> Any:
    module_path = Path(__file__).resolve().parent / PIPELINE_MODULE_NAME
    if not module_path.exists():
        raise FileNotFoundError(f"Evaluation pipeline not found next to this script: {module_path}")
    spec = importlib.util.spec_from_file_location("omp_reaggregate_bbox_crop_pipeline", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ==============================================================================
# Helpers mirroring the evaluation pipeline
# ==============================================================================

def resolve_rubrics(rubrics_map: Dict[str, List[Dict[str, str]]], pair: Dict[str, Any]) -> List[Dict[str, str]]:
    """Same lookup chain the pipeline uses per pair (category/asin -> asin -> default)."""
    category = pair.get("category", "")
    asin = pair.get("asin", "")
    return (
        rubrics_map.get(f"{category}/{asin}")
        or rubrics_map.get(asin)
        or list(DEFAULT_RUBRIC)
    )


def rubric_titles(rubrics: List[Dict[str, str]]) -> List[str]:
    """Pipeline-side cache-key titles: only entries that actually carry a 'title'."""
    return [r["title"] for r in rubrics if "title" in r]


def match_ref_box(boxes: List[Dict[str, Any]], rubric_title: str) -> Optional[Dict[str, Any]]:
    """First cache box whose label equals the rubric title or whose description contains it."""
    r_title = (rubric_title or "").strip().lower()
    if not boxes:
        return None
    for b in boxes:
        label = (b.get("label", "") or "").strip().lower()
        description = (b.get("description", "") or "").lower()
        if label == r_title or r_title in description:
            return b
    return None


def full_image_area(ref_image: str, size_cache: Dict[str, float]) -> float:
    """width * height of the reference image (PIL size is (width, height))."""
    key = str(ref_image)
    if key not in size_cache:
        with Image.open(key) as img:
            width, height = img.size
        size_cache[key] = float(width * height)
    return size_cache[key]


def entry_weight(ref_image: str, boxes: List[Dict[str, Any]], rubric_title: str,
                 size_cache: Dict[str, float]) -> Tuple[float, str]:
    """(weight, weight_basis) for one rubric crop, identical to the pipeline's rule."""
    matched = match_ref_box(boxes, rubric_title)
    if matched is not None:
        bbox = matched.get("bbox")
        if bbox is None or len(bbox) != 4:
            raise ValueError(f"Malformed ref bbox {bbox!r} for rubric {rubric_title!r} of {ref_image}")
        w_y1, w_x1, w_y2, w_x2 = bbox
        return float((w_x2 - w_x1) * (w_y2 - w_y1)), "ref_bbox"
    return full_image_area(ref_image, size_cache), "full_image"


def derive_output_tag(source_tag: str, suffix: str, get_metric_output_tag) -> str:
    """Tag-suffix composition identical to get_metric_output_tag for 'ours-<model>' tags."""
    import re

    match = re.fullmatch(r"ours(?:-(?P<model>.+?))?(_image-reversed)?", source_tag)
    if match:
        return get_metric_output_tag(
            "ours",
            judge_model=match.group("model"),
            reverse_image_order=bool(match.group(2)),
            output_tag_suffix=suffix,
        )
    return f"{source_tag}{suffix if suffix.startswith(('_', '-')) else '_' + suffix}"


def source_tag_from_name(diagnostics_name: str) -> str:
    if not diagnostics_name.startswith(DIAGNOSTICS_PREFIX) or not diagnostics_name.endswith(DIAGNOSTICS_SUFFIX):
        raise ValueError(
            f"--diagnostics_name must look like '{DIAGNOSTICS_PREFIX}<tag>{DIAGNOSTICS_SUFFIX}', got {diagnostics_name!r}"
        )
    return diagnostics_name[len(DIAGNOSTICS_PREFIX):-len(DIAGNOSTICS_SUFFIX)]


# ==============================================================================
# Aggregation (Section 4 of the evaluation pipeline)
# ==============================================================================

def aggregate_with_weights(pair_details: List[Dict[str, Any]],
                           weights: List[List[float]]) -> Tuple[List[Dict[str, Any]], Dict[str, float], List[str]]:
    """Per-pair and global area-weighted means with the pipeline's uniform fallbacks.

    `weights[i][j]` is the recovered area weight of rubric entry j of pair i.
    """
    metric_keys: List[str] = []
    for pair in pair_details:
        for entry in pair.get("rubric_scores", []):
            for metric_name in entry.get("scores", {}):
                if metric_name not in metric_keys:
                    metric_keys.append(metric_name)

    total_entries = 0
    total_weight = 0.0
    weighted_totals = {m: 0.0 for m in metric_keys}
    uniform_totals = {m: 0.0 for m in metric_keys}

    for pair, pair_weights in zip(pair_details, weights):
        entries = pair.get("rubric_scores", [])
        n_rubrics = len(entries)
        pair_weight_sum = 0.0
        pair_weighted = {m: 0.0 for m in metric_keys}
        pair_uniform = {m: 0.0 for m in metric_keys}

        for entry, weight in zip(entries, pair_weights):
            total_entries += 1
            total_weight += weight
            pair_weight_sum += weight
            for metric_name in metric_keys:
                score = float(entry.get("scores", {}).get(metric_name, 0.0))
                pair_weighted[metric_name] += weight * score
                pair_uniform[metric_name] += score
                weighted_totals[metric_name] += weight * score
                uniform_totals[metric_name] += score

        pair["aggregated_scores"] = {
            m: (pair_weighted[m] / pair_weight_sum) if pair_weight_sum > 0 else (pair_uniform[m] / max(1, n_rubrics))
            for m in metric_keys
        }

    mean_scores = {
        m: (weighted_totals[m] / total_weight) if total_weight > 0 else (uniform_totals[m] / max(1, total_entries))
        for m in metric_keys
    }
    return pair_details, mean_scores, metric_keys


# ==============================================================================
# Per-file processing
# ==============================================================================

class SkipFile(Exception):
    pass


def process_file(diagnostics_path: Path, args: argparse.Namespace, rubrics_map: Dict[str, List[Dict[str, str]]],
                 detector: Any, pipeline: Any) -> Optional[Dict[str, Any]]:
    """Recompute weights + area-weighted aggregation for one diagnostics file.

    Returns a report dict, or None when --dry_run (nothing was written).
    Raises SkipFile when the file cannot be processed.
    """
    source_tag = source_tag_from_name(args.diagnostics_name)
    new_tag = derive_output_tag(source_tag, args.suffix, pipeline.get_metric_output_tag)

    with open(diagnostics_path, "r", encoding="utf-8") as f:
        diagnostics = json.load(f)

    pair_details = diagnostics.get("pair_details")
    if not isinstance(diagnostics, dict) or not pair_details:
        raise SkipFile(f"{diagnostics_path.name}: no pair_details to re-aggregate")

    # --- resolve rubrics (must match the persisted per-pair rubric count) ---
    resolved: List[Tuple[Dict[str, Any], List[Dict[str, str]]]] = []
    for pair in pair_details:
        rubrics = resolve_rubrics(rubrics_map, pair)
        persisted = pair.get("rubric_scores") or []
        if len(persisted) != len(rubrics):
            raise SkipFile(
                f"SKIPPED_RUBRIC_MISMATCH: {diagnostics_path.name} pair {pair.get('sample_key')!r} "
                f"has {len(persisted)} rubric_scores but {len(rubrics)} rubrics resolved"
            )
        resolved.append((pair, rubrics))

    # --- recover weights from the bbox detection cache ---
    size_cache: Dict[str, float] = {}
    new_pair_details: List[Dict[str, Any]] = []
    weights: List[List[float]] = []
    n_ref_bbox = 0
    n_full_image = 0
    n_cache_misses = 0

    for pair, rubrics in resolved:
        ref_image = pair.get("ref_image")
        if not ref_image:
            raise SkipFile(f"{diagnostics_path.name}: pair {pair.get('sample_key')!r} has no ref_image")

        cache_key = detector.get_cache_key(ref_image, rubric_titles(rubrics))
        if cache_key in detector.cache:
            boxes = detector.cache[cache_key] or []
        else:
            boxes = []
            n_cache_misses += 1

        pair_out = {k: v for k, v in pair.items() if k not in ("aggregated_scores", "rubric_scores")}
        pair_out["rubric_scores"] = []
        pair_weights: List[float] = []

        for entry, rubric in zip(pair["rubric_scores"], rubrics):
            weight, basis = entry_weight(ref_image, boxes, rubric.get("title", ""), size_cache)
            pair_weights.append(weight)
            if basis == "ref_bbox":
                n_ref_bbox += 1
            else:
                n_full_image += 1
            entry_out = dict(entry)
            entry_out["weight"] = weight
            entry_out["weight_basis"] = basis
            pair_out["rubric_scores"].append(entry_out)

        new_pair_details.append(pair_out)
        weights.append(pair_weights)

    # --- area-weighted aggregation ---
    new_pair_details, mean_scores, metric_keys = aggregate_with_weights(new_pair_details, weights)

    total_entries = sum(len(p.get("rubric_scores", [])) for p in new_pair_details)
    out_diagnostics = {
        "metric": new_tag,
        "total_pairs": len(new_pair_details),
        "total_crop_evaluations": total_entries,
        "mean_scores": mean_scores,
        "aggregation": "area-weighted",
        "pair_details": new_pair_details,
    }

    # --- flat rating file ({sample_key: round(score, 6)}) ---
    if len(metric_keys) == 1:
        only_metric = metric_keys[0]
        ratings = {p["sample_key"]: round(float(p["aggregated_scores"][only_metric]), 6) for p in new_pair_details}
    elif metric_keys:
        print(f"[Warning] {len(metric_keys)} metric keys present; writing nested rating values {metric_keys}")
        ratings = {
            p["sample_key"]: {m: round(float(p["aggregated_scores"][m]), 6) for m in metric_keys}
            for p in new_pair_details
        }
    else:
        raise SkipFile(f"{diagnostics_path.name}: no metric scores found in rubric entries")

    diag_out = diagnostics_path.parent / f"{DIAGNOSTICS_PREFIX}{new_tag}{DIAGNOSTICS_SUFFIX}"
    rating_dir = Path(args.rating_root) / args.benchmark / args.model / diagnostics_path.parent.name
    rating_out = rating_dir / f"{new_tag}_bbox-crop_results.json"

    if not args.dry_run:
        if not args.overwrite:
            existing = [p for p in (diag_out, rating_out) if p.exists()]
            if existing:
                raise SkipFile(
                    "SKIPPED_EXISTS: " + ", ".join(str(p) for p in existing) + " (pass --overwrite to replace)"
                )
        diag_out.parent.mkdir(parents=True, exist_ok=True)
        with open(diag_out, "w", encoding="utf-8") as f:
            json.dump(out_diagnostics, f, indent=2)
        print(f"[Diagnostics] {diag_out}")

        rating_dir.mkdir(parents=True, exist_ok=True)
        with open(rating_out, "w", encoding="utf-8") as f:
            json.dump(ratings, f, indent=4)
        print(f"[Rating] {rating_out}")
    else:
        print(f"[DryRun] would write diagnostics -> {diag_out}")
        print(f"[DryRun] would write rating     -> {rating_out}")

    report = {
        "variant": diagnostics_path.parent.name,
        "source": diagnostics_path,
        "diagnostics_out": diag_out,
        "rating_out": rating_out,
        "pairs": len(new_pair_details),
        "rubric_entries": total_entries,
        "ref_bbox": n_ref_bbox,
        "full_image": n_full_image,
        "cache_misses": n_cache_misses,
        "metrics": metric_keys,
        "mean_scores": mean_scores,
        "ratings": ratings,
        "dry_run": args.dry_run,
    }

    print(f"[Summary] variant={report['variant']} pairs={report['pairs']} rubric_entries={report['rubric_entries']} "
          f"ref_bbox_weights={report['ref_bbox']} full_image_weights={report['full_image']} "
          f"cache_misses={report['cache_misses']} metrics={report['metrics']}")
    print(f"[Summary] area-weighted mean_scores={ {k: round(v, 6) for k, v in report['mean_scores'].items()} }")
    return report if not args.dry_run else None


# ==============================================================================
# CLI
# ==============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CPU-only re-aggregation of bbox-crop evaluation results with area weighting.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--eval_root", type=str, default="outputs/bbox_crop_eval",
                        help="Root of bbox-crop evaluation outputs")
    parser.add_argument("--rating_root", type=str, default="rating",
                        help="Root of flat rating outputs")
    parser.add_argument("--benchmark", type=str, default="amzn_distorted", help="Benchmark sub-directory")
    parser.add_argument("--model", type=str, default="flux-klein", help="Model sub-directory")
    parser.add_argument("--diagnostics_name", type=str, default="evaluation_results_ours-Qwen3-VL-8B-Instruct.json",
                        help="Diagnostics file name to look for in every variant dir")
    parser.add_argument("--rubrics_dir", type=str, default="assets/rubrics/amzn",
                        help="Rubrics directory (same loader as the pipeline)")
    parser.add_argument("--suffix", type=str, default="area-weighted",
                        help="Tag suffix appended to the source tag for new outputs")
    parser.add_argument("--cache_file", type=str, default="",
                        help="bbox detection cache JSON (default: <eval_root>/<benchmark>/<model>/bbox_detections_cache.json)")
    parser.add_argument("--dry_run", action="store_true", help="Report everything, write nothing")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing existing *{suffix} outputs (default: refuse and skip)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    pipeline = load_pipeline_module()

    eval_root = Path(args.eval_root)
    model_dir = eval_root / args.benchmark / args.model
    if not model_dir.is_dir():
        print(f"[Error] Model directory not found: {model_dir}")
        return 1

    try:
        source_tag = source_tag_from_name(args.diagnostics_name)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 1
    new_tag = derive_output_tag(source_tag, args.suffix, pipeline.get_metric_output_tag)

    cache_file = Path(args.cache_file) if args.cache_file else model_dir / "bbox_detections_cache.json"
    rubrics_map = pipeline.load_all_rubrics(args.rubrics_dir)
    print(f"[Config] rubrics loaded: {len(rubrics_map)} sets from {args.rubrics_dir}")

    detector = pipeline.VLMDetector(model_name="unused", cache_file=cache_file)
    if not detector.cache:
        print(f"[Warning] bbox cache empty or missing ({cache_file}); all crops fall back to full-image weights")

    variant_files: List[Path] = []
    for child in sorted(model_dir.iterdir()):
        if child.is_dir() and (child / args.diagnostics_name).is_file():
            variant_files.append(child / args.diagnostics_name)

    print(f"[Discovery] eval_root={eval_root} benchmark={args.benchmark} model={args.model} "
          f"diagnostics={args.diagnostics_name}")
    print(f"[Discovery] source_tag={source_tag} -> new_tag={new_tag}")
    print(f"[Discovery] cache_file={cache_file} entries={len(detector.cache)}")
    print(f"[Discovery] files found: {len(variant_files)}")
    print(f"[Mode] {'DRY RUN (nothing will be written)' if args.dry_run else 'WRITE (overwrite=%s)' % args.overwrite}")

    reports: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []
    for diagnostics_path in variant_files:
        try:
            report = process_file(diagnostics_path, args, rubrics_map, detector, pipeline)
        except SkipFile as exc:
            reason = str(exc)
            print(f"[Skip] {reason}")
            skipped.append((diagnostics_path.parent.name, reason))
            continue
        except Exception as exc:  # keep the batch going, report the failure
            print(f"[Error] {diagnostics_path}: {type(exc).__name__}: {exc}")
            skipped.append((diagnostics_path.parent.name, f"ERROR: {type(exc).__name__}: {exc}"))
            continue
        if report is not None:
            reports.append(report)

    total_cache_misses = sum(r["cache_misses"] for r in reports)
    print("\n=======================================================")
    print("        AREA-WEIGHTED RE-AGGREGATION SUMMARY          ")
    print("=======================================================")
    print(f"Files found      : {len(variant_files)}")
    print(f"Files processed  : {len(reports)}")
    print(f"Files skipped    : {len(skipped)}")
    for variant, reason in skipped:
        print(f"  - {variant}: {reason}")
    if args.dry_run:
        print(f"Would process    : {len(variant_files) - len(skipped)}")
    print(f"Cache misses     : {total_cache_misses}")
    print("-------------------------------------------------------")
    for report in reports:
        means = {k: round(v, 6) for k, v in report["mean_scores"].items()}
        print(f"[{report['variant']}] pairs={report['pairs']} crops={report['rubric_entries']} "
              f"ref_bbox={report['ref_bbox']} full_image={report['full_image']} "
              f"cache_misses={report['cache_misses']} mean={means}")
        print(f"    diagnostics -> {report['diagnostics_out']}")
        print(f"    rating      -> {report['rating_out']}")
    print("=======================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
