#!/usr/bin/env python3
"""Post-verify saved full-pool occlusion judgments across the three noise rungs."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

import pilot_post_verifier as pilot

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIAGNOSTICS = Path("/dataset/woosung/Dreambench-Meticulous/outputs/bbox_crop_eval/stress-test-fullpool/flux-klein")
DEFAULT_CACHE = DEFAULT_DIAGNOSTICS / "cache_original.json"
DEFAULT_RUBRICS = Path("/dataset/woosung/Dreambench-Meticulous/assets/rubrics/amzn")
DEFAULT_INCLUDE = ROOT / "scripts/evaluation/utils/net-correct-include.json"
RUNG_DIRS = {
    "original": "original",
    "noised-0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}
OCCLUSIONS = (10, 20, 30)
METRIC_TAG = "ours-Qwen3-VL-8B-Instruct"
ZSCORE_K = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def normalize_include_key(value: str) -> str:
    bits = value.split("/")
    if len(bits) != 3 or not all(bits):
        raise ValueError(f"invalid include key (expected category/ASIN/variation): {value!r}")
    return f"raw_meta_{bits[0]}_{bits[1]}_{bits[2]}"


def reconstruct_pair(ref_image, sdg_image, ref_bbox, sdg_bbox, sdg_path, title, percent):
    """Rebuild the reference crop, perturbed SDG crop, and matching SDG context."""
    ref_geometry = pilot.crop_eval.crop_expansion_geometry(ref_image, ref_bbox)
    sdg_geometry = pilot.crop_eval.crop_expansion_geometry(sdg_image, sdg_bbox)
    ref_crop = pilot.crop_eval.extract_context_crop(ref_image, ref_bbox)
    clean_sdg_crop = pilot.crop_eval.extract_context_crop(sdg_image, sdg_bbox)
    perturb = pilot.crop_eval.parse_crop_perturb_spec(f"occl-side-{percent}")
    occluded_sdg_crop = pilot.crop_eval.apply_crop_perturbation(
        clean_sdg_crop, perturb, sdg_bbox, sdg_geometry, sdg_path, title
    )

    x0, y0, x1, y1 = pilot.crop_eval.bbox_in_crop_coords(sdg_bbox, sdg_geometry)
    x0, x1 = max(0, x0), min(clean_sdg_crop.width, x1)
    y0, y1 = max(0, y0), min(clean_sdg_crop.height, y1)
    side = pilot.random.Random(
        pilot.crop_eval.crop_perturb_seed(sdg_path, title, sdg_bbox)
    ).choice(pilot.crop_eval.OCCL_SIDES)
    rect = pilot.crop_eval._occl_side_rect(x0, y0, x1, y1, percent, side)
    if rect is None:
        raise ValueError(f"degenerate occlusion rectangle for {sdg_path}: {title}")

    ox, oy, _, _ = sdg_geometry["box"]
    scale = sdg_geometry["scale"]
    full_rect = (
        max(0, math.floor(ox + rect[0] / scale)),
        max(0, math.floor(oy + rect[1] / scale)),
        min(sdg_image.width - 1, math.ceil(ox + (rect[2] + 1) / scale) - 1),
        min(sdg_image.height - 1, math.ceil(oy + (rect[3] + 1) / scale) - 1),
    )
    full_context = sdg_image.copy()
    ImageDraw.Draw(full_context).rectangle(full_rect, fill=(0, 0, 0))
    metadata = {
        "crop_rect": rect,
        "full_rect": full_rect,
        "side": side,
        "ref_geometry": ref_geometry,
        "sdg_geometry": sdg_geometry,
    }
    return ref_crop, occluded_sdg_crop, full_context, metadata


def matching_box(boxes, title):
    normalized = title.strip().lower()
    for box in boxes:
        if str(box.get("label", "")).strip().lower() == normalized or normalized in str(box.get("description", "")).lower():
            return box
    return None


def effective_ref_bbox(image, bbox):
    """Match evaluator behavior when a reference-side rubric box is absent."""
    return bbox if bbox is not None else [0, 0, image.height, image.width]


def source_file(root: Path, rung: str, percent: int) -> Path:
    return root / RUNG_DIRS[rung] / f"evaluation_results_{METRIC_TAG}_stress-occl-side-{percent}.json"


def load_tasks(args, output_dir: Path, write_outputs: bool = True):
    include_values = json.loads(args.include_file.read_text())
    if not isinstance(include_values, list) or any(not isinstance(x, str) for x in include_values):
        raise ValueError("include file must be a JSON list of string identifiers")
    include_keys = [normalize_include_key(x) for x in include_values]
    if len(set(include_keys)) != len(include_keys):
        raise ValueError("include file contains duplicate normalized sample keys")
    wanted = set(include_keys)
    expected = len(wanted)
    if expected != args.expected_pairs:
        raise ValueError(f"expected {args.expected_pairs} entries, found {expected}")

    rubrics = pilot.crop_eval.load_all_rubrics(args.rubrics_dir)
    detector = pilot.crop_eval.VLMDetector(cache_file=args.cache_file)
    if not detector.cache:
        raise ValueError(f"detection cache is empty or unavailable: {args.cache_file}")

    tasks = []
    manifest = {}
    input_files = {}
    seen_by_cell = {}
    crops_by_cell = {}
    include_lookup = dict(zip(include_keys, include_values))
    for rung, rung_dir in RUNG_DIRS.items():
        for percent in OCCLUSIONS:
            path = source_file(args.diagnostics_root, rung, percent)
            if not path.is_file():
                raise FileNotFoundError(path)
            source = json.loads(path.read_text())
            by_key = {}
            for pair in source.get("pair_details", []):
                key = pair.get("sample_key")
                if key in by_key:
                    raise ValueError(f"duplicate sample_key in {path}: {key}")
                by_key[key] = pair
            missing = wanted - by_key.keys()
            if missing:
                raise ValueError(f"{path} is missing {len(missing)} include entries; first={sorted(missing)[:3]}")
            selected = {key: by_key[key] for key in include_keys}
            seen_by_cell[(rung, percent)] = set(selected)
            input_files[f"{rung}|{percent}"] = str(path)
            cell_start = len(tasks)

            for sample_key in include_keys:
                pair = selected[sample_key]
                ref_path, sdg_path = pair["ref_image"], pair["sdg_image"]
                if not Path(ref_path).is_file() or not Path(sdg_path).is_file():
                    raise FileNotFoundError(f"missing image for {sample_key}: {ref_path} / {sdg_path}")
                category, asin = pair["category"], pair["asin"]
                rubric_list = rubrics.get(f"{category}/{asin}") or rubrics.get(asin)
                if not rubric_list:
                    raise ValueError(f"rubric not found for {category}/{asin}")
                titles = [r["title"] for r in rubric_list if r.get("title")]
                if len(titles) != len(rubric_list):
                    raise ValueError(f"rubric contains untitled entries: {category}/{asin}")
                if len(pair.get("rubric_scores", [])) != len(rubric_list):
                    raise ValueError(f"rubric count mismatch for {sample_key}: diagnostics={len(pair.get('rubric_scores', []))}, rubric={len(rubric_list)}")
                ref_cache_key = detector.get_cache_key(ref_path, titles)
                sdg_cache_key = detector.get_cache_key(sdg_path, titles)
                ref_boxes, sdg_boxes = detector.cache.get(ref_cache_key), detector.cache.get(sdg_cache_key)
                if ref_boxes is None or sdg_boxes is None:
                    raise ValueError(f"missing cached boxes for {sample_key}: ref={ref_boxes is not None}, variation={sdg_boxes is not None}")

                manifest[sample_key] = {
                    "include_key": include_lookup[sample_key],
                    "category": category,
                    "asin": asin,
                    "ref_image": ref_path,
                }
                for rubric_index, entry in enumerate(pair["rubric_scores"]):
                    title = entry["rubric_title"]
                    ref_box = matching_box(ref_boxes, title)
                    sdg_box = matching_box(sdg_boxes, title)
                    missing_in_sdg = bool(entry.get("missing_in_sdg", False))
                    if sdg_box is None and not missing_in_sdg:
                        raise ValueError(f"missing matching box for {sample_key}/{title}: ref={ref_box is not None}, variation={sdg_box is not None}, missing_in_sdg={missing_in_sdg}")
                    if "ours" not in entry.get("scores", {}):
                        raise ValueError(f"missing original ours score for {sample_key}/{title} in {path}")
                    tasks.append({
                        "rung": rung,
                        "condition": f"occl-side-{percent}",
                        "percent": percent,
                        "pair": pair,
                        "sample_key": sample_key,
                        "rubric_index": rubric_index,
                        "entry": entry,
                        "ref_bbox": ref_box["bbox"] if ref_box is not None else None,
                        "sdg_bbox": sdg_box["bbox"] if sdg_box is not None else None,
                        "skip_reason": (
                            "missing_in_sdg: first-stage produced no evaluated variation crop; original score retained"
                            if missing_in_sdg else None
                        ),
                        "source_file": str(path),
                    })
            crops_by_cell[(rung, percent)] = len(tasks) - cell_start

    for cell, keys in seen_by_cell.items():
        if keys != wanted or len(keys) != expected:
            raise ValueError(f"sample set mismatch for {cell}: {len(keys)} != {expected}")
    crop_counts = set(crops_by_cell.values())
    if len(crop_counts) != 1:
        raise ValueError(f"rubric crop count differs across rung-condition cells: {crops_by_cell}")
    crops_per_cell = crop_counts.pop()
    expected_tasks = crops_per_cell * len(RUNG_DIRS) * len(OCCLUSIONS)
    if len(tasks) != expected_tasks:
        raise ValueError(f"expected {expected_tasks} crop tasks, constructed {len(tasks)}")

    metadata = {
        "n_include_entries": expected,
        "n_rubric_crops_per_rung_condition": crops_per_cell,
        "n_rungs": len(RUNG_DIRS),
        "n_occlusion_conditions": len(OCCLUSIONS),
        "expected_output_records": expected_tasks,
        "expected_skipped_missing_in_sdg": sum(task["skip_reason"] is not None for task in tasks),
        "expected_verifier_calls": sum(task["skip_reason"] is None for task in tasks),
    }
    if write_outputs:
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "include_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (output_dir / "source_files.json").write_text(json.dumps(input_files, indent=2) + "\n")
        (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (output_dir / "verifier_prompt.txt").write_text((pilot.ROOT / "prompts/post_verifier_visibility.txt").read_text())
        (output_dir / "README.md").write_text(
        "# Full-pool post-verifier occlusion ladders\n\n"
        f"Included entries: {expected}. Rubric crops per rung-condition: {crops_per_cell}. "
        f"Output rows: {len(tasks)}; expected model calls: {metadata['expected_verifier_calls']}; "
        f"missing-object skips retaining original scores: {metadata['expected_skipped_missing_in_sdg']}.\n\n"
        "Coverage is across three noise rungs and 10%, 20%, 30% occlusion.\n\n"
        f"Diagnostics root: `{args.diagnostics_root}`\n\n"
        f"Detection cache: `{args.cache_file}`\n\n"
        "First-stage MetMag outputs and detections are reused; none were rerun. "
        "Each reference crop is paired with its generated variation crop; the deterministic black strip is reconstructed on the variation crop and in the full variation context. "
        "No DINOv3 is run.\n"
        )
    return tasks, expected


def build_prompt(policy: str, task: dict, ref_crop, changed_crop, full_context):
    pair, entry = task["pair"], task["entry"]
    context = (
        f"Generation instruction: {pilot.SYNTHETIC_PROMPT}\n"
        f"Rubric title: {entry['rubric_title']}\n"
        f"First-stage textual status: {entry.get('status', '')}\n"
        f"Original evidence: {entry.get('visual_evidence', '')}\n"
    )
    prompt = (
        f"<|im_start|>user\n{policy}\n\n{context}Reference crop: "
        "<|vision_start|><|image_pad|><|vision_end|>\nEvaluated crop: "
        "<|vision_start|><|image_pad|><|vision_end|>\nFull evaluated image: "
        "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
    )
    return {"prompt": prompt, "multi_modal_data": {"image": [ref_crop, changed_crop, full_context]}}


def _score_map(rows, metric):
    by_condition = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["rung"], row["sample_key"])
        if "error" in row or row.get("skipped"):
            score = row["original"]["scores"]["ours"]
        else:
            score = row["verifier"]["revised_score"] if metric == "adjusted" else row["original"]["scores"]["ours"]
        by_condition[row["condition"]][row["rung"]].setdefault(row["sample_key"], []).append(float(score))
    aggregated = {}
    for condition, rungs in by_condition.items():
        aggregated[condition] = {
            rung: {key: sum(vals) / len(vals) for key, vals in samples.items()}
            for rung, samples in rungs.items()
        }
    return aggregated


def ladder_metrics(score_map):
    rung_order = tuple(RUNG_DIRS)
    sample_sets = [set(score_map.get(rung, {})) for rung in rung_order]
    common = set.intersection(*sample_sets) if sample_sets else set()
    if not common:
        raise ValueError("no samples have scores on all three rungs")
    values = {
        sample: [round(score_map[rung][sample], 4) for rung in rung_order]
        for sample in sorted(common)
    }
    flat = [score for seq in values.values() for score in seq]
    sigma = float(np.std(flat, ddof=1)) if len(flat) > 1 else 1.0
    if sigma == 0 or math.isnan(sigma):
        sigma = 1.0
    comparisons = []
    for seq in values.values():
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                comparisons.append((seq[i], seq[j]))
    total = len(comparisons)
    concordant = sum(a > b for a, b in comparisons)
    ties = sum(a == b for a, b in comparisons)
    curve = []
    for k in ZSCORE_K:
        curve.append(100.0 * sum(a > b and (a - b) >= k * sigma for a, b in comparisons) / total)
    auc_z = float(np.trapezoid(curve, ZSCORE_K) if hasattr(np, "trapezoid") else np.trapz(curve, ZSCORE_K))
    return {
        "samples": len(common),
        "comparisons": total,
        "sigma": sigma,
        "pairwise_accuracy_pct": 100.0 * concordant / total,
        "tie_rate_pct": 100.0 * ties / total,
        "auc_z": auc_z,
        "zscore_curve": [[k, y] for k, y in zip(ZSCORE_K, curve)],
    }


def write_summary(output_dir: Path, expected: int):
    verdict_path = output_dir / "verdicts.jsonl"
    rows = [json.loads(line) for line in verdict_path.read_text().splitlines() if line.strip()]
    metadata = json.loads((output_dir / "run_metadata.json").read_text())
    required = metadata["expected_output_records"]
    unique_task_ids = {(r["rung"], r["condition"], r["sample_key"], r["rubric_index"]) for r in rows}
    if len(rows) != required or len(unique_task_ids) != required:
        raise ValueError(f"verdict coverage mismatch: rows={len(rows)}, unique={len(unique_task_ids)}, expected={required}")

    raw_by_condition, adjusted_by_condition = _score_map(rows, "raw"), _score_map(rows, "adjusted")
    summary = {
        "n_include_entries": expected,
        "n_rubric_crops_per_rung_condition": metadata["n_rubric_crops_per_rung_condition"],
        "n_output_records": len(rows),
        "n_verifier_calls": metadata["expected_verifier_calls"],
        "n_skipped_missing_in_sdg": metadata["expected_skipped_missing_in_sdg"],
        "parse_failures": sum("error" in row for row in rows),
        "generation_error_findings": {},
        "uncertain_cases": {},
        "uncertain_findings": {},
        "conditions": {},
    }
    lines = [
        "# Full-pool post-verifier occlusion ladder results", "",
        f"Entries: {expected}; crops per rung-condition: {metadata['n_rubric_crops_per_rung_condition']}; verifier outputs: {len(rows)}.",
        "PairAcc, tie rate, and AUC-z use the repository's three-rung order (original → 0.625x → 0.25x), with per-sample scores rounded to four decimals.",
        "Generation-error findings are not automatically labeled false positives because inputs are real generated variations.", "",
        "| Occlusion | Raw PairAcc | Verifier PairAcc | Δ pp | Raw tie rate | Verifier tie rate | Δ pp | Raw AUC-z | Verifier AUC-z | Δ AUC-z | Gen-error findings | Missing skips | Parse failures | Uncertain cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for percent in OCCLUSIONS:
        condition = f"occl-side-{percent}"
        raw = ladder_metrics(raw_by_condition[condition])
        adjusted = ladder_metrics(adjusted_by_condition[condition])
        condition_rows = [r for r in rows if r["condition"] == condition]
        errors = sum(
            any(f["verdict"] == "generation_error" for f in r.get("verifier", {}).get("findings", []))
            for r in condition_rows
        )
        uncertain_cases = sum(r.get("verifier", {}).get("uncertain", False) for r in condition_rows)
        uncertain_findings = sum(
            f["verdict"] == "uncertain"
            for r in condition_rows for f in r.get("verifier", {}).get("findings", [])
        )
        failures = sum("error" in r for r in condition_rows)
        missing_skips = sum(bool(r.get("skipped")) for r in condition_rows)
        summary["generation_error_findings"][condition] = errors
        summary["uncertain_cases"][condition] = uncertain_cases
        summary["uncertain_findings"][condition] = uncertain_findings
        summary["conditions"][condition] = {
            "raw": raw,
            "adjusted": adjusted,
            "delta": {
                "pairwise_accuracy_pp": adjusted["pairwise_accuracy_pct"] - raw["pairwise_accuracy_pct"],
                "tie_rate_pp": adjusted["tie_rate_pct"] - raw["tie_rate_pct"],
                "auc_z": adjusted["auc_z"] - raw["auc_z"],
            },
            "generation_error_finding_crops": errors,
            "missing_in_sdg_skips": missing_skips,
            "uncertain_cases": uncertain_cases,
            "uncertain_findings": uncertain_findings,
            "parse_failures": failures,
        }
        lines.append(
            f"| {condition} | {raw['pairwise_accuracy_pct']:.2f}% | {adjusted['pairwise_accuracy_pct']:.2f}% | "
            f"{adjusted['pairwise_accuracy_pct']-raw['pairwise_accuracy_pct']:+.2f} | "
            f"{raw['tie_rate_pct']:.2f}% | {adjusted['tie_rate_pct']:.2f}% | {adjusted['tie_rate_pct']-raw['tie_rate_pct']:+.2f} | "
            f"{raw['auc_z']:.4f} | {adjusted['auc_z']:.4f} | {adjusted['auc_z']-raw['auc_z']:+.4f} | "
            f"{errors} | {missing_skips} | {failures} | {uncertain_cases} |"
        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (output_dir / "verifier_score_maps.json").write_text(json.dumps({
        "raw": raw_by_condition,
        "adjusted": adjusted_by_condition,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-file", type=Path, default=DEFAULT_INCLUDE)
    parser.add_argument("--diagnostics-root", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--rubrics-dir", type=Path, default=DEFAULT_RUBRICS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=("/dataset/kwon/model/Qwen3-VL-8B-Instruct"
                                            if Path("/dataset/kwon/model/Qwen3-VL-8B-Instruct").is_dir()
                                            else "Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected-pairs", type=int, default=555)
    parser.add_argument("--preflight-only", action="store_true",
                        help="validate inputs and counts without creating outputs or loading the model")
    args = parser.parse_args()
    if not args.include_file.is_file():
        raise FileNotFoundError(args.include_file)
    output_dir = args.output_dir
    tasks, expected = load_tasks(args, output_dir, write_outputs=not args.preflight_only)
    if args.preflight_only:
        model_calls = sum(task["skip_reason"] is None for task in tasks)
        print(f"Preflight OK: {expected} entries, {len(tasks)} rubric rows, {model_calls} verifier calls")
        return
    to_judge = [task for task in tasks if task["skip_reason"] is None]

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.85,
              max_model_len=16384, limit_mm_per_prompt={"image": 3})
    sampling = SamplingParams(temperature=0, max_tokens=320)
    policy = (pilot.ROOT / "prompts/post_verifier_visibility.txt").read_text()
    verdict_file = output_dir / "verdicts.jsonl"
    with verdict_file.open("w") as out:
        for task in tasks:
            if task["skip_reason"] is not None:
                entry = task["entry"]
                out.write(json.dumps({
                    "rung": task["rung"], "condition": task["condition"],
                    "sample_key": task["sample_key"], "rubric_index": task["rubric_index"],
                    "rubric_title": entry["rubric_title"], "reference_image": task["pair"]["ref_image"],
                    "variation_image": task["pair"]["sdg_image"], "ref_bbox": task["ref_bbox"],
                    "sdg_bbox": None, "source_file": task["source_file"], "original": entry,
                    "skipped": True, "skip_reason": task["skip_reason"],
                }, ensure_ascii=False) + "\n")
        out.flush()
        for start in tqdm(range(0, len(to_judge), args.batch_size), desc="Full-pool verifier", unit="batch"):
            batch = to_judge[start:start + args.batch_size]
            inputs, metadata = [], []
            image_cache = {}
            for task in batch:
                pair = task["pair"]
                for image_path in (pair["ref_image"], pair["sdg_image"]):
                    if image_path not in image_cache:
                        with Image.open(image_path) as im:
                            image_cache[image_path] = im.convert("RGB").copy()
                ref_image, sdg_image = image_cache[pair["ref_image"]], image_cache[pair["sdg_image"]]
                ref_bbox = effective_ref_bbox(ref_image, task["ref_bbox"])
                ref_crop, changed, full_context, geometry = reconstruct_pair(
                    ref_image, sdg_image, ref_bbox, task["sdg_bbox"],
                    pair["sdg_image"], task["entry"]["rubric_title"], task["percent"]
                )
                geometry["reference_bbox_fallback"] = task["ref_bbox"] is None
                inputs.append(build_prompt(policy, task, ref_crop, changed, full_context))
                metadata.append(geometry)
            results = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            for task, geometry, result in zip(batch, metadata, results):
                pair, entry = task["pair"], task["entry"]
                raw_response = result.outputs[0].text
                record = {
                    "rung": task["rung"],
                    "condition": task["condition"],
                    "sample_key": task["sample_key"],
                    "rubric_index": task["rubric_index"],
                    "rubric_title": entry["rubric_title"],
                    "reference_image": pair["ref_image"],
                    "variation_image": pair["sdg_image"],
                    "ref_bbox": task["ref_bbox"],
                    "effective_ref_bbox": ref_bbox,
                    "sdg_bbox": task["sdg_bbox"],
                    "synthetic_generation_prompt": pilot.SYNTHETIC_PROMPT,
                    "source_file": task["source_file"],
                    "original": entry,
                    "geometry": geometry,
                    "raw_response": raw_response,
                }
                try:
                    record["verifier"] = pilot.parse_response(
                        raw_response, entry["scores"]["ours"], entry.get("status", ""), entry["rubric_title"]
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    record["error"] = str(exc)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Verified {min(start + len(batch), len(to_judge))}/{len(to_judge)} model calls", flush=True)
    write_summary(output_dir, expected)
    print(f"Wrote summary under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
