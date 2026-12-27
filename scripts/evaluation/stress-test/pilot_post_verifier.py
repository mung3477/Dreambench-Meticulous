#!/usr/bin/env python3
"""Verify saved reference-reference pilot judgments with crop-consistent context."""
import argparse
import importlib.util
import json
import math
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("crop_eval", ROOT / "scripts/evaluation/evaluate_bbox-crop_efficient.py")
crop_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(crop_eval)
SYNTHETIC_PROMPT = ("Create a product image matching the reference. A small black rectangular "
                    "object may cover part of the product; preserve the product's visible details.")
FINDINGS = {"excused_unobservable", "generation_error", "uncertain", "visible_match"}
TEXT_GRADES = {"Very Poor", "Poor", "Fair", "Good", "Excellent", "Uncertain"}


def reconstruct(image, bbox, image_path, title, percent):
    """Recreate the original crop and project its exact rectangle to source pixels."""
    geometry = crop_eval.crop_expansion_geometry(image, bbox)
    clean = crop_eval.extract_context_crop(image, bbox)
    perturb = crop_eval.parse_crop_perturb_spec(f"occl-side-{percent}")
    occluded = crop_eval.apply_crop_perturbation(clean, perturb, bbox, geometry, image_path, title)
    x0, y0, x1, y1 = crop_eval.bbox_in_crop_coords(bbox, geometry)
    x0, x1 = max(0, x0), min(clean.width, x1)
    y0, y1 = max(0, y0), min(clean.height, y1)
    side = random.Random(crop_eval.crop_perturb_seed(image_path, title, bbox)).choice(crop_eval.OCCL_SIDES)
    rect = crop_eval._occl_side_rect(x0, y0, x1, y1, percent, side)
    if rect is None:
        raise ValueError("degenerate occlusion rectangle")
    ox, oy, _, _ = geometry["box"]
    scale = geometry["scale"]
    # Rectangles have inclusive upper bounds; map their pixel edges to source coordinates.
    full_rect = (max(0, math.floor(ox + rect[0] / scale)),
                 max(0, math.floor(oy + rect[1] / scale)),
                 min(image.width - 1, math.ceil(ox + (rect[2] + 1) / scale) - 1),
                 min(image.height - 1, math.ceil(oy + (rect[3] + 1) / scale) - 1))
    context = image.copy()
    ImageDraw.Draw(context).rectangle(full_rect, fill=(0, 0, 0))
    return clean, occluded, context, {"crop_rect": rect, "full_rect": full_rect, "geometry": geometry, "side": side}


def parse_response(text, original, original_status, expected_title):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON array")
    raw = json.loads(text[start:end + 1])
    if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], dict):
        raise ValueError("expected a one-element JSON array of result objects")
    data = raw[0]
    if set(data) != {"title", "findings", "status", "visual_evidence"}:
        raise ValueError("unexpected or missing response fields; numeric score output is prohibited")
    findings = data.get("findings")
    if not isinstance(findings, list) or not findings:
        raise ValueError("missing findings")
    if any(not isinstance(f, dict) or set(f) != {"detail", "verdict", "evidence"} or
           f.get("verdict") not in FINDINGS or not f.get("evidence") or not f.get("detail")
           for f in findings):
        raise ValueError("invalid finding or missing evidence")
    if data.get("status") not in TEXT_GRADES or not isinstance(data.get("visual_evidence"), str):
        raise ValueError("invalid textual status or evidence")
    if not isinstance(data.get("title"), str):
        raise ValueError("title must be text")
    if not data["title"].strip():
        raise ValueError("title must not be empty")
    if data["title"].strip() != expected_title.strip():
        raise ValueError("response title does not match rubric title")
    if data["status"] == "Uncertain":
        revised = original
        score_source = "original_retained_uncertain"
    else:
        grade_value = crop_eval.FIVE_LEVEL_SCORES[data["status"]]
        revised = grade_value / 4.0
        score_source = "rule_mapped_textual_status"
    data["revised_score"] = revised
    data["score_source"] = score_source
    data["uncertain"] = data["status"] == "Uncertain"
    if any(f["verdict"] == "uncertain" for f in findings):
        data["has_uncertain_finding"] = True
    data["original_status"] = original_status
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rubrics-dir", type=Path, required=True)
    parser.add_argument("--model", default=("/dataset/kwon/model/Qwen3-VL-8B-Instruct"
                                            if Path("/dataset/kwon/model/Qwen3-VL-8B-Instruct").is_dir()
                                            else "Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected-pairs", type=int, default=5)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "README.md").write_text(
        "# Post-verifier reference–reference pilot\n\n"
        f"Source: {args.input_dir}\n\nModel: {args.model}\n\n"
        f"Rubrics: {args.rubrics_dir}\n\nBatch size: {args.batch_size}\n\n"
        "Instructions: prompts/post_verifier_visibility.txt. "
        "The generation prompt is synthetic; no real SDG image is evaluated. "
        "Each JSONL record contains its input provenance, original verdict and raw and parsed verifier output.\n"
    )
    policy = (ROOT / "prompts/post_verifier_visibility.txt").read_text()
    (args.output_dir / "verifier_prompt.txt").write_text(policy)
    rubrics = crop_eval.load_all_rubrics(args.rubrics_dir)
    detector = crop_eval.VLMDetector(cache_file=args.input_dir / "cache_original.json")
    tasks = []
    expected_keys = None
    for percent in (10, 20, 30):
        filename = f"evaluation_results_ours-Qwen3-VL-8B-Instruct_ref-ref-occl-side-{percent}.json"
        source = json.loads((args.input_dir / filename).read_text())
        keys = [pair["sample_key"] for pair in source["pair_details"]]
        if len(keys) != args.expected_pairs or len(set(keys)) != args.expected_pairs:
            raise ValueError(f"{filename}: expected {args.expected_pairs} distinct pairs, got {len(keys)}")
        if expected_keys is None:
            expected_keys = set(keys)
        elif set(keys) != expected_keys:
            raise ValueError(f"{filename}: sample keys differ across occlusion levels")
        for pair in source["pair_details"]:
            ref_path = pair["ref_image"]
            rub = rubrics.get(f'{pair["category"]}/{pair["asin"]}') or rubrics[pair["asin"]]
            boxes = detector.cache.get(detector.get_cache_key(ref_path, [r["title"] for r in rub if "title" in r]))
            if boxes is None:
                raise ValueError(f"missing cache: {ref_path}")
            for idx, entry in enumerate(pair["rubric_scores"]):
                title = entry["rubric_title"]
                matches = [b for b in boxes if b.get("label", "").strip().lower() == title.strip().lower() or title.strip().lower() in b.get("description", "").lower()]
                if not matches:
                    raise ValueError(f"missing bbox: {ref_path}: {title}")
                # The first matching box reproduces first-stage evaluator behavior.
                tasks.append({"condition": f"occl-side-{percent}", "percent": percent, "pair": pair,
                              "rubric_index": idx, "entry": entry, "bbox": matches[0]["bbox"],
                              "match_count": len(matches), "source_file": str(args.input_dir / filename)})
    if not tasks:
        raise ValueError("no rubric crop judgments found")
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.85,
              max_model_len=16384, limit_mm_per_prompt={"image": 3})
    sampling = SamplingParams(temperature=0, max_tokens=320)
    output = args.output_dir / "verdicts.jsonl"
    with output.open("w") as out:
        for start in range(0, len(tasks), args.batch_size):
            batch = tasks[start:start + args.batch_size]
            inputs, metas = [], []
            for task in batch:
                pair, entry = task["pair"], task["entry"]
                with Image.open(pair["ref_image"]) as im:
                    image = im.convert("RGB")
                clean, changed, full, geometry = reconstruct(image, task["bbox"], pair["ref_image"], entry["rubric_title"], task["percent"])
                context = (f"Generation instruction: {SYNTHETIC_PROMPT}\nRubric title: {entry['rubric_title']}\n"
                           f"First-stage textual status: {entry.get('status', '')}\n"
                           f"Original evidence: {entry.get('visual_evidence', '')}")
                prompt = (f"<|im_start|>user\n{policy}\n\n{context}\nReference crop: "
                          "<|vision_start|><|image_pad|><|vision_end|>\nEvaluated crop: "
                          "<|vision_start|><|image_pad|><|vision_end|>\nFull evaluated image: "
                          "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n")
                inputs.append({"prompt": prompt, "multi_modal_data": {"image": [clean, changed, full]}})
                metas.append(geometry)
            results = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            for task, geometry, result in zip(batch, metas, results):
                raw = result.outputs[0].text
                entry, pair = task["entry"], task["pair"]
                record = {"condition": task["condition"], "sample_key": pair["sample_key"],
                          "rubric_index": task["rubric_index"], "rubric_title": entry["rubric_title"],
                          "reference_image": pair["ref_image"], "bbox": task["bbox"], "matching_boxes": task["match_count"],
                          "geometry": geometry, "synthetic_generation_prompt": SYNTHETIC_PROMPT,
                          "source_file": task["source_file"], "original": entry, "raw_response": raw}
                try:
                    record["verifier"] = parse_response(
                        raw, entry["scores"]["ours"], entry.get("status", ""), entry["rubric_title"]
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    record["error"] = str(exc)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Verified {min(start + len(batch), len(tasks))}/{len(tasks)}", flush=True)
    write_summary(args.output_dir, output)


def write_summary(output_dir, verdict_file):
    grades = {"Very Poor": 0.0, "Poor": 0.25, "Fair": 0.5, "Good": 0.75, "Excellent": 1.0}
    by_condition = {}
    for line in verdict_file.read_text().splitlines():
        row = json.loads(line)
        stats = by_condition.setdefault(row["condition"], {
            "total": 0, "valid": 0, "failed": 0, "original_sum": 0.0, "revised_sum": 0.0,
            "uncertain": 0, "finding_counts": {name: 0 for name in FINDINGS},
            "original_status_counts": {}, "status_counts": {}, "raised": 0, "lowered": 0, "unchanged": 0,
            "prompt_supported_generation_error_claim_cases": 0,
        })
        stats["total"] += 1
        if "error" in row:
            stats["failed"] += 1
            continue
        v = row["verifier"]
        orig, revised = row["original"]["scores"]["ours"], v["revised_score"]
        stats["valid"] += 1
        stats["original_sum"] += orig
        stats["revised_sum"] += revised
        stats["uncertain"] += int(v["uncertain"])
        stats["original_status_counts"][v["original_status"]] = stats["original_status_counts"].get(v["original_status"], 0) + 1
        stats["status_counts"][v["status"]] = stats["status_counts"].get(v["status"], 0) + 1
        for finding in v["findings"]:
            stats["finding_counts"][finding["verdict"]] += 1
        if any(f["verdict"] == "generation_error" for f in v["findings"]):
            # Reference-reference input differs only by prompt-authorized occlusion;
            # any generation-error claim is therefore a control false positive.
            stats["prompt_supported_generation_error_claim_cases"] += 1
        if revised > orig:
            stats["raised"] += 1
        elif revised < orig:
            stats["lowered"] += 1
        else:
            stats["unchanged"] += 1
    for stats in by_condition.values():
        denom = stats["valid"] or 1
        stats["original_mean"] = stats.pop("original_sum") / denom
        stats["revised_mean"] = stats.pop("revised_sum") / denom
        stats["mean_delta"] = stats["revised_mean"] - stats["original_mean"]
    (output_dir / "summary.json").write_text(json.dumps(by_condition, indent=2) + "\n")
    lines = ["# Post-verifier pilot summary", "", "Numeric scores are mapped from textual status using the evaluator's FIVE_LEVEL_SCORES / 4. Uncertain cases retain the original score.", "",
             "| Condition | Valid / total | Original mean | Revised mean | Δ | Excused unobservable | Generation error | Visible match | Uncertain findings | Uncertain cases | False error claim cases | Parse failures |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition, s in sorted(by_condition.items()):
        f = s["finding_counts"]
        lines.append(f"| {condition} | {s['valid']} / {s['total']} | {s['original_mean']:.3f} | {s['revised_mean']:.3f} | {s['mean_delta']:+.3f} | {f['excused_unobservable']} | {f['generation_error']} | {f['visible_match']} | {f['uncertain']} | {s['uncertain']} | {s['prompt_supported_generation_error_claim_cases']} | {s['failed']} |")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
