#!/usr/bin/env python3
"""Build subject-disjoint, counterfactually conditioned MetMag preference pairs."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

RUNGS = (
    "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
)
RATING = "ours-Qwen3-VL-8B-Instruct_crop-224_bbox-crop_results.json"


def build(include_file, samples, ratings, data, seed):
    ids = json.loads(include_file.read_text())
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ValueError("include list must contain unique identifiers")
    scores = [json.loads((ratings / rung / RATING).read_text()) for rung in RUNGS]
    records, excluded, errors = [], [], []
    for item in ids:
        try:
            category, asin, variation = item.split("/")
            if not all((category, asin, variation)) or not variation.startswith("variation_"):
                raise ValueError("invalid identifier")
            key = f"raw_meta_{category}_{asin}_{variation}"
            original_ref = data / f"raw_meta_{category}" / asin / "reference.jpg"
            candidates, prompts = [], []
            for rung, score_table in zip(RUNGS, scores):
                directory = samples / rung / f"raw_meta_{category}" / asin
                image, ref, prompt = directory / f"{variation}.jpg", directory / "reference.jpg", directory / f"{variation}.txt"
                for path in (image, ref, prompt, original_ref):
                    if not path.is_file():
                        raise ValueError(f"missing {path}")
                score = score_table[key]
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError(f"invalid score for {rung}")
                candidates.append(dict(rung=rung, image=str(image), score=score, generation_reference=str(ref)))
                prompts.append(prompt.read_text(encoding="utf-8").strip())
            if len(set(prompts)) != 1 or not prompts[0]:
                raise ValueError("missing or inconsistent prompt")
            values = [c["score"] for c in candidates]
            if values.count(max(values)) != 1 or values.count(min(values)) != 1:
                excluded.append(dict(id=item, reason="tied_extreme", scores=values))
                continue
            records.append(dict(id=item, subject_id=f"{category}/{asin}", prompt=prompts[0],
                                original_reference=str(original_ref),
                                winner=max(candidates, key=lambda x: x["score"]),
                                loser=min(candidates, key=lambda x: x["score"])))
        except (KeyError, ValueError, OSError) as exc:
            errors.append(f"{item}: {exc}")
    if errors:
        raise ValueError("invalid records:\n" + "\n".join(errors))
    subjects = sorted({r["subject_id"] for r in records},
                      key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).digest())
    n = len(subjects)
    if n < 3:
        raise ValueError("at least three retained subjects are required")
    n_train, n_val = int(n * 0.8), max(1, int(n * 0.1))
    assignment = {s: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
                  for i, s in enumerate(subjects)}
    for record in records:
        record["split"] = assignment[record["subject_id"]]
    return records, excluded, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records, excluded, assignment = build(args.include, args.samples, args.ratings, args.data, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    (args.output / "excluded.json").write_text(json.dumps(excluded, indent=2) + "\n")
    summary = {"seed": args.seed, "included": len(records) + len(excluded), "retained": len(records),
               "excluded": len(excluded), "pairs_per_split": dict(collections.Counter(r["split"] for r in records)),
               "subjects_per_split": dict(collections.Counter(assignment.values())), "assignments": assignment}
    (args.output / "split_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "README.md").write_text("MetMag crop-224 preference dataset; see split_audit.json and pairs.jsonl.\n"
        f"Input include: {args.include.resolve()}\nSamples: {args.samples.resolve()}\nRatings: {args.ratings.resolve()}\n"
        f"Data: {args.data.resolve()}\nSplit seed: {args.seed}\n"
        "Original-reference conditioning is counterfactual; samples were generated with rung-specific references.\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "assignments"}, indent=2))


if __name__ == "__main__":
    main()
