#!/usr/bin/env python3
"""Re-rank an existing, fixed-split MetMag manifest using DINOv2 scores."""
import argparse
import collections
import json
import math
from pathlib import Path

from build_metmag_pairs import RUNGS


def rerank(rows, samples, score_tables):
    result = []
    seen = set()
    for row in rows:
        identifier = row["id"]
        if identifier in seen:
            raise ValueError(f"duplicate identifier: {identifier}")
        seen.add(identifier)
        category, asin, variation = identifier.split("/")
        if row["subject_id"] != f"{category}/{asin}" or row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"invalid subject or split: {identifier}")
        key = f"raw_meta_{category}_{asin}_{variation}"
        candidates = []
        for rung, table in zip(RUNGS, score_tables, strict=True):
            value = table.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid DINO score: {identifier}, {rung}")
            directory = samples / rung / f"raw_meta_{category}" / asin
            image, ref = directory / f"{variation}.jpg", directory / "reference.jpg"
            if not image.is_file() or not ref.is_file():
                raise ValueError(f"missing image or generation reference: {identifier}, {rung}")
            candidates.append(dict(rung=rung, image=str(image), score=value, generation_reference=str(ref)))
        values = [candidate["score"] for candidate in candidates]
        if values.count(max(values)) != 1 or values.count(min(values)) != 1:
            raise ValueError(f"tied DINO extrema: {identifier}")
        result.append({**row, "winner": max(candidates, key=lambda x: x["score"]),
                       "loser": min(candidates, key=lambda x: x["score"])})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    scores = [json.loads((args.ratings / rung / "dino_results.json").read_text()) for rung in RUNGS]
    result = rerank(original, args.samples, scores)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result))
    summary = {"pairs": len(result), "pairs_per_split": dict(collections.Counter(r["split"] for r in result)),
               "winner_changed": sum(a["winner"]["rung"] != b["winner"]["rung"] for a, b in zip(original, result)),
               "loser_changed": sum(a["loser"]["rung"] != b["loser"]["rung"] for a, b in zip(original, result))}
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "README.md").write_text("DINOv2 score re-ranking of fixed MetMag subjects and splits.\n"
        f"Source manifest: {args.manifest.resolve()}\nScores: {args.ratings.resolve()}\n"
        "Generation reference provenance is stored per candidate; DINO scoring reference must be independently audited.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
