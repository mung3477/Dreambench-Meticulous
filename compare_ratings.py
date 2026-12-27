#!/usr/bin/env python3
import json
import argparse
from pathlib import Path

import re

def load_json(filepath: Path) -> dict:
    if not filepath.exists():
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Remove trailing commas before closing braces/brackets
        cleaned_text = re.sub(r',\s*([}\]])', r'\1', text)
        return json.loads(cleaned_text)

def is_clip_dino_better_or_tied(qwen_score: float, gpt_score: float, tol: float = 0.001) -> bool:
    """
    Score difference is lower than 0.001 (abs diff < 0.001) or qwen is better (qwen > gpt).
    Equivalently, qwen >= gpt - tol.
    """
    return (qwen_score - gpt_score > 0) or (abs(qwen_score - gpt_score) < tol)

def is_dreambench_better_or_tied(qwen_verdict: int, gpt_verdict: int) -> bool:
    """
    dreambench-plus verdicts tie or qwen-image-edit is better.
    In dreambench-plus, higher score (e.g. 1-4 scale) represents higher quality / pass.
    """
    return qwen_verdict >= gpt_verdict

def main():
    parser = argparse.ArgumentParser(description="Compare SDG model ratings.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=(Path("/root/Desktop/workspace/woosung/commercial-dreambench/rating/amzn")
                 if Path("/root/Desktop/workspace/woosung/commercial-dreambench/rating/amzn").exists()
                 else Path("rating/amzn")),
        help="Base directory containing model ratings",
    )
    parser.add_argument(
        "--model-a",
        type=str,
        default="gpt-image-2-high",
        help="Model A name (baseline)",
    )
    parser.add_argument(
        "--model-b",
        type=str,
        default="qwen-image-edit",
        help="Model B name (candidate)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.001,
        help="Tolerance threshold for score difference",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save filtered results in JSON format",
    )
    args = parser.parse_args()

    dir_a = args.base_dir / args.model_a
    dir_b = args.base_dir / args.model_b

    clip_a = load_json(dir_a / "clip_results.json")
    clip_b = load_json(dir_b / "clip_results.json")

    dino_a = load_json(dir_a / "dino_results.json")
    dino_b = load_json(dir_b / "dino_results.json")

    db_a = load_json(dir_a / "dreambench_plus_results.json")
    db_b = load_json(dir_b / "dreambench_plus_results.json")

    # Find common keys across all 6 files
    common_keys = sorted(
        set(clip_a.keys())
        & set(clip_b.keys())
        & set(dino_a.keys())
        & set(dino_b.keys())
        & set(db_a.keys())
        & set(db_b.keys())
    )

    print(f"Comparing '{args.model_b}' against '{args.model_a}'")
    print(f"Total overlapping samples across CLIP, DINO, and DreamBench+: {len(common_keys)}")

    matched = []
    for k in common_keys:
        clip_b_val, clip_a_val = clip_b[k], clip_a[k]
        dino_b_val, dino_a_val = dino_b[k], dino_a[k]
        db_b_val, db_a_val = db_b[k], db_a[k]

        clip_cond = is_clip_dino_better_or_tied(clip_b_val, clip_a_val, tol=args.tol)
        dino_cond = is_clip_dino_better_or_tied(dino_b_val, dino_a_val, tol=args.tol)
        db_cond = is_dreambench_better_or_tied(db_b_val, db_a_val)

        if clip_cond and dino_cond and db_cond:
            matched.append({
                "sample_id": k,
                "clip": {args.model_a: clip_a_val, args.model_b: clip_b_val, "diff (B - A)": clip_b_val - clip_a_val},
                "dino": {args.model_a: dino_a_val, args.model_b: dino_b_val, "diff (B - A)": dino_b_val - dino_a_val},
                "dreambench_plus": {args.model_a: db_a_val, args.model_b: db_b_val, "diff (B - A)": db_b_val - db_a_val},
            })

    print(f"Matched samples meeting criteria: {len(matched)} / {len(common_keys)}\n")

    for item in matched:
        print(f"Sample: {item['sample_id']}")
        print(f"  CLIP:             {args.model_b}={item['clip'][args.model_b]:.4f} vs {args.model_a}={item['clip'][args.model_a]:.4f} (diff: {item['clip']['diff (B - A)']:+.4f})")
        print(f"  DINO:             {args.model_b}={item['dino'][args.model_b]:.4f} vs {args.model_a}={item['dino'][args.model_a]:.4f} (diff: {item['dino']['diff (B - A)']:+.4f})")
        print(f"  DreamBench-Plus:  {args.model_b}={item['dreambench_plus'][args.model_b]} vs {args.model_a}={item['dreambench_plus'][args.model_a]} (diff: {item['dreambench_plus']['diff (B - A)']:+d})")
        print("-" * 60)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(matched, f, indent=4)
        print(f"Saved matched results to {args.output}")

if __name__ == "__main__":
    main()
