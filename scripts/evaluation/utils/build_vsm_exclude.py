#!/usr/bin/env python3
"""
build_vsm_exclude.py

Builds an `excluded_keys.json`-compatible file listing every image whose VSM
score is undefined (`null`) in at least one step of the distortion ladder.

Why this is needed: VSM is only defined when the reference and generated masks
produce at least one semantic correspondence, so each variant ends up with its
own undefined set. The alignment script applies `excluded_keys` to *every*
metric, so restricting the ladder to the intersection also puts CLIP / DINO /
Ours on the same image set - which is what makes the metrics comparable at all.

Anything already excluded by the baseline file is *not* merged by default -
the output holds only the VSM-undefined keys, so the alignment run is
restricted purely by VSM coverage. Pass `--merge_base_exclude` to union the
baseline instead.

Usage:
  python scripts/evaluation/utils/build_vsm_exclude.py \
      --preset 3-step \
      --output scripts/evaluation/filtering/vsm-undefined-keys.json
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_rank_alignment_with_sensitivity import (  # noqa: E402
    NOISE_AREA_DICT,
    NOISE_STRENGTH_DICT,
    PRESET_SEQUENCES,
    VSM_AGGREGATE_KEYS,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def parse_args():
    parser = argparse.ArgumentParser(description="Build an exclude list of images with undefined VSM.")
    parser.add_argument(
        "--rating_dir",
        default=os.path.join(REPO_ROOT, "rating", "amzn_distorted", "flux-klein"),
        help="Rating directory containing one subfolder per ladder step.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_SEQUENCES.keys()),
        default="3-step",
        help="Distortion ladder preset (default: 3-step).",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        default=None,
        help="Explicit ladder steps, overriding --preset (e.g. original 0.625x 0.25x).",
    )
    parser.add_argument(
        "--dimension",
        default="Noise Strength",
        help="Needed only to resolve --scales against the area/strength dictionaries.",
    )
    parser.add_argument(
        "--vsm_filename",
        default="vsm_results.json",
        help="VSM result filename inside each step folder.",
    )
    parser.add_argument(
        "--value_keys",
        nargs="+",
        default=["vsm_0.5", "vsm_0.6", "vsm_0.7"],
        help="Fields that must all be numeric for an image to count as defined.",
    )
    parser.add_argument(
        "--ignore_keys",
        nargs="+",
        default=list(VSM_AGGREGATE_KEYS),
        help="Dict-shaped aggregate fields that are not images (e.g. overall_mean).",
    )
    parser.add_argument(
        "--base_exclude",
        default=os.path.join(REPO_ROOT, "scripts", "evaluation", "filtering", "excluded_keys.json"),
        help="Baseline exclusion file. Only used for its `excluded_scales`, unless "
             "--merge_base_exclude is given.",
    )
    parser.add_argument(
        "--merge_base_exclude",
        action="store_true",
        help="Also union the baseline `excluded_keys` into the output (default: off, "
             "so the file contains only VSM-undefined keys).",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(REPO_ROOT, "scripts", "evaluation", "filtering", "vsm-undefined-keys.json"),
        help="Where to write the generated exclusion file.",
    )
    return parser.parse_args()


def resolve_sequence(args):
    if args.scales:
        mapping = NOISE_AREA_DICT if "area" in args.dimension.lower() else NOISE_STRENGTH_DICT
        seq = []
        for step in args.scales:
            key = step.strip().lower()
            seq.append(mapping[key] if key in mapping else (step, len(seq) + 1))
        return seq
    return PRESET_SEQUENCES[args.preset]


def load_records(path, value_keys, ignore_keys=()):
    """Return (image_keys, defined_keys) for one VSM result file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ignored = set(ignore_keys)
    image_keys, defined_keys = set(), set()
    for key, record in data.items():
        if key in ignored or not isinstance(record, dict):
            continue  # summary scalars and dict-shaped aggregates (overall_mean*)
        if not any(vk in record for vk in value_keys):
            continue
        image_keys.add(key)
        if all(isinstance(record.get(vk), (int, float)) for vk in value_keys):
            defined_keys.add(key)
    return image_keys, defined_keys


def load_base_exclusions(path):
    if not path or not os.path.exists(path):
        return [], {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return list(data), {}
    return list(data.get("excluded_keys", [])), dict(data.get("excluded_scales", {}))


def main():
    args = parse_args()
    sequence = resolve_sequence(args)
    steps = [name for name, _ in sequence]

    per_step = {}
    for step in steps:
        path = os.path.join(args.rating_dir, step, args.vsm_filename)
        if not os.path.exists(path):
            raise SystemExit(f"error: missing VSM results for step '{step}': {path}")
        per_step[step] = load_records(path, args.value_keys, args.ignore_keys)

    all_keys = set()
    for image_keys, _ in per_step.values():
        all_keys |= image_keys

    defined_in_all = set(all_keys)
    for _, defined in per_step.values():
        defined_in_all &= defined

    undefined_keys = sorted(all_keys - defined_in_all)

    base_keys, base_scales = load_base_exclusions(args.base_exclude)
    if args.merge_base_exclude:
        merged = sorted(set(undefined_keys) | set(base_keys))
    else:
        merged = list(undefined_keys)

    print(f"Ladder ({len(steps)} steps): {steps}")
    print(f"{'step':<58} {'images':>7} {'defined':>8} {'undefined':>10}")
    for step in steps:
        image_keys, defined = per_step[step]
        print(f"{step:<58} {len(image_keys):>7} {len(defined):>8} {len(image_keys) - len(defined):>10}")
    print("-" * 88)
    print(f"union of images                    : {len(all_keys)}")
    print(f"defined in every step (common set) : {len(defined_in_all)}")
    print(f"undefined in >=1 step              : {len(undefined_keys)}")
    print(f"baseline excluded keys             : {len(base_keys)} "
          f"({'merged' if args.merge_base_exclude else 'NOT merged'})")
    print(f"excluded keys written              : {len(merged)}")

    payload = {
        "excluded_keys": merged,
        "excluded_scales": base_scales,
        "metadata": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "rating_dir": os.path.abspath(args.rating_dir),
            "ladder": steps,
            "value_keys": args.value_keys,
            "total_images": len(all_keys),
            "defined_in_all": len(defined_in_all),
            "undefined_in_any_step": len(undefined_keys),
            "base_excluded_keys": len(base_keys),
            "merged_base_exclude": bool(args.merge_base_exclude),
            "source": os.path.basename(__file__),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
