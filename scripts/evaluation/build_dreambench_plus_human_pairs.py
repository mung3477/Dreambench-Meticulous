#!/usr/bin/env python3
"""
build_dreambench_plus_human_pairs.py

Builds the reference/generated image pair manifest for the human-subject slice of
the dreambench_plus dataset (model ip_adapter_plus_vit_huge_sdxl_scale0_6_gs7_5_step100_seed42_torch_float16).

180 pairs = 20 human subjects x 9 prompts. Each entry:
  ref_image   : data/images/live_subject/human/{XX}.jpg
  sdg_image   : samples/<model>/tgt_image/live_subject_human_XX_name/{N}_0.jpg
  sample_key  : live_subject_human_XX_name-{N}   (dash-separated: matches human rating keys)
  rubric_key / asin : subject folder name
  category    : live_subject/human

Verifies sample_keys 1:1 against the human rating CP JSONs before writing.

Usage:
  python3 scripts/evaluation/build_dreambench_plus_human_pairs.py \
      --verify_only    # only check key match, do not write
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]

DREAMBENCH_PLUS_ROOT = Path("/workspace/woosung/dreambench_plus/dreambench_plus")
REF_ROOT = DREAMBENCH_PLUS_ROOT / "data" / "images" / "live_subject" / "human"
MODEL_NAME = "ip_adapter_plus_vit_huge_sdxl_scale0_6_gs7_5_step100_seed42_torch_float16"
SDG_ROOT = DREAMBENCH_PLUS_ROOT / "samples" / MODEL_NAME / "tgt_image"
HUMAN_RATING_DIR = DREAMBENCH_PLUS_ROOT / "data_human_rating" / "merged_data"

OUTPUT_PATH = REPO_ROOT / "outputs" / "dreambench_plus_human" / "pairs.json"
RUBRICS_DIR = REPO_ROOT / "assets" / "rubrics" / "dreambench_plus_human"


def load_human_rating_keys(groups: List[str]) -> Dict[str, int]:
    keys = set()
    for g in groups:
        path = HUMAN_RATING_DIR / g / "ip_adapter_plus_vit_h_sdxl-cp.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing human rating file: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in data:
            if "human" in k:
                keys.add(k)
    return keys


def build_pairs() -> List[Dict[str, str]]:
    subject_dirs = sorted(
        d for d in SDG_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("live_subject_human_")
    )
    if not subject_dirs:
        raise RuntimeError(f"No human subject directories found under {SDG_ROOT}")

    pairs: List[Dict[str, str]] = []
    missing = []

    for subj_dir in subject_dirs:
        folder = subj_dir.name  # e.g. live_subject_human_00_space_ranger
        idx_str = folder.split("_")[3]
        ref_image = REF_ROOT / f"{idx_str}.jpg"
        rubric_key = folder

        if not ref_image.exists():
            missing.append(str(ref_image))
            continue

        sample_files = sorted(subj_dir.glob("*_0.jpg"))
        for sf in sample_files:
            n = sf.name.split("_")[0]
            if not n.isdigit():
                continue
            sample_key = f"{folder}-{n}"
            pairs.append({
                "ref_image": str(ref_image),
                "sdg_image": str(sf),
                "sample_key": sample_key,
                "rubric_key": rubric_key,
                "asin": rubric_key,
                "category": "live_subject/human",
            })

    if missing:
        print("[ERROR] Missing reference images:")
        for m in missing:
            print(f"  - {m}")
        raise RuntimeError(f"{len(missing)} reference images are missing")

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dreambench_plus human-subject pairs.json")
    parser.add_argument("--verify_only", action="store_true", help="Only verify key match; do not write output")
    parser.add_argument("--output", type=str, default=str(OUTPUT_PATH), help="Output pairs.json path")
    args = parser.parse_args()

    rating_groups = ["group1", "group2"]
    rating_keys = load_human_rating_keys(rating_groups)
    print(f"[Ratings] {len(rating_keys)} human-subject sample keys across {rating_groups}")

    pairs = build_pairs()
    sample_keys = [p["sample_key"] for p in pairs]
    key_set = set(sample_keys)

    if len(key_set) != len(sample_keys):
        dupes = sorted({k for k in sample_keys if sample_keys.count(k) > 1})
        raise RuntimeError(f"Duplicate sample_keys in pairs: {dupes}")

    if len(key_set) != 180:
        raise RuntimeError(f"Expected exactly 180 pairs, got {len(key_set)}")

    rating_only = sorted(rating_keys - key_set)
    pairs_only = sorted(key_set - rating_keys)
    if rating_only or pairs_only:
        raise RuntimeError(
            "sample_key / human-rating key mismatch:\n"
            f"  in ratings only ({len(rating_only)}): {rating_only[:10]}\n"
            f"  in pairs only ({len(pairs_only)}): {pairs_only[:10]}"
        )
    print("[Ratings] 1:1 match verified: every sample_key has a matching human rating key.")

    # Verify every image path exists
    missing_imgs = [p for p in pairs if not os.path.exists(p["ref_image"]) or not os.path.exists(p["sdg_image"])]
    if missing_imgs:
        for p in missing_imgs[:10]:
            print(f"[ERROR] Missing image for {p['sample_key']}: {p['ref_image']} | {p['sdg_image']}")
        raise RuntimeError(f"{len(missing_imgs)} pairs reference missing image files")

    if args.verify_only:
        print("[Verify only] Skipping write.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)
    print(f"[Write] {len(pairs)} pairs -> {out_path}")

    # Sanity print of subjects covered
    subjects = sorted({p["rubric_key"] for p in pairs})
    print(f"[Write] {len(subjects)} subjects: {subjects[:3]} ... {subjects[-3:]}")


if __name__ == "__main__":
    main()
