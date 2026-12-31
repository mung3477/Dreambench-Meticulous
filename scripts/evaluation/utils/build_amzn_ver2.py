#!/usr/bin/env python3
"""Create a portable ver2 membership manifest and normalized exclusions."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REVIEW = ROOT / "outputs/amzn-sequence-expansion_2026-12-30_run-02/review"
FILTER = ROOT / "scripts/evaluation/filtering"
SCALES = {
    "orig": "original",
    "0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}


def load(path):
    return json.loads(path.read_text())


def rating_key(key):
    if "/" not in key:
        return key
    flat = key.replace("/", "_")
    return flat if flat.startswith("raw_meta_") else "raw_meta_" + flat


def main():
    raise SystemExit(
        "Superseded: use build_amzn_final_filters.py for the finalized "
        "human/admin and both-expansion review filters."
    )
    old = load(FILTER / "excluded_keys_ver1_pre_run02_backup.json")
    new = load(REVIEW / "review_exclusions.json")
    old_keys = old["excluded_keys"]
    keys = set(old_keys) | {rating_key(k) for k in old_keys} | set(new["excluded_keys"])
    # Preserve original mappings and add aliases usable by calculators that
    # compare rating-style keys and full variant directory names literally.
    scales = {k: dict(v) for k, v in old["excluded_scales"].items()}
    for key, entries in old["excluded_scales"].items():
        aliases = dict(entries)
        aliases.update({SCALES[s]: reason for s, reason in entries.items() if s in SCALES})
        scales[rating_key(key)] = aliases
    exclusion = {"excluded_keys": sorted(keys), "excluded_scales": scales}
    out = FILTER / "amzn_ver2_exclusions.json"
    out.write_text(json.dumps(exclusion, indent=2, sort_keys=True) + "\n")

    rating = ROOT / "rating/amzn_distorted/flux-klein/original/ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json"
    original = load(rating)
    retained = sorted(set(original) - keys)
    if len(original) != 1418 or len(retained) != 1055:
        raise SystemExit(f"Unexpected membership: {len(original)} -> {len(retained)}")
    counts = Counter()
    for key in retained:
        category, _asin, _variation, _number = key.removeprefix("raw_meta_").rsplit("_", 3)
        counts[category] += 1
    manifest = {
        "benchmark": "amzn_distorted/flux-klein", "version": "ver2",
        "retained_sequence_count": len(retained), "retained_rating_keys": retained,
        "per_category": dict(sorted(counts.items())),
        "baseline_whole_sequence_exclusions": len(set(original) & {rating_key(k) for k in old_keys}),
        "run02_excluded_sequences": len(new["excluded_sequences"]),
        "baseline_scale_filter_entries": len(old["excluded_scales"]),
        "exclusion_file": str(out.relative_to(ROOT)),
        "exclusion_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "note": "Scale-specific exclusions affect individual observations; use the exclusion file explicitly when evaluating.",
    }
    dest = REVIEW / "benchmark_ver2_manifest_corrected.json"
    dest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"{len(original)} canonical -> {len(retained)} retained; {len(scales)} scale-key forms")
    print(f"Exclusions: {out}\nManifest: {dest}")


if __name__ == "__main__":
    main()
