#!/usr/bin/env python3
"""Build cumulative AMZN benchmark filters from three review fragments."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILTER = ROOT / "scripts/evaluation/filtering"
OUTPUT = ROOT / "outputs/amzn-ver2-downstream_2026-12-31"
RUN1 = ROOT / "outputs/amzn-sequence-expansion_2026-12-29_run-01"
RUN2 = ROOT / "outputs/amzn-sequence-expansion_2026-12-30_run-02"
HUMAN_ADMIN = ROOT / "scripts/evaluation/log/paper-recalc-2026-12-28/include_human_aligned_admin_holistic.json"
SCALES = {"orig": "original", "0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10", "0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10"}


def load(path):
    return json.loads(path.read_text())


def rating_key(key):
    return "raw_meta_" + key.replace("/", "_") if "/" in key else key


def review_key(key):
    category, asin, variation, number = key.removeprefix("raw_meta_").rsplit("_", 3)
    return f"{category}/{asin}/{variation}_{number}"


def fragment(index_path, judgments_path):
    index = load(index_path)
    judgments = load(judgments_path)
    by_review = {entry["review_key"]: entry["rating_key"] for entry in index}
    if set(by_review) != set(judgments):
        raise ValueError(f"Review coverage differs from index: {judgments_path}")
    return set(by_review.values()), {
        by_review[key] for key, verdict in judgments.items()
        if verdict.get("choices") == ["correct"]
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main():
    rating_path = ROOT / "rating/amzn_distorted/flux-klein/original/ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json"
    universe = set(load(rating_path))
    baseline = load(FILTER / "excluded_keys_ver1_pre_run02_backup.json")
    admin = load(HUMAN_ADMIN)
    reviews = FILTER / "holistic_review_data"
    raw1, kept1 = fragment(RUN1 / "manifests/sequence_output_index.json", reviews / "woosung_expansion_2026-12-29/sequence_judgments.json")
    raw2, kept2 = fragment(RUN2 / "manifests/sequence_output_index.json", reviews / "woosung_expansion_2026-12-30/sequence_judgments.json")
    if raw1 & raw2 or not (raw1 | raw2) <= universe:
        raise ValueError("Expansion indexes overlap or do not match canonical ratings")
    raw0 = universe - raw1 - raw2
    selected0 = {rating_key(key) for key in admin["include"]}
    if len(selected0) != 279 or not selected0 <= raw0:
        raise ValueError("Unexpected human/admin snapshot or original-fragment membership")
    base_exclusions = {rating_key(key) for key in baseline["excluded_keys"]}
    kept0 = selected0 - base_exclusions
    kept1 -= base_exclusions
    kept2 -= base_exclusions
    scale_exclusions = {key: dict(value) for key, value in baseline["excluded_scales"].items()}
    for key, entries in baseline["excluded_scales"].items():
        aliases = dict(entries)
        aliases.update({SCALES[scale]: reason for scale, reason in entries.items() if scale in SCALES})
        scale_exclusions[rating_key(key)] = aliases
    expected = (278, 31, 28)
    if tuple(map(len, (kept0, kept1, kept2))) != expected:
        raise ValueError(f"Unexpected retained fragment counts: {tuple(map(len, (kept0, kept1, kept2)))}")
    versions = {"ver0": kept0, "ver1": kept0 | kept1, "ver2": kept0 | kept1 | kept2}
    manifests = {}
    for version, members in versions.items():
        excluded = universe - members
        excluded_keys = set(baseline["excluded_keys"]) | {rating_key(k) for k in baseline["excluded_keys"]}
        excluded_keys |= excluded | {review_key(k) for k in excluded}
        filter_path = FILTER / f"amzn_{version}_final_exclusions.json"
        write_json(filter_path, {"excluded_keys": sorted(excluded_keys), "excluded_scales": scale_exclusions})
        manifests[version] = {"retained_sequences": len(members), "rating_keys": sorted(members), "filter": str(filter_path.relative_to(ROOT)), "filter_sha256": hashlib.sha256(filter_path.read_bytes()).hexdigest()}
    manifest = {"description": "Human-aligned/admin-correct original fragment plus independently reviewed expansion fragments; existing baseline whole-sequence and scale exclusions preserved.", "snapshot_source": str(HUMAN_ADMIN.relative_to(ROOT)), "snapshot_sha256": hashlib.sha256(HUMAN_ADMIN.read_bytes()).hexdigest(), "fragment_counts": {"ver0_snapshot": len(selected0), "ver0_retained": len(kept0), "expansion1_retained": len(kept1), "expansion2_retained": len(kept2)}, "versions": manifests}
    write_json(OUTPUT / "final_filter_manifest.json", manifest)
    print("Fragment counts:", manifest["fragment_counts"])
    print("Cumulative counts:", {v: x["retained_sequences"] for v, x in manifests.items()})


if __name__ == "__main__":
    main()
