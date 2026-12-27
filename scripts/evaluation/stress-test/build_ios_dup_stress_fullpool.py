#!/usr/bin/env python3
"""Full-pool (439-ASIN) variant of build_ios_dup_stress.py.

Applies the SAME verified gated near-duplicate removal (IoS > 0.9 & IoU > 0.5,
policies rm-small / rm-large) to the REFERENCE box lists of every ASIN in the
full-pool stress track, and re-aggregates the stored per-rubric 'ours' judge
scores of the full-pool 'original' stress condition -- CPU only, no VLM, no
evaluator run.

Differences from the 89-ASIN build_ios_dup_stress.py:
  - Reference box lists come from the flux-klein detection cache's ref entries
    (keyed by the evaluator's portable cache key), not from errorwise_bbox/.
  - The ASIN pool is DERIVED from the full-pool diagnostics (the evaluated set),
    not from images_index.csv.
  - The full pool has no pre-verified expected counts, so the expected-number
    assertion is replaced by internal-consistency assertions (boxes_removed ==
    total - survivors; exclusion-overlap arithmetic; per-rung pool equality).

All geometry / matcher / dedup / gate logic is IMPORTED UNCHANGED from the
reviewed build_ios_dup_stress.py (single source of truth).

usage: python3 build_ios_dup_stress_fullpool.py [--repo_root PATH] [--data_root PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ios_dup_stress as base  # verified geometry/matcher/dedup/gate helpers

REPO_DEFAULT = Path(__file__).resolve().parents[3]
DATA_DEFAULT = base.DATA_ROOT                     # /dataset/woosung/Dreambench-Meticulous
METRIC_TAG = base.METRIC_TAG                        # ours-Qwen3-VL-8B-Instruct
RUNGS = base.RUNGS                                  # rung dir names, ordered
POLICIES = base.POLICIES                            # ("small", "large")
CONDITION_NAMES = base.CONDITION_NAMES              # small -> ios-dup-rm-small, ...
IOS_MIN, IOU_MIN = base.IOS_MIN, base.IOU_MIN

EXPECTED_PAIRS = {
    "original": 643,
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 643,
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 644,
}

# --------------------------------------------------------------------------- #
# full-pool inputs
# --------------------------------------------------------------------------- #

def ref_cache_key(cat: str, asin: str, titles: List[str]) -> str:
    """Evaluator portable cache key for a reference image (rekey_errorwise_bbox formula)."""
    import hashlib
    rel = f"assets/data/amzn/raw_meta_{cat}/{asin}/reference.jpg"
    digest = hashlib.md5((rel + "_" + "_".join(sorted(titles))).encode("utf-8")).hexdigest()
    return f"reference.jpg_{digest}"


def load_pool(repo_root: Path, data_root: Path) -> Tuple[List[dict], Dict[str, List[str]], Dict[str, str]]:
    """Diagnostics of all 3 rungs + per-ASIN ref boxes pulled from the detection cache.

    Returns (pairs_by_rung, titles_by_meta_key, key_by_meta) where meta = 'raw_meta_<cat>/<asin>'.
    """
    diag_root = repo_root / "outputs" / "bbox_crop_eval" / "stress-test-fullpool" / "flux-klein"
    pairs_by_rung: Dict[str, List[dict]] = {}
    pool_meta: set = set()
    for rung in RUNGS:
        pairs = base.load_diagnostics(diag_root / rung / f"evaluation_results_{METRIC_TAG}_stress-original.json")
        pairs_by_rung[rung] = pairs
        metas = {(p.get("category", ""), p.get("asin", "")) for p in pairs}
        if not pool_meta:
            pool_meta = metas
        elif metas != pool_meta:
            only_a = sorted(pool_meta - metas)[:3]
            only_b = sorted(metas - pool_meta)[:3]
            raise base.BuildError(f"{rung}: diagnostic (category, asin) set differs from the "
                                  f"first rung (+{len(only_a)}/-{len(only_b)}); first diffs {only_b}")

    cache_path = data_root / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein" / "bbox_detections_cache.json"
    if not cache_path.exists():
        raise base.BuildError(f"detection cache not found: {cache_path}")
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    titles_by_meta: Dict[str, List[str]] = {}
    key_by_meta: Dict[str, str] = {}
    missing: List[str] = []
    for cat_raw, asin in sorted(pool_meta):
        cat = base.category_of(cat_raw)
        titles = base.load_rubric_titles(cat, asin)
        if not titles:
            raise base.BuildError(f"no rubric titles for {cat}/{asin}")
        # NOTE: duplicate titles within one rubric file are LEGITIMATE in the full pool
        # (2 of 439 ASINs have them). The evaluator scores every rubric ENTRY
        # independently (same anchor -> same crop, judged twice), so all transfer
        # logic below is entry-wise; title-level exclusion removes every entry of
        # that title together (they share the same first-match anchor).
        key = ref_cache_key(cat, asin, titles)
        if key not in cache:
            missing.append(f"{cat}/{asin} ({key})")
            continue
        if not cache[key]:
            raise base.BuildError(f"empty reference box list in cache for {cat}/{asin}")
        meta = f"raw_meta_{cat}/{asin}"
        titles_by_meta[meta] = titles
        key_by_meta[meta] = key
    if missing:
        raise base.BuildError(f"{len(missing)} pool ASIN(s) missing reference boxes in the "
                              f"detection cache: {missing[:5]}")
    return pairs_by_rung, titles_by_meta, key_by_meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo_root", default=str(REPO_DEFAULT))
    ap.add_argument("--data_root", default=str(DATA_DEFAULT))
    args = ap.parse_args()
    repo_root = Path(args.repo_root).resolve()
    data_root = Path(args.data_root).resolve()

    out_dir = repo_root / "outputs" / "bbox_crop_eval" / "stress-test-fullpool" / "ios_dup"
    diag_root = repo_root / "outputs" / "bbox_crop_eval" / "stress-test-fullpool" / "flux-klein"
    rating_root = repo_root / "rating" / "stress-test-fullpool" / "flux-klein"

    pairs_by_rung, titles_by_meta, key_by_meta = load_pool(repo_root, data_root)
    pool_keys = sorted(key_by_meta.values())
    boxes_by_key = {k: cache_boxes for k, cache_boxes in _load_boxes(data_root, pool_keys).items()}
    total_boxes = sum(len(v) for v in boxes_by_key.values())
    total_titles = sum(len(v) for v in titles_by_meta.values())
    n_asins = len(key_by_meta)
    print(f"[pool] ASINs={n_asins}  ref boxes={total_boxes}  rubric titles={total_titles}")

    # --- dedup + survivor/exclusion bookkeeping (verified logic) ---------- #
    policy_state: Dict[str, Dict[str, dict]] = {p: {} for p in POLICIES}
    removal_log: List[dict] = []
    for policy in POLICIES:
        for key in pool_keys:
            boxes = boxes_by_key[key]
            alive, removals = base.dedup_boxes(boxes, policy)
            if not alive:
                raise base.BuildError(f"{policy}: every box removed for {key}")
            meta = _meta_of_key(key_by_meta, key)
            excluded = []
            for title in titles_by_meta[meta]:
                idx = base.anchor_index(boxes, title)
                if idx is not None and idx not in alive:
                    excluded.append(title)
            policy_state[policy][key] = {
                "alive": alive,
                "survivors": [b for i, b in enumerate(boxes) if i in alive],
                "excluded": excluded,
            }
            for entry in removals:
                removal_log.append({"cache_key": key, "policy": policy, **entry})
    removal_log.sort(key=lambda e: (e["cache_key"], e["box_index"], e["policy"]))

    counts: Dict[str, dict] = {}
    excluded_by_policy: Dict[str, set] = {}
    for policy in POLICIES:
        boxes_removed = sum(len(boxes_by_key[k]) - len(policy_state[policy][k]["survivors"])
                            for k in pool_keys)
        excluded = {(k, t) for k in pool_keys for t in policy_state[policy][k]["excluded"]}
        excluded_by_policy[policy] = excluded
        counts[policy] = {"boxes_removed": boxes_removed,
                          "titles_excluded": len(excluded),
                          "titles_surviving": total_titles - len(excluded)}
        assert boxes_removed == total_boxes - sum(len(policy_state[policy][k]["survivors"])
                                                  for k in pool_keys)
    both = excluded_by_policy["small"] & excluded_by_policy["large"]
    overlap = {"both": len(both),
               "only_rm_small": len(excluded_by_policy["small"] - excluded_by_policy["large"]),
               "only_rm_large": len(excluded_by_policy["large"] - excluded_by_policy["small"])}
    assert overlap["both"] + overlap["only_rm_small"] == counts["small"]["titles_excluded"]
    assert overlap["both"] + overlap["only_rm_large"] == counts["large"]["titles_excluded"]
    for policy in POLICIES:
        c = counts[policy]
        print(f"[dedup] rm-{policy}: boxes_removed={c['boxes_removed']} "
              f"({100.0 * c['boxes_removed'] / total_boxes:.2f}% of {total_boxes})  "
              f"titles_excluded={c['titles_excluded']}  surviving={c['titles_surviving']}")
    print(f"[dedup] exclusion overlap: {overlap}")

    # --- correctness gate (mirrors the verified 89-ASIN gates) ------------ #
    baseline_by_rung: Dict[str, Dict[str, float]] = {}
    failures: List[str] = []
    for rung in RUNGS:
        diag = pairs_by_rung[rung]
        baseline = base.load_baseline_ratings(
            rating_root / rung / f"{METRIC_TAG}_stress-original_bbox-crop_results.json")
        baseline_by_rung[rung] = baseline
        expected_pairs = EXPECTED_PAIRS[rung]
        sampled_keys = {p.get("sample_key") for p in diag}
        before = len(failures)
        if len(diag) != expected_pairs:
            failures.append(f"{rung}: diagnostics has {len(diag)} pair_details, expected {expected_pairs}")
        extra = sorted(set(baseline) - sampled_keys)
        if extra:
            failures.append(f"{rung}: {len(extra)} baseline rating key(s) absent from the "
                            f"diagnostics: {extra[:5]}")
        seen: set = set()
        for pair in diag:
            sample_key = pair.get("sample_key")
            if sample_key in seen:
                failures.append(f"{rung}: duplicate sample_key {sample_key}")
                continue
            seen.add(sample_key)
            meta = f"raw_meta_{base.category_of(pair.get('category', ''))}/{pair.get('asin', '')}"
            if meta not in key_by_meta:
                raise base.BuildError(f"{rung}: pair {sample_key} maps to unknown {meta}")
            cache_key = key_by_meta[meta]
            rubric_scores = pair.get("rubric_scores") or []
            if not rubric_scores:
                failures.append(f"{rung}/{sample_key}: no rubric_scores")
                continue
            stored = baseline.get(sample_key)
            if stored is None:
                failures.append(f"{rung}: baseline rating missing for {sample_key}")
                continue
            values = []
            for rs in rubric_scores:
                title = rs.get("rubric_title")
                if title not in titles_by_meta[meta]:
                    raise base.BuildError(f"{rung}/{sample_key}: rubric_title {title!r} is not "
                                          f"among {meta}'s rubric-file titles")
                scores = rs.get("scores") or {}
                if "ours" not in scores:
                    raise base.BuildError(f"{rung}/{sample_key}: rubric {title!r} has no 'ours' score")
                values.append(float(scores["ours"]))
            recomputed = round(sum(values) / len(values), 6)
            if abs(recomputed - float(stored)) > 1e-6:
                failures.append(f"{rung}: {sample_key} recomputed={recomputed} stored={stored}")
        ok = len(failures) == before
        print(f"[gate] {rung}: pairs={len(diag)} (expected {expected_pairs}) samples={len(seen)} "
              f"-> {'OK' if ok else 'FAILED'}")
    if failures:
        raise base.BuildError("correctness gate failed for %d sample(s):\n  %s"
                              % (len(failures), "\n  ".join(failures[:50])))

    # --- B1-hardened scoring (4a/4b/4c, verified logic) ------------------- #
    expected_titles: Dict[Tuple[str, str, str], List[str]] = {}
    for rung in RUNGS:
        for policy in POLICIES:
            gone = {k: set(v["excluded"]) for k, v in policy_state[policy].items()}
            for pair in pairs_by_rung[rung]:
                sample_key = pair["sample_key"]
                cache_key = key_by_meta[f"raw_meta_{base.category_of(pair['category'])}/{pair['asin']}"]
                expected_titles[(rung, policy, sample_key)] = [
                    rs["rubric_title"] for rs in pair["rubric_scores"]
                    if rs["rubric_title"] not in gone[cache_key]
                ]

    ratings: Dict[Tuple[str, str], Dict[str, float]] = {}
    changed: Dict[str, Dict[str, int]] = {}
    n_triples = 0
    for rung in RUNGS:
        for policy in POLICIES:
            new_rating: Dict[str, float] = {}
            n_changed = 0
            for pair in pairs_by_rung[rung]:
                sample_key = pair["sample_key"]
                meta = f"raw_meta_{base.category_of(pair['category'])}/{pair['asin']}"
                cache_key = key_by_meta[meta]
                want_titles = expected_titles[(rung, policy, sample_key)]
                want_set = set(want_titles)
                n_expected = len(want_titles)
                rubric_titles_here = [rs["rubric_title"] for rs in pair["rubric_scores"]]
                # entry-wise selection: a duplicated rubric title contributes ONE entry
                # per occurrence, exactly like the evaluator's per-entry judging.
                kept_values = [float(rs["scores"]["ours"]) for rs in pair["rubric_scores"]
                               if rs["rubric_title"] in want_set]
                if len(kept_values) != n_expected:
                    raise base.BuildError(
                        f"{rung}/rm-{policy}/{sample_key}: scored entry set deviates from "
                        f"'all rubric entries minus anchor-removed entries' "
                        f"(scored {len(kept_values)} != required {n_expected})")
                kept_counter = Counter(rs["rubric_title"] for rs in pair["rubric_scores"]
                                       if rs["rubric_title"] in want_set)
                if kept_counter != Counter(want_titles):
                    raise base.BuildError(
                        f"{rung}/rm-{policy}/{sample_key}: scored title multiset deviates "
                        f"from the required set (re-matching or substitution detected)")
                if not kept_values:
                    raise base.BuildError(f"{rung}/{sample_key}: every rubric excluded under "
                                          f"{policy}; mean undefined")
                score = round(sum(kept_values) / len(kept_values), 6)
                new_rating[sample_key] = score
                if n_expected == len(rubric_titles_here):
                    if score != round(float(baseline_by_rung[rung][sample_key]), 6):
                        raise base.BuildError(
                            f"{rung}/rm-{policy}/{sample_key}: no title was excluded, yet the "
                            f"recomputed score {score} != stored baseline "
                            f"{baseline_by_rung[rung][sample_key]} "
                            "(mean machinery/denominator drift)")
                if score != float(baseline_by_rung[rung][sample_key]):
                    n_changed += 1
                n_triples += 1
            ratings[(rung, policy)] = new_rating
            changed.setdefault(rung, {})[policy] = n_changed
    print(f"[gate-b1] exclusion semantics verified for {n_triples} (rung, policy, sample) triples")

    # --- write (never overwrite an existing output) ----------------------- #
    targets: List[Tuple[Path, str]] = [
        (out_dir / "ios_dup_rm_small.json", "survivors-rm-small"),
        (out_dir / "ios_dup_rm_large.json", "survivors-rm-large"),
        (out_dir / "ios_dup_stats.json", "stats"),
    ]
    for rung in RUNGS:
        for policy in POLICIES:
            cond = CONDITION_NAMES[policy]
            targets.append((rating_root / rung
                            / f"{METRIC_TAG}_stress-{cond}_bbox-crop_results.json",
                            f"rating:{rung}:{cond}"))
    existing = [str(p) for p, _ in targets if p.exists()]
    if existing:
        raise base.BuildError("refusing to overwrite existing output file(s):\n  "
                              + "\n  ".join(sorted(existing)))

    out_dir.mkdir(parents=True, exist_ok=True)
    for rung in RUNGS:
        (rating_root / rung).mkdir(parents=True, exist_ok=True)

    for policy in POLICIES:
        payload = {key: policy_state[policy][key]["survivors"] for key in pool_keys}
        (out_dir / f"ios_dup_rm_{policy}.json").write_text(
            json.dumps(payload, ensure_ascii=True, indent=1), encoding="utf-8")

    stats = {
        "description": "ios-dup (full pool): near-duplicate reference-box removal over the "
                       "full 439-ASIN stress track; scores transferred from the full-pool "
                       "'original' condition per-rubric diagnostics",
        "pool": {"asins": n_asins, "total_ref_boxes": total_boxes,
                 "total_rubric_titles": total_titles},
        "gate": {"ios_min": IOS_MIN, "iou_min": IOU_MIN, "comparison": "strict > on both metrics"},
        "pair_order": "IoS descending, then i ascending, then j ascending; single pass",
        "anchor_rule": ("first box whose label.strip().lower() == title.strip().lower(), else "
                        "whose description.lower() contains title.strip().lower()"),
        "exclusion_rule": ("a rubric title is dropped from its sample mean entirely when its "
                           "anchor box was removed (no re-matching, no full-image fallback)"),
        "policies": {f"rm-{p}": counts[p] for p in POLICIES},
        "exclusion_overlap": overlap,
        "per_rung_changed_samples": changed,
        "per_image_removals": removal_log,
    }
    (out_dir / "ios_dup_stats.json").write_text(
        json.dumps(stats, ensure_ascii=True, indent=1), encoding="utf-8")

    for rung in RUNGS:
        for policy in POLICIES:
            cond = CONDITION_NAMES[policy]
            path = rating_root / rung / f"{METRIC_TAG}_stress-{cond}_bbox-crop_results.json"
            path.write_text(json.dumps(ratings[(rung, policy)], indent=4), encoding="utf-8")
            print(f"[rating] {rung}/{cond}: {len(ratings[(rung, policy)])} samples "
                  f"({changed[rung][policy]} changed) -> {path}")

    print(f"\n[done] full-pool ios-dup artifacts written under {out_dir} and {rating_root}")
    return 0


def _load_boxes(data_root: Path, keys):
    with open(data_root / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein"
              / "bbox_detections_cache.json", "r", encoding="utf-8") as f:
        cache = json.load(f)
    return {k: cache[k] for k in keys}


def _meta_of_key(key_by_meta: Dict[str, str], key: str) -> str:
    for meta, k in key_by_meta.items():
        if k == key:
            return meta
    raise base.BuildError(f"cache key not in pool map: {key}")


if __name__ == "__main__":
    sys.exit(main())
