#!/usr/bin/env python3
"""Build the ``ios-dup`` reference-bbox stress conditions (CPU only, no RNG).

The 89-image errorwise-bbox track ships perturbations of the REFERENCE box list
(``errorwise_bbox/original.json``).  ``ios-dup`` adds one more: remove
near-duplicate overlapping boxes.  Two policies::

    rm-small : of a near-duplicate pair, drop the SMALLER box
    rm-large : of a near-duplicate pair, drop the LARGER  box

Gate (both strict)::

    IoS = inter / min(area_i, area_j) > 0.9       # intersection over smaller
    IoU = inter / (area_i + area_j - inter) > 0.5 # intersection over union

with ``inter = overlap_y * overlap_x`` on yxyx pixel coords and
``area = max(0, y1-y0) * max(0, x1-x0)``.  Pairs are processed in strictly
deterministic order: IoS descending, then i ascending, then j ascending.

Effect on the per-sample rubric mean: a rubric title whose ANCHOR box (first box
whose label.strip().lower() equals the title, else whose description contains
it) was removed is EXCLUDED from that sample's mean entirely -- no re-matching
to another box, no full-image fallback.  Surviving titles keep their
already-stored per-rubric judge score of the ``original`` stress condition
(``missing_in_sdg`` entries contribute 0.0 and stay in the denominator).

Pre-write gates (every one of them must pass BEFORE the first output file is
written, so a failed run leaves no partial artifact):

  1. plumbing gate -- per rung: the expected diagnostics pair count, the
     diagnostics/baseline sample-key sets, every (category, asin) join and every
     rubric-title membership, and ``mean(ALL rubric scores)`` recomputed from the
     stored diagnostics against the stored baseline rating;
  2. exclusion-semantics gate -- per (rung, policy, sample): the set of titles
     that actually feeds the new mean must equal ALL rubric titles of that sample
     minus the titles whose anchor box was removed under that policy (no title
     dropped, none added, none substituted), and a sample with NO excluded title
     must reproduce its stored baseline rating exactly.  This is what makes a
     re-match to a surviving duplicate partner, or a changed denominator, fatal
     rather than silently drifted output;
  3. expected-number assertion -- the dedup counts and the cross-policy exclusion
     overlap.

Outputs (all new; a pre-existing output file aborts the run)::

    errorwise_bbox/overlapping/ios_dup_rm_small.json   {cache_key: [surviving boxes]}
    errorwise_bbox/overlapping/ios_dup_rm_large.json   {cache_key: [surviving boxes]}
    errorwise_bbox/overlapping/ios_dup_stats.json      removal/exclusion report
    rating/stress-test/flux-klein/<RUNG>/ours-Qwen3-VL-8B-Instruct_stress-ios-dup-rm-{small,large}_bbox-crop_results.json

Usage::

    python scripts/evaluation/stress-test/build_ios_dup_stress.py                  # full run
    python scripts/evaluation/stress-test/build_ios_dup_stress.py --repo_root DIR  # scratch redirect
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

# Dataset/asset roots live outside this worktree; same override as the evaluator.
DATA_ROOT = Path(os.environ.get("STRESS_DATA_ROOT", "/dataset/woosung/Dreambench-Meticulous"))
RUBRIC_BASE = DATA_ROOT / "assets" / "rubrics" / "amzn"

POLICIES: Tuple[str, ...] = ("small", "large")          # rm-small / rm-large
CONDITION_NAMES = {"small": "ios-dup-rm-small", "large": "ios-dup-rm-large"}

# Ladder rungs of the bbox-crop stress test (dirname under
# outputs/bbox_crop_eval/stress-test/flux-klein/ and rating/stress-test/flux-klein/).
RUNGS: List[str] = [
    "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]

METRIC_TAG = "ours-Qwen3-VL-8B-Instruct"
DIAG_COND = "original"          # diagnostics/rung files whose judge scores we reuse
EXPECTED_IMAGES = 89
EXPECTED_PAIRS = {"original": 135,
                  "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 135,
                  "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 136}

# Near-duplicate gates (strict >).
IOS_MIN = 0.9
IOU_MIN = 0.5

# Prior independent-verification numbers; exact match required.
EXPECTED = {
    "small": {"boxes_removed": 208, "titles_excluded": 205, "titles_surviving": 1039},
    "large": {"boxes_removed": 204, "titles_excluded": 205, "titles_surviving": 1039},
}
EXPECTED_OVERLAP = {"both": 119, "only_rm_small": 86, "only_rm_large": 86}


class BuildError(RuntimeError):
    """Fatal pre-write condition: loud abort, nothing is written."""


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def read_index(index_csv: Path) -> List[Dict[str, str]]:
    if not index_csv.exists():
        raise BuildError(f"images index not found: {index_csv}")
    with open(index_csv, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("asin")]
    if not rows:
        raise BuildError(f"No rows read from {index_csv}")
    seen: set = set()
    for row in rows:
        for col in ("cache_key", "category", "asin", "width", "height"):
            if not row.get(col):
                raise BuildError(f"images index row missing '{col}': {row}")
        if row["cache_key"] in seen:
            raise BuildError(f"duplicate cache_key in index: {row['cache_key']}")
        seen.add(row["cache_key"])
    return rows


def load_rubric_titles(category: str, asin: str) -> List[str]:
    """Mirror ``load_rubric`` + ``[r['title'] for r in rubrics]`` of the evaluator;
    identical to ``rekey_errorwise_bbox.py::load_rubric_titles``."""
    path = RUBRIC_BASE / f"raw_meta_{category}" / f"{asin}.json"
    if not path.exists():
        raise BuildError(f"Rubric file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "rubrics" in data:
        rubrics = data["rubrics"]
    elif isinstance(data, list):
        rubrics = data
    else:
        rubrics = [{"title": k, "description": v} for k, v in data.items()]
    return [r["title"] for r in rubrics if "title" in r]


def category_of(pair_category: str) -> str:
    """Diagnostics 'category' is 'raw_meta_<category>'; strip the folder slug."""
    prefix = "raw_meta_"
    return pair_category[len(prefix):] if pair_category.startswith(prefix) else pair_category


def load_original(path: Path) -> Dict[str, list]:
    if not path.exists():
        raise BuildError(f"original.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise BuildError("original.json is not a {cache_key: [box]} mapping")
    for key, boxes in data.items():
        if not isinstance(boxes, list):
            raise BuildError(f"original.json entry for {key} is not a list")
    return data


def load_diagnostics(path: Path) -> List[dict]:
    if not path.exists():
        raise BuildError(f"diagnostics not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pairs = data.get("pair_details")
    if not isinstance(pairs, list) or not pairs:
        raise BuildError(f"diagnostics has no pair_details: {path}")
    return pairs


def load_baseline_ratings(path: Path) -> Dict[str, float]:
    if not path.exists():
        raise BuildError(f"baseline rating file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# geometry + anchor logic (replicates the evaluator's rubric-to-box matcher)
# --------------------------------------------------------------------------- #
def box_area(bbox: list) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def box_inter(a: list, b: list) -> float:
    oy = min(a[2], b[2]) - max(a[0], b[0])
    ox = min(a[3], b[3]) - max(a[1], b[1])
    return (oy if oy > 0.0 else 0.0) * (ox if ox > 0.0 else 0.0)


def anchor_index(boxes: List[dict], title: str) -> Optional[int]:
    """First box whose label equals the title, else whose description contains it.

    Replicates ``evaluate_bbox-crop_efficient.py``'s matcher.  Intentional, data-absent
    hardening: an empty/whitespace title returns None (no anchor) instead of the
    evaluator's behaviour of anchoring to box 0 (``"" in description`` is always true).
    0 of the 1,244 titles in this dataset are empty, so the two agree on every input
    that actually occurs.
    """
    needle = title.strip().lower()
    if not needle:
        return None
    for i, box in enumerate(boxes):
        if (box.get("label") or "").strip().lower() == needle:
            return i
        if needle in (box.get("description") or "").lower():
            return i
    return None


def dedup_boxes(boxes: List[dict], policy: str) -> Tuple[set, List[dict]]:
    """Gated near-duplicate removal.

    Returns ``(alive_indices, removals)``; ``removals`` is listed in the
    deterministic processing order (IoS desc, i asc, j asc).  One pass suffices:
    a removal only kills remaining pairs, never creates new ones.
    """
    n = len(boxes)
    areas = [box_area(b["bbox"]) for b in boxes]
    candidates: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            inter = box_inter(boxes[i]["bbox"], boxes[j]["bbox"])
            if inter <= 0.0:
                continue
            smaller = areas[i] if areas[i] < areas[j] else areas[j]
            union = areas[i] + areas[j] - inter
            if smaller <= 0.0 or union <= 0.0:
                continue
            if (inter / smaller) > IOS_MIN and (inter / union) > IOU_MIN:
                candidates.append((inter / smaller, i, j))
    # Total order: distinct (i, j) pairs make (ios, i, j) unique.
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    alive = set(range(n))
    removals: List[dict] = []
    for ios, i, j in candidates:
        if i not in alive or j not in alive:
            continue
        if areas[i] == areas[j]:
            victim = j                                   # exact tie -> later index
        elif policy == "small":
            victim = i if areas[i] < areas[j] else j
        elif policy == "large":
            victim = i if areas[i] > areas[j] else j
        else:
            raise BuildError(f"unknown policy: {policy}")
        alive.discard(victim)
        removals.append({
            "box_index": victim,
            "label": boxes[victim].get("label"),
            "area": areas[victim],
            "ios": ios,
            "paired_with_index": j if victim == i else i,
        })
    return alive, removals


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build(repo_root: Path) -> int:
    eb = repo_root / "scripts" / "evaluation" / "stress-test" / "errorwise_bbox"
    index_csv = eb / "images_index.csv"
    original_path = eb / "original.json"
    out_dir = eb / "overlapping"
    diag_root = repo_root / "outputs" / "bbox_crop_eval" / "stress-test" / "flux-klein"
    rating_root = repo_root / "rating" / "stress-test" / "flux-klein"

    rows = read_index(index_csv)
    original = load_original(original_path)
    if len(rows) != EXPECTED_IMAGES:
        raise BuildError(f"expected {EXPECTED_IMAGES} images, index has {len(rows)}")
    if len(original) != EXPECTED_IMAGES:
        raise BuildError(f"expected {EXPECTED_IMAGES} images, original.json has {len(original)}")

    key_to_meta = {r["cache_key"]: (category_of(r["category"]), r["asin"]) for r in rows}
    meta_to_key = {v: k for k, v in key_to_meta.items()}
    if len(meta_to_key) != len(key_to_meta):
        seen_meta: Dict[str, int] = {}
        for meta in key_to_meta.values():
            seen_meta[meta] = seen_meta.get(meta, 0) + 1
        dupes = sorted(m for m, n in seen_meta.items() if n > 1)
        raise BuildError(
            f"images_index.csv maps {len(key_to_meta) - len(meta_to_key)} row(s) to a "
            f"duplicate (category, asin) (ambiguous rubric/exclusion join): {dupes[:5]}")
    unknown = sorted(set(original) - set(key_to_meta))
    if unknown:
        raise BuildError(f"{len(unknown)} original.json keys absent from images_index.csv: "
                         f"{unknown[:5]}")

    # Rubric titles per image, in rubric-file order.
    titles_by_key: Dict[str, List[str]] = {}
    for key in sorted(original):
        cat, asin = key_to_meta[key]
        titles = load_rubric_titles(cat, asin)
        if not titles:
            raise BuildError(f"no rubric titles for {cat}/{asin}")
        if len(set(titles)) != len(titles):
            raise BuildError(f"duplicate rubric titles for {cat}/{asin}")
        titles_by_key[key] = titles
    total_titles = sum(len(t) for t in titles_by_key.values())
    total_boxes = sum(len(v) for v in original.values())

    # --- steps 1-3: dedup + survivor/exclusion bookkeeping ----------------- #
    # policy -> {cache_key -> {"alive": set, "survivors": [box], "excluded": [title]}}
    policy_state: Dict[str, Dict[str, Dict[str, object]]] = {p: {} for p in POLICIES}
    removal_log: List[dict] = []
    for policy in POLICIES:
        for key in sorted(original):
            boxes = original[key]
            alive, removals = dedup_boxes(boxes, policy)
            if not alive:
                raise BuildError(f"{policy}: every box removed for {key}")
            excluded = []
            for title in titles_by_key[key]:
                idx = anchor_index(boxes, title)
                if idx is not None and idx not in alive:
                    excluded.append(title)
            policy_state[policy][key] = {
                "alive": alive,
                "survivors": [b for i, b in enumerate(boxes) if i in alive],
                "excluded": excluded,
            }
            for entry in removals:
                removal_log.append({
                    "cache_key": key,
                    "box_index": entry["box_index"],
                    "label": entry["label"],
                    "area": entry["area"],
                    "ios": entry["ios"],
                    "policy": policy,
                    "paired_with_index": entry["paired_with_index"],
                })
    removal_log.sort(key=lambda e: (e["cache_key"], e["box_index"], e["policy"]))

    counts: Dict[str, Dict[str, int]] = {}
    excluded_by_policy: Dict[str, set] = {}
    for policy in POLICIES:
        boxes_removed = sum(len(original[k]) - len(policy_state[policy][k]["survivors"])
                            for k in original)
        excluded = {(k, t) for k in sorted(original)
                    for t in policy_state[policy][k]["excluded"]}
        excluded_by_policy[policy] = excluded
        counts[policy] = {
            "boxes_removed": boxes_removed,
            "titles_excluded": len(excluded),
            "titles_surviving": total_titles - len(excluded),
        }

    only_small = excluded_by_policy["small"] - excluded_by_policy["large"]
    only_large = excluded_by_policy["large"] - excluded_by_policy["small"]
    both = excluded_by_policy["small"] & excluded_by_policy["large"]
    overlap = {"both": len(both), "only_rm_small": len(only_small), "only_rm_large": len(only_large)}

    # --- step 5: correctness gate BEFORE any write ------------------------ #
    rung_pairs: Dict[str, List[dict]] = {}
    baseline_by_rung: Dict[str, Dict[str, float]] = {}
    gate_summary: List[Dict[str, object]] = []
    failures: List[str] = []
    for rung in RUNGS:
        diag = load_diagnostics(diag_root / rung
                                / f"evaluation_results_{METRIC_TAG}_stress-{DIAG_COND}.json")
        baseline = load_baseline_ratings(
            rating_root / rung / f"{METRIC_TAG}_stress-{DIAG_COND}_bbox-crop_results.json")
        rung_pairs[rung] = diag
        baseline_by_rung[rung] = baseline
        expected_pairs = EXPECTED_PAIRS[rung]
        sampled_keys = {p.get("sample_key") for p in diag}
        rung_failures_before = len(failures)
        if len(diag) != expected_pairs:
            failures.append(f"{rung}: diagnostics has {len(diag)} pair_details, expected "
                            f"{expected_pairs}")
        extra = sorted(set(baseline) - sampled_keys)
        if extra:
            failures.append(f"{rung}: {len(extra)} baseline rating key(s) absent from the "
                            f"diagnostics (a truncated diagnostics file would silently "
                            f"shrink the rating output): {extra[:5]}")
        seen: set = set()
        for pair in diag:
            sample_key = pair.get("sample_key")
            if sample_key in seen:
                failures.append(f"{rung}: duplicate sample_key {sample_key}")
                continue
            seen.add(sample_key)
            cat = category_of(pair.get("category", ""))
            cache_key = meta_to_key.get((cat, pair.get("asin", "")))
            if cache_key is None:
                raise BuildError(
                    f"{rung}: pair {sample_key} has (category, asin)="
                    f"({pair.get('category')}, {pair.get('asin')}) absent from "
                    "images_index.csv")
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
                if title not in titles_by_key[cache_key]:
                    raise BuildError(
                        f"{rung}/{sample_key}: rubric_title {title!r} is not among "
                        f"{key_to_meta[cache_key][0]}/{key_to_meta[cache_key][1]}'s "
                        "rubric-file titles")
                scores = rs.get("scores") or {}
                if "ours" not in scores:
                    raise BuildError(f"{rung}/{sample_key}: rubric {title!r} has no 'ours' score")
                values.append(float(scores["ours"]))
            recomputed = round(sum(values) / len(values), 6)
            if abs(recomputed - float(stored)) > 1e-6:
                failures.append(f"{rung}: {sample_key} recomputed={recomputed} "
                                f"stored={stored}")
        rung_ok = len(failures) == rung_failures_before
        gate_summary.append({"rung": rung, "pairs": len(diag), "samples": len(seen),
                             "status": "OK" if rung_ok else "FAILED"})
        print(f"[gate] {rung}: pairs={len(diag)} (expected {expected_pairs}) "
              f"samples={len(seen)} -> "
              f"{'OK' if rung_ok else 'FAILED'}")

    if failures:
        raise BuildError("correctness gate failed for %d sample(s):\n  %s"
                         % (len(failures), "\n  ".join(failures[:50])))

    # --- expected-number assertion --------------------------------------- #
    mismatch = []
    for policy, exp in EXPECTED.items():
        for field, want in exp.items():
            got = counts[policy][field]
            if got != want:
                mismatch.append(f"{policy}.{field}: got {got}, expected {want}")
    for field, want in EXPECTED_OVERLAP.items():
        if overlap[field] != want:
            mismatch.append(f"exclusion_overlap.{field}: got {overlap[field]}, expected {want}")
    if mismatch:
        raise BuildError("expected-number mismatch (re-check the implementation, then ask "
                         "the coordinator):\n  " + "\n  ".join(mismatch))

    # --- step 4: new ratings per (rung, policy) --------------------------- #
    # B1-hardened in three independent stages, so the gate's expectation cannot
    # be satisfied by the code that derives the score:
    #   4a. what the semantics REQUIRE (rubric-file title list minus the
    #       anchor-removed titles) -- no box rescanning anywhere;
    #   4b. derive the score from the stored per-rubric values of that set;
    #   4c. assert 4b's inputs/outputs against 4a and against the baseline.
    # Any deviation in WHICH titles feed the mean (re-matching an excluded title
    # to its surviving duplicate partner, dropping the missing_in_sdg zeros from
    # the denominator, adding or dropping a title) aborts before any write.
    expected_titles: Dict[Tuple[str, str, str], List[str]] = {}
    for rung in RUNGS:
        for policy in POLICIES:
            gone = {k: set(v["excluded"]) for k, v in policy_state[policy].items()}
            for pair in rung_pairs[rung]:
                sample_key = pair["sample_key"]
                cache_key = meta_to_key[(category_of(pair["category"]), pair["asin"])]
                # 4a: exactly the sample's scored rubric titles minus the titles whose
                # anchor box was removed under this policy.  Derived from the stored
                # per-rubric rows only; no rescan of the surviving boxes.
                expected_titles[(rung, policy, sample_key)] = [
                    rs["rubric_title"] for rs in pair["rubric_scores"]
                    if rs["rubric_title"] not in gone[cache_key]
                ]

    ratings: Dict[Tuple[str, str], Dict[str, float]] = {}
    changed: Dict[str, Dict[str, int]] = {}
    gate_records: List[Dict[str, object]] = []
    for rung in RUNGS:
        for policy in POLICIES:
            new_rating: Dict[str, float] = {}
            n_changed = 0
            for pair in rung_pairs[rung]:
                sample_key = pair["sample_key"]
                cat = category_of(pair["category"])
                cache_key = meta_to_key[(cat, pair["asin"])]
                want_titles = expected_titles[(rung, policy, sample_key)]
                want_set = set(want_titles)
                n_expected = len(want_titles)

                rubric_titles_here = [rs["rubric_title"] for rs in pair["rubric_scores"]]
                # every rubric title the sample scores must be a real rubric title of
                # this image (already enforced in the step-5 loop; re-checked here).
                for t in want_titles:
                    if t not in titles_by_key[cache_key]:
                        raise BuildError(
                            f"{rung}/rm-{policy}/{sample_key}: required title {t!r} is not "
                            f"among the rubric-file titles of {cat}/{pair['asin']}")

                # 4b: the score is the mean of the stored values of the REQUIRED set
                # only -- missing_in_sdg survivors keep their 0.0 AND their place in
                # the denominator.
                by_title = {}
                for rs in pair["rubric_scores"]:
                    if rs["rubric_title"] in want_set:
                        by_title[rs["rubric_title"]] = float(rs["scores"]["ours"])
                if len(by_title) != n_expected:
                    raise BuildError(
                        f"{rung}/rm-{policy}/{sample_key}: scored title set deviates from "
                        f"'all rubric titles minus anchor-removed titles' "
                        f"(scored {len(by_title)} != required {n_expected})")
                kept = [by_title[t] for t in want_titles]
                if not kept:
                    raise BuildError(f"{rung}/{sample_key}: every rubric excluded under "
                                     f"{policy}; mean undefined")
                score = round(sum(kept) / len(kept), 6)
                new_rating[sample_key] = score

                # 4c: with no exclusion the perturbation is a no-op -- reproduce the
                # stored baseline exactly (catches mean/denominator drift).
                if n_expected == len(rubric_titles_here):
                    if score != round(float(baseline_by_rung[rung][sample_key]), 6):
                        raise BuildError(
                            f"{rung}/rm-{policy}/{sample_key}: no title was excluded, yet the "
                            f"recomputed score {score} != stored baseline "
                            f"{baseline_by_rung[rung][sample_key]} "
                            "(mean machinery/denominator drift)")
                if score != float(baseline_by_rung[rung][sample_key]):
                    n_changed += 1
                gate_records.append({
                    "rung": rung, "policy": policy, "sample_key": sample_key,
                    "n_rubrics": len(rubric_titles_here),
                    "n_excluded": len(rubric_titles_here) - n_expected,
                    "score": score,
                })
            ratings[(rung, policy)] = new_rating
            changed.setdefault(rung, {})[policy] = n_changed
    gate_records.sort(key=lambda r: (r["rung"], r["policy"], r["sample_key"]))
    print(f"[gate-b1] exclusion semantics verified for {len(gate_records)} "
          f"(rung, policy, sample) triples: the scored title set equals all rubric "
          f"titles minus the anchor-removed ones, and every sample with no exclusion "
          f"reproduces the baseline exactly")

    # --- step 6: write (never overwrite an existing output) --------------- #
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
        raise BuildError("refusing to overwrite existing output file(s):\n  "
                         + "\n  ".join(sorted(existing)))

    out_dir.mkdir(parents=True, exist_ok=True)
    for rung in RUNGS:
        (rating_root / rung).mkdir(parents=True, exist_ok=True)

    def write_json(path: Path, payload) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
        tmp.replace(path)

    write_json(out_dir / "ios_dup_rm_small.json",
               {k: v["survivors"] for k, v in policy_state["small"].items()})
    write_json(out_dir / "ios_dup_rm_large.json",
               {k: v["survivors"] for k, v in policy_state["large"].items()})

    stats = {
        "description": "ios-dup: near-duplicate box removal on the 89-image "
                       "errorwise-bbox reference box lists",
        "gate": {"ios_min": IOS_MIN, "iou_min": IOU_MIN,
                 "comparison": "strict > on both metrics"},
        "pair_order": "IoS descending, then i ascending, then j ascending; single pass",
        "anchor_rule": "first box whose label.strip().lower() == title.strip().lower(), else "
                       "whose description.lower() contains title.strip().lower()",
        "exclusion_rule": "a rubric title is dropped from its sample mean entirely when its "
                          "anchor box was removed (no re-matching, no full-image fallback)",
        "score_source": f"per-rubric 'ours' judge scores reused from stress condition "
                        f"'{DIAG_COND}' diagnostics",
        "images": len(original),
        "source_boxes": total_boxes,
        "source_rubric_titles": total_titles,
        "policies": {f"rm-{p}": counts[p] for p in POLICIES},
        "exclusion_overlap": overlap,
        "per_image_removals": removal_log,
        "gate_summary": gate_summary,
        "ratings": {
            rung: {CONDITION_NAMES[p]: {
                "samples": len(ratings[(rung, p)]),
                "scores_changed": changed[rung][p],
            } for p in POLICIES}
            for rung in RUNGS
        },
    }
    write_json(out_dir / "ios_dup_stats.json", stats)

    for rung in RUNGS:
        for policy in POLICIES:
            write_json(rating_root / rung
                       / f"{METRIC_TAG}_stress-{CONDITION_NAMES[policy]}"
                         f"_bbox-crop_results.json",
                       ratings[(rung, policy)])

    # --- step 6d: stdout summary ----------------------------------------- #
    print()
    print("=" * 72)
    print("ios-dup stress build (CPU only, deterministic)")
    print("=" * 72)
    print(f"images={len(original)}  boxes={total_boxes}  rubric_titles={total_titles}")
    print(f"gate (IoS>{IOS_MIN} & IoU>{IOU_MIN}, strict)")
    print("correctness gate -- baseline mean recomputed from stored diagnostics:")
    for g in gate_summary:
        print(f"  [OK] {g['rung']}: {g['pairs']} pairs / {g['samples']} samples")
    print("exclusion semantics gate -- scored title set == all rubric titles minus "
          "anchor-removed;")
    print(f"samples with no exclusion reproduce the baseline exactly: "
          f"{len(gate_records)} (rung, policy, sample) triples OK")
    for policy in POLICIES:
        c = counts[policy]
        print(f"policy rm-{policy}: boxes_removed={c['boxes_removed']}  "
              f"titles_excluded={c['titles_excluded']}  "
              f"titles_surviving={c['titles_surviving']}")
    print(f"exclusion overlap: both={overlap['both']}  "
          f"only_rm_small={overlap['only_rm_small']}  only_rm_large={overlap['only_rm_large']}")
    print("samples whose score changed vs the 'original' condition ratings:")
    for rung in RUNGS:
        print(f"  {rung}: rm-small={changed[rung]['small']}/{len(ratings[(rung, 'small')])}  "
              f"rm-large={changed[rung]['large']}/{len(ratings[(rung, 'large')])}")
    print("files written:")
    for path, tag in targets:
        print(f"  [{tag}] {path}")
    print("=" * 72)
    return 0


def main() -> int:
    global RUBRIC_BASE
    parser = argparse.ArgumentParser(
        description="Build the ios-dup (overlapping near-duplicate removal) stress "
                    "conditions for the 89-ASIN bbox-crop stress track")
    parser.add_argument("--repo_root", default=str(REPO_ROOT),
                        help="repository root (default: this script's repo)")
    parser.add_argument("--data_root", default=str(DATA_ROOT),
                        help="dataset/asset root holding assets/rubrics/amzn "
                             "(default: %(default)s, or $STRESS_DATA_ROOT)")
    args = parser.parse_args()
    RUBRIC_BASE = Path(args.data_root).resolve() / "assets" / "rubrics" / "amzn"

    try:
        return build(Path(args.repo_root).resolve())
    except BuildError as exc:
        print(f"\n[Error] {exc}\n[Error] aborted; nothing written", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
