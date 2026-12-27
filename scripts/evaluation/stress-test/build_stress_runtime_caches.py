#!/usr/bin/env python3
"""Build per-condition runtime bbox-detection caches for the localization-error stress test.

For each of the 17 localization-error conditions this script copies the flux-klein
model cache and overwrites the 89 REFERENCE-image entries with the re-keyed
perturbation boxes, writing (atomically, tmp+rename):
    outputs/bbox_crop_eval/stress-test/flux-klein/cache_<cond>.json
The SDG (variation_*) keys are inherited untouched, so 'ours' judging can reuse
every existing detection and the 32B bbox detector never has to load.

A per-condition sanity report is printed (ref keys overwritten, total key count,
ref-rubric match rate via the evaluator's matcher) and an audit of the few
'wrong-box' rubric matches caused by drop_1..drop_5 is written to
outputs/bbox_crop_eval/stress-test/wrong_box_audit.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rekey_errorwise_bbox as rk  # single source of truth for evaluator cache keys

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
DATA_ROOT = rk.DATA_ROOT

SOURCE_CACHE = DATA_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein" / "bbox_detections_cache.json"
REKEYED_DIR = THIS_DIR / "errorwise_bbox" / "rekeyed"
OUT_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "stress-test" / "flux-klein"
STOP = REPO_ROOT / "outputs" / "bbox_crop_eval" / "stress-test"

CONDITIONS = rk.CONDITIONS
N_EXPECTED = 89
# Same ladder the runner uses (scripts/evaluation/execution/run_stress-test_bbox-crop.sh).
RUNG_LIST = [
    "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]
EXPECTED_RUNG_PAIRS = {"original": 135, "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 135,
                       "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 136}
# SDG images PIL cannot load at all, so no detector (32B or otherwise) can produce a detection
# for them: the evaluator always skips them in batch_detect_bboxes (their pair is dropped with
# '[Error] Failed to load image'). Seeding a detection is impossible. Each is instead seeded as
# an EMPTY box list under its exact evaluator portable key, so the evaluator has zero pending
# tasks (the 32B detector never boots), marks the pair missing_in_sdg, and scores it 0.0 with
# status 'Very Poor (Missing)'. Identical in every condition cache, so the perturbation delta is
# a constant 0 for that sample key.
SENTINEL_SDG_KEYS = {
    ("noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10", "B01GHQMIKU", "variation_2.jpg"):
        "10-byte ASCII stub 'not a jpeg', PIL cannot identify it; no detection can ever be produced",
}
EXPECTED_RATES = {
    **{c: 100.0 for c, _ in CONDITIONS if not c.startswith("drop-")},
    "drop-1": 93.0, "drop-2": 85.9, "drop-3": 79.2, "drop-4": 72.3, "drop-5": 65.5,
}
EXPECTED_WRONG_BOX = {"drop-1": 2, "drop-2": 2, "drop-3": 2, "drop-4": 3, "drop-5": 5}


def load_rekeyed(cond: str) -> Dict[str, List[dict]]:
    path = REKEYED_DIR / f"{cond}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run rekey_errorwise_bbox.py --cond {cond} first")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def match_box_index(boxes: List[dict], title: str) -> Optional[int]:
    """Evaluator matcher: first box with label==title or title inside description."""
    tl = title.strip().lower()
    for i, b in enumerate(boxes):
        label = str(b.get("label", "")).strip().lower()
        if label == tl or tl in str(b.get("description", "")).lower():
            return i
    return None


def atomic_dump(obj, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(dest)


def rung_sdg_dir(rung: str):
    return DATA_ROOT / "samples" / "amzn_distorted" / "flux-klein" / rung


def evaluator_sdg_key(rung: str, category: str, asin: str, fname: str, titles: List[str]) -> str:
    """Portable cache key for an SDG variation image (mirrors VLMDetector.get_cache_key)."""
    rel = f"samples/amzn_distorted/flux-klein/{rung}/raw_meta_{category}/{asin}/{fname}"
    titles_str = "_".join(sorted(titles))
    return f"{Path(fname).name}_{hashlib.md5((rel + '_' + titles_str).encode('utf-8')).hexdigest()}"


def check_rung_coverage(cache_keys: set, rows, rubrics_by_old_key) -> Dict[str, dict]:
    """Per-rung SDG/ref key coverage for the 89-ASIN stress scope.

    Returns {rung: {pairs, ref_keys_present, sdg_keys_present,
                    missing: [...], unloadable: [...]}}. A missing key means the
    evaluator would queue a 32B detection for it at run time.
    """
    out = {}
    for rung in RUNG_LIST:
        sdg_base = rung_sdg_dir(rung)
        pairs = 0
        missing = []
        unloadable = []
        for row in rows:
            cat, asin = row["category"], row["asin"]
            titles = rubrics_by_old_key[row["cache_key"]]
            ref_rel = f"assets/data/amzn/raw_meta_{cat}/{asin}/reference.jpg"
            ref_key = f"reference.jpg_{hashlib.md5((ref_rel + '_' + '_'.join(sorted(titles))).encode('utf-8')).hexdigest()}"
            if ref_key not in cache_keys:
                missing.append({"rung": rung, "asin": asin, "kind": "reference", "key": ref_key})
            d = sdg_base / f"raw_meta_{cat}" / asin
            if not d.exists():
                missing.append({"rung": rung, "asin": asin, "kind": "sdg_dir", "path": str(d)})
                continue
            for p in sorted(d.glob("variation_*.jpg")):
                pairs += 1
                if not is_loadable_image(p):
                    unloadable.append({"rung": rung, "asin": asin, "file": p.name,
                                       "path": str(p), "size_bytes": p.stat().st_size,
                                       "detail": describe_unloadable(p)})
                    continue
                key = evaluator_sdg_key(rung, cat, asin, p.name, titles)
                if key not in cache_keys:
                    missing.append({"rung": rung, "asin": asin, "kind": "sdg",
                                    "file": p.name, "key": key})
        out[rung] = {"pairs": pairs,
                     "sdg_images": pairs - len(unloadable),
                     "missing": missing,
                     "unloadable": unloadable}
    return out


def is_loadable_image(path: Path) -> bool:
    """True if PIL can identify the file as an image (the evaluator crops every SDG image)."""
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def describe_unloadable(path: Path) -> str:
    try:
        head = path.read_bytes()[:32]
    except Exception as e:
        return f"unreadable: {e}"
    if head.startswith(b"\xff\xd8\xff"):
        return "corrupt JPEG header"
    return f"not an image (leading bytes {head[:16]!r})"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build per-condition stress-test bbox caches")
    ap.add_argument("--cond", default="all", help="condition slug or 'all'")
    ap.add_argument("--source_cache", default=str(SOURCE_CACHE))
    args = ap.parse_args()

    wanted = [c for c, _ in CONDITIONS] if args.cond == "all" else [args.cond]
    for c in wanted:
        if c not in [s for s, _ in CONDITIONS]:
            print(f"[Error] unknown condition '{c}'")
            return 2
    if not Path(args.source_cache).exists():
        print(f"[Error] source cache missing: {args.source_cache}")
        return 1

    base_cache = json.load(open(args.source_cache, "r", encoding="utf-8"))
    n_src = len(base_cache)
    rows = rk.read_index()
    key_map = rk.build_key_map(rows)                 # old cache_key -> evaluator key
    rubrics = {r["cache_key"]: rk.load_rubric_titles(r["category"], r["asin"]) for r in rows}
    n_rubrics = sum(len(t) for t in rubrics.values())
    base_rekeyed = load_rekeyed("original")

    print(f"[Load] source cache {args.source_cache}: {n_src} keys")
    print(f"[Load] {len(rows)} reference items, {n_rubrics} rubric titles\n")

    # SDG coverage of the source cache, before any overwrite (ref keys pass through unchanged).
    coverage = check_rung_coverage(set(base_cache), rows, rubrics)
    # Add the sentinel SDG keys the runner needs, then re-check: after seeding, no LOADABLE
    # image may remain uncached (otherwise the 32B detector would boot at run time).
    seeded_keys = {}
    for (rung, asin, fname), why in SENTINEL_SDG_KEYS.items():
        row = next(r for r in rows if r["asin"] == asin)
        seeded_keys[evaluator_sdg_key(rung, row["category"], asin, fname,
                                      rubrics[row["cache_key"]])] = []
    all_keys = set(base_cache) | set(seeded_keys)
    seeded_coverage = check_rung_coverage(all_keys, rows, rubrics)
    cov_failures = 0
    print("[Coverage] per-rung SDG + reference key coverage over the 89-ASIN stress scope:")
    for rung, cov in coverage.items():
        seeded = seeded_coverage[rung]
        # For each rung: detected misses minus the ones only resolvable by an unloadable file.
        unresolved = [m for m in seeded["missing"]
                      if not (m["kind"] == "sdg" and (rung, m["asin"], m["file"]) in SENTINEL_SDG_KEYS)]
        unexpected_unloadable = [u for u in seeded["unloadable"]
                                 if (rung, u["asin"], u["file"]) not in SENTINEL_SDG_KEYS]
        n_sent_in_rung = sum(1 for (rg, _a, _f) in SENTINEL_SDG_KEYS if rg == rung)
        ok = (seeded["pairs"] == EXPECTED_RUNG_PAIRS[rung]
              and seeded["sdg_images"] == seeded["pairs"] - n_sent_in_rung
              and not unresolved and not unexpected_unloadable)
        if not ok:
            cov_failures += 1
        print(f"  [{'OK ' if ok else 'FAIL'}] {rung}")
        print(f"          sdg pairs={seeded['pairs']} (expect {EXPECTED_RUNG_PAIRS[rung]}) "
              f"loadable={seeded['sdg_images']} unloadable={len(seeded['unloadable'])} "
              f"uncached_and_loadable={len(unresolved)}")
        for u in seeded["unloadable"]:
            reason = SENTINEL_SDG_KEYS.get((rung, u["asin"], u["file"]), "UNEXPECTED")
            print(f"          [unloadable] {u['asin']}/{u['file']}: {u['detail']} | {reason}")
        for m in unresolved:
            print(f"          [MISSING] {m}")
    if cov_failures:
        failures = cov_failures
    else:
        failures = 0

    # Cache-level invariants checked once, then applied per condition.
    n_expected_total = n_src + len(SENTINEL_SDG_KEYS)
    sentinel_rows = [(row, rung, asin, fname, why) for (rung, asin, fname), why in SENTINEL_SDG_KEYS.items()
                     for row in rows if row["asin"] == asin]

    report = []
    audit: Dict[str, List[dict]] = {}

    for cond in wanted:
        rekeyed = load_rekeyed(cond)
        present = [k for k in rekeyed if k in base_cache]
        if len(present) != N_EXPECTED:
            print(f"[FAIL] {cond}: {len(present)}/{N_EXPECTED} re-keyed ref keys found in source cache")
            failures += 1
            continue

        new_cache = dict(base_cache)
        for k, boxes in rekeyed.items():
            new_cache[k] = boxes
        for row, rung, asin, fname, why in sentinel_rows:
            key = evaluator_sdg_key(rung, row["category"], asin, fname, rubrics[row["cache_key"]])
            new_cache[key] = []          # empty box list -> pair scored 0.0 'Very Poor (Missing)'
        if len(new_cache) != n_expected_total:
            print(f"[FAIL] {cond}: n_total_keys={len(new_cache)} != {n_expected_total} "
                  f"(source {n_src} + {len(sentinel_rows)} sentinel)")
            failures += 1
            continue
        dest = OUT_DIR / f"cache_{cond}.json"
        atomic_dump(new_cache, dest)

        matched = sum(
            1 for ok, new in key_map.items() if new in rekeyed
            for t in rubrics[ok]
            if match_box_index(rekeyed[new], t) is not None
        )
        rate = 100.0 * matched / max(1, n_rubrics)
        expected = EXPECTED_RATES[cond]
        rate_ok = abs(rate - expected) <= 0.15
        print(f"[{'OK ' if rate_ok else 'WARN'}] {cond:9s} ref_keys_overwritten={N_EXPECTED} "
              f"total_keys={len(new_cache)} match_rate={rate:5.1f}% (expect {expected:.1f}%) -> {dest.name}")
        if not rate_ok:
            failures += 1
        report.append({"cond": cond, "n_ref_keys_overwritten": N_EXPECTED, "n_total_keys": len(new_cache),
                       "n_rubrics_matched": matched, "n_rubrics_total": n_rubrics,
                       "ref_match_rate_pct": round(rate, 2), "expected_match_rate_pct": expected,
                       "cache_file": str(dest)})

        if cond.startswith("drop-"):
            items = []
            for ok, new in key_map.items():
                if new not in rekeyed:
                    continue
                b_new, b_base = rekeyed[new], base_rekeyed.get(new, [])
                for title in rubrics[ok]:
                    i_new = match_box_index(b_new, title)
                    if i_new is None:
                        continue  # rubric box deleted -> full-image crop fallback (by design)
                    i_base = match_box_index(b_base, title)
                    if i_base is None:
                        continue
                    if str(b_new[i_new].get("label", "")).strip().lower() != str(b_base[i_base].get("label", "")).strip().lower():
                        items.append({
                            "cond": cond,
                            "reference_key": new,
                            "rubric_title": title,
                            "baseline_label": b_base[i_base].get("label"),
                            "perturbed_label": b_new[i_new].get("label"),
                            "baseline_bbox": b_base[i_base].get("bbox"),
                            "perturbed_bbox": b_new[i_new].get("bbox"),
                        })
            audit[cond] = items

    wanted_conds = [c for c, _ in CONDITIONS]
    ALL_SLUGS = set(wanted_conds)
    ALL_DROP_SLUGS = {c for c in ALL_SLUGS if c.startswith("drop-")}
    is_full_run = set(wanted) == ALL_SLUGS

    sentinel_report = []
    for (rung, asin, fname), why in SENTINEL_SDG_KEYS.items():
        row = next(r for r in rows if r["asin"] == asin)
        sentinel_report.append({
            "rung": rung, "asin": asin, "file": fname, "reason": why,
            "key": evaluator_sdg_key(rung, row["category"], asin, fname, rubrics[row["cache_key"]]),
            "boxes": []})

    coverage_report = {
        rung: {"pairs": cov["pairs"], "loadable_images": cov["sdg_images"],
               "expected_pairs": EXPECTED_RUNG_PAIRS[rung],
               "missing_keys": cov["missing"], "unloadable": cov["unloadable"],
               "coverage_ok": (cov["pairs"] == EXPECTED_RUNG_PAIRS[rung] and not cov["missing"])}
        for rung, cov in seeded_coverage.items()}

    def report_payload(entries) -> dict:
        return {"conditions": entries, "n_source_keys": n_src, "n_reference_items": len(rows),
                "n_rubric_titles_total": n_rubrics,
                "n_total_keys_per_condition": n_expected_total,
                "run_scope": ("all" if is_full_run else "subset"),
                "requested_conditions": wanted,
                "sdg_coverage": coverage_report,
                "sentinel_sdg_keys": sentinel_report}

    def audit_payload(by_cond) -> dict:
        counts = {c: len(by_cond.get(c, [])) for c in sorted(set(by_cond))}
        complete = set(by_cond) == ALL_DROP_SLUGS
        audit_ok = (counts == EXPECTED_WRONG_BOX) if complete else None
        return {
            "note": "wrong-box match = the evaluator matcher resolves the rubric title to a box with a different label than in the original condition; deleted boxes are excluded (full-image crop fallback)",
            "counts_by_cond": counts,
            "expected_counts": EXPECTED_WRONG_BOX,
            "matches_expected": audit_ok,
            "run_scope": ("all" if is_full_run else "subset"),
            "audit_complete_for_all_drop_conditions": complete,
            "items": [i for items in by_cond.values() for i in items],
        }

    if is_full_run:
        # Full run: canonical global artifacts.
        atomic_dump(report_payload(report), STOP / "cache_build_report.json")
        audit_doc = audit_payload({c: audit[c] for c in sorted(audit)})
        atomic_dump(audit_doc, STOP / "wrong_box_audit.json")
        counts = audit_doc["counts_by_cond"]
        print(f"\n[Audit] wrong-box match counts: {'  '.join(f'{c}={v}' for c, v in counts.items())}")
        print(f"[Audit] expected 2/2/2/3/5 -> {'MATCH' if audit_doc['matches_expected'] else 'MISMATCH'} "
              f"; {STOP/'wrong_box_audit.json'}")
        if not audit_doc["matches_expected"]:
            failures += 1
    else:
        # Subset run: never clobber the canonical artifacts; write per-condition side files.
        print(f"\n[Scope] subset run ({len(wanted)} condition(s)); canonical "
              f"cache_build_report.json / wrong_box_audit.json are left untouched.")
        by_report: Dict[str, dict] = {}
        by_audit: Dict[str, List[dict]] = {}
        for entry in report:
            by_report[entry["cond"]] = entry
        for cond, items in audit.items():
            by_audit[cond] = items
        for cond in wanted:
            entry = by_report.get(cond)
            entries = [entry] if entry is not None else []
            atomic_dump(report_payload(entries),
                        STOP / f"cache_build_report.{cond}.json")
            if cond in by_audit:
                atomic_dump(audit_payload({cond: by_audit[cond]}),
                            STOP / f"wrong_box_audit.{cond}.json")
            print(f"[Scope]   wrote cache_build_report.{cond}.json"
                  + (f" + wrong_box_audit.{cond}.json" if cond in by_audit else ""))
        # A subset cannot verify the 2/2/2/3/5 expectation (drop_* conditions are missing);
        # that cross-condition check belongs to a full run and is not a subset failure.
        missing_drops = sorted(ALL_DROP_SLUGS - set(wanted))
        if missing_drops:
            print(f"[Note] drop-* conditions not requested ({', '.join(missing_drops)}); "
                  f"the canonical wrong_box_audit.json must come from a `--cond all` run.")

    if failures:
        print(f"\n[Error] {failures} check(s) failed.")
        return 1
    print(f"\n[Done] {len(wanted)} condition cache(es) built under {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
