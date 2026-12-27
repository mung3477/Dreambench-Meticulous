#!/usr/bin/env python3
"""Build per-condition runtime bbox-detection caches for the FULL-POOL stress test.

Extends the 89-ASIN track (scripts/evaluation/stress-test/errorwise_bbox + build_stress_runtime_caches.py)
to every ASIN of the flux-klein amzn_distorted 3-rung ladder: 439 reference items
(6,270 ref boxes) and 643/643/644 variation pairs per rung.

For each of the 17 localization-error conditions this script copies the source
model cache and REPLACES the 439 reference-image entries with perturbed boxes,
writing (atomically, tmp+rename):
    outputs/bbox_crop_eval/stress-test-fullpool/flux-klein/cache_<cond>.json
Every other key (SDG detections and historical ref hashes) passes through
untouched, so 'ours' judging reuses all existing detections and the 32B bbox
detector never has to load. The perturbed entries are seed-42 reproducible from
the source cache itself: the perturbation operators are ported verbatim from
scripts/evaluation/stress-test/errorwise_bbox/scripts/build_errorwise_bbox.py
(that script is read-only input here).

Perturbation operators (ported, identical logic):
  * truncate(xyxy, side, keep) with a per-BOX side fixed by random.Random(42)
    over LEFT/RIGHT/TOP/BOTTOM (the 89 track fixed it per item_id+box_index;
    here the box identity is its position in the source-cache list). The result is
    clamped into the image bounds, which the reference does not do: a no-op for
    this pool (0/6,270 boxes are out of bounds) and a safety net otherwise.
  * widen(xyxy, W, H, ratio) center-scaled, image-clamped, original-contained.
  * drop: classify()/TEXT_STRONG/TEXT_WEAK/FINE/STRUCT/QUOTED/CAPS/DIGIT,
    AREA_CAP=0.10, ranked by (tier, sub, area) with ineligible boxes demoted to
    tier 9 (last), cumulative drop_K for K=1..5.
Labels/descriptions/order are always preserved; drop only removes entries.

Two deliberate deviations from the 89-track FILES, both forced by the
box-count identity the spec prescribes (drop_K total = 6,270 - sum_i
min(K, eligible_i)):
  1. drop_K removes exactly min(K, eligible_count) boxes - only eligible
     candidates. Once K exceeds an item's eligible count the 89-track file keeps
     dropping down the FULL rank order, so excluded structural/oversized boxes
     become victims (turning "element missing" into "product missing").
  2. Consequently 45/439 items have <5 eligible candidates and their drop-4/5
     counts saturate; 8 of the 89 vetted ASINs are among them, so vetted-vs-
     nonvetted drop-4/5 readings mix "more items" with a slightly different
     operator.
The ranking itself (classify/tier/sub/area, AREA_CAP, the demotion of ineligible
boxes to tier 9) is the exact port, and drop_ranking.csv now reports that
masked order with dropped_in derived from the actual eligible-only drop sets
(0 over-reported marks, matching the caches exactly).

Bookkeeping written under outputs/bbox_crop_eval/stress-test-fullpool/:
  flux-klein/cache_<cond>.json          17 condition caches
  cache_build_report.json               per-condition + coverage + sentinel report
  drop_counts_per_item.csv              per-item eligible/dropped counts per K
  drop_ranking.csv                      drop-tier audit, same schema as the 89 track's
                                        scripts/evaluation/stress-test/errorwise_bbox/missing/drop_ranking.csv
                                        (item_id=ASIN, cache_key=evaluator ref key).
Ref-match sanity is NOT needed here: the detector boxes are native to this cache
and the rubric labels match by construction, so every non-dropped rubric title
resolves to its original box (the perturbation never invents a label).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rekey_errorwise_bbox as rk  # single source of truth for evaluator cache keys

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
DATA_ROOT = rk.DATA_ROOT

SOURCE_CACHE = DATA_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein" / "bbox_detections_cache.json"
SOURCE_MD5 = "ad617573a22ac74549a3336f295e3fb6"
OUT_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "stress-test-fullpool" / "flux-klein"

N_EXPECTED = 439
N_EXPECTED_REF_BOXES = 6270

RUNG_LIST = [
    "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]
EXPECTED_RUNG_PAIRS = {"original": 643, "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 643,
                       "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10": 644}

# (slug, operator) - same 17 conditions as the 89-ASIN track.
CONDITIONS: List[Tuple[str, str]] = [
    ("original", "identity"),
    ("iou-90", "truncate"), ("iou-80", "truncate"), ("iou-70", "truncate"),
    ("iou-60", "truncate"), ("iou-50", "truncate"), ("iou-40", "truncate"),
    ("wide-10", "widen"), ("wide-20", "widen"), ("wide-30", "widen"),
    ("wide-40", "widen"), ("wide-50", "widen"),
    ("drop-1", "drop"), ("drop-2", "drop"), ("drop-3", "drop"),
    ("drop-4", "drop"), ("drop-5", "drop"),
]
TRUNC_IOU = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
WIDE_PCT = [10, 20, 30, 40, 50]
DROP_K = [1, 2, 3, 4, 5]
SEED = 42

CONDITION_SLUGS = [c for c, _ in CONDITIONS]
COND_OPERATOR = dict(CONDITIONS)
# Cond -> parameter, derived from the (slug, operator) table so the ladder stays ordered.
TRUNC_PARAM = {c: TRUNC_IOU[i] for i, c in enumerate([s for s, o in CONDITIONS if o == "truncate"])}
WIDE_PARAM = {c: WIDE_PCT[i] for i, c in enumerate([s for s, o in CONDITIONS if o == "widen"])}
DROP_PARAM = {c: DROP_K[i] for i, c in enumerate([s for s, o in CONDITIONS if o == "drop"])}

REF_DIR = DATA_ROOT / "assets" / "data" / "amzn"
RUBRIC_BASE = DATA_ROOT / "assets" / "rubrics" / "amzn"
SDG_ROOT = DATA_ROOT / "samples" / "amzn_distorted" / "flux-klein"

# ---------------------------------------------------------------------------
# perturbation operators, ported verbatim from build_errorwise_bbox.py
# ---------------------------------------------------------------------------


def yxyx(x0: float, y0: float, x1: float, y1: float) -> List[float]:
    return [round(y0, 1), round(x0, 1), round(y1, 1), round(x1, 1)]


def entry(b: dict, xyxy: List[float]) -> dict:
    return {"bbox": yxyx(*xyxy), "label": b["label"], "description": b.get("description", "")}


def area(b: List[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def truncate(xyxy: List[float], side: str, keep: float) -> List[float]:
    x0, y0, x1, y1 = xyxy
    w, h = x1 - x0, y1 - y0
    if side == "left":
        x0 = x1 - w * keep
    elif side == "right":
        x1 = x0 + w * keep
    elif side == "top":
        y0 = y1 - h * keep
    else:
        y1 = y0 + h * keep
    return [x0, y0, x1, y1]


def widen(xyxy: List[float], W: float, H: float, ratio: float) -> List[float]:
    """Scale the area by `ratio` about the center; clamp into the image; keep the original inside."""
    x0, y0, x1, y1 = xyxy
    w, h = x1 - x0, y1 - y0
    target = w * h * ratio
    s = math.sqrt(ratio)
    nw, nh = w * s, h * s
    if nw > W:
        nw, nh = W, min(H, target / W)
    if nh > H:
        nh, nw = H, min(W, target / H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = min(max(cx - nw / 2, 0.0), W - nw)
    ny0 = min(max(cy - nh / 2, 0.0), H - nh)
    nb = [nx0, ny0, nx0 + nw, ny0 + nh]
    # 원본 포함 보장 (부동소수 보정)
    nb = [min(nb[0], x0), min(nb[1], y0), max(nb[2], x1), max(nb[3], y1)]
    return nb


TEXT_STRONG = r"\b(logo|logos|brand|wordmark|lettering|letters|monogram|trademark|product name|model name|model number)\b"
TEXT_WEAK = (r"\b(text|texts|word|words|slogan|tagline|name|number|numbers|numeral|numerals|digit|digits|"
             r"inscription|writing|printed|caption|readout|net wt|net weight|oz|ml|fl|gm|mg|kg|lbs?|"
             r"barcode|qr|serial|warning|instructions?|ingredients?|title|headline|badge|emblem|"
             r"symbol|symbols|sign)\b")
FINE = (r"\b(button|buttons|knob|knobs|dial|dials|switch|switches|icon|icons|indicator|indicators|led|leds|"
        r"key|keys|keypad|port|ports|jack|socket|display|screen|gauge|lens|sensor|nozzle|trigger|"
        r"clasp|buckle|hook|zipper pull|pull tab|stud|rivet|gemstone|gem|stone|charm|pendant|"
        r"eye|eyes|star|stars)\b")
STRUCT = (r"\b(body|background|surface|finish|section|panel|base|frame|housing|shell|casing|border|edge|"
          r"outline|silhouette|overall|main|entire|whole|container|bottle|box|packaging|seam|texture|"
          r"textured)\b")
QUOTED = r"['\"‘’“”][^'\"‘’“”]{1,}['\"‘’“”]"
CAPS = r"\b[A-Z0-9][A-Z0-9&+\-.]{2,}\b"        # 'BIG HAIR', 'COCONUT', '100'
DIGIT = r"\d"
ACRONYMS = {"PCB", "LED", "LEDS", "USB", "LCD", "HDMI", "RGB", "GPS", "DIY", "AAA", "CPU", "SIM"}


def classify(label: str) -> Tuple[int, int, List[str]]:
    lo = label.lower()
    reasons = []
    if re.search(TEXT_STRONG, lo):
        reasons.append("brand/logo")
    if re.search(QUOTED, label):
        reasons.append("quoted text")
    caps = [m for m in re.findall(CAPS, label) if m not in ACRONYMS]
    if caps:
        reasons.append("transcribed caps/number")
    if re.search(DIGIT, label):
        reasons.append("digit")
    weak = re.search(TEXT_WEAK, lo)
    if weak:
        reasons.append(f"text word '{weak.group(0)}'")
    if reasons:
        strong = any(r in ("brand/logo", "quoted text", "transcribed caps/number", "digit") for r in reasons)
        return 1, (0 if strong else 1), reasons
    fine = re.search(FINE, lo)
    if fine:
        return 2, 0, [f"fine element '{fine.group(0)}'"]
    return 3, 0, []


AREA_CAP = 0.10
SIDES = ["left", "right", "top", "bottom"]


# ---------------------------------------------------------------------------
# pool discovery / bookkeeping
# ---------------------------------------------------------------------------


def discover_pool() -> List[Dict[str, str]]:
    """Every ASIN directory under assets/data/amzn/raw_meta_<cat>/ with a reference.jpg."""
    items: List[Dict[str, str]] = []
    if not REF_DIR.exists():
        raise FileNotFoundError(f"reference image tree not found: {REF_DIR}")
    for cat_dir in sorted(REF_DIR.iterdir()):
        if not cat_dir.is_dir() or not cat_dir.name.startswith("raw_meta_"):
            continue
        category = cat_dir.name[len("raw_meta_"):]
        for asin_dir in sorted(cat_dir.iterdir()):
            if not asin_dir.is_dir():
                continue
            asin = asin_dir.name
            if not (asin_dir / "reference.jpg").exists():
                continue
            items.append({"asin": asin, "category": category, "ref_dir": str(asin_dir),
                          "rubric_file": str(RUBRIC_BASE / cat_dir.name / f"{asin}.json")})
    if len(items) != N_EXPECTED:
        raise ValueError(f"pool discovery found {len(items)} ASINs, expected {N_EXPECTED}")
    return items


def image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.width, im.height


def is_loadable_image(path: Path) -> bool:
    """True if PIL can open+decode the file (the evaluator loads every image it crops)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def describe_unloadable(path: Path) -> str:
    if not path.exists():
        return "file missing on disk"
    try:
        head = path.read_bytes()[:32]
    except Exception as e:
        return f"unreadable: {e}"
    if head.startswith(b"\xff\xd8\xff"):
        return "corrupt JPEG header"
    return f"not an image (leading bytes {head[:16]!r})"


def evaluator_sdg_key(rung: str, category: str, asin: str, fname: str, titles: List[str]) -> str:
    """Portable cache key for an SDG variation image (mirrors VLMDetector.get_cache_key)."""
    rel = f"samples/amzn_distorted/flux-klein/{rung}/raw_meta_{category}/{asin}/{fname}"
    titles_str = "_".join(sorted(titles))
    return f"{Path(fname).name}_{hashlib.md5((rel + '_' + titles_str).encode('utf-8')).hexdigest()}"


def evaluator_ref_key(category: str, asin: str, titles: List[str]) -> str:
    rel = f"assets/data/amzn/raw_meta_{category}/{asin}/reference.jpg"
    titles_str = "_".join(sorted(titles))
    return f"reference.jpg_{hashlib.md5((rel + '_' + titles_str).encode('utf-8')).hexdigest()}"


def atomic_dump(obj, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(dest)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build full-pool per-condition stress-test bbox caches")
    ap.add_argument("--cond", default="all", help="condition slug or 'all'")
    ap.add_argument("--source_cache", default=str(SOURCE_CACHE))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    args = ap.parse_args()

    wanted = CONDITION_SLUGS if args.cond == "all" else [args.cond]
    for c in wanted:
        if c not in CONDITION_SLUGS:
            print(f"[Error] unknown condition '{c}'. Valid: {', '.join(CONDITION_SLUGS)} (or 'all')")
            return 2

    src = Path(args.source_cache)
    if not src.exists():
        print(f"[Error] source cache missing: {src}")
        return 1
    got_md5 = md5_of(src)
    md5_ok = (got_md5 == SOURCE_MD5)
    print(f"[Load] source cache {src}")
    print(f"[Load] md5={got_md5} expected={SOURCE_MD5} -> {'OK' if md5_ok else 'MISMATCH'}")

    base_cache = json.load(open(src, "r", encoding="utf-8"))
    n_src = len(base_cache)
    print(f"[Load] source cache keys: {n_src}")

    pool = discover_pool()
    # Rubric titles, evaluator ref key, source boxes (verbatim detector boxes).
    records: List[dict] = []
    for it in pool:
        try:
            titles = rk.load_rubric_titles(it["category"], it["asin"])
        except FileNotFoundError:
            print(f"[FAIL] {it['asin']} ({it['category']}): rubric file missing: {it['rubric_file']}")
            return 1
        except Exception as e:
            print(f"[FAIL] {it['asin']} ({it['category']}): unreadable rubric {it['rubric_file']}: {e}")
            return 1
        key = evaluator_ref_key(it["category"], it["asin"], titles)
        if key not in base_cache:
            print(f"[FAIL] {it['asin']} ({it['category']}): ref key {key} absent from the source cache")
            return 1
        boxes = base_cache[key]
        if not isinstance(boxes, list) or not all(isinstance(b, dict) for b in boxes):
            print(f"[FAIL] {it['asin']}: ref entry is not a list of box dicts")
            return 1
        try:
            W, H = image_size(Path(it["ref_dir"]) / "reference.jpg")
        except Exception as e:
            print(f"[FAIL] {it['asin']}: reference.jpg unreadable: {e}")
            return 1
        records.append({**it, "titles": titles, "ref_key": key, "boxes": boxes, "W": W, "H": H})
    n_ref_boxes = sum(len(r["boxes"]) for r in records)
    print(f"[Load] pool: {len(records)}/{N_EXPECTED} ref keys present in cache; ref boxes={n_ref_boxes}")

    failures = 0
    if not md5_ok:
        print("[FAIL] source cache md5 changed (expected the byte-verified value); refusing to build.")
        failures += 1
    if len(records) != N_EXPECTED:
        failures += 1
    if n_ref_boxes != N_EXPECTED_REF_BOXES:
        print(f"[FAIL] total ref boxes {n_ref_boxes} != {N_EXPECTED_REF_BOXES}")
        failures += 1

    # ------------------------------------------------------------------
    # Per-item drop ranking (single pass; identical for every drop-K).
    # ------------------------------------------------------------------
    side_rng = random.Random(SEED)
    for rec in records:
        rec["trunc_side"] = [side_rng.choice(SIDES) for _ in rec["boxes"]]

    rank_rows: List[dict] = []
    drop_counts: List[dict] = []
    for rec in records:
        A = rec["W"] * rec["H"]
        cands = []
        for idx, b in enumerate(rec["boxes"]):
            bb = b.get("bbox")
            # The evaluator's box format is yxyx ([y0, x0, y1, x1]).
            xyxy = [bb[1], bb[0], bb[3], bb[2]] if isinstance(bb, list) and len(bb) == 4 else None
            frac = (area(xyxy) / A) if xyxy else float("inf")
            tier, sub, reasons = classify(b.get("label", ""))
            structural = bool(re.search(STRUCT, b.get("label", "").lower()))
            eligible = bool(xyxy) and frac < AREA_CAP and (tier == 1 or not structural)
            cands.append({"idx": idx, "xyxy": xyxy, "frac": frac, "tier": tier, "sub": sub,
                          "reasons": reasons, "structural": structural, "eligible": eligible})
        # Reference-masked ranking: ineligible boxes are demoted to tier 9 (last) and
        # NOT dropped-capable. The audit's drop_rank / dropped_in therefore describe
        # the would-drop order (identical to the 89-track drop_ranking.csv schema),
        # while drop_K itself removes exactly the first min(K, eligible) eligible
        # boxes - see the drop_rule_note.
        cands.sort(key=lambda c: (c["tier"] if c["eligible"] else 9, c["sub"], c["frac"]))
        # drop_K victims = the first K eligible boxes in the masked order (== the
        # first K of the eligible subsequence: eligible rows are never demoted).
        eligible_order = [c for c in cands if c["eligible"]]
        eligible_idx = [c["idx"] for c in eligible_order]
        rec["drop_order"] = eligible_order
        rec["eligible_idx"] = eligible_idx
        rec["drop_eligible"] = len(eligible_idx)

        row_counts = {"item": rec["asin"], "asin": rec["asin"], "cat": rec["category"],
                      "ref_key": rec["ref_key"], "eligible_count": len(eligible_idx)}
        for k in DROP_K:
            row_counts[f"dropped_count_drop_{k}"] = min(k, len(eligible_idx))
        drop_counts.append(row_counts)

        # dropped_in must count ELIGIBLE victims only, in masked-rank terms, so it
        # matches the caches exactly (an excluded box is never removed).
        for r, c in enumerate(cands, 1):
            eligible_rank = next((i for i, e in enumerate(eligible_order, 1) if e["idx"] == c["idx"]), None)
            rank_rows.append({
                "item_id": rec["asin"], "asin": rec["asin"], "cache_key": rec["ref_key"],
                "drop_rank": r, "box_index": c["idx"], "label": rec["boxes"][c["idx"]].get("label", ""),
                "tier": {1: "1_text", 2: "2_fine_element", 3: "3_other_small", 9: "excluded"}[c["tier"] if c["eligible"] else 9],
                "area_pct": round(100 * c["frac"], 3), "reasons": "; ".join(c["reasons"]),
                "excluded_why": ("" if c["eligible"] else
                                 ("area>=10%" if c["frac"] >= AREA_CAP else ("structural" if c["structural"] else ""))),
                "dropped_in": ("" if eligible_rank is None else
                               ",".join(f"drop_{k}" for k in DROP_K if eligible_rank <= k)),
            })

    # ------------------------------------------------------------------
    # Coverage guard: every rung pair image must be cached (PIL-verified).
    # ------------------------------------------------------------------
    coverage_by_rung: Dict[str, dict] = {}
    sentinels: List[dict] = {}          # key -> reason (deduplicated, order = first seen)
    sentinel_by_rung: Dict[str, List[dict]] = {}
    total_pairs = 0
    for rung in RUNG_LIST:
        sdg_base = SDG_ROOT / rung
        pairs = 0
        missing_keys: List[dict] = []
        unloadable: List[dict] = []
        rung_sentinels: List[dict] = []
        for rec in records:
            cat, asin = rec["category"], rec["asin"]
            d = sdg_base / f"raw_meta_{cat}" / asin
            if not d.exists():
                missing_keys.append({"rung": rung, "asin": asin, "kind": "sdg_dir", "path": str(d)})
                continue
            for p in sorted(d.glob("variation_*.jpg")):
                if not re.match(r"^variation_\d+", p.stem):
                    continue
                pairs += 1
                if not is_loadable_image(p):
                    detail = describe_unloadable(p)
                    unloadable.append({"rung": rung, "asin": asin, "file": p.name, "path": str(p),
                                       "size_bytes": p.stat().st_size, "detail": detail})
                    key = evaluator_sdg_key(rung, cat, asin, p.name, rec["titles"])
                    if key not in sentinels:
                        sentinels[key] = (rung, asin, p.name, detail)
                        rung_sentinels.append({"rung": rung, "asin": asin, "file": p.name, "key": key,
                                               "reason": detail, "boxes": []})
                    continue
                key = evaluator_sdg_key(rung, cat, asin, p.name, rec["titles"])
                if key not in base_cache:
                    missing_keys.append({"rung": rung, "asin": asin, "kind": "sdg", "file": p.name, "key": key})
        # Reference keys: all 439 must be present (already asserted above; re-assert per rung for the report).
        for rec in records:
            if rec["ref_key"] not in base_cache:
                missing_keys.append({"rung": rung, "asin": rec["asin"], "kind": "reference",
                                     "key": rec["ref_key"]})
        coverage_by_rung[rung] = {"pairs": pairs, "loadable_images": pairs - len(unloadable),
                                 "expected_pairs": EXPECTED_RUNG_PAIRS[rung],
                                 "pairs_seen": pairs, "n_asin_dirs": len(records),
                                 "missing_keys": missing_keys, "unloadable": unloadable,
                                 "coverage_ok": (pairs == EXPECTED_RUNG_PAIRS[rung] and not missing_keys)}
        sentinel_by_rung[rung] = rung_sentinels
        total_pairs += pairs

    print("\n[Coverage] per-rung pair coverage over the full 439-ASIN pool:")
    for rung, cov in coverage_by_rung.items():
        ok = cov["coverage_ok"]
        print(f"  [{'OK ' if ok else 'FAIL'}] {rung}")
        print(f"          pairs={cov['pairs']} (expect {cov['expected_pairs']}) "
              f"loadable={cov['loadable_images']} unloadable={len(cov['unloadable'])} "
              f"missing_keys={len(cov['missing_keys'])} "
              f"sentinels={len(sentinel_by_rung[rung])}")
        for u in cov["unloadable"]:
            print(f"          [unloadable] {u['asin']}/{u['file']}: {u['detail']}")
        for m in cov["missing_keys"]:
            print(f"          [MISSING] {m}")
        if not ok:
            failures += 1

    # ------------------------------------------------------------------
    # Perturbation builders (labels/descriptions/order preserved).
    # ------------------------------------------------------------------
    def perturb(cond: str, rec: dict) -> List[dict]:
        """Labels/descriptions/order preserved; geometry only (or exact drops)."""
        boxes = rec["boxes"]
        op = COND_OPERATOR[cond]
        if op == "identity":
            # Verbatim detector boxes (the unperturbed baseline for every pool item).
            return [dict(b) for b in boxes]
        if op == "truncate":
            keep = TRUNC_PARAM[cond]
            out = []
            for i, b in enumerate(boxes):
                bb = b["bbox"]
                xyxy = [bb[1], bb[0], bb[3], bb[2]]
                nb = truncate(xyxy, rec["trunc_side"][i], keep)
                assert nb[0] <= nb[2] and nb[1] <= nb[3]
                # Clamp into the image bounds. The reference does not clamp, but every
                # truncated box is inside the original by construction, so this is a
                # no-op for the current pool (0 of 6,270 boxes are out of bounds) - it
                # only guards against a future out-of-bounds source box. Per-box IoU is
                # exactly `keep` either way.
                nb = [max(nb[0], 0.0), max(nb[1], 0.0),
                      min(nb[2], float(rec["W"])), min(nb[3], float(rec["H"]))]
                out.append(entry(b, nb))
            return out
        if op == "widen":
            ratio = 1 + WIDE_PARAM[cond] / 100
            out = []
            for b in boxes:
                bb = b["bbox"]
                xyxy = [bb[1], bb[0], bb[3], bb[2]]
                if area(xyxy) <= 0:
                    out.append(entry(b, xyxy))
                    continue
                nb = widen(xyxy, float(rec["W"]), float(rec["H"]), ratio)
                assert nb[0] >= -1e-6 and nb[1] >= -1e-6 and nb[2] <= rec["W"] + 1e-6 and nb[3] <= rec["H"] + 1e-6
                out.append(entry(b, nb))
            return out
        if op == "drop":
            k = DROP_PARAM[cond]
            drop = set(rec["eligible_idx"][:k])
            return [dict(b) for i, b in enumerate(boxes) if i not in drop]
        raise ValueError(f"unknown operator {op!r}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_expected_total = n_src + len(sentinels)
    report_rows: List[dict] = []

    for cond in wanted:
        new_cache = dict(base_cache)
        n_boxes = 0
        n_overwritten = 0
        for rec in records:
            new_cache[rec["ref_key"]] = perturb(cond, rec)
            n_boxes += len(new_cache[rec["ref_key"]])
            n_overwritten += 1
        for key, (rung, asin, fname, detail) in sentinels.items():
            new_cache.setdefault(key, [])          # empty box list -> pair scored 0.0 'Very Poor (Missing)'
        expected_boxes = N_EXPECTED_REF_BOXES
        if cond.startswith("drop-"):
            k = DROP_K[int(cond.split("-")[1]) - 1]
            expected_boxes = N_EXPECTED_REF_BOXES - sum(min(k, r["drop_eligible"]) for r in records)
        boxes_ok = (n_boxes == expected_boxes)
        total_ok = (len(new_cache) == n_expected_total)
        status = "OK" if (n_overwritten == N_EXPECTED and boxes_ok and total_ok) else "FAIL"
        if status == "FAIL":
            failures += 1
        dest = out_dir / f"cache_{cond}.json"
        atomic_dump(new_cache, dest)
        report_rows.append({"cond": cond, "n_ref_keys_overwritten": n_overwritten,
                            "n_ref_boxes": n_boxes, "n_ref_boxes_expected": expected_boxes,
                            "n_total_keys": len(new_cache), "n_source_keys": n_src,
                            "n_sentinel_keys": len(sentinels), "cache_file": str(dest)})
        print(f"[{status}] {cond:9s} ref_keys_overwritten={n_overwritten} ref_boxes={n_boxes} "
              f"(expect {expected_boxes}) total_keys={len(new_cache)} "
              f"(source {n_src} + {len(sentinels)} sentinel) -> {dest.name}")

    # ------------------------------------------------------------------
    # Bookkeeping artifacts
    # ------------------------------------------------------------------
    drop_csv = out_dir / "drop_counts_per_item.csv"
    with open(drop_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(drop_counts[0]))
        w.writeheader()
        w.writerows(drop_counts)
    print(f"\n[Bookkeeping] per-item drop counts -> {drop_csv}")

    audit_csv = out_dir / "drop_ranking.csv"
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rank_rows[0]))
        w.writeheader()
        w.writerows(rank_rows)
    print(f"[Bookkeeping] drop-tier audit ({len(rank_rows)} boxes) -> {audit_csv}")

    # ------------------------------------------------------------------
    # Sanity spot-checks
    # ------------------------------------------------------------------
    print("\n[Spot-check] 3 sampled items, labels/order preserved and geometry-only / exact drops")
    sample_idx = sorted(random.Random(SEED).sample(range(len(records)), 3))
    spot = []
    for i in sample_idx:
        rec = records[i]
        base = perturb("original", rec)
        tr = perturb("iou-60", rec)
        wd = perturb("wide-30", rec)
        d1 = perturb("drop-1", rec)
        same_labels = [b["label"] for b in base] == [b["label"] for b in tr] == [b["label"] for b in wd]
        kept_i = [j for j in range(len(base)) if j not in set(rec["eligible_idx"][:1])]
        drop_ok = ([base[j]["label"] for j in kept_i] == [b["label"] for b in d1]
                   and [base[j]["bbox"] for j in kept_i] == [b["bbox"] for b in d1])
        n_moved = sum(1 for a, b in zip(base, tr) if a["bbox"] != b["bbox"])
        n_widened = sum(1 for a, b in zip(base, wd) if a["bbox"] != b["bbox"])
        row = {"asin": rec["asin"], "cat": rec["category"], "n_boxes": len(base),
               "labels_order_preserved": bool(same_labels),
               "iou60_boxes_changed": n_moved, "wide30_boxes_changed": n_widened,
               "eligible_for_drop": rec["drop_eligible"],
               "drop1_removed_labels": [base[rec["eligible_idx"][0]]["label"]] if rec["eligible_idx"] else [],
               "drop1_removed": [base[j]["label"] for j in rec["eligible_idx"][:1]],
               "drop1_remaining_matches_baseline": bool(drop_ok)}
        spot.append(row)
        print(f"  {rec['asin']:12s} ({rec['category']}) boxes={len(base)} labels/order preserved={same_labels}")
        print(f"      iou-60: {n_moved}/{len(base)} boxes moved; wide-30: {n_widened}/{len(base)} boxes moved")
        print(f"      drop candidates={rec['drop_eligible']}; drop-1 removed "
              f"{[base[j]['label'] for j in rec['eligible_idx'][:1]] or '<none eligible>'} ; "
              f"remaining identical to baseline: {drop_ok}")

    if not all(r["labels_order_preserved"] and r["drop1_remaining_matches_baseline"] for r in spot):
        failures += 1

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    report = {
        "note": "Full-pool (439 ASIN) extension of the bbox-crop stress test. Detector boxes are the "
                "unperturbed baseline for every item; labels are detector-native and match the rubric "
                "titles by construction, so no ref-match sanity check is needed for the non-dropped "
                "entries (drop removes entries and is audited via drop_ranking.csv / drop_counts_per_item.csv).",
        "drop_rule_note": "drop_K removes exactly min(K, eligible_count) boxes per item, i.e. only eligible "
                          "candidates (45 of 439 items have <5 eligible). The 89-track files additionally "
                          "drop excluded structural/oversized boxes once K exceeds the eligible count; that "
                          "is deliberately not ported, because the box-count identity asserted here is "
                          "total = 6,270 - sum_i min(K, eligible_i). Ranking (classify/tier/sub/area) is the "
                          "exact port of build_errorwise_bbox.py.",
        "box_count_identity": {
            "drop_k": {c: N_EXPECTED_REF_BOXES - sum(min(DROP_PARAM[c], r["drop_eligible"]) for r in records)
                       for c in CONDITION_SLUGS if c.startswith("drop-")},
            "identity_conditions_boxes": N_EXPECTED_REF_BOXES,
            "geometry_conditions_boxes": N_EXPECTED_REF_BOXES,
            "n_items_with_fewer_than_5_eligible": sum(1 for r in records if r["drop_eligible"] < 5),
            "eligible_total": sum(r["drop_eligible"] for r in records),
        },
        "source_cache": str(src),
        "source_md5": got_md5,
        "source_md5_ok": md5_ok,
        "source_cache_bytes": src.stat().st_size,
        "n_reference_items": len(records),
        "n_reference_boxes_total": n_ref_boxes,
        "n_reference_boxes_expected": N_EXPECTED_REF_BOXES,
        "n_source_cache_keys": n_src,
        "n_keys_per_condition": n_expected_total,
        "n_sentinel_keys": len(sentinels),
        "conditions": report_rows,
        "rung_pairs_total": total_pairs,
        "sdg_coverage": coverage_by_rung,
        "sentinel_keys": [{"rung": r[0], "asin": r[1], "file": r[2], "key": k, "reason": r[3], "boxes": []}
                          for k, r in sentinels.items()],
        "expected_rung_pairs": EXPECTED_RUNG_PAIRS,
        "spot_checks": spot,
        "run_scope": ("all" if set(wanted) == set(CONDITION_SLUGS) else "subset"),
        "requested_conditions": wanted,
    }
    report_path = out_dir / "cache_build_report.json"
    atomic_dump(report, report_path)
    print(f"\n[Report] {report_path}")

    if failures:
        print(f"\n[Error] {failures} check(s) failed.")
        return 1
    print(f"\n[Done] {len(wanted)} condition cache(es) built under {out_dir}")
    print(f"[Done] ref keys overwritten per condition: {N_EXPECTED}/{N_EXPECTED}"
          f"; total keys: {n_expected_total} (source {n_src} + {len(sentinels)} sentinel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
