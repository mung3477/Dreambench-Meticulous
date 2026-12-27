#!/usr/bin/env python3
"""preview_crop_perturbations.py

CPU-only contact-sheet renderer for the crop-content stress-test conditions
(occl-side-10/30/50, contrast-80/60/40). No model loads, no GPU, no vLLM: it
samples a few images, extracts crops exactly the way
scripts/evaluation/evaluate_bbox-crop_efficient.py does, applies each condition,
and writes one before/after PNG grid per condition under

    outputs/bbox_crop_eval/stress-test/crop_perturb_previews/<cond>/

Layout: one row per sampled image/rubric/box, the left tile is the unperturbed
crop and the right tile is the perturbed one, both letterboxed to a common size
so the strip/enhancement is visible at a glance.

Side selection (--side, default sdg): the stress runner perturbs the SDG
(generated-image) crop, so the default previews SDG variation images under
DATA_ROOT/samples/amzn_distorted/flux-klein/<rung>/ with their cached detector
boxes. --side ref previews the legacy reference-crop view instead.

The perturbation logic is NOT reimplemented here: the evaluator module is
imported and its `extract_context_crop`, `crop_expansion_geometry`,
`bbox_in_crop_coords` and `apply_crop_perturbation` are used verbatim, so a
preview always matches what the evaluator scores. Rows are (rubric title ->
matched box) pairs resolved with the evaluator's matcher, and the occlusion-side
seed inputs (image path, rubric title, bbox) are identical to the evaluator's,
so the previewed side always equals the evaluated side.

usage:
  .venv-vllm/bin/python scripts/evaluation/stress-test/preview_crop_perturbations.py \
      [--side sdg] [--rung original] [--num_asins 5] [--conditions occl-side-30 ...] \
      [--seed 42] [--max_per_asin 3] [--tile_size 260] [--out_root <dir>] [--cache_json <path>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent.parent.parent
EVAL_SCRIPT = REPO / "scripts" / "evaluation" / "evaluate_bbox-crop_efficient.py"

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("evaluate_bbox_crop_efficient", EVAL_SCRIPT)
_eval_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _eval_mod
_spec.loader.exec_module(_eval_mod)  # CPU-only: no model/engine is constructed here

apply_crop_perturbation = _eval_mod.apply_crop_perturbation
bbox_in_crop_coords = _eval_mod.bbox_in_crop_coords
crop_expansion_geometry = _eval_mod.crop_expansion_geometry
crop_perturb_seed = _eval_mod.crop_perturb_seed
extract_context_crop = _eval_mod.extract_context_crop
parse_crop_perturb_spec = _eval_mod.parse_crop_perturb_spec

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/dataset/woosung/Dreambench-Meticulous"))
REF_DIR = DATA_ROOT / "assets" / "data" / "amzn"
RUBRICS_DIR = DATA_ROOT / "assets" / "rubrics" / "amzn"
SDG_ROOT = DATA_ROOT / "samples" / "amzn_distorted" / "flux-klein"
DEFAULT_RUNG = "original"
DEFAULT_OUT_ROOT = REPO / "outputs" / "bbox_crop_eval" / "stress-test" / "crop_perturb_previews"
DEFAULT_CACHE = REPO / "outputs" / "bbox_crop_eval" / "stress-test" / "flux-klein" / "cache_original.json"
FALLBACK_CACHE = DATA_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein" / "bbox_detections_cache.json"

ALL_CONDITIONS = (
    [f"occl-side-{p}" for p in (10, 30, 50)]
    + [f"contrast-{p}" for p in (80, 60, 40)]
)

BBOX_MARGIN = 0.15          # evaluator default --bbox_margin
MIN_CROP_SIZE = 224         # evaluator default --min_crop_size
OCCL_SIDES = ("left", "right", "top", "bottom")


# -----------------------------------------------------------------------------
# Cache sampling
# -----------------------------------------------------------------------------

def load_cache(cache_path: Path) -> Dict[str, Any]:
    if not cache_path.exists():
        if cache_path == DEFAULT_CACHE and FALLBACK_CACHE.exists():
            print(f"[Cache] {DEFAULT_CACHE} missing; falling back to {FALLBACK_CACHE}")
            cache_path = FALLBACK_CACHE
        else:
            raise SystemExit(f"[Error] cache not found: {cache_path}")
    with open(cache_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_reference_index(ref_dir: Path, rubrics_dir: Path) -> Dict[str, Tuple[Path, List[str]]]:
    """md5(portable rel path + '_'.join(sorted(titles))) -> (reference.jpg, rubric titles).

    Emulates VLMDetector.get_cache_key / _get_rel_path so a cache key maps back to disk.
    """
    index: Dict[str, Tuple[Path, List[str]]] = {}
    rubric_by_asin = {f.stem: f for f in rubrics_dir.rglob("*.json")}
    for cat_dir in sorted(d for d in ref_dir.iterdir() if d.is_dir()):
        for asin_dir in sorted(d for d in cat_dir.iterdir() if d.is_dir()):
            ref_path = asin_dir / "reference.jpg"
            if not ref_path.exists():
                continue
            titles = load_rubric_titles_from(rubric_by_asin.get(asin_dir.name))
            if not titles:
                continue
            rel_path = f"assets/data/amzn/{cat_dir.name}/{asin_dir.name}/reference.jpg"
            digest = hashlib.md5((rel_path + "_" + "_".join(sorted(titles))).encode("utf-8")).hexdigest()
            index[digest] = (ref_path, titles)
    return index


def build_sdg_index(rung: str) -> Dict[str, Tuple[Path, List[str]]]:
    """SDG cache key -> (variation image, rubric titles), keys computed exactly
    like the evaluator for SDG images (see evaluator_sdg_key in the stress cache
    builders): '<fname>_' + md5(rel_path + '_' + '_'.join(sorted(titles))) with
    rel = samples/amzn_distorted/flux-klein/<rung>/raw_meta_<cat>/<asin>/<fname>.
    """
    rung_dir = SDG_ROOT / rung
    if not rung_dir.is_dir():
        raise SystemExit(f"[Error] SDG rung directory not found: {rung_dir}")
    index: Dict[str, Tuple[Path, List[str]]] = {}
    rubric_by_asin = {f.stem: f for f in RUBRICS_DIR.rglob("*.json")}
    for cat_dir in sorted(d for d in rung_dir.iterdir() if d.is_dir()):
        for asin_dir in sorted(d for d in cat_dir.iterdir() if d.is_dir()):
            titles = load_rubric_titles_from(rubric_by_asin.get(asin_dir.name))
            if not titles:
                continue
            for img in sorted(asin_dir.glob("variation_*.jpg")):
                rel = f"samples/amzn_distorted/flux-klein/{rung}/{cat_dir.name}/{asin_dir.name}/{img.name}"
                digest = hashlib.md5((rel + "_" + "_".join(sorted(titles))).encode("utf-8")).hexdigest()
                index[f"{img.name}_{digest}"] = (img, titles)
    return index


def sample_entries(cache: Dict[str, Any], index: Dict[str, Tuple[Path, List[str]]],
                   key_prefix: str, num_asins: int, max_per_asin: int,
                   seed: int, side: str) -> List[Dict[str, Any]]:
    """Picks cache entries deterministically (`--seed`), keeping only entries
    whose image resolves on disk and whose detector boxes are non-empty.

    key_prefix selects the family: 'reference.jpg_' for ref keys (the index is
    keyed by the md5 digest after the prefix), '' for SDG keys (the index is
    keyed by the full '<fname>_<md5>' cache key).
    """
    keys = sorted(k for k in cache if k.startswith(key_prefix))
    if not keys:
        raise SystemExit(f"[Error] no {key_prefix or 'SDG'}* entries in the cache")

    rng = random.Random(seed)
    rng.shuffle(keys)

    sampled: List[Dict[str, Any]] = []
    for key in keys:
        lookup = key.split("_", 1)[1] if key_prefix else key
        hit = index.get(lookup)
        if hit is None:
            continue
        boxes = cache[key]
        if not boxes:
            continue
        image_path, titles = hit
        sampled.append({
            "cache_key": key,
            "image_path": image_path,
            "titles": titles,
            "boxes": boxes,
        })
        if len(sampled) >= num_asins:
            break

    if not sampled:
        raise SystemExit(f"[Error] {side}-side sampling produced no entries resolvable to disk")
    return sampled


def load_rubric_titles_from(rubric_file: Optional[Path]) -> List[str]:
    if rubric_file is None:
        return []
    try:
        with open(rubric_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return []
    items = data.get("rubrics", []) if isinstance(data, dict) else data
    return [it.get("title") for it in items if isinstance(it, dict) and it.get("title")]


def match_title_box(boxes: List[Dict[str, Any]], titles: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
    """The evaluator's matcher, per rubric title: the FIRST box whose label equals
    the title or whose description contains it. Rows are (title -> box) pairs, so
    the previewed crop is exactly the one the evaluator scores (a title with no
    matching box is 'missing' and never cropped by the evaluator either)."""
    pairs: List[Tuple[str, Dict[str, Any]]] = []
    for title in titles:
        tl = str(title).strip().lower()
        for box in boxes:
            label = str(box.get("label", "")).strip().lower()
            if label == tl or tl in str(box.get("description", "")).lower():
                pairs.append((title, box))
                break
    return pairs


# -----------------------------------------------------------------------------
# Rendering
# -----------------------------------------------------------------------------

def letterbox(img: Image.Image, tile: int) -> Image.Image:
    """Fits img into a tile x tile square on the reader's neutral background."""
    w, h = img.size
    scale = min(1.0, float(tile) / float(max(w, h)))
    if scale < 1.0:
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         resample=Image.Resampling.LANCZOS)
    bg = Image.new("RGB", (tile, tile), (24, 24, 24))
    bg.paste(img, ((tile - img.size[0]) // 2, (tile - img.size[1]) // 2))
    return bg


def load_font(size: int = 13):
    for cand in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def build_sheet(rows: List[Tuple[str, Image.Image, Image.Image]], cond: str, tile: int,
                side: str) -> Image.Image:
    """rows = [(caption, before, after)]; writes one row per crop."""
    font = load_font()
    label_h = 26
    header_h = 22
    cols = 2
    width = cols * tile
    height = header_h + len(rows) * (tile + label_h)
    sheet = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), f"{cond}  ({side} crop: before | after)", fill=(255, 255, 255), font=font)

    for r, (caption, before, after) in enumerate(rows):
        y = header_h + r * (tile + label_h)
        for c, im in enumerate((before, after)):
            x = c * tile
            sheet.paste(letterbox(im, tile), (x, y))
            draw = ImageDraw.Draw(sheet)
            tag = ("before" if c == 0 else f"after [{cond}]")
            draw.rectangle([x, y + tile, x + tile, y + tile + label_h], fill=(24, 24, 24))
            draw.text((x + 4, y + tile + 4), tag, fill=(220, 220, 220), font=font)
        draw.rectangle([0, y, width, y + 1], fill=(60, 60, 60))
        if caption:
            draw.text((4, y + tile + 16), caption[:100], fill=(180, 180, 180), font=load_font(10))
    return sheet


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only contact-sheet previewer for crop-content stress conditions")
    ap.add_argument("--side", choices=("ref", "sdg"), default="sdg",
                    help="which crop the conditions are previewed on (default: sdg, matching the runner's --crop_perturb_target)")
    ap.add_argument("--rung", type=str, default=DEFAULT_RUNG,
                    help=f"SDG rung to preview when --side sdg (default: {DEFAULT_RUNG})")
    ap.add_argument("--num_asins", type=int, default=5, help="number of images to sample (default: 5)")
    ap.add_argument("--conditions", nargs="*", default=list(ALL_CONDITIONS),
                    help=f"conditions to preview (default: all {len(ALL_CONDITIONS)})")
    ap.add_argument("--max_per_asin", type=int, default=3, help="crop rows per image (default: 3)")
    ap.add_argument("--tile_size", type=int, default=260, help="tile edge in px (default: 260)")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed (default: 42)")
    ap.add_argument("--cache_json", type=str, default="", help="source cache JSON (default: stress cache_original.json, falls back to the full cache)")
    ap.add_argument("--out_root", type=str, default="", help=f"output dir (default: {DEFAULT_OUT_ROOT})")
    args = ap.parse_args()

    unknown = [c for c in args.conditions if c not in ALL_CONDITIONS]
    if unknown:
        print(f"[Error] unknown condition(s): {unknown} (choose from {ALL_CONDITIONS})")
        return 2
    conditions = args.conditions or list(ALL_CONDITIONS)

    cache_path = Path(args.cache_json) if args.cache_json else DEFAULT_CACHE
    cache = load_cache(cache_path)
    print(f"[Cache] {cache_path} ({len(cache)} entries)")

    if args.side == "sdg":
        index = build_sdg_index(args.rung)
        print(f"[Index] {len(index)} SDG variation images with rubric titles (rung {args.rung})")
        entries = sample_entries(cache, index, "", args.num_asins, args.max_per_asin, args.seed, args.side)
    else:
        index = build_reference_index(REF_DIR, RUBRICS_DIR)
        print(f"[Index] {len(index)} reference images with rubric titles")
        entries = sample_entries(cache, index, "reference.jpg_", args.num_asins, args.max_per_asin, args.seed, args.side)
    print(f"[Sample] {len(entries)} images (side {args.side}, seed {args.seed})")

    # Resolve (rubric title -> matched box) rows exactly as the evaluator pairs them.
    resolved: List[Dict[str, Any]] = []
    for entry in entries:
        image_path, titles = entry["image_path"], entry["titles"]
        pairs = match_title_box(entry["boxes"], titles)[:args.max_per_asin]
        rows_meta = []
        for title, box in pairs:
            side_choice = ""
            if box.get("bbox") and len(box["bbox"]) == 4:
                side_choice = random.Random(
                    crop_perturb_seed(str(image_path), title, box["bbox"])
                ).choice(OCCL_SIDES)
            rows_meta.append({"title": title, "box": box, "side": side_choice})
        if rows_meta:
            resolved.append({**entry, "rows": rows_meta})

    if not resolved:
        print(f"[Error] no sampled {args.side}-side image had a rubric-matched box on disk")
        return 1
    print(f"[Sample] {sum(len(r['rows']) for r in resolved)} rubric-matched crops across {len(resolved)} images")

    out_root = Path(args.out_root) if args.out_root else DEFAULT_OUT_ROOT

    for cond in conditions:
        perturb = parse_crop_perturb_spec(cond)
        rows: List[Tuple[str, Image.Image, Image.Image]] = []
        for entry in resolved:
            img = Image.open(entry["image_path"]).convert("RGB")
            for meta in entry["rows"]:
                bbox = meta["box"].get("bbox")
                title = meta["title"]
                if not bbox or len(bbox) != 4:
                    continue
                geom = crop_expansion_geometry(img, bbox, margin_ratio=BBOX_MARGIN,
                                               min_size=MIN_CROP_SIZE, upscale_factor=1.0)
                before = extract_context_crop(img, bbox, margin_ratio=BBOX_MARGIN,
                                              min_size=MIN_CROP_SIZE, upscale_factor=1.0)
                after = apply_crop_perturbation(before, perturb, bbox, geom,
                                                str(entry["image_path"]), title)
                bx0, by0, bx1, by1 = bbox_in_crop_coords(bbox, geom)
                caption = (
                    f"{entry['image_path'].parent.name} | {entry['image_path'].name} | {title[:40]} | "
                    f"bbox yxyx=({bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}) "
                    f"-> crop xyxy=({bx0},{by0},{bx1},{by1}) | size {before.size}"
                    + (f" | side={meta['side']}" if perturb and perturb["kind"] == "occl-side" and meta["side"] else "")
                )
                rows.append((caption, before, after))

        if not rows:
            print(f"[Warn] {cond}: no crops to render")
            continue

        out_dir = out_root / cond
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"contact_sheet_{cond}.png"
        sheet = build_sheet(rows, cond, args.tile_size, args.side)
        sheet.save(out_file)
        print(f"[Preview] {cond}: {len(rows)} before/after rows -> {out_file}")

    print(f"\n[Preview] Done. Output root: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
