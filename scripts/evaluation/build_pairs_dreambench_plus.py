#!/usr/bin/env python3
"""
Build --pairs_json inputs for the bbox-crop evaluator on DreamBench-plus ('object' subset).

Dataset layout (flat references, per-model flat sample dirs):
  <dataset_root>/data/images/object/<NN>.jpg                     (NN = 00..64, 65 subjects)
  <dataset_root>/samples/<MODEL>/tgt_image/object_NN_name/<K>_0.jpg  (K = 0..8)
  <dataset_root>/data_human_rating/merged_data/group{1,2}/<model>-{cp,pf}.json

Emits one pairs JSON per model:
  <output_dir>/<MODEL>_object.json          -> flat list of pairs
  <output_dir>/<MODEL>_object_smoke.json    -> only when --asins is given
  <emit_rubric_metadata>                    -> [{asin, reference_file}] for generate_rubrics_efficient.py
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

SAMPLE_RE = re.compile(r"^([0-9]+)_0\.jpg$")
SUBJECT_RE = re.compile(r"^object_([0-9]+)_(.+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DreamBench-plus 'object' bbox-crop pairs JSON")
    parser.add_argument("--dataset_root", type=str, default="/dataset/woosung/Dreambench-plus",
                        help="DreamBench-plus dataset root")
    parser.add_argument("--category", type=str, default="object", help="Category name (default: object)")
    parser.add_argument("--models", type=str, nargs="+", required=True,
                        help="Exact model directory names under <dataset_root>/samples/")
    parser.add_argument("--asins", type=str, nargs="*", default=None,
                        help="Optional subject filter (e.g. object_00_motorcycle); restricts output to the smoke file")
    parser.add_argument("--output_dir", type=str,
                        default="outputs/bbox_crop_eval/dreambench-plus/pairs",
                        help="Directory for pairs JSON files")
    parser.add_argument("--emit_rubric_metadata", type=str, default=None,
                        help="If set, write rubric metadata JSON list to this path")
    return parser.parse_args()


def subject_ref_stem(subject_dir: str) -> Optional[str]:
    """object_00_motorcycle -> '00' (the zero-padded numeric part)."""
    m = SUBJECT_RE.match(subject_dir)
    if not m:
        return None
    return m.group(1)


def build_pairs_for_model(dataset_root: str, model: str, category: str,
                          asins_filter: Optional[List[str]]) -> List[Dict[str, str]]:
    tgt_root = Path(dataset_root) / "samples" / model / "tgt_image"
    ref_dir = Path(dataset_root) / "data" / "images" / category
    if not tgt_root.is_dir():
        raise FileNotFoundError(f"tgt_image directory not found for model '{model}': {tgt_root}")

    asin_set = set(asins_filter) if asins_filter else None
    subject_dirs = sorted(d for d in tgt_root.iterdir() if d.is_dir() and SUBJECT_RE.match(d.name))
    if not subject_dirs:
        raise FileNotFoundError(f"No 'object_*' subject directories under {tgt_root}")

    pairs: List[Dict[str, str]] = []
    for sdir in subject_dirs:
        asin = sdir.name
        if asin_set is not None and asin not in asin_set:
            continue

        stem = subject_ref_stem(asin)
        if stem is None:  # pragma: no cover - guarded by SUBJECT_RE above
            print(f"[WARN] Unparseable subject dir '{asin}' under {model}. Skipping.", file=sys.stderr)
            continue

        ref_image = ref_dir / f"{stem}.jpg"
        if not ref_image.is_file():
            print(f"[WARN] Reference image missing for {asin}: {ref_image}. Skipping subject.",
                  file=sys.stderr)
            continue

        sample_files = sorted(
            (p for p in sdir.iterdir() if p.is_file() and SAMPLE_RE.match(p.name)),
            key=lambda p: int(SAMPLE_RE.match(p.name).group(1)),
        )
        if not sample_files:
            print(f"[WARN] No '<K>_0.jpg' samples in {sdir}. Skipping subject.", file=sys.stderr)
            continue

        for sf in sample_files:
            k = SAMPLE_RE.match(sf.name).group(1)
            pairs.append({
                "ref_image": str(ref_image),
                "sdg_image": str(sf),
                "sample_key": f"{asin}-{k}",
                "category": category,
                "asin": asin,
                "rubric_key": asin,
            })

    return pairs


def discover_subjects(dataset_root: str, category: str, models: List[str]) -> List[str]:
    """Union of '<category>_NN_name' subject dirs across the requested models (sorted by NN)."""
    seen: Dict[str, int] = {}
    for model in models:
        tgt_root = Path(dataset_root) / "samples" / model / "tgt_image"
        if not tgt_root.is_dir():
            continue
        for d in sorted(tgt_root.iterdir()):
            if d.is_dir() and SUBJECT_RE.match(d.name):
                nn = subject_ref_stem(d.name)
                if nn is not None and d.name not in seen:
                    seen[d.name] = int(nn)
    return sorted(seen, key=lambda a: seen[a])


def main() -> int:
    args = parse_args()
    dataset_root = os.path.abspath(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: Dict[str, List[Dict[str, str]]] = {}
    for model in args.models:
        pairs = build_pairs_for_model(dataset_root, model, args.category, args.asins)
        all_pairs[model] = pairs

        out_path = out_dir / f"{model}_{args.category}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(pairs, f, indent=2)
        print(f"[OK] {model}: {len(pairs)} pairs -> {out_path}")

        if args.asins:
            smoke_path = out_dir / f"{model}_{args.category}_smoke.json"
            with open(smoke_path, "w", encoding="utf-8") as f:
                json.dump(pairs, f, indent=2)
            print(f"[OK] {model}: {len(pairs)} smoke pairs (asins={args.asins}) -> {smoke_path}")

    if args.emit_rubric_metadata:
        subjects = discover_subjects(dataset_root, args.category, args.models)
        meta = [
            {"asin": asin, "reference_file": f"{subject_ref_stem(asin)}.jpg"}
            for asin in subjects
        ]
        meta_path = Path(args.emit_rubric_metadata)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[OK] rubric metadata: {len(meta)} entries -> {meta_path}")

    # Every emitted path must exist on disk.
    missing = []
    for model, pairs in all_pairs.items():
        for p in pairs:
            for key in ("ref_image", "sdg_image"):
                if not os.path.isfile(p[key]):
                    missing.append(f"{model}:{key}:{p[key]}")
    if missing:
        for m in missing[:20]:
            print(f"[FAIL] missing path {m}", file=sys.stderr)
        raise SystemExit(f"{len(missing)} referenced paths do not exist on disk")
    print(f"[CHECK] 0 missing ref/sdg paths across {sum(len(v) for v in all_pairs.values())} pairs")

    return 0


if __name__ == "__main__":
    sys.exit(main())
