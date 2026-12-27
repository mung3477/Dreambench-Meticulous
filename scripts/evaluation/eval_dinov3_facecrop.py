#!/usr/bin/env python3
"""
eval_dinov3_facecrop.py

DINOv3 (facebook/dinov3-vitb16-pretrain-lvd1689m) identity-similarity evaluation for
the dreambench_plus human slice.

Pass 1 (face crops): ref vs tgt cropped at their ArcFace-detected face boxes with a
0.15 margin (clamped to image bounds) -> dinov3_facecrop_results.json
Pass 2 (full images): ref vs tgt full image -> dinov3_fullimage_results.json

Cosine of CLS embeddings mapped to [0, 1] as (s + 1) / 2, matching the DINOv3Evaluator
convention in scripts/evaluation/evaluate_bbox-crop_efficient.py.

Pairs with missing face boxes (ArcFace found no face) are excluded from pass 1 only.

Usage:
  .venv-vllm/bin/python3 scripts/evaluation/eval_dinov3_facecrop.py
  .venv-vllm/bin/python3 scripts/evaluation/eval_dinov3_facecrop.py --skip_if_done
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PAIRS_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "pairs.json"
DEFAULT_BOXES_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval" / "arcface_face_boxes.json"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval"
DEFAULT_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def load_model(model_name: str, device: torch.device):
    from transformers import AutoModel, AutoImageProcessor
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(model_name)
    return model, processor


@torch.inference_mode()
def embed_images(model, processor, images: List[Image.Image], device: torch.device, batch_size: int) -> np.ndarray:
    embs: List[torch.Tensor] = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        inputs = processor(images=chunk, return_tensors="pt").to(device)
        out = model(**inputs)
        cls = F.normalize(out.last_hidden_state[:, 0, :], p=2, dim=-1)
        embs.append(cls.cpu())
    return torch.cat(embs, dim=0).numpy()


def cos_to_unit(embs_ref: np.ndarray, embs_tgt: np.ndarray) -> np.ndarray:
    sims = np.sum(embs_ref * embs_tgt, axis=-1)
    return np.clip((sims + 1.0) / 2.0, 0.0, 1.0)


def crop_with_margin(img: Image.Image, box: List[float], margin: float) -> Image.Image:
    w, h = img.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    nx1 = max(0, int(round(x1 - mx)))
    ny1 = max(0, int(round(y1 - my)))
    nx2 = min(w, int(round(x2 + mx)))
    ny2 = min(h, int(round(y2 + my)))
    if nx2 <= nx1:
        nx2 = min(w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(h, ny1 + 1)
    return img.crop((nx1, ny1, nx2, ny2))


def run_pass(
    name: str,
    pairs: List[Dict[str, Any]],
    boxes_map: Optional[Dict[str, Any]],
    use_boxes: bool,
    margin: float,
    model, processor, device, batch_size: int,
    out_path: Path,
    skip_if_done: bool,
) -> Dict[str, float]:
    if skip_if_done and out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and all(isinstance(v, (int, float)) for v in existing.values()) and existing:
                print(f"[Skip] {out_path.name} already exists with {len(existing)} scores. Skipping pass.")
                return existing
        except Exception as e:
            print(f"[Skip Warning] Could not validate {out_path}: {e}")

    skipped_missing_box = []
    if use_boxes:
        usable = [p for p in pairs if boxes_map and p["sample_key"] in boxes_map
                  and "ref_box" in boxes_map[p["sample_key"]] and "sdg_box" in boxes_map[p["sample_key"]]]
        skipped_missing_box = [p["sample_key"] for p in pairs if p not in usable]
    else:
        usable = list(pairs)

    if not usable:
        raise RuntimeError(f"Pass '{name}' has no usable pairs (check {args_boxes_path})")

    print(f"\n[Pass: {name}] {len(usable)} pairs"
          + (f", {len(skipped_missing_box)} excluded (missing face boxes)" if use_boxes else ""))

    t0 = time.time()
    ref_imgs: List[Image.Image] = []
    sdg_imgs: List[Image.Image] = []

    for p in usable:
        ref_img = Image.open(p["ref_image"]).convert("RGB")
        sdg_img = Image.open(p["sdg_image"]).convert("RGB")
        if use_boxes:
            b = boxes_map[p["sample_key"]]
            ref_img = crop_with_margin(ref_img, b["ref_box"], margin)
            sdg_img = crop_with_margin(sdg_img, b["sdg_box"], margin)
        ref_imgs.append(ref_img)
        sdg_imgs.append(sdg_img)

    emb_ref = embed_images(model, processor, ref_imgs, device, batch_size)
    emb_sdg = embed_images(model, processor, sdg_imgs, device, batch_size)
    scores = cos_to_unit(emb_ref, emb_sdg)

    results = {p["sample_key"]: float(s) for p, s in zip(usable, scores)}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[Pass: {name}] {len(results)} scores in {time.time()-t0:.1f}s -> {out_path.name}")
    if use_boxes and skipped_missing_box:
        print(f"[Pass: {name}] Excluded (missing face boxes): {len(skipped_missing_box)}"
              f" e.g. {skipped_missing_box[:5]}")
    vals = np.array(list(results.values()))
    print(f"[Pass: {name}] mean={vals.mean():.4f} std={vals.std():.4f} min={vals.min():.4f} max={vals.max():.4f}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv3 face-crop and full-image identity similarity")
    parser.add_argument("--pairs_json", type=str, default=str(DEFAULT_PAIRS_JSON))
    parser.add_argument("--boxes_json", type=str, default=str(DEFAULT_BOXES_JSON))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip_if_done", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    print(f"[Device] Using {device}")

    args_boxes_path = args.boxes_json
    with open(args.pairs_json, "r", encoding="utf-8") as f:
        pairs = json.load(f)
    print(f"[Pairs] Loaded {len(pairs)} pairs from {args.pairs_json}")

    boxes_map = None
    if os.path.exists(args.boxes_json):
        with open(args.boxes_json, "r", encoding="utf-8") as f:
            boxes_raw = json.load(f)
        boxes_map = {k: v for k, v in boxes_raw.items() if not k.startswith("_")}
        print(f"[Boxes] Loaded {len(boxes_map)} face-box records from {args.boxes_json}")
    else:
        print(f"[Boxes Warning] {args.boxes_json} not found; pass 1 will have no usable pairs.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_model = time.time()
    model, processor = load_model(args.model_name, device)
    print(f"[Model] DINOv3 {args.model_name} loaded in {time.time()-t_model:.1f}s")

    facecrop_path = out_dir / "dinov3_facecrop_results.json"
    fullimage_path = out_dir / "dinov3_fullimage_results.json"

    t_start = time.time()
    run_pass("dinov3_facecrop", pairs, boxes_map, use_boxes=True, margin=args.margin,
             model=model, processor=processor, device=device, batch_size=args.batch_size,
             out_path=facecrop_path, skip_if_done=args.skip_if_done)

    run_pass("dinov3_fullimage", pairs, None, use_boxes=False, margin=args.margin,
             model=model, processor=processor, device=device, batch_size=args.batch_size,
             out_path=fullimage_path, skip_if_done=args.skip_if_done)

    print(f"\n[Timing] Total DINOv3 evaluation: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
