#!/usr/bin/env python3
"""
eval_arcface_fullface.py

Face-identity similarity evaluation for the dreambench_plus human slice using
insightface buffalo_l (arcface) on the FULL reference and FULL generated images.

The insightface detector performs its OWN face detection + alignment on each full
image (NOT the composition bboxes produced by our bbox-crop pipeline).
512-d L2-normalized embeddings -> cosine similarity mapped to [0, 1] via (s + 1) / 2.

Outputs (under outputs/dreambench_plus_human/bbox_crop_eval/):
  arcface_fullface_results.json  : flat {sample_key: score}
  arcface_face_boxes.json        : {sample_key: {"ref_box": [x1,y1,x2,y2], "sdg_box": [...]}} in pixels

Pairs where either image has no detected face are recorded as MISSING: they are
absent from arcface_fullface_results.json (NOT scored as zero). The missing count is
logged at the end and also stored in arcface_face_boxes.json under "_missing".

Usage:
  .venv-arcface/bin/python scripts/evaluation/eval_arcface_fullface.py
  .venv-arcface/bin/python scripts/evaluation/eval_arcface_fullface.py --skip_if_done
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PAIRS_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "pairs.json"
DEFAULT_RESULTS_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval" / "arcface_fullface_results.json"
DEFAULT_BOXES_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval" / "arcface_face_boxes.json"


def load_model(model_root: Optional[str], det_size: Tuple[int, int], ctx_id: int, providers: List[str]):
    import insightface
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", root=model_root, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def bbox_to_list(bbox) -> List[float]:
    """insightface bbox is np.ndarray([x1, y1, x2, y2]) as floats."""
    return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]


def largest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def main() -> None:
    parser = argparse.ArgumentParser(description="ArcFace (buffalo_l) full-image face identity similarity")
    parser.add_argument("--pairs_json", type=str, default=str(DEFAULT_PAIRS_JSON))
    parser.add_argument("--results_json", type=str, default=str(DEFAULT_RESULTS_JSON))
    parser.add_argument("--boxes_json", type=str, default=str(DEFAULT_BOXES_JSON))
    parser.add_argument("--model_root", type=str, default=None,
                        help="insightface model root (default: ~/.insightface via insightface default)")
    parser.add_argument("--det_size", type=int, default=640)
    parser.add_argument("--ctx_id", type=int, default=0, help="CUDA device id (-1 for CPU)")
    parser.add_argument("--providers", type=str, default=None,
                        help="Comma-separated onnxruntime providers (default: CUDA then CPU fallback)")
    parser.add_argument("--skip_if_done", action="store_true")
    parser.add_argument("--batch_report", type=int, default=20)
    args = parser.parse_args()

    with open(args.pairs_json, "r", encoding="utf-8") as f:
        pairs = json.load(f)
    print(f"[Pairs] Loaded {len(pairs)} pairs from {args.pairs_json}")

    # Resume support: keep previously computed scores
    existing_results: Dict[str, float] = {}
    if os.path.exists(args.results_json):
        try:
            with open(args.results_json, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
            print(f"[Resume] Loaded {len(existing_results)} existing scores from {args.results_json}")
        except Exception as e:
            print(f"[Resume Warning] Could not read existing results: {e}")

    pending = [p for p in pairs if p["sample_key"] not in existing_results]
    print(f"[Resume] {len(existing_results)} done, {len(pending)} pending")

    if args.skip_if_done and not pending:
        print("[Skip] All pairs already scored. Skipping.")
        return

    if args.ctx_id >= 0:
        providers = args.providers.split(",") if args.providers else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = args.providers.split(",") if args.providers else ["CPUExecutionProvider"]

    t0 = time.time()
    model_root = os.path.expanduser(args.model_root if args.model_root else "~/.insightface")
    print(f"[Model] Loading insightface buffalo_l (root={model_root}, providers={providers}, det_size={args.det_size})...")
    try:
        app = load_model(model_root, (args.det_size, args.det_size), args.ctx_id, providers)
    except Exception as e:
        print(f"[Model Warning] Preferred providers failed ({e}). Falling back to CPUExecutionProvider.")
        app = load_model(model_root, (args.det_size, args.det_size), -1, ["CPUExecutionProvider"])
    print(f"[Model] buffalo_l ready in {time.time()-t0:.1f}s")

    active_provider = None
    try:
        active_provider = app.models.get("detection").session.get_providers()
        print(f"[Model] Active onnxruntime providers: {active_provider}")
    except Exception:
        pass

    results: Dict[str, float] = dict(existing_results)
    boxes: Dict[str, Any] = {}
    missing: List[str] = []
    scores_batches = 0

    out_dir = Path(args.results_json).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, pair in enumerate(pending):
        sample_key = pair["sample_key"]
        ref_path = pair["ref_image"]
        sdg_path = pair["sdg_image"]

        embeds = {}
        detected: Dict[str, List[float]] = {}

        for tag, path in (("ref_box", ref_path), ("sdg_box", sdg_path)):
            try:
                img = np.array(Image.open(path).convert("RGB"))
            except Exception as e:
                print(f"[Warning] Failed to open {path}: {e}")
                img = None

            face = None
            if img is not None:
                faces = app.get(img)
                face = largest_face(faces)
                if face is not None:
                    detected[tag] = bbox_to_list(face.bbox)
                    embeds[tag] = np.asarray(face.normed_embedding, dtype=np.float32)
            if face is None:
                print(f"[Missing face] {sample_key}: no face detected in {path}")

        boxes[sample_key] = detected

        if "ref_box" not in detected or "sdg_box" not in detected:
            missing.append(sample_key)
        else:
            sim = float(np.dot(embeds["ref_box"], embeds["sdg_box"]))
            score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            results[sample_key] = score

        scores_batches += 1
        if scores_batches % args.batch_report == 0 or idx == len(pending) - 1:
            print(f"[Progress] {scores_batches}/{len(pending)} processed, {len(results)} scored, {len(missing)} missing, {time.time()-t0:.0f}s elapsed")
            # Incremental persistence
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            with open(args.boxes_json, "w", encoding="utf-8") as f:
                json.dump({**boxes, "_missing": missing, "_missing_count": len(missing)}, f, indent=2)

    total_expected = len(pairs)
    print(f"\n[Summary] Scored {len(results)}/{total_expected} pairs; missing faces: {len(missing)}")
    if missing:
        print(f"[Summary] Missing sample_keys: {missing}")

    # Final write (ensure missing boxes recorded even if last batch boundary skipped)
    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(args.boxes_json, "w", encoding="utf-8") as f:
        json.dump({**boxes, "_missing": missing, "_missing_count": len(missing)}, f, indent=2)

    print(f"[Write] {args.results_json}")
    print(f"[Write] {args.boxes_json}")
    print(f"[Timing] ArcFace full-face evaluation took {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
