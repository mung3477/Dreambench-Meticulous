#!/usr/bin/env python3
"""
eval_lvface_fullface.py

Face-identity similarity evaluation for the dreambench_plus human slice using
ByteDance LVFace (ICCV 2025 Highlight, ViT face-recognition SOTA, checkpoint
LVFace-L_Glint360K) on the FULL reference and FULL generated images.

The insightface buffalo_l detector performs its OWN face detection + alignment on
each full image (NOT the composition bboxes produced by our bbox-crop pipeline),
exactly as in eval_arcface_fullface.py, so that:
  - the detected-pair set matches the ArcFace pass (same detector, same settings),
  - the alignment crop fed to the recognizer is apples-to-apples.

Embedding: the official LVFace ONNX runtime (models/LVFace/inference_onnx.py,
class LVFaceONNXInferencer) via sys.path insertion into the cloned repo; its
official preprocessing (5-landmark ArcFace alignment crop -> resize 112x112 ->
(RGB/255 - 0.5)/0.5, CHW) is applied to the insightface norm_crop'd face, and the
512-d embedding is compared by cosine similarity mapped to [0, 1] via (s + 1) / 2.

Outputs (under outputs/dreambench_plus_human/bbox_crop_eval/):
  lvface_fullface_results.json  : flat {sample_key: score}
  lvface_face_boxes.json        : {sample_key: {"ref_box": [x1,y1,x2,y2], "sdg_box": [...]}} in pixels

Pairs where either image has no detected face are recorded as MISSING: they are
absent from lvface_fullface_results.json (NOT scored as zero). The missing count is
logged at the end and also stored in lvface_face_boxes.json under "_missing".

Usage:
  .venv-arcface/bin/python scripts/evaluation/eval_lvface_fullface.py
  .venv-arcface/bin/python scripts/evaluation/eval_lvface_fullface.py --skip_if_done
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
OUTPUT_DIR = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval"
DEFAULT_RESULTS_JSON = OUTPUT_DIR / "lvface_fullface_results.json"
DEFAULT_BOXES_JSON = OUTPUT_DIR / "lvface_face_boxes.json"

DEFAULT_ONNX = REPO_ROOT / "models" / "LVFace_model" / "LVFace-L_Glint360K" / "LVFace-L_Glint360K.onnx"
LVFACE_REPO = REPO_ROOT / "models" / "LVFace"
LVFACE_MODEL_DIR = REPO_ROOT / "models" / "LVFace_model"


def load_detector(model_root: Optional[str], det_size: Tuple[int, int], ctx_id: int, providers: List[str]):
    import insightface
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", root=model_root, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


def load_lvface(onnx_path: str, providers: List[str]):
    """Official LVFace ONNX inferencer from the cloned repo (models/LVFace/inference_onnx.py)."""
    if not LVFACE_REPO.exists():
        raise FileNotFoundError(f"LVFace repo not found at {LVFACE_REPO}; expected a git clone of "
                                f"https://github.com/bytedance/LVFace")
    sys.path.insert(0, str(LVFACE_REPO))
    from inference_onnx import LVFaceONNXInferencer

    inferencer = LVFaceONNXInferencer(model_path=onnx_path, use_gpu=True)
    # Force the requested provider set (the class hardcodes CUDA/CPU providers).
    inferencer.ort_session.set_providers(providers)
    inferencer.providers = list(inferencer.ort_session.get_providers())
    return inferencer


def lvface_embed(inferencer, aligned_bgr: np.ndarray) -> np.ndarray:
    """Official preprocessing (resize 112x112 -> RGB -> (x/255 - .5)/.5, CHW, float32) + forward."""
    blob = inferencer._preprocess_image(np.ascontiguousarray(aligned_bgr))
    out = inferencer.ort_session.run([inferencer.output_name], {inferencer.input_name: blob})[0]
    return np.asarray(out, dtype=np.float32).flatten()


def bbox_to_list(bbox) -> List[float]:
    """insightface bbox is np.ndarray([x1, y1, x2, y2]) as floats."""
    return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]


def largest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def main() -> None:
    parser = argparse.ArgumentParser(description="LVFace (buffalo_l align) full-image face identity similarity")
    parser.add_argument("--pairs_json", type=str, default=str(DEFAULT_PAIRS_JSON))
    parser.add_argument("--results_json", type=str, default=str(DEFAULT_RESULTS_JSON))
    parser.add_argument("--boxes_json", type=str, default=str(DEFAULT_BOXES_JSON))
    parser.add_argument("--model_root", type=str, default=None,
                        help="insightface model root (default: ~/.insightface via insightface default)")
    parser.add_argument("--onnx", type=str, default=str(DEFAULT_ONNX),
                        help="path to the LVFace ONNX weights (default: models/LVFace_model/LVFace-L_Glint360K/...)")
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

    onnx_path = os.path.expanduser(args.onnx)
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"LVFace ONNX weights not found at {onnx_path}")

    t0 = time.time()
    model_root = os.path.expanduser(args.model_root if args.model_root else "~/.insightface")
    print(f"[Model] Loading insightface buffalo_l detector (root={model_root}, providers={providers}, det_size={args.det_size})...")
    try:
        app = load_detector(model_root, (args.det_size, args.det_size), args.ctx_id, providers)
    except Exception as e:
        print(f"[Model Warning] Preferred detector providers failed ({e}). Falling back to CPUExecutionProvider.")
        app = load_detector(model_root, (args.det_size, args.det_size), -1, ["CPUExecutionProvider"])
    print(f"[Model] buffalo_l detector ready in {time.time()-t0:.1f}s")

    active_provider = None
    try:
        active_provider = app.models.get("detection").session.get_providers()
        print(f"[Model] Detector onnxruntime providers: {active_provider}")
    except Exception:
        pass

    print(f"[Model] Loading LVFace ONNX ({onnx_path}, providers={providers})...")
    lv = load_lvface(onnx_path, providers)
    print(f"[Model] LVFace ready in {time.time()-t0:.1f}s; active providers {lv.providers}; "
          f"input {lv.input_name}{lv.ort_session.get_inputs()[0].shape}")

    from insightface.utils import face_align

    results: Dict[str, float] = dict(existing_results)
    boxes: Dict[str, Any] = {}
    missing: List[str] = []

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
                img_rgb = np.array(Image.open(path).convert("RGB"))
            except Exception as e:
                print(f"[Warning] Failed to open {path}: {e}")
                img_rgb = None

            face = None
            if img_rgb is not None:
                faces = app.get(img_rgb)  # insightface expects RGB uint8 (as in the ArcFace pass)
                face = largest_face(faces)
                if face is not None:
                    detected[tag] = bbox_to_list(face.bbox)
                    # Same alignment crop as the ArcFace recognizer (norm_crop on the 5 landmarks),
                    # so the LVFace input is apples-to-apples with the ArcFace embedding image.
                    aligned_rgb = face_align.norm_crop(img_rgb, landmark=face.kps, image_size=112)
                    aligned_bgr = np.ascontiguousarray(aligned_rgb[:, :, ::-1])  # official preprocessing reads BGR
                    embeds[tag] = lvface_embed(lv, aligned_bgr)
            if face is None:
                print(f"[Missing face] {sample_key}: no face detected in {path}")

        boxes[sample_key] = detected

        if "ref_box" not in detected or "sdg_box" not in detected:
            missing.append(sample_key)
        else:
            emb_ref = embeds["ref_box"].astype(np.float32)
            emb_sdg = embeds["sdg_box"].astype(np.float32)
            n1 = float(np.linalg.norm(emb_ref))
            n2 = float(np.linalg.norm(emb_sdg))
            sim = float(np.dot(emb_ref, emb_sdg) / (n1 * n2)) if (n1 > 0 and n2 > 0) else 0.0
            score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            results[sample_key] = score

        if (idx + 1) % args.batch_report == 0 or idx == len(pending) - 1:
            print(f"[Progress] {idx+1}/{len(pending)} processed, {len(results)} scored, "
                  f"{len(missing)} missing, {time.time()-t0:.0f}s elapsed")
            # Incremental persistence
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            with open(args.boxes_json, "w", encoding="utf-8") as f:
                json.dump({**boxes, "_missing": missing, "_missing_count": len(missing)}, f, indent=2)

    total_expected = len(pairs)
    print(f"\n[Summary] Scored {len(results)}/{total_expected} pairs; missing faces: {len(missing)}")
    if missing:
        missing_by_subject: Dict[str, List[str]] = {}
        for k in missing:
            subj = k.rsplit("-", 1)[0]
            missing_by_subject.setdefault(subj, []).append(k)
        print(f"[Summary] Missing by subject: " +
              ", ".join(f"{s} ({len(v)})" for s, v in sorted(missing_by_subject.items())))
        print(f"[Summary] Missing sample_keys: {missing}")

    # Final write (ensure missing boxes recorded even if last batch boundary skipped)
    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(args.boxes_json, "w", encoding="utf-8") as f:
        json.dump({**boxes, "_missing": missing, "_missing_count": len(missing)}, f, indent=2)

    print(f"[Write] {args.results_json}")
    print(f"[Write] {args.boxes_json}")
    print(f"[Timing] LVFace full-face evaluation took {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
