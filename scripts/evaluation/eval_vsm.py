"""
VSM (Visual Semantic Match) evaluation for subject-driven generated images.

Uses the Mind-the-Glitch (MTG) model -- the official implementation of
"Mind-the-Glitch: Visual Correspondence for Detecting Inconsistencies in
Subject-Driven Image Generation" (https://arxiv.org/abs/2509.21989).

For each subject-driven generated image we compute the VSM metric at the
configured visual thresholds (default 0.5 / 0.6 / 0.7) by matching the
generated image against the subject reference image. Object masks required by
MTG are produced on the fly with GroundingDINO + SAM: the product
`categorical_name`, its generic form (get_common_object_name) and safe
fallbacks ("product", "object") are used as candidate GroundingDINO captions,
and the best non-full-frame box is rasterised into a mask with SAM.

Results are written to `<rating_dir>/<model>/vsm_results.json` (mirroring
eval_clip.py) and a summary line is appended to the shared evaluation log.
"""

from datetime import datetime, timezone, timedelta
import os
import sys
import json
import argparse
import hashlib

import numpy as np
from PIL import Image
from tqdm import tqdm
import math

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
# Reuse the discovery / reference lookup / logging helpers from eval_clip.py
from eval_clip import discover_subjects, get_reference_path, get_generated_images, log_eval_summary  # noqa: E402

# Reuse the generic-object-name mapping from the distortion pipeline so
# GroundingDINO gets an unambiguous caption (e.g. "face mask" -> "mask").
DISTORTION_LIB_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "distortion", "lib")
if DISTORTION_LIB_DIR not in sys.path:
    sys.path.insert(0, DISTORTION_LIB_DIR)
from mask_dino_adaptive import get_common_object_name  # noqa: E402

DEFAULT_MTG_REPO = (
    "/root/Desktop/workspace/woosung/commercial-dreambench/mind-the-glitch"
    if os.path.isdir("/root/Desktop/workspace/woosung/commercial-dreambench/mind-the-glitch")
    else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mind-the-glitch")
)

# GroundingDINO detection policy, mirroring
# scripts/distortion/lib/mask_dino_adaptive.py:
#   * query with a low threshold, using several candidate labels;
#   * discard boxes that cover almost the whole frame;
#   * prefer boxes above DINO_BOX_THRESHOLD, else keep the best raw detection;
#   * if nothing survives, fall back to the full image.
DINO_PIPELINE_THRESHOLD = 0.15
DINO_BOX_THRESHOLD = 0.17
DINO_MAX_AREA_RATIO = 0.90


def load_category_metadata(data_dir):
    """Build a {(category, asin): categorical_name} lookup from dataset metadata."""
    meta = {}
    if not data_dir or not os.path.isdir(data_dir):
        return meta
    for cat in sorted(os.listdir(data_dir)):
        mpath = os.path.join(data_dir, cat, "metadata.json")
        if not os.path.isfile(mpath):
            continue
        try:
            with open(mpath) as f:
                items = json.load(f)
        except Exception as e:
            print(f"Warning: could not read metadata {mpath}: {e}")
            continue
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            asin = it.get("asin")
            cat_name = it.get("categorical_name") or it.get("title")
            if asin and cat_name:
                meta[(cat, asin)] = cat_name
    return meta


def _caption_candidates(categorical_name):
    """Specific product name first, then its generic mapping, then fallbacks."""
    candidates = []
    for label in (categorical_name, get_common_object_name(categorical_name), "product", "object"):
        if label and label.strip():
            lbl = label.strip().lower()
            if lbl not in candidates:
                candidates.append(lbl)
    return candidates


def detect_object_box(img, categorical_name, gd_model, device):
    """Detect the product box, mirroring mask_dino_adaptive's detection method.

    Returns (box_xyxy or None, info). `None` means "no usable box" and the
    caller should fall back to a full-frame mask.
    """
    import torch
    from groundingdino.util.inference import predict
    from groundingdino.util import box_ops
    from mtg.utils.grounding_sam import TEXT_TRESHOLD, transform as gd_transform

    candidates = _caption_candidates(categorical_name)
    # GroundingDINO expects a period-separated multi-class caption.
    caption = " . ".join(candidates) + " ."

    image, _ = gd_transform(img, None)
    boxes, logits, _phrases = predict(
        model=gd_model,
        image=image,
        caption=caption,
        box_threshold=DINO_PIPELINE_THRESHOLD,
        text_threshold=TEXT_TRESHOLD,
        device=device,
    )

    info = {"candidates": candidates}
    if boxes.numel() == 0:
        info["reason"] = "no_detection"
        return None, info

    w, h = img.size
    scale = torch.tensor([w, h, w, h], dtype=boxes.dtype, device=boxes.device)
    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes) * scale
    boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2].clamp(0, w)
    boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2].clamp(0, h)

    img_area = float(w * h)
    kept = []
    for score, box in zip(logits.tolist(), boxes_xyxy.tolist()):
        bw = max(0.0, box[2] - box[0])
        bh = max(0.0, box[3] - box[1])
        if bw <= 1.0 or bh <= 1.0:
            continue
        if (bw * bh) / img_area > DINO_MAX_AREA_RATIO:
            continue
        kept.append((float(score), box))

    if not kept:
        info["reason"] = "only_full_frame"
        return None, info

    valid = [k for k in kept if k[0] >= DINO_BOX_THRESHOLD]
    score, box = max(valid or kept, key=lambda k: k[0])
    info.update({"reason": "valid" if valid else "below_threshold", "score": score})
    return box, info


def _sam_mask_from_box(img, box, sam_predictor, device):
    """Rasterise a pixel-space box into an object mask with SAM."""
    import torch

    image_source = np.asarray(img)
    h, w = image_source.shape[:2]
    sam_predictor.set_image(image_source)
    box_t = torch.tensor([box], dtype=torch.float, device=device)
    transformed = sam_predictor.transform.apply_boxes_torch(box_t, (h, w)).to(device)
    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed,
        multimask_output=False,
    )
    return masks[0, 0].cpu().numpy() > 0


def build_mask(img_path, desc, gd_model, sam_predictor, device, cache_path=None):
    """Return a PIL 'L' object mask (0/255) for `img_path`, caching to disk."""
    if cache_path and os.path.isfile(cache_path):
        try:
            return Image.open(cache_path).convert("L")
        except Exception:
            pass

    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    mask_np = None
    try:
        box, info = detect_object_box(img, desc, gd_model, device)
        if box is None:
            print(
                f"  [mask] no usable box for {os.path.basename(img_path)} "
                f"({info.get('reason')}); using full-frame mask"
            )
        else:
            mask_np = _sam_mask_from_box(img, box, sam_predictor, device)
    except Exception as e:
        print(f"  [mask] detection/segmentation failed for {os.path.basename(img_path)}: {e}")

    if mask_np is None:
        mask_np = np.ones((h, w), dtype=bool)
    else:
        # Guard against degenerate masks (full frame or empty) -> fall back to full frame
        ratio = float(mask_np.mean())
        if ratio < 0.005 or ratio > 0.995:
            mask_np = np.ones((h, w), dtype=bool)

    mask_pil = Image.fromarray((mask_np.astype(np.uint8) * 255), mode="L")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        # Atomic write so concurrent shards never read a half-written PNG.
        # NOTE: pass format explicitly - the temp suffix (.tmp.<pid>) is not a
        # recognised image extension, so PIL cannot infer PNG from the path.
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        mask_pil.save(tmp_path, format="PNG")
        os.replace(tmp_path, cache_path)
    return mask_pil


def main():
    parser = argparse.ArgumentParser(description="Mind-the-Glitch VSM evaluation for subject-driven generations")
    parser.add_argument("--samples_dir", type=str, required=True, help="Directory containing target samples")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory with original reference images + metadata")
    parser.add_argument("--rating_dir", type=str, default=None, help="Directory to save evaluation ratings")
    parser.add_argument("--mask_cache_dir", type=str, default=None, help="Directory to cache generated object masks")
    parser.add_argument("--category", type=str, default=None, help="Process only a specific category folder")
    parser.add_argument("--subject", type=str, default=None, help="Process only a specific subject")
    parser.add_argument("--model", type=str, nargs="+", default=None, help="Process specific model name(s)")
    parser.add_argument("--limit_subjects", type=int, default=None, help="Cap the number of subjects processed per model (for pilots)")
    parser.add_argument("--mtg_repo", type=str, default=None, help="Path to the mind-the-glitch repo")
    parser.add_argument("--vsm_thresholds", type=str, default="0.5,0.6,0.7", help="Comma-separated visual thresholds")
    parser.add_argument("--semantic_threshold", type=float, default=0.7, help="Semantic matching threshold")
    parser.add_argument("--headline_threshold", type=str, default="0.5", help="Threshold used for the summary log")
    parser.add_argument("--skip_if_done", action="store_true", help="Skip evaluation if result is already in JSON")
    args = parser.parse_args()

    mtg_repo = args.mtg_repo or os.environ.get("MTG_REPO") or DEFAULT_MTG_REPO
    if not os.path.isdir(mtg_repo):
        raise SystemExit(f"MTG repo not found at {mtg_repo}. Pass --mtg_repo.")

    thresholds = [t.strip() for t in args.vsm_thresholds.split(",") if t.strip()]
    headline = f"vsm_{args.headline_threshold}"

    # Normalize input/output paths to absolute so the /samples/ -> /rating/ convention
    # works regardless of how the script is invoked.
    args.samples_dir = os.path.abspath(args.samples_dir)
    if args.data_dir:
        args.data_dir = os.path.abspath(args.data_dir)
    if args.rating_dir:
        args.rating_dir = os.path.abspath(args.rating_dir)

    # Determine rating_dir (mirror eval_clip.py defaults)
    if args.rating_dir:
        rating_dir = args.rating_dir
    elif "/samples/" in args.samples_dir:
        rating_dir = args.samples_dir.replace("/samples/", "/rating/")
    else:
        rating_dir = os.path.join(os.path.dirname(args.samples_dir.rstrip("/")), "rating", os.path.basename(args.samples_dir.rstrip("/")))

    workspace = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # commercial-dreambench root
    # Namespaced by method so masks produced by the previous GroundingDINO
    # policy are never silently reused after this change.
    mask_cache_dir = args.mask_cache_dir or os.path.join(workspace, "outputs", "mtg_masks", "adaptive_common")

    # ---- resolve models to evaluate -------------------------------------
    if args.model is not None:
        models = []
        model_inputs = args.model if isinstance(args.model, list) else [args.model]
        for m in model_inputs:
            for sub_m in m.replace(",", " ").split():
                models.append(sub_m)
    else:
        models = [
            d for d in os.listdir(args.samples_dir)
            if os.path.isdir(os.path.join(args.samples_dir, d)) and d not in ["deprecated"]
        ]
    models = sorted(set(models))

    # ---- import MTG / heavy deps (after parsing so --help is fast) ------
    sys.path.insert(0, mtg_repo)

    import torch
    from omegaconf import OmegaConf
    from torchvision import transforms
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    import mtg.models as mtg_models
    from mtg.utils.aux_models_manager import ModelManager
    from configs.config import load_dataset_generation_config

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_cfg = load_dataset_generation_config("automated")

    print(f"[VSM] Loading MTG weights/config from HF (repo abdo-eldesokey/mind-the-glitch)...")
    mtg_ckpt_pth = hf_hub_download(repo_id="abdo-eldesokey/mind-the-glitch", filename="mtg_weights.safetensors")
    mtg_config = hf_hub_download(repo_id="abdo-eldesokey/mind-the-glitch", filename="experiment_cfg.yaml")
    training_cfg = OmegaConf.load(mtg_config)
    DTYPE = getattr(torch, training_cfg.dtype, torch.float32)
    MODEL_NAME = training_cfg.model.name

    print("[VSM] Loading auxiliary models (CleanDIFT + GroundingDINO + SAM)...")
    models_manager = ModelManager(DEVICE, dataset_cfg, load_cleandift=True, load_groundingsam=True)
    groundingdino_model = models_manager.groundingdino_model
    sam_predictor = models_manager.sam_predictor
    cleandift_model = models_manager.cleandift_model

    print(f"[VSM] Building {MODEL_NAME}...")
    model = getattr(mtg_models, MODEL_NAME)(cleandift_model, training_cfg, DEVICE, DTYPE)
    if mtg_ckpt_pth.endswith(".safetensors"):
        model.load_state_dict(load_file(mtg_ckpt_pth))
    else:
        model.load_state_dict(torch.load(mtg_ckpt_pth, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([transforms.Resize(dataset_cfg.img_size), transforms.ToTensor()])

    category_meta = load_category_metadata(args.data_dir)

    # ---- evaluation loop ------------------------------------------------
    for m in models:
        model_dir = os.path.join(args.samples_dir, m)
        if not os.path.exists(model_dir):
            continue

        print(f"\nEvaluating VSM for model subfolder: {m}")
        model_subjects = discover_subjects(
            args.samples_dir, model_filter=m, subject_filter=args.subject, category_filter=args.category
        )
        if not model_subjects:
            print(f"No subjects found for model {m}.")
            continue
        if args.limit_subjects is not None:
            model_subjects = model_subjects[: args.limit_subjects]

        out_dir = os.path.join(rating_dir, m)
        os.makedirs(out_dir, exist_ok=True)
        results_file = os.path.join(out_dir, "vsm_results.json")

        results = {}
        if os.path.exists(results_file):
            try:
                with open(results_file) as f:
                    results = json.load(f)
                if args.skip_if_done and "overall_mean" in results:
                    om = results["overall_mean"]
                    n = results.get("count", 0)
                    print(f"Model '{m}' VSM evaluation already completed (headline {headline}: {om.get(headline, float('nan')):.4f}). Skipping.")
                    log_eval_summary("VSM", m, n, om.get(headline, 0.0))
                    continue
            except Exception as e:
                print(f"Warning: Failed to load existing results file {results_file}: {e}")
        results.pop("overall_mean", None)
        results.pop("overall_mean_zero_filled", None)
        results.pop("count", None)
        results.pop("total_images", None)
        results.pop("undefined_count", None)

        for s in tqdm(model_subjects, desc="Subjects"):
            subj_dir = s["full_path"]
            ref_path = get_reference_path(subj_dir, category=s["category"], subject=s["subject"], data_dir=args.data_dir)
            if not ref_path:
                continue

            gen_images = get_generated_images(subj_dir)
            if not gen_images:
                continue

            desc = category_meta.get((s["category"], s["subject"])) or "product"
            desc = desc.strip().lower()

            # Reference mask (shared across generated variations of a subject)
            ref_cache = os.path.join(
                mask_cache_dir, "reference", s["category"] or "", s["subject"] + ".png"
            )
            try:
                ref_mask = build_mask(ref_path, desc, groundingdino_model, sam_predictor, DEVICE, ref_cache)
            except Exception as e:
                print(f"  [mask] reference mask failed for {ref_path}: {e}")
                continue

            for img_name in gen_images:
                img_path = os.path.join(subj_dir, img_name)
                img_base = os.path.splitext(img_name)[0]

                if s["category"]:
                    key = f"{s['category']}_{s['subject']}_{img_base}"
                else:
                    key = f"{s['subject']}_{img_base}"

                if key in results and args.skip_if_done:
                    continue

                gen_cache = os.path.join(
                    mask_cache_dir, "generated", m, s["category"] or "", s["subject"], img_base + ".png"
                )
                try:
                    gen_mask = build_mask(img_path, desc, groundingdino_model, sam_predictor, DEVICE, gen_cache)
                    img1 = Image.open(img_path).convert("RGB")
                    img2 = Image.open(ref_path).convert("RGB")
                    with torch.no_grad():
                        out = model.inference(
                            img1, img2,
                            img1_obj_mask_p=gen_mask,
                            img2_obj_mask_p=ref_mask,
                            transform=transform,
                        )
                    metrics = out["metrics"]
                    scores = {}
                    for t in thresholds:
                        val = float(metrics[f"vsm_{t}"][0])
                        # VSM is undefined (NaN) when no semantic correspondences pass
                        # the semantic threshold; store as null rather than NaN.
                        scores[f"vsm_{t}"] = None if math.isnan(val) else val
                    results[key] = scores
                except Exception as e:
                    print(f"Error evaluating VSM for {img_path}: {e}")

        # ---- aggregate --------------------------------------------------
        # Per-image entries are dicts of {vsm_<t>: value|null}; null = undefined
        # (no semantic correspondences), excluded from the primary mean but
        # also reported in a zero-filled mean.
        defined = {f"vsm_{t}": [] for t in thresholds}
        defined_all = {f"vsm_{t}": [] for t in thresholds}
        undefined_count = 0
        n_images = 0
        for k, v in results.items():
            if not isinstance(v, dict) or f"vsm_{thresholds[0]}" not in v:
                continue
            n_images += 1
            is_undef = all(v.get(f"vsm_{t}") is None for t in thresholds)
            if is_undef:
                undefined_count += 1
            for t in thresholds:
                x = v.get(f"vsm_{t}")
                defined_all[f"vsm_{t}"].append(0.0 if x is None else x)
                if x is not None:
                    defined[f"vsm_{t}"].append(x)

        if defined[f"vsm_{thresholds[0]}"]:
            overall_mean = {
                k: (float(sum(vals) / len(vals)) if vals else float("nan"))
                for k, vals in defined.items()
            }
            zero_filled_mean = {k: float(sum(vals) / len(vals)) for k, vals in defined_all.items()}
            results["overall_mean"] = overall_mean
            results["overall_mean_zero_filled"] = zero_filled_mean
            results["count"] = len(defined[f"vsm_{thresholds[0]}"])
            results["total_images"] = n_images
            results["undefined_count"] = undefined_count
            print(
                f"Model '{m}' mean VSM: " + ", ".join(f"{k}={v:.4f}" for k, v in overall_mean.items())
                + f"  (defined {results['count']}/{n_images}; undefined={undefined_count})"
            )
            log_eval_summary("VSM", m, results["count"], overall_mean.get(headline, 0.0))

            try:
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=4)
                print(f"Saved VSM results to {results_file}")
            except Exception as e:
                print(f"Error saving results file: {e}")
        else:
            print(f"No VSM scores computed for model '{m}'.")


if __name__ == "__main__":
    main()
