#!/usr/bin/env python3
"""DINOv3 CLS cosine baseline on the saved reference–reference occlusion pilot."""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pilot_verifier", HERE / "pilot_post_verifier.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rubrics-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    source = args.model_dir / "dinov3-6876159a11b4df116f30f667f8c9888617df0751"
    checkpoint = args.model_dir / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    if not source.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("pinned DINOv3 source or checkpoint missing")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this pilot")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "README.md").write_text(
        "# DINOv3 reference–reference occlusion pilot\n\n"
        f"Inputs: {args.input_dir}\n\nModel files: {args.model_dir}\n\n"
        "Architecture: official DINOv3 ViT-L/16, commit 6876159a11b4df116f30f667f8c9888617df0751. "
        "Checkpoint SHA-256: 8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035. "
        "Preprocess: resize shorter edge to 256 (bicubic), center crop 224, ImageNet normalize. "
        "Metric: raw L2-normalized CLS cosine and (cosine+1)/2, averaged per rubric and per image pair. "
        "Crop perturbations replicate the first-stage evaluation.\n"
    )
    sys.path.insert(0, str(source))
    from dinov3.hub.backbones import dinov3_vitl16
    model = dinov3_vitl16(pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    rubrics = pilot.crop_eval.load_all_rubrics(args.rubrics_dir)
    detector = pilot.crop_eval.VLMDetector(cache_file=args.input_dir / "cache_original.json")
    pairs = json.loads((args.input_dir / "pairs.json").read_text())
    tasks = []
    for pair in pairs:
        if pair["ref_image"] != pair["sdg_image"]:
            raise ValueError("expected identical reference paths")
        rub = rubrics.get(f'{pair["category"]}/{pair["asin"]}') or rubrics[pair["asin"]]
        boxes = detector.cache.get(detector.get_cache_key(pair["ref_image"], [r["title"] for r in rub if "title" in r]))
        if boxes is None:
            raise ValueError(f'missing boxes for {pair["sample_key"]}')
        for idx, item in enumerate(rub):
            title = item["title"]
            matches = [b for b in boxes if b.get("label", "").strip().lower() == title.strip().lower()
                       or title.strip().lower() in b.get("description", "").lower()]
            if not matches:
                raise ValueError(f"missing box for {title}")
            tasks.append((pair, idx, title, matches[0]["bbox"]))
    if len(tasks) != 63:
        raise ValueError(f"expected 63 crop tasks, found {len(tasks)}")
    records = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(tasks), args.batch_size), desc="DINOv3 crop batches", unit="batch"):
            batch = tasks[start:start + args.batch_size]
            tensors = []
            for pair, idx, title, bbox in batch:
                with Image.open(pair["ref_image"]) as im:
                    image = im.convert("RGB")
                clean = pilot.crop_eval.extract_context_crop(image, bbox)
                tensors.append(transform(clean))
                for pct in (10, 20, 30):
                    _, perturbed, _, _ = pilot.reconstruct(image, bbox, pair["ref_image"], title, pct)
                    tensors.append(transform(perturbed))
            features = F.normalize(model(torch.stack(tensors).cuda()), dim=-1).reshape(len(batch), 4, -1)
            cosine = (features[:, :1] * features).sum(-1).cpu().tolist()
            for (pair, idx, title, bbox), values in zip(batch, cosine):
                records.append({"sample_key": pair["sample_key"], "rubric_index": idx, "rubric_title": title,
                                "bbox": bbox, "raw_cosine": dict(zip(("clean", "10", "20", "30"), values)),
                                "normalized_cosine": dict(zip(("clean", "10", "20", "30"), [(x + 1) / 2 for x in values]))})
    (args.output_dir / "crop_scores.json").write_text(json.dumps(records, indent=2) + "\n")
    pair_scores = defaultdict(lambda: defaultdict(list))
    for record in records:
        for condition, score in record["normalized_cosine"].items():
            pair_scores[record["sample_key"]][condition].append(score)
    aggregates = {key: {cond: sum(values) / len(values) for cond, values in conditions.items()}
                  for key, conditions in pair_scores.items()}
    mean_crop = {cond: sum(r["normalized_cosine"][cond] for r in records) / len(records) for cond in ("clean", "10", "20", "30")}
    mean_pair = {cond: sum(p[cond] for p in aggregates.values()) / len(aggregates) for cond in mean_crop}
    summary = {"n_crops": len(records), "n_pairs": len(aggregates), "crop_weighted_means": mean_crop,
               "pair_weighted_means": mean_pair, "pair_aggregates": aggregates,
               "crop_mean_delta_from_clean": {c: mean_crop[c] - mean_crop["clean"] for c in mean_crop},
               "pair_mean_delta_from_clean": {c: mean_pair[c] - mean_pair["clean"] for c in mean_pair}}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
