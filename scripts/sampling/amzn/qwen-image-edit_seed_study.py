import os
import json
import time
import shutil
import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from diffusers import QwenImageEditPlusPipeline
from diffusers.utils import load_image

REPO_ROOT = Path(__file__).resolve().parents[3]


def find_target(data_dir, category, metadata_filename, asin, variation_file):
    """Locate one (asin, variation) entry in the category metadata."""
    metadata_path = os.path.join(data_dir, category, metadata_filename)
    if not os.path.exists(metadata_path):
        metadata_path = os.path.join(data_dir, category, "metadata.json")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    for item in metadata:
        if item["asin"] != asin:
            continue
        for variation in item.get("variation_files", []):
            if os.path.basename(variation["file"]) == os.path.basename(variation_file):
                return item, variation, metadata_path
    raise ValueError(f"No entry for asin={asin} variation={variation_file} in {metadata_path}")


def save_auxiliary_files(out_dir, ref_image_path, gt_var_src_path, var_file, prompt):
    """Copy reference + GT variation images and write the prompt txt next to the samples."""
    os.makedirs(out_dir, exist_ok=True)
    ref_out = os.path.join(out_dir, "reference.jpg")
    if os.path.exists(ref_image_path) and not os.path.exists(ref_out):
        shutil.copy(ref_image_path, ref_out)
    gt_out = os.path.join(out_dir, "gt_" + os.path.basename(var_file))
    if os.path.exists(gt_var_src_path) and not os.path.exists(gt_out):
        shutil.copy(gt_var_src_path, gt_out)
    stem = os.path.splitext(os.path.basename(var_file))[0]
    txt_out = os.path.join(out_dir, f"{stem}.txt")
    if not os.path.exists(txt_out):
        with open(txt_out, "w", encoding="utf-8") as f:
            f.write(prompt.strip() + "\n")


def make_contact_sheet(out_dir, var_file, seeds, results, cell=384, cols=4):
    """Grid of reference + GT + one cell per seed, each labeled, saved as contact_sheet.jpg."""
    from PIL import Image, ImageDraw

    stem = os.path.splitext(os.path.basename(var_file))[0]
    entries = [("reference", os.path.join(out_dir, "reference.jpg")),
               ("gt", os.path.join(out_dir, "gt_" + os.path.basename(var_file)))]
    for r in results:
        entries.append((f"seed {r['seed']}", r["file"]))
    entries = [(label, path) for label, path in entries if os.path.exists(path)]

    rows = (len(entries) + cols - 1) // cols
    label_h = 28
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, path) in enumerate(entries):
        img = Image.open(path).convert("RGB")
        img.thumbnail((cell, cell))
        x = (i % cols) * cell
        y = (i // cols) * (cell + label_h)
        sheet.paste(img, (x + (cell - img.width) // 2, y + (cell - img.height) // 2))
        draw.text((x + 6, y + cell + 6), label, fill="black")
    out_path = os.path.join(out_dir, f"{stem}_contact_sheet.jpg")
    sheet.save(out_path, quality=92)
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Qwen-Image-Edit-2511 seed-variation study: sample N images of one ASIN/variation with different seeds")
    parser.add_argument("--data_dir", type=str, default=str(REPO_ROOT / "assets" / "data" / "amzn"))
    parser.add_argument("--metadata_filename", type=str, default="prompt-updated_metadata.json")
    parser.add_argument("--category", type=str, default="raw_meta_Grocery_and_Gourmet_Food")
    parser.add_argument("--product", type=str, default="B01N4OXQ3R")
    parser.add_argument("--variation", type=str, default="variation_1.jpg")
    parser.add_argument("--seeds", type=str, default="12,42,100,777,1234,2024,31337,5,88,999",
                        help="Comma-separated list of integer seeds")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output dir (default: outputs/qwen-image-edit-seed-study_<YYYY-MM-DD>/<product>)")
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--num_inference_steps", type=int, default=40)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if args.out_dir is None:
        args.out_dir = str(REPO_ROOT / "outputs" / f"qwen-image-edit-seed-study_{today}" / args.product)
    os.makedirs(args.out_dir, exist_ok=True)

    item, variation, metadata_path = find_target(
        args.data_dir, args.category, args.metadata_filename, args.product, args.variation)
    var_file = variation["file"]
    prompt = variation["prompt"]
    ref_image_path = os.path.join(args.data_dir, args.category, item["reference_file"])
    gt_var_src_path = os.path.join(args.data_dir, args.category, var_file)

    save_auxiliary_files(args.out_dir, ref_image_path, gt_var_src_path, var_file, prompt)

    stem = os.path.splitext(os.path.basename(var_file))[0]
    print(f"Subject : {args.category} / {args.product} — {item['title']}")
    print(f"Variation: {var_file}")
    print(f"Prompt  : {prompt}")
    print(f"Seeds   : {seeds}")
    print(f"Out dir : {args.out_dir}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Loading Qwen-Image-Edit-2511 on {device}...")
    load_t0 = time.time()
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=None)
    print(f"Model loaded in {time.time() - load_t0:.1f}s")

    reference_image = load_image(ref_image_path).convert("RGB")
    if args.width and args.height:
        reference_image = reference_image.resize((args.width, args.height))

    results = []
    started_at = datetime.now(timezone.utc).isoformat()
    for seed in tqdm(seeds, desc="Seeds"):
        out_path = os.path.join(args.out_dir, f"{stem}_seed{seed}.jpg")
        t0 = time.time()
        try:
            generator = torch.Generator(device=device.type).manual_seed(seed)
            inputs = {
                "image": [reference_image],
                "prompt": prompt,
                "generator": generator,
                "true_cfg_scale": args.true_cfg_scale,
                "negative_prompt": " ",
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale,
                "num_images_per_prompt": 1,
            }
            with torch.inference_mode():
                result = pipe(**inputs).images[0]
            result.save(out_path)
            elapsed = time.time() - t0
            results.append({"seed": seed, "file": out_path, "seconds": round(elapsed, 2)})
            print(f"seed {seed}: saved {out_path} ({elapsed:.1f}s)")
        except Exception as e:
            print(f"seed {seed}: FAILED — {e}")
            results.append({"seed": seed, "file": None, "error": str(e)})
        # Persist progress after every seed so a crash keeps what we have.
        run_info = {
            "task": "qwen-image-edit seed-variation study",
            "model": "Qwen/Qwen-Image-Edit-2511",
            "mode": "ti2i (image edit with reference)",
            "category": args.category,
            "asin": args.product,
            "title": item["title"],
            "variation_file": var_file,
            "metadata_path": metadata_path,
            "prompt": prompt,
            "seeds": seeds,
            "true_cfg_scale": args.true_cfg_scale,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "width": args.width,
            "height": args.height,
            "dtype": "bfloat16",
            "device": str(device),
            "started_at": started_at,
            "results": results,
        }
        with open(os.path.join(args.out_dir, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2, ensure_ascii=False)

    ok = [r for r in results if r.get("file")]
    print(f"Done: {len(ok)}/{len(seeds)} seeds generated.")
    if ok:
        sheet = make_contact_sheet(args.out_dir, var_file, seeds, ok)
        print(f"Contact sheet: {sheet}")


if __name__ == "__main__":
    main()
