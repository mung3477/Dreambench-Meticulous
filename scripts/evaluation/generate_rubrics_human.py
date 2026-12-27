#!/usr/bin/env python3
"""
generate_rubrics_human.py

Generates coarseNfine identity-preservation rubrics for the 20 human reference
images of the dreambench_plus human slice using Qwen/Qwen3-VL-32B-Instruct via vLLM.

Outputs assets/rubrics/dreambench_plus_human/live_subject_human_XX_<name>.json
as a JSON list of {"title": ...} entries.

Supports --skip_if_done so re-runs are cheap.

Usage:
  .venv-vllm/bin/python3 scripts/evaluation/generate_rubrics_human.py
  .venv-vllm/bin/python3 scripts/evaluation/generate_rubrics_human.py --skip_if_done
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_PAIRS_JSON = REPO_ROOT / "outputs" / "dreambench_plus_human" / "pairs.json"
DEFAULT_PROMPT = REPO_ROOT / "prompts" / "user_prompt_generate_rubric_human_coarseNfine.txt"
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "rubrics" / "dreambench_plus_human"


def local_load_image(img_path: str) -> Image.Image:
    image = Image.open(img_path)
    image = ImageOps.exif_transpose(image)
    if image.mode == "RGBA":
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB")
    return image.convert("RGB")


def parse_json_from_vlm(response_text: str) -> List[Dict[str, Any]]:
    cleaned = response_text.strip()
    match = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
    json_str = match.group(1).strip() if match else cleaned

    parsed = json.loads(json_str)
    if isinstance(parsed, dict) and "rubrics" in parsed:
        parsed = parsed["rubrics"]
    if isinstance(parsed, dict) and "evaluations" in parsed:
        parsed = parsed["evaluations"]

    if isinstance(parsed, dict):
        # {title: description} mapping fallback
        parsed = [{"title": k} for k in parsed.keys()]
    if not isinstance(parsed, list):
        raise ValueError(f"Unexpected rubric JSON root type: {type(parsed)}")

    items = []
    for entry in parsed:
        if isinstance(entry, str):
            items.append({"title": entry})
        elif isinstance(entry, dict):
            if "title" in entry:
                items.append({"title": str(entry["title"])})
            else:
                raise ValueError(f"Rubric entry missing 'title': {entry}")
        else:
            raise ValueError(f"Unexpected rubric entry: {entry}")
    return items


def collect_targets(pairs_json: Path) -> List[Dict[str, str]]:
    with open(pairs_json, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    subjects: Dict[str, Dict[str, str]] = {}
    for p in pairs:
        key = p.get("rubric_key") or p.get("asin")
        if key and key not in subjects:
            subjects[key] = {"rubric_key": key, "ref_image": p["ref_image"]}

    return sorted(subjects.values(), key=lambda x: x["rubric_key"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate coarseNfine rubrics for dreambench_plus human subjects")
    parser.add_argument("-m", "--model_name", type=str, default="Qwen/Qwen3-VL-32B-Instruct")
    parser.add_argument("--pairs_json", type=str, default=str(DEFAULT_PAIRS_JSON))
    parser.add_argument("-p", "--prompt_file", type=str, default=str(DEFAULT_PROMPT),
                        help="Path to the rubric-generation prompt file")
    parser.add_argument("--rubrics_dir", type=str, default=str(DEFAULT_OUT_DIR),
                        help="Output directory for per-subject rubric JSONs")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "transformers"])
    parser.add_argument("--skip_if_done", action="store_true",
                        help="Exit early when every target rubric already exists and parses validly")
    args = parser.parse_args()

    prompt_path = Path(args.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    with open(prompt_path, "r", encoding="utf-8") as f:
        user_prompt = f.read().strip()

    out_dir = Path(args.rubrics_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = collect_targets(Path(args.pairs_json))
    print(f"[Targets] {len(targets)} human subjects from {args.pairs_json}")

    pending = []
    skipped = []
    for t in targets:
        out_file = out_dir / f"{t['rubric_key']}.json"
        if out_file.exists():
            try:
                with open(out_file, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if isinstance(existing, list) and len(existing) >= 1 and all("title" in e for e in existing):
                    skipped.append(t["rubric_key"])
                    continue
            except Exception:
                pass
        pending.append(t)

    print(f"[Targets] {len(skipped)} already generated, {len(pending)} pending")

    if args.skip_if_done and not pending:
        print("[Skip] All rubrics already exist. Skipping model load.")
        return

    if not pending:
        print("[Done] Nothing to generate.")
        return

    # ---- Engine ----
    engine_type = None
    vllm_engine = None
    vllm_sampling = None
    processor = None
    hf_model = None

    if args.backend in ["auto", "vllm"]:
        try:
            from vllm import LLM, SamplingParams
            print(f"[Engine] Initializing vLLM for {args.model_name}...")
            vllm_engine = LLM(
                model=args.model_name,
                trust_remote_code=True,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                limit_mm_per_prompt={"image": 1},
            )
            vllm_sampling = SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
            )
            engine_type = "vllm"
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
            print("[Engine] vLLM backend initialized.")
        except Exception as e:
            print(f"[Engine Note] vLLM unavailable or failed ({e}). Falling back to Transformers.")

    if engine_type is None:
        import torch
        from transformers import AutoProcessor
        print(f"[Engine] Initializing Transformers backend for {args.model_name}...")
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
        try:
            from transformers import Qwen3VLForConditionalGeneration as cls
        except ImportError:
            from transformers import AutoModelForVision2Seq as cls
        hf_model = cls.from_pretrained(
            args.model_name, torch_dtype=torch.bfloat16, device_map="auto"
        ).eval()
        engine_type = "transformers"
        print("[Engine] Transformers backend initialized.")

    start = time.time()
    failures = []

    for item in pending:
        rubric_key = item["rubric_key"]
        ref_image = item["ref_image"]
        out_file = out_dir / f"{rubric_key}.json"

        if not os.path.exists(ref_image):
            print(f"[Warning] Reference image missing: {ref_image}. Skipping.")
            failures.append(rubric_key)
            continue

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image", "image": ref_image},
            ],
        }]

        t0 = time.time()
        try:
            if engine_type == "vllm":
                prompt_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                outputs = vllm_engine.generate(
                    [{"prompt": prompt_text, "multi_modal_data": {"image": [local_load_image(ref_image)]}}],
                    sampling_params=vllm_sampling,
                )
                raw = outputs[0].outputs[0].text
            else:
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(
                    text=[text], images=[[local_load_image(ref_image)]], return_tensors="pt"
                )
                inputs = {k: v.to(hf_model.device) for k, v in inputs.items()}
                with __import__("torch").inference_mode():
                    gen_ids = hf_model.generate(**inputs, max_new_tokens=args.max_tokens)
                raw = processor.decode(
                    gen_ids[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

            rubrics = parse_json_from_vlm(raw)
            if len(rubrics) < 1:
                raise ValueError("Parsed rubric list is empty")

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(rubrics, f, indent=4, ensure_ascii=False)

            n_coarse = sum(1 for r in rubrics if any(
                w in r["title"].lower() for w in ["face", "head", "upper body", "torso", "clothing", "garment", "outfit"]
            ))
            print(f"[OK] {rubric_key}: {len(rubrics)} titles ({n_coarse} coarse) in {time.time()-t0:.1f}s -> {out_file.name}")
        except Exception as e:
            print(f"[ERROR] Failed to generate rubric for {rubric_key}: {e}")
            failures.append(rubric_key)

    elapsed = time.time() - start
    print(f"\n[Summary] Generated {len(pending) - len(failures)}/{len(pending)} rubrics in {elapsed/60:.1f} min")
    if failures:
        print(f"[Summary] Failures ({len(failures)}): {failures}")
        sys.exit(1)


if __name__ == "__main__":
    main()
