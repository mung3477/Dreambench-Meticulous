"""
Shared utilities for the daewon inference-time search baselines (Best-of-N / Zero-Order).

Runs in .venv-FLUX-Kontext (diffusers + QwenImageEditPlusPipeline).
Sampling settings mirror scripts/sampling/amzn/qwen-image-edit_seed_study.py so that
`seed = s` here reproduces that script's `seed s` output.
"""
import os
import json
import shutil
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

# Metrics the bbox-crop scorer can use as a search verifier (higher = better for all of them).
SCORER_METRICS = [
    "clip", "dino", "dinov3", "dreamsim", "qwen_reranker", "ours",
    "visual-likert-scale_qwen_reranker",
    "visual-likert-scale_ref-distorted_qwen_reranker",
    "visual-likert-scale_crop-distorted_qwen_reranker",
    "dino_global",  # whole-image DINOv2 CLS cosine (no bbox/crop), as scripts/evaluation/eval_dino.py
    "imagereward",  # ImageReward-v1.0 (text-image reward, uses the target prompt; needs --scorer_python .venv-imagereward)
]


# ==============================================================================
# CLI
# ==============================================================================

def add_common_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("targets")
    g.add_argument("--data_dir", type=str, default=str(REPO_ROOT / "assets" / "data" / "amzn"))
    g.add_argument("--metadata_filename", type=str, default="prompt-updated_metadata.json")
    g.add_argument("-c", "--category", nargs="*", default=None, help="Category folder(s), e.g. raw_meta_Grocery_and_Gourmet_Food (default: all)")
    g.add_argument("-a", "--product", nargs="*", default=None, help="ASIN(s) (default: all)")
    g.add_argument("--variation", nargs="*", default=None, help="Variation file basename(s), e.g. variation_1.jpg (default: all)")
    g.add_argument("--max_targets", type=int, default=None, help="Cap the number of (asin, variation) targets")
    g.add_argument("--num_outputs", type=int, default=1,
                   help="Final images kept per target. Total generated = targets x num_outputs x n (or x 1 without --metric)")

    g = parser.add_argument_group("search")
    g.add_argument("--metric", type=str, nargs="+", default=None, choices=SCORER_METRICS,
                   help="Verifier metric(s). If omitted: plain sampling, no search. With several metrics (best_of_n "
                        "only) the n candidates are generated once, scored by every metric, and each metric's best "
                        "plus the plain sample (candidate 0) are saved to <samples_dir>/<metric|plain>/...")
    g.add_argument("--n", type=int, default=16, help="Samples generated per final output (search budget). Ignored without --metric.")
    g.add_argument("--seed", type=int, default=12, help="Base seed. Output k uses seeds starting at seed + k*n.")
    g.add_argument("--seed_stride", type=int, default=None,
                   help="Output k uses seeds starting at seed + k*seed_stride (default: n). Set it to an earlier BoN "
                        "run's n to reuse that run's noises (e.g. zero_order --init_from)")

    g = parser.add_argument_group("output")
    g.add_argument("--samples_dir", type=str, required=True,
                   help="Final images: <samples_dir>/<category>/<asin>/variation_N.jpg (+ reference.jpg, gt, prompt txt)")
    g.add_argument("--search_dir", type=str, default=None,
                   help="Candidates + logs (default: <samples_dir>_search)")
    g.add_argument("--no_keep_candidates", action="store_true", help="Delete candidate images after selection (logs are kept)")
    g.add_argument("--skip_existing", action="store_true", help="Skip outputs whose final image already exists")

    g = parser.add_argument_group("generation (Qwen-Image-Edit-2511)")
    g.add_argument("--true_cfg_scale", type=float, default=4.0)
    g.add_argument("--guidance_scale", type=float, default=1.0)
    g.add_argument("--num_inference_steps", type=int, default=40)
    g.add_argument("--width", type=int, default=1024)
    g.add_argument("--height", type=int, default=1024)
    g.add_argument("--gen_batch_size", type=int, default=1, help="Images per pipeline call (raise if VRAM allows)")
    g.add_argument("--device", type=str, default="cuda:0")

    g = parser.add_argument_group("scorer (runs in a separate venv as a subprocess)")
    g.add_argument("--scorer_python", type=str, default=str(REPO_ROOT / ".venv-vllm" / "bin" / "python"),
                   help="Scorer venv. .venv-vllm (vLLM backend) is ~4.7x faster than .venv-niihau-11112 (HF backend) for ours")
    g.add_argument("--scorer_gpus", type=str, default="1", help="CUDA_VISIBLE_DEVICES for the scorer process")
    g.add_argument("--rubrics_dir", type=str, default=str(REPO_ROOT / "assets" / "rubrics" / "amzn"))
    g.add_argument("--detector_model", type=str, default="Qwen/Qwen3-VL-32B-Instruct")
    g.add_argument("--judge_model", type=str, default=None, help="Judge for --metric ours (default: detector model, shares its weights)")
    g.add_argument("--judge_prompt", type=str, default="prompts/user_prompt_evaluate_with_crops.txt")
    g.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "transformers"])
    g.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    g.add_argument("--bbox_margin", type=float, default=0.15)
    g.add_argument("--min_crop_size", type=int, default=224)
    g.add_argument("--det_batch_size", type=int, default=8)
    g.add_argument("--metric_batch_size", type=int, default=64)


def scorer_kwargs(args) -> Dict[str, Any]:
    return dict(
        python=args.scorer_python, gpus=args.scorer_gpus, metric=",".join(args.metric),
        rubrics_dir=args.rubrics_dir, detector_model=args.detector_model,
        judge_model=args.judge_model, judge_prompt=args.judge_prompt, backend=args.backend,
        gpu_memory_utilization=args.gpu_memory_utilization, bbox_margin=args.bbox_margin,
        min_crop_size=args.min_crop_size, det_batch_size=args.det_batch_size,
        metric_batch_size=args.metric_batch_size,
    )


# ==============================================================================
# Targets & files
# ==============================================================================

def collect_targets(args) -> List[Dict[str, Any]]:
    if args.category:
        categories = list(args.category)
    else:
        categories = sorted(d for d in os.listdir(args.data_dir)
                            if d.startswith("raw_meta_") and os.path.isdir(os.path.join(args.data_dir, d)))
    var_filter = {os.path.basename(v) for v in args.variation} if args.variation else None
    prod_filter = set(args.product) if args.product else None

    targets = []
    for category in categories:
        meta_path = os.path.join(args.data_dir, category, args.metadata_filename)
        if not os.path.exists(meta_path):
            meta_path = os.path.join(args.data_dir, category, "metadata.json")
        if not os.path.exists(meta_path):
            print(f"[Warn] no metadata for {category}, skipping")
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        for item in metadata:
            if prod_filter and item["asin"] not in prod_filter:
                continue
            for var in item.get("variation_files", []):
                if var_filter and os.path.basename(var["file"]) not in var_filter:
                    continue
                targets.append({
                    "category": category,
                    "asin": item["asin"],
                    "title": item.get("title", ""),
                    "ref_image_path": os.path.join(args.data_dir, category, item["reference_file"]),
                    "gt_var_src_path": os.path.join(args.data_dir, category, var["file"]),
                    "var_file": var["file"],
                    "prompt": var["prompt"],
                })
    if args.max_targets is not None:
        targets = targets[: args.max_targets]
    return targets


def output_paths(args, target: Dict[str, Any], k: int) -> Dict[str, str]:
    """Final image path for output k of a target, plus its candidate directory."""
    stem = os.path.splitext(os.path.basename(target["var_file"]))[0]  # variation_N
    name = stem if args.num_outputs == 1 else f"{stem}_o{k}"
    root = args.samples_dir
    if is_multi(args):  # one sub-tree per selector; the primary metric's tree is the "final" one
        root = os.path.join(root, args.metric[0])
    asin_dir = os.path.join(root, target["category"], target["asin"])
    search_dir = args.search_dir or args.samples_dir.rstrip("/") + "_search"
    return {
        "asin_dir": asin_dir,
        "final": os.path.join(asin_dir, f"{name}.jpg"),
        "cand_dir": os.path.join(search_dir, target["category"], target["asin"], name),
        "name": name,
    }


def is_multi(args) -> bool:
    return bool(args.metric) and len(args.metric) > 1


def selector_final(args, target: Dict[str, Any], k: int, selector: str) -> str:
    """Final image path of `selector` (a metric name or 'plain') in multi-metric mode."""
    p = output_paths(args, target, k)
    return os.path.join(args.samples_dir, selector, target["category"], target["asin"], p["name"] + ".jpg")


def save_auxiliary_files(target: Dict[str, Any], asin_dir: str) -> None:
    """reference.jpg, gt_variation_N.jpg and variation_N.txt next to the samples (same layout as the main sampler)."""
    os.makedirs(asin_dir, exist_ok=True)
    ref_out = os.path.join(asin_dir, "reference.jpg")
    if os.path.exists(target["ref_image_path"]) and not os.path.exists(ref_out):
        shutil.copy(target["ref_image_path"], ref_out)
    base = os.path.basename(target["var_file"])
    gt_out = os.path.join(asin_dir, "gt_" + base)
    if os.path.exists(target["gt_var_src_path"]) and not os.path.exists(gt_out):
        shutil.copy(target["gt_var_src_path"], gt_out)
    txt_out = os.path.join(asin_dir, os.path.splitext(base)[0] + ".txt")
    if not os.path.exists(txt_out):
        with open(txt_out, "w", encoding="utf-8") as f:
            f.write(target["prompt"].strip() + "\n")


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def gen_config(args) -> Dict[str, Any]:
    return {
        "model": MODEL_ID, "true_cfg_scale": args.true_cfg_scale, "guidance_scale": args.guidance_scale,
        "num_inference_steps": args.num_inference_steps, "width": args.width, "height": args.height,
    }


# ==============================================================================
# Generator: Qwen-Image-Edit with explicit initial noise
# ==============================================================================

class QwenEditGenerator:
    def __init__(self, args):
        from diffusers import QwenImageEditPlusPipeline

        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        print(f"[Gen] Loading {MODEL_ID} on {self.device}...")
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.dtype = self.pipe.transformer.dtype
        self.num_channels_latents = self.pipe.transformer.config.in_channels // 4
        vsf = self.pipe.vae_scale_factor
        self.lat_h = 2 * (args.height // (vsf * 2))
        self.lat_w = 2 * (args.width // (vsf * 2))
        self._ref_cache: Dict[str, Any] = {}

    def noise_from_seed(self, seed: int) -> torch.Tensor:
        """Packed initial latent (1, seq, C*4), bit-identical to what the pipeline draws for this seed."""
        from diffusers.utils.torch_utils import randn_tensor

        shape = (1, 1, self.num_channels_latents, self.lat_h, self.lat_w)
        g = torch.Generator(device=self.device).manual_seed(seed)
        lat = randn_tensor(shape, generator=g, device=self.device, dtype=self.dtype)
        return self.pipe._pack_latents(lat, 1, self.num_channels_latents, self.lat_h, self.lat_w)

    def _reference(self, path: str):
        from diffusers.utils import load_image

        if path not in self._ref_cache:
            self._ref_cache.clear()
            img = load_image(path).convert("RGB")
            if self.args.width and self.args.height:
                img = img.resize((self.args.width, self.args.height))
            self._ref_cache[path] = img
        return self._ref_cache[path]

    @torch.inference_mode()
    def generate(self, ref_image_path: str, prompt: str, noises: List[torch.Tensor]) -> List[Any]:
        """Generate one image per initial noise (deterministic given the noise)."""
        ref = self._reference(ref_image_path)
        images = []
        bs = max(1, self.args.gen_batch_size)
        for i in range(0, len(noises), bs):
            chunk = noises[i: i + bs]
            latents = torch.cat([z.to(self.device, self.dtype) for z in chunk], dim=0)
            out = self.pipe(
                image=[ref], prompt=prompt, negative_prompt=" ",
                latents=latents, num_images_per_prompt=len(chunk),
                true_cfg_scale=self.args.true_cfg_scale, guidance_scale=self.args.guidance_scale,
                num_inference_steps=self.args.num_inference_steps,
                height=self.args.height, width=self.args.width,
            )
            images.extend(out.images)
        return images


# ==============================================================================
# Driver shared by best_of_n.py / zero_order.py
# ==============================================================================

def run(args, method: str, search_fn, extra_config: Optional[Dict[str, Any]] = None) -> None:
    """
    For every (target, output k):
      - without --metric : generate one image with seed (args.seed + k)       -> plain sampling
      - with    --metric : search_fn(...) generates args.n candidates, scores them, returns the chosen one
    The chosen image is saved as the final sample in the standard layout so the
    evaluation script can consume <samples_dir> directly as --sdg_dir.
    """
    import time

    from tqdm import tqdm

    targets = collect_targets(args)
    searching = args.metric is not None
    per_output = args.n if searching else 1
    print(f"[{method}] targets={len(targets)} x num_outputs={args.num_outputs} x per_output={per_output} "
          f"-> {len(targets) * args.num_outputs * per_output} generations "
          f"({'search with ' + '+'.join(args.metric) if searching else 'plain sampling, no metric'})")
    if not targets:
        return

    search_root = args.search_dir or args.samples_dir.rstrip("/") + "_search"
    run_cfg = {"method": method if searching else "plain", "metric": args.metric, "n": per_output,
               "seed": args.seed, "num_outputs": args.num_outputs, "generation": gen_config(args),
               "argv": vars(args), **(extra_config or {})}
    write_json(os.path.join(search_root, f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json"), run_cfg)

    jobs = [(t, k) for t in targets for k in range(args.num_outputs)]
    if args.skip_existing:
        jobs = [(t, k) for t, k in jobs if not os.path.exists(output_paths(args, t, k)["final"])]
        print(f"[{method}] {len(jobs)} outputs left after --skip_existing")
    if not jobs:
        return

    gen = QwenEditGenerator(args)
    scorer = None
    if searching:
        from scorer_client import BBoxCropScorer
        scorer = BBoxCropScorer(**scorer_kwargs(args))

    try:
        for t, k in tqdm(jobs, desc=method if searching else "plain"):
            paths = output_paths(args, t, k)
            save_auxiliary_files(t, paths["asin_dir"])
            t0 = time.time()
            base_seed = args.seed + k * (args.seed_stride or per_output)
            try:
                if not searching:
                    img = gen.generate(t["ref_image_path"], t["prompt"], [gen.noise_from_seed(base_seed)])[0]
                    img.save(paths["final"])
                    print(f"[plain] {t['category']}/{t['asin']}/{paths['name']} seed={base_seed} "
                          f"({time.time() - t0:.1f}s)")
                    continue

                os.makedirs(paths["cand_dir"], exist_ok=True)
                best_img_path, log = search_fn(args, gen, scorer, t, paths, base_seed)
                shutil.copy(best_img_path, paths["final"])
                for sel, src in log.get("selected_files", {}).items():  # multi-metric: every selector + plain
                    dst = selector_final(args, t, k, sel)
                    save_auxiliary_files(t, os.path.dirname(dst))
                    shutil.copy(src, dst)
                log["selected_files"] = {sel: os.path.basename(src) for sel, src in log.get("selected_files", {}).items()}
                log.update({"category": t["category"], "asin": t["asin"], "var_file": t["var_file"],
                            "prompt": t["prompt"], "final": paths["final"], "seconds": round(time.time() - t0, 1)})
                write_json(os.path.join(paths["cand_dir"], "search_log.json"), log)
                if args.no_keep_candidates:
                    for f in os.listdir(paths["cand_dir"]):
                        if f.endswith(".jpg"):
                            os.remove(os.path.join(paths["cand_dir"], f))
                print(f"[{method}] {t['category']}/{t['asin']}/{paths['name']}: best={log['best_score']:.4f} "
                      f"(first={log['first_score']:.4f}) ({time.time() - t0:.1f}s)")
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[{method}] FAILED {t['category']}/{t['asin']}/{paths['name']}: {e}")
                if scorer is not None and scorer.proc.poll() is not None:
                    raise
    finally:
        if scorer is not None:
            scorer.close()
