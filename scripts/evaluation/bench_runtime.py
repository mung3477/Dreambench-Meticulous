"""
bench_runtime.py

Fair per-pair runtime (latency) comparison of the evaluation methods used in this
repo:

    clip, dino, qwen3-embedding, dreambench_pp, viescore, keypoint, vsm, bbox-crop

Methodology (designed to be reportable in a paper):
  1. A single pair manifest is built once: (reference, generated) image pairs
     sampled with a fixed seed, stratified proportionally across category strata.
     All methods are measured on the exact same manifest (manifest is cached to
     disk and reused across runs so methods can be benchmarked process-by-process).
  2. Each runner reuses the exact model classes / entry points of the production
     evaluation scripts (eval_clip.py, eval_dino.py, eval_qwen_embedding.py,
     eval_dreambench_plus_efficient.py, eval_viescore_efficient.py, eval_AKI.py,
     eval_vsm.py, evaluate_bbox-crop_efficient.py). What is measured is the
     evaluation pipeline itself, not a reimplementation.
  3. One-time model load is timed separately ("load_s") and excluded from
     per-pair latency.
  4. W warm-up pairs are scored untracked first, then each manifest pair is
     timed individually with torch.cuda.synchronize() around a
     time.perf_counter() window.
  5. "Per-pair" always means the full scoring of one (ref, gen) pair from
     scratch: image loading + preprocessing + scoring, with NO cross-pair
     caching (fresh VLM detection caches, masks built without cache, reference
     embeddings re-computed). This is the common denominator across methods.

Example (recommended: one method per process, sequential, pinned to one GPU):

    python scripts/evaluation/bench_runtime.py \
        --samples_dir samples/amzn/noised-1.0x_masked-dino-adaptive_height-ratio-1.0_timestep-10 \
        --n_pairs 100 --seed 42 --warmup 3

Outputs (under logs/benchmark/runtime by default):
    pairs_manifest.json   the shared set of pairs (reused across methods)
    runtime_results.json  per-pair raw timings (+scores) per method
    summary.csv / .md     load time, mean/median/p95/CI per pair, projected total
    fig_runtime.pdf/.png  log-scale bar chart of median per-pair latency
"""

import os
import sys
import json
import time
import math
import random
import argparse
import statistics
from datetime import datetime, timezone, timedelta
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, SCRIPT_DIR)  # reuse helpers from sibling scripts

# Discovery helpers mirroring eval_clip.py lines 39-134, kept self-contained so
# manifest building works in method venvs without `transformers` (e.g. .venv-AKI).
# The token filters / ref-name lists are identical to the production helpers.

def discover_subjects(samples_dir, model_filter=None, subject_filter=None, category_filter=None):
    if model_filter:
        if isinstance(model_filter, list):
            models = model_filter
        elif isinstance(model_filter, str):
            models = [sub_m for sub_m in model_filter.replace(',', ' ').split()]
        else:
            models = [model_filter]
    else:
        models = [d for d in os.listdir(samples_dir)
                  if os.path.isdir(os.path.join(samples_dir, d)) and d not in ['deprecated']]

    subjects = []
    for m in models:
        m_dir = os.path.join(samples_dir, m)
        if not os.path.exists(m_dir):
            continue

        for name in sorted(os.listdir(m_dir)):
            p1 = os.path.join(m_dir, name)
            if not os.path.isdir(p1) or name == 'deprecated':
                continue

            subdirs = [d for d in os.listdir(p1)
                       if os.path.isdir(os.path.join(p1, d)) and d != '.ipynb_checkpoints']
            if subdirs:
                # Category-nested structure (e.g. category/asin)
                for subname in sorted(subdirs):
                    p2 = os.path.join(p1, subname)
                    if category_filter and name != category_filter:
                        continue
                    if subject_filter and subname != subject_filter:
                        continue
                    subjects.append({
                        'model': m,
                        'category': name,
                        'subject': subname,
                        'full_path': p2
                    })
            else:
                # Flat structure (e.g. subject)
                if category_filter:
                    continue
                if subject_filter and name != subject_filter:
                    continue
                subjects.append({
                    'model': m,
                    'category': None,
                    'subject': name,
                    'full_path': p1
                })
    return subjects


def get_reference_path(subj_dir, category=None, subject=None, data_dir=None, remove_bg=False):
    if remove_bg:
        for name in ['reference_bg_removed.jpg', 'reference_bg_removed.png', 'ref_bg_removed.jpg', 'ref_bg_removed.png']:
            path = os.path.join(subj_dir, name)
            if os.path.exists(path):
                return path

    for name in ['reference.jpg', 'reference.png', 'ref.jpg', 'ref.png']:
        path = os.path.join(subj_dir, name)
        if os.path.exists(path):
            return path

    if data_dir:
        dirs_to_try = []
        if category:
            dirs_to_try.append(os.path.join(data_dir, category, subject))
        dirs_to_try.append(os.path.join(data_dir, subject))

        for d in dirs_to_try:
            if remove_bg:
                for name in ['reference_bg_removed.jpg', 'reference_bg_removed.png', 'ref_bg_removed.jpg', 'ref_bg_removed.png']:
                    path = os.path.join(d, name)
                    if os.path.exists(path):
                        return path
            for name in ['reference.jpg', 'reference.png', 'ref.jpg', 'ref.png']:
                path = os.path.join(d, name)
                if os.path.exists(path):
                    return path
    return None


def get_generated_images(subj_dir):
    images = []
    for f in os.listdir(subj_dir):
        path = os.path.join(subj_dir, f)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.webp']:
            continue
        fname = f.lower()
        if 'ref' in fname or 'gt' in fname or '_mask' in fname or '_noised' in fname or '_error' in fname:
            continue
        images.append(f)
    images.sort()
    return images


DISTORTION_LIB_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "distortion", "lib")
sys.path.insert(0, DISTORTION_LIB_DIR)
METHOD_NAMES = ["clip", "dino", "qwen3-embedding", "dreambench_pp", "viescore", "keypoint", "vsm", "bbox-crop"]

KST = timezone(timedelta(hours=9))


# ==============================================================================
# 1. Pair pool + stratified manifest
# ==============================================================================

def build_pair_pool(samples_dir, data_dir=None, remove_bg=False):
    """All (ref, gen) pairs in a variant samples dir, grouped for stratification.

    Uses the exact discovery helpers from eval_clip.py so the pool matches the
    production evaluation exactly (same ref lookup, same generated-image filter).
    """
    subjects = discover_subjects(samples_dir)
    pool = []
    for s in subjects:
        subj_dir = s["full_path"]
        ref_path = get_reference_path(
            subj_dir, category=s["category"], subject=s["subject"],
            data_dir=data_dir, remove_bg=remove_bg
        )
        if not ref_path:
            continue
        for img_name in get_generated_images(subj_dir):
            img_base = os.path.splitext(img_name)[0]
            key = f"{s['category']}_{s['subject']}_{img_base}" if s["category"] else f"{s['subject']}_{img_base}"
            pool.append({
                "pair_id": key,
                "ref": ref_path,
                "gen": os.path.join(subj_dir, img_name),
                "stratum": s["category"] or s["model"],
                "subject": s["subject"],
            })
    return pool


def stratified_sample(pool, n_pairs, seed, max_per_subject=1):
    """Proportional allocation across strata, largest-remainder rounding."""
    strata = {}
    for p in pool:
        strata.setdefault(p["stratum"], []).append(p)
    total = len(pool)
    n_pairs = min(n_pairs, total)
    if total == 0:
        return []

    # Largest-remainder allocation
    raw = {k: n_pairs * len(v) / total for k, v in strata.items()}
    base = {k: int(math.floor(v)) for k, v in raw.items()}
    left = n_pairs - sum(base.values())
    order = sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:left]:
        base[k] += 1

    rng = random.Random(seed)
    sample = []
    for k in sorted(base):
        quota = base[k]
        if quota <= 0:
            continue
        by_subj = {}
        for p in strata[k]:
            by_subj.setdefault(p["subject"], []).append(p)
        subjects = sorted(by_subj)
        taken = {}

        # Pass 1: one pair per subject (coverage across products)
        for subj in subjects:
            if quota <= 0:
                break
            p = rng.choice(by_subj[subj])
            sample.append(p)
            taken[subj] = 1
            quota -= 1

        # Pass 2: top up to the stratum's allocation, up to max_per_subject
        eligible = [p for p in strata[k] if taken.get(p["subject"], 0) < max_per_subject]
        while quota > 0 and eligible:
            p = rng.choice(eligible)
            sample.append(p)
            taken[p["subject"]] = taken.get(p["subject"], 0) + 1
            quota -= 1
            eligible = [q for q in eligible if taken.get(q["subject"], 0) < max_per_subject]

        # Pass 3: relax the per-subject cap if the stratum is too small
        if quota > 0:
            rest = list(strata[k])
            rng.shuffle(rest)
            for p in rest[:quota]:
                sample.append(p)
                taken[p["subject"]] = taken.get(p["subject"], 0) + 1
                quota -= 1
    return sample[:n_pairs]


def build_or_load_manifest(args):
    out_path = args.manifest
    if not os.path.isabs(out_path):
        out_path = os.path.join(ROOT, out_path)
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                data = json.load(f)
            if all([
                data.get("meta", {}).get("samples_dir") == os.path.abspath(args.samples_dir),
                data.get("meta", {}).get("n_pairs") == args.n_pairs,
                data.get("meta", {}).get("seed") == args.seed,
                data.get("meta", {}).get("max_per_subject") == args.max_per_subject,
            ]):
                print(f"[Manifest] Reusing existing manifest {out_path} "
                      f"({len(data['pairs'])} pairs, seed={args.seed}) so all methods share the same pairs.")
                return data, out_path
        except Exception as e:
            print(f"[Manifest] Existing manifest unreadable ({e}); rebuilding.")
    pool = build_pair_pool(args.samples_dir, args.data_dir, args.remove_bg)
    sample = stratified_sample(pool, args.n_pairs, args.seed, args.max_per_subject)
    data = {
        "meta": {
            "samples_dir": os.path.abspath(args.samples_dir),
            "data_dir": os.path.abspath(args.data_dir) if args.data_dir else None,
            "n_pairs": args.n_pairs,
            "seed": args.seed,
            "max_per_subject": args.max_per_subject,
            "pool_size": len(pool),
            "created": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        },
        "pairs": sample,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Manifest] Built stratified manifest: {len(sample)} pairs "
          f"(pool={len(pool)}, strata={len(set(p['stratum'] for p in sample))}) -> {out_path}")
    return data, out_path


def count_all_pairs(args):
    """Pool size for the projected-total column."""
    return len(build_pair_pool(args.samples_dir, args.data_dir, args.remove_bg))


# ==============================================================================
# 2. Timing engine
# ==============================================================================

def torch_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def time_runner(runner, pairs, warmup, timing_mode="perpair"):
    """Times load() once; per-pair mode times score() individually; batched mode
    times one contiguous production-style pass over the whole manifest via
    score_many()."""
    res = {"mode": timing_mode, "load_seconds": None, "times": [], "scores": [],
           "pair_ids": [], "errors": [], "total_seconds": None}
    t0 = time.perf_counter()
    try:
        runner.load()
    except Exception as e:
        print(f"[{runner.name}] WARNING: load() raised ({e}); trying score in a fallback state which is "
              "NOT comparable — rerun this method in its required environment.")
        res["errors"].append(f"load: {e}")
    torch_sync()
    res["load_seconds"] = time.perf_counter() - t0
    print(f"[{runner.name}] Model load: {res['load_seconds']:.2f}s")

    prime = getattr(runner, "prime_cache", None)
    if getattr(runner, "cached", False) and prime is not None:
        t0 = time.perf_counter()
        prime(pairs)
        torch_sync()
        dt = time.perf_counter() - t0
        res["load_seconds"] += dt
        print(f"[{runner.name}] Cached-policy warm-start (reference precompute): {dt:.2f}s "
              f"(charged to load time, excluded from per-pair latency)")

    if timing_mode == "perpair":
        for p in pairs[:max(0, min(warmup, len(pairs)))]:
            try:
                runner.score(p)
            except Exception as e:
                print(f"[{runner.name}] warm-up error on {p['pair_id']}: {e}")
                res["errors"].append(f"warmup {p['pair_id']}: {e}")

        for p in pairs:
            torch_sync()
            t0 = time.perf_counter()
            score = None
            try:
                score = runner.score(p)
            except Exception as e:
                print(f"[{runner.name}] ERROR scoring {p['pair_id']}: {e}")
                res["errors"].append(f"score {p['pair_id']}: {e}")
                continue
            torch_sync()
            res["times"].append(time.perf_counter() - t0)
            res["scores"].append(score)
            res["pair_ids"].append(p["pair_id"])
            print(f"[{runner.name}] {p['pair_id']}: {res['times'][-1] * 1000:.1f} ms  score={score}")
    else:
        warm_n = max(1, min(warmup, len(pairs)))
        try:
            runner.score_many(pairs[:warm_n])
        except Exception as e:
            print(f"[{runner.name}] warm-up error on first batch: {e}")
            res["errors"].append(f"warmup batch: {e}")
        torch_sync()
        t0 = time.perf_counter()
        try:
            outs = runner.score_many(pairs)
        except Exception as e:
            print(f"[{runner.name}] ERROR in batched pass: {e}")
            res["errors"].append(f"batched pass: {e}")
            return res
        torch_sync()
        res["total_seconds"] = time.perf_counter() - t0
        res["scores"] = list(outs)
        res["pair_ids"] = [p["pair_id"] for p in pairs]
        print(f"[{runner.name}] Total evaluation time for {len(pairs)} pairs: {res['total_seconds']:.2f}s "
              f"({res['total_seconds'] / max(1, len(pairs)) * 1000:.1f} ms / pair)")
    return res


# ==============================================================================
# 3. Runners (each reuses the production implementation's model + entry point)
# ==============================================================================

class BaseRunner:
    name = "base"
    description = ""

    def load(self):
        raise NotImplementedError

    def score(self, pair):
        raise NotImplementedError

    def score_many(self, pairs, batch_size=None):
        """Total-run evaluation over the full manifest. Default: sequential
        production loop. VLM-based runners override this with the production
        batched inference flow."""
        return [self.score(p) for p in pairs]


# ------------------------------- CLIP ----------------------------------------

class CLIPRunner(BaseRunner):
    name = "clip"
    description = "CLIP-ViT-B/32 image-image cosine similarity (eval_clip.py)"

    def __init__(self, model_id="openai/clip-vit-base-patch32", cached=False):
        self.model_id = model_id
        self.cached = cached           # cached policy: memoize reference features
        self._ref_feat = {}
        self.model = None
        self.processor = None

    def load(self):
        import torch
        from transformers import CLIPProcessor, CLIPModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(self.model_id).to(device)
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model.eval()
        self.device = device

    def _embed(self, path):
        import torch
        from PIL import Image
        img = Image.open(path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            f = self.model.get_image_features(**inputs)
        import torch.nn.functional as F
        return F.normalize(f, p=2, dim=-1)

    def prime_cache(self, pairs):
        for path in sorted(set(p["ref"] for p in pairs)):
            self._ref_feat[path] = self._embed(path)

    def score(self, pair):
        import torch
        import torch.nn.functional as F
        ref_feat = self._ref_feat.get(pair["ref"]) if self.cached else None
        if ref_feat is None:
            ref_feat = self._embed(pair["ref"])
        gen_feat = self._embed(pair["gen"])
        return F.cosine_similarity(ref_feat, gen_feat).item()


# ------------------------------- DINO ----------------------------------------

class DINORunner(BaseRunner):
    name = "dino"
    description = "DINOv2-base CLS-token cosine similarity (eval_dino.py)"

    def __init__(self, model_id="facebook/dinov2-base", cached=False):
        self.model_id = model_id
        self.cached = cached           # cached policy: memoize reference features
        self._ref_feat = {}
        self.model = None
        self.processor = None

    def load(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(self.model_id).to(device)
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model.eval()
        self.device = device

    def _embed(self, path):
        import torch
        from PIL import Image
        img = Image.open(path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        import torch.nn.functional as F
        with torch.no_grad():
            out = self.model(**inputs)
        return F.normalize(out.last_hidden_state[:, 0, :], p=2, dim=-1)

    def prime_cache(self, pairs):
        for path in sorted(set(p["ref"] for p in pairs)):
            self._ref_feat[path] = self._embed(path)

    def score(self, pair):
        import torch
        import torch.nn.functional as F
        ref_feat = self._ref_feat.get(pair["ref"]) if self.cached else None
        if ref_feat is None:
            ref_feat = self._embed(pair["ref"])
        gen_feat = self._embed(pair["gen"])
        return F.cosine_similarity(ref_feat, gen_feat).item()


# --------------------------- Qwen3-VL Embedding ------------------------------

class QwenEmbeddingRunner(BaseRunner):
    name = "qwen3-embedding"
    description = "Qwen3-VL-Embedding-8B cosine similarity (eval_qwen_embedding.py)"

    def __init__(self, model_id="Qwen/Qwen3-VL-Embedding-8B", instruction="", dtype="bfloat16", cached=False):
        import eval_qwen_embedding as _q
        self._q = _q
        self.model_id = model_id
        self.cached = cached
        self._ref_emb = {}
        default_max = getattr(_q, "DEFAULT_MAX_PIXELS", 262144)
        default_min = getattr(_q, "DEFAULT_MIN_PIXELS", 1024)
        self.model = None
        self.instruction = instruction
        self.dtype = dtype
        self.max_pixels = default_max
        self.min_pixels = default_min

    def load(self):
        import torch
        _q = self._q
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        self.embedder = _q.Qwen3VLEmbedder(
            model_name_or_path=self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            default_instruction=self.instruction,
            dtype=dtype_map[self.dtype] if device == "cuda" else torch.float32,
        )
        self.device = device

    def prime_cache(self, pairs):
        paths = sorted(set(p["ref"] for p in pairs))
        emb, valid = self._q.encode_images(self.embedder, paths, self.instruction, batch_size=4)
        if emb is not None:
            for row, orig in zip(emb, valid):
                self._ref_emb[paths[orig]] = row

    def score_many(self, pairs, batch_size=None):
        """Production-style chunked encoding over the whole manifest."""
        bs = batch_size or 8
        flat_paths, pair_slices = [], []
        for p in pairs:
            pair_slices.append((len(flat_paths), len(flat_paths) + 2))
            flat_paths.extend([p["ref"], p["gen"]])
        embeddings, valid_indices = self._q.encode_images(self.embedder, flat_paths, self.instruction, batch_size=bs)
        if embeddings is None:
            return [None] * len(pairs)
        row_of = {orig: row for row, orig in enumerate(valid_indices)}
        import torch
        import torch.nn.functional as F
        outs = []
        for s, e in pair_slices:
            if s in row_of and s + 1 in row_of:
                a, b = embeddings[row_of[s]], embeddings[row_of[s + 1]]
                outs.append(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
            else:
                outs.append(None)
        return outs

    def score(self, pair):
        import torch
        import torch.nn.functional as F
        ref_row = self._ref_emb.get(pair["ref"]) if self.cached else None
        if ref_row is not None:
            paths = [pair["gen"]]
        else:
            paths = [pair["ref"], pair["gen"]]

        emb, valid = self._q.encode_images(self.embedder, paths, self.instruction, batch_size=len(paths))
        if emb is None:
            return None
        if ref_row is not None:
            if not valid:
                return None
            a, b = ref_row, emb[valid[0]]
        else:
            row_of = {orig: row for row, orig in enumerate(valid)}
            if 0 not in row_of or 1 not in row_of:
                return None
            a, b = emb[row_of[0]], emb[row_of[1]]
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


# ---------------------- VLM scorers (VIEScore / DreamBench++) ----------------

class VLMScoreRunner(BaseRunner):
    """Shared VLM scorer for VIEScore and DreamBench++, matching
    eval_viescore_efficient.py / eval_dreambench_plus_efficient.py exactly:
    same prompts, same message construction, same generation backend and
    parameters, batch size 1 per pair."""

    name = "vlm-score"
    description = "VLM scoring (eval_viescore_efficient.py / eval_dreambench_plus_efficient.py)"

    def __init__(self, name, model_name, prompt_files, role, prompts_dir,
                 backend="auto", gpu_memory_utilization=0.85, max_new_tokens=256,
                 batch_size=8):
        self.name = name
        self.role = role
        self.model_name = model_name
        self.prompts_dir = prompts_dir
        self.prompt_files = prompt_files  # list of (attr_name, file_name)
        self.backend = backend
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.hf_model = None
        self.vllm_engine = None
        self.use_vllm = False
        self.processor = None

    def load(self):
        from transformers import AutoProcessor
        import eval_viescore_efficient as _v  # sets env vars; provides helpers
        self._v = _v
        self.prompts = []
        self.user_prompt = ""
        self.gpt_prompt = ""
        if self.role == "viescore":
            with open(os.path.join(self.prompts_dir, "VIEScore_resemblance.txt")) as f:
                self.user_prompt = f.read().strip()
            self.gpt_prompt = (
                "Yes, I understand the task. I will evaluate the resemblance between the token subject "
                "in the first image and the subject in the second generated image based on the provided rules. "
                "I will output my response in the requested JSON format containing the 'score' list (ranging from 0 to 10) "
                "and a concise reasoning. Please provide the images."
            )
        else:  # dreambench_pp
            with open(os.path.join(self.prompts_dir, "user_prompt_subject_full.txt")) as f:
                self.user_prompt = f.read().strip()
            with open(os.path.join(self.prompts_dir, "gpt_prompt_subject_full.txt")) as f:
                self.gpt_prompt = f.read().strip()

        self.processor = AutoProcessor.from_pretrained(self.model_name)
        if (self.backend == "vllm" or self.backend == "auto") and self._v.HAS_VLLM:
            try:
                from vllm import LLM
                self.vllm_engine = LLM(
                    model=self.model_name,
                    trust_remote_code=True,
                    max_model_len=8192,
                    limit_mm_per_prompt={"image": 2},
                    gpu_memory_utilization=self.gpu_memory_utilization,
                )
                self.use_vllm = True
                print(f"[{self.name}] vLLM engine ready.")
                return
            except Exception as e:
                print(f"[{self.name}] vLLM failed ({e}); falling back to HF.")
        # HF fallback identical to production (bf16, cuda:0)
        import torch
        if "Qwen3" in self.model_name and self._v.Qwen3VLForConditionalGeneration is not None:
            self.hf_model = self._v.Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_name, torch_dtype=torch.bfloat16,
                device_map="cuda:0"
            )
        else:
            from transformers import AutoModelForCausalLM
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=torch.bfloat16,
                device_map="cuda:0", trust_remote_code=True
            )
        print(f"[{self.name}] HF backend ready.")

    def _generate(self, msgs):
        batch = [{"messages": msgs, "retry_count": 0}]
        if self.use_vllm:
            results = self._v.batch_generate_vllm(batch, self.vllm_engine, self.processor, self.max_new_tokens)
        else:
            results = self._v.batch_generate_hf(batch, self.hf_model, self.processor, self.max_new_tokens)
        return results[0]

    def _parse(self, text):
        if self.role == "viescore":
            return self._v.parse_viescore(text)
        from eval_dreambench_plus_efficient import parse_dreambench_plus
        return parse_dreambench_plus(text)

    def score_many(self, pairs, batch_size=None):
        """Production flow: build all pair messages, then generate in
        production-size chunks (default batch_size=8, one vLLM call per chunk)."""
        bs = batch_size or self.batch_size
        queue = []
        for p in pairs:
            imgs = [
                self._v.local_load_image(p["ref"], size=512),
                self._v.local_load_image(p["gen"], size=512),
            ]
            queue.append({"messages": self._v.build_messages(self.user_prompt, self.gpt_prompt, imgs[0], imgs[1])})
        outs = []
        for s in range(0, len(queue), bs):
            batch = queue[s:s + bs]
            if self.use_vllm:
                texts = self._v.batch_generate_vllm(batch, self.vllm_engine, self.processor, self.max_new_tokens)
            else:
                texts = self._v.batch_generate_hf(batch, self.hf_model, self.processor, self.max_new_tokens)
            outs.extend(self._parse(t) for t in texts)
        return outs

    def score(self, pair):
        imgs = [
            self._v.local_load_image(pair["ref"], size=512),
            self._v.local_load_image(pair["gen"], size=512),
        ]
        msgs = self._v.build_messages(self.user_prompt, self.gpt_prompt, imgs[0], imgs[1])
        content = self._generate(msgs)
        if self.role == "viescore":
            return self._v.parse_viescore(content)
        from eval_dreambench_plus_efficient import parse_dreambench_plus
        return parse_dreambench_plus(content)


# ------------------------------ Keypoint -------------------------------------

class KeyPointRunner(BaseRunner):
    name = "keypoint"
    description = "OmniGlue keypoint matching, N(M(ref, gen)) (eval_AKI.py)"

    def __init__(self, og_export=None, sp_export=None, dino_export=None, match_threshold=0.02):
        p = Path(ROOT) / "models"
        self.og_export = og_export or str(p / "og_export")
        self.sp_export = sp_export or str(p / "sp_v6")
        self.dino_export = dino_export or str(p / "dinov2_vitb14_pretrain.pth")
        self.match_threshold = match_threshold
        self.matcher = None

    def load(self):
        import sys
        aki_dir = os.path.join(SCRIPT_DIR)
        if aki_dir not in sys.path:
            sys.path.insert(0, aki_dir)
        from eval_AKI import OmniGlueMatcher
        self.matcher = OmniGlueMatcher(
            og_export=self.og_export,
            sp_export=self.sp_export,
            dino_export=self.dino_export,
            match_threshold=self.match_threshold,
        )
        if self.matcher.matcher is None:
            raise RuntimeError("OmniGlue weights not found; install omniglue and provide --og_export/--sp_export/--dino_export.")

    def score(self, pair):
        return self.matcher.count_matches(pair["ref"], pair["gen"])


# --------------------------------- VSM ----------------------------------------

class VSMRunner(BaseRunner):
    name = "vsm"
    description = "Mind-the-Glitch VSM (eval_vsm.py); masks built fresh (no cache)"

    def __init__(self, mtg_repo, data_dir=None, headline_threshold="0.5", cached=False, mask_cache_dir=None):
        self.mtg_repo = mtg_repo or os.path.join(ROOT, "mind-the-glitch")
        self.data_dir = data_dir
        self.headline = f"vsm_{headline_threshold}"
        self.cached = cached            # cached policy: persist object masks across pairs
        self.mask_cache_dir = mask_cache_dir

    def load(self):
        sys.path.insert(0, self.mtg_repo)
        import torch
        from omegaconf import OmegaConf
        from torchvision import transforms
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        import mtg.models as mtg_models
        from mtg.utils.aux_models_manager import ModelManager
        from configs.config import load_dataset_generation_config

        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = DEVICE
        dataset_cfg = load_dataset_generation_config("automated")
        mtg_ckpt = hf_hub_download(repo_id="abdo-eldesokey/mind-the-glitch", filename="mtg_weights.safetensors")
        mtg_cfg_file = hf_hub_download(repo_id="abdo-eldesokey/mind-the-glitch", filename="experiment_cfg.yaml")
        training_cfg = OmegaConf.load(mtg_cfg_file)
        DTYPE = getattr(torch, training_cfg.dtype, torch.float32)
        MODEL_NAME = training_cfg.model.name
        print(f"[vsm] Loading aux models (CleanDIFT + GroundingDINO + SAM)...")
        manager = ModelManager(DEVICE, dataset_cfg, load_cleandift=True, load_groundingsam=True)
        model = getattr(mtg_models, MODEL_NAME)(manager.cleandift_model, training_cfg, DEVICE, DTYPE)
        if mtg_ckpt.endswith(".safetensors"):
            model.load_state_dict(load_file(mtg_ckpt))
        else:
            model.load_state_dict(torch.load(mtg_ckpt, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        self.model = model
        self.gd_model = manager.groundingdino_model
        self.sam_predictor = manager.sam_predictor
        self.transform = transforms.Compose([transforms.Resize(dataset_cfg.img_size), transforms.ToTensor()])
        self.category_meta = {}
        if self.data_dir:
            from eval_vsm import load_category_metadata
            self.category_meta = load_category_metadata(self.data_dir)

    def score(self, pair):
        import torch
        from PIL import Image
        from eval_vsm import build_mask
        from mask_dino_adaptive import get_common_object_name
        desc = self.category_meta.get((pair["stratum"], pair["subject"])) or "product"
        desc = get_common_object_name(desc) if desc else desc
        if self.cached and self.mask_cache_dir:
            ref_cache = os.path.join(self.mask_cache_dir, "reference", pair["stratum"], pair["subject"] + ".png")
            gen_cache = os.path.join(self.mask_cache_dir, "generated", pair["stratum"], pair["subject"], pair["pair_id"] + ".png")
            for c in (ref_cache, gen_cache):
                os.makedirs(os.path.dirname(c), exist_ok=True)
        else:
            ref_cache = gen_cache = None
        ref_mask = build_mask(pair["ref"], desc, self.gd_model, self.sam_predictor, self._device, ref_cache)
        gen_mask = build_mask(pair["gen"], desc, self.gd_model, self.sam_predictor, self._device, gen_cache)
        img1 = Image.open(pair["gen"]).convert("RGB")
        img2 = Image.open(pair["ref"]).convert("RGB")
        with torch.no_grad():
            out = self.model.inference(
                img1, img2,
                img1_obj_mask_p=gen_mask,
                img2_obj_mask_p=ref_mask,
                transform=self.transform,
            )
        val = float(out["metrics"][self.headline][0])
        return None if math.isnan(val) else val


# ------------------------------ bbox-crop ------------------------------------

class BboxCropRunner(BaseRunner):
    name = "bbox-crop"
    description = ("bbox detection + rubric crop + Ours VLM judge per pair, "
                   "cold cache (evaluate_bbox-crop_efficient.py)")

    def __init__(self, model_name, rubrics=None, rubrics_dir=None, prompts_dir=None,
                 backend="auto", gpu_memory_utilization=0.85, bbox_margin=0.15,
                 min_crop_size=224, crop_upscale_factor=1.0, cached=False, cache_file=None,
                 detection_batch_size=128, crop_batch_size=128):
        self.model_name = model_name
        self.cached = cached            # cached policy: persistent detector cache across pairs
        self.cache_file = cache_file    # JSON cache path (cached policy only)
        self.detection_batch_size = detection_batch_size
        self.crop_batch_size = crop_batch_size
        self.rubrics = rubrics or [{"title": "main object", "description": "primary subject"}]
        self.rubrics_dir = rubrics_dir
        self.prompts_dir = prompts_dir
        self.backend = backend
        self.gpu_memory_utilization = gpu_memory_utilization
        self.bbox_margin = bbox_margin
        self.min_crop_size = min_crop_size
        self.crop_upscale_factor = crop_upscale_factor

    def load(self):
        import importlib.util
        bb_path = os.path.join(SCRIPT_DIR, "evaluate_bbox-crop_efficient.py")
        spec = importlib.util.spec_from_file_location("evaluate_bbox_crop_efficient", bb_path)
        bb = importlib.util.module_from_spec(spec)
        sys.modules["evaluate_bbox_crop_efficient"] = bb
        spec.loader.exec_module(bb)
        self._bb = bb
        self.rubrics_map = {}
        if self.rubrics_dir:
            self.rubrics_map = bb.load_all_rubrics(self.rubrics_dir)
        detector = bb.VLMDetector(
            model_name=self.model_name,
            cache_file=(self.cache_file if self.cached else None),  # fresh cache: no free rides when cold
            backend=self.backend,
            gpu_memory_utilization=self.gpu_memory_utilization,
        )
        detector._init_engine()
        self.detector = detector
        judge_prompt = str(Path(self.prompts_dir) / "user_prompt_evaluate_with_crops.txt")
        judge = bb.OursVLMEvaluator(
            model_name=self.model_name,
            prompt_path=judge_prompt,
            detector_engine=detector,
            reverse_image_order=False,
        )
        self.judge = judge

    def score_many(self, pairs, batch_size=None):
        """Production flow (run_bbox_crop_evaluation) at manual scale:
        stage 1 batched VLM detection over unique images, stage 2 rubric crop
        registry, stage 3 chunked crop evaluation by the Ours judge; per-pair
        score = sum of rubric scores / n_rubrics."""
        from PIL import Image
        bb = self._bb
        det_bs = batch_size or self.detection_batch_size
        crop_bs = self.crop_batch_size

        if not self.cached:
            self.detector.cache.clear()

        # stage 1: unique detection tasks
        tasks, seen, pair_rubrics = [], {}, []
        for p in pairs:
            cat, asin = p["stratum"], p["subject"]
            rubrics = (self.rubrics_map.get(f"{cat}/{asin}") or self.rubrics_map.get(asin) or self.rubrics)
            pair_rubrics.append((cat, asin, rubrics))
            for path in (p["ref"], p["gen"]):
                if path not in seen:
                    seen[path] = True
                    tasks.append({"image_path": path, "rubrics": rubrics, "vis_prefix": f"{cat}_{asin}"})
        det_results = self.detector.batch_detect_bboxes(
            tasks, batch_size=det_bs, visualize_dir=None, vllm_chunk_size=1024
        )

        # stage 2: rubric crop registry
        registry = []
        for p, (cat, asin, rubrics) in zip(pairs, pair_rubrics):
            rubric_titles = [r["title"] for r in rubrics if "title" in r]
            ref_boxes = det_results.get(self.detector.get_cache_key(p["ref"], rubric_titles), [])
            sdg_boxes = det_results.get(self.detector.get_cache_key(p["gen"], rubric_titles), [])
            for rubric_item in rubrics:
                r_title = rubric_item.get("title", "").strip().lower()
                matched_ref = next((b for b in ref_boxes if b.get("label", "").strip().lower() == r_title
                                    or r_title in b.get("description", "").lower()), None)
                matched_sdg = next((b for b in sdg_boxes if b.get("label", "").strip().lower() == r_title
                                    or r_title in b.get("description", "").lower()), None)
                registry.append({
                    "pair": p, "rubric": rubric_item["title"],
                    "ref_box": matched_ref.get("bbox") if matched_ref else None,
                    "sdg_box": matched_sdg.get("bbox") if matched_sdg else None,
                    "missing": matched_sdg is None, "score": 0.0,
                })

        # stage 3: chunked crop evaluation
        valid = [it for it in registry if not it["missing"]]
        for s in range(0, len(valid), crop_bs):
            chunk = valid[s:s + crop_bs]
            ref_crops, sdg_crops, labels = [], [], []
            for it in chunk:
                ref_img = Image.open(it["pair"]["ref"]).convert("RGB")
                sdg_img = Image.open(it["pair"]["gen"]).convert("RGB")
                ref_bbox = it["ref_box"] if it["ref_box"] is not None else [0, 0, ref_img.height, ref_img.width]
                ref_crops.append(bb.extract_context_crop(
                    ref_img, ref_bbox, margin_ratio=self.bbox_margin,
                    min_size=self.min_crop_size, upscale_factor=self.crop_upscale_factor))
                sdg_crops.append(bb.extract_context_crop(
                    sdg_img, it["sdg_box"], margin_ratio=self.bbox_margin,
                    min_size=self.min_crop_size, upscale_factor=self.crop_upscale_factor))
                labels.append(it["rubric"])
            scores, _details = self.judge.compute_similarity_batch(ref_crops, sdg_crops, labels)
            for it, sc in zip(chunk, scores):
                it["score"] = float(sc if sc is not None else 0.0)

        # production aggregation: sum / n_rubrics per pair
        pair_index = {id(p): i for i, p in enumerate(pairs)}
        pair_agg = [0.0] * len(pairs)
        pair_counts = [0] * len(pairs)
        for it in registry:
            i = pair_index[id(it["pair"])]
            pair_agg[i] += it["score"]
            pair_counts[i] += 1
        return [a / max(1, c) for a, c in zip(pair_agg, pair_counts)]

    def score(self, pair):
        from PIL import Image
        bb = self._bb
        cat, asin = pair["stratum"], pair["subject"]
        rubrics = (
            self.rubrics_map.get(f"{cat}/{asin}")
            or self.rubrics_map.get(asin)
            or self.rubrics
        )
        if not self.cached:
            self.detector.cache.clear()  # cold-cache policy: pay full detection cost per pair
        rubric_titles = [r["title"] for r in rubrics if "title" in r]
        tasks = [
            {"image_path": pair["ref"], "rubrics": rubrics, "vis_prefix": f"{cat}_{asin}"},
            {"image_path": pair["gen"], "rubrics": rubrics, "vis_prefix": f"{cat}_{asin}"},
        ]
        det_results = self.detector.batch_detect_bboxes(tasks, batch_size=2, visualize_dir=None, vllm_chunk_size=4)
        ref_key = self.detector.get_cache_key(pair["ref"], rubric_titles)
        sdg_key = self.detector.get_cache_key(pair["gen"], rubric_titles)
        ref_boxes = det_results.get(ref_key, [])
        sdg_boxes = det_results.get(sdg_key, [])
        for rubric_item in rubrics:
            r_title = rubric_item.get("title", "").strip().lower()
            matched_ref = next((b for b in ref_boxes if b.get("label", "").strip().lower() == r_title
                                or r_title in b.get("description", "").lower()), None)
            matched_sdg = next((b for b in sdg_boxes if b.get("label", "").strip().lower() == r_title
                                or r_title in b.get("description", "").lower()), None)
            if matched_sdg is None:
                return 0.0  # production semantics: missing -> Very Poor (score 0)
            ref_img = Image.open(pair["ref"]).convert("RGB")
            sdg_img = Image.open(pair["gen"]).convert("RGB")
            ref_bbox = matched_ref.get("bbox") if matched_ref else [0, 0, ref_img.height, ref_img.width]
            ref_crop = bb.extract_context_crop(
                ref_img, ref_bbox, margin_ratio=self.bbox_margin,
                min_size=self.min_crop_size, upscale_factor=self.crop_upscale_factor
            )
            sdg_crop = bb.extract_context_crop(
                sdg_img, matched_sdg.get("bbox"), margin_ratio=self.bbox_margin,
                min_size=self.min_crop_size, upscale_factor=self.crop_upscale_factor
            )
            scores, _details = self.judge.compute_similarity_batch(
                [ref_crop], [sdg_crop], [rubric_item["title"]]
            )
            return float(scores[0] if scores else 0.0)
        return 0.0


# ==============================================================================
# 4. Runner assembly
# ==============================================================================

def make_runner_factories(args):
    """Build one zero-arg factory per method. Construction is deferred to main()
    so an unavailable module (e.g., missing transformers.qwen3_vl inside the
    CLIP-DINO venv) only fails its own method, not the whole run."""
    cached = args.cache_policy == "cached"
    cache_dir = os.path.join(args.out_dir, f"cache_{args.cache_policy}")
    os.makedirs(cache_dir, exist_ok=True)
    return {
        "clip": lambda: CLIPRunner(cached=cached),
        "dino": lambda: DINORunner(cached=cached),
        "qwen3-embedding": lambda: QwenEmbeddingRunner(model_id=args.embed_model, cached=cached),
        "keypoint": lambda: KeyPointRunner(args.og_export, args.sp_export, args.dino_export),
        "vsm": lambda: VSMRunner(args.mtg_repo, args.data_dir, args.vsm_headline,
                                 cached=cached, mask_cache_dir=os.path.join(cache_dir, "mtg_masks")),
        "viescore": lambda: VLMScoreRunner(
            name="viescore", role="viescore", model_name=args.vlm_model,
            prompt_files=None, prompts_dir=args.prompts_dir,
            backend=args.backend, gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.vlm_batch_size,
        ),
        "dreambench_pp": lambda: VLMScoreRunner(
            name="dreambench_pp", role="dreambench_pp", model_name=args.vlm_model,
            prompt_files=None, prompts_dir=args.prompts_dir,
            backend=args.backend, gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.vlm_batch_size,
        ),
        "bbox-crop": lambda: BboxCropRunner(
            model_name=args.vlm_model, rubrics_dir=args.rubrics_dir,
            prompts_dir=args.prompts_dir, backend=args.backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            cached=cached, cache_file=os.path.join(cache_dir, "bbox_detection_cache.json"),
            detection_batch_size=args.det_batch_size, crop_batch_size=args.det_batch_size,
        ),
    }


# ==============================================================================
# 5. Summary / outputs
# ==============================================================================

def summarize(all_results, project_n, cache_policy="cold", timing_mode="perpair"):
    rows = []
    for r in all_results:
        res = r["res"]
        if timing_mode == "batched" and res["total_seconds"] is not None:
            n_timed = len(res["scores"])
            total = res["total_seconds"]
            mean = total / max(1, n_timed)
            rows.append({
                "policy": cache_policy,
                "mode": timing_mode,
                "method": r["runner"].name,
                "load_s": round(res["load_seconds"], 2) if res["load_seconds"] else 0.0,
                "total_s": round(total, 2),
                "n_timed": n_timed,
                "mean_ms": round(mean * 1000, 2),
                "median_ms": "", "std_ms": "", "p95_ms": "", "ci95_ms": "",
                "errors": len(res["errors"]),
                "projected_total_h": round((res["load_seconds"] + mean * project_n) / 3600, 3),
            })
            continue
        times = res["times"]
        if times:
            mean = statistics.mean(times)
            medn = statistics.median(times)
            std = statistics.stdev(times) if len(times) > 1 else 0.0
            ci = 1.96 * std / math.sqrt(len(times))
            p95 = sorted(times)[math.ceil(0.95 * (len(times) - 1))]
            proj = (r["res"]["load_seconds"] + mean * project_n) / 3600
        else:
            mean = medn = std = ci = p95 = proj = float("nan")
        rows.append({
            "policy": cache_policy,
            "mode": timing_mode,
            "method": r["runner"].name,
            "load_s": round(r["res"]["load_seconds"], 2) if r["res"]["load_seconds"] else 0.0,
            "total_s": round(sum(times), 2) if times else "",
            "n_timed": len(times),
            "mean_ms": round(mean * 1000, 2),
            "median_ms": round(medn * 1000, 2),
            "std_ms": round(std * 1000, 2),
            "p95_ms": round(p95 * 1000, 2),
            "ci95_ms": round(ci * 1000, 2),
            "errors": len(r["res"]["errors"]),
            "projected_total_h": round(proj, 3),
        })
    return rows


def fmt_seconds(s):
    return f"{s:.2f}"


def write_summary_csv(rows, path):
    keys = ["policy", "mode", "method", "load_s", "total_s", "n_timed", "mean_ms", "median_ms",
            "std_ms", "p95_ms", "ci95_ms", "errors", "projected_total_h"]
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")


def write_summary_md(rows, path, meta, cache_policy="cold", timing_mode="perpair"):
    with open(path, "w") as f:
        f.write("# Per-pair runtime comparison\n\n")
        f.write(f"- Cache policy: **{cache_policy}** | timing mode: **{timing_mode}**\n")
        if timing_mode == "batched":
            f.write("- Batched mode: production-style batching (VIEScore/DreamBench++ chunk=8; "
                    "bbox-crop detection/judge batch=128). `total_s` = wall time to evaluate all "
                    "listed pairs in one production run (model load excluded).\n")
        f.write(f"- Pairs: {meta['n_pairs']} | pool: {meta['pool_size']} | seed: {meta['seed']} "
                f"| max/gen-per-subject: {meta['max_per_subject']} | built {meta['created']}\n")
        f.write("- Per-pair = full scoring of one (ref, gen) pair from scratch: image I/O + preprocessing + scoring, no cross-pair caching. "
                "One-time model load is reported separately (load_s) and excluded from per-pair latency.\n\n")
        f.write("| policy | mode | method | load (s) | total (s) | n | mean (ms) | median (ms) | std | p95 | 95% CI | errors | projected total (h) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['policy']} | {r['mode']} | {r['method']} | {r['load_s']} | {r['total_s']} | {r['n_timed']} | {r['mean_ms']} | {r['median_ms']} | "
                    f"{r['std_ms']} | {r['p95_ms']} | {r['ci95_ms']} | {r['errors']} | {r['projected_total_h']} |\n")


def plot_runtime(rows, out_pdf, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib unavailable; skipping figure.")
        return
    rows = [r for r in rows if r["n_timed"] > 0]
    if not rows:
        return
    rows = sorted(rows, key=lambda r: r["median_ms"] if isinstance(r["median_ms"], (int, float)) else float("inf"))
    rows = [r for r in rows if isinstance(r["median_ms"], (int, float))]
    if not rows:
        print("[Plot] no per-pair medians to plot (batched-only merge?) — skipping figure.")
        return
    names = [r["method"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    bars = ax.barh(names, medians, color="tab:blue", alpha=0.85)
    ax.set_xscale("log")
    for bar, row_item in zip(bars, rows):
        ax.text(bar.get_width() * 1.05, bar.get_y() + bar.get_height() / 2,
                f"{row_item['median_ms']:.2f} ms", va="center", fontsize=7)
    ax.set_xlabel("median per-pair latency (ms, log scale)")
    ax.set_title(f"Per-pair runtime (n={rows[0]['n_timed']} pairs)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.12)
    fig.tight_layout()
    for save in out_pdf, out_png:
        fig.savefig(save)
    plt.close(fig)
    print(f"[Plot] saved {out_png} / {out_pdf}")


# ==============================================================================
# 6. Main
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Per-pair runtime benchmark for the evaluation methods",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--samples_dir", type=str,
                   default=os.path.join(ROOT, "samples", "amzn",
                                        "noised-1.0x_masked-dino-adaptive_height-ratio-1.0_timestep-10"),
                   help="Variant samples dir (models-category-ASIN layout)")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--remove_bg", type=str, default="False", help="Use background-removed reference ('True'/'False')")
    p.add_argument("--n_pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--max_per_subject", type=int, default=1)
    p.add_argument("--methods", type=str, default="all", help="comma list or 'all'")
    p.add_argument("--manifest", type=str,
                   default=os.path.join("logs", "benchmark", "runtime", "pairs_manifest.json"))
    p.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "logs", "benchmark", "runtime"))
    p.add_argument("--timing_mode", choices=["perpair", "batched"], default="perpair",
                   help=("perpair: torch-synchronized latency per pair at batch=1. batched: one "
                         "contiguous production-style pass over the manifest using each method's "
                         "production batching (VLM chunk=8, bbox-crop detection/judge batch=128); "
                         "reports the total evaluation time for all N pairs."))
    p.add_argument("--vlm_batch_size", type=int, default=8, help="Production batch for VIEScore/DreamBench++ chunked generation")
    p.add_argument("--det_batch_size", type=int, default=128, help="Production batch for bbox-crop detection and crop judging")
    p.add_argument("--smoke", type=int, default=None, help="Run with only N pairs, no plot (sanity check)")
    p.add_argument("--no_plot", action="store_true")
    # method-specific knobs (all reflect production defaults)
    p.add_argument("--vlm_model", type=str, default="Qwen/Qwen3-VL-32B-Instruct")
    p.add_argument("--embed_model", type=str, default="Qwen/Qwen3-VL-Embedding-8B")
    p.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--prompts_dir", type=str, default=os.path.join(ROOT, "prompts"))
    p.add_argument("--rubrics_dir", type=str, default=None)
    p.add_argument("--og_export", type=str, default=None)
    p.add_argument("--sp_export", type=str, default=None)
    p.add_argument("--dino_export", type=str, default=None)
    p.add_argument("--mtg_repo", type=str, default=os.path.join(ROOT, "mind-the-glitch"))
    p.add_argument("--vsm_headline", type=str, default="0.5", help="VSM threshold treated as headline metric")
    p.add_argument("--cache_policy", choices=["cold", "cached"], default="cold",
                   help=("cold: no cross-pair caching — every pair pays full pipeline cost "
                         "(default, the fair per-pair number). cached: as-deployed — reference "
                         "embeddings memoized, VSM masks and bbox detections cached across pairs."))
    p.add_argument("--project_n", type=int, default=None, help="Pair count for projected-total column; default=count raw pool")
    p.add_argument("--manifest_only", action="store_true", help="Build/print the pair manifest and exit (sanity check, no models)")
    return p.parse_args()


def main():
    args = parse_args()
    args.samples_dir = os.path.abspath(args.samples_dir)
    args.remove_bg = str(args.remove_bg).lower() == "true"
    manifest_data, manifest_path = build_or_load_manifest(args)
    if args.manifest_only:
        for p in manifest_data["pairs"][:10]:
            print(f"  {p['pair_id']}: {p['gen']}  (stratum={p['stratum']})")
        print(f"... total {len(manifest_data['pairs'])} pair(s) in manifest at {manifest_path}")
        return
    pairs = manifest_data["pairs"]
    if args.smoke:
        pairs = pairs[:args.smoke]
        args.no_plot = True
        print(f"[Smoke] Reduced to {len(pairs)} pairs.")
    if not pairs:
        raise SystemExit("No pairs found in samples_dir.")

    project_n = args.project_n or manifest_data["meta"]["pool_size"]

    all_results = []
    factories = make_runner_factories(args)
    selected_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    if selected_names == ["all"]:
        selected_names = list(METHOD_NAMES)
    for nm in selected_names:
        if nm not in factories:
            print(f"!!! Unknown method {nm!r}; choose from {list(factories)} or 'all'. Skipping.")
            continue
        try:
            runner = factories[nm]()
        except Exception as e:
            print(f"!!! [{nm}] runner construction failed in this environment: {e}")
            from types import SimpleNamespace
            all_results.append({
                "runner": SimpleNamespace(name=nm, description=""),
                "res": {"mode": args.timing_mode, "load_seconds": None, "times": [],
                        "scores": [], "pair_ids": [], "errors": [f"construct: {e}"],
                        "total_seconds": None},
            })
            continue
        print(f"\n{'=' * 70}\n=== Benchmarking {runner.name}: {runner.description}\n{'=' * 70}")
        res = time_runner(runner, pairs, args.warmup, timing_mode=args.timing_mode)
        all_results.append({"runner": runner, "res": res})
        try:
            import torch, gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    with open(out_dir / f"runtime_results_{stamp}.json", "w") as f:
        json.dump({
            "meta": {**manifest_data["meta"], "cache_policy": args.cache_policy},
            "pairs": [p["pair_id"] for p in pairs],
            "results": {r["runner"].name: r["res"] for r in all_results},
        }, f, indent=2)

    rows = summarize(all_results, project_n, args.cache_policy, args.timing_mode)
    write_summary_csv(rows, out_dir / "summary.csv")
    write_summary_md(rows, out_dir / "summary.md", manifest_data["meta"], args.cache_policy, args.timing_mode)
    if not args.no_plot:
        plot_runtime(rows, str(out_dir / "fig_runtime.pdf"), str(out_dir / "fig_runtime.png"))

    print("\n=== Summary ===")
    for r in rows:
        print(f"{r['method']:<18} load={r['load_s']}s  n={r['n_timed']:<3} mean={r['mean_ms']}ms  "
              f"median={r['median_ms']}ms  p95={r['p95_ms']}ms  CI±{r['ci95_ms']}ms  "
              f"projected({project_n} pairs)={r['projected_total_h']}h")


if __name__ == "__main__":
    main()
