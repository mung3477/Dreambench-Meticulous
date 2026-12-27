#!/usr/bin/env python3
"""
Efficient Grid-Crop Multi-Metric Evaluation Pipeline (Ablation Study)
=====================================================================

Ablation: 'the number of evaluation targets' vs 'the quality of evaluation targets'.

The BBox pipeline (evaluate_bbox-crop_efficient.py) detects N rubric-specified
object bounding boxes with a VLM and scores each matched (reference, sdg) crop
pair. This pipeline keeps the exact same measurement budget but swaps the
*quality* of the crop targets: instead of VLM-selected attribute crops, both the
reference image and each SDG variant are uniformly partitioned into a grid with
N cells (N = number of rubric entries for that ASIN), and each
(reference-cell, sdg-cell) pair is scored with the SAME evaluators:

  - CLIP image similarity
  - DINOv2 CLS-token similarity
  - Qwen3-VL-Reranker-2B pairwise relevance
  - 'ours' VLM judge (Qwen/InternVL/GLM families; deterministic decoding)
  - 'dreambench_plus' / 'viescore' VLM judges, running their NATIVE
    multi-turn protocols (task prompt -> assistant acknowledgement -> user
    turn with both images) on every (reference cell, sdg cell) pair, with
    their original parsers and sampling settings (temp 0.7, top_p 0.8,
    top_k 20; DreamBench++ scalar 0-4, VIEScore JSON 'score' 0-10).

Grid layout policy (see `resolve_grid_shape`):
  1. If N factorizes into (rows, cols), pick the factor pair whose cell aspect
     ratio best matches the image aspect ratio (exact N cells, all used).
  2. If N is prime, use an over-allocated ceil(sqrt(N)) x ceil(N/ceil(sqrt(N)))
     grid and evaluate ALL of its rows*cols cells (since N has no proper
     factor pair, an exact N-cell split is impossible - by design choice).
  3. --grid_rows/--grid_cols override (all rows*cols cells are evaluated).

Efficiency (mirrors evaluate_bbox-crop_efficient.py):
- Model load ONCE: a single OursVLMEvaluator engine (vLLM preferred) serves all
  'ours' judging; CLIP / DINO / Reranker are separate lightweight backbones.
- Memory-safe batching: images are opened only inside each mini-batch slice and
  every grid crop is extracted lazily, matching the lazy flow of the BBox
  pipeline's extract_context_crop() (same min_size / LANCZOS upscaling guards).
- Incremental persistence: ratings + diagnostics are (re-)written atomically
  after every batch, so interrupted runs resume with `--skip_if_done`.
- Deterministic VLM budget: decode cap mirrors the BBox pipeline's 'ours'
  SamplingParams (max_tokens=1024, temperature=0).

Outputs replicate the BBox pipeline's contract under a `grid-crop` tag:
- {rating_dir}/{metric_tag}_grid-crop_results.json  : {sample_key: score}
- {output_dir}/evaluation_results_{metric_tag}.json : per-cell diagnostics
  (rubric_title = "R{row}C{col}[grid]", plus grid_meta).

Core machinery is imported from evaluate_bbox-crop_efficient.py by file path
(it cannot be imported normally because of the dash in its filename).
"""

import os
import sys
import re
import math
import json
import gc
import argparse
import importlib.util
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union

import torch
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 1. Import the shared BBox pipeline (single source of truth for evaluators)
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_CORE_PATH = _THIS_DIR / "evaluate_bbox-crop_efficient.py"
_CORE_MODULE_NAME = "evaluate_bbox_crop_efficient_core"


def _import_bbox_pipeline():
    """Loads the sibling BBox pipeline module despite its dashed file name."""
    if _CORE_MODULE_NAME in sys.modules:
        return sys.modules[_CORE_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_CORE_MODULE_NAME, str(_CORE_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot locate sibling BBox pipeline module at: {_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_CORE_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


bbox_pkg = _import_bbox_pipeline()

# Re-exported shared helpers (kept aligned with the BBox pipeline)
load_all_rubrics = bbox_pkg.load_all_rubrics
get_metric_output_tag = bbox_pkg.get_metric_output_tag
find_image_pairs = bbox_pkg.find_image_pairs

CLIPEvaluator = bbox_pkg.CLIPEvaluator
DINOEvaluator = bbox_pkg.DINOEvaluator
QwenRerankerEvaluator = bbox_pkg.QwenRerankerEvaluator
VisualLikertQwenRerankerEvaluator = bbox_pkg.VisualLikertQwenRerankerEvaluator
VisualLikertVLMEvaluator = bbox_pkg.VisualLikertVLMEvaluator
OursVLMEvaluator = bbox_pkg.OursVLMEvaluator


# ---------------------------------------------------------------------------
# 2. Grid factorization + uniform crop extraction
# ---------------------------------------------------------------------------


def resolve_grid_shape(
    n_targets: int,
    image_width: int,
    image_height: int,
    grid_rows: Optional[int] = None,
    grid_cols: Optional[int] = None,
) -> Tuple[int, int, int]:
    """
    Decide the grid shape (rows, cols) for an evaluation target list of N items.

    Returns (rows, cols, n_cells_to_use), where n_cells_to_use == rows * cols
    (the entire grid is always evaluated).

    Priority:
      1) explicit --grid_rows x --grid_cols override;
      2) composite N -> the factor pair (r, c) minimizing |log(r/c) - log(H/W)|
         so grid cells best match the image aspect ratio (factors enumerated
         over r <= sqrt(N), c = N / r);
      3) prime N (only the trivial 1xN factorization) -> an over-allocated
         ceil(sqrt(N)) x ceil(N / ceil(sqrt(N))) grid; ALL of its cells are
         evaluated so both images are fully partitioned (the evaluation count
         becomes rows*cols >= N).
    """
    n = int(n_targets)
    if n <= 0:
        raise ValueError(f"Target count must be >= 1, got: {n_targets}")

    if grid_rows and grid_cols:
        rows, cols = int(grid_rows), int(grid_cols)
    else:
        # Image aspect = W / H. Cell aspect = (W/cols)/(H/rows) = (rows/cols)*W/H
        # => choose rows/cols so the cell aspect is closest to square.
        log_aspect = math.log(max(1.0e-9, float(image_height) / float(image_width)))
        best = None
        for r in range(1, int(math.isqrt(n)) + 1):
            if n % r != 0:
                continue
            c = n // r
            diff = abs(math.log(r / float(c)) - log_aspect)
            key = (round(diff, 9), -r)   # tie-break: prefer the more square split
            if best is None or key < best[0]:
                best = (key, r, c)

        if best is not None and best[1] > 1:
            # Non-trivial factor pair found -> composite N.
            rows, cols = best[1], best[2]
        else:
            # Prime N (or N == 1): over-allocate the grid and evaluate every cell.
            rows = int(math.ceil(math.sqrt(n))) if n > 1 else 1
            cols = int(math.ceil(n / float(rows))) if n > 1 else 1

    total_cells = rows * cols
    return rows, cols, total_cells


def extract_uniform_grid_cell(
    image: Image.Image,
    row: int,
    col: int,
    grid_rows: int,
    grid_cols: int,
) -> Image.Image:
    """
    Exact uniform grid cell (the grid counterpart of extract_context_crop).

    Both the reference image and every SDG image are split into the same
    `grid_rows x grid_cols` layout; the cell at (row, col) spans
    [x_start, x_end) x [y_start, y_end) with boundary clamping to the image
    edges. Because both images use identical logical grids, cell (r, c)
    represents the same relative image region on both sides - the invariant
    that makes the ablation (same count, different target quality) fair.
    """
    img_w, img_h = image.size
    grid_rows = max(1, int(grid_rows))
    grid_cols = max(1, int(grid_cols))
    row = min(max(0, int(row)), grid_rows - 1)
    col = min(max(0, int(col)), grid_cols - 1)

    x_start = int(math.floor(img_w * col / float(grid_cols)))
    x_end = int(math.floor(img_w * (col + 1) / float(grid_cols)))
    y_start = int(math.floor(img_h * row / float(grid_rows)))
    y_end = int(math.floor(img_h * (row + 1) / float(grid_rows)))

    if x_end <= x_start:
        x_end = min(img_w, x_start + 1)
    if y_end <= y_start:
        y_end = min(img_h, y_start + 1)

    return image.crop((x_start, y_start, x_end, y_end))


def extract_grid_crop(
    image: Image.Image,
    row: int,
    col: int,
    grid_rows: int,
    grid_cols: int,
    min_size: int = 224,
    upscale_factor: float = 1.0,
    max_upscale: float = 12.0,
) -> Image.Image:
    """
    Grid-cell crop with the same Lanczos upscaling safety net as the BBox
    pipeline's extract_context_crop() to prevent ViT patch collapse.
    """
    crop = extract_uniform_grid_cell(image, row, col, grid_rows, grid_cols)

    crop_w, crop_h = crop.size
    target_scale = max(1.0, upscale_factor)
    if min_size > 0:
        min_dim = min(crop_w, crop_h)
        if min_dim < min_size:
            target_scale = max(target_scale, float(min_size) / float(max(1, min_dim)))
    target_scale = min(target_scale, max_upscale)
    if target_scale > 1.01:
        new_w = int(round(crop_w * target_scale))
        new_h = int(round(crop_h * target_scale))
        crop = crop.resize((new_w, new_h), resample=getattr(Image, "Resampling", Image).LANCZOS)
    return crop


def _open_image(path: Union[str, Path]) -> Image.Image:
    return Image.open(path).convert("RGB")


# ---------------------------------------------------------------------------
# 2b. Protocol-based VLM judges (DreamBench++, VIEScore) for grid crops
# ---------------------------------------------------------------------------

VIESCORE_ACK_PROMPT = (
    "Yes, I understand the task. I will evaluate the resemblance between the token subject "
    "in the first image and the subject in the second generated image based on the provided rules. "
    "I will output my response in the requested JSON format containing the 'score' list (ranging from 0 to 10) "
    "and a concise reasoning. Please provide the images."
)


def _read_text_file(path: Optional[Union[str, Path]]) -> str:
    if not path or not Path(path).exists():
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


class _TurnBasedVLMEvaluator(OursVLMEvaluator):
    """
    Multi-turn VLM judge shared by the DreamBench++ and VIEScore protocols.

    Differences from OursVLMEvaluator:
      * chat scaffolding: user task prompt -> fixed assistant acknowledgement ->
        user turn carrying the (reference crop, sdg crop) image pair;
      * scoring format: a single scalar per pair (protocol-specific parsing)
        instead of the 5-level status JSON.

    Engine handling is inherited (vLLM first, Transformers fallback). The vLLM
    chat template is rendered with the same processor as the HF path so the
    pre-seeded assistant acknowledgement round-trips identically; sampling
    follows the original protocol scripts (temperature=0.7, top_p=0.8, top_k=20).
    """

    def __init__(
        self,
        model_name: str,
        prompt_path: Optional[Union[str, Path]],
        ack_text: str,
        backend: str = "auto",
        gpu_memory_utilization: float = 0.88,
        reverse_image_order: bool = False,
        max_retry: int = 3,
        max_new_tokens: int = 256,
    ):
        super().__init__(
            model_name=model_name,
            prompt_path=prompt_path,
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            detector_engine=None,
            reverse_image_order=reverse_image_order,
        )
        self.ack_text = ack_text
        self.max_retry = max_retry
        self.max_new_tokens = max_new_tokens

        if self.engine_type == "vllm":
            from vllm import SamplingParams
            self.vllm_sampling = SamplingParams(
                temperature=0.7, top_p=0.8, top_k=20, max_tokens=self.max_new_tokens
            )
            # The vLLM parent path skips the processor; the 3-turn template needs it.
            if getattr(self, "hf_processor", None) is None:
                try:
                    from transformers import AutoProcessor
                    self.hf_processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
                except Exception as e:
                    print(f"[Warning] Failed to load processor for chat templating: {e}")

    def _build_messages(self, ref_c: Image.Image, sdg_c: Image.Image) -> List[Dict[str, Any]]:
        if self.reverse_image_order:
            first_img, second_img = sdg_c, ref_c
            img1_label, img2_label = "Generated Image (Image 1):", "Reference Image (Image 2):"
        else:
            first_img, second_img = ref_c, sdg_c
            img1_label, img2_label = "Reference Image (Image 1):", "Generated Image (Image 2):"
        return [
            {"role": "user", "content": [{"type": "text", "text": self.prompt_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": self.ack_text}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": img1_label},
                    {"type": "image", "image": first_img},
                    {"type": "text", "text": img2_label},
                    {"type": "image", "image": second_img},
                ],
            },
        ]

    def _collect_images(self, messages: List[Dict[str, Any]]) -> List["Image.Image"]:
        return [p["image"] for turn in messages for p in turn["content"] if p.get("type") == "image"]

    def _parse_score(self, raw_response: str) -> Optional[float]:
        raise NotImplementedError

    def _parse_or_none(self, raw_response: str) -> Optional[float]:
        try:
            return self._parse_score(raw_response)
        except Exception:
            return None

    def compute_similarity_batch(
        self,
        ref_crops: List[Image.Image],
        sdg_crops: List[Image.Image],
        labels: Optional[List[str]] = None
    ) -> Tuple[List[float], List[Dict[str, str]]]:
        if not ref_crops or not sdg_crops:
            return [], []

        scores: List[float] = [0.0] * len(ref_crops)
        details: List[Dict[str, str]] = [{"status": "ParseError", "visual_evidence": ""} for _ in ref_crops]
        parsed: Dict[int, float] = {}
        raws: Dict[int, str] = {}

        if self.engine_type == "vllm" and self.vllm_engine is not None:
            # Round-robin retry at batch level: regenerate only unparsed pairs,
            # up to max_retry rounds (chunked generate keeps RAM bounded).
            pending = list(enumerate(zip(ref_crops, sdg_crops)))
            for attempt in range(max(1, self.max_retry)):
                if not pending:
                    break
                vllm_inputs = []
                for _, (rc, sc_) in pending:
                    messages = self._build_messages(rc, sc_)
                    template = self.hf_processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    vllm_inputs.append({
                        "prompt": template,
                        "multi_modal_data": {"image": self._collect_images(messages)},
                    })
                outputs = self.vllm_engine.generate(vllm_inputs, sampling_params=self.vllm_sampling)
                still_pending = []
                for (idx, pair), out in zip(pending, outputs):
                    raw = out.outputs[0].text
                    raws[idx] = raw
                    val = self._parse_or_none(raw)
                    if val is None:
                        still_pending.append((idx, pair))
                    else:
                        parsed[idx] = val
                pending = still_pending
        else:
            # Transformers fallback: per-sample generation with per-sample retries.
            for idx, (ref_c, sdg_c) in enumerate(zip(ref_crops, sdg_crops)):
                messages = self._build_messages(ref_c, sdg_c)
                template = self.hf_processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                images = self._collect_images(messages)
                val = None
                raw = ""
                for attempt in range(max(1, self.max_retry)):
                    try:
                        inputs = self.hf_processor(
                            text=[template], images=[images], return_tensors="pt", padding=True
                        )
                        inputs = inputs.to(self.hf_model.device)
                        with torch.inference_mode():
                            generated_ids = self.hf_model.generate(
                                **inputs,
                                max_new_tokens=self.max_new_tokens,
                                do_sample=True,
                                temperature=0.7,
                                top_p=0.8,
                                top_k=20,
                            )
                        gen_trimmed = generated_ids[0][inputs["input_ids"].shape[1]:]
                        raw = self.hf_processor.decode(gen_trimmed, skip_special_tokens=True)
                        val = self._parse_or_none(raw)
                        if val is not None:
                            break
                    except Exception as e:
                        print(f"[Warning] VLM generation error on grid cell ({self.model_name}): {e}")
                        raw = ""
                raws[idx] = raw
                if val is not None:
                    parsed[idx] = val

        for i in range(len(ref_crops)):
            if i in parsed:
                scores[i] = float(parsed[i])
                details[i] = {"status": f"score={parsed[i]:g}", "visual_evidence": raws.get(i, "")[:400]}
            else:
                # Keep list alignment; failed parses contribute 0 and are flagged.
                scores[i] = 0.0
                details[i] = {"status": "ParseError", "visual_evidence": raws.get(i, "")[:400]}

        return scores, details


class DPScoreVLMEvaluator(_TurnBasedVLMEvaluator):
    """
    DreamBench++ scoring on grid-cell pairs (user_prompt_subject_full.txt +
    gpt_prompt_subject_full.txt acknowledgement). Parses: (score|Score): <int>
    with EXACTLY one match, as in eval_dreambench_plus.py.
    """

    def _parse_score(self, raw_response: str) -> Optional[float]:
        if not raw_response:
            return None
        matches = re.findall(r"(?:score|Score)\s*:\s*[a-zA-Z]*\s*(\d+)", raw_response)
        if len(matches) == 1:
            return int(matches[0])
        return None


class VIEScoreVLMEvaluator(_TurnBasedVLMEvaluator):
    """
    VIEScore scoring on grid-cell pairs (VIEScore_resemblance.txt). Parses the
    JSON {"score": [...]} payload with a regex fallback, range-checked to
    [0, 10]; any other parse outcome is retried (as in eval_viescore*.py).
    """

    def _parse_score(self, raw_response: str) -> Optional[float]:
        if not raw_response:
            return None
        score: Optional[int] = None
        try:
            start = raw_response.find("{")
            end = raw_response.rfind("}")
            if start != -1 and end != -1:
                data = json.loads(raw_response[start:end + 1])
                if "score" in data:
                    val = data["score"]
                    if isinstance(val, list) and len(val) > 0:
                        score = int(val[0])
                    elif isinstance(val, (int, float)):
                        score = int(val)
        except Exception:
            pass

        if score is None:
            m = re.search(r'"score"\s*:\s*\[?\s*(\d+)\s*\]?', raw_response)
            if m:
                score = int(m.group(1))

        if score is not None and 0 <= score <= 10:
            return score
        return None


# ---------------------------------------------------------------------------
# 3. Grid-Crop Evaluation Pipeline
# ---------------------------------------------------------------------------


def run_grid_crop_evaluation(
    eval_pairs: List[Dict[str, Any]],
    rubrics_map: Dict[str, List[Dict[str, str]]],
    metrics: List[str],
    judge_model: Optional[str] = None,
    reranker_model: str = "Qwen/Qwen3-VL-Reranker-2B",
    judge_prompt: str = "prompts/user_prompt_evaluate_with_crops.txt",
    anchor_cache_dir: str = "outputs/visual_likert_anchors",
    min_crop_size: int = 224,
    crop_upscale_factor: float = 1.0,
    output_dir: Optional[Path] = None,
    rating_dir: Optional[Path] = None,
    batch_size: int = 128,
    reverse_image_order: bool = False,
    grid_rows: Optional[int] = None,
    grid_cols: Optional[int] = None,
    save_incremental: bool = True,
    save_tag_kwargs: Optional[Dict[str, Any]] = None,
    backend: str = "auto",
    gpu_memory_utilization: float = 0.88,
    max_retry: int = 3,
    dbpp_user_prompt: str = "prompts/user_prompt_subject_full.txt",
    dbpp_ack_prompt: str = "prompts/gpt_prompt_subject_full.txt",
    viescore_prompt: str = "prompts/VIEScore_resemblance.txt",
) -> Dict[str, Any]:
    """
    Grid-crop counterpart of run_bbox_crop_evaluation():
      Step 1 - resolve per-pair grid layouts and build the crop registry
               (N cells per image pair, indexed by (row, col)).
      Step 2 - memory-safe batched metric evaluation with lazy crop extraction.
      Step 3 - aggregation (per-pair mean over cells; global mean over cells),
               mirroring the BBox pipeline's summary/merge schema.
    """
    eval_pairs = list(eval_pairs)
    clean_metrics = [m for m in (metrics or []) if m != "none"]
    if not eval_pairs or not clean_metrics:
        return {
            "total_pairs": len(eval_pairs),
            "total_crop_evaluations": 0,
            "mean_scores": {m: 0.0 for m in clean_metrics},
            "pair_details": [],
        }

    judge_model = judge_model or "Qwen/Qwen3-VL-8B-Instruct"
    out_dir = Path(output_dir) if output_dir else Path("outputs/grid_crop_eval")
    rating_dir = Path(rating_dir) if rating_dir else out_dir
    if save_tag_kwargs is None:
        save_tag_kwargs = {}

    # ------------------------------------------------------------------
    # STEP 1: Resolve grid layouts per unique (reference image, rubric key).
    # ------------------------------------------------------------------
    print(f"\n[Step 1/3] Resolving uniform grid layouts across {len(eval_pairs)} image pairs...")
    pair_plans: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pair in eval_pairs:
        ref_path = pair["ref_image"]
        asin_name = pair.get("asin", "")
        cat_name = pair.get("category", "")
        rubric_key = pair.get("rubric_key", asin_name)
        rubrics = (
            rubrics_map.get(f"{cat_name}/{asin_name}")
            or rubrics_map.get(rubric_key)
            or rubrics_map.get(asin_name)
            or [{"title": "main object", "description": "primary subject"}]
        )
        n_targets = len(rubrics)

        plan_key = (str(ref_path), rubric_key)
        if plan_key in pair_plans:
            continue
        try:
            with Image.open(ref_path) as im:
                ref_w, ref_h = im.convert("RGB").size
        except Exception as e:
            print(f"[Warning] Failed to read reference image {ref_path}: {e}")
            ref_w, ref_h = 512, 512
        rows, cols, n_cells = resolve_grid_shape(n_targets, ref_w, ref_h, grid_rows, grid_cols)
        # Keep the IMAGE-ASPECT-AWARE factorization choice for the reference image.
        pair_plans[plan_key] = {
            "rows": rows,
            "cols": cols,
            "n_cells": n_cells,
            "n_targets": n_targets,
            "total_cells": rows * cols,
        }
        print(
            f"[Grid] N={n_targets:>3d} -> grid {rows}x{cols} "
            f"(all {n_cells} cells evaluated{' [over-allocated]' if n_cells != n_targets else ''})"
        )

    # ------------------------------------------------------------------
    # STEP 2: Build the grid-cell crop registry (lazy crop extraction later).
    # ------------------------------------------------------------------
    crop_tasks_registry: List[Dict[str, Any]] = []
    for pair_idx, pair in enumerate(eval_pairs):
        ref_path = pair["ref_image"]
        sdg_path = pair["sdg_image"]
        sample_key = pair["sample_key"]
        cat_name = pair.get("category", "")
        asin_name = pair.get("asin", "")
        rubric_key = pair.get("rubric_key", asin_name)

        plan = pair_plans[(str(ref_path), rubric_key)]
        rows, cols = plan["rows"], plan["cols"]
        n_cells = plan["n_cells"]

        # Row-major cell ordering; use the full rows x cols grid.
        usable = list(range(min(n_cells, rows * cols)))
        for cell_i, cell_flat in enumerate(usable):
            rr, cc = cell_flat // cols, cell_flat % cols
            crop_tasks_registry.append({
                "pair_idx": pair_idx,
                "ref_image": ref_path,
                "sdg_image": sdg_path,
                "sample_key": sample_key,
                "rubric_title": f"R{rr}C{cc}[grid]",
                "category": cat_name,
                "asin": asin_name,
                # Keep the bbox-pipeline schema; bbox fields carry the grid geometry.
                "ref_box": [rr, cc, rows, cols],
                "sdg_box": [rr, cc, rows, cols],
                "missing_in_sdg": False,
                "scores": {},
                "_grid_meta": {
                    "row": rr, "col": cc, "rows": rows, "cols": cols,
                    "cell_index": cell_i, "n_cells": n_cells,
                    "n_targets": plan["n_targets"],
                },
            })

    print(f"[Step 2/3] Built {len(crop_tasks_registry)} grid-cell crop pairs "
          f"({len(eval_pairs)} image pairs).")

    # ------------------------------------------------------------------
    # STEP 3: Batched metric evaluation (identical dispatch to the BBox pipeline).
    # ------------------------------------------------------------------
    evaluators: Dict[str, Any] = {}
    if "clip" in clean_metrics:
        evaluators["clip"] = CLIPEvaluator()
    if "dino" in clean_metrics:
        evaluators["dino"] = DINOEvaluator()
    if "qwen_reranker" in clean_metrics:
        evaluators["qwen_reranker"] = QwenRerankerEvaluator(
            model_name=reranker_model,
            reverse_image_order=reverse_image_order
        )
    if "ours" in clean_metrics:
        evaluators["ours"] = OursVLMEvaluator(
            model_name=judge_model,
            prompt_path=judge_prompt,
            detector_engine=None,
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            reverse_image_order=reverse_image_order
        )
    if "dreambench_plus" in clean_metrics:
        if not Path(dbpp_user_prompt).is_file() or not Path(dbpp_ack_prompt).is_file():
            raise FileNotFoundError(
                "DreamBench++ grid-crop evaluation requires both prompt files: "
                f"missing {dbpp_user_prompt!r} or {dbpp_ack_prompt!r}"
            )
        evaluators["dreambench_plus"] = DPScoreVLMEvaluator(
            model_name=judge_model,
            prompt_path=dbpp_user_prompt,
            ack_text=_read_text_file(dbpp_ack_prompt),
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            reverse_image_order=reverse_image_order,
            max_retry=max_retry,
        )
    if "viescore" in clean_metrics:
        if not Path(viescore_prompt).is_file():
            raise FileNotFoundError(f"VIEScore prompt file not found: {viescore_prompt!r}")
        evaluators["viescore"] = VIEScoreVLMEvaluator(
            model_name=judge_model,
            prompt_path=viescore_prompt,
            ack_text=VIESCORE_ACK_PROMPT,
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            reverse_image_order=reverse_image_order,
            max_retry=max_retry,
        )
    for m_likert in ["visual-likert-scale_qwen_reranker",
                     "visual-likert-scale_ref-distorted_qwen_reranker",
                     "visual-likert-scale_crop-distorted_qwen_reranker"]:
        if m_likert in clean_metrics:
            c_dir = anchor_cache_dir
            if m_likert == "visual-likert-scale_ref-distorted_qwen_reranker" and anchor_cache_dir == "outputs/visual_likert_anchors":
                c_dir = "outputs/visual_likert_anchors_from_distorted_ref"
            evaluators[m_likert] = VisualLikertQwenRerankerEvaluator(
                model_name=reranker_model,
                anchor_cache_dir=c_dir
            )
    if "visual-likert-scale_vlm" in clean_metrics:
        evaluators["visual-likert-scale_vlm"] = VisualLikertVLMEvaluator(
            model_name=judge_model,
            anchor_cache_dir=anchor_cache_dir
        )

    valid_indices = list(range(len(crop_tasks_registry)))
    print(f"\n[Step 3/3] Evaluating metrics across {len(valid_indices)} uniform grid-cell pairs...")

    if valid_indices:
        num_batches = math.ceil(len(valid_indices) / batch_size)
        crop_pbar = tqdm(
            range(0, len(valid_indices), batch_size),
            desc="Evaluating Grid-Crop Batches",
            total=num_batches,
            dynamic_ncols=True,
            unit="batch"
        )

        for b_start in crop_pbar:
            b_indices = valid_indices[b_start : b_start + batch_size]
            b_ref_crops = []
            b_sdg_crops = []
            b_labels = []
            b_metadata = []

            # Memory-safe lazy extraction: open each image once per batch slice
            # and pull every grid crop straight from that in-memory PIL image.
            ref_img_cache: Dict[str, Image.Image] = {}
            sdg_img_cache: Dict[str, Image.Image] = {}
            try:
                for idx in b_indices:
                    t = crop_tasks_registry[idx]
                    ref_img = ref_img_cache.get(t["ref_image"])
                    if ref_img is None:
                        ref_img = _open_image(t["ref_image"])
                        ref_img_cache[t["ref_image"]] = ref_img
                    sdg_img = sdg_img_cache.get(t["sdg_image"])
                    if sdg_img is None:
                        sdg_img = _open_image(t["sdg_image"])
                        sdg_img_cache[t["sdg_image"]] = sdg_img

                    rr, cc, rows_, cols_ = t["ref_box"]
                    ref_crop = extract_grid_crop(
                        ref_img, rr, cc, rows_, cols_,
                        min_size=min_crop_size, upscale_factor=crop_upscale_factor
                    )
                    sdg_crop = extract_grid_crop(
                        sdg_img, rr, cc, rows_, cols_,
                        min_size=min_crop_size, upscale_factor=crop_upscale_factor
                    )

                    b_ref_crops.append(ref_crop)
                    b_sdg_crops.append(sdg_crop)
                    b_labels.append(t["rubric_title"])
                    b_metadata.append({
                        "category": t.get("category", ""),
                        "asin": t.get("asin", ""),
                        "rubric_title": t.get("rubric_title", "")
                    })

                for metric_name, evaluator in evaluators.items():
                    if metric_name in ("ours", "dreambench_plus", "viescore"):
                        # Tuple-returning judges: (scores, per-pair detail dicts).
                        # Details are stored PER METRIC so multiple VLM judges in one
                        # run never overwrite each other's status/visual_evidence.
                        b_scores, b_details = evaluator.compute_similarity_batch(
                            b_ref_crops, b_sdg_crops, b_labels
                        )
                        for idx, s, det in zip(b_indices, b_scores, b_details):
                            crop_tasks_registry[idx]["scores"][metric_name] = s
                            crop_tasks_registry[idx].setdefault("diagnostics", {})[metric_name] = {
                                "status": det.get("status", ""),
                                "visual_evidence": det.get("visual_evidence", ""),
                            }
                    elif metric_name.startswith("visual-likert-scale_") and "reranker" in metric_name:
                        b_scores, b_details = evaluator.compute_similarity_batch(
                            b_ref_crops, b_sdg_crops, b_labels, metadata=b_metadata
                        )
                        for idx, s, det in zip(b_indices, b_scores, b_details):
                            crop_tasks_registry[idx]["scores"][metric_name] = s
                            crop_tasks_registry[idx].setdefault("diagnostics", {})[metric_name] = {
                                "status": det.get("status", ""),
                                "visual_evidence": det.get("visual_evidence", ""),
                            }
                    elif metric_name == "qwen_reranker":
                        b_scores = evaluator.compute_similarity_batch(b_ref_crops, b_sdg_crops, b_labels)
                        for idx, s in zip(b_indices, b_scores):
                            crop_tasks_registry[idx]["scores"][metric_name] = s
                    else:
                        b_scores = evaluator.compute_similarity_batch(b_ref_crops, b_sdg_crops)
                        for idx, s in zip(b_indices, b_scores):
                            crop_tasks_registry[idx]["scores"][metric_name] = s
            finally:
                ref_img_cache.clear()
                sdg_img_cache.clear()
                gc.collect()

            # Incremental persistence after every batch slice (same spirit as the
            # BBox pipeline's per-chunk cache save), written atomically.
            if save_incremental:
                partial_summary = _build_grid_summary(
                    crop_tasks_registry, eval_pairs, clean_metrics
                )
                _save_all(
                    partial_summary, clean_metrics, judge_model,
                    out_dir=out_dir, rating_dir=rating_dir,
                    tag_kwargs=save_tag_kwargs,
                    printing=False,
                )

    # ------------------------------------------------------------------
    # STEP 4: Aggregation (per-pair mean over cells + global mean over cells).
    # ------------------------------------------------------------------
    final_summary = _build_grid_summary(crop_tasks_registry, eval_pairs, clean_metrics)
    return final_summary


# ---------------------------------------------------------------------------
# 4. Aggregation + merging (mirrors the BBox pipeline's step 4/5/6)
# ---------------------------------------------------------------------------


def _build_grid_summary(
    crop_tasks_registry: List[Dict[str, Any]],
    eval_pairs: List[Dict[str, Any]],
    clean_metrics: List[str],
) -> Dict[str, Any]:
    summary_by_pair: Dict[int, Dict[str, Any]] = {}
    for item in crop_tasks_registry:
        p_idx = item["pair_idx"]
        if p_idx not in summary_by_pair:
            meta = item.get("_grid_meta", {})
            summary_by_pair[p_idx] = {
                "ref_image": item["ref_image"],
                "sdg_image": item["sdg_image"],
                "sample_key": item["sample_key"],
                "category": item.get("category", ""),
                "asin": item.get("asin", ""),
                "rubric_scores": [],
                "grid_shape": [meta.get("rows", 0), meta.get("cols", 0)],
            }

        rubric_entry = {
            "rubric_title": item["rubric_title"],
            "missing_in_sdg": item["missing_in_sdg"],
            "grid_meta": item.get("_grid_meta", {}),
            "scores": item["scores"]
        }
        # Per-metric judge diagnostics (status/evidence) so multiple VLM judges
        # in a single run never clobber each other.
        if item.get("diagnostics"):
            rubric_entry["diagnostics"] = item["diagnostics"]
            # Flat fields mirror the BBox pipeline's schema, using the first judge
            # that produced evidence (keeps downstream plot tools working).
            for det in item["diagnostics"].values():
                if det.get("visual_evidence") or det.get("status"):
                    rubric_entry["status"] = det.get("status", "")
                    rubric_entry["visual_evidence"] = det.get("visual_evidence", "")
                    break

        summary_by_pair[p_idx]["rubric_scores"].append(rubric_entry)

    overall_metric_totals: Dict[str, float] = {m: 0.0 for m in clean_metrics}
    total_grid_cells = len(crop_tasks_registry)

    for p_idx, p_data in summary_by_pair.items():
        pair_totals = {m: 0.0 for m in clean_metrics}
        n_cells = len(p_data["rubric_scores"])
        for r_entry in p_data["rubric_scores"]:
            for m in clean_metrics:
                pair_totals[m] += r_entry["scores"].get(m, 0.0)
                overall_metric_totals[m] += r_entry["scores"].get(m, 0.0)
        p_data["aggregated_scores"] = {
            m: (pair_totals[m] / max(1, n_cells)) for m in clean_metrics
        }

    return {
        "total_pairs": len(eval_pairs),
        "total_crop_evaluations": total_grid_cells,
        "mean_scores": {
            m: (overall_metric_totals[m] / max(1, total_grid_cells)) for m in clean_metrics
        },
        "pair_details": list(summary_by_pair.values()),
    }


def _save_all(
    summary: Dict[str, Any],
    clean_metrics: List[str],
    judge_model: Optional[str],
    out_dir: Path,
    rating_dir: Path,
    tag_kwargs: Optional[Dict[str, Any]] = None,
    printing: bool = True,
) -> None:
    """Merge-save diagnostics + flat rating files ({tag}_grid-crop_results.json)."""
    if not clean_metrics:
        return
    if tag_kwargs is None:
        tag_kwargs = {}

    for m in clean_metrics:
        m_tag = get_metric_output_tag(
            m, judge_model,
            reverse_image_order=tag_kwargs.get("reverse_image_order", False),
            output_tag_suffix=tag_kwargs.get("output_tag_suffix", ""),
            append_crop_size=tag_kwargs.get("append_crop_size", False),
            min_crop_size=tag_kwargs.get("min_crop_size", None),
        )

        metric_pair_details = []
        for p in summary.get("pair_details", []):
            p_copy = {
                k: v for k, v in p.items()
                if k not in ("aggregated_scores", "rubric_scores", "grid_shape")
            }
            p_copy["grid_shape"] = p.get("grid_shape", [0, 0])
            p_copy["aggregated_scores"] = {m: p.get("aggregated_scores", {}).get(m, 0.0)}
            p_copy["rubric_scores"] = []
            for r_entry in p.get("rubric_scores", []):
                r_copy = {k: v for k, v in r_entry.items() if k != "scores"}
                r_copy["scores"] = {m: r_entry.get("scores", {}).get(m, 0.0)}
                p_copy["rubric_scores"].append(r_copy)
            metric_pair_details.append(p_copy)

        m_details_file = out_dir / f"evaluation_results_{m_tag}.json"
        merged_pair_details = []
        if m_details_file.exists():
            try:
                with open(m_details_file, "r", encoding="utf-8") as f:
                    old_diag = json.load(f)
                if isinstance(old_diag, dict) and "pair_details" in old_diag:
                    new_sample_keys = {p["sample_key"] for p in metric_pair_details}
                    merged_pair_details = [
                        old_p for old_p in old_diag.get("pair_details", [])
                        if old_p.get("sample_key") not in new_sample_keys
                    ]
            except Exception:
                merged_pair_details = []

        merged_pair_details.extend(metric_pair_details)
        total_merged_cells = sum(len(p.get("rubric_scores", [])) for p in merged_pair_details)
        total_merged_score = sum(
            r.get("scores", {}).get(m, 0.0)
            for p in merged_pair_details
            for r in p.get("rubric_scores", [])
        )
        merged_mean = (total_merged_score / max(1, total_merged_cells)) if total_merged_cells > 0 else 0.0

        metric_results = {
            "metric": m_tag,
            "total_pairs": len(merged_pair_details),
            "total_crop_evaluations": total_merged_cells,
            "mean_scores": {m_tag: round(float(merged_mean), 6)},
            "pair_details": merged_pair_details
        }
        _atomic_write_json(m_details_file, metric_results, indent=2)

        m_rating_file = rating_dir / f"{m_tag}_grid-crop_results.json"
        metric_ratings: Dict[str, Any] = {}
        if m_rating_file.exists():
            try:
                with open(m_rating_file, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if isinstance(old, dict):
                    metric_ratings = old
            except Exception:
                metric_ratings = {}
        for p in summary.get("pair_details", []):
            key = p["sample_key"]
            score = p.get("aggregated_scores", {}).get(m, 0.0)
            metric_ratings[key] = round(float(score), 6)
        _atomic_write_json(m_rating_file, metric_ratings, indent=4)

        if printing:
            print(f"[Detailed] Saved {m_tag.upper()} detailed diagnostics ({len(merged_pair_details)} pairs) to: {m_details_file}")
            print(f"[Rating] Saved {m_tag.upper()} rating results ({len(metric_ratings)} total entries) to: {m_rating_file}")


def _atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent)
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"[Warning] Atomic save failed for {path}: {e}")
        try:
            path.write_text(json.dumps(data, indent=indent), encoding="utf-8")
        except Exception as e2:
            print(f"[Warning] Direct save also failed for {path}: {e2}")
    finally:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5. skip_if_done (grid-crop specific rating-file suffix)
# ---------------------------------------------------------------------------


def filter_missing_grid_eval_targets(
    rating_dir: Path,
    eval_pairs: List[Dict[str, Any]],
    metrics: List[str],
    judge_model: Optional[str] = None,
    reverse_image_order: bool = False,
    output_tag_suffix: Optional[str] = None,
    append_crop_size: bool = False,
    min_crop_size: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Same semantics as the BBox pipeline's filter_missing_eval_targets, but the
    rating files are {tag}_grid-crop_results.json (no legacy bbox fallbacks).
    A pair is complete only when every metric has a valid numeric score.
    """
    if not eval_pairs:
        return [], []
    if not metrics:
        return list(eval_pairs), []

    existing_ratings: Dict[str, Dict[str, Any]] = {}
    for m in metrics:
        tag = get_metric_output_tag(
            m, judge_model,
            reverse_image_order=reverse_image_order,
            output_tag_suffix=output_tag_suffix,
            append_crop_size=append_crop_size,
            min_crop_size=min_crop_size,
        )
        rating_file = rating_dir / f"{tag}_grid-crop_results.json"
        # 1. For 224px runs, fall back to the un-suffixed crop-size file if present.
        if append_crop_size and min_crop_size == 224 and not rating_file.exists():
            base_tag = get_metric_output_tag(
                m, judge_model,
                reverse_image_order=reverse_image_order,
                output_tag_suffix=output_tag_suffix,
                append_crop_size=False,
            )
            base_file = rating_dir / f"{base_tag}_grid-crop_results.json"
            if base_file.exists():
                rating_file = base_file

        ratings: Dict[str, Any] = {}
        if rating_file.exists():
            try:
                with open(rating_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    ratings = data
            except Exception:
                ratings = {}
        existing_ratings[m] = ratings

    missing_pairs = []
    completed_pairs = []
    for p in eval_pairs:
        key = p.get("sample_key")
        is_complete = True
        for m in metrics:
            ratings = existing_ratings.get(m, {})
            if key not in ratings:
                is_complete = False
                break
            score = ratings[key]
            if score is None or not isinstance(score, (int, float)) or math.isnan(score):
                is_complete = False
                break
        if is_complete:
            completed_pairs.append(p)
        else:
            missing_pairs.append(p)
    return missing_pairs, completed_pairs


def check_grid_eval_targets_completed(
    rating_dir: Path,
    eval_pairs: List[Dict[str, Any]],
    metrics: List[str],
    judge_model: Optional[str] = None,
    **kwargs,
) -> bool:
    missing, _ = filter_missing_grid_eval_targets(
        rating_dir, eval_pairs, metrics, judge_model=judge_model, **kwargs
    )
    return len(missing) == 0


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_grid_args():
    parser = argparse.ArgumentParser(
        description="Efficient GRID-Crop Multi-Metric Evaluation"
                    " (ablation: uniform grid cells vs rubric-detected bbox targets)"
    )
    parser.add_argument("--ref_dir", type=str, default="", help="Directory containing reference images")
    parser.add_argument("--sdg_dir", type=str, default="", help="Directory containing SDG generated images")
    parser.add_argument("--pairs_json", type=str, default="", help="JSON list of {'ref_image': ..., 'sdg_image': ..., 'rubric_key': ...}")
    parser.add_argument("--rubrics_dir", type=str, default="assets/rubrics/amzn", help="Directory of rubric JSONs (source of N = number of evaluation targets)")
    parser.add_argument("--output_dir", type=str, default="outputs/grid_crop_eval", help="Output directory for diagnostic results")
    parser.add_argument("--rating_dir", type=str, default="", help="Rating directory where {metric_tag}_grid-crop_results.json will be saved")
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen3-VL-32B-Instruct", help="VLM backbone for the 'ours' VLM judge (Qwen / InternVL / GLM families)")
    parser.add_argument("--reranker_model", type=str, default="Qwen/Qwen3-VL-Reranker-2B", help="Model backbone for Qwen Reranker evaluation")
    parser.add_argument("--judge_prompt", type=str, default="prompts/user_prompt_evaluate_with_crops.txt", help="Prompt file path for the 'ours' VLM judge")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "transformers"], help="VLM inference backend")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.88, help="vLLM GPU memory utilization fraction")
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=["clip", "dino"],
        choices=["clip", "dino", "qwen_reranker", "ours",
                 "dreambench_plus", "viescore",
                 "visual-likert-scale_qwen_reranker", "visual-likert-scale_ref-distorted_qwen_reranker",
                 "visual-likert-scale_crop-distorted_qwen_reranker", "visual-likert-scale_vlm", "none"],
        help="Metrics to evaluate. 'dreambench_plus' and 'viescore' run their native "
             "multi-turn VLM protocols on each (reference cell, sdg cell) pair."
    )
    parser.add_argument("-c", "--category", "--categories", dest="categories", nargs="*", default=None, help="Filter evaluation to specific categories")
    parser.add_argument("-a", "--asin", "--asins", dest="asins", nargs="*", default=None, help="Filter evaluation to specific ASINs")
    parser.add_argument("--skip_if_done", action="store_true", help="Skip evaluation if all target items already have valid scores")
    parser.add_argument("--min_crop_size", type=int, default=224, help="Minimum dimension for Lanczos upscaling (default: 224)")
    parser.add_argument("--crop_upscale", type=float, default=1.0, help="Multiplicative crop upscale factor (default: 1.0)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for metric inference")
    parser.add_argument("--reverse_image_order", action="store_true", help="Reverse image presentation order (Generated first, Reference second) for the VLM judge")
    parser.add_argument("--output_tag_suffix", type=str, default="", help="Custom suffix appended to output metric tags and filenames")
    parser.add_argument("--append_crop_size", action="store_true", help="Append _crop-{min_crop_size} to output metric tags and filenames")

    # ---- Grid-specific knobs ----
    parser.add_argument("--grid_rows", type=int, default=None, help="Explicit grid rows override (paired with --grid_cols)")
    parser.add_argument("--grid_cols", type=int, default=None, help="Explicit grid cols override (paired with --grid_rows)")
    parser.add_argument("--max_retry", type=int, default=3, help="Max retry rounds for unparse VLM judge responses")
    parser.add_argument("--dbpp_user_prompt", type=str, default="prompts/user_prompt_subject_full.txt", help="DreamBench++ user-prompt file (task definition)")
    parser.add_argument("--dbpp_ack_prompt", type=str, default="prompts/gpt_prompt_subject_full.txt", help="DreamBench++ assistant acknowledgement file")
    parser.add_argument("--viescore_prompt", type=str, default="prompts/VIEScore_resemblance.txt", help="VIEScore prompt file (0-10 JSON scoring)")
    args = parser.parse_args()

    if (args.grid_rows is None) != (args.grid_cols is None):
        parser.error("--grid_rows and --grid_cols must be provided together")
    if args.grid_rows is not None and args.grid_rows < 1:
        parser.error("--grid_rows must be >= 1")
    if args.grid_cols is not None and args.grid_cols < 1:
        parser.error("--grid_cols must be >= 1")
    return args


def main():
    args = parse_grid_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rating_dir = Path(args.rating_dir) if args.rating_dir else out_dir
    rating_dir.mkdir(parents=True, exist_ok=True)

    clean_metrics = [m for m in (args.metrics or []) if m != "none"]
    save_tag_kwargs = {
        "reverse_image_order": args.reverse_image_order,
        "output_tag_suffix": args.output_tag_suffix,
        "append_crop_size": args.append_crop_size,
        "min_crop_size": args.min_crop_size if args.append_crop_size else None,
    }

    # ----------------- 1. Build Evaluation Pairs -----------------
    eval_pairs = []
    if args.pairs_json and os.path.exists(args.pairs_json):
        with open(args.pairs_json, "r", encoding="utf-8") as f:
            eval_pairs = json.load(f)
            for idx, p in enumerate(eval_pairs):
                if "sample_key" not in p:
                    p["sample_key"] = p.get("asin") or f"pair_{idx}"
    elif args.ref_dir and args.sdg_dir:
        eval_pairs = find_image_pairs(
            args.ref_dir, args.sdg_dir,
            categories=args.categories, asins=args.asins
        )
    else:
        print("[Main] No pairs provided. Please specify --pairs_json or --ref_dir and --sdg_dir.")
        eval_pairs = []

    print(f"[Main] Total pairs to evaluate: {len(eval_pairs)}")
    if args.categories:
        print(f"[Filter] Categories: {args.categories}")
    if args.asins:
        print(f"[Filter] ASINs: {args.asins}")

    if not eval_pairs and clean_metrics:
        print("[Warning] No matching evaluation pairs found. Exiting.")
        sys.exit(0)

    judge_model = args.judge_model or "Qwen/Qwen3-VL-32B-Instruct"

    # ----------------- 2. Identify missing vs completed pairs -----------------
    if clean_metrics:
        missing_pairs, completed_pairs = filter_missing_grid_eval_targets(
            rating_dir, eval_pairs, clean_metrics,
            judge_model=judge_model,
            reverse_image_order=args.reverse_image_order,
            output_tag_suffix=args.output_tag_suffix,
            append_crop_size=args.append_crop_size,
            min_crop_size=args.min_crop_size,
        )
        print(f"[Main] Status: {len(completed_pairs)} already completed, {len(missing_pairs)} missing or incomplete.")

        if args.skip_if_done:
            if not missing_pairs:
                print(f"[Skip] All {len(eval_pairs)} target items are verified complete in {rating_dir} for metrics {clean_metrics}. Skipping evaluation.")
                sys.exit(0)
            else:
                print(f"[Run] {len(missing_pairs)}/{len(eval_pairs)} targets need evaluation in {rating_dir}. Evaluating only missing items...")
                eval_pairs_to_run = missing_pairs
        else:
            eval_pairs_to_run = missing_pairs
    else:
        eval_pairs_to_run = eval_pairs

    if not eval_pairs_to_run and clean_metrics:
        print("[Main] All target evaluation pairs are already complete. Nothing to evaluate.")
        sys.exit(0)

    # ----------------- 3. Load Rubrics (defines N per subject) -----------------
    print(f"[Main] Loading rubrics from {args.rubrics_dir}...")
    rubrics_map = load_all_rubrics(args.rubrics_dir)
    print(f"[Main] Loaded {len(rubrics_map)} rubric sets.")

    # ----------------- 4. Run Grid-Crop Batched Evaluation -----------------
    results = run_grid_crop_evaluation(
        eval_pairs=eval_pairs_to_run,
        rubrics_map=rubrics_map,
        metrics=clean_metrics,
        judge_model=judge_model,
        reranker_model=args.reranker_model,
        judge_prompt=args.judge_prompt,
        anchor_cache_dir="outputs/visual_likert_anchors",
        min_crop_size=args.min_crop_size,
        crop_upscale_factor=args.crop_upscale,
        output_dir=out_dir,
        rating_dir=rating_dir,
        batch_size=args.batch_size,
        reverse_image_order=args.reverse_image_order,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        save_incremental=True,
        save_tag_kwargs=save_tag_kwargs,
        backend=args.backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_retry=args.max_retry,
        dbpp_user_prompt=args.dbpp_user_prompt,
        dbpp_ack_prompt=args.dbpp_ack_prompt,
        viescore_prompt=args.viescore_prompt,
    )

    if not results or results.get("total_pairs", 0) == 0:
        print("[Main] No evaluation results were produced.")
        return

    # ----------------- 5. Save Final Merged Summaries -----------------
    if clean_metrics:
        _save_all(
            results, clean_metrics, judge_model,
            out_dir=out_dir, rating_dir=rating_dir,
            tag_kwargs=save_tag_kwargs,
            printing=True,
        )

    print("\n=======================================================")
    print("           GRID-CROP EVALUATION SUMMARY                ")
    print("=======================================================")
    print(f"Evaluated Pairs             : {results.get('total_pairs', 0)}")
    print(f"Evaluated Grid Cells        : {results.get('total_crop_evaluations', 0)}")
    print("-------------------------------------------------------")
    for metric_name, score in results.get("mean_scores", {}).items():
        print(f"Batch [{metric_name.upper():<30}]: Mean Score = {score:.4f}")
    print("=======================================================")
    print(f"Detailed diagnostics saved to: {out_dir}/evaluation_results_<metric>.json\n")


if __name__ == "__main__":
    main()
