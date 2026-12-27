#!/usr/bin/env python3
"""
Persistent bbox-crop scorer (verifier) for inference-time search.

Run in .venv-niihau-11112 (spawned by scorer_client.BBoxCropScorer, not meant to be run by hand).
Reuses scripts/evaluation/evaluate_bbox-crop_efficient.py: VLM bbox detection on reference + candidates,
rubric-wise context crops, one metric per crop pair, and the same per-image aggregation
(sum of rubric scores / #rubrics, rubric missing in candidate = 0).

Protocol: one JSON request per stdin line, one JSON response per line on the original stdout.
All other prints (model loading, tqdm, ...) are redirected to stderr.
  request : {"ref": path, "category": str, "asin": str, "candidates": [path, ...]}
  response: {"scores": [float, ...], "details": [[{rubric, missing, score, status?}, ...], ...]}
"""
import os
import sys
import json
import argparse
import importlib.util
import traceback
from pathlib import Path

# Keep the protocol channel clean: real stdout -> _proto, fd 1 -> stderr.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = REPO_ROOT / "scripts" / "evaluation" / "evaluate_bbox-crop_efficient.py"


def send(obj):
    _proto.write(json.dumps(obj) + "\n")
    _proto.flush()


def load_eval_module():
    spec = importlib.util.spec_from_file_location("bbox_crop_eval", EVAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GlobalDINO:
    """Whole-image DINOv2-base CLS cosine vs. reference (as scripts/evaluation/eval_dino.py; raw cosine, no crops)."""

    def __init__(self, model_name="facebook/dinov2-base"):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_name).to("cuda").eval()
        self.proc = AutoImageProcessor.from_pretrained(model_name)

    def _embed(self, paths):
        from PIL import Image
        import torch.nn.functional as F
        ims = [Image.open(p).convert("RGB") for p in paths]
        with self.torch.no_grad():
            x = self.proc(images=ims, return_tensors="pt").to("cuda")
            return F.normalize(self.model(**x).last_hidden_state[:, 0, :], dim=-1)

    def score(self, ref, cands):
        e = self._embed([ref] + list(cands))
        return (e[1:] @ e[0:1].T).squeeze(1).float().cpu().tolist()


class ImageRewardScorer:
    """ImageReward-v1.0 (Xu et al. NeurIPS'23): text-image human-preference reward. Reference image is not used.
    Note: its BLIP text encoder truncates the prompt to 35 tokens. Needs the `image-reward` package (.venv-imagereward)."""

    def __init__(self, name="ImageReward-v1.0"):
        import ImageReward as RM
        self.model = RM.load(name, device="cuda")

    def score(self, prompt, cands):
        import torch
        with torch.no_grad():
            out = self.model.score(prompt, list(cands))
        return [float(x) for x in (out if isinstance(out, list) else [out])]


GLOBAL_METRICS = ("dino_global", "imagereward")  # whole-image metrics: no bbox detection / crops


class Scorer:
    def __init__(self, a):
        from PIL import Image  # noqa: F401  (ensure PIL present early)

        self.a = a
        self.metrics = [m.strip() for m in a.metric.split(",") if m.strip()]
        self.crop_metrics = [m for m in self.metrics if m not in GLOBAL_METRICS]
        self.ev, self.rubrics_map, self.detector = None, {}, None
        if self.crop_metrics:  # the eval module (vLLM, rubrics, ...) is only needed for crop metrics
            self.ev = ev = load_eval_module()
            self.rubrics_map = ev.load_all_rubrics(a.rubrics_dir)
            print(f"[Scorer] {len(self.rubrics_map)} rubric keys loaded from {a.rubrics_dir}")
            # In-memory cache only: candidate files are rewritten between runs, so never persist their detections.
            self.detector = ev.VLMDetector(model_name=a.detector_model, cache_file=None,
                                           backend=a.backend, gpu_memory_utilization=a.gpu_memory_utilization)
            self._init_detector_engine()
        self.evaluators = {m: self._make_evaluator(m) for m in self.metrics}
        print(f"[Scorer] metrics={self.metrics}")

    def _make_evaluator(self, m):
        ev, a = self.ev, self.a
        if m == "dino_global":
            return GlobalDINO()
        if m == "imagereward":
            return ImageRewardScorer()
        if m == "clip":
            return ev.CLIPEvaluator()
        if m == "dino":
            return ev.DINOEvaluator()
        if m == "dinov3":
            return ev.DINOv3Evaluator()
        if m == "dreamsim":
            return ev.DreamSimEvaluator()
        if m == "qwen_reranker":
            return ev.QwenRerankerEvaluator()
        if m == "ours":
            judge = a.judge_model or a.detector_model
            return ev.OursVLMEvaluator(
                model_name=judge, prompt_path=a.judge_prompt,
                detector_engine=self.detector if judge == a.detector_model else None,
            )
        if m.startswith("visual-likert-scale_") and m.endswith("qwen_reranker"):
            cache_dir = "outputs/visual_likert_anchors"
            if m == "visual-likert-scale_ref-distorted_qwen_reranker":
                cache_dir = "outputs/visual_likert_anchors_from_distorted_ref"
            return ev.VisualLikertQwenRerankerEvaluator(anchor_cache_dir=cache_dir)
        raise ValueError(f"Unsupported metric: {m}")

    def _init_detector_engine(self):
        """vLLM if available (eval script's own path); otherwise load the HF model here.

        The eval script's transformers fallback tries Qwen2_5_VL / AutoModelForVision2Seq, which fails for
        Qwen3-VL on transformers>=5 (.venv-niihau-11112 has no vLLM), so we use AutoModelForImageTextToText.
        """
        import torch
        det = self.detector
        if self.a.backend in ("auto", "vllm"):
            try:
                import vllm  # noqa: F401
                det._init_engine()
                return
            except ImportError:
                if self.a.backend == "vllm":
                    raise
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"[Scorer] Loading {det.model_name} with transformers (AutoModelForImageTextToText)...")
        det.hf_model = AutoModelForImageTextToText.from_pretrained(
            det.model_name, dtype=torch.bfloat16, device_map="auto").eval()
        det.hf_processor = AutoProcessor.from_pretrained(det.model_name)
        det.hf_processor.tokenizer.padding_side = "left"  # batched generate
        det.engine_type = "transformers"

    def _rubrics(self, category, asin):
        return (self.rubrics_map.get(f"{category}/{asin}") or self.rubrics_map.get(asin)
                or [{"title": "main object", "description": "primary subject"}])

    def _metric(self, m, ref_crops, sdg_crops, labels, meta):
        ev_m = self.evaluators[m]
        if m == "ours":
            scores, details = ev_m.compute_similarity_batch(ref_crops, sdg_crops, labels)
            return scores, details
        if m.startswith("visual-likert-scale_"):
            scores, details = ev_m.compute_similarity_batch(ref_crops, sdg_crops, labels, metadata=meta)
            return scores, details
        if m == "qwen_reranker":
            return ev_m.compute_similarity_batch(ref_crops, sdg_crops, labels), None
        return ev_m.compute_similarity_batch(ref_crops, sdg_crops), None

    @staticmethod
    def _match(boxes, title):
        t = title.strip().lower()
        for b in boxes:
            if b.get("label", "").strip().lower() == t or t in b.get("description", "").lower():
                return b
        return None

    def score(self, req):
        """Scores every candidate with every metric. Detection + crops are shared across crop metrics.
        Response: scores/details for the primary (first) metric, plus *_by_metric for all of them."""
        ref, cands = req["ref"], list(req["candidates"])
        by_scores, by_details = {}, {}
        if "dino_global" in self.metrics:
            by_scores["dino_global"] = self.evaluators["dino_global"].score(ref, cands)
            by_details["dino_global"] = [[] for _ in cands]
        if "imagereward" in self.metrics:
            by_scores["imagereward"] = self.evaluators["imagereward"].score(req.get("prompt", ""), cands)
            by_details["imagereward"] = [[] for _ in cands]
        if self.crop_metrics:
            sc, dt = self._score_crops(req)
            by_scores.update(sc)
            by_details.update(dt)
        primary = self.metrics[0]
        return {"scores": by_scores[primary], "details": by_details[primary],
                "scores_by_metric": by_scores, "details_by_metric": by_details}

    def _score_crops(self, req):
        from PIL import Image

        ev, det = self.ev, self.detector
        ref, cands = req["ref"], req["candidates"]
        category, asin = req.get("category", ""), req.get("asin", "")
        rubrics = self._rubrics(category, asin)
        titles = [r["title"] for r in rubrics if "title" in r]

        cand_keys = [det.get_cache_key(p, titles) for p in cands]
        for k in cand_keys:  # candidate paths may be reused with new content -> always re-detect
            det.cache.pop(k, None)
        tasks = [{"image_path": p, "rubrics": rubrics, "vis_prefix": ""} for p in [ref] + list(cands)]
        results = det.batch_detect_bboxes(tasks, batch_size=self.a.det_batch_size)
        ref_boxes = results.get(tasks[0]["cache_key"], [])

        ref_img = Image.open(ref).convert("RGB")
        n_rub = max(1, len(rubrics))
        details = {m: [[] for _ in cands] for m in self.crop_metrics}
        jobs = []  # (cand_idx, rubric_title, ref_box, sdg_box)
        for ci, t in enumerate(tasks[1:]):
            sdg_boxes = results.get(t["cache_key"], [])
            for r in rubrics:
                title = r.get("title", "")
                rb, sb = self._match(ref_boxes, title), self._match(sdg_boxes, title)
                if sb is None:
                    for m in self.crop_metrics:
                        details[m][ci].append({"rubric": title, "missing": True, "score": 0.0})
                else:
                    ref_bbox = rb["bbox"] if rb else [0, 0, ref_img.height, ref_img.width]
                    jobs.append((ci, title, ref_bbox, sb["bbox"]))

        bs = self.a.metric_batch_size
        sdg_imgs = {}
        for s in range(0, len(jobs), bs):
            chunk = jobs[s: s + bs]
            ref_crops, sdg_crops, labels, meta = [], [], [], []
            for ci, title, rbox, sbox in chunk:
                if ci not in sdg_imgs:
                    sdg_imgs[ci] = Image.open(cands[ci]).convert("RGB")
                kw = dict(margin_ratio=self.a.bbox_margin, min_size=self.a.min_crop_size, upscale_factor=1.0)
                ref_crops.append(ev.extract_context_crop(ref_img, rbox, **kw))
                sdg_crops.append(ev.extract_context_crop(sdg_imgs[ci], sbox, **kw))
                labels.append(title)
                meta.append({"category": category, "asin": asin, "rubric_title": title})
            for m in self.crop_metrics:
                scores, statuses = self._metric(m, ref_crops, sdg_crops, labels, meta)
                for j, ((ci, title, _, _), sc) in enumerate(zip(chunk, scores)):
                    d = {"rubric": title, "missing": False, "score": float(sc)}
                    if statuses is not None:  # judge metrics: keep status + visual_evidence for inspection
                        d["status"] = statuses[j].get("status", "")
                        if statuses[j].get("visual_evidence"):
                            d["visual_evidence"] = statuses[j]["visual_evidence"]
                    details[m][ci].append(d)

        for k in cand_keys:  # bound memory; reference detections stay cached
            det.cache.pop(k, None)
        scores = {m: [sum(d["score"] for d in dl) / n_rub for dl in details[m]] for m in self.crop_metrics}
        return scores, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", required=True, help="One metric or a comma-separated list (first = primary)")
    p.add_argument("--rubrics_dir", required=True)
    p.add_argument("--detector_model", default="Qwen/Qwen3-VL-32B-Instruct")
    p.add_argument("--judge_model", default=None)
    p.add_argument("--judge_prompt", default="prompts/user_prompt_evaluate_with_crops.txt")
    p.add_argument("--backend", default="auto")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    p.add_argument("--bbox_margin", type=float, default=0.15)
    p.add_argument("--min_crop_size", type=int, default=224)
    p.add_argument("--det_batch_size", type=int, default=8)
    p.add_argument("--metric_batch_size", type=int, default=64)
    a = p.parse_args()

    os.chdir(REPO_ROOT)  # relative paths in the eval module (prompts/, outputs/) resolve from repo root
    try:
        scorer = Scorer(a)
    except Exception as e:
        traceback.print_exc()
        send({"ready": False, "error": repr(e)})
        sys.exit(1)
    send({"ready": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            send(scorer.score(json.loads(line)))
        except Exception as e:
            traceback.print_exc()
            send({"error": repr(e)})


if __name__ == "__main__":
    main()
