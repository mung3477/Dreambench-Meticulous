# DINOv3 + DreamSim embedding baselines in bbox-crop evaluation

**Target file (only repo file modified):** `scripts/evaluation/evaluate_bbox-crop_efficient.py`
**Environment:** `/workspace/woosung/commercial-dreambench/.venv-qwen-reranker/bin/python` (py3.10, transformers 5.15.1, torch 2.13, torchvision 0.28)
**Date:** 2026-11-07

---

## 1. Change summary (per locked plan)

### 1.1 `DINOv3Evaluator` (section 5, after `DINOEvaluator`)
```python
class DINOv3Evaluator:
    def __init__(self, model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m", device: str = "cuda"):
        from transformers import AutoModel, AutoImageProcessor
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[Init] Loading DINOv3 Model ({model_name}) on {self.device}...")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoImageProcessor.from_pretrained(model_name)

    @torch.inference_mode()
    def compute_similarity_batch(self, ref_crops, sdg_crops) -> List[float]:
        if not ref_crops or not sdg_crops:
            return []
        inputs_ref = self.processor(images=ref_crops, return_tensors="pt").to(self.device)
        inputs_sdg = self.processor(images=sdg_crops, return_tensors="pt").to(self.device)
        out_ref = self.model(**inputs_ref)
        out_sdg = self.model(**inputs_sdg)
        # DINOv3 emits [CLS, register tokens..., patch tokens...]: index 0 is the CLS token.
        ref_cls = F.normalize(out_ref.last_hidden_state[:, 0, :], p=2, dim=-1)
        sdg_cls = F.normalize(out_sdg.last_hidden_state[:, 0, :], p=2, dim=-1)
        sims = (ref_cls * sdg_cls).sum(dim=-1).cpu().tolist()
        return [max(0.0, min(1.0, (s + 1.0) / 2.0)) for s in sims]
```
Mirrors `DINOEvaluator` exactly: same AutoModel/AutoImageProcessor load, same `torch.inference_mode`, same CLS-token indexing, same cosine, same `(s+1)/2` clamp to `[0,1]`.

### 1.2 `DreamSimEvaluator` (section 5)
```python
class DreamSimEvaluator:
    def __init__(self, dreamsim_type: str = "ensemble", device: str = "cuda"):
        from dreamsim import dreamsim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dreamsim_type = dreamsim_type
        print(f"[Init] Loading DreamSim Model ({dreamsim_type}) on {self.device}...")
        self.model, self.preprocess = dreamsim(pretrained=True, dreamsim_type=dreamsim_type, device=self.device)

    @torch.inference_mode()
    def compute_similarity_batch(self, ref_crops, sdg_crops) -> List[float]:
        if not ref_crops or not sdg_crops:
            return []
        ref_batch = torch.cat([self.preprocess(c) for c in ref_crops], dim=0).to(self.device)
        sdg_batch = torch.cat([self.preprocess(c) for c in sdg_crops], dim=0).to(self.device)
        # model(...) returns a distance; use embeddings so that cosine similarity is comparable to CLIP/DINO.
        ref_embed = self.model.embed(ref_batch)
        sdg_embed = self.model.embed(sdg_batch)
        sims = F.cosine_similarity(ref_embed, sdg_embed, dim=-1).cpu().tolist()
        return [max(0.0, min(1.0, (s + 1.0) / 2.0)) for s in sims]
```
`dreamsim()` returns `(model, preprocess)`; `preprocess` yields `[1,3,224,224]` per crop so `torch.cat(dim=0)` builds `[B,3,224,224]`. `model(...)` is **not** used (it returns `1 - cosine_similarity`, i.e. a distance).

### 1.3 `run_bbox_crop_evaluation`
New signature params (after `anchor_cache_dir`):
```python
    dinov3_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
    dreamsim_type: str = "ensemble",
```
Registration (only when requested), placed after `dino`:
```python
    if "dinov3" in clean_metrics:
        evaluators["dinov3"] = DINOv3Evaluator(model_name=dinov3_model)
    if "dreamsim" in clean_metrics:
        evaluators["dreamsim"] = DreamSimEvaluator(dreamsim_type=dreamsim_type)
```
No change to the metric batch loop, the missing-in-SDG penalty block, aggregation, or rating-file writing: both evaluators flow through the existing generic `else` branch (`compute_similarity_batch(ref_crops, sdg_crops)`).

### 1.4 CLI (`parse_args` / `main`)
```python
        choices=["clip", "dino", "dinov3", "dreamsim", "qwen_reranker", "ours",
                 "visual-likert-scale_qwen_reranker", "visual-likert-scale_ref-distorted_qwen_reranker",
                 "visual-likert-scale_crop-distorted_qwen_reranker", "visual-likert-scale_vlm", "none"],
        ...
    parser.add_argument("--dinov3_model", type=str, default="facebook/dinov3-vitb16-pretrain-lvd1689m", ...)
    parser.add_argument("--dreamsim_type", type=str, default="ensemble", ...)
```
`default=["clip", "dino"]` unchanged. `main()` threads both into `run_bbox_crop_evaluation`:
```python
        dinov3_model=args.dinov3_model,
        dreamsim_type=args.dreamsim_type,
```

### 1.5 Environment
`dreamsim` 0.2.1 installed into `.venv-qwen-reranker` (deps: ftfy, open-clip-torch 4.2.1, peft 0.21.2, tiktoken, timm 1.0.31, wcwidth). Note: the venv has no `pip` binary and `python -m pip` is absent, so `uv pip install --python <venv>/bin/python dreamsim` was used.

---

## 2. Verification evidence

### 2.1 Compile gate — PASS
```
$ /workspace/woosung/commercial-dreambench/.venv-qwen-reranker/bin/python -m py_compile \
      scripts/evaluation/evaluate_bbox-crop_efficient.py
COMPILE OK
```

### 2.2 Scratch smoke test — DreamSim PASS, DINOv3 BLOCKED (gated)

Script: `/tmp/opencode/smoke_dreamsim_cpu.py` (2 real crop pairs from
`assets/data/amzn/raw_meta_All_Beauty/B00YE966A6/reference.jpg` vs
`samples/amzn_distorted/flux-klein/original/raw_meta_All_Beauty/B00YE966A6/variation_{1,2}.jpg`, crop box `(400,600,1500,1500)`).

```
$ CUDA_VISIBLE_DEVICES="" .../bin/python -u smoke_dreamsim_cpu.py
DREAMSIM_EMBED_SHAPES (2, 1792) (2, 1792)
DREAMSIM_RAW [0.460454, 0.536795]
DREAMSIM_MAPPED [0.730227, 0.768397]
DREAMSIM_SMOKE_PASS
```
Mapping verified: `(0.460454 + 1)/2 = 0.730227`, `(0.536795 + 1)/2 = 0.768397`. All mapped values are `float` in `[0,1]`.

DINOv3 (GPU run → OOM from concurrent processes; CPU probe → clean gated error):
```
$ .../bin/python -u dinov3_access_probe.py
[Init] Loading DINOv3 Model (facebook/dinov3-vitb16-pretrain-lvd1689m) on cpu...
DINOV3_INIT_ERROR: OSError: You are trying to access a gated repo.
Make sure to have access to it at https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m.
403 Client Error. (Request ID: Root=1-6aee080d-4aca0b037855a2f541eb8975;bb26388b-aa73-4cc3-96ef-3ac462f1d230)

Cannot access gated repo for url https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/resolve/main/config.json.
Access to model facebook/dinov3-vitb16-pretrain-lvd1689m is restricted and you are not in the authorized list.
Visit https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m to ask for access.
```
`AutoModel.from_pretrained` / `AutoImageProcessor.from_pretrained` metadata itself is public (`model_info` returns `gated=False`), only file download is gated.

### 2.3 Pipeline dry-run

**Run A (all four metrics, cache-served):** exits 1 at DINOv3 init with the gated 403 above. Proves the cache serves every bbox (no 32B detector engine initialized — no `[Engine]` line in the log) and that registration order is clip → dino → dinov3 → dreamsim.

**Run B (clip + dino + dreamsim) — PASS.** Both GPUs are 100% occupied by unrelated processes (`983854` holds 76.59 GiB on GPU 0), so `CUDA_VISIBLE_DEVICES=""` forces the existing CPU fallback. Command:

```
$ cd /workspace/woosung/commercial-dreambench
$ CUDA_VISIBLE_DEVICES="" .venv-qwen-reranker/bin/python scripts/evaluation/evaluate_bbox-crop_efficient.py \
    --metrics clip dino dreamsim \
    --category raw_meta_All_Beauty --asin B00YE966A6 \
    --ref_dir assets/data/amzn \
    --sdg_dir samples/amzn_distorted/flux-klein/original \
    --rubrics_dir assets/rubrics/amzn \
    --cache_file outputs/bbox_crop_eval/amzn_distorted/flux-klein/bbox_detections_cache.json \
    --output_dir /tmp/opencode/dryrun_output \
    --rating_dir /tmp/opencode/dryrun_rating
```
Output:
```
[Cache] Loaded 7542 cached detections from outputs/bbox_crop_eval/amzn_distorted/flux-klein/bbox_detections_cache.json
[Step 1/3] Indexing unique detection tasks across 2 image pairs...
[Init] Loading CLIP Model (openai/clip-vit-base-patch32) on cpu...
[Init] Loading DINOv2 Model (facebook/dinov2-base) on cpu...
[Init] Loading DreamSim Model (ensemble) on cpu...
[Step 2/3] Pairing rubric bounding boxes...
[Step 3/3] Evaluating metrics across 24 crop pairs (24 valid detections)...
[Detailed] Saved CLIP detailed diagnostics (2 pairs) to: /tmp/opencode/dryrun_output/evaluation_results_clip.json
[Rating] Saved CLIP rating results (2 total entries) to: /tmp/opencode/dryrun_rating/clip_bbox-crop_results.json
[Detailed] Saved DINO detailed diagnostics (2 pairs) to: .../evaluation_results_dino.json
[Rating] Saved DINO rating results ... to: .../dino_bbox-crop_results.json
[Detailed] Saved DREAMSIM detailed diagnostics (2 pairs) to: .../evaluation_results_dreamsim.json
[Rating] Saved DREAMSIM rating results (2 total entries) to: .../dreamsim_bbox-crop_results.json
New Batch [CLIP     ]: Mean Score = 0.9281
New Batch [DINO     ]: Mean Score = 0.8203
New Batch [DREAMSIM ]: Mean Score = 0.8692
EXIT=0
```
Scratch rating dir contents (`dreamsim_bbox-crop_results.json` created, flat `{key: score}` format identical to clip/dino):
```json
{
    "raw_meta_All_Beauty_B00YE966A6_variation_1": 0.866756,
    "raw_meta_All_Beauty_B00YE966A6_variation_2": 0.871643
}
```
clip `0.92944 / 0.926703`; dino `0.817342 / 0.823213`.

**Clip/DINO regression vs the pre-existing committed run** (`outputs/bbox_crop_eval/amzn_distorted/flux-klein/original/evaluation_results_clip.json`, 12 rubrics × 2 variations): identical modulo float noise from CPU vs GPU kernels —
| rubric | existing (GPU) | this run (CPU) |
|---|---|---|
| silver cylindrical perfume bottle body | 0.8690861 | 0.8691557 |
| transparent plastic spray nozzle cap | 0.9163911 | 0.9165167 |
| black spray actuator nozzle | 0.9293281 | 0.9293245 |
| … | … | … |
| pair mean (var_1) | 0.9294562 | 0.9294395 |

**Run C (missing-in-SDG penalty) — PASS.** Same command with `--asin B076VX3GJ2` (one of its 15 rubrics has no SDG bbox in cache). 30 registry entries, 29 valid → penalty applied to exactly the missing one, for the new metric too:
```
[Step 3/3] Evaluating metrics across 30 crop pairs (29 valid detections)...
MISSING: 200g (7.05 oz) weight label | score {'dreamsim': 0.0} | status Very Poor (Missing)
```
`dreamsim_bbox-crop_results.json` = `{"..._variation_1": 0.796358, "..._variation_3": 0.860995}` — matches clip/dino format exactly.

**ASIN coverage rationale:** reference images live at `assets/data/amzn/<cat>/<asin>/reference.jpg` and SDG at `samples/amzn_distorted/flux-klein/original/<cat>/<asin>/variation_*.jpg`; cache keys are md5(relpath + "_" + sorted rubric titles). `raw_meta_All_Beauty/B00YE966A6` has ref + variation_1 + variation_2 fully cached (12 rubrics each), so no uncached task exists and `VLMDetector._init_engine()` is never called. No 32B VLM was downloaded or loaded.

### 2.4 Default `--metrics` unchanged
```
$ .../bin/python -c "parse_args().metrics"   # no args
['clip', 'dino']
```
Identical to the pre-change script.

---

## 3. Blocker (requires user action)

`facebook/dinov3-vitb16-pretrain-lvd1689m` is **GATED on HuggingFace** and the local HF token (`~/.cache/huggingface/token`, `HF_HOME=/workspace/hf_cache`) has not accepted the repo license. Every download returns:

```
httpx.HTTPStatusError: Client error '403 Forbidden' for url
'https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/resolve/main/config.json'
huggingface_hub.errors.GatedRepoError: 403 Client Error.
Cannot access gated repo for url https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/resolve/main/config.json.
Access to model facebook/dinov3-vitb16-pretrain-lvd1689m is restricted and you are not in the authorized list.
```

Per the task's instruction I did **not** work around it. **The user must accept the DINOv3 license once at https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m with the same account that owns the token.** After that, `DINOv3Evaluator` loads with no code change (verified only that the exception surfaces from `AutoModel.from_pretrained`, which is the expected call). Everything else in the plan is implemented and verified.

---

## 4. Out of scope / untouched

- No edits to any other script, bbox detection logic, bbox cache parsing, `get_metric_output_tag`, `filter_missing_eval_targets`, `check_eval_targets_completed`, aggregation math, or rating-file writing.
- Repo writes: only `scripts/evaluation/evaluate_bbox-crop_efficient.py`. All scratch artifacts under `/tmp/opencode/`. Other files shown as dirty by `git status` were already modified before this session and were left alone.
- Nothing committed or pushed.
