# Runtime benchmark of evaluation methods

Benchmark: `bench_runtime.py` — per-pair latency of CLIP, DINO, Qwen3-VL-Embedding-8B,
DreamBench++, VIEScore, Keypoint, VSM, and bbox-crop_efficient on an identical pair set.

## Methodology (paper-ready)

1. **Shared pair manifest.** 100 (reference, generated) pairs drawn from the eval
   samples with a fixed seed (`--seed 42`), stratified proportionally across the 24
   category strata (largest-remainder allocation), one generated image per subject.
   The manifest is written to `logs/benchmark/runtime/pairs_manifest.json` and reused
   verbatim across methods/methods' environments.
2. **Production code paths.** Each method's runner reuses the exact model class and
   entry point of its production eval script (`eval_clip.py`, `eval_dino.py`,
   `eval_qwen_embedding.py`, `eval_dreambench_plus_efficient.py`,
   `eval_viescore_efficient.py`, `eval_AKI.py`, `eval_vsm.py`,
   `evaluate_bbox-crop_efficient.py`). What is timed is the deployed evaluation
   pipeline, including per-method optimizations ("efficiency" variants), at batch=1.
3. **Cost separation.** One-time model load is timed and reported separately
   (`load_s`); per-pair latency excludes it.
4. **Warm-up.** The first 3 manifest pairs are scored untracked (`--warmup 3`);
   then every manifest pair is timed once with `torch.cuda.synchronize()` +
   `time.perf_counter()`.
5. **Per-pair = full pipeline from scratch**: image loading + preprocessing +
   scoring, with **no cross-pair caching** (VLM detection cache cleared per pair,
   masks built without cache, reference embeddings recomputed). This is the common
   denominator across methods; report it in the caption.
6. **Hardware.** Run each method sequentially, one per process, pinned to a single
   GPU (`CUDA_VISIBLE_DEVICES`) — never concurrently.

## Outputs (`logs/benchmark/runtime/`)

- `pairs_manifest.json` — the shared pairs.
- `runtime_results_<stamp>.json` — raw per-pair timings + scores per method.
- `summary.csv` / `summary.md` — one row per method: load time, n, mean / median /
  p95 / std / 95% CI of per-pair latency (ms), errors, and projected total hours for
  the full pair pool.
- `fig_runtime.pdf` / `.png` — log-scale bar chart of median per-pair latency.

## Running

```bash
# all three report passes, sequential, one method per process
bash scripts/evaluation/run_runtime_benchmark.sh 1            # GPU index

# just the batched-total passes (per-pair pass already collected)
PASSES=batched,batched-cached bash scripts/evaluation/run_runtime_benchmark.sh 1

# single run for debugging
CUDA_VISIBLE_DEVICES=1 python3 scripts/evaluation/bench_runtime.py \
  --samples_dir samples/amzn/noised-1.0x_masked-dino-adaptive_height-ratio-1.0_timestep-10 \
  --methods clip,dino --timing_mode batched --n_pairs 100 --seed 42

# sanity checks
python3 scripts/evaluation/bench_runtime.py --manifest_only   # pairs, no models
CUDA_VISIBLE_DEVICES=1 scripts/image-similarity/.venv-CLIP-DINO/bin/python \
  scripts/evaluation/bench_runtime.py --smoke 5 --no_plot --out_dir /tmp/opencode/runtime_bench
```

### Two report modes (`--timing_mode`)

- **`perpair`** (default): torch-synchronized batch=1 latency per pair — median/p95/CI.
  The fair "responsiveness" number.
- **`batched`**: one contiguous production-style pass over all N pairs using each
  method's production batching — VIEScore/DreamBench++ chunk through vLLM at
  `batch_size=8` (`--vlm_batch_size`), bbox-crop batched detection + chunked crop
  judging at `batch_size=128` (`--det_batch_size`); embedding/keypoint/vsm methods
  run their natural sequential loop. Reports `total_s` = wall time to evaluate all
  N pairs (model load excluded) + `mean (ms/pair)` = total/N. This is the
  "runtime to evaluate the benchmark" number.

### Per-method production environments

The driver maps each method to its repo venv (overridable via
`ENV_CLIP_DINO`, `ENV_QWEN_EMB`, `ENV_VLLM`, `ENV_AKI`, `ENV_MTG`):
clip/dino → `scripts/image-similarity/.venv-CLIP-DINO`, qwen3-embedding →
`.venv-qwen-reranker`, dreambench_pp/viescore/bbox-crop → `.venv-vllm` (vLLM,
production backend), keypoint → `.venv-AKI` (omniglue), vsm → `.venv-mtg`.

### Environment notes

- Heavy VLM-based methods (`viescore`, `dreambench_pp`, `bbox-crop`) expect
  vLLM + Qwen3-VL weights in their eval env (`requirements_eval.txt` /
  `requirements_vllm.txt`); they fall back to HF batch-1 inference when vLLM is
  absent (`--backend transformers` forces it; vLLM batch-1 of this size ≈ HF).
- `qwen3-embedding` needs `requirements_qwen-embedding.txt`.
- `keypoint` needs the `omniglue` package + `models/{og_export,sp_v6,dinov2_vitb14_pretrain.pth}`
  (paths overridable via `--og_export/--sp_export/--dino_export`).
- `vsm` needs the Mind-the-Glitch repo (`--mtg_repo`, default `<root>/mind-the-glitch`)
  with CleanDIFT + GroundingDINO + SAM aux models; MTG weights auto-download from HF
  (`abdo-eldesokey/mind-the-glitch`).
- Methods missing an env fail cleanly per-method; the rest continue.

## Reading the numbers

- Use **median** (heavy-tailed VLM generation) + **p95** for tails; mean ± 95% CI is
  also reported. Log-scale the plotted axis — embedding metrics (~50 ms) and VLM
  metrics (seconds) otherwise can't coexist on one chart.
- `load_s` matters once per evaluation run and is dominated by the 32B VLM
  backends; report it as a footnote, not inside per-pair latency.
- `projected_total_h` = load + mean × pool size (466 pairs for the noised-1.0x
  variant) — use it to contextualize what full-benchmark evaluation would cost.
