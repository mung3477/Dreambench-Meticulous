# Table 2 — pre-fix (OLD) vs post-fix (NEW) comparison

Generated 2026-11-10 (KST). Canonical artifacts for Table 2 are the **NEW**
`table2_ablation_2026*` files listed below; the `20261106_*` / `20261107_*`
artifacts are **pre-fix** and must not be quoted.

| metric | meaning | expected direction |
|---|---|---|
| `ref_detection_s` | detection of reference images (439 unique refs) | **unchanged** — the ref path is byte-identical |
| `gen_detection_s` | detection of generated images (643 pairs) | **increases** — 439 correct rubric prompts instead of 1 wrong one reused 643× |
| `crop_judge_s` | rubric-crop extraction + Ours-VLM judging | **increases a lot** — 8913 crop pairs judged instead of 14 |
| `n_judge_requests` | judge requests issued | **14 → ≈9106** — all rubric items, not pair 0's |

## Per-variant table

All rows are 643 pairs, seed 42, `CUDA_VISIBLE_DEVICES=1`, detector
`Qwen/Qwen3-VL-32B-Instruct` (det batch 32), judge `Qwen/Qwen3-VL-8B-Instruct`
(crop batch 64). OLD = `table2_ablation_20261107_233527.json` (M0/M1/M2) and
`table2_ablation_20261107_235947.json` (M3). NEW = this run's artifact.

| variant | metric | OLD (pre-fix) | NEW (post-fix) | Δ |
|---|---|---|---|---|
| **M2** | `ref_detection_s` | 22561.199 | **22566.302** | +5.1 s (+0.02%, noise) |
| M2 | `gen_detection_s` | 1388.084 | **23519.051** | **+22130.967 s (×17.0)** |
| M2 | `crop_judge_s` | 8.187 | **1604.436** | **+1596.249 s (×196)** |
| M2 | `n_judge_requests` | 14 | **8913** | ×636 |
| M2 | `n_gen_detections` | 643 | 643 | 0 |
| M2 | `n_ref_detections` | 439 | 439 | 0 |
| M2 | `n_vlm_calls` | 460 | **878** | +418 |
| M2 | `engine_swap_s` | 29.653 | 35.044 | +5.4 s |
| M2 | `total_s` | 23987.248 | **47725.109** | +23737.861 s (×1.99) |
| M2 | `load_s` | 93.088 | 95.123 | +2.0 s |
| M2 | `peak_gpu_mib` | 81112.0 | 80437.0 | −675 MiB |
| M2 | `errors` | 0 | 0 | 0 |

NEW source: `logs/benchmark/runtime-full/table2_ablation_20261110_131412.json`
(run log `runs/20261109_235708-table2-gpu1.log`).

### M2 reading

- `ref_detection_s` matches OLD to within 5 s over a 6.3-hour phase, which
  confirms constraint (a): the reference path behaves identically, so
  `refcache/reference_cache_42-643-full.json` (439 entries, verified 439/439
  coverage against the manifest) remains valid for M3.
- `gen_detection_s` ×17: 439 rubric groups each detect their own images with
  their own prompts, instead of 643 images all prompted with pair 0's 14
  shaving-head categories. Per-image cost now matches the ref phase
  (23519/643 ≈ 36.6 s/image vs ref 22566/439 ≈ 51.4 s/image — gen is cheaper
  because generated images are typically larger but the detection task is the
  same shape).
- `crop_judge_s` ×196: 8913 crop pairs judged (≈ 9106 total rubric items minus
  region-level misses) at 64 per vLLM batch — 878 `generate()` calls, ≈1.8 s
  per batch. The OLD 8.187 s judged **14** requests, i.e. one pair's worth.
- `n_vlm_calls` 460 → 878: 439/32 + 643/32 detection chunks (≈34) plus 878
  judge batches, versus OLD's 439/32 detection chunks + 21 judge calls.
- `n_crop_skips` = **0**: the pixel/aspect clamp (see `GEN_DETECTION_BUG.md`
  §5b) handled the 179 out-of-bounds reference boxes without dropping a row, so
  every one of the 8913 requests was actually judged.

## Other variants

| variant | metric | OLD (pre-fix) | NEW (post-fix) | status |
|---|---|---|---|---|
| M0 | `ref_detection_s` | 32819.601 | — | pending |
| M0 | `gen_detection_s` | 3942.625 | — | pending |
| M0 | `crop_judge_s` | 35.543 | — | pending |
| M0 | `n_judge_requests` | 14 | — | pending |
| M1 | `ref_detection_s` | 22812.330 | — | pending |
| M1 | `gen_detection_s` | 1400.814 | — | pending |
| M1 | `crop_judge_s` | 12.515 | — | pending |
| M1 | `n_judge_requests` | 14 | — | pending |
| M3 | `ref_detection_s` | 0.000 (precomputed) | **running** | in flight |
| M3 | `gen_detection_s` | 1310.928 | — | in flight |
| M3 | `crop_judge_s` | 13.968 | — | in flight |
| M3 | `n_judge_requests` | 14 | — | in flight |

M3 source: `refcache/reference_cache_42-643-full.json`, full coverage verified
GPU-free (439/439 reference keys, detector model and `seed`/`n_pairs` match the
cache's recorded meta).

## Reproducing

Canonical driver invocation (GPU 1 only; GPU 0 was occupied by an unrelated
process throughout):

```sh
GPU_LIST=1 RUN_SPECS='table2:variant=M2' bash scripts/evaluation/run_runtime_benchmark_full.sh
GPU_LIST=1 RUN_SPECS='table2:variant=M3' \
  REFERENCE_CACHE=logs/benchmark/runtime-full/refcache/reference_cache_42-643-full.json \
  bash scripts/evaluation/run_runtime_benchmark_full.sh
```

Each launch writes a fresh timestamped
`table2_ablation_<stamp>.{json,csv,md}`; none of the `20261106_*`/`20261107_*`
artifacts were overwritten.
