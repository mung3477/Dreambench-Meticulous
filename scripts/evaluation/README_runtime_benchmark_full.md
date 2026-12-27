# Whole-benchmark runtime & peak-GPU-memory benchmark

Driver: `bench_runtime_full.py` (three experiments) · `run_runtime_benchmark_full.sh`
(host layout). Companion to [`README_runtime_benchmark.md`](README_runtime_benchmark.md),
which measures **per-pair latency**; this one measures **what a whole-benchmark
run costs** and where that cost comes from.

Everything lands in `logs/benchmark/runtime-full/`. No production `rating/`
directory is written, and no existing script is modified.

## The three experiments

| Task | Question | Rows |
|---|---|---|
| `table1` | How long does each evaluation method take over the **entire** pair pool? | 6 methods |
| `table2` | Which MetMag optimizations pay off, and by how much? | 4 MetMag variants (M0–M3) |
| `table3` | How much does reference reuse buy as reference diversity shrinks? | 6 compositions × 2 variants |

### Table 1 — Runtime comparison

All **643** `(reference, generated)` pairs of `samples/amzn/original` (pool
size 643, 439 subjects, 25 categories), one contiguous production-batched pass
per method:

| Method | Production implementation | Model | Batch |
|---|---|---|---|
| `clip` | `eval_clip.py` | `openai/clip-vit-base-patch32` | 1 (embedding loop) |
| `dino` | `eval_dino.py` | `facebook/dinov2-base` | 1 (embedding loop) |
| `dreambench_pp` (DreamBench++) | `eval_dreambench_plus_efficient.py` | `Qwen/Qwen3-VL-8B-Instruct` | `--vlm_batch_size 8` |
| `viescore` | `eval_viescore_efficient.py` | `Qwen/Qwen3-VL-8B-Instruct` | `--vlm_batch_size 8` |
| `keypoint` | `eval_AKI.py` (OmniGlue) | `models/{og_export,sp_v6,dinov2_vitb14}` | 1 (sequential pairs) |
| `metmag` (MetMag) | `evaluate_bbox-crop_efficient.py` | detector `Qwen/Qwen3-VL-32B-Instruct` + judge `Qwen/Qwen3-VL-8B-Instruct` | `--det_batch_size 32`, `--crop_batch_size 64` |

MetMag is the deployed bbox-crop pipeline: batched vLLM rubric-object detection,
rubric-box matching, context-crop extraction, then chunked Ours-VLM judging, with
**in-run reference-detection reuse** (the M2 policy of Table 2). Every method
reuses the production model classes through `bench_runtime.py`, so what is timed
is the deployed pipeline, not a reimplementation.

Reported per method: `load_s` (model construction, timed separately and excluded
from all other numbers), `total_s` (wall clock of the pass), `mean_s_per_pair`,
`peak_gpu_mib`, `projected_total_h`, `errors`.

### Table 2 — MetMag optimization ablation

Same pair set as Table 1 (default `--n_pairs 643`, seed 42; production
three-phase pipeline: batched detection → rubric-crop matching → chunked
Ours-VLM judging). Four configurations:

| Variant | Detection batch | Judge batch | Reference detection | Cache policy |
|---|---|---|---|---|
| `M0` | 1 (vLLM batch-1) | 1 (batch-1) | once **per pair** | none — no reuse anywhere |
| `M1` | `--det_batch_size` (32) | `--crop_batch_size` (64) | once per pair | no in-run reuse |
| `M2` | 32 | 64 | once **per unique reference** | in-memory (deployed policy) |
| `M3` | 32 | 64 | loaded from a precomputed JSON cache | precomputed references |

`M0` is the naive baseline: one vLLM request per image *and* one judge request
per crop, i.e. what a straightforward integration looks like. `M1` is what
batching alone buys. `M2` adds reference-detection reuse — each unique reference
image is detected once for the whole run instead of once per pair, which is the
deployed behaviour when the persistent bbox cache is warm. `M3` takes that
reference work out of the measured run entirely (load the cache an `M2` run
wrote with `--emit_reference_cache`, then pass `--reference_cache <file>`).

**M3 fails loudly rather than degrading.** M3's whole claim is that reference
detection is free for this run, so the cache must supply boxes for **every**
reference in the pair set. Anything less is a fatal `RuntimeError` naming the
cause and the shortfall:

| Rejected | Why it cannot be used |
|---|---|
| no `--reference_cache` | M3 has nothing to load |
| file missing / unreadable / no `boxes` map | not an M2-produced cache |
| cache built by a *different* detector model | boxes are not comparable |
| `meta.seed` / `meta.n_pairs` differ from this run | the pair set is different |
| **any** coverage shortfall — including partial | uncovered references would be judged against whole images |

That last row is the important one: partial coverage is rejected exactly like zero
coverage, because `_ref_boxes_for` returning `[]` makes `run()` record
`ref_box=None` and `_crop_judge` score the *whole reference image*, while the row
would still report `ref_detection_s = 0.0` and `errors = 0` — a plausible-looking,
wrong number. `_ref_boxes_for` additionally raises if a reference key is missing
for any other reason, so there is no silent whole-image fallback.

Because the default sweep includes M3, the driver handles the cache itself: it
stores the M2-emitted cache at a **settings-keyed** path
(`refcache/reference_cache_<seed>-<n_pairs>-<smoke|full>.json`) so a cache left
over from a different seed / pair count / `--smoke` is never picked up as if it
belonged to the current run. M3 is also launched as its **own** Python process,
separate from the M0/M1/M2 pass of the same spec, so a cache problem can only
ever cost the M3 row — `M0`, `M1` and `M2` need no cache and always run.

Reported per variant: `ref_detection_s`, `gen_detection_s`, `crop_judge_s`,
`engine_swap_s` (zero unless detector and judge are different models — see
*One engine at a time* below), `total_s` (all phases plus
registry/aggregation), `load_s` (excluded from every phase), `peak_gpu_mib`,
`errors`, plus **request counts** (`ref det req`, `gen det req`, `judge req`)
so a speedup is attributable rather than anecdotal: M1 issues one
reference-detection request per pair, M2 one per unique reference, M3 none.
`vlm calls` counts the actual vLLM `generate()` invocations, which is the
batching metric that makes batched variants comparable with batch-1 M0.

### Table 3 — Reference reuse analysis

Six compositions, **100 pairs each**, differing only in how many distinct
reference images appear:

| Unique references | 100 | 90 | 80 | 70 | 60 | 50 |
|---|---|---|---|---|---|---|
| Pairs | 100 | 100 | 100 | 100 | 100 | 100 |

`M1` (no reuse) is compared against `M2` (in-run reference reuse) on every
composition. The **average rubric item count per pair is held fixed** across all
six compositions: the subject draw for each composition is rubric-balanced so
that `Σ len(rubrics) · (pairs / unique_refs)` matches the full-pool mean
(achieved, pair-weighted — the number the table reports — **14.17 … 14.35
items/pair, a 1.3 % spread**; the subject-weighted mean is 14.28–14.30 because
each reference is reused 1–3× unequally). That spread is small enough that
`crop_judge_s` is comparable across rows and the speedup comes only from
reference reuse; the per-row `rubric_items` column is reported so a reader can
check it.

Sampling per composition: pick `unique_refs` subjects (proportionally across
categories, then topped up with the subjects that carry the most generated
variants so `n_pairs` is always reachable), emit one pair per reference first,
then top up with that reference's further generated images. The 100/90/80/70/60/50
row set is `REUSE_COMPOSITIONS`; `--reuse_comps 4:10` replaces it wholesale.

Reported per row: `unique_refs`, `pairs`, `rubric_items`, `M1/M2` × (`refs`,
`distinct_refs`, `total_s`, `ref_s`, `gen_s`, `judge_s`, `swap_s`,
`ref_reqs`, `gen_reqs`, `judge_reqs`), `speedup` = M1 total / M2 total.
`ref_reqs` vs `pairs` is the direct measure of the reuse being tested:
M1 ≈ `pairs`, M2 = `unique_refs`.

## GPU utilization

| Env | Engine | `gpu_memory_utilization` | `tensor_parallel_size` | `max_model_len` | `limit_mm_per_prompt` |
|---|---|---|---|---|---|
| `.venv-vllm` | vLLM 0.19.1 | 0.85 detector → auto-escalated (below) | **1** (pinned, TP never used) | 16384 | `{"image": 2}` |
| `scripts/image-similarity/.venv-CLIP-DINO` | transformers (CLIP/DINOv2) | default caches | 1 | – | – |
| `.venv-AKI` | OmniGlue (SuperPoint + DINOv2) | – | 1 | – | – |

- **Two GPUs, one run per GPU.** The sweep splits `RUN_SPECS` across `GPU_LIST`
  (`0 1` by default on the 2×A100 80 GB host); at most one Python process is on
  a GPU at a time, so no two workers contend for the same device. No process
  uses tensor parallelism — `--tensor_parallel_size` accepts only `1` and the
  driver also refuses any other value.
- **Core pinning.** Each worker is launched under
  `taskset -c <disjoint core set>` (`CORE_BASE=0`, `CORE_STRIDE=nproc/4` by
  default, so worker 0 gets cores 0-7 and worker 1 gets cores 8-15 on this
  32-core host), so image decode, PIL upsampling and JSON parsing of one worker
  never runs on the other's cores.
- **HF offline.** `HF_HUB_OFFLINE=1` — all weights
  (`Qwen3-VL-{32B,8B}-Instruct`, `clip-vit-base-patch32`, `facebook/dinov2-base`,
  OmniGlue exports) are already in `$HF_HOME`, and blocking on a network check
  would inflate `load_s`.
- **One engine at a time (measured constraint).** MetMag pairs a 32B detector
  with an 8B judge. The 32B checkpoint needs ~63 GiB, so at any
  `gpu_memory_utilization` that leaves it a working KV cache the 80 GiB card is
  full and vLLM refuses the second engine outright. The deployed single-GPU
  path is therefore **sequential**: build the detector engine → run the
  detection phases → release it (`del`; `gc.collect`; `torch.cuda.empty_cache`,
  measured to drop the card back to ~440 MiB) → build the judge engine → run
  the judging phase. That release + reload is reported as its own phase,
  `engine_swap_s`, so its cost is visible rather than hidden in
  `crop_judge_s`. Peak GPU memory is the max over the two engines' phases,
  recorded by the `nvidia-smi` poller.
- A 32B detector at `max_model_len=16384` only leaves ~2 GiB of KV cache at
  `gpu_memory_utilization=0.85`, below vLLM's floor for a single request, so the
  engine refuses to start. The requested utilization / `max_model_len` pair is
  retried (0.85→0.95, then a shorter context) until the engine starts, and the
  values actually used are recorded in the **results** JSON under
  `results.<variant>.impl.engine_config` — never a silently changed config.

## Phase timings and peak GPU memory

- **Model load is timed separately** (`load_s`) and excluded from `total_s` and
  from every Table 2 phase. It is dominated by the 32B detector and by the vLLM
  engine bootstrap.
- **Peak GPU memory is measured by polling `nvidia-smi -i <gpu>
  --query-gpu=memory.used` every 0.2 s** (`--gpu_mem_interval`) for the whole
  process, not only the scored pass. Polling is used instead of
  `torch.cuda.max_memory_allocated()` because it reports what the device actually
  holds (weights + activations + fragmentation + the driver-side context), which
  is the number that matters when sizing a GPU, and it keeps every method on one
  scale. `torch.cuda.max_memory_reserved()` is additionally recorded per phase as
  `torch_allocator_peak_mib` for cross-checking. Restricting the query with `-i`
  keeps a concurrently running peer on the *other* GPU out of the sample.
- **Warm-up.** The first `--warmup` pairs are scored untracked; only after that
  are measurements taken (vLLM engine bootstrap, CUDA graph capture and cuBLAS
  handle creation otherwise land in the first pair).
- **Reproducibility.** Every random draw uses `--seed` (42). Manifests are
  written to `manifest_<tag>.json` and reused verbatim whenever
  `(tag, samples_dir, n_pairs, seed, max_per_subject, unique_refs)` all match, so
  a rerun — even weeks later, in a different process — measures the exact same
  pairs. Decoding is greedy (`temperature=0.0`, `seed=42` given to the vLLM
  `SamplingParams`), so scores are reproducible too.

## Running

```bash
# full sweep, both GPUs, one worker per GPU
bash scripts/evaluation/run_runtime_benchmark_full.sh

# smoke: 5 pairs per method, sanity check (no plots)
bash scripts/evaluation/run_runtime_benchmark_full.sh --smoke 5

# single GPU, sequential
N_GPU=1 GPU_LIST=0 bash scripts/evaluation/run_runtime_benchmark_full.sh

# one experiment
RUN_SPECS=table2 bash scripts/evaluation/run_runtime_benchmark_full.sh

# selected methods / variants / compositions (';' separates specs, commas stay
# inside a value)
RUN_SPECS="table1:methods=clip,dino" bash scripts/evaluation/run_runtime_benchmark_full.sh
RUN_SPECS="table2:variant=M1,M2" bash scripts/evaluation/run_runtime_benchmark_full.sh
RUN_SPECS="table3:n_pairs=100" bash scripts/evaluation/run_runtime_benchmark_full.sh
# the same via CLI flags
bash scripts/evaluation/run_runtime_benchmark_full.sh --specs 'table1:methods=metmag;table2:variant=M2'

# M3 (precomputed references) needs a cache. The driver runs an M2 producer pass
# itself when a table2 spec asks for M3 and no cache matches the current
# (seed, pairs, smoke) settings; point it at a specific file, or turn the
# automation off, with:
bash scripts/evaluation/run_runtime_benchmark_full.sh --reference-cache /path/cache.json --specs table2:variant=M3
bash scripts/evaluation/run_runtime_benchmark_full.sh --no-auto-refcache --specs table2:variant=M3
# standalone two-step invocation (the settings-keyed path is what the driver reads)
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py \
  --task table2 --variant M2 --emit_reference_cache
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py \
  --task table2 --variant M3 \
  --reference_cache logs/benchmark/runtime-full/refcache/reference_cache_42-643-full.json

# manifest-only (no models) sanity check
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 --manifest_only

# different reuse compositions (unique_refs:pairs, comma separated)
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 \
  --reuse_comps 100:100,50:100

# a composition with an explicit seed ('unique:pairs:seed') — reproduces an
# existing row's exact pair set, e.g. the 70-refs row of the full sweep
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 \
  --reuse_comps 70:100:45 --variant M1 --gpu 1

# a composition at a seed the sweep did not use — note 50:100 resolves to
# seed 42, while the sweep's 50-refs row used seed 47, so this builds
# manifest_reuse-50-100-s42.json instead of rebuilding manifest_reuse-50-100.json
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 \
  --reuse_comps 50:100 --variant M1 --gpu 1

# single method, debug
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py \
  --task table1 --methods metmag --smoke 5 --warmup 1
```

### Selected-variant and engine-flag runs

`--variant` accepts `M1`/`M2` for `table3` too, so a rerun measures only the
variant whose row is missing instead of both. The CSV columns of the
unmeasured variant stay blank, so the output schema is unchanged.

```bash
# only the M1 column of a composition
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 \
  --reuse_comps 50:100 --variant M1 --gpu 1

# the same with the detector engine's vLLM prefix caching forced off;
# `DETECTOR_PREFIX_CACHING=off` is the equivalent environment toggle
.venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py --task table3 \
  --reuse_comps 50:100 --variant M1 \
  --detector_prefix_caching off --gpu 1
```

`--detector_prefix_caching on|off` pins the detector engine's
`enable_prefix_caching`; the resolved value is recorded in the artifact
(`<variant>_prefix_caching` per row, plus `results[].impl.prefix_caching_ab`
and the detector's own engine config), so a reader can tell which engine
setting produced each row. Leaving it empty keeps the vLLM default — that is
what the Table 1/2/3 runs before 2026-11-08 used.

`run_runtime_benchmark_full.sh` passes specs through as fixed `key=value`
arguments and does **not** understand `reuse_comps`, `detector_prefix_caching`,
or a `table3` `variant`. Drive those with the raw entry point above and the
`.venv-vllm` interpreter.

### Backfill / merge helpers

| Script | Use |
|---|---|
| `backfill_table1_rows.py` | merge missing Table 1 rows — `metmag` from a Table 2 M2 row, `keypoint` from a `.venv-AKI` process — into the canonical row set, keeping the rows that were measured |
| `merge_table3_rows.py` | fold a partial Table 3 rerun (one composition/variant) into the canonical row set, cell by cell |
| `compare_prefix_caching_ab.py` | compare two Table 3 legs run with different detector prefix-caching settings |
| `summarize_benchmark_tables.py` | build the combined Table 1/2/3 summary with each row's engine setting and provenance |

```bash
python scripts/evaluation/backfill_table1_rows.py \
  --table1 logs/benchmark/runtime-full/table1_runtime_<stamp>.json \
  --table2 logs/benchmark/runtime-full/table2_ablation_<stamp>.json \
  --keypoint logs/benchmark/runtime-full/table1_runtime_<stamp>.json

python scripts/evaluation/merge_table3_rows.py \
  --base logs/benchmark/runtime-full/table3_reference_reuse_<stamp>.json \
  --rerun logs/benchmark/runtime-full/table3_reference_reuse_<stamp>.json

python scripts/evaluation/compare_prefix_caching_ab.py \
  --leg-a logs/benchmark/runtime-full/table3_reference_reuse_<stamp>.json \
  --leg-b logs/benchmark/runtime-full/table3_reference_reuse_<stamp>.json
```

## Outputs (`logs/benchmark/runtime-full/`)

```
manifest_table1.json                 643 pairs, seed 42 (table1's manifest)
manifest_table2.json                 table2's manifest — same pairs by determinism
manifest_reuse-{100,90,…}-<pairs>.json   the Table 3 compositions
table1_runtime_<stamp>.json/.csv/.md   Table 1 raw + summary (per method)
table2_ablation_<stamp>.json/.csv/.md  Table 2 raw + summary (per variant)
table3_reference_reuse_<stamp>.json/.csv/.md   Table 3 raw + summary
refcache/reference_cache_<stamp>.json  detector boxes, written by M2 for M3
refcache/reference_cache_<seed>-<n_pairs>-<smoke|full>.json
                                     settings-keyed copy the driver reuses; the
                                     key is part of the filename so a cache from
                                     other settings can never be picked up
runs/<stamp>-<task>-gpu<N>.log         one log per worker process
```

table1 and table2 each build their own manifest file (`manifest_<task>.json`);
they hold identical pairs because both are drawn with the same seed from the
same pool, not because one file is shared.

Every **results** JSON carries the `pair_id` list it measured, the `impl` block
(batch sizes, models, `tensor_parallel_size`, `gpu_memory_utilization`, the vLLM
engine settings actually used after any headroom retry under `engine_config`),
and per-phase `peak_mib` / `mean_mib` / `samples` from the `nvidia-smi` poller.
Manifest files themselves hold only `meta` + `pairs`. Per-pair scores stay in
memory only — this benchmark is about cost, and writing them would turn a timing
run into an evaluation run.

## Reading the numbers

- `total_s` is the wall clock of **one contiguous whole-manifest pass**, model
  load excluded — the "runtime to evaluate the benchmark" number. Compare
  methods on it, not on `mean_s_per_pair` (which differs from the per-pair
  median in `bench_runtime.py` because batching amortizes per-request overhead).

### Verified smoke runs on this host (2×A100 80 GB, 32 cores)

| Task | Method / variant | load (s) | total (s) | phases (s) | peak GPU (MiB) |
|---|---|---|---|---|---|
| table1 | `dino` | 2.7 | 0.8 | – | 917 |
| table1 | `keypoint` | 26.3 | 24.5 | – | 14,289 |
| table1 | `metmag` (M2 policy) | 148.0 | 164.3 | ref 52.2 / gen 48.6 / judge 11.9 / swap 51.6 | 79,751 |
| table2 | MetMag `M2` | 122.3 | 267.9 | ref 176.4 / gen 47.4 / judge 11.1 / swap 33.0 | 78,145 |
| table2 | MetMag `M3` (cache from the M2 above) | 145.3 | 142.8 | ref **0.0** / gen 50.9 / judge 14.6 / swap 77.4 | 77,731 |

The two `table2` rows are kept in-repo as
`logs/benchmark/runtime-full/table2_ablation_20261106_M2-smoke4.csv` and
`…_M3-smoke4.csv` so the numbers above can be re-read without re-running
anything; the M3 row is the M2→M3 cache cycle (`--variant M2
--emit_reference_cache`, then `--variant M3 --reference_cache …`), which is why
its `ref_detection_s` is exactly 0.0 and its request count is 0.

Small pair counts only, so treat these as *shape*, not magnitude: they
establish that every phase is measured, that model load is excluded from
`total_s`, and that M3's precomputed-reference saving shows up at smoke scale
(267.9 s → 142.8 s). The 643-pair runs are what the paper numbers come from.

- `projected_total_h` = (load + total) / 3600 for the whole pool; with
  `--n_pairs 643` it is 1.0 by construction and only matters if you shrink
  `--n_pairs` to extrapolate.
- **Always report `load_s` separately.** It is charged once per run, not per
  pair, and the 32B detector dominates it.
- For Table 2, `total_s` ≈ `ref_detection_s` + `gen_detection_s` +
  `crop_judge_s` + registry/aggregation; a phase that shrinks a total is the
  optimization that is actually paying for itself.
- For Table 3, the expected shape is flat `M1 total_s` in the number of unique
  references (M1 re-detects every reference once per pair regardless) against a
  monotonically falling `M2 total_s`, so `speedup` should grow as reference
  diversity shrinks. A non-monotonic row means the composition is not holding
  the rubric-item count fixed — check `rubric_items` first.

### Methodology note — batched detection (2026-11-10)

Detection was restructured from per-rubric-group sequential `generate()` calls
to **one production-shaped batched sweep per phase**, matching
`run_bbox_crop_evaluation`: `MetMagRunner.run()` now builds one flat
`{image_path, rubrics}` task list per phase and calls
`detector.batch_detect_bboxes(..., batch_size=<det_batch_size>,
vllm_chunk_size=<det_vllm_chunk_size>)` once, which chunks the list and sends
each chunk as a single vLLM `generate()` with per-task rubrics and the
detector's own cache keys.

Artifacts stamped **before 2026-11-10** measured **per-group sequential
detection** — ref ~51 s/image on A100, ~26 s/image on H100 — because the old
loop grouped tasks by rubric-set identity (`id(rubrics)`); a rubric set belongs
to one ASIN, so each group held ~1 reference / ~1-2 generated images and every
`generate()` carried 1-2 prompts (~1,079 sequential calls across the two
phases). `M0` keeps its per-group batch-1 path unchanged, so its baseline is
unaffected.

## Environment notes

- MetMag needs vLLM + `Qwen/Qwen3-VL-32B-Instruct` and
  `Qwen/Qwen3-VL-8B-Instruct` in `.venv-vllm` (both cached). `DreamBench++` /
  `VIEScore` need only the 8B.
- `keypoint` needs `omniglue` in `.venv-AKI` plus `models/og_export`,
  `models/sp_v6`, `models/dinov2_vitb14_pretrain.pth`.
- `clip` / `dino` need `transformers` in `scripts/image-similarity/.venv-CLIP-DINO`
  (pass `PY=.../.venv-CLIP-DINO/bin/python` when running that method standalone).
- A method that cannot build its model in the current interpreter fails cleanly
  (recorded in that row's `errors`, the sweep continues) rather than aborting
  the whole run.
