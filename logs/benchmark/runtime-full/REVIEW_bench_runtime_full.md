# Review — runtime-full benchmark (Table 1/2/3)

Verdict: **BLOCKING** (4 blocking defects, 14 non-blocking; the code does not
conform to its own documented interface, and the Table 2 `M3` row cannot be
produced correctly).

Reviewed: `scripts/evaluation/bench_runtime_full.py`,
`scripts/evaluation/run_runtime_benchmark_full.sh`,
`scripts/evaluation/README_runtime_benchmark_full.md`
(against `bench_runtime.py`, `README_runtime_benchmark.md`, on-disk manifests).

Mechanical checks that pass: `py_compile` OK, `bash -n` OK, `--manifest_only`
works for table1/table3, manifests are deterministic and reproduce the on-disk
ones byte-for-byte in pair content (table1 = 643 pairs / 439 subjects / 25
categories, matching the README; table3 distinct refs = 100…50 as documented).

---

## BLOCKING

### B1. `--smoke N` (the documented smoke invocation) is silently ignored
`run_runtime_benchmark_full.sh` never reads `"$@"` / `getopts` / `shift`
(grep: NONE); smoke is only honoured via the `SMOKE` **env var**. Both the
script header and `README_runtime_benchmark_full.md` document
`bash scripts/evaluation/run_runtime_benchmark_full.sh --smoke 5`.

Evidence (driver run with `PY=/bin/echo`):
```
$ RUN_SPECS=table1 PY=/bin/echo ... run_runtime_benchmark_full.sh --smoke 5
... --task table1 ... --n_pairs 643 ...            # no --smoke 5 -> FULL 643-pair sweep
$ RUN_SPECS=table1 SMOKE=5 PY=/bin/echo ... run_runtime_benchmark_full.sh
... --n_pairs 643 ... --smoke 5                    # env var only
```
A user following the README launches a multi-hour full sweep instead of a
5-pair sanity run. Blocking: documented primary command does not work.

### B2. `RUN_SPECS` uses `,` for both spec separation and argument values
`IFS=',' read -r -a SPECS <<< "$RUN_SPECS"` splits the list first, so any
multi-value argument (`methods=clip,dino`, `variant=M1,M2`) is broken and the
trailing fragment becomes a *task name*.

Evidence:
```
$ RUN_SPECS="table1:methods=clip,dino" ...       # README example
--- gpu=1 ... task=dino     -> bench_runtime_full.py --task dino   (invalid -> argparse error)
--- gpu=0 ... task=table1 --methods clip
$ RUN_SPECS="table2:variant=M1,M2" ...           # README example
--- gpu=1 ... task=M2       -> --task M2                            (invalid)
$ .venv-vllm/bin/python ... --task M1
bench_runtime_full.py: error: argument --task: invalid choice: 'M1' (choose from 'table1','table2','table3')
```
The two README "selected methods / variants" examples and the script-header
example `RUN_SPECS="table2:M0,M1,M2,M3"` therefore all fail (the header example
`RUN_SPECS="table1:metmag"` instead silently runs *all* table1 methods, because
a token without `=` is dropped). Single-value specs (`table1`,
`table3:n_pairs=100`) work.

### B3. `M3` precomputed-cache loader is dead code (NameError on the documented path)
`bench_runtime_full.py:1027` inside `_load_reference_cache(self, ref_paths, pair_rubrics)`:
```python
for p, (_, _, rubrics) in zip(pairs, pair_rubrics):   # `pairs` is undefined here
```
The parameter is `ref_paths`; the local `pairs` in `main()` is not in scope.
The block is only reached when the cache file **exists** — i.e. the correct,
documented M3 usage. Reproduced:
```
$ .venv-vllm/bin/python - <<call _load_reference_cache with an existing cache>>
EXCEPTION: NameError name 'pairs' is not defined
```
(Even with `pairs` defined, the `(_, _, rubrics)` 3-tuple unpack is wrong for a
`pair_rubrics` element that is a list of rubric dicts.) So M3 can never load a
reference cache → Table 2's M3 row is unproducible.

### B4. Missing-cache M3 silently produces an invalid row; the default sweep always hits it
`bench_runtime_full.py:907-911`: with no/unreadable cache, `_load_reference_cache`
returns `{}` and M3 sets `ref_detection_s = 0.0` with no reference detection at
all. The log claims *"reference stages will be recomputed (make it M2-equivalent)"*
but nothing is recomputed: `_ref_boxes_for` then returns `[]` for every
reference, so the registry's `ref_box` is `None` and `_crop_judge` falls back to
the whole reference image (`ref_box = [0,0,h,w]`). The row is recorded with no
error and a plausible-looking `ref_detection_s = 0`.

The driver never passes `--reference_cache` or `--emit_reference_cache` (grep:
absent), and `--variant` defaults to `M0,M1,M2,M3`, so the default
`RUN_SPECS=table1,table2,table3` sweep always runs a degenerate M3 — a silently
wrong measurement, not a failure.

---

## NON-BLOCKING

| # | Where | Issue |
|---|---|---|
| N1 | README Table 3 | "achieved: 14.2–14.6 items/pair against a 14.30 target" is wrong. Real pair-weighted means (computed from the manifests, and what `average_rubric_items()` writes to the table) are **14.17 / 14.18 / 14.20 / 14.30 / 14.34 / 14.35** (refs 90/80/70/100/50/60). The balancer optimises the *subject* mean (log shows 14.28–14.30), not the pair-weighted mean that the references are reused unevenly (1–3×) actually produce. Spread 0.18 items ≈ 1.3% — acceptable, but the README range must be corrected. |
| N2 | README Outputs | `manifest_table1.json … (shared by table1 + table2)` is false: `main()` builds `manifest_table2.json` because the tag is `args.task` (line 1616-1618). Pairs are identical only via determinism, not sharing. |
| N3 | README §"One engine at a time" | "values actually used are written into the manifest as `impl.engine_config`" — manifests contain only `meta` + `pairs`; `engine_config` lands in the *results* JSON `entry["impl"]`. |
| N4 | table2 summary | M3's `n_ref_detections` is left blank (the M3 branch at 907-911 never sets it) although README says M3 issues **0** reference requests. |
| N5 | `--n_runs` (line 1596) | Documented in help ("each independent run is recorded") but never referenced anywhere. |
| N6 | `--manifest` (line 1561) | `args.manifest` is assigned (1616) but `build_pairs_manifest()` recomputes the path from the tag, so the flag is silently ignored. |
| N7 | `--cache_policy` | `cached=…` is passed to CLIP/DINO runners but `prime_cache()` is never called, so `cached` and `cold` are identical for table1 — the documented policy has no effect. |
| N8 | Shell header | `RUN_SPECS="table1:metmag"` and `"table2:M0,M1,M2,M3"` examples don't do what the comment says (see B2). |
| N9 | table2 summary | `phases["n_vlm_calls"]` (line 944) — the actual `generate()` call count, i.e. the batching metric — is stored in JSON but omitted from the CSV/MD; the "req" columns count images, so "M1 issues one request per pair" is loose (batched M1 issues `ceil(pairs/32)` calls). |
| N10 | code hygiene | `cache_dir` created in `runner_factories()` but unused; `args.poll` set but unused. |
| N11 | `_init_engine` | `os.environ["CUDA_VISIBLE_DEVICES"]` is set **after** `from vllm import LLM` (already CUDA-initialised), so it is a no-op; a standalone `--gpu 1` without the env var would score on device 0 while polling physical GPU 1. The shell driver sets the env var at launch, so the sweep is unaffected. |
| N12 | README smoke table | The 5-pair smoke numbers have no accompanying artifacts (`logs/benchmark/runtime-full/` contains only `manifest_*.json`; `runs/` and `refcache/` are empty), so they are unverifiable from the repo. |
| N13 | shell header | Grammar: "does not competes with itself". |
| N14 | table3 smoke | `meta["pairs_per_comp"]` is computed before `--smoke` trims the lists, so the written header says 100 pairs while the rows show 5. |

---

## Conformance items verified as CORRECT
- Table 1 pool 643 pairs / 439 subjects / 25 categories; Table 3 distinct refs 100…50.
- Batch sizes/model ids/`limit_mm_per_prompt`/`tensor_parallel_size=1`/engine-retry ladder
  (`0.85→0.95`, context fallback) match the README and the code defaults.
- `peak_gpu_mib` from `nvidia-smi -i <gpu>` polling with `torch_allocator_peak_mib`
  cross-check; load timed separately and excluded from `total_s`; `warmup`;
  `temperature=0` + fixed seed; manifests cached and key-validated; no writes to
  production `rating/`; per-pair scores excluded from the JSON.
