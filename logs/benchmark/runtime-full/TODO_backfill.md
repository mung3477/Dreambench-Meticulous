# TODO — backfill missing cells in the runtime benchmark tables

Last updated: 2026-11-08 04:08 KST — **all sections (1-6) closed.**

Status: Table 1 is complete, Table 2's 643-pair ablation is complete, Table 3's
70-refs M1 row is merged at the matching seed, and the §5 prefix-caching A/B is
measured (hypothesis **refuted** — see §5).

Headline artifacts:

* **Table 1** (all six methods, real `total_s`/`n`/`mean`/`peak`):
  `table1_runtime_20261108_011101.json/.csv/.md`
* **Table 2**: `table2_ablation_20261107_233527.*` (M0/M1/M2) and
  `table2_ablation_20261107_235947.*` (M3)
* **Table 3**: `table3_reference_reuse_20261108_021538.*` (six compositions,
  70-refs M1 filled)
* **§5 A/B**: `prefix_caching_ab_20261108_040602.md/.json`
* **Combined paper summary**: `combined_summary.md/.csv/.json`

Context: Table 1, 2 and 3 live under `logs/benchmark/runtime-full/`.
Full sweep started `20261106_170857`.


## 1. Table 1 — MetMag row (`metmag` in `table1_runtime_20261106_233340.*`) — DONE

Current state (before): `load_s`=89.187, `peak_gpu_mib`=77552, `total_s`
missing, `n`=0, error=`run: EngineCore encountered a fatal error …`.

- [x] **Preferred** — rerun `table1` with only `metmag`. **SKIPPED — redundant
  by user instruction.** Table 2 already contains the full 643-pair M2 row under
  the identical MetMag policy (tokenized detection engine, in-run reference
  reuse, crop-judge swap) at the same seed=42, so the row was patched from it
  instead of spending a ~6.7 h GPU job to re-measure an identical number. No
  redundant `table1:methods=metmag` job was launched.
- [x] **Acceptable** — done via
  [`scripts/evaluation/backfill_table1_rows.py`](scripts/evaluation/backfill_table1_rows.py):

  * source: `table2_ablation_20261107_233527.json`, `variant=M2` (643 pairs,
    seed 42, `total_s`=23987.248, `peak_gpu_mib`=81112.0)
  * merged artifact set: `table1_runtime_20261108_010423.json/.csv/.md`
  * fields taken from M2: `total_s`, `n`, `mean_s_per_pair`, `peak_gpu_mib`,
    `projected_total_h`, `phases`, `gpu` — the Table 1 `load_s`=89.187 was kept
    as measured (it is a different, separately timed phase).
  * keypoint row was pending at that first merge; §2's rerun completed at
    01:07 and both rows now live together in
    `table1_runtime_20261108_011101.json/.csv/.md`.


## 2. Table 1 — keypoint row — DONE

Current state (before): error `load: OmniGlue weights not found …` in the sweep
because the sweep driver used `.venv-vllm` (no `omniglue`). The weights are in
`models/og_export|sp_v6|dinov2_vitb14_pretrain.pth`.

- [x] Rerun keypoint under `.venv-AKI` — **completed 01:07 KST, exit 0, no
  errors** (process 334452, log `runs/20261108_003156-table1-gpu0.log`;
  `[total] 2076.113s peak_vram=14289.0 MiB`). It was never restarted or killed
  during the rerun, and GPU 0 is free again.

  * raw artifacts: `table1_runtime_20261108_010708.json/.csv/.md`
    (`load_s`=16.767, `total_s`=2076.113, n=643, mean=3.2288 s/pair,
    `peak_gpu_mib`=14289.0)
  * merged into the canonical row set by
    `scripts/evaluation/backfill_table1_rows.py` (the same pass that carries the
    §1 metmag row): `table1_runtime_20261108_011101.json/.csv/.md`

  ```bash
  PY=$PWD/.venv-AKI/bin/python \
      N_GPU=1 GPU_LIST=0 \
      RUN_SPECS="table1:methods=keypoint" \
      bash scripts/evaluation/run_runtime_benchmark_full.sh
  ```

  A first rerun attempt at 00:30 (`table1_runtime_20261108_003042.*`) OOMed at
  peak 79298 MiB and errored; the 00:31 run is the one that succeeded.


## 3. Table 2 — full 643-pair M1/M2/M3 ablation — DONE

- [x] Both artifacts exist:
  * `table2_ablation_20261107_233527.json/.csv/.md` — M0/M1/M2 (the producer
    pass, wrote `refcache/reference_cache_42-643-full.json`)
  * `table2_ablation_20261107_235947.json/.csv/.md` — M3 (precomputed cache)
  * logs `runs/20261106_170857-table2-gpu1.log` and
    `runs/20261106_170857-table2-M3-gpu1.log`, coord `full_sweep_coord.log`


## 4. Table 3 — 70-refs M1 row — DONE

Current state (before): `unique_refs=70, M_*_s` are empty strings in
`table3_reference_reuse_20261107_153642.*` because the engine-retry ladder
recovered the engine but no scored results were written for that sub-run.

- [x] **Script patches landed** in `scripts/evaluation/bench_runtime_full.py`
  (prerequisite for both options below), per the task brief:
  * `--reuse_comps` now accepts `unique:pairs:seed` tokens, so `70:100:45`
    pins the composition seed exactly as the recorded full-sweep row used;
    `70:100` keeps the old `seed = 42 + index` behaviour.
  * `run_table3` honours `--variant`, so a table3 run can measure only `M1` or
    only `M2`. Both variants remain the default; the CSV/MD schema is
    unchanged, columns of an unmeasured variant stay blank.
  * `--detector_prefix_caching on|off` (env fallback `DETECTOR_PREFIX_CACHING`)
    pins the detector engine's `enable_prefix_caching`, and the resolved value
    is recorded in the results JSON (`impl.prefix_caching_ab` and per-phase
    `engine_config`), so §5's two legs are reproducible from their artifacts.
  * `run_table3`'s manifest identity is now **(shape, seed)**: a `--reuse_comps`
    token whose seed differs from the composition's existing manifest builds
    its own `manifest_reuse-<refs>-<pairs>-s<seed>.json` instead of silently
    rebuilding over the full sweep's pair set. The legacy layout is reused
    unchanged when the seed already matches (the default sweep's `42 + index`
    numbering, and `70:100:45`, which reuses `manifest_reuse-70-100.json`).
    Without this, `50:100` (which resolves to seed 42) would have overwritten
    `manifest_reuse-50-100.json`, whose recorded seed is **47**, destroying the
    full sweep's pair set for that composition.
  * Note: `run_runtime_benchmark_full.sh` does not accept `reuse_comps` /
    `variant` / `detector_prefix_caching` spec extras (documented in the header
    of that script); table3 is driven by the raw Python entry point with the
    `.venv-vllm` interpreter.
- [x] Rerun 70 refs with seed 45 — **completed 02:12 KST, no errors**. The
  `50:100`-style legacy seed routing was not used; `70:100:45` reuses the
  existing `manifest_reuse-70-100.json` (seed 45), so the composition's pair
  set is identical to the one the recorded M2 row used.

  * run log: `runs/20261108_010300-table3-70refs-M1-seed45-gpu1.log`
  * fresh artifact: `table3_reference_reuse_20261108_021242.json/.csv/.md`
    (100 pairs, seed 45, 100 reference-detection requests, 0 errors —
    `[total]` 3984.866 s: ref 3649.427, gen 263.037, swap 62.037, judge 10.247)
  * merged into the canonical set by `scripts/evaluation/merge_table3_rows.py`:
    **`table3_reference_reuse_20261108_021538.json/.csv/.md`**, which carries
    all six compositions with the 70-refs M1 cell set filled in and a
    `merged` record naming the source artifact and the cells it supplied.
  * Result: 70 refs at seed 45 — M1 `total_s`=3984.866 vs M2 3907.376,
    **speedup 1.02**, with 100 vs 70 reference-detection requests. This is the
    masking effect §5 probes: M1 does 30 more detections than M2 yet finishes
    within 2%.

- [x] **Acceptable alternative** — not taken: a fresh 70-refs M1 anchor at seed
  42 plus a 70-refs M2 rerun at seed 42. The first option reproduces the seeded
  pair set exactly, so it supersedes the alternative.


## 5. Controlled prefix-caching A/B for M1

Purpose: prove/disprove that `enable_prefix_caching=True` on the vLLM detector
engine is making duplicated reference detections nearly free, masking the
M1-vs-M2 gap in Table 3.

Evidence so far (unchanged):

* M1 correctly issues 100 reference-detection requests in every composition.
* But `ref_detection_s` scales with `unique_refs`, not with request count:
  5423 s (100 refs) → 2676 s (50 refs) for an identical 100-request load.
* That is consistent with vLLM prefix caching reusing image+prompt tokens for
  duplicated reference detections.

- [x] **Leg A — default engine config (prefix caching on, as the recorded runs
  used)** — **completed 03:10 KST, no errors** (log
  `runs/20261108_021600-pcache-ab-legA-gpu1.log`, artifact
  `table3_reference_reuse_20261108_031012.json/.csv/.md`):

  ```bash
  CUDA_VISIBLE_DEVICES=1 .venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py \
      --task table3 --reuse_comps 50:100 --variant M1 --gpu 1
  ```

  * composition: `manifest_reuse-50-100-s42.json` (seed 42, 100 pairs, 50 unique
    refs) — note this is *not* the sweep's 50-refs composition, whose seed is 47
  * `ref_detection_s` = **2574.652** with `n_ref_detections` = 100
    (gen 409.716, swap 58.727, judge 14.209, `total_s` 3057.336)
  * engine: `enable_prefix_caching=None` (vLLM default, not pinned) — recorded
    as `impl.prefix_caching_ab = null` and `M1_prefix_caching = "default"`

- [x] **Leg B — detector engine with prefix caching disabled** — **completed
  04:05 KST, no errors** (log `runs/20261108_031130-pcache-ab-legB-gpu1.log`,
  artifact `table3_reference_reuse_20261108_040501.json/.csv/.md`). Driven by the
  same command as leg A plus `--detector_prefix_caching off` — no script edit,
  both legs reproducible:

  ```bash
  CUDA_VISIBLE_DEVICES=1 .venv-vllm/bin/python scripts/evaluation/bench_runtime_full.py \
      --task table3 --reuse_comps 50:100 --variant M1 \
      --detector_prefix_caching off --gpu 1
  ```

  * engine: `enable_prefix_caching=False`, recorded as
    `impl.prefix_caching_ab = false` and `M1_prefix_caching = "off"`; vLLM's own
    startup line independently confirms `'enable_prefix_caching': False`
  * `ref_detection_s` = **2613.960** with the same 100 reference-detection
    requests (gen 415.889, swap 59.491, judge 14.563, `total_s` 3104.024)
  * identical composition/seed (`manifest_reuse-50-100-s42.json`, reused)

- [x] **Comparison** — done via `scripts/evaluation/compare_prefix_caching_ab.py`:

  * **`prefix_caching_ab_20261108_040602.md/.json`** — both legs' `ref_detection_s`
    and their recorded engine settings, plus the request counts that show the
    workload was identical.

  | metric | Leg A (default) | Leg B (off) | B − A |
  |---|---|---|---|
  | reference detection (s) | 2574.652 | 2613.960 | **+39.308** |
  | reference detection requests | 100 | 100 | 0 |

  **Conclusion: the hypothesis is refuted.** The prediction was a rise of
  ≈2747 s (from the 50-refs ≈2676 s toward the 100-refs ≈5423 s); the measured
  rise is **+39.3 s, 1% of that**. Prefix caching on the 32B detector engine is
  therefore *not* what makes duplicated reference detections nearly free — the
  `ref_detection_s`-vs-`unique_refs` scaling reported in §5's evidence has
  another cause. The M1-vs-M2 masking likewise is not an engine-caching
  artefact: at 70 refs M1 issues 100 reference detections vs M2's 70, and the
  two totals still sit within 2% (§4), so the effect must be sought in the
  detection workload/composition rather than in the engine setting.

  (`--task table3 --reuse_comps 50:100` gives a single 100-pair composition that
  resolves to **seed 42** and therefore builds its own
  `manifest_reuse-50-100-s42.json`; the recorded 50-refs row of the full sweep
  used seed 47 in `manifest_reuse-50-100.json`, so this composition is *not* the
  sweep's. That is fine for the A/B — both legs use the identical
  composition/seed, which is all the comparison needs — but the leg-A
  `ref_detection_s` is not expected to equal the table's seed-47 value.)


## 6. Optional polish — DONE (regenerated when §4/§5 land)

- [x] Combined summary table across Table 1/2/3, with the engine
  setting / prefix-caching state each row used, produced by
  `scripts/evaluation/summarize_benchmark_tables.py`:

  * `combined_summary.md` — three sections (Table 1/2/3), one row per method,
    variant and composition, each carrying the engine that served it, plus a
    provenance section that states which cells came from which artifact.
  * `combined_summary.csv` / `combined_summary.json` — the same rows, machine
    readable (the JSON carries the full provenance record).

  The generator reads each artifact's own recorded engine setting
  (`impl.prefix_caching_ab` and per-row `<variant>_prefix_caching`) rather than
  assuming one, and re-reads Table 2 across *all* its artifacts so the M0/M1/M2
  pass and the M3 pass are both covered.
