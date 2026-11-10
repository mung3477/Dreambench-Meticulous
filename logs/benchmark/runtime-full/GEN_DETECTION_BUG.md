# Gen-detection rubric bug in `bench_runtime_full.py` (Table 2 / Table 3)

**Status:** fixed in `scripts/evaluation/bench_runtime_full.py` (MetMag gen path);
Table 2 re-run from the patched script. Table 3 rows share the same bug and are
therefore pre-fix as well.

---

## 1. Root cause

`MetMagRunner.run()` resolves rubrics per pair (`pair_rubrics`) and then detects
images in two phases.

**Reference path (correct):** tasks are grouped by rubric-set identity
(`id(rubrics)`) and each group is detected with *its own* rubric list:

```python
ref_groups = {}
for p, rubrics in zip(pairs, pair_rubrics):
    ...
    gid = id(rubrics)
    ref_groups.setdefault(gid, (rubrics, []))[1].append(p["ref"])
for rubrics, paths in ref_groups.values():
    self._ref_detection_results.update(
        self._detect_batch(paths, rubrics, det_batch, n_ref))
```

**Generated path (buggy):** every generated image was prompted with **the first
pair's** rubric list, regardless of which pair the image belongs to:

```python
gen_tasks = [(p["gen"], rubrics) for p, rubrics in zip(pairs, pair_rubrics)]
gen_results = self._detect_batch([t[0] for t in gen_tasks],
                                 gen_tasks[0][1] if gen_tasks else [],   # <-- BUG
                                 det_batch, n_gen)
```

Two consequences follow from one mistake:

1. **Key mismatch → detection results are discarded.**
   `VLMDetector.get_cache_key(path, titles)` hashes the *rubric titles*
   (`md5(rel_path + "_" + "_".join(sorted(titles)))`). `_detect_batch` stores
   results under the key for pair 0's titles, but the registry looks each gen
   image up with **its own pair's** titles. The lookup misses for every image
   whose rubric set differs from pair 0's, so `sdg_boxes == []`, the registry
   records `missing=True`, and `_crop_judge` falls back to scoring the
   **whole generated image** for every rubric item.
2. **Wrong prompt → wasted generation.** `build_detection_prompt(rubrics)` asked
   the 32B detector for pair 0's object categories (e.g. "shaving head
   assembly", "blade unit", ...) on images of unrelated products. The detector
   returned nothing usable, so the phase was both short and useless.

The reference path was immune because it already grouped by rubric set and
looked up with the same titles — which is why `ref_detection_s` looked healthy
while `gen_detection_s` did not.

## 2. Evidence (measured, GPU-free)

Against `manifest_table2.json` (643 pairs, seed 42) and the production rubric
loader `load_all_rubrics('assets/rubrics/amzn')`:

| quantity | value |
|---|---|
| distinct rubric sets among the 643 pairs | **439** |
| distinct rubric title-sets | 439 (identical to the object-identity count) |
| pairs whose rubric titles overlap pair 0's | **2 / 643** |
| pair 0 rubric item count | 14 (the observed `n_judge_requests`) |
| total rubric items across all pairs | **9106** |
| distinct generated-image lookup keys | 510 (133 files appear in 2 pairs) |
| lookup keys that hit under the OLD path | **1 / 510** |

Directly reproduced with `VLMDetector.get_cache_key`:

* grouping by `id(rubrics)` ⇒ 439 groups, keyed by 439 distinct title-sets,
  covering all 643 pair detections (one per pair, as intended);
* every registry lookup key is covered by a stored key ⇒ **0 misses**;
* the OLD single-prompt path would have missed **509 / 510** lookup keys.

Artifact symptoms of the bug in the pre-fix runs:

| artifact | variant | `n_judge_requests` | `n_vlm_calls` | `gen_detection_s` | `ref_detection_s` |
|---|---|---|---|---|---|
| `table2_ablation_20261107_233527.json` | M0 | 14 | 1286 | 3942.6 | 32819.6 |
| ″ | M1 | 14 | 460 | 1400.8 | 22812.3 |
| ″ | M2 | 14 | 460 | 1388.1 | 22561.2 |
| `table2_ablation_20261107_235947.json` | M3 | 14 | 21 | 1310.9 | 0.0 |

`n_judge_requests` is exactly pair 0's rubric count (14) for **every** variant,
and `gen_detection_s` (1.4–3.9 ks) is implausibly small next to
`ref_detection_s` (22–33 ks) although both detect with the same 32B model at
the same batch size — the tell-tale asymmetry of a phase that generated nothing.

## 3. Fix

The generated path now mirrors the reference path: group generated tasks by
rubric-set identity (`id(rubrics)`) and call `_detect_batch(paths, rubrics,
det_batch, n_gen)` once per group with that group's own rubrics.

```python
gen_groups = {}      # rubric-set identity -> (rubrics, [paths])
for p, rubrics in zip(pairs, pair_rubrics):
    gen_groups.setdefault(id(rubrics), (rubrics, []))[1].append(p["gen"])
n_gen = [0]
gen_results = {}
with MeasuredPhase("gen_detection", self.gpu_index) as ph:
    for rubrics, paths in gen_groups.values():
        if not paths:
            continue
        gen_results.update(
            self._detect_batch(paths, rubrics, det_batch, n_gen))
```

Design choices:

* **Same identity as the reference path (`id(rubrics)`)** rather than a
  title-tuple key. `pair_rubrics` entries are produced by `_rubrics_for`, which
  returns the very list object stored in `rubrics_map`, so `id()` groups by
  rubric *set* (verified: 439 groups == 439 distinct title-sets, no fallback
  pairs in the manifest) and shares the ref path's convention — one less
  convention in the file.
* **No deduplication on the gen path.** Unlike references, no variant caches
  generated detections across pairs, and each generated image belongs to one
  pair, so each pair must be detected exactly once. The 133 generated files
  that appear in two pairs are scheduled twice — exactly as before the fix, so
  `n_gen_detections` stays 643 and M0/M1/M2/M3 remain mutually comparable.
* **Ref path untouched** (byte-identical behaviour), so the existing
  `refcache/reference_cache_42-643-full.json` (439 entries, M2, seed 42 / 643
  pairs) stays valid for M3; the emitted cache keys are unchanged.
* **Output JSON schema unchanged** — same phase keys, same rows; only the
  *values* of `gen_detection_s`, `crop_judge_s`, `n_judge_requests`,
  `n_vlm_calls` and `total_s` move.

Batch sizes, seed 42, 643 pairs, `gpu_memory_utilization`, model ids and every
other production setting are untouched. `evaluate_bbox-crop_efficient.py` and
all other production evaluators are unmodified — note that production never had
this bug: `run_bbox_crop_evaluation` builds one detection task per
`(image_path, rubric_key)` pair and passes *each task's own* rubrics to
`batch_detect_bboxes`.

## 4. Impact on the reported numbers

Signed by the phase that changes:

| metric | direction | why |
|---|---|---|
| `ref_detection_s` | unchanged | ref path byte-identical (validated: new M2 run reproduces ~22.5 ks) |
| `gen_detection_s` | **increases (large)** | 439 prompts with real rubric categories instead of 1 wrong prompt reused 643×; matches ref per-image cost |
| `crop_judge_s` | **increases (large)** | ~9106 rubric-crop pairs judged instead of 14 |
| `n_judge_requests` | **14 → ~9106** | all rubric items, not pair 0's |
| `total_s` | increases by roughly `RL(gen + judge)` | the two previously-free phases become real work |
| `n_vlm_calls` | increases | one vLLM `generate()` call per chunk instead of one total |

Interpretation of the pre-fix numbers, for the record:

* **Table 2:** the ablation compared *detection request batching*, but the
  generated-image phase was measuring prompt construction, not detection. The
  M1 vs M2 contrast (in-run reference reuse) is still directionally valid
  because it is dominated by `ref_detection_s`, which was correct. M0's absolute
  numbers were the most distorted (batch-1 amplified the wasted gen prompts),
  so the pre-fix `M0 total_s ≈ 36.8 ks` must not be quoted.
* **Table 3:** every M1/M2 row carries the same gen-phase defect, so the
  gen/judge columns and the `total_s` payoff of reference reuse are understated
  (the reuse benefit is measured against a gen phase that cost almost nothing).
  Re-running Table 3 is out of scope for this build; its rows are marked
  pre-fix in `combined_summary.md`.
* **Table 1's MetMag / "metmag" row** is taken from Table 2 M2 and inherits the
  same understatement.

## 5. Verification performed

1. `py_compile` on the patched script — OK.
2. GPU-free grouping check on the manifest (no 32B model): gen groups keyed per
   rubric set (439 groups == 439 distinct title-sets), 643 detections scheduled,
   and for a simulation of every registry lookup the key computed with the
   pair's own titles is covered by a stored key — 0 misses, vs 509/510 misses
   under the old path. See §2.
3. Smoke table2 run (`--smoke 5`, GPU 1) with the patched script:
   `n_judge_requests` = **67**, which equals the first 5 pairs' total rubric
   item count (14 → 67), and `gen_detection_s` 224.6 s ≈ `ref_detection_s`
   228.4 s — the asymmetry is gone. Artifact
   `table2_ablation_20261108_190242.json`.
4. Full-scale re-runs: see `table2_genfix_comparison.md` for the per-variant
   OLD vs NEW table and the artifacts it cites.

### 5b. Second bug the fix exposed (crop geometry, fixed in the bench only)

Restoring full rubric coverage made the judge phase see ~9106 crop pairs instead
of 14, which surfaced two pre-existing crop-geometry failure modes that had been
masked by the gen-lookup miss:

- **Aspect limit.** `extract_context_crop`'s `min_size=224` upscale turns a
  legitimately thin box ("vertical door seam", aspect 131) into a 224 x 60256
  sliver whenever a *reference* box's coordinates run past the (smaller)
  *generated* image's bounds — 179 such boxes exist in the manifest. The
  Qwen3VL processor rejects any image with aspect >= 200, so one such crop
  aborted the whole judging pass.
- **Token budget.** Even after satisfying the aspect limit, a batch full of
  high-aspect crops can exceed the judge engine's `max_model_len` (8192).

Both are now bounded in the bench's judge path (`_clamp_crop`: pixel cap first,
then aspect cap) plus a per-box exception guard so a nonsense bbox costs a
score-0 row rather than the run; the skip count is recorded as
`phases.n_crop_skips`. Verified offline against the real
`Qwen/Qwen3-VL-8B-Instruct` processor: worst case ~185 tokens per request
against an 8192 budget, every case aspect < 200. **Production
(`evaluate_bbox-crop_efficient.py`) is deliberately unchanged** — clamping
crops would alter deployed evaluation scores, and there a bad crop fails a
rating run visibly rather than silently corrupting a benchmark row.

Coverage path, quantified: pre-fix only **one pair** (pair 0 itself, 14 rubric
items) hit its own cache key, so `n_judge_requests` = 14 and the other 642
pairs' 9092 registry rows were recorded `missing=True` and never judged at all
(`_crop_judge` filters on `missing`). That is what made `crop_judge_s` 8–36 s
instead of ~1900 s — and it also means the pre-fix Table 2/3 **scores** were
computed almost entirely from whole-image fallback crops, so the score columns
of those artifacts are not comparable to the new ones either.

