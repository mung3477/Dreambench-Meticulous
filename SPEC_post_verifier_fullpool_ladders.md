# Full-pool post-verifier occlusion ladder

## Objective

Apply the current post-verifier to the existing full-pool MetMag occlusion stress-test results for all 555 entries in `scripts/evaluation/utils/net-correct-include.json`, across all three noise rungs and the 10%, 20%, and 30% occlusion levels. Compare original MetMag and verifier-adjusted ladder-ranking metrics.

## Scope

- Reuse existing first-stage diagnostics and bbox cache; do not rerun MetMag or DINOv3.
- Use the original, noised-0.625x, and noised-0.25x rungs.
- For each rubric: compare the reference crop with the generated variation crop; reconstruct the deterministic occlusion on the variation side and provide matching full-variation context.
- Report raw-versus-adjusted PairAcc, tie rate, and AUC-z for each occlusion level, plus parse/uncertainty counts.
- Do not label generation-error findings as false positives automatically: these are real generated pairs, not identical-reference controls.

## Inputs

- Include list: JSON list of `category/ASIN/variation_N` identifiers (555 entries).
- Existing per-rung diagnostics: `evaluation_results_ours-Qwen3-VL-8B-Instruct_stress-{occl-side-10,occl-side-20,occl-side-30}.json` under each of `original`, `noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10`, and `noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10`.
- Existing detection cache: `outputs/bbox_crop_eval/stress-test-fullpool/flux-klein/cache_original.json`.
- Each diagnostic pair supplies stable `sample_key`, `ref_image`, `sdg_image`, category, ASIN, and rubric crop scores/status/evidence. Bboxes are resolved from the saved cache using the evaluator's keying and rubric-title matching.
- The current concise policy and synthetic instruction from `pilot_post_verifier.py` are reused.

## Behavior

1. Validate that all 555 include identifiers map uniquely into all nine rung/occlusion diagnostics. Use a matching reference box when available; otherwise reproduce the evaluator's full-reference-image fallback. Require a variation box for every rubric marked present in the variation.
2. For each judged diagnostic crop, recreate the clean reference crop (including the full-image fallback), the evaluator-identical perturbed variation crop, and the full variation image with the same black rectangle projected into source-image coordinates.
3. For present-in-variation crops, ask the verifier for structured findings and a textual overall grade. Map grades through the existing five-level score mapping; retain original crop score for an uncertain overall status or parse failure. For `missing_in_sdg` crops, do not invent an evaluated crop or occlusion: record an explicit skip and preserve the existing MetMag missing-object score.
4. Average crop scores per sample using the evaluator's existing aggregation (arithmetic mean) for raw and adjusted score maps.
5. For each of the 10/20/30% occlusion conditions, evaluate the three-rung sequence `original > noised-0.625x > noised-0.25x` for raw and adjusted scores. Round per-sample rung scores to four decimals. PairAcc is strict concordance over all within-sample rung pairs; ties remain in the denominator but are not concordant. Tie rate is tied comparisons / total comparisons. AUC-z is the normalized trapezoidal area of the strict-concordance curve over the existing 14-point `k*sigma` threshold grid.
6. Report adjusted-minus-raw differences in percentage points for PairAcc and tie rate, and absolute AUC-z difference. Include sample/crop coverage, status/finding counts, uncertainty, parse failures, and exact source provenance.

## Data model and persistence

- Preserve existing full-pool inputs unchanged.
- Write a new, task-named output directory containing the include manifest, run README/config provenance, JSONL per-crop verifier records, raw and adjusted per-rung score maps, and summary JSON/Markdown/CSV.
- Stable sample identity is the normalized include key `raw_meta_{category}_{ASIN}_{variation_N}`; no positional pairing.
- Expected scope: 555 samples and 7,917 rubric rows per rung-condition, across nine combinations (71,253 output records). Expected actual verifier calls: 69,786; 1,467 `missing_in_sdg` rows retain their original scores without a model call.
- Every rubric row is persisted. Missing-in-variation rows carry a skip reason and retain their original zero score in the adjusted maps.

## Interfaces

- Add a dedicated CLI runner for the full-pool verifier pass, with explicit include-list, source-root, output-root, model, and batch-size arguments.
- Add a summary/metric routine that consumes the saved JSONL and emits raw/adjusted ladder statistics.
- Keep the existing reference-self pilot CLI and behavior unchanged.

## Validation and error handling

- Abort before model loading if any include key is absent, duplicated, mismatched across conditions, or missing rubric/image data; also abort if any present-in-variation rubric lacks its matching variation box. Missing reference-side boxes use the evaluator's full-image fallback.
- Check all nine condition inputs have matching include-key sets and expected 555 keys.
- Validate each verifier response with the existing strict schema parser; log invalid responses and preserve the original crop score for scoring.
- Verify score maps cover the same 555 samples at all three rungs before computing metrics.
- Unit-test generated-image crop reconstruction against evaluator perturbation and test ranking metrics on hand-computable cases.

## Constraints

- Reuse `.venv-vllm` and the existing Qwen3-VL-8B model; do not alter shared environments or other users' jobs.
- No fresh first-stage judgments, no DINOv3, no changes to existing full-pool results, and no claims that all generation-error findings are false positives.
- The full run is long-running; use a persistent background job and heartbeat reporting progress and GPU use.

## Deliverables

- Dedicated full-pool post-verifier runner and tests.
- Separate task output directory with reproducible manifest, provenance, verdicts, score maps, and metric summary.
- Final report with raw-versus-adjusted PairAcc, tie rate, AUC-z, deltas, coverage, uncertainty, and parse failures.

## Acceptance criteria

- [ ] All 555 include identifiers are present exactly once in each of the nine source diagnostics.
- [ ] Each selected rubric has source images; reference crops use cached boxes or the evaluator's full-image fallback, and present-in-variation crops have matching variation detections.
- [ ] Reconstruction tests prove the generated-side occlusion matches evaluator perturbation and full-image overlay.
- [ ] Metric tests match the existing 3-step ranking conventions, including four-decimal rounding and tie denominator behavior.
- [ ] The completed run records exactly 71,253 rubric rows, with 69,786 verifier calls and 1,467 explicit missing-object skips retaining the original score.
- [ ] Raw and adjusted PairAcc, tie rate, AUC-z and their differences are reported for all three occlusion levels.
- [ ] Existing source diagnostics, ratings, and the reference-self pilot outputs remain unchanged.
