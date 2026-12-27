# MetMag-guided Flow-DPO feasibility specification

## Objective
Test whether offline preference tuning guided by existing MetMag scores can improve detail preservation on held-out Amazon subjects without materially harming prompt adherence or image quality.

## Scope
Build a subject-disjoint preference dataset, adapt the pinned SimpleTuner Flow-DPO implementation for explicit original-reference conditioning, validate it, and perform a small pilot after smoke tests. Compare against the unmodified model, winner-only LoRA, and DINOv2-score-guided Flow-DPO with matching data, split, and training settings. Flow-DPO is an offline preliminary experiment, not Flow-GRPO, DanceGRPO, or DiffusionNFT; those methods are out of scope for this implementation. Category-held-out evaluation is optional.

## Inputs
- Exactly the entries in `scripts/evaluation/log/net-correct-include.json`, with category/ASIN/variation identifiers.
- Image rungs `original`, `noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10`, and `noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10` under the Amazon FLUX Klein samples tree.
- Each rung's `ours-Qwen3-VL-8B-Instruct_crop-224_bbox-crop_results.json`: larger finite scores are preferred.
- For the DINOv2 comparator, each rung's `dino_results.json`, with larger finite scores preferred. The comparator retains the MetMag manifest identifiers and split assignments exactly.
- Original subject reference under `assets/data/amzn/raw_meta_<category>/<ASIN>/reference.jpg` and matching variation prompt text.
- Pinned SimpleTuner revision `3f8891bac0b7d1a886e8a86ba2b70f7524473169` and the local distilled `FLUX.2-klein-9B` checkpoint.

## Behavior
1. Validate identifiers, complete images/scores/reference/prompts, consistent prompts, and finite scores; fail with identifiers for invalid inputs.
2. Exclude any record with a tied maximum or minimum; otherwise select the scored maximum and minimum as winner and loser. Do not apply a further score-gap threshold in the first pilot.
3. Deterministically assign each category/ASIN to one train, validation, or test split; ensure all its variations remain in that split. Save seed, assignment, counts, and exclusions.
4. Supply winner, loser, original reference, and prompt as distinct roles. Preserve rung and actual generation reference provenance. Treat the use of a common original reference as counterfactual conditioning, not standard same-condition sampling.
5. Reuse the Flow-DPO loss with common timestep and noise for winner/loser, target-only mean squared error, frozen adapter-off reference, and a tuned beta; ensure the loser is never used as image conditioning.
6. Verify initial margin approximately zero, loss approximately log(2), finite policy gradients, adapter state restoration, target-only prediction, and saving/reloading. Run 1–5 updates before considering a 50–200 update pilot.
7. For evaluation, compare original, winner-only and DPO models on held-out subjects with matched generation settings, human judgments or independent text/detail fidelity measures, prompt adherence and quality. Do not infer success solely from MetMag.
8. Use DINOv2 scores to select extrema for the same 494 examples without changing assignments; abort on missing/nonfinite scores or tied extrema. Run with the same seed, hyperparameters, preprocessing and update budget on physical GPU 3. Audit score provenance; rung-dependent reference images would confound the comparator.

## Data model and persistence
Each manifest row records stable category/ASIN/variation ID, subject ID, split, prompt, original reference path, winner/loser paths, scores, and their rung and generation reference paths. Store manifests, configuration, cached artifacts, checkpoints and logs under `/dataset/woosung/models` in a task-named run directory. Never include a subject in more than one split.

## Interfaces
Provide reproducible command-line entry points or documented commands for data preparation, tests, and bounded runs. Restrict GPU use to physical devices 2 and 3.

## Validation and error handling
Abort on missing or ambiguous input, score/shape mismatch, nonfinite loss or gradients, or failed model/adapter state checks. Record excluded ties and explicit failure causes. Preserve existing files and do not overwrite unrelated user work.

## Constraints
Use the pinned distilled checkpoint, not the Base model. Freeze the base and text encoder, train only LoRA, and control caches and large outputs under `/dataset/woosung/models`. Preserve 4-step inference evaluation; suitability of standard flow-matching timesteps for the distilled model is unproven. Do not start a large run or claim online RL.

## Deliverables
Dataset manifest and split audit, minimal SimpleTuner adaptation, tests and reproducible configuration, 1–5 update smoke results, and a small pilot if prerequisites pass. Report missing independent evaluation or baselines explicitly.

## Acceptance criteria
- [ ] Input validation checks all 555 requested records and reports exclusions and split counts.
- [ ] Subject membership does not cross splits; every retained pair has distinct winner and loser with strict score ordering and provenance.
- [ ] Four model predictions use the same original reference, prompt, timestep and noise, with loser distinct from conditioning.
- [ ] Initial margin, log(2) loss, finite gradients, adapter freeze/toggle, target-only output and save/reload tests pass.
- [ ] A bounded 1–5 update run completes or its blocker is reported with evidence.
- [ ] Pilot and evaluation status are reported without claiming held-out improvement before independent evaluation.
- [ ] DINOv2 comparator uses the exact same identifiers and split assignments, with only scoring-derived winner/loser roles changed, and matches pilot settings and update budget.
