# Reference–reference post-verifier pilot

## Objective
Evaluate whether a context-aware post-verifier can reduce penalties for unobservable details while retaining penalties for visible mismatches.

## Scope
Use the existing five-reference, 63-rubric pilot at 10%, 20%, and 30% occlusion, plus the existing clean control for analysis. Rerun the revised concise post-verifier and run a DINOv3 ViT-L/16 crop-embedding cosine baseline. Do not rerun the first-stage judge or claim to validate natural occlusion or real generation failures.

## Inputs
Read the existing reference–reference detailed judgments, pairs, reference detection cache and rubrics under `/dataset/woosung/Dreambench-Meticulous`. Reconstruct paired crops with the same crop geometry and deterministic perturbation as the first stage. Provide a synthetic generation prompt describing a possible small rectangular occluder; this prompt is experimental, not an actual SDG prompt.

## Behavior
For each occluded crop judgment, supply the clean reference crop, occluded crop, full reference image with the corresponding crop-specific occlusion overlaid, rubric, synthetic prompt, original textual status and evidence. The verifier receives general definitions and treatment for excused-unobservable details, generation errors, visible matches, and uncertainty; it must assess mixed cases at detail level and not infer hidden content as visible. It returns JSON only, with textual findings and a textual grade from the evaluator's existing five-level status set; numeric output is invalid. The runner maps text grades through the evaluator's FIVE_LEVEL_SCORES / 4 rule. An Uncertain grade retains the original numeric score. Save raw and parsed results; compare scores to clean and original controls.

## Data model and persistence
Identify cases by condition, sample key, and rubric index/title. Preserve original scores and evidence and record verifier findings, rationale, uncertainty, revised score, input provenance and parse failures in new output files; never modify earlier outputs.

## Interfaces
Provide a command-line pilot runner and reproducible documented invocation. Output machine-readable results and a summary of completed and failed cases, score changes, false visible-mismatch findings, and uncertain cases.

## Validation and error handling
Test reconstruction against the evaluator crop math and synthetic strip placement, including margins, scaling and image bounds. Reject missing inputs; where several cached boxes match, use the first as the original evaluator does and record the match count. Record malformed verifier replies as failures rather than silently changing scores. Verify full-image overlays represent the same crop-specific masked region, allowing for rasterization differences.

## Constraints
Reuse the existing Qwen3-VL-8B-Instruct model and compatible vLLM environment. Inspect available GPU resources before launch; do not alter other users' processes. Do not claim proof of retained generation-failure sensitivity from identical-reference cases.
Download the user-specified DINOv3 weights to `/dataset/woosung/models`, verify the published SHA-256, and use a pinned official architecture/config with safe weight loading.

## Deliverables
Pilot runner, general verifier instructions, reconstruction tests, and separate pilot results and run documentation.

## Acceptance criteria
- [ ] Inputs cover the 63 matched crops at each of 10%, 20%, and 30%, using saved first-stage judgments.
- [ ] The verifier's finding definitions are general and the synthetic prompt is clearly identified as experimental context.
- [ ] Crop and full-image overlays are tested for consistent locations using the original crop and perturbation logic.
- [ ] Every processed case records its original judgment, raw JSON response, textual findings and grade, rule-mapped revised score or explicit failure.
- [ ] Summary reports score recovery, findings, uncertainty, false visible-mismatch findings, and incomplete cases, without claiming real-defect validation.
- [ ] DINOv3 baseline reports per-crop cosine similarity and per-pair aggregates for clean and all three occlusion levels, including change from its own clean control.
