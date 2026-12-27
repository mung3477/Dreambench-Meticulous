# Human evaluation and ImageReward scale318

## Objective
Enable MetMag versus original and ImageReward human comparisons, and train an ImageReward-selected FLUX Flow-DPO adapter for comparison with the existing MetMag adapter.

## Scope
Preserve all existing results and votes. Reuse existing candidate images and FLUX base; do not retrain MetMag or change Qwen assets.

## Inputs
The scale318 candidate JSONL has four image candidates per train ID with prompt and original reference. Existing MetMag pair IDs define the 241-ID target pool. The manifest contains 50 held-out test rows. The SQLite evaluations table stores prior MetMag/DINO votes.

## Behavior
Viewer displays existing images and permits independent MetMag versus base, DINO, or ImageReward votes, with tie as an option. Votes autosave, survive reload, and keep history. Missing images disable evaluation. Existing MetMag/DINO votes remain readable. ImageReward scores candidates with their prompts, selects unique extrema for each eligible ID, and excludes tied extrema. Train from FLUX base for 200 steps, save every 50 steps, and generate 50 test images per checkpoint under separate paths.

## Data model and persistence
Identify comparisons by sample ID, comparison type, and concrete image paths; retain timestamp and history. Preserve existing SQLite rows and their meanings. Keep scores, pair audit, training configuration, checkpoints, and generation settings in a separate ImageReward run directory.

## Interfaces
Viewer supplies a comparison selector and three choice buttons, with status and previous selection. Existing evaluation API remains backward-compatible for MetMag versus DINO. Scripts use local model assets and explicit paths.

## Validation and error handling
Reject invalid votes, unknown comparisons, missing images, missing scores, duplicate IDs, and train/test overlap. Report score ties and any difference from the 241-ID target. Do not overwrite existing experiment data.

## Constraints
Keep inference settings and seed aligned with prior FLUX evaluation. Use available GPUs after checking capacity; no GPU use during conflicting workloads. No model download without informing the user.

## Deliverables
Viewer changes and automated tests, ImageReward scores and pair audit, 200-step adapter and four checkpoints, held-out samples and accessible comparison view.

## Acceptance criteria
- [ ] Original and ImageReward comparisons save and reload independently; prior DINO votes remain readable.
- [ ] Tests cover comparison separation, vote history, missing images, and invalid inputs.
- [ ] Scores and pair audit identify coverage, ties, common IDs, and test separation.
- [ ] ImageReward training starts from FLUX base and completes 200 steps with four checkpoints.
- [ ] Each checkpoint generates 50 valid test images with the established settings.
- [ ] Viewer serves MetMag and ImageReward results without disturbing prior data.
