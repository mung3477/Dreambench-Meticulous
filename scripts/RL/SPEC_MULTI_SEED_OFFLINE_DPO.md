# Multi-candidate offline Flow-DPO feasibility pilot

## Objective
Test whether a small, reproducible pool of same-condition generated candidates can be scored by MetMag and DINOv2 and converted into separate offline Flow-DPO datasets.

## Scope
Use 16 deterministic training examples from the existing subject-disjoint manifest. Each example has four candidates: its existing `original` rung image plus three new FLUX.2 Klein samples. Score the exact same candidate pool with MetMag and DINOv2, create one winner/loser pair per reward and prompt, then run bounded Flow-DPO feasibility training for both. This is initial-policy rollout data followed by offline DPO, not iterative online RL. Do not include validation/test subjects or claim online policy improvement.

## Inputs
Use `metmag-dpo-pairs_2026-11-18/pairs.jsonl`, original-rung images/scores and local FLUX.2 Klein. Existing candidate is the `original` rung image with its existing MetMag score; score all four candidates with DINOv2 CLS-token cosine similarity against the same original reference. New candidates use that reference and prompt, FLUX.2-klein-9B, 1024 square, 4 steps, guidance 1.0, bf16, and one `torch.Generator` initialized once at seed 12 and consumed continuously in stable manifest/candidate order. Reuse evaluations only when image/reference identity, model and preprocessing configuration match exactly.

## Behavior
1. Select the first 16 train rows in stable manifest order and validate unique IDs, files, prompts, and original-reference identity.
2. Materialize the existing original-rung image as candidate 0. Generate candidates 1-3 in fixed order with the continuous generator; do not reseed between images. Record the legacy candidate's unknown per-image RNG offset rather than pretending it is from the new stream.
3. Score all four candidates using MetMag bbox-crop and DINOv2 global CLS-token cosine similarity to the same original reference. Reuse an existing MetMag score only when its candidate image and evaluator provenance match; evaluate missing MetMag candidates. Score the shared pool with DINOv2 and persist image/reference hashes, model fingerprint and preprocessing settings. Fail closed on invalid or missing scores.
4. For each reward independently, choose unique maximum and minimum candidates; exclude and audit ties. Pair manifests share IDs/splits but may select different candidates.
5. Run no more than 1-5 training updates per reward as a feasibility smoke first. Do not launch an extended run automatically.

## Data model and persistence
Persist candidate records with stable example ID, candidate index, seed-stream order, image/reference/prompt, reward scores, bbox/evaluation cache keys and provenance. Persist separate MetMag/DINOv2 pair manifests, tie/exclusion audit, configs, logs, and checkpoints in a new task-named directory. Preserve all prior runs and caches.

## Interfaces
Provide CLI entry points for bounded candidate generation, scoring/cache audit and pair building, plus reproducible training commands. Use available GPUs only after checking current memory; maintain a heartbeat for generation/evaluation/training jobs.

## Validation and error handling
Test deterministic candidate order, single-generator consumption, candidate-0 hash/reference checks, cache-key exactness, reward-specific extrema, tie handling, and subject split preservation. Report missing cache hits and evaluation failures by example/candidate. Before training, assert pair roles are distinct and winner score is strictly greater than loser score for that reward.

## Constraints
Preserve the already downloaded ImageReward files under `/dataset/woosung/models/imagereward-v1_2026-11-18`, but do not use them for this pilot. Do not modify the shared training environment or existing runs. Keep this pilot to 16 train examples and at most five updates. Reuse reference detection cache only when image content and evaluator config match. MetMag and DINOv2 reward choices are separate offline comparisons. Use four GPUs across generation/evaluation/training phases while preserving the single continuous RNG stream; do not parallelize individual generation calls in a way that changes RNG consumption order.

## Deliverables
Pilot specification, data-generation/scoring/pair-building code and tests, candidate and pair manifests, cache-reuse audit, and bounded smoke results or a documented blocker.

## Acceptance criteria
- [ ] Exactly 16 train examples are selected deterministically, with no validation/test IDs.
- [ ] Each has one verified original-rung candidate and three newly sampled candidates using one continuous seeded generator in stable order.
- [ ] Both reward evaluators score the same candidate IDs under the same prompt/reference condition; every reused cache entry has matching identity/config provenance.
- [ ] Separate MetMag and DINOv2 pair manifests contain only strict, unique extrema and preserve subject split membership; ties/failures are audited.
- [ ] Tests and 1-5 update smoke runs pass, or any blocker is reported with evidence; no extended training starts without approval.
