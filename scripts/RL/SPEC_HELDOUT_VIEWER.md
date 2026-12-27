# Held-out model comparison

## Objective
Generate matched held-out base and DINO DPO outputs and display them beside the reference and MetMag DPO outputs.

## Scope
Use the existing 50 test examples and inference settings; provide a local browser comparison viewer. Streamlit is unavailable in the existing environments, so use the Python standard library without downloads. Do not score images or change training.

## Inputs
Read the existing MetMag JSONL manifest with `id`, `split`, `prompt`, and `original_reference`. Read the existing FLUX.2 Klein model and, for DINO, its completed final LoRA. Generated images use `raw_meta_<category>/<asin>/<variation>.png` under each run's `results/images`.

## Behavior
Generate base and DINO outputs with the same model, original reference, prompt, per-item seed 12, 1024 square resolution, four steps, guidance 1.0, dtype and preprocessing as the MetMag run. Never start DINO generation before a successful final checkpoint exists. Show four labeled columns for the selected test ID; display an explicit placeholder if a file is missing.

## Data model and persistence
Match images using stable category/ASIN/variation IDs, not row position. Preserve existing runs; write new uniquely named runs and save per-run settings and selected inputs. No UI edits or ratings are persisted.

## Interfaces
Browser selection of test item with reference, base, MetMag DPO and DINO DPO columns and the prompt. Configurable input paths allow later runs to be substituted. Generation uses the existing CLI with optional LoRA and records its presence or absence.

## Validation and error handling
Reject invalid manifest IDs and missing references. Display missing outputs without crashing. Tests cover path resolution and matching and test-only selection; launch the app and verify it responds. Record generation exit status, progress and GPU resources in heartbeat logs.

## Constraints
Use existing dependencies or a separately managed environment, never alter the shared training environment. Avoid downloads unless necessary for the viewer and confirmed by the user. Use GPU 2 for generation; leave GPU 3 training untouched.

## Deliverables
Generation CLI changes, browser viewer, tests and run instructions; completed base and DINO outputs when their prerequisites are met.

## Acceptance criteria
- [ ] Base and DINO generation use the same test IDs and inference settings as MetMag and retain per-run provenance.
- [ ] The viewer shows four correctly matched, labeled images and prompt for each selected test ID.
- [ ] Missing generated files produce a visible placeholder rather than an exception.
- [ ] Tests pass and the browser server responds; limitations are reported.
