# Spatial-relation patch-swap stress test

## Objective
Create controlled reference-image perturbations by exchanging small fine-detail patches, then evaluate each perturbed image against its clean reference in fine-only and coarse-and-fine rubric modes.

## Scope
Build CPU-only images and evaluator pair manifests from existing fine-only rubric detections. Keep source images untouched. Use the existing bbox-crop evaluator for fresh detection and judgement. Do not change evaluator behavior or run model inference in the builder.

## Inputs
- Reference tree: `raw_meta_<category>/<asin>/reference.jpg`.
- Fine-only rubric directory: one JSON file per category/ASIN, supporting the evaluator's list, `{rubrics: [...]}`, and title-to-description formats.
- BBox detection cache: evaluator mapping from portable cache keys to boxes using pixel `[y0, x0, y1, x1]` coordinates.
- Configurable maximum target area fraction, deterministic seed, category/ASIN filters, and output directory.

## Behavior
For each reference, match fine rubric titles to cached boxes in evaluator order; retain valid, non-overlapping boxes no larger than the configured image-area fraction. Deterministically shuffle and pair the eligible targets. For each pair, copy both rectangular patches from the clean image and overlay each at the center of the other target bbox without resizing; source pixels remain in place, and overlays are clipped only at image boundaries. Skip references with fewer than two eligible targets. Save one lossless PNG perturbed image, a pairs JSON comparing clean and perturbed images, and a manifest recording source boxes, overlay positions, seed, and skipped references.

The pairs JSON is evaluated twice with the existing evaluator: once with `amzn-fine`, once with `amzn` (coarse-and-fine). Each run uses a separate fresh detection cache, output directory, and rating directory so both clean and perturbed images are redetected and results cannot collide.

## Data model and persistence
Pair IDs are stable `spatial_swap_<category>_<asin>` keys. Outputs are separate from source data. Manifest rows record source/output paths, target titles/boxes, and skipped reason. No existing ratings or caches are modified by the builder.

## Interfaces
Provide a Python CLI for perturbation generation and documented evaluator commands for both modes. The CLI supports an eligible-reference limit, verified reuse of completed artifacts only when generation options and bbox-cache SHA-256 match, and in-place extension with a larger limit that preserves the existing image prefix byte-identically. The evaluator pair record uses `ref_image`, `sdg_image`, `sample_key`, `category`, `asin`, and `rubric_key`.

## Validation and error handling
Reject missing inputs, malformed cache/rubric schemas, invalid boxes, duplicate output locations, or missing source images with a clear nonzero exit. Unit tests cover cache-key compatibility, deterministic selection, patch exchange, no-op skipping, and pair-record schema. Never overwrite source images.

## Constraints
The builder requires Pillow and Python standard-library modules only; it must not import model/GPU dependencies. Native-size overlays can partially cover a destination or extend beyond its bbox; source details are not erased. Record this limitation in documentation.

## Deliverables
Builder script, bbox-size analysis script, unit tests, usage/evaluation documentation, and this specification.

## Acceptance criteria
- [ ] Builder selects fine targets by matching rubric titles to cached labels/descriptions and filters boxes by area fraction.
- [ ] Size analysis reports normalized bbox-area histogram and quantiles using the same target matching and overlap rules as the builder.
- [ ] Same seed and inputs produce the same selected target pairs and image pixels.
- [ ] Each selected pair's source patches overlay the other bbox centers at native pixel dimensions, without resizing or deleting source pixels.
- [ ] Pair JSON is accepted by the existing evaluator and compares each clean reference to its perturbed copy.
- [ ] Documentation runs fine-only and coarse-and-fine modes with independent fresh caches and result directories, with detection and judging in separate processes.
- [ ] Unit tests pass without loading a VLM or GPU model.
