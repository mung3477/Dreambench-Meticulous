# Table 2 — MetMag optimization ablation

- Pairs: 643 | seed: 42 | manifest table2 | samples_dir `/workspace/woosung/commercial-dreambench/samples/amzn/original`
- M0 = vLLM batch-1, no caching; M1 = batched; M2 = batched + in-run reference-detection reuse; M3 = precomputed reference detections (from a M2 cache).
- Phase split: `ref_detection_s` (reference images), `gen_detection_s` (generated images), `crop_judge_s` (crop extraction + Ours-VLM judging), `engine_swap_s` (detect-engine release + judge-engine load; only for the 32B detector + 8B judge pair, which cannot both hold memory on one 80 GiB card). `total_s` is all phases plus registry/aggregation; `load_s` is excluded from every phase.
- `peak_gpu_mib` from `nvidia-smi` polling; it is the max over the detector-engine and judge-engine phases.
- Request counts (`ref det req` / `gen det req` / `judge req`) record images detected or crop pairs judged, so the speedup is attributable: M1 issues one reference-detection request per pair, M2 one per unique reference, M3 zero (precomputed). `vlm calls` counts the actual vLLM `generate()` invocations — the batching metric — so batched variants can be compared with batch-1 M0 directly.

| variant | cache | det batch | vlm batch | ref det (s) | gen det (s) | crop judge (s) | engine swap (s) | total (s) | load (s) | peak GPU (MiB) | ref det req | gen det req | judge req | vlm calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 | precomputed | 32 | 8 | 0.0 | 50.896 | 14.554 | 77.353 | 142.817 | 145.344 | 77731.0 | 0 | 4 | 14 | 1 | 0 |
