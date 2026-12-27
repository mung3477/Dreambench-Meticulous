# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)

- Every row: 100 (reference, generated) pairs; only the number of distinct reference images changes (100/90/80/70/60/50). Average rubric items per pair is held fixed across rows and reported in `rubric_items`.
- M1 = batched detection, no in-run reference reuse. M2 = batched + in-run reference-detection reuse. `speedup` = M1 total / M2 total.
- `swap` = detector-engine release + judge-engine load, charged once inside `total_s` for both variants (the 32B detector and the 8B judge cannot both hold memory on one 80 GiB card).

#### M1 — no reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 100 | 100 | 14.3 | 5884.05 | 5423.117 | 100 | 412.138 | 100 | 10.64 | 14 | 38.131 |
| 90 | 100 | 90 | 14.17 | 5080.758 | 4657.812 | 100 | 380.694 | 100 | 12.728 | 38 | 29.488 |
| 80 | 100 | 80 | 14.18 | 4493.073 | 4026.295 | 100 | 428.219 | 100 | 8.606 | 15 | 29.85 |
| 70 | 100 | 70 | 14.2 |  |  |  |  |  |  |  | 0.0 |
| 60 | 100 | 60 | 14.35 | 3625.828 | 3224.842 | 100 | 358.39 | 100 | 12.691 | 38 | 29.884 |
| 50 | 100 | 50 | 14.34 | 3102.522 | 2675.751 | 100 | 387.379 | 100 | 9.778 | 29 | 29.593 |

#### M2 — in-run reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 100 | 100 | 14.3 | 5758.202 | 5305.955 | 100 | 412.356 | 100 | 10.304 | 14 | 29.566 |
| 90 | 100 | 90 | 14.17 | 5073.523 | 4648.616 | 90 | 381.648 | 100 | 13.373 | 38 | 29.864 |
| 80 | 100 | 80 | 14.18 | 4473.565 | 4000.333 | 80 | 432.913 | 100 | 8.274 | 15 | 31.994 |
| 70 | 100 | 70 | 14.2 | 3907.376 | 3587.973 | 70 | 283.361 | 100 | 6.374 | 12 | 29.628 |
| 60 | 100 | 60 | 14.35 | 3572.531 | 3170.264 | 60 | 359.085 | 100 | 13.536 | 38 | 29.626 |
| 50 | 100 | 50 | 14.34 | 2988.11 | 2561.056 | 50 | 387.305 | 100 | 9.884 | 29 | 29.842 |

### Speedup (M1 total / M2 total)

| unique refs | pairs | rubric items | M1 total (s) | M2 total (s) | speedup |
|---|---|---|---|---|---|
| 100 | 100 | 14.3 | 5884.05 | 5758.202 | 1.02 |
| 90 | 100 | 14.17 | 5080.758 | 5073.523 | 1.0 |
| 80 | 100 | 14.18 | 4493.073 | 4473.565 | 1.0 |
| 70 | 100 | 14.2 |  | 3907.376 |  |
| 60 | 100 | 14.35 | 3625.828 | 3572.531 | 1.01 |
| 50 | 100 | 14.34 | 3102.522 | 2988.11 | 1.04 |
