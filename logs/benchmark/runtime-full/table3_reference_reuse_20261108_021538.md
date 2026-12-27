# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)

- Base artifact: `table3_reference_reuse_20261107_153642.json`; rerun merged: `table3_reference_reuse_20261108_021242.json`.
- Every row: 100 (reference, generated) pairs; only the number
of distinct reference images changes. `rubric_items` is the
average rubric-item count per pair, held fixed across rows.

#### M1 — no reference reuse

| unique refs | pairs | total (s) | ref det (s) | ref det req | engine | merged |
|---|---|---|---|---|---|---|
| 100 | 100 | 5884.05 | 5423.117 | 100 | default | base |
| 90 | 100 | 5080.758 | 4657.812 | 100 | default | base |
| 80 | 100 | 4493.073 | 4026.295 | 100 | default | base |
| 70 | 100 | 3984.866 | 3649.427 | 100 | default | from table3_reference_reuse_20261108_021242.json |
| 60 | 100 | 3625.828 | 3224.842 | 100 | default | base |
| 50 | 100 | 3102.522 | 2675.751 | 100 | default | base |

#### M2 — in-run reference reuse

| unique refs | pairs | total (s) | ref det (s) | ref det req | engine | merged |
|---|---|---|---|---|---|---|
| 100 | 100 | 5758.202 | 5305.955 | 100 | default | base |
| 90 | 100 | 5073.523 | 4648.616 | 90 | default | base |
| 80 | 100 | 4473.565 | 4000.333 | 80 | default | base |
| 70 | 100 | 3907.376 | 3587.973 | 70 | default | base |
| 60 | 100 | 3572.531 | 3170.264 | 60 | default | base |
| 50 | 100 | 2988.11 | 2561.056 | 50 | default | base |

### Speedup (M1 total / M2 total)

| unique refs | M1 total (s) | M2 total (s) | speedup |
|---|---|---|---|
| 100 | 5884.05 | 5758.202 | 1.02 |
| 90 | 5080.758 | 5073.523 | 1.0 |
| 80 | 4493.073 | 4473.565 | 1.0 |
| 70 | 3984.866 | 3907.376 | 1.02 |
| 60 | 3625.828 | 3572.531 | 1.01 |
| 50 | 3102.522 | 2988.11 | 1.04 |
