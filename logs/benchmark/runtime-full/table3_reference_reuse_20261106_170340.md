# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)

- Every row: 5 (reference, generated) pairs; only the number of distinct reference images changes (100/90/80/70/60/50). Average rubric items per pair is held fixed across rows and reported in `rubric_items`.
- M1 = batched detection, no in-run reference reuse. M2 = batched + in-run reference-detection reuse. `speedup` = M1 total / M2 total.
- `swap` = detector-engine release + judge-engine load, charged once inside `total_s` for both variants (the 32B detector and the 8B judge cannot both hold memory on one 80 GiB card).

#### M1 — no reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 5 | 5 | 12.6 | 397.167 | 236.086 | 5 | 87.52 | 5 | 14.378 | 14 | 59.173 |
| 90 | 5 | 5 | 14.4 | 414.422 | 261.211 | 5 | 86.843 | 5 | 13.566 | 13 | 52.759 |
| 80 | 5 | 5 | 13.4 | 376.943 | 250.768 | 5 | 86.419 | 5 | 9.139 | 15 | 30.543 |
| 70 | 5 | 5 | 14.8 | 328.464 | 255.072 | 5 | 37.027 | 5 | 6.745 | 12 | 29.492 |
| 60 | 5 | 5 | 15.6 | 398.63 | 267.881 | 5 | 89.038 | 5 | 11.037 | 13 | 30.648 |
| 50 | 5 | 5 | 16.2 | 398.367 | 269.815 | 5 | 89.126 | 5 | 9.093 | 15 | 30.274 |

#### M2 — in-run reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 5 | 5 | 12.6 | 365.981 | 236.869 | 5 | 88.74 | 5 | 10.487 | 14 | 29.79 |
| 90 | 5 | 5 | 14.4 | 391.817 | 261.84 | 5 | 88.936 | 5 | 10.958 | 13 | 30.075 |
| 80 | 5 | 5 | 13.4 | 374.617 | 249.956 | 5 | 86.213 | 5 | 8.995 | 15 | 29.373 |
| 70 | 5 | 5 | 14.8 | 327.7 | 254.729 | 5 | 36.887 | 5 | 6.849 | 12 | 29.229 |
| 60 | 5 | 5 | 15.6 | 396.862 | 266.792 | 5 | 88.996 | 5 | 11.029 | 13 | 30.018 |
| 50 | 5 | 5 | 16.2 | 397.803 | 268.964 | 5 | 89.161 | 5 | 9.139 | 15 | 30.53 |

### Speedup (M1 total / M2 total)

| unique refs | pairs | rubric items | M1 total (s) | M2 total (s) | speedup |
|---|---|---|---|---|---|
| 100 | 5 | 12.6 | 397.167 | 365.981 | 1.09 |
| 90 | 5 | 14.4 | 414.422 | 391.817 | 1.06 |
| 80 | 5 | 13.4 | 376.943 | 374.617 | 1.01 |
| 70 | 5 | 14.8 | 328.464 | 327.7 | 1.0 |
| 60 | 5 | 15.6 | 398.63 | 396.862 | 1.0 |
| 50 | 5 | 16.2 | 398.367 | 397.803 | 1.0 |
