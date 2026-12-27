# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)

- Every row: 100 (reference, generated) pairs; only the number of distinct reference images changes (50). Average rubric items per pair is held fixed across rows and reported in `rubric_items`.
- M1 = batched detection, no in-run reference reuse. M2 = batched + in-run reference-detection reuse. `speedup` = M1 total / M2 total.
- `swap` = detector-engine release + judge-engine load, charged once inside `total_s` for both variants (the 32B detector and the 8B judge cannot both hold memory on one 80 GiB card).

#### M1 — no reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 100 | 50 | 14.4 | 3057.336 | 2574.652 | 100 | 409.716 | 100 | 14.209 | 29 | 58.727 |

#### M2 — in-run reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 100 |  | 14.4 |  |  |  |  |  |  |  | 0.0 |

### Speedup (M1 total / M2 total)

| unique refs | pairs | rubric items | M1 total (s) | M2 total (s) | speedup |
|---|---|---|---|---|---|
| 50 | 100 | 14.4 | 3057.336 |  |  |
