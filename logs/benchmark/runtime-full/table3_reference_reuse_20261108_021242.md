# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)

- Every row: 100 (reference, generated) pairs; only the number of distinct reference images changes (70). Average rubric items per pair is held fixed across rows and reported in `rubric_items`.
- M1 = batched detection, no in-run reference reuse. M2 = batched + in-run reference-detection reuse. `speedup` = M1 total / M2 total.
- `swap` = detector-engine release + judge-engine load, charged once inside `total_s` for both variants (the 32B detector and the 8B judge cannot both hold memory on one 80 GiB card).

#### M1 — no reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 100 | 70 | 14.2 | 3984.866 | 3649.427 | 100 | 263.037 | 100 | 10.247 | 12 | 62.037 |

#### M2 — in-run reference reuse

| unique refs | pairs | distinct refs | rubric items | total (s) | ref det (s) | ref det req | gen det (s) | gen det req | judge (s) | judge req | swap (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 70 | 100 |  | 14.2 |  |  |  |  |  |  |  |  |

### Speedup (M1 total / M2 total)

| unique refs | pairs | rubric items | M1 total (s) | M2 total (s) | speedup |
|---|---|---|---|---|---|
| 70 | 100 | 14.2 | 3984.866 |  |  |
