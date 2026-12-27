# Per-pair runtime comparison

- Cache policy: **cold** | timing mode: **perpair**
- Pairs: 100 | pool: 466 | seed: 42 | max/gen-per-subject: 1 | built 2026-10-22 15:46:22 KST
- Per-pair = full scoring of one (ref, gen) pair from scratch: image I/O + preprocessing + scoring, no cross-pair caching. One-time model load is reported separately (load_s) and excluded from per-pair latency.

| policy | mode | method | load (s) | total (s) | n | mean (ms) | median (ms) | std | p95 | 95% CI | errors | projected total (h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold | perpair | bbox-crop | 72.29 | 874.86 | 100 | 8748.65 | 7829.52 | 4452.34 | 22142.06 | 872.66 | 0 | 1.153 |
