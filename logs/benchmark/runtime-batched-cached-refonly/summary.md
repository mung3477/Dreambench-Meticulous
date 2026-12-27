# Per-pair runtime comparison

- Cache policy: **cached** | timing mode: **batched**
- Batched mode: production-style batching (VIEScore/DreamBench++ chunk=8; bbox-crop detection/judge batch=128). `total_s` = wall time to evaluate all listed pairs in one production run (model load excluded).
- Pairs: 100 | pool: 466 | seed: 42 | max/gen-per-subject: 1 | built 2026-10-22 15:46:22 KST
- Per-pair = full scoring of one (ref, gen) pair from scratch: image I/O + preprocessing + scoring, no cross-pair caching. One-time model load is reported separately (load_s) and excluded from per-pair latency.

| policy | mode | method | load (s) | total (s) | n | mean (ms) | median (ms) | std | p95 | 95% CI | errors | projected total (h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cached | batched | bbox-crop | 83.7 | 154.76 | 100 | 1547.58 |  |  |  |  | 0 | 0.224 |
