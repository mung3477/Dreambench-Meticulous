# Per-pair runtime comparison

- Cache policy: **cold** | timing mode: **perpair**
- Pairs: 100 | pool: 466 | seed: 42 | max/gen-per-subject: 1 | built 2026-10-22 15:20:12 KST
- Per-pair = full scoring of one (ref, gen) pair from scratch: image I/O + preprocessing + scoring, no cross-pair caching. One-time model load is reported separately (load_s) and excluded from per-pair latency.

| policy | mode | method | load (s) | total (s) | n | mean (ms) | median (ms) | std | p95 | 95% CI | errors | projected total (h) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold | batched | bbox-crop | 92.84 | 277.15 | 100 | 2771.5 |  |  |  |  | 0 | 0.385 |
| cached | batched | bbox-crop | 73.93 | 35.9 | 100 | 359.01 |  |  |  |  | 0 | 0.067 |
| cached-refonly | batched | bbox-crop | 83.7 | 154.76 | 100 | 1547.58 |  |  |  |  | 0 | 0.224 |
| cold | batched | clip | 6.73 | 9.66 | 100 | 96.58 |  |  |  |  | 0 | 0.014 |
| cold | batched | dino | 3.48 | 8.06 | 100 | 80.58 |  |  |  |  | 0 | 0.011 |
| cold | batched | dreambench_pp | 82.99 | 38.47 | 100 | 384.67 |  |  |  |  | 0 | 0.073 |
| cold | batched | keypoint | 17.29 | 302.63 | 100 | 3026.32 |  |  |  |  | 0 | 0.397 |
| cold | batched | qwen3-embedding | 13.21 | 68.89 | 100 | 688.91 |  |  |  |  | 0 | 0.093 |
| cold | batched | viescore | 79.93 | 70.17 | 100 | 701.69 |  |  |  |  | 0 | 0.113 |
| cold | batched | vsm | 41.33 | 191.17 | 100 | 1911.7 |  |  |  |  | 0 | 0.259 |
| cold | perpair | bbox-crop | 72.29 | 874.86 | 100 | 8748.65 | 7829.52 | 4452.34 | 22142.06 | 872.66 | 0 | 1.153 |
| cold | perpair | clip | 2.77 | 8.76 | 100 | 87.61 | 83.89 | 32.39 | 139.21 | 6.35 | 0 | 0.012 |
| cold | perpair | dino | 1.84 | 11.55 | 100 | 115.54 | 132.44 | 34.56 | 150.4 | 6.77 | 0 | 0.015 |
| cold | perpair | dreambench_pp | 88.99 | 55.32 | 100 | 553.23 | 544.47 | 71.21 | 709.62 | 13.96 | 0 | 0.096 |
| cold | perpair | keypoint | 19.03 | 315.91 | 100 | 3159.13 | 3355.74 | 875.0 | 4441.77 | 171.5 | 0 | 0.414 |
| cold | perpair | qwen3-embedding | 12.57 | 67.29 | 100 | 672.9 | 770.14 | 182.4 | 813.39 | 35.75 | 0 | 0.091 |
| cold | perpair | viescore | 75.88 | 298.46 | 100 | 2984.59 | 2909.19 | 400.42 | 3845.15 | 78.48 | 0 | 0.407 |
| cold | perpair | vsm | 41.85 | 188.44 | 100 | 1884.39 | 1975.67 | 242.82 | 2182.9 | 47.59 | 0 | 0.256 |
