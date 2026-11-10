# Runtime summary — Table 1/2/3 (paper)

Sources:

- **Table 1** `logs/benchmark/runtime-full/table1_runtime_20261108_011101.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261106_145843.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261106_152225.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261106_152632.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261106_235251.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261107_233527.json`
- **Table 2** `logs/benchmark/runtime-full/table2_ablation_20261107_235947.json`
- **Table 3** `logs/benchmark/runtime-full/table3_reference_reuse_20261108_021538.json`

All values are copied verbatim from those artifacts. `engine` is the
detector engine setting recorded for that row;
`engine default` = the run did not pin `enable_prefix_caching`.

## Table 1 — method runtime (full pair pool, 643 pairs)

| method / row | condition | load (s) | total (s) | ref det (s) | gen det (s) | judge (s) | engine | notes |
|---|---|---|---|---|---|---|---|---|
| clip | n=643 | 3.71 | 22.11 | — | — | — | no vLLM engine (embedding model) |  |
| dino | n=643 | 0.12 | 20.37 | — | — | — | no vLLM engine (embedding model) |  |
| dreambench_pp | n=643 | 33.97 | 69.57 | — | — | — | vLLM 8B VLM |  |
| keypoint | n=643 | 16.77 | 2076.11 | — | — | — | no vLLM engine (OmniGlue TF, .venv-AKI) | total_s/n/peak from table1_runtime_20261108_010708.json (.venv-AKI) |
| metmag | n=643 | 89.19 | 23987.25 | — | — | — | vLLM 32B detector + 8B judge (batched) | total_s/n/peak from table2_ablation_20261107_233527.json variant=M2 |
| viescore | n=643 | 28.46 | 141.34 | — | — | — | vLLM 8B VLM |  |

## Table 2 — MetMag ablation (643 pairs)

| method / row | condition | load (s) | total (s) | ref det (s) | gen det (s) | judge (s) | engine | notes |
|---|---|---|---|---|---|---|---|---|
| MetMag M0 | cache=none | 93.03 | 36832.11 | 32819.601 | 3942.625 | 35.543 | engine default | swap=34.09s |
| MetMag M1 | cache=none | 86.24 | 24258.40 | 22812.330 | 1400.814 | 12.515 | engine default | swap=32.64s |
| MetMag M2 | cache=in_memory | 93.09 | 23987.25 | 22561.199 | 1388.084 | 8.187 | engine default | swap=29.65s |
| MetMag M3 | cache=precomputed | 95.16 | 1359.55 | 0.000 | 1310.928 | 13.968 | engine default | swap=34.39s |

## Table 3 — reference reuse (100 pairs per composition)

| method / row | condition | load (s) | total (s) | ref det (s) | gen det (s) | judge (s) | engine | notes |
|---|---|---|---|---|---|---|---|---|
| MetMag M1 | 100 unique refs / 100 pairs | — | 5884.05 | 5423.117 | 412.138 | 10.640 | prefix caching engine default |  |
| MetMag M2 | 100 unique refs / 100 pairs | — | 5758.20 | 5305.955 | 412.356 | 10.304 | prefix caching engine default |  |
| MetMag M1 | 90 unique refs / 100 pairs | — | 5080.76 | 4657.812 | 380.694 | 12.728 | prefix caching engine default |  |
| MetMag M2 | 90 unique refs / 100 pairs | — | 5073.52 | 4648.616 | 381.648 | 13.373 | prefix caching engine default |  |
| MetMag M1 | 80 unique refs / 100 pairs | — | 4493.07 | 4026.295 | 428.219 | 8.606 | prefix caching engine default |  |
| MetMag M2 | 80 unique refs / 100 pairs | — | 4473.56 | 4000.333 | 432.913 | 8.274 | prefix caching engine default |  |
| MetMag M1 | 70 unique refs / 100 pairs | — | 3984.87 | 3649.427 | 263.037 | 10.247 | prefix caching engine default |  |
| MetMag M2 | 70 unique refs / 100 pairs | — | 3907.38 | 3587.973 | 283.361 | 6.374 | prefix caching engine default |  |
| MetMag M1 | 60 unique refs / 100 pairs | — | 3625.83 | 3224.842 | 358.390 | 12.691 | prefix caching engine default |  |
| MetMag M2 | 60 unique refs / 100 pairs | — | 3572.53 | 3170.264 | 359.085 | 13.536 | prefix caching engine default |  |
| MetMag M1 | 50 unique refs / 100 pairs | — | 3102.52 | 2675.751 | 387.379 | 9.778 | prefix caching engine default |  |
| MetMag M2 | 50 unique refs / 100 pairs | — | 2988.11 | 2561.056 | 387.305 | 9.884 | prefix caching engine default |  |

### Provenance

- **keypoint**: measured under .venv-AKI (omniglue weights), same manifest and seed as the sweep (source `table1_runtime_20261108_010708.json`, row ``; kept from Table 1: none)
- **metmag**: Table 1 MetMag is the deployed pipeline = Table 2 M2 policy; the values are the same measurement, not a rerun. (source `table2_ablation_20261107_233527.json`, row `variant=M2`; kept from Table 1: load_s)

### Prefix-caching A/B (§5) — MetMag M1, same composition

Both legs ran `--reuse_comps 50:100 --variant M1` on the same composition. Leg A used the engine's own `enable_prefix_caching` default, leg B forced it off; the resolved setting for each leg is recorded in its own artifact (`impl.prefix_caching_ab`).

| metric | Leg A | Leg B | B − A |
|---|---|---|---|
| reference detection (s) | 2574.652 | 2613.96 | +39.3 |
| reference detection requests | 100 | 100 | +0 |
| generated detection (s) | 409.716 | 415.889 | +6.2 |
| crop judge (s) | 14.209 | 14.563 | +0.4 |
| total (s) | 3057.336 | 3104.024 | +46.7 |

- Engine: Leg A `enable_prefix_caching=default`, Leg B `enable_prefix_caching=off`.
- Full record: `logs/benchmark/runtime-full/prefix_caching_ab_20261108_040602.md`

