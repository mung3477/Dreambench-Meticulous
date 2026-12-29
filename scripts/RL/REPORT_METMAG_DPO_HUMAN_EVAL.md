# MetMag-DPO Human Evaluation Report (FLUX.2-Klein scale318)

> Recorded 2026-12-29 from the submitted report. Two numbers were corrected against the
> experiment artifacts on the day of recording (214 → **241** preference pairs, 48 → **50**
> held-out subjects); see the Provenance appendix below. The report text itself is otherwise
> verbatim.

## Experimental setup

We used FLUX.2-Klein-9B and generated candidate images for randomly selected 318 training
subjects in DreamBench-Detail using four seeds per subject (1,272 candidates). We constructed
241 offline preference pairs and compared MetMag, DINOv2, and ImageReward as preference
signals. All three DPO variants used the same candidate images, training configurations, and
200 optimization steps. We evaluated the resulting models on 50 held-out subjects.

## Human evaluation

MetMag DPO consistently outperforms the original model and both baseline DPO variants in
pairwise judgments of subject-detail fidelity.

| Comparison          | MetMag DPO preferred | Baseline preferred | Tie  |
|---------------------|---------------------:|-------------------:|-----:|
| vs. Original        |               40.8%  |              8.2%  | 51.0% |
| vs. ImageReward DPO |               68.0%  |             18.0%  | 14.0% |
| vs. DINOv2 DPO      |               62.5%  |              6.3%  | 31.3% |

*Table 1. Human pairwise evaluation of subject-detail fidelity on 50 held-out subjects.*

Raw vote counts at transfer time (`human-evaluation.sqlite3`, dataset `318`, step `200`,
148 evaluations total): vs Original 20/4/25 (n=49), vs ImageReward 34/9/8 (n=51 — the table
percentages correspond to the 34/9/7 snapshot taken at report time; one additional tie vote
has since arrived), vs DINOv2 30/3/15 (n=48).

## Prompt adherence and image quality

We additionally evaluated whether these improvements compromise broader generation quality.

| Model            | ImageReward ↑ | CLIP similarity ↑ | LAION-Aesthetics v2 ↑ |
|------------------|--------------:|------------------:|----------------------:|
| Original         |        1.0415 |            0.2718 |                5.3682 |
| MetMag DPO       |        1.0713 |            0.2715 |                5.3555 |
| DINOv2 DPO       |        1.0415 |            0.2712 |                5.3578 |
| ImageReward DPO  |        1.0422 |            0.2719 |                5.3584 |

*Table 2. Automatic evaluation on held-out subjects (50 items × 4 models = 200 scored images).*

MetMag DPO achieves the highest ImageReward score while maintaining comparable CLIP similarity
and aesthetic quality to the original model.

## Provenance & artifact cross-check (2026-12-29)

Artifacts live in the private HF dataset `mung3477/metmag-dpo-heldout-eval` (revision
`238e370bdf4b7823cffb2c3a0c9e754bb9364155`), root folder `metmag-dpo-human-eval/`, which
mirrors into `/dataset/woosung/models/` on the experiment server.

- **318 training subjects** = 283 source-train + 35 source-val subjects
  (`train-flow-dpo-200-scale318_2026-11-18/README.md`, `pairs/audit.json` `subjects.train`);
  4 seeds/subject → `candidate_count: 1272`.
- **241 matched preference pairs** per reward — `pairs/audit.json`
  `matched_pairs_per_reward` (metmag 241, dinov2 241), `pairs/metmag_pairs.jsonl` =
  `pairs/dinov2_pairs.jsonl` = 241 lines, and both training runs' `selected.json` lists hold
  241 entries. *The submitted report said 214; corrected to the artifact value.*
- **50 held-out test items** — `pairs/audit.json` `subjects.test: 50`, 50 distinct
  `item_id`s in the vote DB, 50 PNGs per model/checkpoint in every `heldout-test-*` tree
  (the 50 items span 36 distinct category/ASIN subjects). *The submitted report said 48
  held-out subjects; corrected to 50.*
- **Table 2** reproduces exactly from
  `heldout-imagereward-dpo-metrics_2026-11-19/comparison_summary_4models.json` (per-model
  means over the 50 held-out items; metric definitions in the same file).
- **Table 1** percentages reproduce from `human-evaluation.sqlite3` vote tallies
  (`evaluations` table, columns `item_id, dataset, step, metmag_image, dinov2_image,
  choice`); raw counts above.
- Related code: `scripts/RL/heldout_viewer.py` (vote page), `score_imagereward.py`,
  `build_multiseed_pairs.py`; specs: `SPEC_METMAG_FLOW_DPO.md`, `SPEC_MULTI_SEED_OFFLINE_DPO.md`,
  `METMAG_DPO_CONTEXT.md`. Pair construction entry point:
  `scripts/RL/build_multiseed_pairs.py` (four-candidate per-subject extrema, tie-exclusion,
  cross-reward pair-ID intersection — see `pairs/README.md` in the scale318 run dir).
