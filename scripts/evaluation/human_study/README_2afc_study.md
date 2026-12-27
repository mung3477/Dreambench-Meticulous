# 2AFC Human Study: Image-Editing Model Comparison

Seeded, **blind** two-alternative forced-choice (2AFC) human study comparing
image-editing models on Amazon product references, with a Streamlit reviewer UI
and a Bradley-Terry / Elo vote aggregator.

Candidate samples are the VLM-rated intersection of the selected models, so a
human vote can always be joined back to the automated-metric results.

## Data layout

```
samples/amzn/<model>/raw_meta_<Category>/<ASIN>/
    reference.jpg                     # product reference (context, never a candidate)
    variation_N.jpg                   # candidate generation
    variation_N.txt                   # the generation prompt

rating/amzn/<rating_dir>/<results_filename>
    # {"raw_meta_<Category>_<ASIN>_variation_N": score, ...}
```

Naming mismatch: the samples dir `GPT-image-2` stores ratings under
`gpt-image-2-high`. The shared `RATING_DIR_ALIASES = {"GPT-image-2": "gpt-image-2-high"}`
is consulted only when a model's rating dir is missing under its own name.

Study state lives entirely under `--data-dir` (default
`scripts/evaluation/human_study/review_data`):

```
<data-dir>/
    pairs_seed<seed>_n<num_pairs>.json   # idempotent, shared pair list (written once)
    <reviewer_id>/
        votes.json                       # per-reviewer votes (atomic, immediate)
        progress.json                    # current index + visited pair ids
```

With the default 3 models the candidate pool is
`640 common samples × C(3,2) = 1920` pairs; `--num-pairs 50` samples 50 of them
stratified over the 3 model pairs (16/17/17).

## One-command local launch

```bash
.venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py
```

Then open <http://127.0.0.1:8502> and enter a reviewer ID (letters, digits, `-`,
`_`). Model names are hidden; `Tie` is always available.

## Sharing over a tunnel

```bash
.venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py \
    --num-pairs 100 --tunnel
```

The launcher prints a `PUBLIC REVIEW URL: https://<random>.trycloudflare.com`
line once cloudflared registers it. The tunnel dies with the launcher, and the
URL rotates on every restart — use a named tunnel for a stable hostname.

## CLI reference

### `run_2afc_study.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--models` | `GPT-image-2 flux-kontext qwen-image-edit` | Samples-dir model names; pairs built over every combination. |
| `--num-pairs` | `50` | Number of 2AFC pairs (capped at pool size). |
| `--seed` | `42` | Seed for pair sampling *and* per-pair left/right display sides. |
| `--port`, `-p` | `8502` | Port for the headless app. |
| `--tunnel` | off | Start a cloudflared quick tunnel and print the public URL. |
| `--show-model-names` | off | Disable blinding (show model names as captions). |
| `--samples-base` | `<repo>/samples/amzn` | Samples root. |
| `--rating-base` | `<repo>/rating/amzn` | VLM rating root. |
| `--results-filename` | `ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json` | Rating JSON filename under each rating dir. |
| `--data-dir` | `scripts/evaluation/human_study/review_data` | Study state root (pair list + per-reviewer files). |

The launcher exports the resolved config as `2AFC_MODELS`, `2AFC_NUM_PAIRS`,
`2AFC_SEED`, `2AFC_SHOW_MODEL_NAMES`, `2AFC_SAMPLES_BASE`, `2AFC_RATING_BASE`,
`2AFC_RESULTS_FILENAME`, `2AFC_DATA_DIR` and then runs the app headless bound to
`127.0.0.1:<port>`. Unknown flags are forwarded to `streamlit run`.

Equivalent direct run (config comes from the same env vars):

```bash
.venv-build-dataset/bin/streamlit run scripts/evaluation/human_study/2afc_human_study_app.py
```

### `summarize_votes.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `scripts/evaluation/human_study/review_data` | Scans `<data-dir>/*/votes.json`. |
| `--pairs-json` | newest `pairs_seed*_n*.json` in the data dir | Pair list JSON. |
| `--n-boot` | `1000` | Bootstrap iterations for the Elo CI (`0` disables). |
| `--seed` | `42` | Bootstrap seed. |
| `--output` | none | Optional CSV path for the leaderboard. |

```bash
.venv-build-dataset/bin/python scripts/evaluation/human_study/summarize_votes.py \
    --data-dir scripts/evaluation/human_study/review_data \
    --n-boot 1000 --output 2afc_leaderboard.csv
```

Ratings are the Bradley-Terry MLE from `scripts/evaluation/utils/calculate_elo.py`
(400-point Elo scale, mean-anchored to 1000) with its cluster bootstrap by
`sample_key`; each vote is one comparison and a tie scores 0.5. An
`undecidable` vote is reported in the tallies (and in the overall
`undecidable:` rate line) but **excluded** from the Bradley-Terry fit — it
carries no preference signal, unlike a tie, which is an informative 0.5. The
leaderboard's `comps` column counts scoring comparisons only (ties included,
undecidable excluded).

## App behavior

- Start screen blocks the UI until a sanitized reviewer ID is entered; the
  sidebar then shows the ID and a `⇄ Switch reviewer` control.
- Trial view: the product reference image as the leftmost column (context,
  never a candidate — it never shows a model name, even with
  `--show-model-names`), then the candidates labelled **A** (left) and **B**
  (right), each with an Amazon-style hover magnifier. The generation prompt is
  in the collapsed "Generation prompt" expander. The candidates row is
  rendered with `st.iframe(height="content")`, so Streamlit sizes it to the
  rendered content — no clipped image bottoms and no overlap with the vote
  buttons.
- Vote with the buttons `◀ A is better` / `Tie` / `🤷 Undecidable` /
  `B is better ▶` or the keyboard (`←` A, `→` B, `T` Tie, `U` Undecidable,
  ignored while typing). `Tie` means "equally good"; `🤷 Undecidable` means
  "cannot judge this pair at all". Every vote is written to the reviewer's
  `votes.json` atomically (unique temp file + `os.replace` + fsync) and the
  study auto-advances to the next unvoted pair.
- Sidebar progress: judged/total bar, `⏭ Jump to first unjudged`, and the
  per-model-pair pair counts (labelled `Pair group 1/2/3` while blinding is on so
  the model roster is not revealed).
- The pair list (`pairs_seed<seed>_n<num_pairs>.json`) is the artifact
  `summarize_votes.py` reads, so the app keeps it in sync: a matching file is
  loaded as-is, and a missing/truncated/header-mismatched file is rebuilt
  deterministically and rewritten (a repair is announced on stdout). Display
  sides are fixed per pair id and independent of `--num-pairs`.
- A vote records the **displayed** side the reviewer picked
  (`choice ∈ {left, right, tie}`) together with `model_left`/`model_right`. The
  aggregator resolves the winning model through those sides — never by assuming
  `model_a` wins a `left` vote — so side-randomized pairs
  (`model_left == model_b`, 958/1920 of the default pool) are attributed
  correctly.

## Regression check for vote attribution

`regression_side_attribution.py` is the automated guard for that rule. It builds
fixtures whose sides are mixed and **hand-computed**, so an aggregator that
ignores the displayed side cannot pass:

```bash
.venv-build-dataset/bin/python scripts/evaluation/human_study/regression_side_attribution.py
```

It asserts, on a 10-pair x 2-reviewer fixture with 4 `mdl_a` / 1 tie / 4
`mdl_b` wins plus 1 `undecidable` per reviewer (including a vote whose own
side record disagrees with the pair list), that the tally, the per-vote
winner, and the leaderboard all credit the model that actually won; that the
undecidable votes produce no comparison row; and — on an all-undecidable
fixture — that zero comparisons leave both models at the 1000.0 anchor; plus
an all-left-is-`mdl_b` fixture that must rank `mdl_b` first. Exits 0 on
success, 1 on any failure.

