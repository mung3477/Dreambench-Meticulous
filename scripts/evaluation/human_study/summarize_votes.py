#!/usr/bin/env python3
"""summarize_votes.py

Aggregates 2AFC human-study votes into a Bradley-Terry / Elo leaderboard.

Usage:
    # Default study dir: scripts/evaluation/human_study/review_data
    .venv-build-dataset/bin/python scripts/evaluation/human_study/summarize_votes.py

    # Explicit study dir + pairs file (else the newest matching pairs_*.json)
    .venv-build-dataset/bin/python scripts/evaluation/human_study/summarize_votes.py \
        --data-dir /tmp/opencode/2afc_scratch --pairs-json /tmp/opencode/2afc_scratch/pairs_seed42_n50.json

    # Save the leaderboard as CSV
    .venv-build-dataset/bin/python scripts/evaluation/human_study/summarize_votes.py \
        --data-dir review_data --output 2afc_leaderboard.csv

Method:
- Every ``<data-dir>/<reviewer_id>/votes.json`` is merged (votes for the same
  pair from the same reviewer collapse to their latest recorded choice; two
  reviewers' votes are two independent comparisons).
- One vote = one comparison with score 1.0 (left model wins), 0.5 (tie) or
  0.0 (right model wins) for the ordered model pair. ``undecidable`` votes
  ("cannot judge") are reported in the tallies but EXCLUDED from the
  Bradley-Terry fit: they carry no preference signal, unlike a tie, which is an
  informative 0.5.
- Elo ratings come from ``scripts/evaluation/utils/calculate_elo.py``
  (``fit_bradley_terry``, mean-anchored to 1000 on a 400-point scale), and the
  confidence interval from its ``bootstrap_ci`` with the cluster bootstrap
  resampling by prompt index (each sample_key = one prompt cluster), matching
  how the automated-metric Elo is computed.
"""

import argparse
import csv
import glob
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.abspath(os.path.join(_HERE, "..", "utils"))
# calculate_elo.py lives in scripts/evaluation/utils (read-only reference).
sys.path.insert(0, _UTILS_DIR)

from calculate_elo import bootstrap_ci, fit_bradley_terry  # noqa: E402

import numpy as np  # noqa: E402

SCALE = 400.0
ANCHOR = 1000.0

# Study data dir: same default the launcher uses.
DEFAULT_DATA_DIR = os.path.join(_HERE, "review_data")


def find_pairs_json(data_dir):
    """Newest ``pairs_seed*_n*.json`` under ``data_dir``, or ``None``."""
    candidates = glob.glob(os.path.join(data_dir, "pairs_seed*_n*.json"))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def load_pairs(pairs_json):
    """``(models, {pair_id: entry_dict})`` from a pair list.

    Each entry keeps the full pair record — ``sample_key``, ``model_a``,
    ``model_b`` and the **displayed** sides ``model_left``/``model_right`` —
    because a vote records which *displayed* image was preferred, and the
    displayed side is what maps a vote back to a model. Dropping
    ``model_left``/``model_right`` here would make every side-randomized pair
    (``model_left == model_b``) attribute its vote to the wrong model.
    """
    if not pairs_json:
        return [], {}
    data = {}
    try:
        with open(pairs_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Failed to read pairs file `{pairs_json}`: {exc}")

    header = data.get("header") if isinstance(data, dict) else {}
    models = list((header or {}).get("models") or [])
    pairs = {}
    for entry in (data.get("pairs") if isinstance(data, dict) else []) or []:
        if not isinstance(entry, dict):
            continue
        pair_id = entry.get("pair_id")
        if not pair_id:
            continue
        pairs[pair_id] = entry
        for model in (entry.get("model_a"), entry.get("model_b")):
            if model and model not in models:
                models.append(model)
    return models, pairs


def entry_side_of(entry, which):
    """``model_left``/``model_right`` for one pair entry, defaulting to the id.

    ``which`` is ``"left"`` or ``"right"``. A pair list written by this app
    always carries both sides, but a hand-edited or older file may not, so the
    ordered (model_a, model_b) pair ids are the fallback: without an explicit
    side the display order was (model_a, model_b).
    """
    name = entry.get(f"model_{which}")
    if name in (entry.get("model_a"), entry.get("model_b")):
        return name
    return entry.get("model_a") if which == "left" else entry.get("model_b")


def load_votes(data_dir):
    """Merge every reviewer's votes into ``(rows, reviewers, per_reviewer)``.

    ``rows`` is a list of ``(reviewer_id, pair_id, choice, vote_entry)`` tuples
    where ``choice`` is the displayed side the reviewer picked
    (``left``/``right``/``tie``/``undecidable``) and ``vote_entry`` is the full
    stored vote dict (it repeats ``model_left``/``model_right`` so a vote
    survives a re-run even when the pair list changed). ``per_reviewer`` counts
    votes per reviewer. Reviewers without a votes.json (fresh dirs) are skipped
    with a note.
    """
    rows = []
    reviewers = []
    per_reviewer = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*", "votes.json"))):
        reviewer_id = os.path.basename(os.path.dirname(path))
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            print(f"[Warn] Skipping unreadable `{path}`: {exc}", file=sys.stderr)
            continue
        if not isinstance(data, dict):
            continue
        reviewers.append(reviewer_id)
        count = 0
        for pair_id, entry in sorted(data.items()):
            if not isinstance(entry, dict):
                continue
            choice = entry.get("choice")
            if choice not in ("left", "right", "tie", "undecidable"):
                continue
            rows.append((reviewer_id, pair_id, choice, entry))
            count += 1
        per_reviewer[reviewer_id] = count
    return rows, reviewers, per_reviewer


def resolve_vote_sides(pair_entry, vote_entry):
    """``(model_left, model_right)`` for one vote, preferring the vote's own record.

    Both the vote entry and the pair entry carry the sides. The vote entry wins
    because it is what the reviewer actually saw; the pair entry is the fallback
    for votes written by an older app version.
    """
    sides = {}
    for which in ("left", "right"):
        name = None
        if isinstance(vote_entry, dict):
            name = vote_entry.get(f"model_{which}")
        if name not in (pair_entry.get("model_a"), pair_entry.get("model_b")):
            name = entry_side_of(pair_entry, which)
        sides[which] = name
    return sides["left"], sides["right"]


def build_comparisons(rows, pairs):
    """Build the Bradley-Terry comparison matrix and the prompt cluster.

    A vote records the **displayed** side that the reviewer preferred
    (``choice ∈ {left, right, tie}``), so the winner is resolved through the
    pair's ``model_left``/``model_right`` — never assumed to be ``model_a``.
    Each vote is then one comparison for the ordered pair (model_a, model_b) with
    score 1.0 when *model_a* is the model that won, 0.0 when *model_b* won, and
    0.5 for a tie; the per-model-pair tally is credited to the model that
    actually won. ``undecidable`` votes are counted in the tally (``undec``)
    but produce NO comparison row: they carry no preference signal.

    Returns ``(models, comps, prompt_indices, num_prompts, tally, unknown)``
    where ``unknown`` lists voted ``pair_id``s missing from ``pairs``.
    """
    models = set()
    for reviewer_id, pair_id, choice, vote_entry in rows:
        entry = pairs.get(pair_id)
        if entry is None:
            continue
        models.update((entry.get("model_a"), entry.get("model_b")))
    models = sorted(models)

    # Cluster by prompt = sample_key: every comparison of the same sample belongs
    # to one bootstrap cluster (matches calculate_elo.build_comparisons_by_prompt).
    prompts = sorted(
        {pairs[row[1]].get("sample_key", "") for row in rows if row[1] in pairs}
    )
    prompt_index = {p: idx for idx, p in enumerate(prompts)}
    model_index = {m: idx for idx, m in enumerate(models)}

    rows_out = []
    prompt_ids = []
    tally = {}
    unknown = []
    for reviewer_id, pair_id, choice, vote_entry in rows:
        entry = pairs.get(pair_id)
        if entry is None:
            # N1: a vote for a pair that is not in the pair list cannot be
            # attributed to a model — report it instead of silently dropping it.
            unknown.append((reviewer_id, pair_id, choice))
            continue
        model_a = entry.get("model_a")
        model_b = entry.get("model_b")
        sample_key = entry.get("sample_key", "")
        model_left, model_right = resolve_vote_sides(entry, vote_entry)
        counts = tally.setdefault(
            (model_a, model_b),
            {"a": 0, "tie": 0, "b": 0, "undec": 0, "votes": 0},
        )
        counts["votes"] += 1
        # Undecidable: counted, but no comparison row (no preference signal).
        if choice == "undecidable":
            counts["undec"] += 1
            continue
        # Which model won this vote, resolved through the displayed side.
        if choice == "tie":
            score = 0.5
            winner = None
            counts["tie"] += 1
        else:
            winner = model_left if choice == "left" else model_right
            score = 1.0 if winner == model_a else 0.0
            if winner == model_a:
                counts["a"] += 1
            else:
                counts["b"] += 1
        rows_out.append((model_index[model_a], model_index[model_b], score))
        prompt_ids.append(prompt_index.get(sample_key, -1))

    comps = np.array(rows_out, dtype=float) if rows_out else np.empty((0, 3))
    prompt_indices = np.array(prompt_ids, dtype=int) if prompt_ids else np.empty((0,), dtype=int)
    return models, comps, prompt_indices, len(prompts), tally, unknown


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate 2AFC human-study votes into a Bradley-Terry / Elo leaderboard."
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help=f"Study data dir holding <reviewer_id>/votes.json (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--pairs-json",
        default=None,
        help="Pair list JSON (default: newest pairs_seed*_n*.json under --data-dir).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap iterations for the Elo confidence interval (default: 1000; 0 disables).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the bootstrap resampling (default: 42).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV path for the leaderboard.",
    )
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        raise SystemExit(f"Study data dir not found: {data_dir}")

    pairs_json = args.pairs_json or find_pairs_json(data_dir)
    if not pairs_json:
        raise SystemExit(
            f"No pairs_seed*_n*.json under `{data_dir}`; pass --pairs-json explicitly."
        )
    _, pairs = load_pairs(pairs_json)
    if not pairs:
        raise SystemExit(f"No pairs found in `{pairs_json}`.")

    rows, reviewers, per_reviewer = load_votes(data_dir)
    if not rows:
        raise SystemExit(f"No votes found under `{data_dir}`.")

    models, comps, prompt_indices, num_prompts, tally, unknown = build_comparisons(
        rows, pairs
    )

    print("=" * 72)
    print("2AFC HUMAN STUDY — VOTE SUMMARY")
    print("=" * 72)
    print(f"  data dir       : {data_dir}")
    print(f"  pairs file     : {pairs_json}")
    print(f"  pairs in list  : {len(pairs)}")
    print(f"  reviewers      : {len(reviewers)} ({', '.join(reviewers)})")
    print(f"  votes cast     : {len(rows)}")
    n_undec = sum(c.get("undec", 0) for c in tally.values())
    if n_undec:
        print(
            f"  undecidable    : {n_undec} vote(s) "
            f"({100.0 * n_undec / max(len(rows), 1):.1f}% of cast) — "
            "EXCLUDED from the ratings"
        )
    # Per-reviewer coverage: votes cast by each reviewer over the study's pairs.
    for reviewer_id in reviewers:
        cast = per_reviewer.get(reviewer_id, 0)
        print(
            f"    - {reviewer_id}: {cast} / {len(pairs)} pair(s) "
            f"({100.0 * cast / len(pairs):.1f}%)"
        )
    print(f"  prompt clusters: {num_prompts}")
    if unknown:
        # N1: silently dropping these produced a confident, wrong leaderboard.
        print(
            f"  !! {len(unknown)} vote(s) reference pair_id(s) missing from "
            f"`{os.path.basename(pairs_json)}` and are EXCLUDED from the ratings."
        )
        for reviewer_id, pair_id, choice in unknown[:10]:
            print(f"     - reviewer `{reviewer_id}` pair `{pair_id}` choice `{choice}`")
        if len(unknown) > 10:
            print(f"     - ... and {len(unknown) - 10} more")
        print("     Check that the pair list matches the study that was run.")
    print("")

    print("Per unordered model pair (wins credited to the model that won,"
          " resolved from the displayed left/right side; `undec` votes are"
          " excluded from the ratings):")
    print(f"  {'model_a':<26}{'model_b':<26}{'a wins':>8}{'ties':>7}{'b wins':>8}"
          f"{'undec':>7}{'votes':>8}")
    for (model_a, model_b), counts in sorted(tally.items()):
        print(
            f"  {model_a:<26}{model_b:<26}{counts['a']:>8}{counts['tie']:>7}"
            f"{counts['b']:>8}{counts.get('undec', 0):>7}{counts['votes']:>8}"
        )
    print("")

    ratings = fit_bradley_terry(len(models), comps)
    lo, hi = bootstrap_ci(
        len(models),
        comps,
        prompt_indices,
        num_prompts,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    order = np.argsort(-ratings)
    print(f"Elo leaderboard (Bradley-Terry, {SCALE:.0f}-point scale, "
          f"mean-anchored to {ANCHOR:.0f}; ties = 0.5, undecidable excluded):")
    print(f"  {'rank':<6}{'model':<28}{'Elo':>9}{'CI low':>10}{'CI high':>10}{'comps':>8}")
    leaderboard = []
    for rank, idx in enumerate(order, start=1):
        if args.n_boot > 0 and not np.isnan(lo[idx]):
            ci = f"{lo[idx]:10.1f}{hi[idx]:10.1f}"
        else:
            ci = f"{'—':>10}{'—':>10}"
        comparisons_for_model = 0
        for (model_a, model_b), counts in tally.items():
            if models[idx] in (model_a, model_b):
                # Only scoring comparisons: ties count 0.5, undecidable none.
                comparisons_for_model += counts["a"] + counts["tie"] + counts["b"]
        print(
            f"  {rank:<6}{models[idx]:<28}{ratings[idx]:>9.1f}{ci}"
            f"{comparisons_for_model:>8}"
        )
        leaderboard.append(
            {
                "rank": rank,
                "model": models[idx],
                "elo": round(float(ratings[idx]), 2),
                "ci_low": None if np.isnan(lo[idx]) else round(float(lo[idx]), 2),
                "ci_high": None if np.isnan(hi[idx]) else round(float(hi[idx]), 2),
                "comparisons": comparisons_for_model,
            }
        )
    print("=" * 72)

    if args.output:
        out_path = os.path.abspath(args.output)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["rank", "model", "elo", "ci_low", "ci_high", "comparisons"],
            )
            writer.writeheader()
            writer.writerows(leaderboard)
        print(f"[Info] Saved Elo leaderboard to {out_path}")


if __name__ == "__main__":
    main()
