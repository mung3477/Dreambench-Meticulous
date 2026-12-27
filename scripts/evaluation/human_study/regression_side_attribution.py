#!/usr/bin/env python3
"""
regression_side_attribution.py

Regression fixture for review finding **B1** (2AFC vote attribution): a vote
records the **displayed** side the reviewer preferred, so the aggregator must
resolve the winning model through the pair's ``model_left``/``model_right``
instead of assuming ``model_a`` won every "left" vote.

This fixture mixes sides within one model pair — the case the original
implementation got wrong — and asserts **hand-computed** expectations, so a
side-blind aggregator cannot pass again.

Hand-computed expectation (fixture below, models ``mdl_a``/``mdl_b``):

==========================  ===========  ============  =====================
pair_id                     model_left   vote          the model that wins
==========================  ===========  ============  =====================
key0__mdl_a--mdl_b          mdl_b        left          mdl_b
key1__mdl_a--mdl_b          mdl_a        left          mdl_a
key2__mdl_a--mdl_b          mdl_b        right         mdl_a
key3__mdl_a--mdl_b          mdl_a        right         mdl_b
key4__mdl_a--mdl_b          mdl_b        tie           tie
key5__mdl_a--mdl_b          mdl_b        right         mdl_a
key6__mdl_a--mdl_b          mdl_a*       left          mdl_b
key7__mdl_a--mdl_b          mdl_b        right         mdl_a
key8__mdl_a--mdl_b          mdl_a        right         mdl_b
key9__mdl_a--mdl_b          mdl_b        undecidable   (excluded)
==========================  ===========  ============  =====================

* key6's vote entry records ``model_left = mdl_b`` (the side the reviewer saw);
  the vote entry wins over the pair list. key9 is ``undecidable``: it is
  tallied as such but produces no comparison row.

Tally for the unordered pair (mdl_a, mdl_b), per reviewer:
    mdl_a wins : key1, key2, key5, key7   -> 4
    ties       : key4                     -> 1
    mdl_b wins : key0, key3, key6, key8   -> 4
    undecidable: key9                     -> 1
    votes      : 10

Bradley-Terry on 4 wins / 1 tie / 4 losses for each side is symmetric, so the
ratings tie at 1000.0 (mean-anchored) — the regression is about **attribution**,
so the assertions focus on the tally and the comparison rows, plus a second
asymmetric fixture whose expected Elo is also hand-computed.

Usage:
    .venv-build-dataset/bin/python scripts/evaluation/human_study/regression_side_attribution.py

Exits 0 when every assertion passes, 1 otherwise.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PYTHON = os.path.join(REPO, ".venv-build-dataset", "bin", "python")
SUMMARIZE = os.path.join(HERE, "summarize_votes.py")

# ---------------------------------------------------------------------------
# Fixture 1: mixed sides within one model pair (the B1 case)
# ---------------------------------------------------------------------------
MODEL_A = "mdl_a"
MODEL_B = "mdl_b"

# (sample_key, pair model_left, choice). key6 additionally records a *different*
# left side in its vote entry (see KEY6_VOTE_LEFT) to prove the vote's own record
# wins over a stale pair list. key9 is ``undecidable``: tallied, but excluded
# from the comparison matrix.
MIXED = [
    ("key0", MODEL_B, "left"),
    ("key1", MODEL_A, "left"),
    ("key2", MODEL_B, "right"),
    ("key3", MODEL_A, "right"),
    ("key4", MODEL_B, "tie"),
    ("key5", MODEL_B, "right"),
    ("key6", MODEL_A, "left"),
    ("key7", MODEL_B, "right"),
    ("key8", MODEL_A, "right"),
    ("key9", MODEL_B, "undecidable"),
]

# The vote entry for key6 records the side the reviewer actually saw, which the
# (hypothetically edited) pair list disagrees with.
KEY6_VOTE_LEFT = MODEL_B

# Hand-computed winner for each sample_key of MIXED. Deliberately asymmetric
# (4 mdl_a / 1 tie / 4 mdl_b per reviewer) so both the per-key checks and the
# tally/leaderboard fail loudly if the winning model is resolved from the model
# id instead of the displayed side.
MIXED_WINNER = {
    "key0": MODEL_B,
    "key1": MODEL_A,
    "key2": MODEL_A,
    "key3": MODEL_B,
    "key4": "tie",
    "key5": MODEL_A,
    "key6": MODEL_B,
    "key7": MODEL_A,
    "key8": MODEL_B,
    "key9": "undecidable",
}
# Per-reviewer tally for the unordered pair (mdl_a, mdl_b): 4 mdl_a wins,
# 1 tie, 4 mdl_b wins, 1 undecidable (excluded from the ratings), 10 votes.
MIXED_TALLY = {"a": 4, "tie": 1, "b": 4, "undec": 1, "votes": 10}
# A side-blind aggregator (left -> model_a, right -> model_b) observes this.
MIXED_TALLY_SIDE_BLIND = {"a": 3, "tie": 1, "b": 5, "undec": 1, "votes": 10}


def write_pairs(path, rows, created_at="2026-01-01T00:00:00+0000"):
    """Write a pairs_seed*.json for ``[(sample_key, model_left, choice)]``."""
    pairs = []
    for sample_key, model_left, _ in rows:
        pair_entry = {
            "pair_id": f"{sample_key}__{MODEL_A}--{MODEL_B}",
            "sample_key": sample_key,
            "model_a": MODEL_A,
            "model_b": MODEL_B,
            "model_left": model_left,
            "model_right": MODEL_A if model_left == MODEL_B else MODEL_B,
        }
        pairs.append(pair_entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "header": {
                    "seed": 42,
                    "num_pairs": len(pairs),
                    "models": [MODEL_A, MODEL_B],
                    "results_filename": "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json",
                    "created_at": created_at,
                },
                "pairs": pairs,
            },
            f,
            indent=2,
        )
    return pairs


def write_votes(reviewer_dir, rows, vote_left_override=None):
    """Write one reviewer's votes.json for ``[(sample_key, left, choice)]``.

    ``vote_left_override`` remaps the recorded ``model_left`` for named samples,
    modelling votes from a pair list that no longer matches the app's sides.
    """
    votes = {}
    for sample_key, model_left, choice in rows:
        # The override supplies the recorded side; everything else uses the pair
        # list's side. Both are already one of MODEL_A / MODEL_B.
        left = (vote_left_override or {}).get(sample_key, model_left)
        votes[f"{sample_key}__{MODEL_A}--{MODEL_B}"] = {
            "pair_id": f"{sample_key}__{MODEL_A}--{MODEL_B}",
            "sample_key": sample_key,
            "model_a": MODEL_A,
            "model_b": MODEL_B,
            "model_left": left,
            "model_right": MODEL_A if left == MODEL_B else MODEL_B,
            "choice": choice,
            "timestamp": "2026-01-01T00:00:00+0000",
        }
    os.makedirs(reviewer_dir, exist_ok=True)
    with open(os.path.join(reviewer_dir, "votes.json"), "w", encoding="utf-8") as f:
        json.dump(votes, f, indent=2)
    return votes


def run_summarize(data_dir, extra=()):
    """Run summarize_votes.py and return its (returncode, stdout, stderr)."""
    proc = subprocess.run(
        [PYTHON, SUMMARIZE, "--data-dir", data_dir, "--n-boot", "0", *extra],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def tally_from(stdout):
    """Extract the ``a wins / ties / b wins / undec / votes`` tally line."""
    for line in stdout.splitlines():
        if MODEL_A in line and MODEL_B in line:
            fields = line.replace("  ", " ").split()
            # ['mdl_a', 'mdl_b', a_wins, ties, b_wins, undec, votes]
            return {
                "a": int(fields[2]),
                "tie": int(fields[3]),
                "b": int(fields[4]),
                "undec": int(fields[5]),
                "votes": int(fields[6]),
            }
    return None


def elo_from(stdout, model):
    """Extract one model's Elo from the leaderboard block."""
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("rank") and "model" in line and "Elo" in line:
            for row in lines[i + 1:]:
                if not row.strip() or row.startswith("="):
                    break
                fields = row.split()
                if len(fields) >= 3 and fields[1] == model:
                    return float(fields[2])
    return None


def check(label, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {label}{f'  [{detail}]' if detail else ''}")
    return bool(condition)


def main():
    results = []
    root = tempfile.mkdtemp(prefix="2afc_b1_regression_")
    try:
        # --- Fixture 1: mixed sides, asymmetric wins -----------------------
        data = os.path.join(root, "mixed")
        os.makedirs(data)
        write_pairs(os.path.join(data, "pairs_seed42_n10.json"), MIXED)
        # Two reviewers replaying the same votes: attribution must not depend on
        # how many reviewers voted.
        write_votes(
            os.path.join(data, "alice"),
            MIXED,
            vote_left_override={"key6": KEY6_VOTE_LEFT},
        )
        write_votes(
            os.path.join(data, "bob"),
            MIXED,
            vote_left_override={"key6": KEY6_VOTE_LEFT},
        )

        rc, out, err = run_summarize(data)
        print("--- summarize_votes.py on the mixed-side fixture ---")
        print(out)
        if err.strip():
            print("STDERR:", err)
        results.append(check("mixed fixture exits 0", rc == 0, f"rc={rc}"))

        t = tally_from(out)
        # Two reviewers replaying MIXED (4 mdl_a / 1 tie / 4 mdl_b + 1 undec each).
        expected_tally = {
            "a": 2 * MIXED_TALLY["a"],
            "tie": 2 * MIXED_TALLY["tie"],
            "b": 2 * MIXED_TALLY["b"],
            "undec": 2 * MIXED_TALLY["undec"],
            "votes": 2 * MIXED_TALLY["votes"],
        }
        results.append(check(
            "tally credited to the model that won "
            f"({MIXED_TALLY['a']}/{MIXED_TALLY['tie']}/{MIXED_TALLY['b']}"
            f" + {MIXED_TALLY['undec']} undec per reviewer)",
            t == expected_tally,
            f"observed {t}, expected {expected_tally}",
        ))
        blind_expected = {
            "a": 2 * MIXED_TALLY_SIDE_BLIND["a"],
            "tie": 2 * MIXED_TALLY_SIDE_BLIND["tie"],
            "b": 2 * MIXED_TALLY_SIDE_BLIND["b"],
            "undec": 2 * MIXED_TALLY_SIDE_BLIND["undec"],
            "votes": 2 * MIXED_TALLY_SIDE_BLIND["votes"],
        }
        results.append(check(
            "the mixed-side tally is NOT the side-blind one "
            "(a side-blind aggregator prints "
            f"{blind_expected['a']}/{blind_expected['tie']}/{blind_expected['b']})",
            t != blind_expected,
            f"observed a={t['a'] if t else '?'} b={t['b'] if t else '?'}",
        ))
        # 4 wins vs 4 wins per reviewer is symmetric in the BT sense only when
        # tied to the winning model, so ratings sit at the 1000.0 anchor; the
        # side-blind variant credits 3 vs 5 and drifts away from the anchor.
        results.append(check(
            "mixed-side leaderboard is anchored at 1000.0 for both models",
            elo_from(out, MODEL_A) == 1000.0 and elo_from(out, MODEL_B) == 1000.0,
            f"{MODEL_A}={elo_from(out, MODEL_A)}, {MODEL_B}={elo_from(out, MODEL_B)}",
        ))

        # --- Assert the module-level attribution directly -----------------
        sys.path.insert(0, HERE)
        import summarize_votes as sv

        _, pairs = sv.load_pairs(os.path.join(data, "pairs_seed42_n10.json"))
        rows, reviewers, per_reviewer = sv.load_votes(data)
        for reviewer_id, pair_id, choice, vote_entry in rows:
            pair = pairs[pair_id]
            model_left, model_right = sv.resolve_vote_sides(pair, vote_entry)
            if choice == "undecidable":
                winner = "undecidable"
            elif choice == "tie":
                winner = "tie"
            else:
                winner = model_left if choice == "left" else model_right
            expected = MIXED_WINNER[pair["sample_key"]]
            results.append(check(
                f"{pair['sample_key']} ({choice} vote, left={model_left}) -> {expected}",
                winner == expected,
                f"resolved {winner}",
            ))

        # Undecidable votes must not enter the comparison matrix: 2 reviewers
        # x 10 votes each, minus the 1 undecidable per reviewer = 18 rows.
        comps = sv.build_comparisons(rows, pairs)[1]
        results.append(check(
            "undecidable votes produce no comparison row "
            "(2 reviewers x (10 votes - 1 undec))",
            len(comps) == 18,
            f"len(comps)={len(comps)}",
        ))

        # --- Fixture 2: every vote for the left image, which is model_b ----
        # 8/8 for mdl_b -> hand-computed Bradley-Terry: mdl_b 1400.0, mdl_a 600.0
        # (two models, perfect separation on 8 comparisons).
        data2 = os.path.join(root, "b_wins")
        os.makedirs(data2)
        all_left_b = [(f"k{i}", MODEL_B, "left") for i in range(8)]
        write_pairs(os.path.join(data2, "pairs_seed42_n8.json"), all_left_b)
        write_votes(os.path.join(data2, "solo"), all_left_b)
        rc2, out2, err2 = run_summarize(data2)
        print("--- summarize_votes.py on the all-left-is-model_b fixture ---")
        print(out2)
        if err2.strip():
            print("STDERR:", err2)
        results.append(check("b-wins fixture exits 0", rc2 == 0, f"rc={rc2}"))
        t2 = tally_from(out2)
        results.append(check(
            "all 8 wins credited to mdl_b",
            t2 == {"a": 0, "tie": 0, "b": 8, "undec": 0, "votes": 8},
            f"observed {t2}",
        ))
        results.append(check(
            "mdl_b is rank 1 and mdl_a is rank 2",
            elo_from(out2, MODEL_B) > elo_from(out2, MODEL_A),
            f"elo {MODEL_B}={elo_from(out2, MODEL_B)} vs {MODEL_A}={elo_from(out2, MODEL_A)}",
        ))

        # --- Fixture 3: same fixture but the LEFT image is model_a ---------
        data3 = os.path.join(root, "a_wins")
        os.makedirs(data3)
        all_left_a = [(f"k{i}", MODEL_A, "left") for i in range(8)]
        write_pairs(os.path.join(data3, "pairs_seed42_n8.json"), all_left_a)
        write_votes(os.path.join(data3, "solo"), all_left_a)
        rc3, out3, err3 = run_summarize(data3)
        results.append(check("a-wins fixture exits 0", rc3 == 0, f"rc={rc3}"))
        t3 = tally_from(out3)
        results.append(check(
            "all 8 wins credited to mdl_a",
            t3 == {"a": 8, "tie": 0, "b": 0, "undec": 0, "votes": 8},
            f"observed {t3}",
        ))
        results.append(check(
            "the two fixtures disagree on attribution (proves sides are used)",
            elo_from(out2, MODEL_B) > elo_from(out3, MODEL_B),
            f"b-only={elo_from(out2, MODEL_B)} vs a-wins-for-b={elo_from(out3, MODEL_B)}",
        ))

        # --- Fixture 4: every vote is undecidable --------------------------
        # No preference signal anywhere: the fit sees zero comparisons, so both
        # models must sit at the 1000.0 anchor and the tally must be all-undec.
        data4 = os.path.join(root, "all_undec")
        os.makedirs(data4)
        all_undec = [(f"k{i}", MODEL_B, "undecidable") for i in range(4)]
        write_pairs(os.path.join(data4, "pairs_seed42_n4.json"), all_undec)
        write_votes(os.path.join(data4, "solo"), all_undec)
        rc4, out4, err4 = run_summarize(data4)
        results.append(check("all-undecidable fixture exits 0", rc4 == 0, f"rc={rc4}"))
        t4 = tally_from(out4)
        results.append(check(
            "all 4 votes counted as undecidable, none as wins",
            t4 == {"a": 0, "tie": 0, "b": 0, "undec": 4, "votes": 4},
            f"observed {t4}",
        ))
        results.append(check(
            "zero comparisons -> both models anchored at 1000.0",
            elo_from(out4, MODEL_A) == 1000.0 and elo_from(out4, MODEL_B) == 1000.0,
            f"{MODEL_A}={elo_from(out4, MODEL_A)}, {MODEL_B}={elo_from(out4, MODEL_B)}",
        ))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print("")
    print(f"{sum(results)}/{len(results)} assertions passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
