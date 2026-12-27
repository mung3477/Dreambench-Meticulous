#!/usr/bin/env python3
"""
calculate_rank_alignment_bootstrap_ci.py

Subject-level (ASIN) clustered bootstrap 95% CIs for the 3-step rank-alignment
ablation metrics (Pairwise Accuracy %, Tie Rate %, AUC_z).

The three-ladder comparison is identical to
`calculate_rank_alignment_with_sensitivity.py` (preset "3-step":
original -> 0.625x -> 0.25x). The exclusion-file behavior of that script is
reproduced as-is: its key formats (`cat/asin/variation`) never match rating
keys (`raw_meta_cat_asin_variation`), so effectively all rating entries are
included — this is what the published point estimates reflect.

Ablation runs:
  bbox-crop   : ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json
                (image-by-image scoring, Coarse & Fine salient targets)
  each_item   : ours/each_item/summary.json
                (crop-by-crop scoring, one evaluation per salient target)
  fine-only   : ours-Qwen3-VL-8B-Instruct_fine_bbox-crop_results.json
                (fine-only Salient Target List)
  coarse-only : ours-Qwen3-VL-8B-Instruct_coarse_bbox-crop_results.json
                (coarse-only Salient Target List)
  grid-crop   : ours-Qwen3-VL-8B-Instruct_grid-crop_results.json
                (uniform grid cells, same rubric-derived target count)

Bootstrap design:
  - One replicate = resample the 439 subjects (ASINs, from --data_dir
    metadata) with replacement (multinomial counts), pool every three-ladder
    pair produced by the sampled subjects, and recompute the three statistics
    exactly as the production script does — including the pooled per-method
    metric_sigma over all step scores that drives the z-score sweep before
    AUCC trapezoid integration. Each subject's draw count weights every pair
    of its images with replacement; `check_bootstrap_weighting` asserts this
    against an explicit expansion (see Verification below).
  - Delta rows reuse the *same* subject counts across the two methods within
    each replicate (paired bootstrap), preserving between-method correlation.
    All CIs are 2.5 / 97.5 percentiles of the bootstrap distribution.

Outputs (in --output_dir):
  - bootstrap_ci_methods.csv  (per-run point estimates + 95% CIs)
  - bootstrap_ci_deltas.csv   (paired deltas + 95% CIs + P(delta > 0))
  - bootstrap_sanity_check.csv (full-sample reproduction of point estimates)

Verification:
  - bootstrap_sanity_check.csv runs the full sample with counts == 1, so it
    certifies the point estimates only (all resampling weights are 1 there).
  - check_bootstrap_weighting() additionally asserts, on a fixed non-uniform
    count vector, that run_replicate's acc/tie/AUC_z match a brute-force
    explicit subject expansion (np.repeat items by their subject's draw count,
    direct per-threshold counting). It runs before any output is written and
    raises on mismatch, so a weight-to-pair mapping defect cannot ship.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_rank_alignment_with_sensitivity import (
    AGGREGATE_KEYS,
    PRESET_SEQUENCES,
    parse_rating_json,
)

# ---------------------------------------------------------------------------
# Ablation run definitions (rating filenames relative to each ladder-step dir)
# ---------------------------------------------------------------------------

RUNS = {
    "bbox-crop": {"file": "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json"},
    "each_item": {"file": "ours/each_item/summary.json"},
    "fine-only": {"file": "ours-Qwen3-VL-8B-Instruct_fine_bbox-crop_results.json"},
    "coarse-only": {"file": "ours-Qwen3-VL-8B-Instruct_coarse_bbox-crop_results.json"},
    "grid-crop": {"file": "ours-Qwen3-VL-8B-Instruct_grid-crop_results.json"},
}

# delta = variant - baseline, subject counts shared within a replicate
COMPARISONS = [
    ("each_item_vs_bbox-crop", "bbox-crop", "each_item"),
    ("fine_vs_coarse_fine", "bbox-crop", "fine-only"),
    ("coarse-only_vs_fine-only", "fine-only", "coarse-only"),
    ("coarse-only_vs_coarse_fine", "bbox-crop", "coarse-only"),
    ("bbox-crop_vs_coarse-only", "coarse-only", "bbox-crop"),
    ("grid-crop_vs_coarse-only", "coarse-only", "grid-crop"),
]

STAT_LABELS = {
    "acc": "Pairwise Accuracy %",
    "tie": "Tie Rate %",
    "auc": "AUC_z",
}

ZSCORE_THRESHOLDS_K = np.array(
    [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)
PAIR_SLOTS = [(0, 1), (0, 2), (1, 2)]  # (si, sj) step indices, i = weaker/noisier


def parse_args():
    parser = argparse.ArgumentParser(
        description="ASIN-clustered bootstrap CIs for 3-step rank-alignment ablations."
    )
    parser.add_argument(
        "--rating_dir",
        type=str,
        default="/workspace/woosung/commercial-dreambench/rating/amzn_distorted/flux-klein",
        help="Path to rating directory containing one subfolder per ladder step.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/workspace/woosung/commercial-dreambench/assets/data/amzn",
        help="Root data directory providing metadata (subject = ASIN).",
    )
    parser.add_argument(
        "--rubrics_dir",
        type=str,
        default="/workspace/woosung/commercial-dreambench/assets/rubrics/amzn",
        help="Cached rubrics directory (used by the shared parsing logic).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/workspace/woosung/commercial-dreambench/scripts/evaluation/log/bootstrap_ci",
        help="Directory to save bootstrap CI CSV files.",
    )
    parser.add_argument(
        "--include_file",
        type=str,
        default=None,
        help="Optional JSON list of sequence keys (category/ASIN/variation) to include. "
             "Only represented ASINs are bootstrapped.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=10000,
        help="Number of bootstrap replicates (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261107,
        help="Base RNG seed for reproducibility (default: 20261107).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def build_subjects(data_dir):
    """Map each ASIN (subject) to the list of its image keys.

    Key construction follows `resolve_compositional_eval_order` in the
    production script: `raw_meta_{category}_{asin}_{variation_base}`.
    """
    subjects = {}
    categories = sorted(
        d
        for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("raw_meta_")
    )
    for cat in categories:
        meta_path = os.path.join(data_dir, cat, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        for item in metadata:
            asin = item.get("asin")
            if not asin:
                continue
            for var_file in item.get("variation_files", []):
                base = os.path.splitext(os.path.basename(var_file.get("file", "")))[0]
                if not base:
                    continue
                subjects.setdefault(asin, []).append(f"{cat}_{asin}_{base}")
    return subjects


def restrict_subjects_to_include(subjects, include_file):
    """Keep only listed sequences and return the restricted subject mapping.

    The include file uses `category/ASIN/variation` keys while ratings and
    metadata-derived keys use `raw_meta_category_ASIN_variation`; normalize
    both to the latter before filtering, and fail on unknown keys rather than
    silently running on a smaller set than requested.
    """
    if include_file is None:
        return subjects

    with open(include_file, "r", encoding="utf-8") as f:
        requested = json.load(f)
    if not isinstance(requested, list) or not all(isinstance(k, str) for k in requested):
        raise ValueError(f"Include file must contain a JSON list of sequence keys: {include_file}")
    if len(requested) != len(set(requested)):
        raise ValueError(f"Include file contains duplicate sequence keys: {include_file}")

    def to_rating_key(key):
        parts = key.split("/")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Invalid include sequence key {key!r}; expected category/ASIN/variation")
        category, asin, variation = parts
        return f"raw_meta_{category}_{asin}_{variation}"

    requested_rating_keys = {to_rating_key(k) for k in requested}
    metadata_keys = {key for keys in subjects.values() for key in keys}
    unknown = requested_rating_keys - metadata_keys
    if unknown:
        sample = sorted(unknown)[:5]
        raise ValueError(
            f"Include file has {len(unknown)} keys absent from metadata; examples: {sample}"
        )

    restricted = {
        asin: [key for key in keys if key in requested_rating_keys]
        for asin, keys in subjects.items()
    }
    restricted = {asin: keys for asin, keys in restricted.items() if keys}
    actual = {key for keys in restricted.values() for key in keys}
    if actual != requested_rating_keys:
        missing = requested_rating_keys - actual
        raise ValueError(f"Could not map {len(missing)} include keys from metadata")
    return restricted


def load_ladder_scores(rating_dir, run_name, data_dir=None, rubrics_dir=None, subject_keys=None):
    """{step_dir: {img_key: score}} for the 3-step preset, via the production
    parser (handles both flat results files and the each_item summary, which
    is resolved against its per-item sibling JSONs). Scores are rounded to
    4 dp like the production loop.

    `data_dir` / `rubrics_dir` are forwarded to `parse_rating_json` so the
    each_item summary fallback (`resolve_compositional_eval_order`) resolves
    against this repo instead of a non-existent default path. `subject_keys`
    is the set of image keys the metadata declares; when given, the resolved
    key set must match it exactly — a silent fallback to `item_{i}` keys
    (or a key-format change) is a correctness bug, not a rounding detail.
    """
    scores = {}
    for step_dir, _idx in PRESET_SEQUENCES["3-step"]:
        path = os.path.join(rating_dir, step_dir, RUNS[run_name]["file"])
        parsed = parse_rating_json(path, data_dir=data_dir, rubrics_dir=rubrics_dir)
        parsed = {
            k: round(float(v), 4)
            for k, v in parsed.items()
            if k not in AGGREGATE_KEYS
        }
        if not parsed:
            raise RuntimeError(f"No ratings found for run '{run_name}' at {path}")
        if subject_keys is not None:
            expected_keys = set(subject_keys)
            parsed_keys = set(parsed)
            missing = expected_keys - parsed_keys
            if missing:
                raise RuntimeError(
                    f"Run '{run_name}' step '{step_dir}' at {path}: missing "
                    f"{len(missing)} expected rating keys; refusing to pair mismatched keys."
                )
            # A filtered include list intentionally selects a strict subset of
            # the rating file. Keep exact-match validation for the normal
            # all-metadata run, but drop extra rated keys for filtered runs.
            if len(expected_keys) == len(parsed_keys) and parsed_keys != expected_keys:
                extra = parsed_keys - expected_keys
                raise RuntimeError(
                    f"Run '{run_name}' step '{step_dir}' at {path}: resolved rating keys "
                    f"do not match metadata keys — extra={len(extra)}; refusing to pair mismatched keys."
                )
            parsed = {key: value for key, value in parsed.items() if key in expected_keys}
        scores[step_dir] = parsed
    return scores


# ---------------------------------------------------------------------------
# Per-item outcome packing (once per run; reused by every replicate)
# ---------------------------------------------------------------------------

def pack_run(run_name, ladder_scores, subjects, subject_index):
    """Flatten every item's pair slots into fixed-order arrays.

    Mirrors the production pair loop: an image is included when it has >= 2 of
    the 3 ladder steps and contributes `n_present * (n_present - 1) / 2` pairs
    (today every included image has all 3 -> 3 pairs; completions are 643 for
    every run). The 1-step images' scores still enter the pooled per-method
    metric_sigma, as in production. Per pair slot we store:
      pair outcome sign  (+1 concordant / 0 tie / -1 discordant)
      |s_i - s_j|        (z-threshold sweep)
    and per item the n_present step scores for the pooled metric_sigma.
    Concordance per pair never changes with resampling, so the z-threshold
    sweep is pre-sorted once and evaluated per replicate with suffix weight
    sums (searchsorted), instead of building per-threshold masks.
    """
    order = [step_dir for step_dir, _ in PRESET_SEQUENCES["3-step"]]
    slots = [(si, sj) for si in range(len(order)) for sj in range(si + 1, len(order))]
    assert len(slots) == len(PAIR_SLOTS), (slots, PAIR_SLOTS)
    n_steps = len(order)

    items = []
    subject_of = []
    signs = []
    absdiffs = []
    svals_stack = []
    n_skipped = 0
    for asin_idx, asin in enumerate(sorted(subjects.keys())):
        for key in subjects[asin]:
            vals = [ladder_scores[step_dir].get(key) for step_dir in order]
            # production keeps any image with >= 2 of the ladder steps present
            if sum(v is None for v in vals) > n_steps - 2:
                n_skipped += 1
                continue
            svals = [np.nan if v is None else v for v in vals]
            items.append(key)
            subject_of.append(subject_index[asin])
            signs.append([
                1.0 if svals[si] > svals[sj] else 0.0 if svals[si] == svals[sj] else -1.0
                for si, sj in slots
            ])
            absdiffs.append([abs(svals[si] - svals[sj]) for si, sj in slots])
            # step scores in ladder order (nan = step absent, masked out later)
            svals_stack.append(svals)

    n_items = len(items)
    signs = np.asarray(signs, dtype=np.float64).reshape(n_items, len(slots))
    absdiffs = np.asarray(absdiffs, dtype=np.float64).reshape(n_items, len(slots))
    svals_stack = np.asarray(svals_stack, dtype=np.float64).reshape(n_items, n_steps)
    subject_of = np.asarray(subject_of, dtype=np.int64)
    if n_skipped:
        print(f"  [{run_name}] skipped {n_skipped} items with <{n_steps - 1} ladder steps")

    # Per-item sigma pool, padded to `n_steps` with a validity mask (all-True
    # today: every item has all 3 steps). `step_present` also drives slot
    # validity, so a missing MIDDLE step is handled — the remaining pair is
    # then the (0, 2) slot, not the (0, 1) prefix slot.
    step_present = ~np.isnan(svals_stack) if n_items else np.zeros((0, n_steps), bool)
    step_valid = step_present
    step_arr = np.where(step_valid, svals_stack, 0.0)
    step_n = step_valid.sum(axis=1).astype(np.int64)              # present steps/item

    conc = signs == 1.0
    tie = signs == 0.0
    # Pairs an image contributes = n_present*(n_present-1)/2 over its present
    # steps, exactly like production's total_pairs. A slot is a real pair only
    # when both of its steps are present; otherwise it must not count as a
    # pair, as concordant, or as a tie.
    valid_slot = step_present[:, [si for si, _ in slots]] & step_present[:, [sj for _, sj in slots]]
    conc &= valid_slot
    tie &= valid_slot
    pairs_per_item = (step_n * (step_n - 1) / 2.0).astype(np.float64)

    pack = {
        "run_name": run_name,
        "items": items,
        "subject_of": subject_of,
        "n_items": n_items,
        "pairs_per_item": pairs_per_item,
        "conc_per_item": conc.sum(axis=1).astype(np.float64),
        "tie_per_item": tie.sum(axis=1).astype(np.float64),
        "step_scores": step_arr,
        "step_valid": step_valid,
        "n_subjects": len(subjects),
    }

    # --- z-sweep precomputation over concordant pairs ---
    # Flatten to (pair, slot), keep only concordant pairs, sort by |diff| and
    # precompute the sort order. Per replicate, weights are subject counts
    # expanded to concordant pairs; threshold count(k) = sum of weights of
    # concordant pairs with |diff| >= k * sigma  ==  suffix-sum via
    # searchsorted on the sorted absdiffs.
    # ITEM-MAJOR flattening (NO .T): both arrays keep C-order `[item0 slots,
    # item1 slots, ...]`, so flat index p = item_index * len(PAIR_SLOTS) + slot
    # and `np.repeat(subject_of, len(slots))` maps p to its own item's subject.
    # `conc.T.reshape(-1)` would give slot-major order and mis-attribute every
    # pair to the subject of unrelated item p // len(slots).
    conc_pair_mask = conc.reshape(-1)                              # (n_items*n_slots,)
    abs_pair = absdiffs.reshape(-1)                                # (n_items*n_slots,)

    conc_idx = np.flatnonzero(conc_pair_mask)
    abs_conc = abs_pair[conc_idx]
    # subject index per pair: each item maps to its `len(slots)` consecutive slots
    conc_subject_idx = np.repeat(subject_of, len(slots))[conc_idx]
    sort_order = np.argsort(abs_conc, kind="stable")

    pack.update({
        "abs_conc_sorted": abs_conc[sort_order],
        "conc_subject_idx": conc_subject_idx[sort_order],
    })
    return pack


# ---------------------------------------------------------------------------
# Bootstrap machinery
# ---------------------------------------------------------------------------

def run_replicate(pack, subject_counts):
    """(pairwise_acc%, tie_rate%, auc_z) for one replicate.

    Subject multiplicities (with replacement) weight every outcome; the
    pooled metric_sigma (std, ddof=1, over all step scores of sampled
    subjects) is recomputed per replicate exactly like the production loop.
    Raises RuntimeError on an empty draw (total_pairs <= 0) instead of
    emitting nan/inf.
    """
    c_item = subject_counts[pack["subject_of"]].astype(np.float64)      # (n_items,)

    total_pairs = c_item @ pack["pairs_per_item"]
    if not total_pairs > 0:
        raise RuntimeError(
            "Empty bootstrap draw: total_pairs <= 0 (no sampled subject carries "
            f"ladder items: total_pairs={total_pairs!r}). Refusing to emit nan/inf."
        )
    P_total = c_item @ pack["conc_per_item"]
    T_total = c_item @ pack["tie_per_item"]
    acc = 100.0 * P_total / total_pairs
    tie_rate = 100.0 * T_total / total_pairs

    # Pooled metric_sigma over every step score of the sampled subjects.
    w = c_item[:, None] * pack["step_valid"]                            # (n_items, 3)
    n_scores = w.sum()
    if n_scores > 1:
        sc = np.where(pack["step_valid"], pack["step_scores"], 0.0)
        mean1 = (w * sc).sum() / n_scores
        sumsq = (w * sc * sc).sum()
        sigma = np.sqrt(max(sumsq / n_scores - mean1**2, 0.0))
        sigma *= np.sqrt(n_scores / (n_scores - 1.0))
    else:
        sigma = 1.0
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0

    # z-threshold sweep: weighted count of concordant pairs with |diff| >= k*sigma
    # Weights are the per-SUBJECT draw counts looked up through the subject
    # index each concordant pair belongs to (`subject_counts[conc_subject_idx]`);
    # `c_item` above is per-ITEM and must not index a subject index array.
    w_conc_sorted = subject_counts[pack["conc_subject_idx"]].astype(np.float64)
    w_total = w_conc_sorted.sum()
    prefix = np.concatenate(([0.0], np.cumsum(w_conc_sorted)))           # prefix[i] = sum of first i
    positions = np.searchsorted(pack["abs_conc_sorted"], ZSCORE_THRESHOLDS_K * sigma, side="left")
    cnt_k = w_total - prefix[positions]

    curve = 100.0 * cnt_k / total_pairs
    auc_z = float(np.trapezoid(curve, ZSCORE_THRESHOLDS_K) / (ZSCORE_THRESHOLDS_K[-1] - ZSCORE_THRESHOLDS_K[0]))
    return float(acc), float(tie_rate), auc_z


def draw_counts_matrix(n_subjects, iters, seed):
    """One shared (iters, n_subjects) count matrix so every replicate resamples
    subjects *once* and reuses the identical counts across all runs — required
    for the paired (delta) bootstrap."""
    rng = np.random.default_rng(seed)
    probs = np.full(n_subjects, 1.0 / n_subjects)
    return rng.multinomial(n_subjects, probs, size=iters)


# ---------------------------------------------------------------------------
# Weighted self-check (the counts==1 sanity gate is blind to weight mapping)
# ---------------------------------------------------------------------------

# Fixed, non-uniform draw counts: a subject drawn 3x must weight its pairs 3x.
# A count of 0 zeroes that subject's pairs, and 1 subjects must be untouched.
SELF_CHECK_COUNTS_SEED = 0x5EEDB007


def _expected_replicate(scores, subject_of, n_subjects, counts):
    """Brute-force explicit expansion: no searchsorted, no suffix weights.

    `np.repeat` the item rows by their subject's draw count, then count pairs
    directly per threshold. This is the definition the vectorized
    `run_replicate` must reproduce.
    """
    counts = np.asarray(counts, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    idx = np.repeat(np.arange(len(scores)), counts[subject_of])
    if idx.size == 0:
        raise RuntimeError("self-check helper: empty expansion")
    rows = scores[idx]
    present = ~np.isnan(rows)                                      # step present?
    s = np.where(present, rows, 0.0)                               # nan-safe copy
    # pooled sigma over all step scores of the sampled rows (production: std ddof=1)
    flat = rows[present]
    sigma = float(np.std(flat, ddof=1)) if flat.size > 1 else 1.0
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0

    # every pair of PRESENT steps, like production's `i < j` loops over the
    # image's present-step list (a missing middle step leaves the (0, 2) pair)
    a_i, a_j = [], []
    total = 0
    n_steps = s.shape[1]
    for si in range(n_steps):
        for sj in range(si + 1, n_steps):
            m = present[:, si] & present[:, sj]
            if not m.any():
                continue
            a_i.append(s[m, si])
            a_j.append(s[m, sj])
            total += int(m.sum())
    if not a_i or total == 0:
        raise RuntimeError("self-check helper: no complete pairs to check")
    a_i = np.concatenate(a_i)
    a_j = np.concatenate(a_j)
    signs = np.where(a_i > a_j, 1.0, np.where(a_i < a_j, -1.0, 0.0))
    p_total = int((signs == 1.0).sum())
    t_total = int((signs == 0.0).sum())
    if total != p_total + t_total + int((signs == -1.0).sum()):
        raise RuntimeError("self-check helper: pair accounting mismatch")

    absdiff = np.abs(a_i - a_j)
    zc = np.array([
        float(((absdiff >= k * sigma) & (signs == 1.0)).sum()) for k in ZSCORE_THRESHOLDS_K
    ])
    curve = 100.0 * zc / total
    auc = float(np.trapezoid(curve, ZSCORE_THRESHOLDS_K) / (ZSCORE_THRESHOLDS_K[-1] - ZSCORE_THRESHOLDS_K[0]))
    return (100.0 * p_total / total, 100.0 * t_total / total, auc, sigma)


def self_check_count_vector(n_subjects, seed=SELF_CHECK_COUNTS_SEED):
    """Deterministic non-uniform counts: mostly 1, several 0 / 2 / 3 / 5 draws.

    All-zero and all-one vectors are useless as gates (they either weight every
    pair identically or drop everything). This vector is identical for a given
    `n_subjects` on every machine and every run.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    counts = rng.integers(1, 6, size=n_subjects, dtype=np.int64)  # {1..5}
    # zero out ~1/8 of the subjects so the 0-weight path is exercised too
    zeroed = rng.choice(n_subjects, size=max(1, n_subjects // 8), replace=False)
    counts[zeroed] = 0
    if counts.sum() < 2:
        raise RuntimeError("self-check counts degenerate: every subject zeroed")
    return counts.astype(np.int64)


def check_bootstrap_weighting(packs, n_subjects, seed=SELF_CHECK_COUNTS_SEED, tol=1e-9):
    """Compare run_replicate's acc/tie/AUC_z against explicit expansion.

    The published `bootstrap_sanity_check.csv` runs with counts == 1, where all
    resampling weights equal 1: it cannot distinguish correct from wrong
    weight-to-pair mapping. This gate uses a fixed non-uniform count vector so
    each subject's draw count actually propagates to its pairs.
    """
    counts = self_check_count_vector(n_subjects, seed)
    print(f"\nWeighted self-check (non-uniform counts: "
          f"sum={int(counts.sum())}, zeros={int((counts==0).sum())}, "
          f"max={int(counts.max())}):")
    worst = 0.0
    for run_name, pack in packs.items():
        exp_acc, exp_tie, exp_auc, _ = _expected_replicate(
            np.where(pack["step_valid"], pack["step_scores"], np.nan),
            pack["subject_of"], n_subjects, counts,
        )
        got_acc, got_tie, got_auc = run_replicate(pack, counts.astype(np.float64))
        diffs = (abs(got_acc - exp_acc), abs(got_tie - exp_tie), abs(got_auc - exp_auc))
        worst = max(worst, max(diffs))
        ok = all(d <= tol for d in diffs)
        print(f"  {run_name:>10}: acc {got_acc:9.5f}/{exp_acc:9.5f} "
              f"tie {got_tie:9.5f}/{exp_tie:9.5f} auc {got_auc:9.5f}/{exp_auc:9.5f} "
              f"max_diff={max(diffs):.2e} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise RuntimeError(
                f"run_replicate disagrees with explicit subject expansion for "
                f"'{run_name}' under non-uniform counts {counts.tolist()}: "
                f"got (acc={got_acc!r}, tie={got_tie!r}, auc={got_auc!r}) vs expected "
                f"(acc={exp_acc!r}, tie={exp_tie!r}, auc={exp_auc!r}). "
                "The resampling weight is mapped onto pairs incorrectly."
            )
    print(f"  all runs match explicit expansion within {tol:.0e}")
    return worst


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("Loading subjects (ASINs) from metadata...")
    subjects = build_subjects(args.data_dir)
    if args.include_file:
        subjects = restrict_subjects_to_include(subjects, args.include_file)
    asins = sorted(subjects.keys())
    subject_index = {a: i for i, a in enumerate(asins)}
    n_sequence_keys = sum(len(v) for v in subjects.values())
    print(f"  {len(asins)} subjects, {n_sequence_keys} image keys")

    ladder = [step_dir for step_dir, _ in PRESET_SEQUENCES["3-step"]]
    print(f"Ladder (3-step): {ladder}")

    packs = {}
    subject_keys = {k for keys in subjects.values() for k in keys}
    for run_name in RUNS:
        print(f"Loading run '{run_name}'...")
        ladder_scores = load_ladder_scores(
            args.rating_dir, run_name,
            data_dir=args.data_dir, rubrics_dir=args.rubrics_dir,
            subject_keys=subject_keys,
        )
        for step_dir in ladder:
            print(f"  {step_dir}: {len(ladder_scores[step_dir])} scores")
        packs[run_name] = pack_run(run_name, ladder_scores, subjects, subject_index)
        print(f"  items with >=2 ladder steps: {packs[run_name]['n_items']}")

    # Weighted self-check: the full-sample gate below uses counts == 1, where every
    # resampling weight is 1 and therefore cannot detect a weight-mapping defect.
    # Compare run_replicate against an explicit subject expansion on a fixed
    # non-uniform count vector before any number is written.
    check_bootstrap_weighting(packs, len(asins), args.seed)

    # Full-sample sanity check (counts = 1) reproduces the point estimates.
    print("\nSanity check (full sample, counts=1):")
    full_counts = np.ones(len(asins))
    sanity_rows = []
    for run_name in RUNS:
        acc, tie, auc = run_replicate(packs[run_name], full_counts)
        print(f"  {run_name:>10}: PairwiseAccuracy {acc:.4f}% | TieRate {tie:.4f}% | AUC_z {auc:.4f}")
        sanity_rows.append({
            "run": run_name,
            "items": packs[run_name]["n_items"],
            "pairs": int(round(packs[run_name]["pairs_per_item"].sum())),
            "pairwise_accuracy_pct": acc,
            "tie_rate_pct": tie,
            "auc_z": auc,
        })

    os.makedirs(args.output_dir, exist_ok=True)
    pd.DataFrame(sanity_rows).to_csv(
        os.path.join(args.output_dir, "bootstrap_sanity_check.csv"), index=False
    )

    boot = {run_name: {k: np.empty(args.iters) for k in STAT_LABELS} for run_name in RUNS}
    counts_matrix = draw_counts_matrix(len(asins), args.iters, args.seed)
    log_every = max(args.iters // 20, 1)
    print(f"\nRunning {args.iters} bootstrap replicates (seed={args.seed})...")
    for r in range(args.iters):
        counts = counts_matrix[r]
        for run_name in RUNS:
            acc, tie, auc = run_replicate(packs[run_name], counts)
            boot[run_name]["acc"][r] = acc
            boot[run_name]["tie"][r] = tie
            boot[run_name]["auc"][r] = auc
        if (r + 1) % log_every == 0:
            print(f"  replicate {r + 1}/{args.iters}", flush=True)

    # Per-method summary
    method_rows = []
    for run_name in RUNS:
        pack = packs[run_name]
        p_acc, p_tie, p_auc = run_replicate(pack, full_counts)
        points = {"acc": p_acc, "tie": p_tie, "auc": p_auc}
        for key, label in STAT_LABELS.items():
            samples = boot[run_name][key]
            method_rows.append({
                "Method": run_name,
                "Statistic": label,
                "Point": points[key],
                "CI_Lower": float(np.percentile(samples, 2.5)),
                "CI_Upper": float(np.percentile(samples, 97.5)),
                "Boot_Mean": float(np.mean(samples)),
                "Boot_SD": float(np.std(samples, ddof=1)),
                "Items": pack["n_items"],
            })
    df_methods = pd.DataFrame(method_rows)

    # Paired delta summary (variant - baseline, shared subject counts)
    delta_rows = []
    for cmp_name, base, variant in COMPARISONS:
        b_acc, b_tie, b_auc = run_replicate(packs[base], full_counts)
        v_acc, v_tie, v_auc = run_replicate(packs[variant], full_counts)
        d_points = {"acc": v_acc - b_acc, "tie": v_tie - b_tie, "auc": v_auc - b_auc}
        for key, label in STAT_LABELS.items():
            d_samples = boot[variant][key] - boot[base][key]
            lo, hi = (float(np.percentile(d_samples, 2.5)), float(np.percentile(d_samples, 97.5)))
            d_point = d_points[key]
            delta_rows.append({
                "Comparison": cmp_name,
                "Baseline": base,
                "Variant": variant,
                "Statistic": label,
                "Delta_Point": float(d_point),
                "Delta_CI_Lower": lo,
                "Delta_CI_Upper": hi,
                "Delta_Boot_Mean": float(np.mean(d_samples)),
                "P_Delta_GT_0": float(np.mean(d_samples > 0)),
                "Significant_95": bool(lo > 0 or hi < 0),
            })
    df_deltas = pd.DataFrame(delta_rows)

    methods_csv = os.path.join(args.output_dir, "bootstrap_ci_methods.csv")
    deltas_csv = os.path.join(args.output_dir, "bootstrap_ci_deltas.csv")
    sanity_csv = os.path.join(args.output_dir, "bootstrap_sanity_check.csv")
    df_methods.to_csv(methods_csv, index=False)
    df_deltas.to_csv(deltas_csv, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 110)
    print(f"SUBJECT-CLUSTERED BOOTSTRAP 95% CIs ({len(asins)} ASINs, {args.iters} replicates, "
          f"seed={args.seed})")
    print("=" * 110)
    print(df_methods.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n" + "=" * 110)
    print("PAIRED DELTAS (variant - baseline)")
    print("=" * 110)
    print(df_deltas.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved: {methods_csv}\nSaved: {deltas_csv}\nSaved: {sanity_csv}")


if __name__ == "__main__":
    main()
