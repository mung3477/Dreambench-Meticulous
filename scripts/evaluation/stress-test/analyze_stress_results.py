#!/usr/bin/env python3
"""Analyze stress-test degradation from reference-bbox localization errors.

Inputs (produced by scripts/evaluation/execution/run_stress-test_bbox-crop.sh):

  rating     rating/stress-test/flux-klein/<rung>/<metric_tag>_stress-<cond>_bbox-crop_results.json
             -> flat {sample_key: score}
  diagnostic outputs/bbox_crop_eval/stress-test/flux-klein/<rung>/evaluation_results_<metric_tag>_stress-<cond>.json
             -> {"pair_details": [{rubric_scores: [{rubric_title, status, ...}]}]}

<metric_tag> is --metric_tag (default ours-Qwen3-VL-8B-Instruct, the 'ours' judge
tag; clip/viescore runs use the bare 'clip'/'viescore' tag).

Baseline condition = 'original'. Missing files are skipped and listed (a sweep
may be partial). Outputs analysis/summary.{json,csv,md} under
outputs/bbox_crop_eval/stress-test/.

Per (rung, cond): MAE, mean delta, p95 |delta|, fraction of sample_keys with
|delta| > 0.1, Kendall tau-b vs baseline over common sample_keys, and the
percentage of rubric-level status flips (Very Poor=0 .. Excellent=4).
Cross-rung: for each cond, whether mean(original) > mean(noised-0.625x) >
mean(noised-0.25x) holds, plus the fraction of conds where it is preserved
relative to the baseline condition.

scipy is not installed in .venv-vllm, so tau-b is implemented here directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

STRESS_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "stress-test"
RATING_DIR = REPO_ROOT / "rating" / "stress-test" / "flux-klein"
DEFAULT_ANALYSIS_DIR = STRESS_DIR / "analysis"

RUNGS = [
    "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
]
RUNGS_SHORT = {
    "original": "original",
    "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10": "noised-0.625x",
    "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10": "noised-0.25x",
}
CONDS = [
    "original", "iou-90", "iou-80", "iou-70", "iou-60", "iou-50", "iou-40",
    "wide-10", "wide-20", "wide-30", "wide-40", "wide-50",
    "drop-1", "drop-2", "drop-3", "drop-4", "drop-5",
    # Crop-content stress (SDG crop only, applied by the evaluator's
    # --crop_perturb --crop_perturb_target sdg flags against cache_original.json).
    # Single-axis sweep: these run on the ORIGINAL rung only, so the noised-rung
    # rating files below are expected to be missing and are skipped as such.
    "occl-side-10", "occl-side-20", "occl-side-30", "occl-side-50",
    "contrast-80", "contrast-60", "contrast-40",
    # Informed-occlusion experiment (fullpool only): same occl-side-* specs rerun
    # with --judge_occlusion_note (the judge is told the black strip is intended
    # viewpoint/self-occlusion, not a generation defect). Ratings/diagnostics use
    # the "-informed" tag suffix, so they coexist with the uninformed files. On
    # other tracks these simply appear as missing files and are skipped.
    "occl-side-10-informed", "occl-side-20-informed", "occl-side-30-informed", "occl-side-50-informed",
]
BASELINE = "original"
STATUS_LEVEL = {"very poor": 0, "poor": 1, "fair": 2, "good": 3, "excellent": 4}
DELTA_THRESHOLD = 0.1

# Sample keys that are structurally constant 0.0 in every condition because the SDG image cannot
# be loaded at all (10-byte ASCII stub), so the pair is always 'Very Poor (Missing)'. Their
# presence in delta/tau statistics adds no signal and a fixed offset, so they are reported but
# excluded from the per-(rung,cond) statistics.
CONSTANT_ZERO_KEYS = {
    "raw_meta_All_Beauty_B01GHQMIKU_variation_2": "SDG image is a 10-byte ASCII stub ('not a jpeg'); PIL cannot load it, so the pair is always scored 0.0 'Very Poor (Missing)'.",
}


def status_level(status: str) -> Optional[int]:
    """Map a rubric status string to its 0-4 level; None if unmappable."""
    if not status:
        return None
    s = str(status).strip().lower()
    s = s.split("(")[0].strip()          # 'Very Poor (Missing)' -> 'very poor'
    if s in STATUS_LEVEL:
        return STATUS_LEVEL[s]
    for key, val in STATUS_LEVEL.items():
        if key in s:
            return val
    return None


DEFAULT_METRIC_TAG = "ours-Qwen3-VL-8B-Instruct"


def rating_path(rating_dir: Path, rung: str, cond: str, metric_tag: str = DEFAULT_METRIC_TAG) -> Path:
    return rating_dir / rung / f"{metric_tag}_stress-{cond}_bbox-crop_results.json"


def diagnostic_path(stress_dir: Path, rung: str, cond: str, metric_tag: str = DEFAULT_METRIC_TAG) -> Path:
    return stress_dir / rung / f"evaluation_results_{metric_tag}_stress-{cond}.json"


def load_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def kendall_tau_b(xs: List[float], ys: List[float]) -> Optional[float]:
    """Kendall's tau-b over paired samples (handles ties in either variable).

    tau-b = (n_concordant - n_discordant) /
            sqrt((n0 - n_ties_x) * (n0 - n_ties_y))   with n0 = n(n-1)/2
    Returns None when fewer than 2 pairs or the denominator is 0 (all tied).
    """
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0:
                ties_x += 1
            if dy == 0:
                ties_y += 1
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) / 2.0
    denom = math.sqrt((n0 - ties_x) * (n0 - ties_y))
    if denom == 0:
        return None
    return (concordant - discordant) / denom


def fold_sum(values) -> float:
    """Left-fold float sum.

    Deliberately NOT the builtin sum(): CPython's sum() fast-path for floats can
    reorder/vectorize the accumulation, which changes the last ULP of the result
    versus a plain left fold. The published 89-track artifacts were produced with
    a left fold, so this helper keeps regenerated statistics bit-identical to them.
    """
    total = 0.0
    for v in values:
        total += float(v)
    return total


def fold_mean(values) -> Optional[float]:
    return fold_sum(values) / len(values) if values else None


def quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1 - frac) + s[hi] * frac)


def status_flip_pct(base_levels: List[int], cond_levels: List[int]) -> Optional[float]:
    """Fraction of paired rubric-level statuses that changed level."""
    if not base_levels or len(base_levels) != len(cond_levels):
        return None
    changed = sum(1 for a, b in zip(base_levels, cond_levels) if a != b)
    return 100.0 * changed / len(base_levels)


def load_scope_asins(path: Optional[str]) -> Optional[set]:
    """ASIN scope for the statistics; None when unrestricted (all keys)."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"--scope_asins file not found: {p}")
    asins = {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not asins:
        raise ValueError(f"--scope_asins file is empty: {p}")
    return asins


def in_scope(sample_key: str, scope_asins: Optional[set]) -> bool:
    """sample_key = '<category>_<asin>_variation_N'.

    Categories themselves contain underscores ('Health_and_Household'), so the
    ASIN is taken from the right: the last '_variation_N' field is stripped and
    the remaining tail (ASIN) is bounded by the next '_' from the right too.
    An ASIN is always a B-prefixed token (e.g. B000BBPSFA).
    """
    if scope_asins is None:
        return True
    key = str(sample_key)
    if "_variation_" not in key:
        return False
    head, _, _tail = key.rpartition("_variation_")
    parts = head.split("_")
    # Asins are single underscore-free tokens: take trailing B-prefixed tokens.
    asin_candidates = [p for p in parts if p.startswith("B") and len(p) == 10]
    return bool(asin_candidates) and asin_candidates[-1] in scope_asins


def scoped_diag_levels(diag, scope_asins: Optional[set]) -> List[int]:
    """Rubric status levels of the pairs whose ASIN is in scope."""
    levels = []
    for pair in (diag or {}).get("pair_details", []) if isinstance(diag, dict) else []:
        if not in_scope(pair.get("sample_key", ""), scope_asins):
            continue
        for r in pair.get("rubric_scores", []):
            lvl = status_level(r.get("status", ""))
            if lvl is not None:
                levels.append(lvl)
    return levels


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze stress-test bbox perturbation degradation")
    ap.add_argument("--cond", default="all", help="condition slug or 'all'")
    ap.add_argument("--metric_tag", default=DEFAULT_METRIC_TAG,
                    help="metric tag used in the rating/diagnostic filenames "
                         "(default: %(default)s; use 'clip' or 'viescore' for those metrics)")
    ap.add_argument("--rating_root", default=str(RATING_DIR),
                    help="root holding <rung>/<metric>_stress-<cond>_bbox-crop_results.json")
    ap.add_argument("--out_dir", default=str(DEFAULT_ANALYSIS_DIR),
                    help="analysis output directory (summary.{json,csv,md})")
    ap.add_argument("--output_root", default=None,
                    help="track outputs root (default: <out_dir>'s track root, i.e. the "
                         "diagnostics live under <output_root>/<rung>/); overrides the "
                         "89-track diagnostic path")
    ap.add_argument("--scope_asins", default=None,
                    help="optional file of ASINs; restricts every statistic to those ASINs "
                         "and additionally writes summary{,_vetted89,_nonvetted}.{json,csv,md}")
    args = ap.parse_args()

    conds = CONDS if args.cond == "all" else [args.cond]
    for c in conds:
        if c not in CONDS:
            print(f"[Error] unknown condition '{c}'")
            return 2

    rating_root = Path(args.rating_root)
    out_dir = Path(args.out_dir)
    # Diagnostics root holds <rung>/evaluation_results_...json. Two sources, in order:
    #   1. explicit --output_root (the track's outputs/<...> root), or
    #   2. <out_dir> when it is the conventional '<track_root>/analysis' directory,
    #      otherwise the 89-track diagnostics root (the default --out_dir parent).
    if args.output_root:
        diag_root = Path(args.output_root)
    elif out_dir.name == "analysis":
        diag_root = out_dir.parent
    else:
        diag_root = STRESS_DIR / "flux-klein"
        if out_dir != DEFAULT_ANALYSIS_DIR:
            print(f"[Note] --out_dir is not an 'analysis' dir; diagnostics are read from "
                  f"{diag_root}. Pass --output_root to override.")
    try:
        scope_asins = load_scope_asins(args.scope_asins)
    except (OSError, ValueError) as e:
        print(f"[Error] {e}")
        return 2

    baseline: Dict[str, Dict[str, float]] = {}
    baseline_diag: Dict[str, dict] = {}
    ratings: Dict[Tuple[str, str], Dict[str, float]] = {}
    missing: List[str] = []

    for rung in RUNGS:
        for cond in conds:
            rp, dp = rating_path(rating_root, rung, cond, args.metric_tag), diagnostic_path(diag_root, rung, cond, args.metric_tag)
            rdata = load_json(rp)
            if not isinstance(rdata, dict):
                missing.append(str(rp))
                rdata = {}
            ddata = load_json(dp)
            if not isinstance(ddata, dict):
                missing.append(str(dp))
                ddata = {}
            # Scope filtering happens in compute_stats (it also slices the baseline
            # and the status-flip diagnostics), so keep ratings unfiltered here.
            ratings[(rung, cond)] = {k: float(v) for k, v in rdata.items()
                                     if isinstance(v, (int, float))}
            if cond == BASELINE:
                baseline[rung] = dict(ratings[(rung, cond)])
                baseline_diag[rung] = ddata

    if not any(baseline.values()):
        print("[Error] baseline ('original') rating files missing for every rung; nothing to compare.")
        return 1

    def compute_stats(ratings_, baseline_, baseline_diag_, key_filter, scope_for_flips):
        """Per-(rung,cond) rows + cross-rung table for one key filter.

        `key_filter` restricts the sample keys (a tuple slice predicate); the
        baseline condition row uses only the keys the filter keeps. Used once for
        the unrestricted run and, when --scope_asins is given, once per slice.
        """
        local_rows = []
        local_cross: Dict[str, dict] = {}
        for cond in conds:
            rung_means: Dict[str, Optional[float]] = {}
            for rung in RUNGS:
                base = {k: v for k, v in baseline_.get(rung, {}).items() if key_filter(k)}
                cur = {k: v for k, v in ratings_.get((rung, cond), {}).items() if key_filter(k)}
                common = sorted(set(base) & set(cur) - set(CONSTANT_ZERO_KEYS))
                excluded = sorted(set(base) & set(cur) & set(CONSTANT_ZERO_KEYS))
                if cond == BASELINE or not common:
                    # Baseline row: mean over the FILTERED baseline keys, so a scoped run
                    # reports its own baseline. With key_filter = keep-all this is exactly
                    # the legacy (unscoped) value - verified byte-identical in the regression.
                    base_mean = fold_mean(list(base.values())) if base else None
                    base_all = base_mean if cond == BASELINE else None
                    row = {
                        "rung": RUNGS_SHORT[rung], "cond": cond,
                        "n_samples": len(base) if cond == BASELINE else len(common),
                        "mean_cond": base_all,
                        "mean_baseline": base_all,
                        "mae": None, "mean_delta": None, "p95_abs_delta": None,
                        "frac_abs_delta_gt_0.1": None, "kendall_tau_b": None,
                        "status_flip_pct": None, "n_rubric_statuses": 0,
                        "excluded_constant_keys": excluded,
                    }
                else:
                    deltas = [cur[k] - base[k] for k in common]
                    abs_deltas = [abs(d) for d in deltas]
                    cur_diag = load_json(diagnostic_path(diag_root, rung, cond, args.metric_tag)) or {}
                    base_levels = scoped_diag_levels(baseline_diag_.get(rung, {}), scope_for_flips)
                    cur_levels = scoped_diag_levels(cur_diag, scope_for_flips)
                    flip = status_flip_pct(base_levels, cur_levels)
                    row = {
                        "rung": RUNGS_SHORT[rung], "cond": cond,
                        "n_samples": len(common),
                        "mean_cond": fold_mean([cur[k] for k in common]),
                        "mean_baseline": fold_mean([base[k] for k in common]),
                        "mae": fold_mean(abs_deltas),
                        "mean_delta": fold_mean(deltas),
                        "p95_abs_delta": quantile(abs_deltas, 0.95),
                        "frac_abs_delta_gt_0.1": (sum(1 for d in abs_deltas if d > DELTA_THRESHOLD) / len(abs_deltas)),
                        "kendall_tau_b": kendall_tau_b([base[k] for k in common], [cur[k] for k in common]),
                        "status_flip_pct": flip,
                        "n_rubric_statuses": len(cur_levels) if cur_levels else 0,
                        "excluded_constant_keys": excluded,
                    }
                rung_means[rung] = row["mean_cond"]
                local_rows.append(row)

            m = [rung_means.get(r) for r in RUNGS]
            ordered_ok = all(x is not None for x in m) and m[0] > m[1] > m[2]
            base_means = [fold_mean(list({k: v for k, v in baseline_[r].items() if key_filter(k)}.values()))
                          if baseline_.get(r) else None
                          for r in RUNGS]
            baseline_ordered = all(x is not None for x in base_means) and base_means[0] > base_means[1] > base_means[2]
            local_cross[cond] = {
                "means": {RUNGS_SHORT[r]: rung_means.get(r) for r in RUNGS},
                "ladder_order_preserved": bool(ordered_ok),
                "baseline_ladder_order_preserved": bool(baseline_ordered),
            }
        return local_rows, local_cross

    def summarize(cross_):
        n = sum(1 for v in cross_.values() if v["ladder_order_preserved"])
        return {
            "cond_with_ladder_ordering": n,
            "cond_total": len(cross_),
            "fraction_ordering_preserved": (n / len(cross_)) if cross_ else None,
            "baseline_cond_ladder_ordering_preserved":
                cross_.get(BASELINE, {}).get("ladder_order_preserved", False),
            "note": "ladder = mean(original) > mean(noised-0.625x) > mean(noised-0.25x)",
            "per_cond": {c: {"means": v["means"], "ladder_order_preserved": v["ladder_order_preserved"]}
                         for c, v in cross_.items()},
        }

    keep_all = lambda k: True
    # Primary run: unrestricted unless --scope_asins is given (then it IS the scoped slice).
    keep_primary = (lambda k: in_scope(k, scope_asins)) if scope_asins is not None else keep_all
    keep_vetted = (lambda k: in_scope(k, scope_asins)) if scope_asins is not None else keep_all
    keep_nonvetted = (lambda k: not in_scope(k, scope_asins)) if scope_asins is not None else keep_all

    rows, cross = compute_stats(ratings, baseline, baseline_diag, keep_primary, scope_asins)
    cross_summary = summarize(cross)
    baseline_preserved = cross_summary["baseline_cond_ladder_ordering_preserved"]
    n_preserved = cross_summary["cond_with_ladder_ordering"]

    def fmt(v, nd=4):
        return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    out_dir = Path(args.out_dir)

    def write_summary(rows_, cross_, missing_, cross_summary_, stem: str, tag: str = "") -> None:
        """summary json/csv/md under <stem>; identical schema for every scope slice."""
        summary = {"per_rung_cond": rows_, "cross_rung": cross_summary_,
                   "missing_files": sorted(set(missing_)),
                   "baseline_cond": BASELINE,
                   "scope": tag or "all_sample_keys",
                   "constant_zero_keys_excluded": {k: v for k, v in CONSTANT_ZERO_KEYS.items()}}
        with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        cols = ["rung", "cond", "n_samples", "mean_cond", "mean_baseline", "mae", "mean_delta",
                "p95_abs_delta", "frac_abs_delta_gt_0.1", "kendall_tau_b", "status_flip_pct",
                "n_rubric_statuses", "n_excluded_constant_keys", "excluded_constant_keys"]
        with open(out_dir / f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            def cell(r, c):
                if c == "n_excluded_constant_keys":
                    return len(r.get("excluded_constant_keys") or [])
                v = r.get(c)
                if isinstance(v, list):
                    return ";".join(v)
                return v
            for r in rows_:
                w.writerow({c: cell(r, c) for c in cols})

        n_preserved_ = sum(1 for v in cross_.values() if v["ladder_order_preserved"])
        lines = [f"# Stress-test analysis: reference-bbox localization errors ({tag or 'all sample keys'})", "",
                 f"- baseline condition: `{BASELINE}`",
                 f"- delta threshold: |delta| > {DELTA_THRESHOLD}",
                 f"- rung ladder: mean(original) > mean(noised-0.625x) > mean(noised-0.25x)",
                 f"- constant-zero sample keys excluded from delta/tau/flip statistics "
                 f"({len(CONSTANT_ZERO_KEYS)}): " + "; ".join(f"`{k}`" for k in CONSTANT_ZERO_KEYS), "",
                 "## Per (rung, cond)", "",
                 "| rung | cond | n | mean | mean(base) | MAE | mean delta | p95 &#124;delta&#124; | frac>0.1 | tau-b | status flip % |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows_:
            lines.append(
                f"| {r['rung']} | {r['cond']} | {r['n_samples']} | {fmt(r['mean_cond'])} | {fmt(r['mean_baseline'])} "
                f"| {fmt(r['mae'])} | {fmt(r['mean_delta'])} | {fmt(r['p95_abs_delta'])} "
                f"| {fmt(r['frac_abs_delta_gt_0.1'])} | {fmt(r['kendall_tau_b'])} | {fmt(r['status_flip_pct'], 2)} |")
        lines += ["", "## Cross-rung ladder ordering", "",
                  f"- conditions with ladder ordering preserved: {n_preserved_}/{len(cross_)}"
                  f" ({fmt(cross_summary_['fraction_ordering_preserved'], 3)})",
                  f"- baseline cond `{BASELINE}` ladder preserved: "
                  f"{cross_summary_['baseline_cond_ladder_ordering_preserved']}", "",
                  "| cond | mean original | mean noised-0.625x | mean noised-0.25x | preserved |",
                  "|---|---|---|---|---|"]
        for c, v in cross_.items():
            mm = v["means"]
            lines.append(f"| {c} | {fmt(mm.get('original'))} | {fmt(mm.get('noised-0.625x'))} "
                         f"| {fmt(mm.get('noised-0.25x'))} | {v['ladder_order_preserved']} |")
        if missing_:
            lines += ["", "## Missing files (skipped)", ""]
            lines += [f"- `{m}`" for m in sorted(set(missing_))]
        with open(out_dir / f"{stem}.md", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(rows, cross, missing, cross_summary, "summary",
                  "" if scope_asins is None else f"scoped to {len(scope_asins)} ASINs")
    print(f"[Analyze] rows={len(rows)} missing_files={len(set(missing))}")
    print(f"[Analyze] ladder ordering preserved for {n_preserved}/{len(cross)} conditions "
          f"(baseline {BASELINE}: {baseline_preserved})")
    for r in rows:
        print(f"[row] {r['rung']:14s} {r['cond']:9s} n={r['n_samples']:3d} "
              f"mae={fmt(r['mae'])} mean_delta={fmt(r['mean_delta'])} "
              f"tau={fmt(r['kendall_tau_b'])} flip%={fmt(r['status_flip_pct'], 2)}")
    print(f"[Analyze] wrote {out_dir}/summary.json, summary.csv, summary.md"
          + (" (+ vetted89/nonvetted slices)" if scope_asins is not None else ""))

    if scope_asins is not None:
        # The scope file names the vetted subset; emit both slices so the full-pool
        # track can be compared against the vetted-89 baseline without a second run.
        for stem, tag, keep in (("summary_vetted89", "vetted89 (scope file ASINs)", keep_vetted),
                                ("summary_nonvetted", "nonvetted (all other ASINs)", keep_nonvetted)):
            r_slice, c_slice = compute_stats(ratings, baseline, baseline_diag, keep, scope_asins)
            write_summary(r_slice, c_slice, missing, summarize(c_slice), stem,
                          f"scoped to {tag}")
            n_base = sum(r["n_samples"] for r in r_slice if r["cond"] == BASELINE)
            print(f"[Analyze] {stem}: baseline samples={n_base} rows={len(r_slice)} ladder preserved "
                  f"{sum(1 for v in c_slice.values() if v['ladder_order_preserved'])}/{len(c_slice)} "
                  f"-> {out_dir}/{stem}.{{json,csv,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
