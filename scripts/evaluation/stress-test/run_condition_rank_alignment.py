#!/usr/bin/env python3
"""
run_condition_rank_alignment.py

Drives scripts/evaluation/utils/calculate_rank_alignment_with_sensitivity.py (UNMODIFIED)
once per reference-bbox perturbation condition of the bbox-crop stress test, via
per-condition "shadow" rating trees:

    <shadow>/<cond>/{original, noised-0.625x_..., noised-0.25x_...}/
        <metric_tag>_bbox-crop_results.json   (symlink -> the condition's stress rating)

<metric_tag> is --metric_tag (default ours-Qwen3-VL-8B-Instruct, the 'ours' judge tag;
clip/viescore runs use the bare 'clip'/'viescore' tag).

so the 3-step ladder (original -> noised-0.625x -> noised-0.25x) is ranked under EACH
bbox condition. Aggregates Pairwise Accuracy %, Tie Rate %, AUC_z and the 3-step
pairwise decomposition (orig->0.625x, 0.625x->0.25x, orig->0.25x) into one table.

usage:
  # 89 track (legacy behaviour: ratings, aggregated CSV and per-condition utils
  # outputs all under the 89-track tree)
  .venv-build-dataset/bin/python scripts/evaluation/stress-test/run_condition_rank_alignment.py

  # full-pool track: every output lands under the full-pool analysis tree
  .venv-build-dataset/bin/python scripts/evaluation/stress-test/run_condition_rank_alignment.py \
      --rating_root rating/stress-test-fullpool/flux-klein

  # explicit redirect (also the only way to (re)write the 89-track tree; it warns)
  ... --rating_root rating/stress-test-fullpool/flux-klein \
      --out  outputs/bbox_crop_eval/stress-test-fullpool/analysis/stress_condition_rank_alignment.csv \
      --out_root outputs/bbox_crop_eval/stress-test-fullpool/analysis/rank_alignment

Output routing (per-condition utils files + aggregated CSV) follows --rating_root:
full-pool ratings -> outputs/bbox_crop_eval/stress-test-fullpool/analysis/rank_alignment,
everything else -> outputs/bbox_crop_eval/stress-test/analysis/rank_alignment (the legacy
89-track tree, which is READ-ONLY unless --out_root/--out name it EXPLICITLY).
--out <path> sets the aggregated CSV; --out_root <dir> the per-condition utils outputs;
--shadow_root <dir> the symlink scratch tree (default /tmp/opencode/stress_auc);
--conditions <slugs...> limits the sweep; --metric_tag <tag> selects the metric tag
of the rating filenames (default ours-Qwen3-VL-8B-Instruct).
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
UTILS_SCRIPT = os.path.join(REPO, "scripts", "evaluation", "utils", "calculate_rank_alignment_with_sensitivity.py")
RATING_ROOT = os.path.join(REPO, "rating", "stress-test", "flux-klein")
FULLPOOL_RATING_ROOT = os.path.join(REPO, "rating", "stress-test-fullpool", "flux-klein")
# Track roots. The 89-track analysis tree is READ-ONLY for full-pool work: a
# default run never writes there (see main()); it is only written when the caller
# passes --out_root <that tree> explicitly (and gets a loud warning for it).
OUT_ROOT = os.path.join(REPO, "outputs", "bbox_crop_eval", "stress-test", "analysis", "rank_alignment")
FULLPOOL_OUT_ROOT = os.path.join(REPO, "outputs", "bbox_crop_eval", "stress-test-fullpool", "analysis", "rank_alignment")
AGG_CSV = os.path.join(REPO, "outputs", "bbox_crop_eval", "stress-test", "analysis", "stress_condition_rank_alignment.csv")
FULLPOOL_AGG_CSV = os.path.join(REPO, "outputs", "bbox_crop_eval", "stress-test-fullpool", "analysis", "stress_condition_rank_alignment.csv")
# Scratch for the per-condition "shadow" rating trees. Kept as a directory: the
# utils script only reads the symlinked rating files from it.
SHADOW_ROOT = os.environ.get("STRESS_AUC_SHADOW", "/tmp/opencode/stress_auc")
PY = os.path.join(REPO, ".venv-build-dataset", "bin", "python")

# Metric tag used in the rating filenames. The 'ours' judge tag carries the judge
# model name; clip/viescore ratings use the bare tag (no judge-model infix).
DEFAULT_METRIC_TAG = "ours-Qwen3-VL-8B-Instruct"

# The utils script (calculate_rank_alignment_with_sensitivity.py) only reads
# rating filenames listed in its hardcoded metric_files dict. The shadow-tree
# symlink must therefore be named after one of THOSE filenames, not after the
# raw metric tag: dino/clip/viescore map to the utils' canonical metric files,
# while the ours tag already matches its "Ours" entry verbatim.
SHADOW_NAME_BY_TAG = {
    "clip": "clip_results.json",
    "dino": "dino_results.json",
    "viescore": "viescore_results.json",
}


def metric_file(metric_tag: str = DEFAULT_METRIC_TAG) -> str:
    if metric_tag in SHADOW_NAME_BY_TAG:
        return SHADOW_NAME_BY_TAG[metric_tag]
    return f"{metric_tag}_bbox-crop_results.json"


def shadow_root_for(metric_tag: str, explicit: str = None) -> str:
    """Per-metric shadow root: mixing metrics in one shadow dir makes the utils
    summary contain one row per metric, and rows[0] may then be the WRONG
    metric's row (silent cross-metric data). The legacy path is kept only for
    the default ours tag (byte-compatible with the published 89-track run)."""
    if explicit:
        return os.path.abspath(explicit)
    if metric_tag == DEFAULT_METRIC_TAG:
        return SHADOW_ROOT
    return os.path.join(SHADOW_ROOT + "_" + metric_tag)


RUNG_DIRS = {
    "original": "original",
    "noised-0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "noised-0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}
CONDITIONS = (
    ["original"]
    + [f"iou-{x}" for x in (90, 80, 70, 60, 50, 40)]
    + [f"wide-{x}" for x in (10, 20, 30, 40, 50)]
    + [f"drop-{k}" for k in (1, 2, 3, 4, 5)]
    # Crop-content conditions (occl-side-*, contrast-*) are deliberately NOT in
    # this default list: they run on the original rung only (single-axis sweep,
    # no crop x noise combinations), so the 3-step ladder this script ranks has
    # no noised-rung ratings for them. Pass them explicitly via --conditions
    # only if such ratings ever exist.
)


def rating_path(rating_root: str, rung_key: str, cond: str, metric_tag: str = DEFAULT_METRIC_TAG) -> str:
    return os.path.join(rating_root, RUNG_DIRS[rung_key], f"{metric_tag}_stress-{cond}_bbox-crop_results.json")


def read_one_row(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[0] if rows else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--metric_tag", default=DEFAULT_METRIC_TAG,
                    help="metric tag of the rating filenames (default: %(default)s; "
                         "use 'clip' or 'viescore' for those metrics)")
    ap.add_argument("--rating_root", default=RATING_ROOT,
                    help="root holding <rung>/<metric>_stress-<cond>_bbox-crop_results.json")
    ap.add_argument("--out", default=AGG_CSV,
                    help="aggregated CSV (default: the 89-track analysis path for the 89 track, "
                         "the full-pool path when --rating_root points at the full-pool ratings)")
    ap.add_argument("--out_root", default=None,
                    help="per-condition utils output dir (default: tracks --rating_root - "
                         "outputs/bbox_crop_eval/stress-test-fullpool/analysis/rank_alignment for "
                         "the full-pool track, outputs/bbox_crop_eval/stress-test/analysis/rank_alignment "
                         "for the 89 track). Passing a path under the read-only 89-track tree is "
                         "allowed but logged as a warning.")
    ap.add_argument("--shadow_root", default=None,
                    help="scratch dir for the per-condition symlink trees (default: %(default)s)")
    args = ap.parse_args()

    if not args.conditions:
        print("[Error] --conditions needs at least one condition slug (or omit the flag for all).")
        return 2

    rating_root = os.path.abspath(args.rating_root)
    # --- output-root selection -------------------------------------------------
    # 1. explicit --out_root wins (with a warning when it targets the 89-track tree);
    # 2. else follow --rating_root: the full-pool ratings go to the full-pool tree,
    #    anything else keeps the legacy 89-track path (backward compatible).
    if args.out_root:
        out_root = os.path.abspath(args.out_root)
    else:
        out_root = FULLPOOL_OUT_ROOT if rating_root == FULLPOOL_RATING_ROOT else OUT_ROOT

    # Guard: never write into the 89-track analysis tree unless asked for explicitly.
    # This is what keeps that protected tree safe from full-pool regressions.
    def under(path: str, root: str) -> bool:
        p = os.path.abspath(path).rstrip("/")
        r = os.path.abspath(root).rstrip("/")
        return p == r or p.startswith(r + os.sep)

    out_csv = os.path.abspath(args.out)
    # The aggregated CSV follows the same rule: never land in the 89-track analysis
    # dir unless --out names it.
    if (args.out == AGG_CSV) and (rating_root == FULLPOOL_RATING_ROOT):
        out_csv = FULLPOOL_AGG_CSV
        print(f"[Out] full-pool --rating_root detected; aggregated CSV -> {out_csv}")

    # Guard: the 89-track analysis tree is READ-ONLY for full-pool work. A write is
    # allowed there only when it belongs to the 89 track (default ratings -> default
    # outputs: the verified legacy behaviour) or when the caller names that root
    # explicitly via --out_root/--out (loud warning, content is then their call).
    same_track = under(rating_root, RATING_ROOT)
    is_89_tree = under(out_root, OUT_ROOT) or under(os.path.dirname(out_csv), os.path.dirname(OUT_ROOT))
    if is_89_tree and not same_track and not args.out_root:
        print(f"[Error] refusing to write the 89-track analysis tree ({out_root}) from a "
              f"non-89-track --rating_root ({rating_root}) without an explicit --out_root; "
              f"use the full-pool root for full-pool runs: {FULLPOOL_OUT_ROOT}")
        return 2
    if is_89_tree and not same_track:
        print(f"[Warn] --out_root/--out targets the 89-track analysis tree while --rating_root "
              f"points at {rating_root}:")
        print(f"[Warn] per-condition artifacts in {out_root} will be overwritten with mixed-track "
              f"data (use {FULLPOOL_OUT_ROOT} for full-pool runs).")
    elif is_89_tree:
        print(f"[Out] 89-track ratings -> 89-track analysis tree (legacy behaviour): {out_root}")

    shadow_root = shadow_root_for(args.metric_tag, args.shadow_root)
    # The symlinks must be absolute: the shadow tree lives outside this repo and the
    # utils script does not resolve relative paths against this repo's root, so a
    # relative --rating_root would create dangling links and a header-only CSV.

    missing = [c for c in args.conditions if not os.path.exists(rating_path(rating_root, "original", c, args.metric_tag))]
    if missing:
        print(f"[Error] Rating files missing for conditions: {missing}")
        return 1

    env = dict(os.environ, MPLBACKEND="Agg")
    rows = []
    for cond in args.conditions:
        shadow = os.path.join(shadow_root, cond)
        if os.path.exists(shadow):
            shutil.rmtree(shadow)
        for rung_key, rung_dir in RUNG_DIRS.items():
            dst = os.path.join(shadow, rung_dir)
            os.makedirs(dst, exist_ok=True)
            link = os.path.join(dst, metric_file(args.metric_tag))
            if not os.path.exists(link):
                os.symlink(rating_path(rating_root, rung_key, cond, args.metric_tag), link)

        out_dir = os.path.join(out_root, cond)
        cmd = [PY, UTILS_SCRIPT, "--rating_dir", shadow, "--preset", "3-step",
               "--output_dir", out_dir, "--dimension", f"RefBBox {cond}",
               "--exclude_file", ""]
        print(f"[run] {cond}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        summary_path = os.path.join(out_dir, "alignment_sensitivity_summary.csv")
        decomp_path = os.path.join(out_dir, "pairwise_decomposition_summary.csv")
        # NOTE: the shared utils script crashes in generate_publication_plots for a
        # single-metric legend (ZeroDivisionError on ncols) AFTER all CSVs are written.
        # A non-zero rc is therefore acceptable iff both CSVs exist and parse.
        if proc.returncode != 0 and not (os.path.exists(summary_path) and os.path.exists(decomp_path)):
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            print(f"[Error] utils script failed for {cond} (rc={proc.returncode}, CSVs missing)")
            return proc.returncode
        if proc.returncode != 0:
            print(f"[warn] {cond}: utils rc={proc.returncode} (known single-metric plot crash); CSVs validated OK")

        summary = read_one_row(summary_path)
        decomp = read_one_row(decomp_path)
        if not summary or "Pairwise Accuracy %" not in summary:
            # The utils script writes header-only CSVs when the shadow tree holds too few
            # sample keys to form any metric index (e.g. a 3-ASIN smoke). There is nothing
            # to aggregate; report and continue so the remaining conditions are still checked.
            print(f"[Error] utils produced no rows for {cond} (shadow tree has too few samples); "
                  f"cannot aggregate. Use more ASINs (a full sweep has 643/643/644 pairs per rung).")
            return 1
        row = {
            "condition": cond,
            "pairwise_accuracy_pct": float(summary["Pairwise Accuracy %"]),
            "tie_rate_pct": float(summary["Tie Rate %"]),
            "auc_z": float(summary["AUC_z"]),
        }
        for k, v in decomp.items():
            if k != "Metric":
                row[k] = float(v)
        rows.append(row)
        print(f"      -> acc={row['pairwise_accuracy_pct']:.2f}%  tie={row['tie_rate_pct']:.2f}%  AUC_z={row['auc_z']:.4f}")

    fieldnames = list(rows[0].keys())
    out_parent = os.path.dirname(out_csv)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[Aggregated] {len(rows)} conditions -> {out_csv}")
    print(f"[Aggregated] per-condition utils outputs -> {out_root}/<cond>/")

    hdr = f"{'condition':<10} {'PairAcc%':>9} {'Tie%':>7} {'AUC_z':>8}"
    print(hdr)
    for r in rows:
        print(f"{r['condition']:<10} {r['pairwise_accuracy_pct']:>9.2f} {r['tie_rate_pct']:>7.2f} {r['auc_z']:>8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
