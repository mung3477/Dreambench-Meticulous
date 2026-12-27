#!/usr/bin/env python3
"""
analyze_human_metric_correlation.py

Joins every *_results.json in outputs/dreambench_plus_human/bbox_crop_eval/ with the
human CP ratings from dreambench_plus data_human_rating/merged_data/group{1,2}/
ip_adapter_plus_vit_h_sdxl-cp.json on sample_key, and computes Pearson + Spearman
correlation of each metric vs the human rating.

Human rating handling: BOTH groups are analyzed and reported (per-group table plus
a mean-of-groups table), since the two rater groups are independent samples; the
mean-of-groups row is the headline comparison.

Matched subset: in addition to the full-coverage tables (each metric at its own
coverage), every metric is also evaluated on the INTERSECTION of all metrics'
sample keys — i.e. the pairs where every metric (including the face-detection-based
ArcFace / DINOv3-facecrop passes) produced a score — so that all metrics are
compared on exactly the same pairs.

Metrics: ours-Qwen3-VL-8B-Instruct, arcface_fullface, lvface_fullface, dinov3_facecrop,
dinov3_fullimage.

Outputs:
  stdout markdown table
  outputs/dreambench_plus_human/bbox_crop_eval/correlation_vs_human_cp.md
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EVAL_DIR = REPO_ROOT / "outputs" / "dreambench_plus_human" / "bbox_crop_eval"
DEFAULT_RATING_DIR = Path("/workspace/woosung/dreambench_plus/dreambench_plus/data_human_rating/merged_data")
DEFAULT_OUT_MD = DEFAULT_EVAL_DIR / "correlation_vs_human_cp.md"

METRIC_FILES = {
    "ours-Qwen3-VL-8B-Instruct": "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json",
    "arcface_fullface": "arcface_fullface_results.json",
    "lvface_fullface": "lvface_fullface_results.json",
    "dinov3_facecrop": "dinov3_facecrop_results.json",
    "dinov3_fullimage": "dinov3_fullimage_results.json",
}

RATING_FILE = "ip_adapter_plus_vit_h_sdxl-cp.json"


# ----------------------------------------------------------------------------
# numpy implementations of Pearson / Spearman (scipy not available in .venv-vllm)
# ----------------------------------------------------------------------------

def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    if denom == 0.0:
        return float("nan")
    return float((xm * ym).sum() / denom)


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks for ties (like scipy.stats.rankdata)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def p_value_from_r(r: float, n: int) -> float:
    """Two-sided p-value for correlation via t-distribution survival function."""
    if not math.isfinite(r) or n < 3:
        return float("nan")
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    # Student t survival function using incomplete beta
    try:
        from math import lgamma
        x = n - 2
        p = _betainc(x / 2.0, 0.5, x / (x + t * t))
        return float(min(1.0, max(0.0, p)))
    except Exception:
        return float("nan")


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a,b) via continued fraction (Numerical Recipes)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b + lbeta) / a
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)

    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            numerator = 1.0
        elif i % 2 == 0:
            numerator = (m * (b - m) * x) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        else:
            numerator = -((a + m) * (a + b + m) * x) / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        cd = c * d
        f *= cd
        if abs(1.0 - cd) < 1e-10:
            break
    return front * (f - 1.0)


def fmt(v: float, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{v:.{digits}f}"


def fmt_p(p: float) -> str:
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "n/a"
    if p == 0.0:
        return "<1e-16"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def load_ratings(rating_dir: Path) -> Dict[str, Dict[str, int]]:
    ratings = {}
    for group in ("group1", "group2"):
        path = rating_dir / group / RATING_FILE
        if not path.exists():
            raise FileNotFoundError(f"Rating file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ratings[group] = {k: float(v) for k, v in data.items() if "human" in k}
        print(f"[Ratings] {group}: {len(ratings[group])} human sample keys")
    return ratings


def evaluate_metric(metric: str, scores: Dict[str, float], human: Dict[str, float]) -> Optional[Dict[str, float]]:
    keys = sorted(set(scores.keys()) & set(human.keys()))
    if len(keys) < 3:
        return None
    m = np.array([scores[k] for k in keys], dtype=np.float64)
    h = np.array([human[k] for k in keys], dtype=np.float64)
    r = pearson(m, h)
    s = spearman(m, h)
    return {
        "n": len(keys),
        "pearson": r,
        "spearman": s,
        "p_pearson": p_value_from_r(r, len(keys)),
        "p_spearman": p_value_from_r(s, len(keys)),
        "metric_mean": float(m.mean()),
        "human_mean": float(h.mean()),
    }


def build_table(title: str, rows: List[Tuple[str, Dict[str, float]]]) -> str:
    lines = [f"### {title}", "",
             "| Metric | n | Pearson r | p | Spearman ρ | p |",
             "|---|---:|---:|---:|---:|---:|"]
    for metric, st in rows:
        lines.append(
            f"| {metric} | {st['n']} | {fmt(st['pearson'])} | {fmt_p(st['p_pearson'])} "
            f"| {fmt(st['spearman'])} | {fmt_p(st['p_spearman'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Correlate bbox-crop metrics with human CP ratings")
    parser.add_argument("--eval_dir", type=str, default=str(DEFAULT_EVAL_DIR))
    parser.add_argument("--rating_dir", type=str, default=str(DEFAULT_RATING_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUT_MD))
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    ratings = load_ratings(Path(args.rating_dir))

    # Mean of the two groups per key (headline comparison)
    human_mean: Dict[str, float] = {}
    for k in set(ratings["group1"]) | set(ratings["group2"]):
        vals = [ratings[g][k] for g in ("group1", "group2") if k in ratings[g]]
        human_mean[k] = float(np.mean(vals))
    print(f"[Ratings] mean-of-groups: {len(human_mean)} keys")

    # discover metric result files
    discovered = {}
    for metric, fname in METRIC_FILES.items():
        path = eval_dir / fname
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            scores = {k: float(v) for k, v in data.items()
                      if not k.startswith("_") and isinstance(v, (int, float))}
            discovered[metric] = scores
            print(f"[Metric] {metric}: {len(scores)} scores from {path.name}")
        else:
            print(f"[Metric Warning] {metric}: {path.name} not found")

    # any other *_results.json found (report but not headline)
    extra = {}
    for path in sorted(eval_dir.glob("*_results.json")):
        if path.name not in METRIC_FILES.values():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                scores = {k: float(v) for k, v in data.items()
                          if not k.startswith("_") and isinstance(v, (int, float))}
                if scores:
                    extra[path.stem.replace("_results", "")] = scores
            except Exception as e:
                print(f"[Warning] Failed to parse {path.name}: {e}")

    if not discovered:
        raise RuntimeError("No metric result files found in " + str(eval_dir))

    # Matched subset: sample keys where EVERY metric produced a score, so all metrics
    # are compared on exactly the same pairs (apple-to-apples). In practice this is the
    # set of pairs where insightface detected a face in BOTH the reference and the
    # generated image; pairs with a detection failure are excluded here but remain in
    # the full-coverage tables above/below.
    matched_keys = sorted(set.intersection(*[set(s.keys()) for s in discovered.values()]))
    discovered_matched = {
        m: {k: scores[k] for k in matched_keys if k in scores}
        for m, scores in discovered.items()
    }
    print(f"[Matched] {len(matched_keys)} keys where all {len(discovered)} metrics have scores")

    sections = []
    sections.append("# dreambench_plus human slice — metric vs human CP correlation\n")
    sections.append(f"Model: `ip_adapter_plus_vit_huge_sdxl_scale0_6_gs7_5_step100_seed42_torch_float16`  ")
    sections.append(f"Category: `live_subject/human` (20 subjects x 9 prompts = 180 samples)  ")
    sections.append(f"Human ratings: `ip_adapter_plus_vit_h_sdxl-cp.json` from merged_data/group1 + group2\n")

    rows_mean = []
    for metric, scores in discovered.items():
        st = evaluate_metric(metric, scores, human_mean)
        if st:
            rows_mean.append((metric, st))
        else:
            print(f"[Warning] {metric}: insufficient overlap for correlation")

    if rows_mean:
        rows_mean.sort(key=lambda kv: kv[1]["spearman"], reverse=True)
        sections.append(build_table("Headline: metric vs mean human CP (average of group1 + group2)",
                                    rows_mean))
        sections.append("")
        best = rows_mean[0]
        sections.append(
            f"**Best tracker of human CP (by Spearman ρ): `{best[0]}`** "
            f"(Pearson r = {fmt(best[1]['pearson'])}, Spearman ρ = {fmt(best[1]['spearman'])}, "
            f"n = {best[1]['n']})\n"
        )

    # Matched-subset headline: every metric restricted to the same sample set
    rows_matched = []
    for metric, scores in discovered_matched.items():
        st = evaluate_metric(metric, scores, human_mean)
        if st:
            rows_matched.append((metric, st))
        else:
            print(f"[Warning] {metric}: insufficient overlap on matched subset")
    if rows_matched:
        rows_matched.sort(key=lambda kv: kv[1]["spearman"], reverse=True)
        sections.append(build_table(
            f"Matched subset: metric vs mean human CP (same {len(matched_keys)} pairs for every metric)",
            rows_matched))
        sections.append("")
        best_m = rows_matched[0]
        sections.append(
            f"**Best tracker on the matched subset (by Spearman ρ): `{best_m[0]}`** "
            f"(Pearson r = {fmt(best_m[1]['pearson'])}, Spearman ρ = {fmt(best_m[1]['spearman'])}, "
            f"n = {best_m[1]['n']})\n"
        )

    for group in ("group1", "group2"):
        rows_g = []
        for metric, scores in discovered.items():
            st = evaluate_metric(metric, scores, ratings[group])
            if st:
                rows_g.append((metric, st))
        if rows_g:
            rows_g.sort(key=lambda kv: kv[1]["spearman"], reverse=True)
            sections.append(build_table(f"Per rater group: metric vs {group} human CP", rows_g))
            sections.append("")

        # Matched-subset per-group tables (same restricted sample set as the headline)
        rows_gm = []
        for metric, scores in discovered_matched.items():
            st = evaluate_metric(metric, scores, ratings[group])
            if st:
                rows_gm.append((metric, st))
        if rows_gm:
            rows_gm.sort(key=lambda kv: kv[1]["spearman"], reverse=True)
            sections.append(build_table(f"Matched subset: metric vs {group} human CP", rows_gm))
            sections.append("")

    if extra:
        rows_x = []
        for metric, scores in extra.items():
            st = evaluate_metric(metric, scores, human_mean)
            if st:
                rows_x.append((metric, st))
        if rows_x:
            rows_x.sort(key=lambda kv: kv[1]["spearman"], reverse=True)
            sections.append(build_table("Additional result files found (not part of the target metrics)", rows_x))
            sections.append("")

    # Coverage / overlap details
    sections.append("## Coverage\n")
    sections.append("| Metric | n scored | n matched with human CP | n in matched subset | mean score | mean human CP |")
    sections.append("|---|---:|---:|---:|---:|---:|")
    for metric, scores in discovered.items():
        keys = sorted(set(scores) & set(human_mean))
        mvals = [scores[k] for k in keys]
        hvals = [human_mean[k] for k in keys]
        sections.append(
            f"| {metric} | {len(scores)} | {len(keys)} | {len(discovered_matched.get(metric, {}))} "
            f"| {fmt(np.mean(mvals)) if mvals else 'n/a'} "
            f"| {fmt(np.mean(hvals)) if hvals else 'n/a'} |"
        )
    sections.append("")
    excluded = sorted(set(human_mean) - set(matched_keys))
    excl_subjects = sorted({k.rsplit("-", 1)[0] for k in excluded})
    sections.append(f"Matched-subset exclusions: {len(excluded)} of {len(human_mean)} human-rated pairs "
                    f"have no score from at least one metric (face not detected by the insightface "
                    f"detector used by the arcface / lvface / dinov3_facecrop passes in the "
                    f"reference or the generated image). Excluded subjects:\n")
    for s in excl_subjects:
        c = sum(1 for k in excluded if k.rsplit("-", 1)[0] == s)
        sections.append(f"- `{s}` ({c} pairs)")
    sections.append("")
    sections.append("Notes:\n"
                   "- Human rating handling: both group1 and group2 are analyzed and reported separately; "
                     "the headline table uses the per-key average of the two groups.\n"
                   "- Matched-subset tables restrict every metric to the pairs where ALL metrics produced "
                     "a score, so the metrics are compared on exactly the same samples; the full-coverage "
                     "tables keep each metric at its own coverage (ours / dinov3_fullimage n=180, "
                     "arcface / lvface / dinov3_facecrop n=108).\n"
                   "- Correlations implemented with numpy (scipy is unavailable in `.venv-vllm`); "
                     "p-values use the exact two-sided Student-t survival function via the regularized incomplete beta.\n"
                   "- Metrics whose result file is absent or has < 3 matched samples are omitted.\n")

    md = "\n".join(sections)
    print("\n" + md)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\n[Write] {out_path}")


if __name__ == "__main__":
    main()
