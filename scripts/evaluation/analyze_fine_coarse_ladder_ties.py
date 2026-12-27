#!/usr/bin/env python3
"""
analyze_fine_coarse_ladder_ties.py

Reviews the 3-step distortion ladder comparison (original -> 0.625x -> 0.25x)
at the PER-TITLE level, split by the GLM-5.3-Flash granularity labels
(fine vs coarse, from classify_llm_fine_coarse.py), and additionally computes
per-image fine/coarse mean score ratios.

Data sources:
  eval_dir/<ladder>/evaluation_results_ours-Qwen3-VL-8B-Instruct.json
      pair_details[].rubric_scores[].scores.ours  (per-title judge scores)
  labels_dir/<category>/<asin>.json
      [{"title": ..., "granularity": "fine"|"coarse"}, ...]

Analyses:
  T1  title-level pairwise ladder stats per granularity group:
      concordant / tie / discordant rates over (orig,0.625x), (0.625x,0.25x),
      (orig,0.25x); "full tie" = all three scores equal; mean |diff| non-ties.
  T2  per-title score-value distribution per granularity per ladder
      (how often each group sits at 1.0 / 0.75 / ... -- explains ties).
  T3  per-image fine/coarse mean ratio: mean(fine scores) / mean(coarse scores)
      per sample_key, per ladder and pooled over ladders; distribution summary.

Outputs (into --out-dir): summary markdown + CSVs (title_ladder_pairs.csv,
per_image_ratio.csv).

Usage:
  .venv-llm-errors/bin/python3 scripts/evaluation/analyze_fine_coarse_ladder_ties.py
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EVAL_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein"
DEFAULT_LABELS_DIR = REPO_ROOT / "outputs" / "fine-coarse-llm-classification" / "2026-11-09" / "run1" / "labeled_rubrics"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "fine-coarse-ladder-analysis" / "2026-11-09" / "run1"

DEFAULT_LADDERS = {
    "original": "original",
    "0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}
METRIC_FILE = "evaluation_results_ours-Qwen3-VL-8B-Instruct.json"
PAIR_TYPES = [(0, 1), (1, 2), (0, 2)]


def pair_name(ladder_names, i, j):
    return f"{ladder_names[i]}->{ladder_names[j]}"


def load_labels(labels_dir: Path):
    """(category, asin) -> {title: granularity}"""
    labels = {}
    for f in labels_dir.glob("raw_meta_*/*.json"):
        cat, asin = f.parent.name, f.stem
        labels[(cat, asin)] = {e["title"]: e["granularity"] for e in json.load(open(f))}
    return labels


def load_ladders(eval_dir: Path, ladders):
    """ladder_name -> {sample_key: [(title, score), ...] in rubric order};
    also returns {sample_key: (category, asin)} taken from the eval records."""
    data = {}
    key_meta = {}
    for name, sub in ladders.items():
        path = eval_dir / sub / METRIC_FILE
        d = json.load(open(path))
        per_key = {}
        for pair in d["pair_details"]:
            rows = [(r["rubric_title"], r["scores"].get("ours")) for r in pair["rubric_scores"]]
            per_key[pair["sample_key"]] = rows
            key_meta[pair["sample_key"]] = (pair.get("category"), pair.get("asin"))
        data[name] = per_key
    return data, key_meta


def summarize_pairs(seqs, ladder_names, group):
    """seqs: list of score lists (len 3). Returns stats dict over within-title ladder pairs."""
    P = {pt: 0 for pt in PAIR_TYPES}
    Q = {pt: 0 for pt in PAIR_TYPES}
    T = {pt: 0 for pt in PAIR_TYPES}
    diffs = []
    full_ties = 0
    for s in seqs:
        if len(set(s)) == 1:
            full_ties += 1
        for i, j in PAIR_TYPES:
            if s[i] > s[j]:
                P[(i, j)] += 1
            elif s[i] < s[j]:
                Q[(i, j)] += 1
                diffs.append(abs(s[j] - s[i]))
            else:
                T[(i, j)] += 1
    n_pairs = sum(P.values()) + sum(Q.values()) + sum(T.values())
    row = {
        "group": group,
        "titles": len(seqs),
        "pairs": n_pairs,
        "pairwise_acc_%": 100.0 * sum(P.values()) / n_pairs if n_pairs else np.nan,
        "tie_%": 100.0 * sum(T.values()) / n_pairs if n_pairs else np.nan,
        "discordant_%": 100.0 * sum(Q.values()) / n_pairs if n_pairs else np.nan,
        "full_tie_%": 100.0 * full_ties / len(seqs) if seqs else np.nan,
        "mean_absdiff_nontie": float(np.mean(diffs)) if diffs else 0.0,
    }
    for i, j in PAIR_TYPES:
        tot = P[(i, j)] + Q[(i, j)] + T[(i, j)]
        row[f"acc[{pair_name(ladder_names, i, j)}]_%"] = 100.0 * P[(i, j)] / tot if tot else np.nan
        row[f"tie[{pair_name(ladder_names, i, j)}]_%"] = 100.0 * T[(i, j)] / tot if tot else np.nan
        row[f"disc[{pair_name(ladder_names, i, j)}]_%"] = 100.0 * Q[(i, j)] / tot if tot else np.nan
    return row


def df_to_md(df: pd.DataFrame) -> str:
    """Minimal markdown table writer (avoids the tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---:" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ladders", nargs=3, default=list(DEFAULT_LADDERS.keys()),
                    help="Three ladder names in WEAK -> STRONG order")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ladder_subs = {name: DEFAULT_LADDERS[name] for name in args.ladders}
    ladder_names = list(ladder_subs.keys())

    labels = load_labels(args.labels_dir)
    data, key_meta = load_ladders(args.eval_dir, ladder_subs)

    # ---- build per-(sample_key, title-occurrence) 3-point sequences ----
    seqs_by_group = collections.defaultdict(list)  # gran -> [ (sample_key, title, [s0,s1,s2]) ]
    unmatched = 0
    seen = 0
    common_keys = set(data[ladder_names[0]])
    for name in ladder_names[1:]:
        common_keys &= set(data[name])
    for key in sorted(common_keys):
        # rows per ladder: title -> [scores in occurrence order]
        per_ladder = []
        for name in ladder_names:
            bucket = collections.defaultdict(list)
            for title, score in data[name][key]:
                bucket[title].append(score)
            per_ladder.append(bucket)
        cat, asin = key_meta[key]
        label_map = labels.get((cat, asin), {})
        titles = set(per_ladder[0])
        for b in per_ladder[1:]:
            titles &= set(b)
        for title in sorted(titles):
            occ = min(len(per_ladder[0][title]), min(len(b[title]) for b in per_ladder[1:]))
            gran = label_map.get(title)
            if gran is None:
                unmatched += len(per_ladder[0][title])
                continue
            for k in range(occ):
                s = [round(b[title][k], 4) for b in per_ladder]
                seqs_by_group[gran].append((key, title, s))
                seen += 1

    print(f"common pairs: {len(common_keys)}  title sequences: {seen}  unmatched-to-label items: {unmatched}")

    # ---- T1: pairwise ladder stats per granularity ----
    rows = []
    for gran in ["coarse", "fine"]:
        seqs = [s for _, _, s in seqs_by_group.get(gran, [])]
        rows.append(summarize_pairs(seqs, ladder_names, gran))
    all_seqs = [s for g in seqs_by_group.values() for _, _, s in g]
    rows.append(summarize_pairs(all_seqs, ladder_names, "all"))
    t1 = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("\n=== T1: title-level ladder pairwise stats by granularity ===")
    print(t1.round(2).to_string(index=False))

    # per-pair-type detail
    detail_rows = []
    for gran in ["coarse", "fine"]:
        seqs = [s for _, _, s in seqs_by_group.get(gran, [])]
        for i, j in PAIR_TYPES:
            P = Q = T = 0
            for s in seqs:
                if s[i] > s[j]: P += 1
                elif s[i] < s[j]: Q += 1
                else: T += 1
            tot = P + Q + T
            detail_rows.append({
                "group": gran,
                "pair": pair_name(ladder_names, i, j),
                "pairs": tot,
                "acc_%": 100.0 * P / tot if tot else np.nan,
                "tie_%": 100.0 * T / tot if tot else np.nan,
                "disc_%": 100.0 * Q / tot if tot else np.nan,
            })
    t1_detail = pd.DataFrame(detail_rows)
    print("\n=== T1b: per pair type ===")
    print(t1_detail.round(2).to_string(index=False))

    # ---- T2: score-value distribution per granularity per ladder ----
    t2_rows = []
    for gran in ["coarse", "fine"]:
        for li, name in enumerate(ladder_names):
            vals = [s[li] for _, _, s in seqs_by_group.get(gran, [])]
            c = collections.Counter(vals)
            n = len(vals)
            row = {"group": gran, "ladder": name, "n": n}
            for v in [1.0, 0.75, 0.5, 0.25, 0.0]:
                row[f"score={v}_%"] = 100.0 * c.get(v, 0) / n if n else np.nan
            t2_rows.append(row)
    t2 = pd.DataFrame(t2_rows)
    print("\n=== T2: score-value distribution (%) ===")
    print(t2.round(1).to_string(index=False))

    # ---- T3: per-image fine/coarse mean ratio ----
    # per (key, gran, ladder_idx) score lists, single pass
    per_kgl = collections.defaultdict(lambda: collections.defaultdict(list))  # key -> gran -> [per-ladder lists]
    for gran, items in seqs_by_group.items():
        for key, title, s in items:
            for li in range(len(ladder_names)):
                per_kgl[key][gran].append(s[li])  # flat pooled
    # rebuild per-ladder lists properly
    per_kgl_ladder = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    # key -> gran -> ladder_idx -> [scores]
    for gran, items in seqs_by_group.items():
        for key, title, s in items:
            for li in range(len(ladder_names)):
                per_kgl_ladder[key][gran][li].append(s[li])

    per_image_rows = []
    for key in sorted(per_kgl_ladder):
        row = {"sample_key": key}
        for li, name in enumerate(ladder_names):
            fine = per_kgl_ladder[key].get("fine", {}).get(li, [])
            coarse = per_kgl_ladder[key].get("coarse", {}).get(li, [])
            fm = float(np.mean(fine)) if fine else np.nan
            cm = float(np.mean(coarse)) if coarse else np.nan
            row[f"fine_mean[{name}]"] = fm
            row[f"coarse_mean[{name}]"] = cm
            row[f"ratio[{name}]"] = fm / cm if cm else np.nan
        fine_all = per_kgl[key].get("fine", [])
        coarse_all = per_kgl[key].get("coarse", [])
        fm = float(np.mean(fine_all)) if fine_all else np.nan
        cm = float(np.mean(coarse_all)) if coarse_all else np.nan
        row["fine_mean[pooled]"] = fm
        row["coarse_mean[pooled]"] = cm
        row["ratio[pooled]"] = fm / cm if cm else np.nan
        per_image_rows.append(row)
    t3 = pd.DataFrame(per_image_rows)
    t3.to_csv(out_dir / "per_image_ratio.csv", index=False)

    ratio_cols = [f"ratio[{n}]" for n in ladder_names] + ["ratio[pooled]"]
    summary_rows = []
    for col in ratio_cols:
        v = t3[col].replace([np.inf, -np.inf], np.nan).dropna()
        summary_rows.append({
            "ratio": col,
            "images": len(v),
            "mean": v.mean(),
            "median": v.median(),
            "p25": v.quantile(0.25),
            "p75": v.quantile(0.75),
            "%ratio>1": 100.0 * (v > 1).mean(),
            "%ratio<1": 100.0 * (v < 1).mean(),
        })
    t3s = pd.DataFrame(summary_rows)
    print("\n=== T3: per-image fine/coarse mean-score ratio ===")
    print(t3s.round(3).to_string(index=False))

    # ---- save ----
    t1.round(3).to_csv(out_dir / "title_ladder_pairs.csv", index=False)
    t1_detail.round(3).to_csv(out_dir / "title_ladder_pairs_by_type.csv", index=False)
    t2.round(2).to_csv(out_dir / "score_distribution_by_granularity.csv", index=False)
    t3s.round(3).to_csv(out_dir / "ratio_summary.csv", index=False)
    with open(out_dir / "summary_fine_coarse_ladder.md", "w") as f:
        f.write("# Fine vs Coarse per-title ladder analysis (3-step)\n\n")
        f.write(f"Ladders (weak->strong): {ladder_names}\n\n")
        f.write("## T1 title-level pairwise stats\n\n" + df_to_md(t1.round(2)) + "\n\n")
        f.write("## T1b per pair type\n\n" + df_to_md(t1_detail.round(2)) + "\n\n")
        f.write("## T2 score-value distribution (%)\n\n" + df_to_md(t2.round(1)) + "\n\n")
        f.write("## T3 per-image fine/coarse mean ratio\n\n" + df_to_md(t3s.round(3)) + "\n")
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()
