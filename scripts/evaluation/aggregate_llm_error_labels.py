#!/usr/bin/env python3
"""
aggregate_llm_error_labels.py

Joins the LLM error-type labels (classify_llm_error_tasks.py output) back onto
all rubric items of the flux-klein / amzn_distorted evaluation and produces the
tables answering the reviewer question:

  "What are the main error types and their frequencies in the evaluation data?
   Could the authors report performance separately for (1) textual errors,
   (2) local color or pattern errors, (3) component omissions, and
   (4) geometric deformation?"

Tables produced (markdown, stdout + --out-md):
  T1  failure-mode frequencies over imperfect items (score<1), per ladder,
      plus per score-band (0.0 / 0.25 / 0.5 / 0.75)
  T2  attribute-type performance per ladder (titles pass mapped onto ALL items):
      n, mean score, fail rate (score<=0.25)
  T3  keyword-vs-LLM agreement per ladder (confusion matrix, validity check)
  T4  0.75-band "no-verbalized-defect" bucket (label distribution)

Usage:
  python3 scripts/evaluation/aggregate_llm_error_labels.py [--run-dir DIR]
"""

import argparse
import collections
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = REPO_ROOT / "outputs" / "error-type-llm-classification" / "2026-11-09" / "run1"

EVAL_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein"
METRIC_FILE = "evaluation_results_ours-Qwen3-VL-8B-Instruct.json"
LADDERS = {
    "original": "original",
    "0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}
LABELS = ["textual", "color_pattern", "omission", "geometric", "other"]
# omission is split into explicit (missing_in_sdg: bbox not detected) and
# soft (evidence-based) everywhere below
LABELS6 = ["textual", "color_pattern", "omission_explicit", "omission_soft", "geometric", "other"]

# ---- keyword classifier (word-boundary version used in the manual analysis) ----
P_OMIT = r'(\bbounding box missing\b|was not detected|completely missing|entirely missing|completely absent|no recognizable|not visible|not present|not shown|lacks any|no visible|missing from the generated|missing entirely|attribute is entirely missing|attribute is completely missing)'
P_TEXT = r'(\btext\b|\bletters?\b|\bspell\w*|illegible|garbled|gibberish|misrender\w*|unreadable|\bwords?\b|\bcharacters?\b|brand name|\bfont\b|\blegible\b|\breadable\b|spelling|instead of|different text|does not match the reference|misprinted)'
P_COLOR = r'(\bcolor\w*|\bcolour|\bhue\b|saturation|\btint\b|\bshade\b|\bpattern\b|\bstripes?\b|\btexture\w*|embroid|engrav\w*|gradient|motif|gloss\w*|matte|shiny|\bmaterial\b|reflect\w*|faded|dull|bleached|less saturated|more muted|different color|not golden|black, whereas)'
P_GEO = r'(\bshape\b|\bgeometry\b|\bgeometric\b|deform\w*|distort\w*|\bwarp\w*|\bbend\b|stretch\w*|misalign\w*|asymmetr\w*|proportion|outline|contour|silhouett\w*|elongat\w*|squash\w*|skew\w*|rotat\w*|\bplacement\b|\bposition\b|\bstructur\w*|blurr?\w*|pixelat\w*|indistinct|less defined|simplified|partially obscured|\bsymbol\b|\bicon\b)'


def keyword_label(title: str, evidence: str, missing: bool) -> str:
    blob = (title + " " + evidence).lower()
    if missing or re.search(P_OMIT, blob):
        return "omission"
    if re.search(P_TEXT, blob):
        return "textual"
    if re.search(P_COLOR, blob):
        return "color_pattern"
    if re.search(P_GEO, blob):
        return "geometric"
    return "other"


def load_results(path: Path):
    """Return {id: label}, preferring successful rows over error rows."""
    best = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            lab = row.get("label")
            if row["id"] not in best or (best[row["id"]] == "error" and lab != "error"):
                best[row["id"]] = lab
    return best


def split_omission(label: str, missing: bool) -> str:
    if label == "omission":
        return "omission_explicit" if missing else "omission_soft"
    return label


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()
    out_md = args.out_md or (args.run_dir / "summary_error_types.md")

    fail_labels = load_results(args.run_dir / "results_failures.jsonl")
    title_labels = load_results(args.run_dir / "results_titles.jsonl")
    index = collections.defaultdict(list)
    with open(args.run_dir / "index_failures.jsonl") as f:
        for line in f:
            row = json.loads(line)
            index[row["id"]].append(row)

    # ---- scan the evaluation JSONs for all items (incl. score==1.0) ----
    items = []  # dicts: ladder, sample_key, category, score, status, missing, title, evidence
    for ladder_name, sub in LADDERS.items():
        data = json.load(open(EVAL_DIR / sub / METRIC_FILE))
        for pair in data["pair_details"]:
            for r in pair["rubric_scores"]:
                items.append({
                    "ladder": ladder_name,
                    "sample_key": pair["sample_key"],
                    "category": pair.get("category"),
                    "score": r["scores"].get("ours"),
                    "status": r["status"],
                    "missing": r["missing_in_sdg"],
                    "title": r["rubric_title"],
                    "evidence": r["visual_evidence"],
                })
    print(f"scanned {len(items)} items across {len(LADDERS)} ladders")

    import hashlib

    def combo_id(title: str, evidence: str) -> str:
        return hashlib.sha1((title + "\x00" + evidence).encode("utf-8")).hexdigest()[:16]

    def title_id(title: str) -> str:
        return hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]

    unresolved = collections.Counter()
    for it in items:
        if it["score"] is not None and it["score"] < 1.0:
            lab = fail_labels.get(combo_id(it["title"], it["evidence"]))
            it["fail_label"] = lab
            it["fail_label_split"] = split_omission(lab, it["missing"]) if lab else None
            if lab is None:
                unresolved[it["ladder"]] += 1
        it["attr_label"] = title_labels.get(title_id(it["title"]))

    out = []
    out.append("# Error-type analysis — flux-klein / amzn_distorted (ours-Qwen3-VL-8B-Instruct)\n")
    out.append(f"LLM judge for labels: GLM-5.3-Flash, single primary label, batch 25.\n")

    # ---------------- T0 Evaluation categorization (ALL items) ----------------
    # score >= 0.75 items are labeled by the evaluation-oriented prompt
    # (results_eval.jsonl); score <= 0.5 items keep their failure-mode labels.
    eval_labels = load_results(args.run_dir / "results_eval.jsonl")
    out.append("\n## T0. Evaluation categorization — every item by what its evidence is about\n")
    out.append("(score 1.0/0.75 items: evaluation-prompt labels; score <= 0.5: failure-prompt labels; "
               "omission split by missing_in_sdg)\n")
    bands = [1.0, 0.75, 0.5, 0.25, 0.0]
    out.append("| ladder | score band | n | " + " | ".join(LABELS6) + " |")
    out.append("|---|---|---|" + "---|" * len(LABELS6))
    for ladder in LADDERS:
        for band in bands:
            sub = []
            for it in items:
                if it["ladder"] != ladder or it["score"] != band:
                    continue
                if band >= 0.75:
                    lab = eval_labels.get(combo_id(it["title"], it["evidence"]))
                    lab = split_omission(lab, it["missing"]) if lab else None
                else:
                    lab = it.get("fail_label_split")
                if lab:
                    sub.append(lab)
            if not sub:
                continue
            cnt = collections.Counter(sub)
            n = len(sub)
            cells = " | ".join(f"{cnt.get(l,0)} ({fmt_pct(cnt.get(l,0)/n)})" for l in LABELS6)
            out.append(f"| {ladder} | {band} | {n} | {cells} |")
    # pooled total across all ladders and bands
    tot = collections.Counter()
    for it in items:
        if it["score"] is not None and it["score"] >= 0.75:
            lab = eval_labels.get(combo_id(it["title"], it["evidence"]))
            lab = split_omission(lab, it["missing"]) if lab else None
        else:
            lab = it.get("fail_label_split")
        if lab:
            tot[lab] += 1
    n_tot = sum(tot.values())
    cells = " | ".join(f"{tot.get(l,0)} ({fmt_pct(tot.get(l,0)/n_tot)})" for l in LABELS6)
    out.append(f"| **total** | — | **{n_tot}** | {cells} |")
    # overall per ladder over all 9104 items
    out.append("\n### overall (all 9,104 items per ladder)\n")
    out.append("| ladder | n | " + " | ".join(LABELS6) + " |")
    out.append("|---|---|" + "---|" * len(LABELS6))
    for ladder in LADDERS:
        sub = []
        for it in items:
            if it["ladder"] != ladder:
                continue
            if it["score"] is not None and it["score"] >= 0.75:
                lab = eval_labels.get(combo_id(it["title"], it["evidence"]))
                lab = split_omission(lab, it["missing"]) if lab else None
            else:
                lab = it.get("fail_label_split")
            if lab:
                sub.append(lab)
        cnt = collections.Counter(sub)
        n = len(sub)
        cells = " | ".join(f"{cnt.get(l,0)} ({fmt_pct(cnt.get(l,0)/n)})" for l in LABELS6)
        out.append(f"| {ladder} | {n} | {cells} |")

    # ---------------- T1 failure-mode frequencies ----------------
    out.append("\n## T1. Failure-mode frequencies over imperfect items (score < 1)\n")
    out.append("(omission split: explicit = bbox not detected / missing_in_sdg; soft = evidence-based)\n")
    for ladder in LADDERS:
        sub = [it for it in items if it["ladder"] == ladder and it.get("fail_label_split")]
        if not sub:
            continue
        cnt = collections.Counter(it["fail_label_split"] for it in sub)
        n = len(sub)
        row = " | ".join(f"{lab}: {cnt.get(lab,0)} ({fmt_pct(cnt.get(lab,0)/n)})" for lab in LABELS6)
        out.append(f"- **{ladder}** (n={n} imperfect): {row}")
    out.append("\n### by score band\n")
    out.append("| ladder | band | n | " + " | ".join(LABELS6) + " |")
    out.append("|---|---|---|" + "---|" * len(LABELS6))
    for ladder in LADDERS:
        for band in [0.0, 0.25, 0.5, 0.75]:
            sub = [it for it in items if it["ladder"] == ladder
                   and it["score"] is not None and it["score"] == band and it.get("fail_label_split")]
            if not sub:
                continue
            cnt = collections.Counter(it["fail_label_split"] for it in sub)
            n = len(sub)
            cells = " | ".join(f"{cnt.get(l,0)} ({fmt_pct(cnt.get(l,0)/n)})" for l in LABELS6)
            out.append(f"| {ladder} | {band} | {n} | {cells} |")

    # T1b: genuine failures only (score <= 0.5) — the reviewer-facing headline
    out.append("\n### genuine failures only (score <= 0.5)\n")
    out.append("| ladder | n | " + " | ".join(LABELS6) + " |")
    out.append("|---|---|" + "---|" * len(LABELS6))
    for ladder in LADDERS:
        sub = [it for it in items if it["ladder"] == ladder
               and it["score"] is not None and it["score"] <= 0.5 and it.get("fail_label_split")]
        if not sub:
            continue
        cnt = collections.Counter(it["fail_label_split"] for it in sub)
        n = len(sub)
        cells = " | ".join(f"{cnt.get(l,0)} ({fmt_pct(cnt.get(l,0)/n)})" for l in LABELS6)
        out.append(f"| {ladder} | {n} | {cells} |")

    # ---------------- T2 attribute-type performance ----------------
    out.append("\n## T2. Performance per attribute type (titles pass, ALL items incl. score=1.0)\n")
    out.append("| ladder | attr type | n | mean score | fail% (<=0.25) |")
    out.append("|---|---|---|---|---|")
    for ladder in LADDERS:
        sub = [it for it in items if it["ladder"] == ladder]
        for lab in LABELS + ["unlabeled"]:
            g = [it for it in sub if (it["attr_label"] or "unlabeled") == lab]
            if not g:
                continue
            mean = sum(it["score"] for it in g if it["score"] is not None) / len(g)
            fr = sum(1 for it in g if it["score"] is not None and it["score"] <= 0.25) / len(g)
            out.append(f"| {ladder} | {lab} | {len(g)} | {mean:.3f} | {fmt_pct(fr)} |")

    # ---------------- T3 keyword-vs-LLM agreement ----------------
    out.append("\n## T3. Keyword vs LLM agreement over imperfect items (validity check)\n")
    out.append("(omission split applied to both methods via the missing_in_sdg flag)\n")
    for ladder, max_score in [("all score<1", 1.0), ("genuine failures (score<=0.5)", 0.5)]:
        for ladder_name in LADDERS:
            sub = [it for it in items if it["ladder"] == ladder_name and it.get("fail_label_split")
                   and it["score"] is not None and it["score"] < max_score]
            if not sub:
                continue
            agree = 0
            conf = collections.Counter()
            for it in sub:
                kw = split_omission(keyword_label(it["title"], it["evidence"], it["missing"]), it["missing"])
                llm = it["fail_label_split"]
                conf[(kw, llm)] += 1
                agree += (kw == llm)
            n = len(sub)
            out.append(f"\n**{ladder} / {ladder_name}**: agreement {agree}/{n} = {fmt_pct(agree/n)}\n")
            if max_score == 1.0:
                continue  # full confusion matrix only for the main table
            out.append("| keyword \\ LLM | " + " | ".join(LABELS6) + " |")
            out.append("|---|" + "---|" * len(LABELS6))
            for kw in LABELS6:
                rowtot = sum(conf.get((kw, l), 0) for l in LABELS6)
                cells = " | ".join(str(conf.get((kw, l), 0)) for l in LABELS6)
                out.append(f"| {kw} ({rowtot}) | {cells} |")

    # ---------------- T4 0.75 band ----------------
    out.append("\n## T4. The 0.75 band ('Good') — most items show no verbalized defect\n")
    for ladder in LADDERS:
        sub = [it for it in items if it["ladder"] == ladder and it["score"] == 0.75 and it.get("fail_label_split")]
        if not sub:
            continue
        cnt = collections.Counter(it["fail_label_split"] for it in sub)
        n = len(sub)
        row = ", ".join(f"{lab} {fmt_pct(cnt.get(lab,0)/n)}" for lab in LABELS6 if cnt.get(lab))
        out.append(f"- **{ladder}** (n={n}): {row}")

    if unresolved:
        out.append("\n## Unresolved (error) rows\n")
        for ladder, c in unresolved.items():
            out.append(f"- {ladder}: {c}")

    report = "\n".join(out) + "\n"
    print(report)
    with open(out_md, "w") as f:
        f.write(report)
    print(f"written: {out_md}")


if __name__ == "__main__":
    main()
