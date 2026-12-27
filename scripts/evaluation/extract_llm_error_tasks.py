#!/usr/bin/env python3
"""
extract_llm_error_tasks.py

Builds the task files for LLM-based error-type classification of the
flux-klein / amzn_distorted bbox-crop evaluation results
(evaluation_results_ours-Qwen3-VL-8B-Instruct.json) across the three
ladder conditions (original, noised-0.625x, noised-0.25x).

Outputs (into --out-dir):
  tasks_failures.jsonl   one row per UNIQUE (rubric_title, visual_evidence) pair among
                         items with score < 1.0: {"id", "title", "evidence"}
  index_failures.jsonl   maps each unique id back to every (ladder, pair, score) that
                         produced it: {"id", "ladder", "sample_key", "category",
                         "asin", "score", "status", "missing"}
  tasks_titles.jsonl     one row per unique rubric_title across ALL items
                         (attribute-type classification, "option 1"):
                         {"id", "title"}

Dedup key is sha1(title + NUL + evidence), so identical failure descriptions across
ladders are only sent to the API once and mapped back afterwards.
"""

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EVAL_DIR = REPO_ROOT / "outputs" / "bbox_crop_eval" / "amzn_distorted" / "flux-klein"
METRIC_FILE = "evaluation_results_ours-Qwen3-VL-8B-Instruct.json"

LADDERS = {
    "original": "original",
    "0.625x": "noised-0.625x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
    "0.25x": "noised-0.25x_masked-dino-adaptive_height-ratio-1.0_timestep-10",
}


def combo_id(title: str, evidence: str) -> str:
    return hashlib.sha1((title + "\x00" + evidence).encode("utf-8")).hexdigest()[:16]


def title_id(title: str) -> str:
    return hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT / "outputs" / "error-type-llm-classification" / "2026-11-09" / "run1")
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_failures = {}   # id -> task row
    seen_titles = {}     # id -> task row
    index_rows = []
    n_items = 0
    n_imperfect = 0

    for ladder_name, sub in LADDERS.items():
        path = EVAL_DIR / sub / METRIC_FILE
        data = json.load(open(path))
        for pair in data["pair_details"]:
            for r in pair["rubric_scores"]:
                n_items += 1
                title = r["rubric_title"]
                evidence = r["visual_evidence"]
                score = r["scores"].get("ours")
                tid = title_id(title)
                if tid not in seen_titles:
                    seen_titles[tid] = {"id": tid, "title": title}
                if score is not None and score < 1.0:
                    n_imperfect += 1
                    cid = combo_id(title, evidence)
                    if cid not in seen_failures:
                        seen_failures[cid] = {"id": cid, "title": title, "evidence": evidence}
                    index_rows.append({
                        "id": cid,
                        "ladder": ladder_name,
                        "sample_key": pair["sample_key"],
                        "category": pair.get("category"),
                        "asin": pair.get("asin"),
                        "score": score,
                        "status": r["status"],
                        "missing": r["missing_in_sdg"],
                    })

    def dump(name, rows):
        with open(out_dir / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dump("tasks_failures.jsonl", seen_failures.values())
    dump("tasks_titles.jsonl", seen_titles.values())
    dump("index_failures.jsonl", index_rows)

    print(f"items scanned:        {n_items}")
    print(f"imperfect (score<1):  {n_imperfect}")
    print(f"unique failure tasks: {len(seen_failures)}")
    print(f"unique titles:        {len(seen_titles)}")
    print(f"index rows:           {len(index_rows)}")
    print(f"written to:           {out_dir}")


if __name__ == "__main__":
    main()
