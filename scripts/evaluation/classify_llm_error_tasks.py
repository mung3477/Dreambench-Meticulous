#!/usr/bin/env python3
"""
classify_llm_error_tasks.py

Sends deduplicated failure descriptions (tasks_failures.jsonl) or rubric titles
(tasks_titles.jsonl) to a chat model on the NVIDIA integrate API (OpenAI client)
and asks for a SINGLE primary error label per item.

Labels:
  textual        wrong / misspelled / garbled / illegible text, brand names, numbers, labels
  color_pattern  local color, hue, texture, pattern, material/gloss deviation
  omission       a reference component/attribute is missing or not visible in the generated image
  geometric      deformation of shape/geometry/position/structure (warped, misplaced, wrong proportion)
  other          none of the above / unclear

Features:
  - batches of --batch-size items per API call (default 25)
  - --workers parallel requests (default 4)
  - incremental, resumable output: results are appended to --results as they arrive;
    re-running skips ids already present
  - progress line every --progress-every batches with ETA

Example:
  python3 scripts/evaluation/classify_llm_error_tasks.py \
      --tasks outputs/error-type-llm-classification/2026-11-09/run1/tasks_failures.jsonl \
      --results outputs/error-type-llm-classification/2026-11-09/run1/results_failures.jsonl \
      --mode failure --limit 50   # smoke test
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL = "z-ai/glm-5.3-flash"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

LABELS = ["textual", "color_pattern", "omission", "geometric", "other"]

SYSTEM_PROMPT = (
    "You are an expert annotator for image-editing evaluation. You classify failure "
    "cases of a generated product image (vs. its reference) into exactly ONE primary "
    "error category. Reply with strict JSON only."
)

CATEGORY_DEFS = """Categories (pick exactly one primary label - the dimension the evidence is mainly about):
- "textual": about rendered text - words, brand names, logos-as-text, numbers, labels, spelling, legibility (e.g. "text clearly visible and correctly spelled", "illegible garbled text", "font matches").
- "color_pattern": about color, hue, saturation, texture, pattern, print, material/gloss (e.g. "color matches", "wrong shade", "pattern preserved").
- "omission": about the presence or absence of a component/attribute (e.g. "attribute present and matching", "not detected", "missing").
- "geometric": about shape, geometry, structure, position/placement, proportions, orientation, sharpness of form (e.g. "shape and placement match", "distorted shape", "matches in number, shape, and positioning").
- "other": none of the above or purely generic image quality (e.g. overall sharpness/lighting with no attribute specifics)."""


def build_user_prompt(mode: str, batch) -> str:
    if mode == "title":
        intro = (
            "Below are rubric TITLES describing a single product attribute that was "
            "checked in the generated image. Classify each title by the TYPE of "
            "attribute it is about (what would fail if the attribute were wrong).\n\n"
        )
    elif mode == "eval":
        intro = (
            "Below are evaluation records. Each has a rubric TITLE (the attribute "
            "checked) and an EVIDENCE sentence written by a vision judge explaining "
            "why the item scored as it did - the evidence may describe a SUCCESS or a "
            "FAILURE. Classify each item by the ATTRIBUTE DIMENSION the evidence "
            "primarily discusses, regardless of whether it is praise or criticism.\n\n"
        )
    else:
        intro = (
            "Below are FAILURE CASES. Each has a rubric TITLE (the attribute checked) "
            "and an EVIDENCE sentence written by a vision judge describing what is "
            "wrong in the generated image. Classify each case by its PRIMARY failure "
            "mode.\n\n"
        )
    lines = [intro, CATEGORY_DEFS, "", "Items:"]
    for row in batch:
        lines.append(f"ID: {row['id']}")
        lines.append(f"TITLE: {row['title']}")
        if mode != "title":
            ev = row.get("evidence", "")
            lines.append(f"EVIDENCE: {ev}")
        lines.append("")
    lines.append(
        'Reply with ONLY a JSON object of the form '
        '{"results": [{"id": "<ID>", "label": "<one of textual|color_pattern|omission|geometric|other>"}, ...]} '
        "containing one entry for EVERY id above, in the same order. No extra text."
    )
    return "\n".join(lines)


def extract_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    return json.loads(m.group(0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--mode", choices=["failure", "title", "eval"], default="failure")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="0 = all; else only first N tasks (smoke test)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="low",
                    help="'low' disables hidden reasoning on glm-5.3-flash (verified 0 reasoning tokens); empty string = omit")
    ap.add_argument("--timeout", type=int, default=180, help="per-request timeout, seconds")
    ap.add_argument("--api-max-retries", type=int, default=2, help="retries handled by the OpenAI client")
    ap.add_argument("--progress-every", type=int, default=10)
    args = ap.parse_args()

    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        sys.exit("NVIDIA_API_KEY is not set")
    client = OpenAI(base_url=args.base_url, api_key=api_key,
                    timeout=args.timeout, max_retries=args.api_max_retries)

    tasks = [json.loads(l) for l in open(args.tasks) if l.strip()]
    if args.limit:
        tasks = tasks[: args.limit]

    # resume: skip ids whose LATEST row is a successful label (rows with
    # label=="error" are retried on re-run)
    labels_seen = {}
    if args.results.exists():
        with open(args.results) as f:
            for l in f:
                if l.strip():
                    try:
                        row = json.loads(l)
                        labels_seen[row["id"]] = row.get("label")
                    except Exception:
                        pass
    done = {i for i, lab in labels_seen.items() if lab != "error"}
    todo = [t for t in tasks if t["id"] not in done]
    print(f"tasks: {len(tasks)}  already done: {len(done)}  todo: {len(todo)}", flush=True)

    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    out_lock = threading.Lock()
    out_f = open(args.results, "a")
    counters = {"ok": 0, "fail": 0}
    t0 = time.time()

    def process(batch):
        user_prompt = build_user_prompt(args.mode, batch)
        content = ""
        parsed = None
        last_err = None
        for attempt in range(2):  # one plain retry on parse failure
            completion = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=args.temperature,
                top_p=1,
                max_tokens=args.max_tokens,
                stream=False,
                extra_body=({"reasoning_effort": args.reasoning_effort}
                            if args.reasoning_effort else None),
            )
            content = completion.choices[0].message.content or ""
            try:
                parsed = extract_json(content)
                if parsed is not None and "results" in parsed:
                    break
            except Exception as e:  # noqa: BLE001
                last_err = e
        if parsed is None or "results" not in parsed:
            raise RuntimeError(f"unparseable response: {content[:300]} (last_err={last_err})")
        label_by_id = {r.get("id"): r.get("label") for r in parsed["results"]}
        rows = []
        for t in batch:
            label = label_by_id.get(t["id"])
            if label not in LABELS:
                label = "other"
            rows.append({"id": t["id"], "label": label,
                         "title": t["title"],
                         **({"evidence": t.get("evidence", "")} if args.mode != "title" else {})})
        return rows

    def handle(batch):
        try:
            rows = process(batch)
            with out_lock:
                for r in rows:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                out_f.flush()
                os.fsync(out_f.fileno())
                counters["ok"] += len(rows)
        except Exception as e:  # noqa: BLE001
            with out_lock:
                for t in batch:
                    out_f.write(json.dumps({"id": t["id"], "label": "error",
                                            "error": str(e)[:300]}) + "\n")
                out_f.flush()
                counters["fail"] += len(batch)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(handle, b) for b in batches]
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if i % args.progress_every == 0 or i == len(futs):
                done_n = counters["ok"] + counters["fail"]
                elapsed = time.time() - t0
                rate = done_n / elapsed if elapsed else 0
                eta = (len(todo) - done_n) / rate if rate else 0
                print(f"[{i}/{len(batches)} batches] items ok={counters['ok']} "
                      f"fail={counters['fail']}  rate={rate:.2f}/s  ETA={eta/60:.1f} min",
                      flush=True)

    out_f.close()
    print(f"DONE. ok={counters['ok']} fail={counters['fail']} -> {args.results}", flush=True)


if __name__ == "__main__":
    main()
