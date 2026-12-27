#!/usr/bin/env python3
"""
classify_llm_fine_coarse.py

Sends deduplicated rubric titles (tasks.jsonl from extract_fine_coarse_tasks.py)
to a chat model on the NVIDIA integrate API (OpenAI client) and asks for a
granularity label per title:

  coarse  high-level functional/semantic zone performing a shared role,
          typically enclosing multiple distinct components
          (e.g. "main body casing", "upper control panel assembly",
           "display screen module", "container body", "handle")
  fine    distinct local component, control, marking, or identity-relevant
          detail within or across those zones
          (e.g. "power button", "brand logo", "model number text",
           "screw-on cap", "blade unit", "indicator light", "spout")

The two-level scheme follows prompts/user_prompt_generate_rubric_human_coarseNfine.txt
generalized from human subjects to products.

Features (same as classify_llm_error_tasks.py):
  - batches of --batch-size items per API call (default 50)
  - --workers parallel requests (default 8)
  - reasoning suppressed via reasoning_effort=low (verified 0 reasoning tokens
    on glm-5.3-flash; empty string = omit)
  - incremental, resumable output: rows are appended to --results as they arrive;
    re-running skips ids whose latest label is not "error"
  - progress line every --progress-every batches with ETA

Example:
  .venv-llm-errors/bin/python3 scripts/evaluation/classify_llm_fine_coarse.py \
      --tasks outputs/fine-coarse-llm-classification/2026-11-09/run1/tasks.jsonl \
      --results outputs/fine-coarse-llm-classification/2026-11-09/run1/results_fine_coarse.jsonl \
      --limit 20   # smoke test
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

LABELS = ["fine", "coarse"]

SYSTEM_PROMPT = (
    "You are an expert annotator for image-editing evaluation. You classify "
    "bounding-box rubric titles for product images by granularity level: coarse "
    "macro-region vs fine component/detail. Reply with strict JSON only."
)

CATEGORY_DEFS = """Granularity levels (pick exactly one label per title):
- "coarse": a high-level functional or semantic zone of the product that performs a shared role and typically encloses multiple distinct components; its bounding box frames the entire zone as a cohesive whole (e.g. "main body casing", "upper control panel assembly", "display screen module", "container body", "handle").
- "fine": a distinct local component, control, marking, or identity-relevant detail located within or across those zones; its bounding box isolates that specific part (e.g. "power button", "brand logo", "model number text", "screw-on cap", "blade unit", "indicator light", "spout").

Tie-breaker: if the title covers a large share of the product and would contain multiple distinct components inside its box, choose "coarse"; if it isolates ONE distinct component or detail, choose "fine"."""


def build_user_prompt(batch) -> str:
    lines = [
        "Below are rubric TITLES, each describing one bounding-box target on a "
        "product image. Classify each title by granularity level.\n",
        CATEGORY_DEFS,
        "",
        "Items:",
    ]
    for row in batch:
        lines.append(f"ID: {row['id']}")
        lines.append(f"TITLE: {row['title']}")
        lines.append("")
    lines.append(
        'Reply with ONLY a JSON object of the form '
        '{"results": [{"id": "<ID>", "label": "<one of fine|coarse>"}, ...]} '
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
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all; else only first N tasks (smoke test)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="low",
                    help="'low' suppresses hidden reasoning on glm-5.3-flash (verified 0 reasoning tokens); empty string = omit")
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
        user_prompt = build_user_prompt(batch)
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
                # do not silently coerce to a wrong granularity; mark for retry
                rows.append({"id": t["id"], "label": "error",
                             "title": t["title"],
                             "error": f"invalid label: {label!r}"})
            else:
                rows.append({"id": t["id"], "label": label, "title": t["title"]})
        return rows

    def handle(batch):
        try:
            rows = process(batch)
            with out_lock:
                for r in rows:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                out_f.flush()
                os.fsync(out_f.fileno())
                counters["ok"] += sum(1 for r in rows if r["label"] != "error")
                counters["fail"] += sum(1 for r in rows if r["label"] == "error")
        except Exception as e:  # noqa: BLE001
            with out_lock:
                for t in batch:
                    out_f.write(json.dumps({"id": t["id"], "label": "error",
                                            "title": t["title"],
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
