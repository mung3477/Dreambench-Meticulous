#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
OCR baselines for the Dreambench-Meticulous evaluation, computed with the
DuGuang OCR (seglink++) ONNX engine.

Metrics (higher = better, flat {"key": float}, rounded to 4 decimals, no overall_mean):
    ocr_results.json  "OCR (MARIO-Eval)"  word-level F1, identical to
                       microsoft/unilm textdiffuser/eval/ocr_eval.py get_p_r_acc
    ned_results.json  "NED (AnyText)"     1 - normalized edit distance (AnyText ACC)

Details files: ocr_details.json {p, r, f1, word_acc}; ned_details.json {ned}.

Image OCR results are cached so every image is OCR'd exactly once:
    <ocr_cache_dir>/amzn_references__duguang.json          (<category>/<asin>/reference.jpg)
    <ocr_cache_dir>/amzn_variations__duguang.json          (--gt_source variation)
    <ocr_cache_dir>/flux-klein__<step>__duguang.json       (generated <cat>_<asin>_<variation>)
--skip_existing reuses existing cache entries (resume).

read_error semantics
--------------------
A cache record `{"text": "", "lines": [], "read_error": true}` means the image could
not be decoded/OCR'd (unreadable file, decoder fault, or an ONNX/CUDA failure), NOT a
genuinely text-free image. Consequences:
  * `--skip_existing` treats every read_error record as PENDING and re-OCR's it;
    only clean records are reused, so a mass-failure run cannot poison a later resume.
  * read_error records are EXCLUDED from ocr_results.json / ned_results.json and both
    details files (a failed OCR is a missing metric, never a both-empty perfect match).
    Excluded keys are listed under `"excluded_read_error"` in the details files.
  * Each phase prints a summary `"<name>: N entries, M read_error (P.P%)"`. If a step's
    read_error fraction exceeds 50%, the run prints a loud ERROR, still writes that
    step's outputs, and exits with code 2 (mass-failure guard).
"""

import argparse
import json
import os
import re
import sys
import time
from copy import deepcopy

import cv2
from Levenshtein import distance as lev_distance
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_CACHE_DIR = os.path.join(REPO_ROOT, "rating", "ocr_cache")
CACHE_STEM = "duguang"
GT_CACHE_TAG_REFERENCE = "amzn_references"
GT_CACHE_TAG_VARIATION = "amzn_variations"
GEN_CACHE_PREFIX = "flux-klein"

KEY_RE = re.compile(r"^(?P<cat>raw_meta_.+)_(?P<asin>[A-Z0-9]{10})_(?P<var>variation_\d+)$")
GENERATED_NAME_RE = re.compile(r"^variation_\d+\.jpe?g$", re.IGNORECASE)
GT_VARIATION_NAME_RE = re.compile(r"^variation_\d+\.jpe?g$", re.IGNORECASE)
BATCH_SIZE = 8
READ_ERROR_ABORT_FRACTION = 0.5
MASS_FAILURE_EXIT_CODE = 2


# --------------------------------------------------------------------------- #
# Reading order
# --------------------------------------------------------------------------- #
def _box_extent(box):
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def order_lines_to_text(items):
    """Group detected lines into rows and join texts with single spaces.

    items: [[box(4 points), (text, score)], ...]
    Rows: two boxes share a row when their vertical overlap >= 0.5 * min(line heights).
    Rows sorted top-to-bottom; items sorted left-to-right inside a row.
    """
    rows = []  # each: [y_top, y_bottom, [(x_left, text)]]
    for it in items:
        x0, y0, x1, y1 = _box_extent(it[0])
        text = str(it[1][0]).strip()
        height = y1 - y0
        placed = False
        for row in rows:
            ry0, ry1 = row[0], row[1]
            r_height = ry1 - ry0
            overlap = min(y1, ry1) - max(y0, ry0)
            if overlap >= 0.5 * min(height, r_height):
                row[2].append((x0, text))
                row[0] = min(row[0], y0)
                row[1] = max(row[1], y1)
                placed = True
                break
        if not placed:
            rows.append([y0, y1, [(x0, text)]])

    ordered = []
    for row in sorted(rows, key=lambda r: r[0]):
        ordered.extend(text for _, text in sorted(row[2], key=lambda p: p[0]))
    return " ".join(text for text in ordered if text)

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _clean_words(text):
    return [w.strip().lower() for w in text.split() if w.strip()]

def word_f1(pred_text, gt_text):
    """Word-level precision/recall/F1 exactly as in textdiffuser's get_p_r_acc."""
    pred_words = _clean_words(pred_text)
    gt_words = _clean_words(gt_text)
    if not pred_words and not gt_words:
        # Both texts empty -> perfect match (spec: F1=1.0, ned=0.0); the padded
        # formula below would divide 0/(0+1e-8) and report a complete miss.
        return 1.0, 1.0, 1.0, pred_words, gt_words

    pred_remaining = deepcopy(pred_words)
    gt_remaining = deepcopy(gt_words)
    for w in gt_words:
        if w in pred_remaining:
            pred_remaining.remove(w)
            gt_remaining.remove(w)

    precision = float(len(pred_words) - len(pred_remaining)) / (float(len(pred_words)) + 1e-8)
    recall = float(len(gt_words) - len(gt_remaining)) / (float(len(gt_words)) + 1e-8)
    f1 = 2.0 * precision * recall / float(precision + recall + 1e-8)
    return precision, recall, f1, pred_words, gt_words

def word_acc(pred_words, gt_words):
    return 1.0 if "".join(sorted(pred_words)) == "".join(sorted(gt_words)) else 0.0

def normalized_edit_distance(pred_text, gt_text):
    p, g = pred_text.strip(), gt_text.strip()
    if len(p) == 0 and len(g) == 0:
        return 0.0
    if len(p) == 0 or len(g) == 0:
        return 1.0
    return float(lev_distance(p, g)) / (float(max(len(p), len(g))) + 1e-5)

# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
CUDNN_CANDIDATE_DIRS = [
    os.environ.get("CUDNN_LIB_DIR", ""),
    os.path.join(REPO_ROOT, ".venv-vllm", "lib", "python3.11", "site-packages", "nvidia", "cudnn", "lib"),
]

def _try_enable_gpu():
    """Return True when CUDAExecutionProvider can actually be used.

    onnxruntime-gpu needs libcudnn.so.9 on the loader path; this host only ships it
    inside other projects' venvs, so preload it (RTLD_GLOBAL) before ORT loads it.
    """
    try:
        import onnxruntime as rt  # noqa: F401
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[eval_ocr] onnxruntime unavailable ({exc}); using CPU", file=sys.stderr)
        return False
    if "CUDAExecutionProvider" not in rt.get_available_providers():
        return False
    import ctypes
    import glob
    for d in CUDNN_CANDIDATE_DIRS:
        if not d:
            continue
        for lib in sorted(glob.glob(os.path.join(d, "libcudnn.so.9"))):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError as exc:
                print(f"[eval_ocr] cuDNN preload failed for {lib} ({exc})", file=sys.stderr)
    return True

def load_engine(device):
    """Build the seglink++ DuGuangOCR engine. Returns (ocr, resolved_device)."""
    models_dir = os.path.join(REPO_ROOT, "models", "duguang-ocr-onnx")
    sys.path.insert(0, models_dir)
    from dgocr.dgocr import DGOCR  # noqa: E402

    base = os.path.join(models_dir, "models", "base_seglink++")
    rec_path = os.path.join(base, "recognition_model_general")
    det_path = os.path.join(base, "detection_model_general", "model_1024x1024.onnx")

    resolved = "gpu" if device in ("auto", "gpu") else "cpu"
    if resolved == "gpu":
        if not _try_enable_gpu():
            print("[eval_ocr] CUDAExecutionProvider unavailable; using CPU", file=sys.stderr)
            resolved = "cpu"
    ocr = DGOCR(rec_path, det_path, img_size=1024, model_type="seglink", device=resolved, cpu_thread_num=4)
    active = ocr.det_model.sess.get_providers()[0]
    if resolved == "gpu" and active != "CUDAExecutionProvider":
        print(f"[eval_ocr] GPU provider not engaged ({active}); falling back to CPU", file=sys.stderr)
        ocr = DGOCR(rec_path, det_path, img_size=1024, model_type="seglink", device="cpu", cpu_thread_num=4)
        resolved = "cpu"
    return ocr, resolved

# --------------------------------------------------------------------------- #
# Cache IO
# --------------------------------------------------------------------------- #
def load_cache(path, skip_existing):
    if skip_existing and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            # read_error records are NOT trusted: they mean "decode/OCR failed", never
            # "this image has no text". Drop them so they are re-OCR'd (see N9a).
            clean = {k: v for k, v in data.items()
                     if not (isinstance(v, dict) and v.get("read_error"))}
            dropped = len(data) - len(clean)
            if dropped:
                print(f"[eval_ocr] re-probing {dropped} read_error cache entries (not reused): {path}",
                      file=sys.stderr)
            return clean
    return {}


def cache_summary(cache):
    """(n_entries, n_read_error) for a cache dict."""
    n_read_error = sum(1 for v in cache.values()
                       if isinstance(v, dict) and v.get("read_error"))
    return len(cache), n_read_error


def print_cache_summary(name, cache):
    """'<name>: N entries, M read_error (P.P%)'; True when >50% read_error."""
    n, bad = cache_summary(cache)
    pct = 100.0 * bad / n if n else 0.0
    print(f"[eval_ocr] {name}: {n} entries, {bad} read_error ({pct:.1f}%)", file=sys.stderr)
    return bool(n and bad / n > READ_ERROR_ABORT_FRACTION)

def save_cache(path, cache):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception as exc:
            print(f"[warn] could not read existing cache {path} ({exc}); overwriting", file=sys.stderr)
            existing = {}
        dropped = set(existing) - set(cache) if isinstance(existing, dict) else set()
        if dropped:
            print(f"[warn] OVERWRITING {path}: {len(dropped)} existing cache entries "
                  f"({len(existing)} -> {len(cache)}) will be dropped. Use --skip_existing to keep them.",
                  file=sys.stderr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def discover_steps(samples_dir):
    return [n for n in sorted(os.listdir(samples_dir)) if os.path.isdir(os.path.join(samples_dir, n))]

def discover_categories(samples_dir, step):
    step_dir = os.path.join(samples_dir, step)
    if not os.path.isdir(step_dir):
        return []
    return [n for n in sorted(os.listdir(step_dir))
            if n.startswith("raw_meta_") and os.path.isdir(os.path.join(step_dir, n))]

def match_categories(available, wanted):
    if not wanted:
        return None
    out = set()
    for c in available:
        if any(w == c or w in c for w in wanted):
            out.add(c)
    return out

def gt_jobs(data_dir, gt_source, categories=None):
    """[(path_key, image_path)] for GT images; key = '<category>/<asin>/<file>'."""
    jobs = []
    if not os.path.isdir(data_dir):
        return jobs
    for cat in sorted(os.listdir(data_dir)):
        if not cat.startswith("raw_meta_"):
            continue
        if categories is not None and cat not in categories:
            continue
        cat_dir = os.path.join(data_dir, cat)
        if not os.path.isdir(cat_dir):
            continue
        for asin in sorted(os.listdir(cat_dir)):
            asin_dir = os.path.join(cat_dir, asin)
            if not os.path.isdir(asin_dir):
                continue
            if gt_source == "reference":
                files = ["reference.jpg"]
            else:
                files = sorted(f for f in os.listdir(asin_dir) if GT_VARIATION_NAME_RE.match(f))
            for fname in files:
                img = os.path.join(asin_dir, fname)
                if os.path.exists(img):
                    jobs.append((f"{cat}/{asin}/{fname}", img))
    return jobs

def generated_jobs(samples_dir, step, categories=None):
    """[(result_key, image_path)] for generated variation_*.jpg under <samples_dir>/<step>/."""
    jobs = []
    for cat in discover_categories(samples_dir, step):
        if categories is not None and cat not in categories:
            continue
        cat_dir = os.path.join(samples_dir, step, cat)
        for asin in sorted(os.listdir(cat_dir)):
            asin_dir = os.path.join(cat_dir, asin)
            if not os.path.isdir(asin_dir):
                continue
            for fname in sorted(os.listdir(asin_dir)):
                if not GENERATED_NAME_RE.match(fname):
                    continue
                stem = os.path.splitext(fname)[0]
                jobs.append((f"{cat}_{asin}_{stem}", os.path.join(asin_dir, fname)))
    return jobs

# --------------------------------------------------------------------------- #
# OCR driver
# --------------------------------------------------------------------------- #
def run_ocr_batch(ocr, jobs, cache, batch_size=BATCH_SIZE):
    """OCR jobs whose key is missing from cache; fill cache[key] = {"text","lines"}."""
    pending = [(k, p) for k, p in jobs if k not in cache]
    if not pending:
        return 0

    done = 0
    pbar = tqdm(total=len(pending), desc="OCR", file=sys.stderr, unit="img", leave=False)
    batch_keys, batch_paths = [], []
    for key, path in pending:
        batch_keys.append(key)
        batch_paths.append(path)
        if len(batch_keys) >= batch_size:
            done += _flush(ocr, batch_keys, batch_paths, cache)
            pbar.update(len(batch_keys))
            batch_keys, batch_paths = [], []
    if batch_keys:
        done += _flush(ocr, batch_keys, batch_paths, cache)
        pbar.update(len(batch_keys))
    pbar.close()
    return done

def _flush(ocr, keys, paths, cache):
    """Run one batch; fall back to single images if the batch fails."""
    images = []
    readable = []
    for k, p in zip(keys, paths):
        img = cv2.imread(p)
        if img is None:
            # Unreadable file: record an explicit empty result so the key shows up in
            # the metrics and is not re-probed on every run.
            tqdm.write(f"[warn] unreadable image, cached as empty: {p}", file=sys.stderr)
            cache[k] = {"text": "", "lines": [], "read_error": True}
            continue
        readable.append(k)
        images.append(img)
    if not images:
        # Nothing readable in this batch: cache holds only unreadable-file placeholders,
        # the engine is never invoked (calling ocr.run([]) is both wasteful and caught
        # only by a broad except).
        return 0
    try:
        out = ocr.run(images=images)
    except Exception as exc:  # pragma: no cover - defensive
        tqdm.write(f"[warn] batch OCR failed ({exc}); retrying one image at a time", file=sys.stderr)
        done = 0
        for k, img in zip(readable, images):
            try:
                res = ocr.run(images=[img])[0]
            except Exception as exc2:
                tqdm.write(f"[warn] OCR failed for {k}: {exc2}", file=sys.stderr)
                cache[k] = {"text": "", "lines": [], "read_error": True}
                done += 1
                continue
            _store(cache, k, res)
            done += 1
        return done

    for k, res in zip(readable, out):
        _store(cache, k, res)
    return len(readable)

def _store(cache, key, res):
    lines = [[box, [str(t), float(s)]] for box, (t, s) in res]
    cache[key] = {"text": order_lines_to_text(res), "lines": lines}

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(
        description="DuGuangOCR baselines (word-level OCR F1 / AnyText NED) for Dreambench-Meticulous.")
    p.add_argument("--samples_dir", default=("/dataset/woosung/Dreambench-Meticulous/samples/amzn_distorted/flux-klein"
                                             if os.path.isdir("/dataset/woosung/Dreambench-Meticulous/samples/amzn_distorted/flux-klein")
                                             else "samples/amzn_distorted/flux-klein"))
    p.add_argument("--rating_dir", default=("/home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn_distorted/flux-klein"
                                            if os.path.isdir("/home/gpuuser/woosung/Dreambench-Meticulous/rating/amzn_distorted/flux-klein")
                                            else "rating/amzn_distorted/flux-klein"))
    p.add_argument("--data_dir", default=("/dataset/woosung/Dreambench-Meticulous/assets/data/amzn"
                                          if os.path.isdir("/dataset/woosung/Dreambench-Meticulous/assets/data/amzn")
                                          else "assets/data/amzn"))
    p.add_argument("--ocr_cache_dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--gt_source", choices=["reference", "variation"], default="reference")
    p.add_argument("--steps", nargs="*", default=None, help="Step dirs to score (default: all under samples_dir).")
    p.add_argument("--categories", nargs="*", default=None, help="Optional category filter (substring match).")
    p.add_argument("--limit", type=int, default=None, help="Cap generated images OCR'd per step (smoke test).")
    p.add_argument("--keys", nargs="*", default=None,
                   help="Only score these generated keys, e.g. raw_meta_All_Beauty_B01KM5VRSQ_variation_1 "
                        "(explicit smoke key sets instead of --limit).")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    p.add_argument("--skip_existing", action="store_true", help="Reuse existing cache entries (resume).")
    return p.parse_args()

def main():
    args = parse_args()

    cache_dir = os.path.abspath(args.ocr_cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    resolved_device = "cpu" if args.device == "cpu" else "gpu"
    try:
        ocr, resolved_device = load_engine(resolved_device)
    except Exception as exc:
        print(f"[eval_ocr] engine build on '{resolved_device}' failed ({exc}); retrying on CPU", file=sys.stderr)
        ocr, resolved_device = load_engine("cpu")

    print(f"[eval_ocr] device={resolved_device} det_providers={ocr.det_model.sess.get_providers()} "
          f"rec_providers={ocr.rec_model.sess.get_providers()}", file=sys.stderr)

    steps = args.steps or discover_steps(args.samples_dir)
    available_categories = set()
    for step in steps:
        available_categories.update(discover_categories(args.samples_dir, step))
    categories = match_categories(available_categories, args.categories)

    gt_tag = GT_CACHE_TAG_REFERENCE if args.gt_source == "reference" else GT_CACHE_TAG_VARIATION
    gt_cache_path = os.path.join(cache_dir, f"{gt_tag}__{CACHE_STEM}.json")
    gt_cache = load_cache(gt_cache_path, args.skip_existing)
    gt_jobs_all = gt_jobs(args.data_dir, args.gt_source, categories)
    run_ocr_batch(ocr, gt_jobs_all, gt_cache)
    save_cache(gt_cache_path, gt_cache)
    print(f"[eval_ocr] GT cache: {len(gt_cache)} entries -> {gt_cache_path}", file=sys.stderr)

    t_start = time.time()
    scored = 0
    for step in steps:
        step_dir = os.path.join(args.samples_dir, step)
        if not os.path.isdir(step_dir):
            print(f"[warn] step dir missing, skipped: {step_dir}", file=sys.stderr)
            continue

        gen_cache_path = os.path.join(cache_dir, f"{GEN_CACHE_PREFIX}__{step}__{CACHE_STEM}.json")
        gen_cache = load_cache(gen_cache_path, args.skip_existing)
        keyset = set(args.keys) if args.keys else None
        jobs = generated_jobs(args.samples_dir, step, categories)
        if keyset:
            jobs = [(k, p) for k, p in jobs if k in keyset]
        elif args.limit is not None:
            jobs = jobs[: args.limit]
        run_ocr_batch(ocr, jobs, gen_cache)
        save_cache(gen_cache_path, gen_cache)
        print(f"[eval_ocr] step {step}: {len(gen_cache)} generated images cached -> {gen_cache_path}",
              file=sys.stderr)

        ocr_results, ocr_details, ned_results, ned_details = {}, {}, {}, {}
        excluded = []
        for key, entry in gen_cache.items():
            m = KEY_RE.match(key)
            if not m:
                continue
            # N10b: --keys bounds the scored set as well as the OCR work; a
            # pre-populated cache must not leak extra keys into the results.
            if keyset is not None and key not in keyset:
                continue
            if args.gt_source == "reference":
                gt_key = f"{m.group('cat')}/{m.group('asin')}/reference.jpg"
            else:
                gt_key = f"{m.group('cat')}/{m.group('asin')}/{m.group('var')}.jpg"
            gt_entry = gt_cache.get(gt_key) or {}
            # N9c: a failed OCR is a missing metric, not a both-empty perfect match.
            if (isinstance(entry, dict) and entry.get("read_error")) or \
                    (isinstance(gt_entry, dict) and gt_entry.get("read_error")):
                excluded.append(key)
                continue
            gt_text = gt_entry.get("text", "") if gt_entry else ""
            pred_text = entry.get("text", "")

            precision, recall, f1, pred_words, gt_words = word_f1(pred_text, gt_text)
            ocr_results[key] = round(f1, 4)
            ocr_details[key] = {"p": round(precision, 4), "r": round(recall, 4),
                                "f1": round(f1, 4), "word_acc": word_acc(pred_words, gt_words)}

            ned = normalized_edit_distance(pred_text, gt_text)
            ned_results[key] = round(1.0 - ned, 4)
            ned_details[key] = {"ned": round(ned, 4)}

        if excluded:
            ocr_details["excluded_read_error"] = excluded
            ned_details["excluded_read_error"] = excluded
            print(f"[eval_ocr] WARNING step {step}: excluded {len(excluded)} read_error entries "
                  f"from metrics (of {len(gen_cache)} cache entries)", file=sys.stderr)

        out_step_dir = os.path.join(args.rating_dir, step)
        os.makedirs(out_step_dir, exist_ok=True)
        for fname, payload in (("ocr_results.json", ocr_results),
                               ("ocr_details.json", ocr_details),
                               ("ned_results.json", ned_results),
                               ("ned_details.json", ned_details)):
            with open(os.path.join(out_step_dir, fname), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
        print(f"[eval_ocr] step {step}: wrote {len(ocr_results)} rows -> {out_step_dir}", file=sys.stderr)
        mass_failure = print_cache_summary(f"step {step}", gen_cache)
        if mass_failure:
            print("=" * 78, file=sys.stderr)
            print(f"[eval_ocr] ERROR: step {step} has >{int(READ_ERROR_ABORT_FRACTION * 100)}% read_error "
                  f"entries -- results are NOT trustworthy (mass failure, e.g. GPU OOM storm).",
                  file=sys.stderr)
            print(f"[eval_ocr] ERROR: outputs for {step} were written; aborting with code "
                  f"{MASS_FAILURE_EXIT_CODE} so this run is not mistaken for valid results.",
                  file=sys.stderr)
            print("=" * 78, file=sys.stderr)
            sys.exit(MASS_FAILURE_EXIT_CODE)
        scored += len(ocr_results)

    print_cache_summary("GT cache", gt_cache)
    print(f"[eval_ocr] done in {time.time() - t_start:.1f}s ({scored} keys, device={resolved_device})",
          file=sys.stderr)

if __name__ == "__main__":
    main()
