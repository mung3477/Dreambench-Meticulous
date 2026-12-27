#!/usr/bin/env python3
"""Merge reference-image bbox-detection cache entries across model caches.

Reference images live in a shared assets tree (identical across sampling
models), so their cache keys ('<fname>_<md5>', fname starting with
'reference.') are identical in every model's bbox_detections_cache.json.
This tool maintains one shared reference cache so each model seeds its
reference detections instead of re-detecting ~450 shared images per model.

Modes:
  seed     shared -> model cache (adds only ref keys missing in the model cache)
  promote  model cache -> shared (adds only ref keys missing in the shared cache)

Variation (model-local SDG) keys are never moved: only keys whose image
filename starts with 'reference.' are transferred. Writes are atomic
(tmp file + os.replace) and shared-file updates take an flock so parallel
shards can promote concurrently without corrupting the shared file.

Exit codes: 0 = ok / nothing to do; 1 = recoverable failure (warned); 2 = hard failure.
"""

import argparse
import fcntl
import json
import os
import re
import sys
import tempfile
import time

REF_KEY_RE = re.compile(r"^reference\.[^_]*_")


def log(msg: str) -> None:
    print(f"[ref-cache] {msg}", flush=True)


def load_cache(path: str, retries: int = 3, wait_s: float = 2.0):
    """Load a cache file, tolerating a writer in flight (retry on parse error)."""
    if not os.path.exists(path):
        return None
    last_err = None
    for _ in range(retries):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("cache root is not a JSON object")
            return data
        except (json.JSONDecodeError, ValueError) as err:
            last_err = err
            time.sleep(wait_s)
    log(f"FATAL: cannot parse cache {path}: {last_err}")
    return "ERROR"


def atomic_write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".tmp-cache-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def merge_transfer(src: dict, dst: dict) -> tuple:
    """Return (new_dst, moved_keys) moving only missing ref keys from src to dst."""
    moved = {}
    for key, value in src.items():
        if REF_KEY_RE.match(key) and key not in dst:
            moved[key] = value
    if moved:
        merged = dict(dst)
        merged.update(moved)
        return merged, moved
    return dst, moved


def run(mode: str, shared_path: str, model_path: str) -> int:
    if mode == "seed":
        src_path, dst_path = shared_path, model_path
    else:
        src_path, dst_path = model_path, shared_path

    src = load_cache(src_path)
    if src is None:
        log(f"{mode}: source cache not found ({src_path}); nothing to do.")
        return 0
    if src == "ERROR":
        return 2

    dst = load_cache(dst_path)
    if dst == "ERROR":
        return 2
    dst = dst if dst is not None else {}

    merged, moved = merge_transfer(src, dst)
    if not moved:
        n_src_refs = sum(1 for k in src if REF_KEY_RE.match(k))
        log(f"{mode}: {n_src_refs} refs in source; 0 missing keys in {dst_path}; nothing to do.")
        return 0

    if dst_path == shared_path:
        lock_path = shared_path + ".lock"
        os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
        with open(lock_path, "a") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            try:
                cur = load_cache(shared_path)
                if cur == "ERROR":
                    return 2
                cur = cur if cur is not None else {}
                merged, moved = merge_transfer(src, cur)
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)

    atomic_write(dst_path, merged)
    log(f"{mode}: moved {len(moved)} reference entries into {dst_path} "
        f"(file now has {len(merged)} entries).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Seed/promote shared reference-detection cache entries.")
    ap.add_argument("--mode", choices=("seed", "promote"), required=True)
    ap.add_argument("--shared", required=True, help="shared reference-only cache file")
    ap.add_argument("--model-cache", required=True, help="per-model bbox_detections_cache.json")
    args = ap.parse_args()
    try:
        return run(args.mode, args.shared, args.model_cache)
    except KeyboardInterrupt:
        return 130
    except Exception as err:
        log(f"FATAL: unexpected error: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
