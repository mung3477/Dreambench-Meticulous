#!/usr/bin/env python3
"""
bench_runtime_full.py

Runtime / peak-GPU-memory benchmark of the SDG evaluation pipeline.
Companion to `bench_runtime.py` (per-pair latency); this script measures what a
*whole-benchmark run* costs, and isolates where the cost comes from.

Three experiments, selected with `--task`:

  table1  Runtime Comparison over all 643 (reference, generated) pairs of
          samples/amzn/original for six evaluation methods:
            clip, dino, dreambench_pp (DreamBench++), viescore, keypoint, metmag
          (MetMag = bbox-crop_efficient with the as-deployed batched detection,
           in-run reference-detection reuse, and chunked VLM judging).
  table2  Optimization Ablation on MetMag with four configurations
            M0  vLLM batch-1, no caching      (naive baseline)
            M1  batched                       (detection batch + judge batch)
            M2  batched + reference caching   (per-image detection memoized in-run)
            M3  precomputed references        (reference detections loaded from disk)
          reporting ref-detection / gen-detection / crop-judge / total seconds.
  table3  Reference Reuse Analysis: 6 compositions of 100 pairs with
          100/90/80/70/60/50 unique reference images, M1 vs M2, fixed average
          rubric item count per composition.

Design constraints (kept identical to bench_runtime.py so the two papers'
      numbers stay comparable):
  * Every runner reuses the production model classes / entry points of the
    evaluation scripts (`eval_clip.py`, `eval_dino.py`,
    `eval_dreambench_plus_efficient.py`, `eval_viescore_efficient.py`,
    `eval_AKI.py`, `evaluate_bbox-crop_efficient.py`) via the sibling
    `bench_runtime.py`, which is imported rather than reimplemented.
  * One-time model load is timed separately and excluded from per-pair cost.
  * Fixed seed for every random draw; manifests are cached on disk and
    key-validated so reruns reuse the exact same pairs.
  * No writes into production rating/ directories — everything lands in
    logs/benchmark/runtime-full/.

Peak GPU memory is sampled with `nvidia-smi` (polling) rather than
`torch.cuda.max_memory_allocated`, so it also captures the fraction of the
device held by the driver/kernel allocator of the *process's own* context.

Outputs (logs/benchmark/runtime-full/):
    manifest_<tag>.json                 pair manifests (table1 / reuse trials)
    table1_runtime_<stamp>.json         raw Table 1 timings + scores
    table2_ablation_<stamp>.json        raw Table 2 phase timings
    table3_reference_reuse_<stamp>.json raw Table 3 reuse numbers
    table{1,2,3}_*.csv / .md            one summary per experiment
    runs/<stamp>-<task>-gpu*.log        per-process companion log of the shell driver

Usage:
    python3 scripts/evaluation/bench_runtime_full.py --task table1 --smoke 5
    python3 scripts/evaluation/bench_runtime_full.py --task table2 --variant M1,M2 --smoke 5
    python3 scripts/evaluation/bench_runtime_full.py --task table3 --n_pairs 100 --smoke 5
    python3 scripts/evaluation/bench_runtime_full.py --task table1 --methods clip,dino --manifest_only
    bash scripts/evaluation/run_runtime_benchmark_full.sh            # full sweep
    bash scripts/evaluation/run_runtime_benchmark_full.sh --smoke 5 # smoke sweep
"""

import os
import sys
import json
import time
import math
import random
import argparse
import statistics
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)  # reuse helpers from sibling scripts

import bench_runtime as BR  # noqa: E402  (pair pool, stratified sampling, runners, timing)

ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
METHOD_NAMES = ["clip", "dino", "dreambench_pp", "viescore", "keypoint", "metmag"]
VARIANTS = ["M0", "M1", "M2", "M3"]
KST = timezone(timedelta(hours=9))
DEFAULT_OUT = os.path.join(ROOT, "logs", "benchmark", "runtime-full")

# Table 3 reference-reuse compositions: (n_unique_refs, n_pairs_total, seed_offset).
# Each composition keeps the total pair count at 100 with an equal average
# rubric item count, only the number of distinct reference images changes.
REUSE_COMPOSITIONS = [
    {"unique_refs": 100, "pairs": 100, "seed": 42},
    {"unique_refs": 90, "pairs": 100, "seed": 43},
    {"unique_refs": 80, "pairs": 100, "seed": 44},
    {"unique_refs": 70, "pairs": 100, "seed": 45},
    {"unique_refs": 60, "pairs": 100, "seed": 46},
    {"unique_refs": 50, "pairs": 100, "seed": 47},
]


def now_kst():
    return datetime.now(KST)


# Poll interval (seconds) for nvidia-smi memory sampling; set from --gpu_mem_interval.
POLL_INTERVAL = 0.2


def stamp():
    return now_kst().strftime("%Y%m%d_%H%M%S")


def log(msg):
    print(f"[{now_kst().strftime('%H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
# 1. Peak GPU memory sampling (nvidia-smi polling)
# ==============================================================================

class GpuMemPoller(threading.Thread):
    """Polls `nvidia-smi --query-gpu=memory.used` at a fixed interval.

    Why polling instead of torch.cuda.max_memory_allocated:
      * it measures what the device actually holds (weights + activations +
        fragmentation + any driver-side context), which is the number the
        deployment cares about when sizing a GPU;
      * it is allocation-counter independent, so M0/M1/M2/M3 and the other
        methods stay on one scale;
      * a missed peak between polls only ever *under*states the peak, and the
        sampling interval (0.2 s default) is far finer than any load phase.
    """

    def __init__(self, gpu_index=None, interval=0.2):
        super().__init__(daemon=True)
        self.gpu_index = gpu_index
        self.interval = interval
        self.peak_mib = 0.0
        self.samples = 0
        self.stop_event = threading.Event()
        self.ok = True
        self.error = None
        self._acc = 0.0

    def _query(self):
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        if self.gpu_index is not None:
            # -i restricts the query to one device so a concurrently running
            # peer on the other GPU cannot contaminate the sample.
            cmd = ["nvidia-smi", "-i", str(self.gpu_index),
                   "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip() or f"nvidia-smi exited {out.returncode}")
        return float(out.stdout.strip().splitlines()[0])

    def run(self):
        while not self.stop_event.is_set():
            try:
                v = self._query()
            except Exception as e:  # pragma: no cover - environment failure
                self.ok = False
                self.error = str(e)
                return
            self.samples += 1
            self._acc += v
            if v > self.peak_mib:
                self.peak_mib = v
            self.stop_event.wait(self.interval)

    def result(self):
        if not self.samples:
            return {"peak_mib": None, "mean_mib": None, "samples": 0,
                    "ok": self.ok, "error": self.error}
        return {"peak_mib": round(self.peak_mib, 1), "mean_mib": round(self._acc / self.samples, 1),
                "samples": self.samples, "ok": self.ok, "error": self.error}


class GpuMonitor:
    """Context manager: start/stop a poller around a measured phase."""

    def __init__(self, gpu_index=None, interval=None):
        self.poller = GpuMemPoller(gpu_index=gpu_index,
                                  interval=interval if interval else POLL_INTERVAL)
        self._torch_peak = None

    def __enter__(self):
        self.poller.start()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        self.poller.stop_event.set()
        self.poller.join(timeout=5)
        try:
            import torch
            if torch.cuda.is_available():
                # max_memory_reserved covers the allocator's own reservation.
                self._torch_peak = torch.cuda.max_memory_reserved() / 2**20
        except Exception:
            pass
        return False

    def stats(self):
        st = self.poller.result()
        st["torch_allocator_peak_mib"] = (round(self._torch_peak, 1)
                                          if self._torch_peak is not None else None)
        return st


# ==============================================================================
# 2. Pair manifest (shared with bench_runtime.py's pool/sampler)
# ==============================================================================

def default_manifest_path(tag, out_dir):
    return os.path.join(out_dir, f"manifest_{tag}.json")


# Rubrics dir used for reuse-composition balancing; set in main() so this script
# never hardcodes a second location for the production rubrics.
_RUBRICS_DIR_OVERRIDE = [os.path.join(ROOT, "assets", "rubrics", "amzn")]
_RUBRICS_MAP_CACHE = {}


def _load_rubrics_map(rubrics_dir):
    """Load {category}/{asin} -> rubric list via the production loader."""
    if not rubrics_dir:
        return {}
    key = str(rubrics_dir)
    if key in _RUBRICS_MAP_CACHE:
        return _RUBRICS_MAP_CACHE[key]
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evaluate_bbox_crop_efficient_rubrics",
        os.path.join(SCRIPT_DIR, "evaluate_bbox-crop_efficient.py"))
    bb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bb)
    _RUBRICS_MAP_CACHE[key] = bb.load_all_rubrics(rubrics_dir)
    return _RUBRICS_MAP_CACHE[key]


def build_pairs_manifest(tag, n_pairs, seed, samples_dir, out_dir,
                         data_dir=None, remove_bg=False, max_per_subject=1,
                         unique_refs=None, manifest_path=None):
    """Build (or reuse) a pair manifest for `tag`.

    unique_refs=None -> plain stratified sample (bench_runtime's exact policy).
    unique_refs=K    -> stratified sample of K *subjects*, then the 100 pairs
                       are drawn by replicating those K references with
                       distinct generated images, which holds the total pair
                       count and the average rubric-item count fixed while
                       lowering reference diversity. Only used by table3.

    `manifest_path` overrides the default `manifest_<tag>.json` location, so
    --manifest can point the run at a specific manifest file.
    """
    path = manifest_path or default_manifest_path(tag, out_dir)
    if manifest_path and not os.path.isabs(manifest_path):
        path = os.path.abspath(manifest_path)
    meta = {
        "tag": tag, "samples_dir": os.path.abspath(samples_dir), "n_pairs": n_pairs,
        "seed": seed, "max_per_subject": max_per_subject,
        "unique_refs": unique_refs,
        "created": now_kst().strftime("%Y-%m-%d %H:%M:%S KST"),
    }
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            old = data.get("meta", {})
            keys = ["tag", "samples_dir", "n_pairs", "seed", "max_per_subject", "unique_refs"]
            if all(old.get(k) == meta[k] for k in keys):
                log(f"[Manifest] Reusing {path} ({len(data['pairs'])} pairs, seed={seed})")
                return data, path
        except Exception as e:
            log(f"[Manifest] Existing manifest unreadable ({e}); rebuilding.")
    pool = BR.build_pair_pool(samples_dir, data_dir=data_dir, remove_bg=remove_bg)
    rubrics_map = None
    if unique_refs is not None:
        # Table 3 needs the rubric-item count per subject to hold the average
        # fixed across compositions.
        rubrics_map = _load_rubrics_map(_RUBRICS_DIR_OVERRIDE[0])
    if unique_refs is None:
        sample = BR.stratified_sample(pool, n_pairs, seed, max_per_subject)
    else:
        sample = _reuse_sample(pool, n_pairs, seed, unique_refs, max_per_subject,
                               rubrics_map=rubrics_map)
    meta["pool_size"] = len(pool)
    data = {"meta": meta, "pairs": sample}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    log(f"[Manifest] Built {path}: {len(sample)} pairs (pool={len(pool)}, seed={seed}, "
        f"unique_refs={unique_refs})")
    return data, path


def _reuse_sample(pool, n_pairs, seed, unique_refs, max_per_subject, rubrics_map=None):
    """Sample `unique_refs` reference subjects, then fill `n_pairs` pairs.

    Reference count and generated-image count per pair are the only things that
    move; the rubric (hence average rubric items) is attached to the reference
    subject and is unaffected by the composition.

    When `rubrics_map` is supplied the subject draw is additionally balanced so
    that the mean rubric-item count per pair matches the full-pool mean: each
    subject's expected contribution is `len(rubrics) * n_pairs / unique_refs`
    (references are shared `n_pairs / unique_refs` times on average), and
    greedy selection keeps the running total within one rubric item of target.
    That keeps Table 3's "fixed average rubric item count" true across all six
    compositions rather than merely true in expectation."""
    rng = random.Random(seed)
    by_subject = {}
    for p in pool:
        by_subject.setdefault((p["stratum"], p["subject"]), []).append(p)
    for k in by_subject:
        by_subject[k] = sorted(by_subject[k], key=lambda p: p["gen"])
    candidates = {s: v for s, v in by_subject.items() if v}
    subjects = sorted(candidates)
    unique_refs = min(unique_refs, len(subjects))

    # Subjects that can carry at least one pair; small unique_refs values need
    # subjects with more generated variants so n_pairs stays reachable.
    need_per_head = math.ceil(n_pairs / max(1, unique_refs))
    eligible = [s for s in subjects if len(candidates[s]) >= need_per_head]
    strata = {}
    for s in subjects:
        strata.setdefault(s[0], []).append(s)

    # Rubric-weight per subject: expected number of (pair, rubric item) units
    # the subject contributes when its reference is reused n_pairs/unique_refs
    # times. Selecting subjects whose weights sum to the full-pool total keeps
    # the *average rubric item count per pair* identical to the 643-pair pool.
    if rubrics_map:
        def rlen(s):
            rubrics = (rubrics_map.get(f"{s[0]}/{s[1]}")
                       or rubrics_map.get(s[1]) or [{"title": "main object"}])
            return len(rubrics)
        shares = n_pairs / max(1, unique_refs)
        weight = {s: rlen(s) * shares for s in subjects}
        target = sum(weight[s] for s in subjects) / len(subjects) * unique_refs
    else:
        weight = {s: 1.0 for s in subjects}
        target = float(unique_refs)
    target_total = target

    chosen, used = [], set()

    def take(subj):
        if subj in used:
            return False
        used.add(subj)
        chosen.append(subj)
        return True

    # Pass 1: proportional category spread, rubric-balanced within a category
    # (greedy: take the subject that moves the running weight closest to its
    # target proportion).
    for k in sorted(strata):
        elig = [s for s in strata[k] if s in set(eligible)]
        want = int(math.floor(unique_refs * len(elig) / len(eligible))) if eligible else 0
        rng.shuffle(elig)
        for s in elig[:want]:
            take(s)
        if len(chosen) >= unique_refs:
            break
    # Pass 2: rubric-balancing top-up over the whole eligible pool — pick the
    # subject nearest the remaining per-slot weight, so the total converges on
    # target_total within a single rubric item.
    remaining = [s for s in eligible if s not in used]
    while len(chosen) < unique_refs:
        if not remaining:
            break
        slots_left = unique_refs - len(chosen)
        need_each = max(0.0, (target_total - sum(weight[s] for s in chosen)) / slots_left)
        remaining.sort(key=lambda s: (abs(weight[s] - need_each), -len(candidates[s]), s))
        take(remaining.pop(0))
    # Pass 3: if still short (pool too small), accept everything remaining.
    for s in subjects:
        if len(chosen) >= unique_refs:
            break
        take(s)
    chosen = sorted(chosen)
    if rubrics_map and unique_refs < len(subjects):
        got = sum(weight[s] for s in chosen) / max(1, n_pairs)
        want_avg = target_total / max(1, n_pairs)
        log(f"    [Manifest] reuse-u{unique_refs}: avg rubric items/pair "
            f"{got:.2f} (target {want_avg:.2f})")
    if len(chosen) != unique_refs:
        log(f"    [Manifest] only {len(chosen)} reference subjects available for "
            f"unique_refs={unique_refs} (pool exhausted)")

    # Emit one pair per reference first (broadest coverage), then top up with
    # the further generated variants of the same references.
    sample, seen = [], set()
    for s in chosen:
        for p in candidates[s]:
            key = (p["ref"], p["gen"])
            if key in seen:
                continue
            seen.add(key)
            sample.append(p)
            break
        if len(sample) >= n_pairs:
            return sample[:n_pairs]
    for s in sorted(chosen, key=lambda s: (-len(candidates[s]), s)):
        for p in candidates[s]:
            if len(sample) >= n_pairs:
                break
            key = (p["ref"], p["gen"])
            if key in seen:
                continue
            seen.add(key)
            sample.append(p)
    if len(sample) < n_pairs:
        log(f"    [Manifest] warning: {len(sample)} < {n_pairs} pairs reachable "
            f"with unique_refs={len(chosen)}")
    assert len(set(p["ref"] for p in sample)) <= unique_refs
    return sample[:n_pairs]


# ==============================================================================
# 3. Runners
# ==============================================================================
# Every method runner is a thin adapter onto bench_runtime.py's runner, which
# already wraps the production implementation. What this script adds is the
# ability to (a) run a method at production batch size over the whole manifest
# in ONE contiguous pass (the "runtime to evaluate the benchmark" number),
# (b) report peak GPU memory around that pass, and (c) split the pass into
# times named phases (reference detection, generated detection, crop judging).

def torch_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class MeasuredPhase:
    """Context manager timing a named phase with a GPU memory poller."""

    def __init__(self, name, gpu_index=None):
        self.name = name
        self.gpu_index = gpu_index

    def __enter__(self):
        self.monitor = GpuMonitor(gpu_index=self.gpu_index)
        self.monitor.__enter__()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self.t0, 3)
        self.monitor.__exit__(*exc)
        self.gpu = self.monitor.stats()
        log(f"    [{self.name}] {self.seconds:.3f}s  peak_vram={self.gpu['peak_mib']} MiB")
        return False


class MethodAdapter:
    """Wraps a bench_runtime runner; `run` returns (scores, timings, gpu_stats)."""

    def __init__(self, name, factory, gpu_index=None):
        self.name = name
        self.factory = factory
        self.gpu_index = gpu_index
        self.runner = None

    def load(self):
        t0 = time.perf_counter()
        self.runner = self.factory()
        self.runner.load()
        torch_sync()
        return round(time.perf_counter() - t0, 3)

    def load_with_memory(self):
        with MeasuredPhase("load", self.gpu_index) as ph:
            secs = self.load()
        return secs, ph.gpu

    def run(self, pairs, warmup=0, batch_size=None):
        """One contiguous pass over `pairs` at production batching.

        Returns scores in manifest order plus per-phase timing dict. The whole
        pass is wrapped in a single GPU poller so peak device memory reflects
        the largest working set of the real run, not of each call."""
        warmup_pairs = pairs[:warmup] if warmup else []
        if warmup_pairs:
            log(f"  [warmup] {len(warmup_pairs)} untracked pair(s)...")
            try:
                self.runner.score_many(warmup_pairs, batch_size=batch_size)
            except TypeError:
                for p in warmup_pairs:
                    self.runner.score(p)
            torch_sync()
        with MeasuredPhase("total", self.gpu_index) as ph:
            torch_sync()
            t0 = time.perf_counter()
            try:
                scores = self.runner.score_many(pairs, batch_size=batch_size)
            except TypeError:
                scores = [self.runner.score(p) for p in pairs]
            torch_sync()
            elapsed = round(time.perf_counter() - t0, 3)
        scores = [None if s is None or (isinstance(s, float) and math.isnan(s)) else s
                  for s in scores]
        return scores, {"total_s": elapsed}, ph.gpu


class MetMagRunner:
    """MetMag = the deployed bbox-crop pipeline (`evaluate_bbox-crop_efficient.py`).

    Restrictions relative to the production script: no rating files are written
    and no visualizations are produced (this is a runtime benchmark, not an
    evaluation run). Detection is driven through the production `VLMDetector` /
    `OursVLMEvaluator` classes, so weights, prompts, decoding and crop geometry
    are exactly the deployed ones.

    Variants (table2):
      M0  batch-1 vLLM requests, no reference or generated-image caching
      M1  batched detection + batched judge, no in-run cache reuse
      M2  batched + in-run reference-detection reuse (dedupe by image path)
      M3  batched + reference detections loaded from a precomputed JSON cache
          written by an earlier M2 run (`--reference_cache`)

    Phase split (identical in all variants):
      ref_detection_s   detection of the *reference* images  (1x per unique ref)
      gen_detection_s   detection of the *generated* images  (1x per pair)
      crop_judge_s      rubric-crop extraction + Ours-VLM judging
      total_s           wall clock of the whole pass (model load excluded)
    """

    def __init__(self, args, variant="M1", gpu_index=None):
        self.args = args
        self.variant = variant
        self.gpu_index = gpu_index
        self.cache_policy = "none"  # M0/M1: fresh, no free rides
        if variant in ("M2",):
            self.cache_policy = "in_memory"
        elif variant == "M3":
            self.cache_policy = "precomputed"
        self.bb = None
        self.detector = None
        self.judge = None
        self._ref_detection_results = {}
        self.rubrics_map = {}
        self.prompt_path = None

    def load(self):
        import importlib.util
        from PIL import Image
        bb_path = os.path.join(SCRIPT_DIR, "evaluate_bbox-crop_efficient.py")
        spec = importlib.util.spec_from_file_location("evaluate_bbox_crop_efficient", bb_path)
        bb = importlib.util.module_from_spec(spec)
        sys.modules["evaluate_bbox_crop_efficient"] = bb
        spec.loader.exec_module(bb)
        self.bb = bb
        self._Image = Image
        if self.args.rubrics_dir:
            self.rubrics_map = bb.load_all_rubrics(self.args.rubrics_dir)
        self.prompt_path = os.path.join(self.args.prompts_dir,
                                        "user_prompt_evaluate_with_crops.txt")

    def _resolve_prefix_caching(self):
        """Resolve the detector engine's vLLM prefix-caching setting.

        Returns True / False when a leg of the A/B experiment is running,
        or None when the engine's own default applies. Precedence: the CLI flag
        (`--detector_prefix_caching on|off`), then `DETECTOR_PREFIX_CACHING`
        (same on/off values) so a raw entry-point invocation can drive either
        leg without editing the script."""
        flag = str(getattr(self.args, "detector_prefix_caching", "") or "").strip().lower()
        if not flag:
            flag = str(os.environ.get("DETECTOR_PREFIX_CACHING", "")).strip().lower()
        if flag in ("on", "true", "1", "enable", "enabled"):
            return True
        if flag in ("off", "false", "0", "disable", "disabled"):
            return False
        return None

    def _init_engine(self):
        """Load the detector engine; build the judge when its phase starts.

        Two detector/judge model layouts, both matching the deployed pipeline:

        * **Same model** (`--judge_model == --detector_model`, the production
          default): one vLLM engine serves both roles, via
          `OursVLMEvaluator(detector_engine=detector)` — this is built here.
        * **Different models** (the 32B detector + 8B judge this benchmark is
          asked to measure): the two engines **cannot coexist** on one 80 GiB
          card. The 32B checkpoint is ~63 GiB, so at any utilization that leaves
          it a working KV cache the card is full; vLLM then refuses the second
          engine. So the detector engine is released first and the judge engine
          is built afterwards by `run()`, between the detection phases and the
          judging phase. Measured on this host: 77.0 GiB used by the detector,
          439 MiB after teardown, 60.7 GiB by the judge. The pipeline's peak
          GPU memory is the max of the two, which the phase pollers capture.

        tensor_parallel_size is pinned to 1 (no TP) so the memory numbers and
        latencies describe a single-GPU deployment, and so two independent
        runs can occupy the two GPUs simultaneously.

        `CUDA_VISIBLE_DEVICES` is set before importing vLLM: once a process has
        initialised CUDA (which `from vllm import ...` can do via subprocess
        startup), the variable is read only at initialisation time, so setting it
        afterwards would silently leave the engine on device 0 while the poller
        watches physical GPU `--gpu`."""
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        from vllm import LLM, SamplingParams
        tp = int(getattr(self.args, "tensor_parallel_size", 1))
        assert tp == 1, "this benchmark is single-GPU; tensor parallelism is not used."
        self._tp = tp
        self.same_model = (self.args.judge_model == self.args.detector_model)
        self.detector = self.bb.VLMDetector(
            model_name=self.args.detector_model,
            cache_file=None,  # benchmark drives caching explicitly (M2/M3)
            backend=self.args.backend,
            gpu_memory_utilization=self.args.gpu_memory_utilization,
        )
        det_cfg = None
        # Prefix-caching A/B control. `--detector_prefix_caching on|off` pins
        # vLLM's enable_prefix_caching for the detector engine; empty keeps the
        # engine default. The env var is the fallback for callers that drive
        # the raw entry point without editing the command line. The resolved
        # value is recorded in engine_config so every recorded row states which
        # setting produced it.
        prefix_caching = self._resolve_prefix_caching()
        det_extra = {}
        if prefix_caching is not None:
            det_extra["enable_prefix_caching"] = prefix_caching
        det_candidates = [(gmu, mml, "fp8") for gmu, mml in self._engine_configs(detector=True)]
        det_candidates += [(gmu, mml, None) for gmu, mml in self._engine_configs(detector=True)]
        for gmu, mml, kv_dtype in det_candidates:
            try:
                engine = LLM(
                    model=self.args.detector_model,
                    trust_remote_code=True,
                    tensor_parallel_size=tp,
                    gpu_memory_utilization=gmu,
                    max_model_len=mml,
                    limit_mm_per_prompt={"image": 1},
                    **({"kv_cache_dtype": kv_dtype} if kv_dtype else {}),
                    **det_extra,
                )
                det_cfg = {"gpu_memory_utilization": gmu, "max_model_len": mml,
                           "enable_prefix_caching": prefix_caching,
                           "kv_cache_dtype": kv_dtype or "auto",
                           "limit_mm_per_prompt": {"image": 1}}
                break
            except Exception as e:
                msg = str(e)
                kv_fit = ("larger than the available KV cache memory" in msg or
                          "No available memory for the cache blocks" in msg or
                          "Engine core initialization failed" in msg)
                if kv_dtype == "fp8" and not kv_fit:
                    log(f"    [engine] detector kv_cache_dtype=fp8 rejected "
                        f"({e.__class__.__name__}); retrying with default KV dtype")
                    continue
                if kv_fit:
                    log(f"    [engine] detector gpu_mem_util={gmu} "
                        f"max_model_len={mml} kv={kv_dtype}: KV cache does not fit; retrying")
                    continue
                raise
        if det_cfg is None:
            raise RuntimeError("vLLM detector engine could not start with any "
                               "attempted configuration")
        log(f"    [engine] detector: gpu_mem_util={det_cfg['gpu_memory_utilization']} "
            f"max_model_len={det_cfg['max_model_len']} "
            f"kv_cache_dtype={det_cfg['kv_cache_dtype']} "
            f"limit_mm_per_prompt={det_cfg['limit_mm_per_prompt']} "
            f"enable_prefix_caching={det_cfg['enable_prefix_caching']}")
        self.detector.vllm_engine = engine
        self.detector.vllm_sampling = SamplingParams(
            temperature=0.0, max_tokens=2048,
            seed=int(self.args.seed),
        )
        self.detector.engine_type = "vllm"
        self.engine_config = {"detector": dict(det_cfg, tensor_parallel_size=tp),
                              "judge_model": self.args.judge_model,
                              "detector_model": self.args.detector_model,
                              "shared_engine": self.same_model,
                              "prefix_caching_ab": det_cfg["enable_prefix_caching"]}
        if self.same_model:
            self.judge = self.bb.OursVLMEvaluator(
                model_name=self.args.judge_model,
                prompt_path=self.prompt_path,
                backend=self.args.backend,
                gpu_memory_utilization=det_cfg["gpu_memory_utilization"],
                detector_engine=self.detector,
            )
            self.judge.vllm_sampling = SamplingParams(
                temperature=0.0, max_tokens=1024, seed=int(self.args.seed),
            )
            self.judge.engine_type = "vllm"
        else:
            self.judge = None  # built after the detector engine is released

    @staticmethod
    def _engine_configs(detector=True):
        """(gpu_memory_utilization, max_model_len) candidates, most preferred
        first: right-sized detector contexts (a detection request is one image
        of at most ~2.9k vision tokens plus ~0.3k text and at most 2048 output
        tokens), then the production values, then the values that fit an 80 GiB
        card.

        The 32B detector needs the whole card (its checkpoint is ~63 GiB, so
        even 0.55 utilization starves its KV cache); the 8B judge is only
        reachable after the detector engine is torn down, which `run()` does
        between the detection phases and the judging phase."""
        if detector:
            return [(0.95, 8192), (0.85, 8192), (0.85, 16384), (0.95, 16384), (0.95, 4096)]
        return [(0.75, 8192), (0.85, 8192), (0.85, 4096)]


    def _teardown_engine(self, engine, owner=None):
        """Release a vLLM engine and the memory it holds.

        Verified on this host: after `del engine; gc.collect();
        torch.cuda.empty_cache()` the card reports ~440 MiB used again, so the
        second engine of the pair can claim the whole device."""
        import gc
        try:
            if owner is not None:
                owner.vllm_engine = None
                owner.engine_type = None
            del engine
        except Exception:
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _start_judge_engine(self, tp):
        """Build the judge engine after the detector engine has been released.

        Only called for the different-model layout: after teardown the card is
        empty again, so the judge gets the whole device and its memory profile
        is the honest one. Peak GPU memory of the *pipeline* is the max of the
        two engines, which is what the phase pollers record."""
        from vllm import LLM, SamplingParams
        judge_cfg = None
        for gmu, mml in self._engine_configs(detector=False):
            try:
                engine = LLM(
                    model=self.args.judge_model,
                    trust_remote_code=True,
                    tensor_parallel_size=tp,
                    gpu_memory_utilization=gmu,
                    max_model_len=mml,
                    limit_mm_per_prompt={"image": 2},
                )
                judge_cfg = {"gpu_memory_utilization": gmu, "max_model_len": mml}
                break
            except Exception as e:
                msg = str(e)
                if "larger than the available KV cache memory" in msg or \
                        "Engine core initialization failed" in msg or \
                        "No available memory for the cache blocks" in msg:
                    log(f"    [engine] judge gpu_mem_util={gmu} "
                        f"max_model_len={mml}: KV cache does not fit; retrying")
                    continue
                raise
        if judge_cfg is None:
            raise RuntimeError("vLLM judge engine could not start with any "
                               "attempted configuration")
        log(f"    [engine] judge: gpu_mem_util={judge_cfg['gpu_memory_utilization']} "
            f"max_model_len={judge_cfg['max_model_len']}")
        self.judge = self._make_judge(engine, judge_cfg["gpu_memory_utilization"])
        return judge_cfg

    def _make_judge(self, engine, gpu_memory_utilization):
        """Build an OursVLMEvaluator bound to a pre-built engine.

        `OursVLMEvaluator.__init__` always either adopts a matching detector's
        engine or constructs its own — there is no "adopt this engine"
        parameter. Since the engine must already exist at this point (the
        detector's was released to make room), `__init__` would build a doomed
        that engine), so the instance is created the one way that skips
        `__init__`: `object.__new__`, followed by setting exactly the fields
        `__init__` itself would have set. The prompt file is read the same way
        (and the same fallback text is used if it is absent), so the judge's
        behaviour is identical apart from which engine it talks to."""
        from vllm import SamplingParams
        j = object.__new__(self.bb.OursVLMEvaluator)
        j.model_name = self.args.judge_model
        j.backend = self.args.backend
        j.gpu_memory_utilization = gpu_memory_utilization
        j.reverse_image_order = False
        prompt_path = Path(self.prompt_path)
        if prompt_path.exists():
            j.prompt_text = prompt_path.read_text(encoding="utf-8").strip()
        else:
            j.prompt_text = (
                "You are an expert evaluator of subject identity preservation in "
                "commercial image generation.\n"
                "Evaluate the visual attribute in Image 1 (Reference) vs Image 2 "
                "(Generated).\n"
                "Assign a status: 'Very Poor' | 'Poor' | 'Fair' | 'Good' | "
                "'Excellent' and return JSON:\n"
                '[{"title": "...", "status": "...", "visual_evidence": "..."}]'
            )
        j.engine_type = "vllm"
        j.vllm_engine = engine
        j.vllm_sampling = SamplingParams(
            temperature=0.0, max_tokens=1024, seed=int(self.args.seed),
        )
        j.hf_model = None
        j.hf_processor = None
        return j

    # ---- detection ------------------------------------------------------------

    def _build_detection_inputs(self, image_paths, rubrics):
        gg = self.bb
        prompt = gg.build_detection_prompt(rubrics)
        prompt_text = (f"<|im_start|>user\n<|vision_start|><|image_pad|>"
                       f"<|vision_end|>{prompt}"
                       f"<|im_end|>\n<|im_start|>assistant\n")

        def _load(path):
            try:
                return path, gg.Image.open(path).convert("RGB"), None
            except Exception as e:
                return path, None, e

        inputs = []
        meta = []
        workers = min(16, max(4, os.cpu_count() or 8))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for path, img, err in ex.map(_load, image_paths):
                if err is not None:
                    log(f"    [Error] Failed to load image {path}: {err}")
                    continue
                inputs.append({
                    "prompt": prompt_text,
                    "multi_modal_data": {"image": img},
                })
                meta.append((path, img.width, img.height))
        return inputs, meta

    def _detect_batch(self, image_paths, rubrics, batch_size, counter=None):
        """Detect `image_paths`.

        batch_size=None -> vLLM batch-1 policy (one request per image, one
        generate() call per request); M0 uses this.
        batch_size=N    -> vLLM batched policy (requests grouped N at a time);
                          M1/M2/M3 use this.

        `counter` (a 1-element list) accumulates the number of VLM requests
        issued, so the manifest records how much detection work each variant
        actually asked for rather than only how long it took."""
        gg = self.bb
        if not image_paths:
            return {}
        out_map = {}
        titles = [r["title"] for r in rubrics]
        chunk = getattr(self.args, "det_vllm_chunk_size", 1024)
        groups = [image_paths[i:i + chunk] for i in range(0, len(image_paths), chunk)]
        for paths_chunk in groups:
            inputs, meta = self._build_detection_inputs(paths_chunk, rubrics)
            if not inputs:
                continue
            if batch_size is None:
                outputs = [self.detector.vllm_engine.generate(
                    [inp], sampling_params=self.detector.vllm_sampling)[0]
                    for inp in inputs]
                n_calls = len(inputs)
            else:
                outputs = []
                for i in range(0, len(inputs), batch_size):
                    outputs.extend(self.detector.vllm_engine.generate(
                        inputs[i:i + batch_size],
                        sampling_params=self.detector.vllm_sampling))
                n_calls = math.ceil(len(inputs) / batch_size)
            if counter is not None:
                counter[0] += len(inputs)
            self._vlm_calls += n_calls
            for (path, w, h), out in zip(meta, outputs):
                key = self.detector.get_cache_key(path, titles)
                boxes = gg.parse_vlm_bbox_json(out.outputs[0].text, w, h)
                self.detector.cache[key] = boxes
                out_map[key] = boxes
        return out_map

    # ---- crop + judge ---------------------------------------------------------

    # A rubric box can be a legitimate edge/line ("vertical door seam", aspect
    # 131:1) or carry nonsense coordinates from a hallucinated detector
    # response. `extract_context_crop`'s min-size upscale turns those into
    # extreme slivers (224 x 60256 observed), and the judge then fails one of
    # two ways: the Qwen3VL processor rejects any image with aspect >= 200
    # ("absolute aspect ratio must be smaller than 200"), or the request's
    # image tokens exceed the judge engine's `max_model_len`. Either abort
    # kills the whole pass, so both are bounded here (bench-only) instead.
    # Production is untouched: `evaluate_bbox-crop_efficient.py` has no
    # equivalent clamp because there the same boxes are fed the same way but a
    # pathological one aborts a rating run rather than a benchmark row. This
    # guard exists solely so the measured phase completes.
    # Only reachable at full rubric coverage — see GEN_DETECTION_BUG.md §4 —
    # because pre-fix almost nothing survived the gen-lookup miss and reached
    # the judge at all.
    # 190 leaves margin under the processor's hard 200.
    MAX_CROP_ASPECT = 190.0
    # Measured on Qwen3-VL-8B: ~490 prompt tokens per crop pair per megapixel,
    # so a batch of 64 pairs needs >= 128 tokens/request of headroom to stay
    # inside an 8192-token engine. 128k pixels (2 x 0.06 MP) keeps every crop
    # near the top of the real distribution (which peaks at ~1-2 MP for
    # whole-image fallbacks) while guaranteeing a bounded token cost.
    MAX_CROP_PIXELS = 128_000

    def _clamp_crop(self, crop):
        """Clamp a crop to the judge engine's pixel and aspect budget.

        Order matters: the pixel cap comes first, because a sliver can be
        pixel-small and still aspect-rejected (224 x 60256 is 13.5 MP, so the
        pixel cap alone would not rescue it). Applying aspect before pixels
        would leave a 224 x 14000 request in the air.
        """
        gg = self.bb
        w, h = crop.size
        if w <= 0 or h <= 0:
            return crop
        if w * h > self.MAX_CROP_PIXELS:
            scale = (self.MAX_CROP_PIXELS / float(w * h)) ** 0.5
            crop = crop.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                resample=getattr(gg.Image, "Resampling", gg.Image).LANCZOS)
            w, h = crop.size
        if max(w, h) / float(min(w, h)) > self.MAX_CROP_ASPECT:
            major, minor = max(w, h), min(w, h)
            minor = max(1, int(round(major / self.MAX_CROP_ASPECT)))
            size = (major, minor) if w >= h else (minor, major)
            crop = crop.resize(
                size, resample=getattr(gg.Image, "Resampling", gg.Image).LANCZOS)
        return crop

    def _crop_judge(self, registry, crop_batch_size):
        """Extract rubric crops and judge them with the Ours-VLM.

        crop_batch_size=None -> batch-1 judging (M0); N -> batched judging."""
        gg = self.bb
        valid = [it for it in registry if not it["missing"]]
        if not valid:
            return
        if crop_batch_size is None:
            groups = [[it] for it in valid]
        else:
            groups = [valid[i:i + crop_batch_size]
                     for i in range(0, len(valid), crop_batch_size)]
        self._judge_requests = 0
        self._crop_skips = 0
        for chunk in groups:
            ref_crops, sdg_crops, labels, judged = [], [], [], []
            for it in chunk:
                ref_img = gg.Image.open(it["ref"]).convert("RGB")
                sdg_img = gg.Image.open(it["gen"]).convert("RGB")
                ref_box = it["ref_box"] if it["ref_box"] is not None \
                    else [0, 0, ref_img.height, ref_img.width]
                try:
                    r_crop = self._clamp_crop(gg.extract_context_crop(
                        ref_img, ref_box, margin_ratio=self.args.bbox_margin,
                        min_size=self.args.min_crop_size,
                        upscale_factor=self.args.crop_upscale_factor))
                    g_crop = self._clamp_crop(gg.extract_context_crop(
                        sdg_img, it["sdg_box"], margin_ratio=self.args.bbox_margin,
                        min_size=self.args.min_crop_size,
                        upscale_factor=self.args.crop_upscale_factor))
                except Exception as e:
                    # Inverted / nonsensical coordinates (a hallucinated box).
                    # Keep the pass alive: the row scores 0 and is counted, so
                    # the phase total and request count stay honest.
                    self._crop_skips += 1
                    log(f"    [crop] unusable box for {it['gen']} "
                        f"rubric={it['rubric']!r}: {e}")
                    it["score"] = 0.0
                    continue
                ref_crops.append(r_crop)
                sdg_crops.append(g_crop)
                labels.append(it["rubric"])
                judged.append(it)
            if not judged:
                continue
            scores, _details = self.judge.compute_similarity_batch(ref_crops, sdg_crops, labels)
            self._judge_requests += len(scores)   # one judged crop-pair request
            self._vlm_calls += 1                  # one vLLM generate() call
            for it, sc in zip(judged, scores):
                it["score"] = float(sc if sc is not None else 0.0)

    # ---- the measured pass ----------------------------------------------------

    def _variant_policy(self):
        """(det_batch, judge_batch, reuse_ref_det) per variant.

        det_batch / judge_batch: None -> vLLM batch-1 requests; N -> batched.
        reuse_ref_det: True -> a reference image is detected at most once for
        the whole run (in-run memoization, i.e. the deployed behaviour when the
        persistent bbox cache is warm)."""
        if self.variant == "M0":
            return None, None, False
        if self.variant == "M1":
            return self.args.det_batch_size, self.args.crop_batch_size, False
        if self.variant == "M2":
            return self.args.det_batch_size, self.args.crop_batch_size, True
        if self.variant == "M3":
            return self.args.det_batch_size, self.args.crop_batch_size, True
        raise ValueError(self.variant)

    def run(self, pairs, load_s=None):
        args = self.args
        det_batch, judge_batch, reuse_ref = self._variant_policy()
        phases = {"ref_detection_s": 0.0, "gen_detection_s": 0.0,
                  "crop_judge_s": 0.0, "total_s": 0.0}
        self._vlm_calls = 0
        gpu = {}
        wall0 = time.perf_counter()

        # --- resolve rubrics per pair (identical lookup as production) ---
        pair_rubrics = []
        for p in pairs:
            rubrics = self._rubrics_for(p["stratum"], p["subject"])
            pair_rubrics.append(rubrics)

        # --- reference detections: one task per (pair, ref) when M1; one per
        #     unique reference image when M2/M3. M1 therefore pays the reference
        #     cost once per pair — that is exactly what the deployed pipeline
        #     avoids with its persistent detection cache, and what Table 3
        #     measures the payoff of.
        if self.variant == "M3":
            self._pre_ref_boxes = self._load_reference_cache(pairs, pair_rubrics)
            self._pre_ref_hits = sum(1 for v in self._pre_ref_boxes.values() if v is not None)
            self._ref_detection_keys = set(self._pre_ref_boxes)
            phases["ref_detection_s"] = 0.0
            phases["n_ref_detections"] = 0
            gpu["ref_detection"] = {"peak_mib": None, "mean_mib": None,
                                    "samples": 0, "ok": True, "error": None,
                                    "torch_allocator_peak_mib": None}
        else:
            # One flat detection task list per phase, exactly the production
            # shape: `run_bbox_crop_evaluation` builds {image_path, rubrics}
            # tasks and calls `batch_detect_bboxes` once, which chunks by
            # vllm_chunk_size and issues one generate() per chunk. The
            # per-rubric-group loop that used to live here produced one group
            # per rubric set (≈ one per ASIN, hence ~1 reference image each), so
            # every generate() call carried 1-2 prompts and the phase ran
            # ~500 sequential calls. Each task keeps its own pair's rubrics,
            # because `batch_detect_bboxes` derives the cache key from *that*
            # task's rubric titles — identical keys, and so identical
            # `_ref_boxes_for` / M2-export semantics, as the grouped version.
            seen_ref = set()
            ref_tasks = []
            for p, rubrics in zip(pairs, pair_rubrics):
                if reuse_ref and p["ref"] in seen_ref:
                    continue
                seen_ref.add(p["ref"])
                ref_tasks.append({"image_path": p["ref"], "rubrics": rubrics})
            self._ref_detection_results = {}
            self._ref_detection_keys = set()
            with MeasuredPhase("ref_detection", self.gpu_index) as ph:
                if det_batch is None:
                    # M0's by-design baseline: batch-1 vLLM requests, issued
                    # per rubric group as before (grouping changes nothing at
                    # batch size 1 and keeps M0's cost intact).
                    ref_groups = {}
                    for task in ref_tasks:
                        ref_groups.setdefault(id(task["rubrics"]),
                                              (task["rubrics"], []))[1].append(
                                                  task["image_path"])
                    for rubrics, paths in ref_groups.values():
                        self._ref_detection_results.update(
                            self._detect_batch(paths, rubrics, det_batch))
                        for path in paths:
                            self._ref_detection_keys.add(
                                self.detector.get_cache_key(
                                    path, [r["title"] for r in rubrics]))
                else:
                    results_map = self.detector.batch_detect_bboxes(
                        ref_tasks,
                        batch_size=det_batch,
                        vllm_chunk_size=getattr(args, "det_vllm_chunk_size", 1024))
                    self._ref_detection_results.update(results_map)
                    for task in ref_tasks:
                        key = self.detector.get_cache_key(
                            task["image_path"],
                            [r["title"] for r in task["rubrics"]])
                        self._ref_detection_keys.add(key)
                        if key not in self._ref_detection_results:
                            self._ref_detection_results[key] = self.detector.cache.get(key, [])
                    self._vlm_calls += math.ceil(
                        len(ref_tasks) / float(max(1, getattr(args, "det_vllm_chunk_size", 1024))))
            phases["ref_detection_s"] = ph.seconds
            phases["n_ref_detections"] = len(ref_tasks)
            gpu["ref_detection"] = ph.gpu
        self._reuse_ref = reuse_ref

        # --- generated detections: one task per (pair, gen) in every variant
        # (each generated image belongs to exactly one pair) ---
        # Same production shape as the reference phase above: one flat task
        # list, one `batch_detect_bboxes` call, one generate() per
        # vllm_chunk_size chunk. Each task carries its own pair's rubrics, which
        # is what the registry lookup below needs (the detector's cache key
        # hashes the rubric *titles*, and a generated image detected with
        # another pair's rubrics would write a key the lookup can never hit).
        gen_tasks = [{"image_path": p["gen"], "rubrics": rubrics}
                     for p, rubrics in zip(pairs, pair_rubrics)]
        gen_results = {}
        with MeasuredPhase("gen_detection", self.gpu_index) as ph:
            if det_batch is None:
                # M0's batch-1 baseline, grouped by rubric set as before.
                gen_groups = {}
                for task in gen_tasks:
                    gen_groups.setdefault(id(task["rubrics"]),
                                          (task["rubrics"], []))[1].append(
                                              task["image_path"])
                for rubrics, paths in gen_groups.values():
                    gen_results.update(self._detect_batch(paths, rubrics, det_batch))
            else:
                gen_results.update(self.detector.batch_detect_bboxes(
                    gen_tasks,
                    batch_size=det_batch,
                    vllm_chunk_size=getattr(args, "det_vllm_chunk_size", 1024)))
                self._vlm_calls += math.ceil(
                    len(gen_tasks) / float(max(1, getattr(args, "det_vllm_chunk_size", 1024))))
        phases["gen_detection_s"] = ph.seconds
        phases["n_gen_detections"] = len(gen_tasks)
        gpu["gen_detection"] = ph.gpu
        phases["n_vlm_calls"] = self._vlm_calls

        # --- registry: match rubric titles to the two bbox sets ---
        registry = []
        for p, rubrics in zip(pairs, pair_rubrics):
            ref_boxes = self._ref_boxes_for(p["ref"], rubrics)
            sdg_boxes = gen_results.get(
                self.detector.get_cache_key(p["gen"], [r["title"] for r in rubrics]), [])
            for rubric_item in rubrics:
                r_title = rubric_item.get("title", "").strip().lower()
                matched_ref = next((b for b in ref_boxes
                                    if b.get("label", "").strip().lower() == r_title
                                    or r_title in b.get("description", "").lower()), None)
                matched_sdg = next((b for b in sdg_boxes
                                    if b.get("label", "").strip().lower() == r_title
                                    or r_title in b.get("description", "").lower()), None)
                registry.append({
                    "pair": p, "rubric": rubric_item.get("title", ""),
                    "ref": p["ref"], "gen": p["gen"],
                    "ref_box": matched_ref.get("bbox") if matched_ref else None,
                    "sdg_box": matched_sdg.get("bbox") if matched_sdg else None,
                    "missing": matched_sdg is None, "score": 0.0,
                })

        # --- engine swap for the different-model layout: the 32B detector and
        #     the 8B judge cannot both hold memory on one 80 GiB card, so the
        #     detector engine is released and the judge engine is built here.
        #     Timed and attributed as its own phase so the swap cost is visible
        #     instead of being buried in crop_judge_s.
        if not self.same_model:
            with MeasuredPhase("engine_swap", self.gpu_index) as ph:
                self._teardown_engine(self.detector.vllm_engine, self.detector)
                judge_cfg = self._start_judge_engine(self._tp)
            phases["engine_swap_s"] = ph.seconds
            gpu["engine_swap"] = ph.gpu
            self.engine_config["judge"] = judge_cfg

        # --- crop extraction + VLM judging ---
        with MeasuredPhase("crop_judge", self.gpu_index) as ph:
            self._crop_judge(registry, judge_batch)
        phases["crop_judge_s"] = ph.seconds
        phases["n_judge_requests"] = getattr(self, "_judge_requests", 0)
        phases["n_crop_skips"] = getattr(self, "_crop_skips", 0)
        gpu["crop_judge"] = ph.gpu

        phases["total_s"] = round(time.perf_counter() - wall0, 3)
        agg = [0.0] * len(pairs)
        cnt = [0] * len(pairs)
        idx_of = {id(p): i for i, p in enumerate(pairs)}
        for it in registry:
            i = idx_of[id(it["pair"])]
            agg[i] += it["score"]
            cnt[i] += 1
        scores = [a / max(1, c) for a, c in zip(agg, cnt)]
        return scores, phases, gpu

    def _rubrics_for(self, cat, asin):
        """Production rubric lookup (identical keys and fallback)."""
        return (self.rubrics_map.get(f"{cat}/{asin}")
                or self.rubrics_map.get(asin)
                or [{"title": "main object", "description": "primary subject"}])

    def _ref_boxes_for(self, ref_path, rubrics):
        """Reference boxes for one reference image.

        M3 is the only variant with no fallback: its references come from the
        precomputed cache, which `_load_reference_cache` has already verified to
        cover every reference in the pair set. If a key is nevertheless missing
        (a future code path, or a cache mutated after loading), fail loudly
        instead of returning `[]` — an empty result makes `run()` record
        `ref_box=None` and `_crop_judge` score the *whole reference image*, a
        silent wrong measurement.
        """
        key = self.detector.get_cache_key(ref_path, [r["title"] for r in rubrics])
        if self.variant == "M3":
            if key not in self._pre_ref_boxes or self._pre_ref_boxes[key] is None:
                raise RuntimeError(
                    f"M3 has no precomputed boxes for reference {ref_path!r} — the "
                    "cache does not fully cover this run, so judging would fall back "
                    "to whole-reference-image cropping. Re-run M2 with "
                    "--emit_reference_cache on the same --seed / --n_pairs.")
            return self._pre_ref_boxes[key]
        if self.cache_policy in ("in_memory", "precomputed"):
            if key in self.detector.cache:
                return self.detector.cache[key]
        return self._ref_detection_results.get(key, [])

    def _load_reference_cache(self, pairs, pair_rubrics):
        """Resolve the precomputed reference-detection cache for M3.

        Returns `{cache_key: boxes}` for the unique reference images of this run.
        The lookup key is the detector's own `get_cache_key(rel_path, titles)`,
        which is exactly the key an M2 run wrote with `--emit_reference_cache`, so
        a cache produced by M2 on the same pair set is reused verbatim.

        **Full coverage is required.** M3's whole claim is that reference detection
        is free for this run, so the cache must supply boxes for *every* reference
        in the pair set (`hits == len(out)`). Partial coverage is rejected the same
        way as zero coverage: `_ref_boxes_for` would return `[]` for the missing
        references, the registry would record `ref_box=None`, and `_crop_judge`
        would score the *whole reference image* — while the row still reported
        `ref_detection_s = 0.0` and `errors = 0`, i.e. a plausible-looking wrong
        number. That is never silently accepted here.

        Fatal conditions: no path given, missing file, unreadable JSON, not a dict
        / no `boxes` mapping, a cache built by a different detector model, a pair
        set with no references, and any coverage shortfall (0 or partial).
        """
        path = self.args.reference_cache
        if not path:
            raise RuntimeError(
                "M3 (precomputed references) needs --reference_cache <file>; a "
                "reference-detection cache written by an M2 run "
                "(--emit_reference_cache). Run M2 first, or use M1/M2 instead.")
        if not os.path.exists(path):
            raise RuntimeError(f"M3 reference cache not found: {path}")
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            raise RuntimeError(f"M3 reference cache unreadable ({path}): {e}")
        cache = data.get("boxes", data) if isinstance(data, dict) else data
        if not isinstance(cache, dict):
            raise RuntimeError(
                f"M3 reference cache has no 'boxes' mapping ({path}); expected the "
                "file written by --emit_reference_cache")
        cache_meta = data.get("meta", {}) if isinstance(data, dict) else {}
        if cache_meta.get("detector_model") and \
                cache_meta["detector_model"] != self.args.detector_model:
            raise RuntimeError(
                f"M3 reference cache was built with detector "
                f"{cache_meta['detector_model']!r} but this run uses "
                f"{self.args.detector_model!r}; the boxes would not be comparable")
        # The cache records the pair set it was built for; a mismatch is fatal
        # because partial coverage is exactly what a stale cache produces.
        for k, v in (("seed", self.args.seed), ("n_pairs", self.args.n_pairs)):
            if cache_meta.get(k) is not None and cache_meta[k] != v:
                raise RuntimeError(
                    f"M3 reference cache {path} was built with {k}="
                    f"{cache_meta[k]!r} but this run uses {v!r}; the pair set "
                    "differs so the cache cannot fully cover it. Re-run M2 with "
                    "--emit_reference_cache on the same --seed / --n_pairs, or use "
                    "M1/M2 instead.")

        # One rubric set per unique reference image (identical to M2's emission).
        uniq = {}
        for p, rubrics in zip(pairs, pair_rubrics):
            uniq[p["ref"]] = rubrics
        out = {}
        for ref_path, rubrics in uniq.items():
            key = self.detector.get_cache_key(ref_path, [r["title"] for r in rubrics])
            out[key] = cache.get(key)
        hits = sum(1 for v in out.values() if v is not None)
        if not out:
            raise RuntimeError(
                f"M3 reference cache {path} resolved no reference images for this "
                f"pair set (0 references)")
        if hits < len(out):
            missing = len(out) - hits
            raise RuntimeError(
                f"M3 reference cache {path} only covers {hits}/{len(out)} "
                f"reference images of this run ({missing} missing) — M3 requires "
                "full coverage because the uncovered references would otherwise be "
                "judged against whole images, producing ref_detection_s=0.0 rows "
                "that look valid. Re-run M2 with --emit_reference_cache on the same "
                "--seed / --n_pairs / --smoke, or use M1/M2 instead.")
        log(f"    [M3] loaded {hits}/{len(out)} reference detections from {path}")
        return out


# ==============================================================================
# 4. Experiment: Table 1 — runtime comparison
# ==============================================================================

def runner_factories(args):
    """Factories for the bench_runtime-backed table1 methods.

    `cached` selects the in-run embedding-reuse policy for CLIP / DINO: with
    `--cache_policy cached`, `bench_runtime`'s `prime_cache()` is called before
    the timed pass so reference embeddings are computed once (the deployed
    policy); with `cold`, every pair re-embeds its reference. VLM methods ignore
    it — their reference reuse is what Table 2/3 measure."""
    cached = args.cache_policy == "cached"
    return {
        "clip": lambda: BR.CLIPRunner(cached=cached),
        "dino": lambda: BR.DINORunner(cached=cached),
        "dreambench_pp": lambda: BR.VLMScoreRunner(
            name="dreambench_pp", role="dreambench_pp", model_name=args.vlm_model,
            prompt_files=None, prompts_dir=args.prompts_dir, backend=args.backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.vlm_batch_size),
        "viescore": lambda: BR.VLMScoreRunner(
            name="viescore", role="viescore", model_name=args.vlm_model,
            prompt_files=None, prompts_dir=args.prompts_dir, backend=args.backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.vlm_batch_size),
        "keypoint": lambda: BR.KeyPointRunner(args.og_export, args.sp_export,
                                              args.dino_export),
        # "metmag" is deliberately routed through run_table1_metmag /
        # MetMagRunner below: the deployed pipeline shares one vLLM engine
        # between the 32B detector and the 8B judge, which needs the
        # phase-split runner rather than bench_runtime's score_many() loop.
    }


def run_table1_method(args, name, factory, pairs, out_dir):
    """One method: separately-timed load, then a contiguous whole-manifest pass
    at production batching, with peak GPU memory sampled throughout."""
    log(f"=== [table1] {name} ===")
    entry = {"method": name, "load_s": None, "total_s": None, "peak_gpu_mib": None,
             "gpu": None, "scores": [], "errors": [], "phases": {},
             "impl": {"vlm_batch_size": args.vlm_batch_size,
                     "det_batch_size": args.det_batch_size,
                     "crop_batch_size": args.crop_batch_size,
                     "tensor_parallel_size": args.tensor_parallel_size,
                     "gpu_memory_utilization": args.gpu_memory_utilization,
                     "cache_policy": args.cache_policy}}
    adapter = MethodAdapter(name, factory, gpu_index=args.gpu)
    try:
        load_s, load_gpu = adapter.load_with_memory()
        entry["load_s"] = load_s
        entry["load_gpu"] = load_gpu
    except Exception as e:
        entry["errors"].append(f"load: {e}")
        return entry
    # `--cache_policy cached` primes reference embeddings up front, which is the
    # deployed policy for CLIP / DINO (each pair would otherwise re-embed its
    # reference). Runners without prime_cache (VLM methods) are unaffected.
    if args.cache_policy == "cached" and hasattr(adapter.runner, "prime_cache"):
        try:
            with MeasuredPhase("prime_cache", args.gpu) as ph:
                adapter.runner.prime_cache(pairs)
            entry["cache_prime_s"] = ph.seconds
            entry["cache_prime_gpu"] = ph.gpu
            log(f"    [cache] reference embeddings primed in {ph.seconds}s")
        except Exception as e:
            log(f"    [cache] prime_cache unavailable for {name}: {e}")
    try:
        bs = args.vlm_batch_size if name in ("viescore", "dreambench_pp") else None
        scores, phases, gpu = adapter.run(pairs, warmup=args.warmup, batch_size=bs)
        entry["total_s"] = phases["total_s"]
        entry["scores"] = scores
        entry["gpu"] = gpu
        entry["phases"] = phases
    except Exception as e:
        entry["errors"].append(f"run: {e}")
    _release_gpu()
    return entry


def run_table1_metmag(args, pairs, out_dir):
    """Table 1 MetMag row: the deployed bbox-crop pipeline (M2 policy).

    Separate from run_table1_method because the deployed pipeline holds one
    vLLM engine shared by the 32B detector and the 8B judge, and splits the run
    into detection / judging phases rather than a single score pass."""
    name = "metmag"
    log(f"=== [table1] {name} (deployed pipeline) ===")
    r = MetMagRunner(args, variant="M2", gpu_index=args.gpu)
    entry = {"method": name, "load_s": None, "total_s": None, "scores": [],
             "errors": [], "gpu": {}, "phases": {},
             "impl": {"vlm_batch_size": args.vlm_batch_size,
                      "det_batch_size": args.det_batch_size,
                      "crop_batch_size": args.crop_batch_size,
                      "det_vllm_chunk_size": getattr(args, "det_vllm_chunk_size", 1024),
                      "tensor_parallel_size": args.tensor_parallel_size,
                      "gpu_memory_utilization": args.gpu_memory_utilization}}
    try:
        with MeasuredPhase("load", args.gpu) as ph:
            r.load()
            r._init_engine()
        entry["load_s"] = ph.seconds
        entry["load_gpu"] = ph.gpu
        entry["impl"].update(getattr(r, "engine_config", {}))
    except Exception as e:
        entry["errors"].append(f"load: {e}")
        _release_gpu()
        return entry
    try:
        scores, phases, gpu = r.run(pairs)
        entry["total_s"] = phases["total_s"]
        entry["phases"] = phases
        entry["gpu"] = gpu
        entry["scores"] = scores
        entry["impl"].update(getattr(r, "engine_config", {}))
    except Exception as e:
        entry["errors"].append(f"run: {e}")
    _release_gpu()
    return entry


def _release_gpu():
    try:
        import torch, gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_table1(args, pairs, out_dir):
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    factories = runner_factories(args)
    results = {}
    for name in methods:
        if name == "metmag":
            results[name] = run_table1_metmag(args, pairs, out_dir)
            continue
        if name not in factories:
            log(f"!!! Unknown method {name!r}; skipping.")
            continue
        results[name] = run_table1_method(args, name, factories[name], pairs, out_dir)
    return results


def summary_rows_table1(results, meta, project_n):
    rows = []
    for name, e in sorted(results.items()):
        scores = e.get("scores") or []
        n = len(scores)
        total = e.get("total_s")
        mean_s = round(total / n, 4) if (total is not None and n) else ""
        peak = None
        # `gpu` is either a flat stats dict (methods timed as one pass) or a
        # per-phase dict (metmag); both carry the same peak_mib schema.
        gpu_variants = [e.get("gpu")]
        if isinstance(e.get("gpu"), dict):
            gpu_variants.extend(e["gpu"].values())
        for d in [e.get("load_gpu")] + gpu_variants:
            if isinstance(d, dict) and d.get("peak_mib"):
                peak = max(peak or 0, d["peak_mib"])
        rows.append({"method": name, "load_s": e.get("load_s") if e.get("load_s") is not None else "",
                     "total_s": total if total is not None else "", "n": n, "mean_s_per_pair": mean_s,
                     "peak_gpu_mib": peak if peak else "",
                     "projected_total_h": round(((e.get("load_s") or 0) + (total or 0)) / 3600, 3),
                     "errors": len(e.get("errors") or [])})
    return rows


def write_table1(rows, results, meta, out_dir, pairs=None):
    st = stamp()
    keys = ["method", "load_s", "total_s", "n", "mean_s_per_pair", "peak_gpu_mib",
            "projected_total_h", "errors"]
    with open(os.path.join(out_dir, f"table1_runtime_{st}.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(out_dir, f"table1_runtime_{st}.md"), "w") as f:
        f.write("# Table 1 — Runtime comparison (full pair pool)\n\n")
        f.write(f"- Pairs: {meta['n_pairs']} | pool: {meta.get('pool_size', '')} | "
                f"seed: {meta['seed']} | manifest {meta['tag']}\n")
        f.write(f"- samples_dir: `{meta['samples_dir']}`\n")
        f.write("- `total_s` = wall clock of one contiguous whole-manifest pass at "
                "production batching (model load excluded); "
                "`load_s` is timed separately and is excluded from both.\n")
        f.write("- `peak_gpu_mib` = max `nvidia-smi` memory.used observed while "
                "polling (0.2 s), including the load phase for that method.\n")
        f.write("- MetMag is the deployed bbox-crop pipeline: batched vLLM detection, "
                "in-run reference-detection reuse, chunked Ours-VLM crop judging.\n\n")
        f.write("| method | load (s) | total (s) | n | mean (s/pair) | peak GPU (MiB) | "
                "projected total (h) | errors |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['method']} | {r['load_s']} | {r['total_s']} | {r['n']} | "
                    f"{r['mean_s_per_pair']} | {r['peak_gpu_mib']} | "
                    f"{r['projected_total_h']} | {r['errors']} |\n")
    with open(os.path.join(out_dir, f"table1_runtime_{st}.json"), "w") as f:
        json.dump({"meta": meta,
                   "pairs": [p["pair_id"] for p in (pairs or [])],
                   "rows": rows,
                   "results": {k: {kk: vv for kk, vv in v.items() if kk != "scores"}
                               for k, v in results.items()}}, f, indent=2)
    return st


# ==============================================================================
# 5. Experiment: Table 2 — MetMag optimization ablation
# ==============================================================================

def run_table2(args, pairs, out_dir):
    variants = [v.strip() for v in args.variant.split(",") if v.strip()]
    out_dir = Path(out_dir)
    (out_dir / "refcache").mkdir(parents=True, exist_ok=True)
    results = {}
    for variant in variants:
        if variant not in VARIANTS:
            log(f"!!! Unknown variant {variant!r}; skipping.")
            continue
        log(f"=== [table2] MetMag {variant} ===")
        r = MetMagRunner(args, variant=variant, gpu_index=args.gpu)
        entry = {"variant": variant, "load_s": None, "phases": {}, "gpu": {},
                 "scores": [], "errors": [], "impl": {
                     "detector_model": args.detector_model, "judge_model": args.judge_model,
                     "det_batch_size": args.det_batch_size,
                     "crop_batch_size": args.crop_batch_size,
                     "det_vllm_chunk_size": getattr(args, "det_vllm_chunk_size", 1024),
                     "vlm_batch_size": args.vlm_batch_size,
                     "tensor_parallel_size": 1,
                     "gpu_memory_utilization": args.gpu_memory_utilization,
                     "cache_policy": r.cache_policy}}
        try:
            with MeasuredPhase("load", args.gpu) as ph:
                r.load()
                r._init_engine()
            entry["load_s"] = ph.seconds
            entry["load_gpu"] = ph.gpu
            entry["impl"].update(getattr(r, "engine_config", {}))
        except Exception as e:
            entry["errors"].append(f"load: {e}")
            results[variant] = entry
            continue
        try:
            scores, phases, gpu = r.run(pairs)
            entry["phases"] = phases
            entry["gpu"] = gpu
            entry["scores"] = scores
            entry["impl"].update(getattr(r, "engine_config", {}))
        except Exception as e:
            entry["errors"].append(f"run: {e}")
            results[variant] = entry
            continue
        # M2 also emits the reference-detection cache that M3 consumes. Only
        # reference keys are written: M3's whole point is that references are
        # precomputed, and generated images are always freshly detected.
        if variant == "M2" and args.emit_reference_cache:
            boxes = {k: v for k, v in r.detector.cache.items()
                     if k in (r._ref_detection_keys or set())}
            if not boxes:  # fall back to everything rather than write an empty file
                boxes = dict(r.detector.cache)
            payload = {"boxes": boxes,
                       "meta": {"detector_model": args.detector_model,
                                "judge_model": args.judge_model,
                                "variant": variant,
                                "seed": int(args.seed),
                                "n_pairs": args.n_pairs,
                                "det_batch_size": args.det_batch_size,
                                "created": now_kst().strftime("%Y-%m-%d %H:%M:%S KST")}}
            path = out_dir / "refcache" / f"reference_cache_{stamp()}.json"
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
            entry["reference_cache"] = str(path)
            entry["reference_cache_entries"] = len(boxes)
            # Stable path keyed by the settings that determine the pair set, so a
            # cache for one (seed, n_pairs, smoke) can never be picked up by a run
            # with different ones — the driver regenerates it instead. The smoke
            # cap is part of the key because --smoke changes the measured subset.
            smoke_tag = args.smoke if args.smoke else "full"
            tag = f"{args.seed}-{args.n_pairs}-{smoke_tag}"
            stable = out_dir / "refcache" / f"reference_cache_{tag}.json"
            try:
                with open(stable, "w") as f:
                    json.dump(payload, f, indent=2)
                entry["reference_cache_stable"] = str(stable)
                entry["reference_cache_key"] = tag
            except Exception as e:
                log(f"    [M2] warning: could not write stable cache copy: {e}")
            log(f"    [M2] reference cache ({len(boxes)} entries) written -> {path}")
            log(f"    [M2] stable copy (key {tag}) -> {stable}")
        results[variant] = entry
        try:
            import torch, gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return results


def summary_rows_table2(results):
    rows = []
    for v, e in sorted(results.items()):
        ph = e.get("phases") or {}
        peak = (e.get("load_gpu") or {}).get("peak_mib")
        for d in (e.get("gpu") or {}).values():
            if d.get("peak_mib"):
                peak = max(peak or 0, d["peak_mib"])
        rows.append({"variant": v, "cache_policy": e["impl"]["cache_policy"],
                     "det_batch_size": e["impl"]["det_batch_size"],
                     "vlm_batch_size": e["impl"]["vlm_batch_size"],
                     "ref_detection_s": ph.get("ref_detection_s", ""),
                     "gen_detection_s": ph.get("gen_detection_s", ""),
                     "crop_judge_s": ph.get("crop_judge_s", ""),
                     "n_ref_detections": ph.get("n_ref_detections", ""),
                     "n_gen_detections": ph.get("n_gen_detections", ""),
                     "n_judge_requests": ph.get("n_judge_requests", ""),
                     "n_vlm_calls": ph.get("n_vlm_calls", ""),
                     "engine_swap_s": ph.get("engine_swap_s", ""),
                     "total_s": ph.get("total_s", e.get("load_s") and "" or ""),
                     "load_s": e.get("load_s") if e.get("load_s") is not None else "",
                     "peak_gpu_mib": peak if peak else "",
                     "errors": len(e.get("errors") or [])})
    return rows


def write_table2(rows, results, meta, out_dir, pairs=None):
    st = stamp()
    keys = ["variant", "cache_policy", "det_batch_size", "vlm_batch_size",
            "ref_detection_s", "gen_detection_s", "crop_judge_s", "engine_swap_s",
            "total_s", "load_s", "peak_gpu_mib",
            "n_ref_detections", "n_gen_detections", "n_judge_requests",
            "n_vlm_calls", "errors"]
    with open(os.path.join(out_dir, f"table2_ablation_{st}.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(out_dir, f"table2_ablation_{st}.md"), "w") as f:
        f.write("# Table 2 — MetMag optimization ablation\n\n")
        f.write(f"- Pairs: {meta['n_pairs']} | seed: {meta['seed']} | "
                f"manifest {meta['tag']} | samples_dir `{meta['samples_dir']}`\n")
        f.write("- M0 = vLLM batch-1, no caching; M1 = batched; "
                "M2 = batched + in-run reference-detection reuse; "
                "M3 = precomputed reference detections (from a M2 cache).\n")
        f.write("- Phase split: `ref_detection_s` (reference images), "
                "`gen_detection_s` (generated images), `crop_judge_s` (crop extraction + "
                "Ours-VLM judging), `engine_swap_s` (detect-engine release + judge-engine "
                "load; only for the 32B detector + 8B judge pair, which cannot both hold "
                "memory on one 80 GiB card). `total_s` is all phases plus "
                "registry/aggregation; `load_s` is excluded from every phase.\n")
        f.write("- `peak_gpu_mib` from `nvidia-smi` polling; it is the max over the "
                "detector-engine and judge-engine phases.\n")
        f.write("- Request counts (`ref det req` / `gen det req` / `judge req`) record "
                "images detected or crop pairs judged, so the speedup is attributable: "
                "M1 issues one reference-detection request per pair, M2 one per unique "
                "reference, M3 zero (precomputed). `vlm calls` counts the actual vLLM "
                "`generate()` invocations — the batching metric — so batched variants "
                "can be compared with batch-1 M0 directly.\n\n")
        f.write("| variant | cache | det batch | vlm batch | ref det (s) | gen det (s) | "
                "crop judge (s) | engine swap (s) | total (s) | load (s) | peak GPU (MiB) | "
                "ref det req | gen det req | judge req | vlm calls | errors |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['variant']} | {r['cache_policy']} | {r['det_batch_size']} | "
                    f"{r['vlm_batch_size']} | {r['ref_detection_s']} | "
                    f"{r['gen_detection_s']} | {r['crop_judge_s']} | "
                    f"{r.get('engine_swap_s','')} | {r['total_s']} | "
                    f"{r['load_s']} | {r['peak_gpu_mib']} | "
                    f"{r.get('n_ref_detections','')} | "
                    f"{r.get('n_gen_detections','')} | "
                    f"{r.get('n_judge_requests','')} | "
                    f"{r.get('n_vlm_calls','')} | {r['errors']} |\n")
    with open(os.path.join(out_dir, f"table2_ablation_{st}.json"), "w") as f:
        json.dump({"meta": meta,
                   "pairs": [p["pair_id"] for p in (pairs or [])],
                   "rows": rows,
                   "results": {k: {kk: vv for kk, vv in v.items() if kk != "scores"}
                               for k, v in results.items()}}, f, indent=2)
    return st


# ==============================================================================
# 6. Experiment: Table 3 — reference reuse analysis
# ==============================================================================

def run_table3(args, pairs, out_dir):
    """M1 vs M2 over the fixed set of reuse compositions.

    The compositions are handed in as `pairs` (a list of pair lists); the
    average rubric item count per composition is recorded so the table can
    assert it stayed fixed."""
    rows = []
    # Table 3 measures two deployed MetMag variants. Both run by default; a
    # --variant list (e.g. `--variant M1`) restricts a rerun to one of them,
    # which is how a single missing row can be remeasured without paying for
    # the other column. The unfiltered column keeps its empty values, so the
    # output schema is unchanged.
    want = [v.strip() for v in (getattr(args, "variant", "") or "").split(",")
            if v.strip()]
    variants = [v for v in ("M1", "M2") if v in want] or ["M1", "M2"]
    for i, plist in enumerate(pairs):
        comp = args._reuse_comps[i]
        for variant in variants:
            actual = len(plist)
            spec = f"/{comp['pairs']} pairs" if actual != comp["pairs"] else ""
            log(f"=== [table3] comp {comp['unique_refs']} refs{spec}, {actual} pairs, "
                f"MetMag {variant} ===")
            r = MetMagRunner(args, variant=variant, gpu_index=args.gpu)
            entry = {"unique_refs": comp["unique_refs"], "variant": variant,
                     "pair_count": len(plist),
                     "distinct_refs": len(set(p["ref"] for p in plist)),
                     "phases": {}, "gpu": {}, "errors": [],
                     # Always named, even when the engine build fails, so a row
                     # that never scored still states its engine settings.
                     "impl": {"det_batch_size": args.det_batch_size,
                             "crop_batch_size": args.crop_batch_size}}
            try:
                with MeasuredPhase("load", args.gpu) as _ph:
                    r.load()
                    r._init_engine()
                entry["load_s"] = _ph.seconds
                entry["impl"].update(getattr(r, "engine_config", {}),
                                     det_batch_size=args.det_batch_size,
                                     crop_batch_size=args.crop_batch_size)
                scores, phases, gpu = r.run(plist)
                entry["phases"] = phases
                entry["gpu"] = gpu
                entry["impl"].update(getattr(r, "engine_config", {}))
            except Exception as e:
                entry["errors"].append(str(e))
            rows.append(entry)
            try:
                import torch, gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    return rows


def table3_rows(pairs_by_comp, results, rubric_item_counts, comps=None):
    rows = []
    comps = comps or REUSE_COMPOSITIONS
    for i, plist in enumerate(pairs_by_comp):
        comp = comps[i] if i < len(comps) else REUSE_COMPOSITIONS[i]
        row = {"unique_refs": comp["unique_refs"], "pairs": len(plist),
               "rubric_items": rubric_item_counts[i]}
        for variant in ("M1", "M2"):
            e = next((r for r in results
                      if r["unique_refs"] == comp["unique_refs"]
                      and r["variant"] == variant), None)
            # `phases` is `{}` both when the variant was filtered out (never
            # ran) and when it ran but failed, so every column is still emitted
            # and the CSV header / md tables keep the shape of a full run.
            phases = (e or {}).get("phases") or {}
            impl = (e or {}).get("impl") or {}
            row[f"{variant}_distinct_refs"] = (e or {}).get("distinct_refs", "")
            row[f"{variant}_total_s"] = phases.get("total_s", "")
            row[f"{variant}_ref_s"] = phases.get("ref_detection_s", "")
            row[f"{variant}_gen_s"] = phases.get("gen_detection_s", "")
            row[f"{variant}_judge_s"] = phases.get("crop_judge_s", "")
            row[f"{variant}_swap_s"] = phases.get("engine_swap_s", 0.0)
            row[f"{variant}_ref_reqs"] = phases.get("n_ref_detections", "")
            row[f"{variant}_gen_reqs"] = phases.get("n_gen_detections", "")
            row[f"{variant}_judge_reqs"] = phases.get("n_judge_requests", "")
            # Engine setting that produced this variant's numbers. Recorded per
            # row so an artifact (and the paper) states which prefix-caching
            # regime each measurement used: "on", "off", or "default" when the
            # run did not pin it. JSON-only — the CSV columns are unchanged.
            val = impl.get("prefix_caching_ab")
            row[f"{variant}_prefix_caching"] = (
                "on" if val is True else "off" if val is False else "default")
        if isinstance(row.get("M1_total_s"), float) and isinstance(row.get("M2_total_s"), float):
            row["speedup"] = round(row["M1_total_s"] / row["M2_total_s"], 2) \
                if row["M2_total_s"] else ""
        else:
            row["speedup"] = ""
        rows.append(row)
    return rows


def write_table3(rows, meta, out_dir, pairs_by_comp=None, results=None):
    st = stamp()
    keys = ["unique_refs", "pairs", "rubric_items", "M1_distinct_refs",
            "M1_total_s", "M1_ref_s", "M1_gen_s", "M1_judge_s", "M1_swap_s",
            "M1_ref_reqs", "M1_gen_reqs", "M1_judge_reqs",
            "M2_distinct_refs", "M2_total_s", "M2_ref_s",
            "M2_gen_s", "M2_judge_s", "M2_swap_s", "M2_ref_reqs", "M2_gen_reqs",
            "M2_judge_reqs", "speedup"]
    with open(os.path.join(out_dir, f"table3_reference_reuse_{st}.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(out_dir, f"table3_reference_reuse_{st}.md"), "w") as f:
        f.write("# Table 3 — Reference reuse analysis (MetMag, M1 vs M2)\n\n")
        comps = meta.get("comps") or REUSE_COMPOSITIONS
        ref_list = "/".join(str(c["unique_refs"]) for c in comps)
        f.write(f"- Every row: {meta['pairs_per_comp']} (reference, generated) pairs; "
                f"only the number of distinct reference images changes ({ref_list}). "
                f"Average rubric items per pair is held fixed across rows and "
                f"reported in `rubric_items`.\n")
        f.write("- M1 = batched detection, no in-run reference reuse. "
                "M2 = batched + in-run reference-detection reuse. "
                "`speedup` = M1 total / M2 total.\n")
        f.write("- `swap` = detector-engine release + judge-engine load, charged "
                "once inside `total_s` for both variants (the 32B detector and the "
                "8B judge cannot both hold memory on one 80 GiB card).\n\n")
        for variant, label in (("M1", "M1 — no reference reuse"),
                               ("M2", "M2 — in-run reference reuse")):
            f.write(f"#### {label}\n\n")
            f.write("| unique refs | pairs | distinct refs | rubric items | "
                    "total (s) | ref det (s) | ref det req | gen det (s) | "
                    "gen det req | judge (s) | judge req | swap (s) |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r['unique_refs']} | {r['pairs']} | "
                        f"{r.get(f'{variant}_distinct_refs','')} | "
                        f"{r['rubric_items']} | {r.get(f'{variant}_total_s','')} | "
                        f"{r.get(f'{variant}_ref_s','')} | "
                        f"{r.get(f'{variant}_ref_reqs','')} | "
                        f"{r.get(f'{variant}_gen_s','')} | "
                        f"{r.get(f'{variant}_gen_reqs','')} | "
                        f"{r.get(f'{variant}_judge_s','')} | "
                        f"{r.get(f'{variant}_judge_reqs','')} | "
                        f"{r.get(f'{variant}_swap_s','')} |\n")
            f.write("\n")
        f.write("### Speedup (M1 total / M2 total)\n\n")
        f.write("| unique refs | pairs | rubric items | M1 total (s) | M2 total (s) | speedup |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['unique_refs']} | {r['pairs']} | {r['rubric_items']} | "
                    f"{r.get('M1_total_s','')} | {r.get('M2_total_s','')} | "
                    f"{r.get('speedup','')} |\n")
    with open(os.path.join(out_dir, f"table3_reference_reuse_{st}.json"), "w") as f:
        # `results` carries each run's full entry, including the resolved
        # detector-engine config (`impl`, with `prefix_caching_ab`), so an
        # artifact states the engine setting that produced its numbers.
        payload = {"meta": meta,
                   "pairs": [[p["pair_id"] for p in pl]
                             for pl in (pairs_by_comp or [])],
                   "rows": rows}
        if results is not None:
            payload["results"] = results
        json.dump(payload, f, indent=2)
    return st


def average_rubric_items(pairs_by_comp, rubrics_dir):
    """Mean rubric-item count per pair for each reuse composition.

    Table 3 requires this to stay fixed across the six compositions; report it
    so the table can show (and a reader can verify) that it did."""
    rubrics_map = _load_rubrics_map(rubrics_dir) if rubrics_dir else {}
    counts = []
    for plist in pairs_by_comp:
        if not plist:
            counts.append(0.0)
            continue
        total = 0
        for p in plist:
            rubrics = (rubrics_map.get(f"{p['stratum']}/{p['subject']}")
                       or rubrics_map.get(p["subject"]) or [{"title": "main object"}])
            total += len(rubrics)
        counts.append(round(total / len(plist), 2))
    return counts


# ==============================================================================
# 7. Main
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Whole-benchmark runtime + peak GPU memory benchmark "
                    "(Table 1/2/3) for the SDG evaluation pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", choices=["table1", "table2", "table3"], default="table1")
    p.add_argument("--methods", type=str, default="all",
                   help="table1: comma list from "
                        "clip,dino,dreambench_pp,viescore,keypoint,metmag")
    p.add_argument("--variant", type=str, default="M0,M1,M2,M3",
                   help="table2: comma list from M0,M1,M2,M3; "
                        "table3: comma list from M1,M2 (both by default)")
    p.add_argument("--samples_dir", type=str,
                   default=os.path.join(ROOT, "samples", "amzn", "original"))
    p.add_argument("--n_pairs", type=int, default=643,
                   help="Pairs to evaluate (643 = the whole samples/amzn/original pool)")
    p.add_argument("--smoke", type=int, default=None,
                   help="Use only N pairs per run and skip plotting (sanity check)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_per_subject", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--manifest", type=str, default="",
                   help="manifest path; default logs/benchmark/runtime-full/manifest_<task>.json")
    p.add_argument("--manifest_only", action="store_true",
                   help="Build/print the pair manifest and exit (no models)")
    p.add_argument("--out_dir", type=str, default=DEFAULT_OUT)
    p.add_argument("--gpu", type=int, default=0, help="GPU index to run on")
    p.add_argument("--gpu_mem_interval", type=float, default=0.2,
                   help="nvidia-smi polling interval in seconds")
    # VLM / MetMag knobs — all production defaults.
    p.add_argument("--vlm_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct",
                   help="Backbone for DreamBench++ / VIEScore")
    p.add_argument("--detector_model", type=str, default="Qwen/Qwen3-VL-32B-Instruct")
    p.add_argument("--judge_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=1, choices=[1],
                   help="Pinned to 1: no tensor parallelism in this benchmark")
    p.add_argument("--vlm_batch_size", type=int, default=8)
    p.add_argument("--det_batch_size", type=int, default=32)
    p.add_argument("--det_vllm_chunk_size", type=int, default=1024)
    p.add_argument("--crop_batch_size", type=int, default=64)
    p.add_argument("--bbox_margin", type=float, default=0.15)
    p.add_argument("--min_crop_size", type=int, default=224)
    p.add_argument("--crop_upscale_factor", type=float, default=1.0)
    p.add_argument("--prompts_dir", type=str, default=os.path.join(ROOT, "prompts"))
    p.add_argument("--rubrics_dir", type=str, default=os.path.join(ROOT, "assets", "rubrics", "amzn"))
    p.add_argument("--og_export", type=str, default=os.path.join(ROOT, "models", "og_export"))
    p.add_argument("--sp_export", type=str, default=os.path.join(ROOT, "models", "sp_v6"))
    p.add_argument("--dino_export", type=str, default=os.path.join(ROOT, "models", "dinov2_vitb14_pretrain.pth"))
    p.add_argument("--cache_policy", choices=["cold", "cached"], default="cached",
                   help="In-run embedding / reference-detection reuse policy for table1")
    p.add_argument("--reference_cache", type=str, default="",
                   help="M3: path to a reference-detection cache written by an M2 run")
    p.add_argument("--emit_reference_cache", action="store_true",
                   help="M2: write the reference-detection cache to disk for a later M3 run")
    p.add_argument("--reuse_comps", type=str, default="",
                   help="table3: override compositions, e.g. 100:100,50:100 "
                        "(unique:pairs[:seed]; '70:100:45' pins seed 45)")
    p.add_argument("--detector_prefix_caching", type=str, default="",
                   choices=["on", "off", ""],
                   help="Detector engine vLLM prefix caching: 'on' forces "
                        "enable_prefix_caching=True, 'off' forces False, empty "
                        "keeps the engine default. Recorded per run in the "
                        "results JSON (prefix_caching_ab field).")
    return p.parse_args()


def main():
    args = parse_args()
    # Pin the GPU as the very first statement: CUDA_VISIBLE_DEVICES is only read
    # when a CUDA context is first created (vLLM does that on import/engine
    # build), so it must be set before anything imports torch or vllm. Without
    # this a standalone `--gpu 1` run would put its engine on device 0 while the
    # nvidia-smi poller watched physical GPU 1 — mismatched numbers.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    _RUBRICS_DIR_OVERRIDE[0] = args.rubrics_dir
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    global POLL_INTERVAL
    POLL_INTERVAL = args.gpu_mem_interval
    if args.methods.strip().lower() == "all":
        args.methods = ",".join(METHOD_NAMES)

    # ---- manifests ----
    if args.task in ("table1", "table2"):
        args.manifest = args.manifest or default_manifest_path(args.task, out_dir)
        data, path = build_pairs_manifest(args.task, args.n_pairs, args.seed,
                                           args.samples_dir, out_dir,
                                           max_per_subject=args.max_per_subject,
                                           manifest_path=args.manifest)
        meta = dict(data["meta"])
        pairs = data["pairs"]
        if args.manifest_only:
            for p in pairs[:10]:
                print(f"  {p['pair_id']}: {p['gen']}  (stratum={p['stratum']})")
            print(f"... total {len(pairs)} pair(s) in manifest at {path}")
            return
    elif args.task == "table3":
        # Table 3 fixes 100 pairs per composition, so --n_pairs only applies
        # when the user asked for something other than the per-task default.
        args._override_n_pairs = args.n_pairs != 643
        comps = list(REUSE_COMPOSITIONS)
        if args.reuse_comps:
            comps = []
            for tok in args.reuse_comps.split(","):
                parts = [int(x) for x in tok.split(":")]
                if len(parts) == 2:
                    # Backward compatible: 'unique:pairs' -> seed = 42 + index,
                    # which is how the full sweep numbered its compositions.
                    u, n = parts
                    seed = 42 + len(comps)
                elif len(parts) == 3:
                    # 'unique:pairs:seed' pins the composition seed, so a rerun
                    # can reproduce an existing row's exact pair set.
                    u, n, seed = parts
                else:
                    raise ValueError(f"--reuse_comps token {tok!r} must be "
                                     "unique_refs[:pairs[:seed]]")
                comps.append({"unique_refs": u, "pairs": n, "seed": seed})
        # Each composition carries its own pair count (all 100 by default), so
        # --n_pairs only overrides it when the user asks for a different total.
        pairs_by_comp, comp_meta = [], []
        for c in comps:
            n_comp_pairs = args.n_pairs if args._override_n_pairs else c["pairs"]
            # Manifest identity is (shape, seed): a rerun of a shape at a new
            # seed must never rebuild over the full sweep's pair set for that
            # shape. With no `--reuse_comps` the numbering is the full sweep's
            # own (`42 + index`), so its `reuse-<refs>-<pairs>.json` is the
            # right file. With `--reuse_comps` the seed may be anything, so the
            # legacy file is reused only when its recorded seed already matches
            # and a seed-suffixed file is written otherwise.
            tag = f"reuse-{c['unique_refs']}-{n_comp_pairs}"
            if args.reuse_comps:
                legacy = default_manifest_path(tag, out_dir)
                if os.path.exists(legacy):
                    with open(legacy) as _f:
                        if json.load(_f).get("meta", {}).get("seed") != c["seed"]:
                            tag = f"{tag}-s{c['seed']}"
            d, _ = build_pairs_manifest(tag,
                                        n_comp_pairs,
                                        c["seed"], args.samples_dir, out_dir,
                                        max_per_subject=1,
                                        unique_refs=min(c["unique_refs"], n_comp_pairs))
            pairs_by_comp.append(d["pairs"])
            comp_meta.append(d["meta"])
        args._reuse_comps = comps
        meta = {"tag": "reuse", "samples_dir": os.path.abspath(args.samples_dir),
                "seed": args.seed,
                "pairs_per_comp": len(pairs_by_comp[0]) if pairs_by_comp else 0,
                "comps": comps}
        if args.manifest_only:
            for c, pl in zip(comps, pairs_by_comp):
                print(f"  unique_refs={c['unique_refs']}: {len(pl)} pairs, "
                      f"{len(set(p['ref'] for p in pl))} distinct refs")
            return

    if args.smoke:
        if args.task in ("table1", "table2"):
            pairs = pairs[:args.smoke]
            log(f"[Smoke] Reduced to {len(pairs)} pairs.")
        else:
            pairs_by_comp = [pl[:args.smoke] for pl in pairs_by_comp]
            # The header reports what was actually measured, so recompute it
            # after (not before) the trim — otherwise it would claim 100 pairs
            # while the rows show 5.
            meta["pairs_per_comp"] = len(pairs_by_comp[0]) if pairs_by_comp else 0
            log(f"[Smoke] Reduced each composition to {args.smoke} pairs.")

    log(f"[Config] task={args.task} gpu={args.gpu} pairs="
        f"{len(pairs) if args.task != 'table3' else [len(p) for p in pairs_by_comp]} "
        f"poll={args.gpu_mem_interval}s tp={args.tensor_parallel_size}")

    # ---- execute ----
    if args.task == "table1":
        results = run_table1(args, pairs, out_dir)
        rows = summary_rows_table1(results, meta, len(pairs))
        st = write_table1(rows, results, meta, out_dir, pairs=pairs)
    elif args.task == "table2":
        results = run_table2(args, pairs, out_dir)
        rows = summary_rows_table2(results)
        st = write_table2(rows, results, meta, out_dir, pairs=pairs)
    else:
        rubric_counts = average_rubric_items(pairs_by_comp, args.rubrics_dir)
        results = run_table3(args, pairs_by_comp, out_dir)
        rows = table3_rows(pairs_by_comp, results, rubric_counts,
                           comps=args._reuse_comps)
        st = write_table3(rows, meta, out_dir, pairs_by_comp=pairs_by_comp,
                          results={str(i): {kk: vv for kk, vv in r.items()
                                            if kk != "scores"}
                                   for i, r in enumerate(results)})

    log(f"[Done] task={args.task} -> {out_dir}/<table>_{st}.json/.csv/.md")


if __name__ == "__main__":
    main()
