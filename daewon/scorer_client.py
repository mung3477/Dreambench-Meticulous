"""
Client side of scorer_worker.py: spawns the scorer in its own venv/GPU and talks JSON lines over pipes.
Stdlib only, so it can be imported from .venv-FLUX-Kontext.
"""
import os
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKER = Path(__file__).resolve().parent / "scorer_worker.py"
REPO_ROOT = Path(__file__).resolve().parents[1]


class BBoxCropScorer:
    def __init__(self, python: str, gpus: str, metric: str, rubrics_dir: str,
                 detector_model: str, judge_model: Optional[str], judge_prompt: str, backend: str,
                 gpu_memory_utilization: float, bbox_margin: float, min_crop_size: int,
                 det_batch_size: int, metric_batch_size: int):
        cmd = [python, str(WORKER), "--metric", metric, "--rubrics_dir", rubrics_dir,
               "--detector_model", detector_model, "--judge_prompt", judge_prompt, "--backend", backend,
               "--gpu_memory_utilization", str(gpu_memory_utilization), "--bbox_margin", str(bbox_margin),
               "--min_crop_size", str(min_crop_size), "--det_batch_size", str(det_batch_size),
               "--metric_batch_size", str(metric_batch_size)]
        if judge_model:
            cmd += ["--judge_model", judge_model]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
        # Don't leak the sampler venv into the scorer venv.
        for k in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        print(f"[Scorer] starting worker (metric={metric}, GPUs={gpus}) with {python}")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1, env=env, cwd=str(REPO_ROOT))
        msg = self._recv()
        if not msg.get("ready"):
            raise RuntimeError(f"Scorer failed to start: {msg.get('error')}")
        print("[Scorer] ready")

    def _recv(self) -> Dict[str, Any]:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Scorer process exited (code={self.proc.poll()}); see stderr above")
        return json.loads(line)

    def score(self, ref: str, category: str, asin: str, candidates: List[str],
              prompt: Optional[str] = None) -> Dict[str, Any]:
        req = {"ref": os.path.abspath(ref), "category": category, "asin": asin, "prompt": prompt or "",
               "candidates": [os.path.abspath(c) for c in candidates]}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp = self._recv()
        if "error" in resp:
            raise RuntimeError(f"Scorer error: {resp['error']}")
        return resp

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=60)
            except Exception:
                self.proc.kill()
