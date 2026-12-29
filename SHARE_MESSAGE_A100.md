# Message to A100 side — OCR experiments handoff (2026-12-29)

Hi — here's everything for the OCR (DuGuang/seglink++ text-fidelity) experiments
from the Dreambench-Meticulous project (8×H100 host). Two channels:

## 1. Git — scripts, results, OCR cache, engine instructions (~8 MB)

```bash
git clone https://github.com/mung3477/Dreambench-Meticulous.git
```

What you'll find (all OCR-related):

- `scripts/evaluation/eval_ocr.py` — main OCR eval: word-level F1
  ("OCR (MARIO-Eval)", identical to microsoft/unilm textdiffuser
  `ocr_eval.py::get_p_r_acc`) + NED (AnyText ACC), with per-image OCR caching
  and a read_error mass-failure guard.
- `scripts/evaluation/utils/calculate_ocr_word_acc.py`,
  `scripts/evaluation/utils/calculate_textonly_alignment.py` — downstream
  aggregation / text-explicit-subset rank alignment.
- `rating/ocr_cache/` — raw DuGuang OCR output (439 reference images + all
  flux-klein variation sets; 0 read errors). With `--skip_existing`, nothing
  gets re-OCR'd.
- `rating/amzn_distorted/flux-klein/**/{ocr,ned}_results.json`,
  `*_details.json`, `ocr_word_acc_*` — computed metrics per condition
  (original + 4 noise levels × dino-adaptive masking), 643 entries each.
- `engine-setup/INSTALL_DUGUANG.md` + `engine-setup/duguang-det-seglink-batchfix.patch`
  — how the OCR engine was installed, and the **required** local patch
  (upstream aborts batch OCR on text-free images; our data is full of them).

## 2. Hugging Face — the 209 MB engine (patched code + weights)

Public repo, no gating: https://huggingface.co/mung3477/duguang-ocr-onnx-seglink-base

```bash
pip install -U huggingface_hub
hf download mung3477/duguang-ocr-onnx-seglink-base --local-dir models/duguang-ocr-onnx
```

Place it at `<repo-root>/models/duguang-ocr-onnx/` (that's the path
`eval_ocr.py` resolves automatically). The snapshot is byte-identical to what
produced our `rating/ocr_cache/` (upstream `luckycucu/duguang-ocr-onnx` @
`f28ed49` + the batchfix patch already applied; base_seglink++ weights,
**1024×1024 det variant** — don't substitute the 512×512 demo model).

## Environment (verified on our host)

Python 3.11.16, recreate with:

```bash
uv venv .venv-ocr --python 3.11
uv pip install --python .venv-ocr/bin/python \
  onnxruntime-gpu==1.31.1 opencv-python==4.11.0.86 levenshtein==0.27.5 \
  numpy pillow pyclipper shapely tqdm
```

GPU: `onnxruntime-gpu` needs `libcudnn.so.9` on the loader path — if not found
automatically, `export CUDNN_LIB_DIR=<venv>/lib/python3.11/site-packages/nvidia/cudnn/lib`.
A100 (sm_80) + CUDA 12 wheels are fine. `eval_ocr.py` falls back to CPU with a
warning if the CUDA provider can't engage — never fatal.

Note: several eval scripts default to absolute paths from the old host
(`/dataset/woosung/...`) — pass `--data_dir`, `--output_dir`, `--samples_dir`,
`--ocr_cache_dir` explicitly.

## Sanity check after setup

```bash
python - <<'EOF'
import json
c = json.load(open("rating/ocr_cache/amzn_references__duguang.json"))
errs = sum(1 for v in c.values() if v.get("read_error"))
print(f"reference cache: {len(c)} images, {errs} read_error")   # expect 439, 0
r = json.load(open("rating/amzn_distorted/flux-klein/original/ocr_results.json"))
print("ocr_results entries:", len(r))                            # expect 643
EOF
```

Engine smoke test (CPU, ~30 s to load):

```bash
.venv-ocr/bin/python - <<'EOF'
import sys; sys.path.insert(0, "models/duguang-ocr-onnx")
from dgocr.dgocr import DGOCR
base = "models/duguang-ocr-onnx/models/base_seglink++"
ocr = DGOCR(f"{base}/recognition_model_general",
            f"{base}/detection_model_general/model_1024x1024.onnx",
            img_size=1024, model_type="seglink", device="cpu", cpu_thread_num=4)
print("engine OK")
EOF
```

Ping me if anything doesn't line up. — Woosung