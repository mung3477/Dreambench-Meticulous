# Installing the DuGuang OCR (seglink++ ONNX) engine — as done on the H100 host

`eval_ocr.py` expects the engine at **`<repo-root>/models/duguang-ocr-onnx/`**
(`REPO_ROOT` = two levels up from `scripts/evaluation/`, i.e. the repo root).
It imports `from dgocr.dgocr import DGOCR` after `sys.path.insert(0, models_dir)`.

This is exactly how it was set up on the 8×H100 host (`.venv-ocr`, Python 3.11).

## Fast route — HF snapshot (recommended)

A byte-identical snapshot of the patched engine + weights (163 MB) is on the
Hugging Face Hub:

```bash
pip install -U huggingface_hub
hf download mung3477/duguang-ocr-onnx-seglink-base --local-dir models/duguang-ocr-onnx
```

Then jump to Step 4 (environment) and Step 5 (GPU check). The steps below are
the from-scratch route (useful if you prefer building it yourself or the Hub is
unreachable from your network).

## Step 1 — Clone the engine code

```bash
git clone https://github.com/luckycucu/duguang-ocr-onnx.git models/duguang-ocr-onnx
cd models/duguang-ocr-onnx
git checkout f28ed49   # commit the H100 host used (2025-11-22, "Update README.md")
```

> Note: the repo's own `.gitignore` excludes `models/`, so the weight files are
> NOT in git — you must download them in Step 3.

## Step 2 — Apply our local batch fix (REQUIRED)

`duguang-det-seglink-batchfix.patch` (included in this bundle) fixes a batch
bug in `dgocr/det_seglink.py`: upstream **aborts the whole batch** as soon as
one image has no detected text (`return {"polygons": []}`), while the patched
version appends an empty polygon list for that image and **continues decoding
the rest of the batch**. Our reference sets contain many text-free images, so
without this patch batch OCR silently drops/mislabels everything after the
first empty image.

```bash
cd models/duguang-ocr-onnx
git apply <repo-root>/engine-setup/duguang-det-seglink-batchfix.patch
# (patch generated against commit f28ed49; if it fails, the manual change is:
#  in SegLinkOCRDetection batch loop, replace the early `return {"polygons": []}`
#  with `res_list.append([]); continue`)
```

## Step 3 — Download the base_seglink++ weights (~151 MB)

`eval_ocr.py` uses the **base_seglink++** pair. Two options:

**Option A (fast, what we effectively used): ModelScope v2 repo**

```bash
pip install modelscope
modelscope download --model mscoder/duguang-ocr-onnx-v2 --local_dir models/duguang-ocr-onnx/models
```

**Option B: original DAMO models from ModelScope**

- rec: https://modelscope.cn/models/iic/cv_convnextTiny_ocr-recognition-general_damo/summary  (73.2 MB)
- det: https://modelscope.cn/models/iic/cv_resnet18_ocr-detection-line-level_damo/summary    (78 MB)

### Required final layout

```
models/duguang-ocr-onnx/models/base_seglink++/
├── detection_model_general/
│   └── model_1024x1024.onnx          ← eval_ocr.py hardcodes the 1024×1024 det variant
└── recognition_model_general/
    ├── configuration.json
    ├── model.onnx
    └── vocab.txt
```

⚠️ The upstream demo defaults to `model_512x512.onnx` with `img_size=512`, but
`eval_ocr.py` calls `DGOCR(..., img_size=1024)` with
`detection_model_general/model_1024x1024.onnx`. Make sure the **1024x1024**
det file exists (the v2 ModelScope repo ships multiple sizes; if you only got
512×512, grab the 1024×1024 variant).

## Step 4 — Python environment (verified working versions)

Our `.venv-ocr` (Python 3.11.16):

```
onnxruntime-gpu   1.31.1   (providers: CUDAExecutionProvider, TensorrtExecutionProvider, CPU)
opencv-python     4.11.0.86
levenshtein       0.27.5
numpy             2.4.6
pillow            13.0.0
pyclipper         1.4.0
shapely           2.2.0
tqdm              4.70.1
```

Quick recreate with uv (A100 = sm_80, CUDA 12 wheels are fine):

```bash
uv venv .venv-ocr --python 3.11
uv pip install --python .venv-ocr/bin/python \
  onnxruntime-gpu==1.31.1 opencv-python==4.11.0.86 levenshtein==0.27.5 \
  numpy pillow pyclipper shapely tqdm
```

The upstream repo's own `requirements_gpu.txt` (onnxruntime-gpu 1.20.1, numpy
1.26.3, …) also works on CPU; the versions above are what actually ran our
experiments. `easyocr`/`tesserocr` from other requirements files are NOT needed.

## Step 5 — GPU provider check

`eval_ocr.py::_try_enable_gpu()` needs `libcudnn.so.9` on the loader path. It
looks in `$CUDNN_LIB_DIR` first, then a hardcoded `.venv-vllm` path (H100-host
specific — ignore it on A100). Set:

```bash
export CUDNN_LIB_DIR=<venv>/lib/python3.11/site-packages/nvidia/cudnn/lib
```

(onnxruntime-gpu wheels pull in `nvidia-cudnn-cu12`, which contains it). If
`CUDAExecutionProvider` can't engage, `eval_ocr.py` prints a warning and falls
back to CPU — it never fails hard.

## Step 6 — Smoke test

```bash
<venv>/bin/python - <<'EOF'
import sys
sys.path.insert(0, "models/duguang-ocr-onnx")
from dgocr.dgocr import DGOCR
base = "models/duguang-ocr-onnx/models/base_seglink++"
ocr = DGOCR(f"{base}/recognition_model_general",
            f"{base}/detection_model_general/model_1024x1024.onnx",
            img_size=1024, model_type="seglink", device="cpu", cpu_thread_num=4)
print("engine OK")
EOF
```

Then re-run the bundle's cached results path, e.g.:

```bash
python scripts/evaluation/eval_ocr.py --help   # check flags
# re-OCR a set: point --ocr_cache_dir at rating/ocr_cache (already shipped in
# this bundle, so with --skip_existing existing images are never re-OCR'd)
```