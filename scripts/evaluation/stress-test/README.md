# Errorwise BBox

사람 3명이 모두 정상으로 판정한 **89장(bbox 1,264개)**에 오류를 일부러 넣은 bbox 파일입니다.

## 파일

| 폴더 | 파일 | 내용 |
|---|---|---|
| `.` | `original.json` | 원본 그대로 |
| `truncated/` | `iou_90` `iou_80` `iou_70` `iou_60` `iou_50` `iou_40` | 박스를 잘라 원본과의 IoU를 90~40%로 맞춤 |
| `too_wide/` | `plus_10` `plus_20` `plus_30` `plus_40` `plus_50` | 박스 면적을 10~50% 키움 |
| `missing/` | `drop_1` `drop_2` `drop_3` `drop_4` `drop_5` | 이미지마다 박스를 1~5개 삭제 |

- 형식은 원본 캐시와 같습니다: `{cache_key: [{"bbox": [y0, x0, y1, x1], "label", "description"}]}` (픽셀 좌표)
- 이미지 경로는 `images_index.csv`에 있습니다.

## 만든 방법

**Truncated**: 박스의 한 변(상·하·좌·우 중 하나)을 안쪽으로 잘라 IoU를 목표치에 맞췄습니다. 박스마다 자르는 변은 모든 수준에서 같습니다.

**Too wide**: 중심을 기준으로 면적이 원본의 1.1~1.5배가 되도록 키웠습니다. 이미지 밖으로 나가면 안쪽으로 밀어 넣습니다.

| 파일 | plus_10 | plus_20 | plus_30 | plus_40 | plus_50 |
|---|---|---|---|---|---|
| 원본과의 IoU | 0.91 | 0.83 | 0.77 | 0.71 | 0.67 |

**Missing**: 작고 세밀하고 중요한 박스부터 지웠습니다. 누적 방식이라 `drop_2`는 `drop_1`에서 지운 박스를 포함합니다.
1. 텍스트·로고 (브랜드명, 제품명, 용량 표기 등)
2. 작은 기능·장식 요소 (버튼, 다이얼, 아이콘, 보석 등)
3. 그 외 작은 부품

같은 순위 안에서는 작은 박스부터 지웁니다. 면적 10% 이상이거나 몸체·배경 같은 구조적 박스는 지우지 않습니다. 이미지별로 지운 박스는 `missing/drop_ranking.csv`에 있습니다.

## 다시 만들기

```bash
python3 scripts/build_errorwise_bbox.py   # 시드 42 고정, 같은 결과가 나옵니다
```

## Crop-content stress (SDG 크롭 내용 왜곡)

위 17개 조건은 bbox **좌표**를 망가뜨리는 조건입니다. 아래 6개 조건은 좌표는 그대로 두고
**잘라낸 SDG(생성 이미지) 크롭의 내용**만 망가뜨립니다 (`occl-side-*`, `contrast-*`).

| slug | family | 설명 |
|---|---|---|
| `occl-side-10` `occl-side-30` `occl-side-50` | side-anchored occlusion | 매칭된 bbox 영역 위에 검은 직사각형을 그어 bbox **면적의 pct%**를 가림 |
| `contrast-80` `contrast-60` `contrast-40` | photometric degradation | PIL `ImageEnhance.Contrast`, factor = pct/100 (예: `contrast-80` → 0.8), **크롭 전체**에 적용 |

- **범위**: SDG(생성 이미지) 크롭에만 적용됩니다. 참조 크롭은 그대로입니다. 러너는
  `--crop_perturb <cond> --crop_perturb_target sdg`를 넘기고, 평가기의
  `--crop_perturb_target {ref,sdg,both}` 플래그로 방향을 바꿀 수 있습니다.
  기본 러너는 이 6개 조건을 original 런그에서만 돌립니다(single-axis sweep).
  크롭 축 자체를 노이즈 래더 전체에서 측정하려면 러너에 `--crop_all_rungs`를
  추가합니다(6 조건 × 3 런그 = 18 잡). 그러면 `run_condition_rank_alignment.py`에
  `--conditions`로 이 조건들을 명시적으로 넘겨 래더 전체의 Pairwise Accuracy /
  AUC_z을 계산할 수 있습니다.
- **occlusion geometry**: bbox의 한 변에 붙어 안쪽으로 들어오는 strip. `left`/`right`이면
  폭 = bbox 폭의 pct% x bbox 전체 높이, `top`/`bottom`이면 높이 = bbox 높이의 pct% x bbox 전체
  폭. strip은 항상 bbox 안에 있고, 좌표는 크롱 공간의 정수 픽셀로 반올림됩니다. 어느 변을
  고를지는 (이미지 경로, 루브릭 제목, bbox)마다 md5 시드로 고정되므로 전역 RNG를 쓰지 않고
  실행마다 같은 면이 선택됩니다. 너비·높이 0인 퇴화 bbox는 occlusion을 건너뛰고
  photometric은 그대로 적용합니다.
- **캐시 재사용**: 이 6개 조건은 `cache_<cond>.json`을 만들지 않습니다. 박스가 흔들리지 않으므로
  `cache_original.json`을 그대로 쓰고 32B detector는 로드되지 않습니다.
- **spec 문법**: `--crop_perturb <spec>` 에는 spec 하나만 줍니다
  (`occl-side-<pct>` \| `contrast-<pct>`, pct는 양의 정수). 기본값은 빈
  문자열(꺼짐)으로, 플래그가 없으면 출력·메타데이터가 종전과 동일합니다.
- **미리보기**: CPU 전용 contact sheet 렌더러로 확인합니다 (모델/GPU 로드 없음).
  기본값은 SDG 크롭(`--side sdg`, `--rung`로 런그 선택)이고 `--side ref`로 참조 크롭 뷰도
  볼 수 있습니다.

```bash
.venv-vllm/bin/python scripts/evaluation/stress-test/preview_crop_perturbations.py \
    --num_asins 5 --conditions occl-side-30 contrast-80 --seed 42
# -> outputs/bbox_crop_eval/stress-test/crop_perturb_previews/<cond>/contact_sheet_<cond>.png
```

## Spatial-relation patch-overlay experiment

`build_spatial_patch_swap.py` creates controlled **reference vs. perturbed-reference** pairs by
overlaying each of two small, non-overlapping fine-only target patches onto the center of the other
target bbox. Patches come from the clean image and keep their native pixel dimensions; source pixels
are not removed, and a patch may only partially cover or extend beyond its destination bbox. The
builder leaves original files untouched and writes `pairs.json`, an overlay-coordinate manifest,
and a `run_config.json` input fingerprint. Use `--reuse-existing` only for a completed cache whose
placement mode, options, and bbox-cache SHA-256 match.

First make sure the cache was generated using `assets/rubrics/amzn-fine`, so its cache keys and box
labels match the fine rubric titles:

```bash
RUN_DIR="/dataset/woosung/Dreambench-Meticulous/outputs/spatial-patch-overlay-p25-50_2026-11-15"
.venv-build-dataset/bin/python scripts/evaluation/stress-test/build_spatial_patch_swap.py \
  --ref-dir /dataset/woosung/Dreambench-Meticulous/assets/data/amzn \
  --rubrics-dir /dataset/woosung/Dreambench-Meticulous/assets/rubrics/amzn-fine \
  --bbox-cache /dataset/woosung/Dreambench-Meticulous/outputs/bbox_crop_fine_eval/amzn_distorted/flux-klein/bbox_detections_cache_fine.json \
  --output-dir "$RUN_DIR" --seed 42 --max-area-fraction 0.00384 --limit 50
```

To reuse these exact 50 generated images later, repeat the command with `--reuse-existing`; reuse is
rejected if the threshold, seed, placement mode, or bbox-cache fingerprint differs. To grow the set
in place (e.g. 50 -> 100 pairs), pass a larger `--limit` with `--extend-existing`: the deterministic
per-reference RNG keeps the existing prefix byte-identical, and the evaluator's `--skip_if_done`
then only detects and judges the newly appended pairs.

The fine-only size analysis found p25 bbox area fraction `0.00384` (0.384%) across 2,537 valid,
non-overlapping matched targets. The report includes histogram bins and quantiles; the p75 100-pair
set from the previous protocol remains archived separately for provenance. To regenerate the report:

```bash
.venv-build-dataset/bin/python scripts/evaluation/stress-test/analyze_spatial_bbox_sizes.py \
  --ref-dir /dataset/woosung/Dreambench-Meticulous/assets/data/amzn \
  --rubrics-dir /dataset/woosung/Dreambench-Meticulous/assets/rubrics/amzn-fine \
  --bbox-cache /dataset/woosung/Dreambench-Meticulous/outputs/bbox_crop_fine_eval/amzn_distorted/flux-klein/bbox_detections_cache_fine.json \
  --output-json /dataset/woosung/Dreambench-Meticulous/outputs/spatial-patch-swap-100_2026-11-15/bbox_size_distribution.json
```

Evaluate the same pairs in each mode. The runner uses **separate detection caches and result
directories**; this forces detections for both clean references and altered images in each mode.
It runs detection-only first, then judging in a second process so the 32B detector and 8B judge do
not have to reside on the GPU simultaneously. Existing completed judgements are skipped on reruns.

```bash
bash scripts/evaluation/stress-test/run_spatial_patch_swap_smoke.bash "$RUN_DIR"
```

Set `GPU_DEVICE`, `DATA_ROOT`, or `VLLM_PYTHON` in the environment to override the runner defaults.

Run CPU-only unit tests with:

```bash
.venv-build-dataset/bin/python -m unittest discover \
  -s scripts/evaluation/stress-test -p 'test_build_spatial_patch_swap.py' -v
```
