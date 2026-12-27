# Inference-time search baselines (Qwen-Image-Edit-2511)

Ma et al., *Scaling Inference Time Compute for Diffusion Models* (CVPR'25)의 두 search 알고리즘.
- `best_of_n.py`: Random Search (Best-of-N)
- `zero_order.py`: Zero-Order Search (initial noise optimization)

verifier는 `scripts/evaluation/evaluate_bbox-crop_efficient.py`의 bbox-crop 점수입니다.

```
sampler (.venv-FLUX-Kontext, GPU0) ──JSON lines──> scorer_worker.py (--scorer_python venv, GPU --scorer_gpus)
  Qwen-Image-Edit-2511                               VLM bbox detection + rubric crops + metric (eval 코드 재사용)
```

## 사용법

```bash
# Best-of-16, metric=ours, 10 targets -> 160 generations
.venv-FLUX-Kontext/bin/python daewon/best_of_n.py \
    -c raw_meta_Grocery_and_Gourmet_Food --max_targets 10 \
    --metric ours --n 16 \
    --samples_dir samples/daewon/qwen-edit_bon16_ours

# Zero-Order, 같은 budget (1 pivot + 4 neighbors x 4 rounds = 16)
.venv-FLUX-Kontext/bin/python daewon/zero_order.py \
    -c raw_meta_Grocery_and_Gourmet_Food --max_targets 10 \
    --metric ours --n 16 --zo_neighbors 4 --zo_threshold 0.95 \
    --samples_dir samples/daewon/qwen-edit_zo16_ours

# --metric 생략: search 없이 target당 --num_outputs 장만 plain sampling
.venv-FLUX-Kontext/bin/python daewon/best_of_n.py -c raw_meta_Grocery_and_Gourmet_Food --max_targets 10 \
    --samples_dir samples/daewon/qwen-edit_plain
```

```bash
# metric 여러 개: 후보 n장을 한 번만 생성 -> 모든 metric으로 채점 -> metric별 best + plain(0번 후보) 저장
.venv-FLUX-Kontext/bin/python daewon/best_of_n.py -c raw_meta_Baby_Products -a B07YJKWTYW \
    --variation variation_1.jpg --num_outputs 4 --n 8 --metadata_filename metadata.json \
    --metric ours dino dino_global --samples_dir samples/daewon/multi3_oldprompt
# -> <samples_dir>/{plain,ours,dino,dino_global}/<category>/<asin>/variation_1_o{k}.jpg
.venv-FLUX-Kontext/bin/python daewon/visualize_multi.py --samples_dir samples/daewon/multi3_oldprompt \
    -c raw_meta_Baby_Products -a B07YJKWTYW --out fig.jpg
```

- `dino_global`: bbox/crop 없이 이미지 전체를 DINOv2-base CLS cosine으로 비교합니다(`scripts/evaluation/eval_dino.py`와 같음)
- metric을 여러 개 주면 bbox 검출은 한 번만 하고 crop metric끼리 crop을 공유합니다
- multi-metric은 `best_of_n.py` 전용입니다. zero-order는 pivot을 metric 하나로 움직이므로 하나만 받습니다
- 총 생성 수: `targets x num_outputs x n` (`--metric`가 없으면 `x 1`)
- target 선택: `-c`(category), `-a`(ASIN), `--variation`, `--max_targets`
- seed 규칙: output k는 `seed + k*n`부터 seed를 씁니다.
  - BoN의 0번 후보와 ZO의 첫 pivot은 plain sampling과 같은 noise입니다. 그래서 `first_score`가 search 없이 뽑은 baseline 점수입니다.
  - plain 모드는 `seed + k`를 씁니다.
- 각 설정의 기본값:
  - `--seed 12`, 40 steps, cfg 4.0, 1024²로, 기존 sampler와 같습니다. `seed=s`로 뽑은 결과는 `qwen-image-edit_seed_study.py`의 seed s와 같은 noise입니다.
  - ZO의 neighbor는 pivot과 norm이 같고 cosine이 `--zo_threshold`인 noise입니다. 공식 코드의 sphere neighborhood 방식입니다.
  - pivot은 best neighbor가 pivot보다 나을 때만 이동합니다.

## 출력

```
<samples_dir>/<category>/<asin>/variation_N.jpg        # 선택된 최종 이미지 (eval의 --sdg_dir로 바로 사용)
                               reference.jpg, gt_variation_N.jpg, variation_N.txt
<samples_dir>_search/<category>/<asin>/variation_N/    # 후보 이미지 + search_log.json
<samples_dir>_search/run_config_<timestamp>.json
```

- `search_log.json`에 들어가는 것: 후보별 점수, rubric별 점수/status, best/first score, ZO의 라운드별 pivot score
- `--num_outputs > 1`이면 파일명이 `variation_N_o{k}.jpg`가 됩니다.
- `--no_keep_candidates`를 주면 후보 이미지는 지우고 로그만 남깁니다.

## Scorer venv / 주의

- 기본 `--scorer_python`은 `.venv-vllm/bin/python` (vLLM backend). `.venv-niihau-11112`는 vLLM이 없어 HF backend + judge 1쌍씩 순차라 느림
  - `ours` 기준 smoke test에서 후보 2장에 niihau 693s, `.venv-vllm` 148s였습니다.
- backend가 다르면 검출 결과가 조금 달라서 점수도 달라집니다.
  - 같은 이미지가 vLLM에서 0.767, HF에서 0.717이 나왔습니다.
  - 최종 평가를 돌릴 backend와 search verifier의 backend를 맞추는 게 좋습니다.
- 메모리:
  - GPU0: Qwen-Image-Edit 약 58GB
  - GPU1: Qwen3-VL-32B 약 66GB
  - `--gen_batch_size`(기본 1)는 VRAM 여유가 있을 때만 올리세요.
- `clip`은 niihau venv에서 실패합니다(torch 2.5.1 + `.bin` checkpoint). 기존 eval 스크립트도 같은 문제를 겪습니다.
- `dino`는 동작을 확인했습니다.
- 후보 검출 결과는 디스크에 캐시하지 않습니다. reference 검출은 프로세스 안 메모리에만 캐시합니다.
