# Commercial DreamBench

본 프로젝트는 상업용 제품 이미지 도메인에서 텍스트-이미지 편집 및 생성(Text-to-Image Editing/Generation) 모델의 객체 보존(Subject Preservation) 및 구성적 이해(Compositional Subject Understanding) 성능을 평가하기 위한 벤치마크 평가 프레임워크입니다.

## AMZN distorted benchmark: finalized ver3

The default AMZN distorted / FLUX-Klein benchmark is **ver3**, with 356 retained sequences before scale-specific exclusions. Its four fragments are filtered independently and combined cumulatively:

| Version | Included fragments | Retained sequences |
| --- | --- | ---: |
| ver0 | Original: human-alignment ∩ admin-correct | 278 |
| ver1 | ver0 + reviewed first expansion (31) | 309 |
| ver2 | ver1 + reviewed second expansion (28) | 337 |
| ver3 | ver2 + reviewed third expansion (19) | 356 |

The human/admin snapshot contains 279 original sequences; one is also excluded by the preserved earlier whole-sequence filter. The third expansion generated 100 sequences; 99 were judged and 19 received `correct` verdicts, while the single unjudged sequence was excluded from the retained fragment. Existing per-scale exclusions are retained. Evaluations use the `original`, `0.625x`, and `0.25x` ladder steps; a sequence contributes comparisons only where the required scale scores remain available.

Use [`amzn_ver3_final_exclusions.json`](scripts/evaluation/filtering/amzn_ver3_final_exclusions.json) for ver3. The corresponding [ver0](scripts/evaluation/filtering/amzn_ver0_final_exclusions.json), [ver1](scripts/evaluation/filtering/amzn_ver1_final_exclusions.json), and [ver2](scripts/evaluation/filtering/amzn_ver2_final_exclusions.json) files support historical comparisons. The [final membership manifest](outputs/amzn-ver3-downstream_2027-01-01/final_filter_manifest.json) records the exact retained rating keys and filter hashes. No image datasets are included in these filter files or the manifest.

Pass the applicable file explicitly with `--exclude_file` to downstream calculators: not every calculator automatically reads the shared default. For example:

```bash
.venv-build-dataset/bin/python scripts/evaluation/utils/calculate_rank_alignment_with_sensitivity.py \
  --rating_dir rating/amzn_distorted/flux-klein \
  --data_dir assets/data/amzn --rubrics_dir assets/rubrics/amzn \
  --preset 3-step --exclude_file scripts/evaluation/filtering/amzn_ver3_final_exclusions.json \
  --output_dir outputs/amzn-ver3-alignment
```

[`build_amzn_final_filters.py`](scripts/evaluation/utils/build_amzn_final_filters.py) can rebuild the filters and manifest when the local canonical ratings, expansion indexes, review verdicts, and human/admin snapshot are available. It validates fragment membership and review coverage, warns on unjudged sequences, and excludes them from the retained fragment. Older 1,055-sequence ver2 summaries are superseded: they did not apply all three fragment filters.

---

## 📂 디렉토리 구조 및 역할

Git 저장소에 트래킹되는 주요 디렉토리 및 파일 구성과 각 기능은 다음과 같습니다.

### 1. [`assets/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/assets)
평가에 활용되는 데이터셋 통계 및 관련 리소스가 위치합니다. (대용량 이미지 데이터셋 및 평가 루브릭 JSON 파일은 아래 [데이터셋 다운로드 및 초기 설정](#-데이터셋-다운로드-및-초기-설정-dataset-setup) 안내에 따라 Hugging Face에서 다운로드하여 관리합니다.)
*   **[`data/amzn/dataset_stats.html`](file:///root/Desktop/workspace/woosung/commercial-dreambench/assets/data/amzn/dataset_stats.html)**: Amazon 제품 데이터셋 수집 현황 및 메타데이터 통계 시각화 리포트

### 2. [`prompts/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts)
VLM(Visual-Language Model) 및 LLM을 호출하여 루브릭 생성, 정합성 평가, 필터링을 수행할 때 사용하는 프롬프트 템플릿(텍스트 파일) 모음입니다.

*   **데이터 필터링 및 전처리**
    *   [`reference_filtering_instruction.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/reference_filtering_instruction.txt): 레퍼런스 제품 이미지 품질 및 적합성 필터링 지침 프롬프트
*   **루브릭(Rubrics) 생성용**
    *   [`user_prompt_generate_rubric.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_generate_rubric.txt): 기본 제품 식별 속성 기반 평가 루브릭 자동 생성 프롬프트
    *   [`user_prompt_generate_rubric_simple.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_generate_rubric_simple.txt): 간소화된 속성 중심 루브릭 생성 프롬프트
    *   [`user_prompt_generate_rubric_comprehensive.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_generate_rubric_comprehensive.txt): 상세 속성을 포괄하는 종합 루브릭 생성 프롬프트
    *   [`user_prompt_generate_rubric_comprehensive_bbox-titles.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_generate_rubric_comprehensive_bbox-titles.txt): 바운딩 박스(Bounding Box) 타이틀이 포함된 포괄적 루브릭 생성 프롬프트
    *   [`user_prompt_generate_rubric_comprehensive_bbox-titles-coarseNfine.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_generate_rubric_comprehensive_bbox-titles-coarseNfine.txt): Coarse(대분류) 및 Fine(소분류) 계층적 BBox 타이틀을 포함하는 루브릭 생성 프롬프트
*   **루브릭 기반 및 VLM 평가용**
    *   [`user_prompt_evaluate_with_rubric_original.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_evaluate_with_rubric_original.txt): 원본 루브릭 채점 기준 프롬프트
    *   [`user_prompt_evaluate_with_rubric_objective.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_evaluate_with_rubric_objective.txt): 객관식/정량적 판정 루브릭 평가 프롬프트
    *   [`user_prompt_evaluate_with_rubric_considering_generation_context.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_evaluate_with_rubric_considering_generation_context.txt): 편집/생성 맥락(컨텍스트)을 감안한 루브릭 평가 프롬프트
    *   [`user_prompt_evaluate_with_rubric_wo-importance_integer-scale.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_evaluate_with_rubric_wo-importance_integer-scale.txt): 속성별 중요도 가중치를 배제하고 정수 척도로 평가하는 루브릭 프롬프트
    *   [`user_prompt_evaluate_with_crops.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_evaluate_with_crops.txt): 피사체 크롭(Crop) 패치 기반 평가 프롬프트
    *   [`VIEScore_resemblance.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/VIEScore_resemblance.txt): VIEScore 기반 유사성(Resemblance) 측정 프롬프트
    *   [`gpt_prompt_subject_full.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/gpt_prompt_subject_full.txt) / [`user_prompt_subject_full.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/prompts/user_prompt_subject_full.txt): GPT 및 VLM 기반 피사체 전반 보존 평가 프롬프트

### 3. [`scripts/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts)
데이터 왜곡 합성, 이미지 생성(Sampling), 지표 평가(Evaluation), 이미지 유사도 측정 파이프라인을 구동하는 스크립트 모음입니다.

#### 1) 왜곡 생성 파이프라인 ([`scripts/distortion/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/distortion))
평가 지표의 분별력 및 랭킹 정합성을 검증하기 위해 레퍼런스 이미지에 제어된 왜곡을 주입하는 모듈입니다.
*   [`noise_denoise_one_step.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/distortion/noise_denoise_one_step.py): Stable Diffusion XL과 DDIMScheduler를 이용한 단일 스텝 노이즈-디노이즈(Noise-Denoise / FlowFixer 스타일) 왜곡 파이프라인
*   [`noise_denoise_amzn_variation_masked_batch.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/distortion/noise_denoise_amzn_variation_masked_batch.py): 마스크 기반으로 아마존 제품 변형 이미지에 배치 단위 왜곡을 주입하는 스크립트
*   [`lib/mask_dino_adaptive.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/distortion/lib/mask_dino_adaptive.py): DINO 특징 맵 기반 적응형 세그멘테이션 마스크 생성 라이브러리
*   *(참고: 의존성 패키지는 루트의 [`requirements_flowfixer.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_flowfixer.txt)를 참조합니다.)*

#### 2) 모델 샘플링 ([`scripts/sampling/amzn/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn))
다양한 생성/편집 모델을 통해 아마존 제품 레퍼런스로부터 변형 이미지를 생성하는 스크립트입니다.
*   **기본 모델 생성 스크립트**
    *   [`flux_kontext_generation.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/flux_kontext_generation.py): FLUX-Kontext 파이프라인 기반 이미지 생성
    *   [`flux-klein.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/flux-klein.py): FLUX-Klein 모델 기반 샘플 생성
    *   [`QWEN-Image-Edit_generation.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/QWEN-Image-Edit_generation.py): Qwen-Image-Edit 기반 편집 샘플 생성
    *   [`qwen-image.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/qwen-image.py): Qwen 이미지 생성 스크립트
    *   [`diptych_generation.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/diptych_generation.py): Diptych 프롬프팅 기법 기반 생성 스크립트
    *   [`sample_all_beauty_flux.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/sample_all_beauty_flux.py): Beauty 카테고리 전체에 대한 FLUX 일괄 생성 스크립트
*   **왜곡 주입 데이터 기반 생성 스크립트 (Distorted-SDG)**
    *   [`sample_distorted-SDG_flux-kontext.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/sample_distorted-SDG_flux-kontext.py): 왜곡 단계별 레퍼런스에 대한 FLUX-Kontext 샘플링
    *   [`sample_distorted-SDG_flux-klein.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/sample_distorted-SDG_flux-klein.py): 왜곡 단계별 레퍼런스에 대한 FLUX-Klein 샘플링
    *   [`sample_distorted-SDG_qwen-image-edit.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/sampling/amzn/sample_distorted-SDG_qwen-image-edit.py): 왜곡 단계별 레퍼런스에 대한 Qwen-Image-Edit 샘플링

#### 3) 평가 파이프라인 ([`scripts/evaluation/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation))
다양한 평가 메트릭을 산출하고 모델 성능 및 지표 간 정합성을 검증하는 모듈입니다.
*   **루브릭 생성**
    *   [`generate_rubrics.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/generate_rubrics.py): 로컬 VLM을 사용하여 레퍼런스 이미지 기반 루브릭 JSON 자동 생성
    *   [`generate_rubrics_efficient.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/generate_rubrics_efficient.py): 배치 및 효율적 파이프라인이 적용된 루브릭 생성 스크립트
*   **VLM 및 벤치마크 평가**
*   **루브릭 및 VLM 평가**
    *   [`evaluate_compositional.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/evaluate_compositional.py) / [`evaluate_compositional_efficient.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/evaluate_compositional_efficient.py): 제품의 구성적 요소(Compositional attributes)에 대한 심층 평가
    *   [`evaluate_bbox-crop_efficient.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/evaluate_bbox-crop_efficient.py): Bounding Box 패치 크롭 기반 고해상도 세부 속성 평가
    *   [`eval_dreambench_plus.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_dreambench_plus.py) / [`eval_dreambench_plus_efficient.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_dreambench_plus_efficient.py): DreamBench++ 기준 로컬 VLM 평가
    *   [`eval_viescore.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_viescore.py) / [`eval_viescore_efficient.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_viescore_efficient.py): VIEScore 프레임워크 기반 유사도 평가
    *   [`eval_qwen-reranker.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_qwen-reranker.py): Qwen3-VL-Reranker-2B를 활용한 레퍼런스-생성물 간 정합도 랭킹 평가
    *   [`eval_qwen_embedding.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_qwen_embedding.py): Qwen3-VL-Embedding-8B를 활용한 레퍼런스-생성물 간 임베딩 코사인 유사도 평가 ([`utils/qwen3_vl_embedding.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/utils/qwen3_vl_embedding.py): Qwen 공식 임베더 래퍼)
    *   [`eval_clip.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_clip.py): 생성 이미지 세트 간 CLIP 유사도 일괄 측정
    *   [`eval_dino.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_dino.py): 생성 이미지 세트 간 DINO 유사도 일괄 측정
    *   [`eval_consistency.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_consistency.py): 생성 결과물 간 일관성(Consistency) 측정
*   **키포인트 매칭 및 AKI (Absolute Keypoint Increase) 평가**
    *   [`eval_AKI.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_AKI.py): Google Research OmniGlue를 사용하여 레퍼런스 이미지와 생성 이미지 간의 대응 키포인트 수($N(M(I_{ref}, I_{gen}))$)를 추출 및 평가
    *   [`utils/calculate_aki.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/utils/calculate_aki.py): 사전 산출된 키포인트 매칭 결과(`keypoints_results.json`)를 바탕으로 모델 간 절대 키포인트 증가량(AKI) 및 키포인트 매칭 이득($K\_Gain$) 산출
*   **통계 분석 도구**
    *   [`utils/calculate_rank_alignment.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/utils/calculate_rank_alignment.py): 평가 지표별 Kendall's tau, Spearman rho, Pearson r 및 일치율(Concordance Rate)을 계산하여 랭킹 정합성을 분석하는 도구

#### 4) 이미지 유사도 ([`scripts/image-similarity/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/image-similarity))
*   [`CLIP.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/image-similarity/CLIP.py): CLIP 임베딩 추출 및 코사인 유사도 계산
*   [`DINO.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/image-similarity/DINO.py): DINOv2 임베딩 추출 및 유사도 계산
*   [`README.md`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/image-similarity/README.md): 임베딩 평가 환경 가이드

### 4. 환경별 의존성 요구사항 파일 (`requirements_*.txt`)
각 기능별로 최적화된 Python 패키지 의존성 파일 목록입니다.
*   [`requirements_build-dataset.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_build-dataset.txt): Amazon 제품 리뷰 데이터셋 다운로드 및 전처리 모듈용 패키지
*   [`requirements_amzn-filtering-ui.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_amzn-filtering-ui.txt): 데이터셋 필터링 및 검수 웹 UI(Flask 등) 구동용 패키지
*   [`requirements_flowfixer.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_flowfixer.txt): FlowFixer / SDXL 노이즈-디노이즈 왜곡 생성 및 DINO 적응형 마스크용 패키지
*   [`requirements_sample.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_sample.txt): 이미지 생성 모델(Diffusers, FLUX-Kontext, FLUX-Klein, Qwen 등) 샘플링 패키지
*   [`requirements_eval.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_eval.txt): VLM 추론, 루브릭 자동 생성 및 DreamBench++/구성성 평가용 패키지
*   [`requirements_qwen-rereanker.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_qwen-rereanker.txt): Qwen3-VL-Reranker-2B 기반 이미지 랭킹 평가용 패키지
*   [`requirements_qwen-embedding.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_qwen-embedding.txt): Qwen3-VL-Embedding-8B 기반 이미지 임베딩 유사도 평가용 패키지
*   [`requirements_vllm.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_vllm.txt): vLLM 기반 VLM/LLM 고속 대량 추론 환경용 패키지
*   [`requirements_clip-dino.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_clip-dino.txt): CLIP 및 DINOv2 백본 임베딩 유사도 측정 패키지

---

## 📥 데이터셋 다운로드 및 초기 설정 (Dataset Setup)

평가 및 실험에 사용되는 대용량 이미지 자산(`assets/`)과 데이터 파일은 Hugging Face Dataset 저장소([`mung3477/Dreambench-Meticulous`](https://huggingface.co/datasets/mung3477/Dreambench-Meticulous))를 통해 관리됩니다. 저장소 루트 디렉토리에서 고성능 전송 옵션(`HF_XET_HIGH_PERFORMANCE=1`)을 설정한 후 다운로드를 실행합니다.

```bash
# 저장소 루트(Dreambench-Meticulous/) 디렉토리에서 실행
HF_XET_HIGH_PERFORMANCE=1 hf download mung3477/Dreambench-Meticulous --local-dir . --repo-type=dataset
```

* **`HF_XET_HIGH_PERFORMANCE=1`**: 대용량 허브 파일 및 Xet 청크 다운로드 시 병렬 처리율 및 전송 성능을 극대화합니다.
* **`--local-dir .`**: 저장소 루트 디렉토리에 맞추어 `assets/` 및 하위 데이터 파일들이 기존 폴더 구조로 직접 병합(merge)됩니다.

---

## 🎯 OmniGlue 기반 키포인트 매칭 및 AKI 설정 가이드

키포인트 보존 평가 스크립트([`eval_AKI.py`](file:///root/Desktop/workspace/woosung/commercial-dreambench/scripts/evaluation/eval_AKI.py))는 Google Research의 **OmniGlue** 패키지와 사전 학습 가중치(`models/`)를 필요로 합니다.

### 1. 가상환경 및 OmniGlue 패키지 설치
OmniGlue 실행을 위해 격리된 `.venv-AKI` 가상환경을 구성하고 소스 코드를 editable(`-e`) 모드로 설치합니다.

```bash
# 1) 가상환경 생성 및 활성화
python3.10 -m venv .venv-AKI
source .venv-AKI/bin/activate

# 2) PyTorch 설치 (CUDA 12.1 호환 권장)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install tqdm numpy pillow matplotlib pandas einops timm

# 3) OmniGlue 레포지토리 클론 및 설치
git clone https://github.com/google-research/omniglue.git
cd omniglue
pip install -e .
cd ..
```

### 2. 사전 학습 모델 가중치 배치 (`models/`)
OmniGlue 키포인트 매칭은 **SuperPoint**, **DINOv2**, **OmniGlue** 세 가지 모델 체크포인트를 사용합니다. 저장소 루트의 [`models/`](file:///root/Desktop/workspace/woosung/commercial-dreambench/models) 디렉토리를 생성하고 아래 구조로 가중치 파일을 배치합니다:

```
commercial-dreambench/
└── models/
    ├── og_export/                      # OmniGlue 학습 가중치 디렉토리
    ├── sp_v6/                          # SuperPoint 체크포인트 디렉토리
    └── dinov2_vitb14_pretrain.pth      # DINOv2 ViT-B/14 사전학습 가중치 파일
```

> [!NOTE]
> * `eval_AKI.py` 실행 시 기본적으로 `./models/og_export`, `./models/sp_v6`, `./models/dinov2_vitb14_pretrain.pth` 경로를 탐색합니다.
> * 커스텀 경로에 배치한 경우 `--og_export`, `--sp_export`, `--dino_export` 인수를 통해 직접 지정할 수 있습니다.

### 3. 키포인트 평가 및 AKI 지표 산출 실행

#### 1) 생성 모델별 대응 키포인트 수 $N(M(I_{ref}, I_{gen}))$ 측정
```bash
# 가상환경 활성화
source .venv-AKI/bin/activate

# 평가 실행 (rating_dir 하위에 모델별 keypoints_results.json 생성)
python3 scripts/evaluation/eval_AKI.py \
    --samples_dir samples/ \
    --data_dir assets/data/amzn/ \
    --match_threshold 0.02 \
    --skip_if_done
```

#### 2) 모델 간 AKI 및 K_Gain 산출
```bash
# 기준 모델(baseline_model) 대비 타겟 모델(target_model) 간 비교
python3 scripts/evaluation/utils/calculate_aki.py \
    --rating_dir rating/ \
    --target_model proposed_model \
    --baseline_model baseline_model

# 전체 모델 간 All-pairs 비교 및 히트맵 매트릭스 시각화
python3 scripts/evaluation/utils/calculate_aki.py \
    --rating_dir rating/ \
    --all_pairs
```

---

## ⚙️ 개발 및 실행 환경 (가상환경)

본 프로젝트는 모델 및 라이브러리 간 CUDA/Torch 및 패키지 충돌을 방지하기 위해 작업 영역별로 분리된 가상환경(Virtual Environment)을 운용합니다.

| 가상환경 이름 | Python 버전 | 해당 요구사항 파일 | 주요 용도 및 설명 |
| :--- | :---: | :--- | :--- |
| **`.venv-build-dataset`** | **Python 3.12** (3.12.13) | [`requirements_build-dataset.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_build-dataset.txt) | Amazon 리뷰 데이터셋 수집 및 전처리 |
| **`.venv_visualizer`** | **Python 3.8 ~ 3.12** (3.8.10) | [`requirements_amzn-filtering-ui.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_amzn-filtering-ui.txt) | 데이터셋 필터링 웹 UI 구동 |
| **`.venv-flowfixer`** | **Python 3.8** (3.8.10) | [`requirements_flowfixer.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_flowfixer.txt) | FlowFixer / SDXL 1-step 왜곡 합성 및 마스킹 |
| **`.venv-FLUX-Kontext`** | **Python 3.12** (3.12.13) | [`requirements_sample.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_sample.txt) | FLUX-Kontext, FLUX-Klein, Qwen-Image-Edit 등 샘플링 |
| **`.venv-niihau-11112`** | **Python 3.12** (3.12.13) | [`requirements_eval.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_eval.txt) | Qwen-VL 기반 루브릭 생성, DreamBench++, VIEScore 등 평가 |
| **`.venv-qwen-reranker`**| **Python 3.10** (3.10.20) | [`requirements_qwen-rereanker.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_qwen-rereanker.txt) | Qwen3-VL-Reranker-2B 유사도 순위 평가 |
| **`.venv-qwen-reranker`**| **Python 3.10** (3.10.20) | [`requirements_qwen-embedding.txt`](file:///root/Desktop/workspace/woosung/commercial-dreambench/requirements_qwen-embedding.txt) | Qwen3-VL-Embedding-8B 임베딩 코사인 유사도 평가 (동일 환경 재사용 가능) |
| **`.venv-vllm`** | **Python 3.11** (3.11.15) | [`requirements_vllm.txt`](requirements_vllm.txt) | vLLM 기반 초고속 대량 추론 파이프라인 |
| **`.venv-AKI`** | **Python 3.10** | OmniGlue / SuperPoint / DINOv2 | OmniGlue 기반 레퍼런스-생성물 키포인트 매칭 및 AKI/K_Gain 평가 |
| *(CLIP/DINO 환경)* | **Python 3.11+** | [`requirements_clip-dino.txt`](requirements_clip-dino.txt) | CLIP 및 DINOv2 기반 임베딩 코사인 유사도 평가 (`TypeAlias` 지원 필요) |

> [!WARNING]
> **환경 호환성 유의 사항 (Host GPU, Driver & CUDA Compatibility)**:
> 호스트 시스템의 GPU 아키텍처(예: A100, H100 등), NVIDIA 드라이버 버전 및 호스트 CUDA/Toolkit 환경에 따라 `requirements_vllm.txt`에 명시된 패키지 의존성(특히 `torch`, `xformers`, `outlines`, `flashinfer`, `nvidia-*` CUDA 런타임 라이브러리)의 호환 버전이 달라질 수 있습니다. 다른 머신으로 이전하거나 환경을 재구축할 때는 호스트의 GPU 사양과 드라이버 버전에 맞춰 가상환경 패키지 구성을 유의하여 조정해야 합니다.

---

## 🖥️ 로컬 시스템 사양 및 인프라 구성 (System Specifications)

현재 구동 및 벤치마크 평가를 수행하는 로컬 서버의 핵심 하드웨어 및 드라이버 환경 사양입니다.

*   **GPU (Graphics Processing Unit)**:
    *   **모델**: **2 × NVIDIA A100 80GB PCIe**
    *   **총 GPU 장치 수**: 2개
    *   **VRAM**: 개당 80GB (총 160GB VRAM 지원)
*   **NVIDIA 드라이버 버전 (Driver Version)**: `580.173.02`
*   **드라이버 지원 CUDA 버전 (Supported CUDA)**: `CUDA 13.0`
*   **호스트 시스템 CUDA 컴파일러 (`nvcc`)**: `CUDA 11.2` (V11.2.152)
    *   *(참고: 각 가상환경의 PyTorch 패키지는 자체 내장된 CUDA 12.1 ~ 12.4 런타임 라이브러리를 바인딩하여 구동됩니다.)*
*   **운영체제 (OS)**: Ubuntu 20.04.2 LTS (Focal Fossa)
*   **리눅스 커널 (Kernel)**: `5.15.0-186-generic`
*   **CPU**: Intel(R) Xeon(R) Gold 6336Y CPU @ 2.40GHz

> [!NOTE]
> 이 절은 **이전 A100 서버** 기준 기록입니다. 현재 실험 서버는 **8× NVIDIA H100 80GB (HBM3), 드라이버 580.105.08, CUDA 13.0, Ubuntu 24.04.1 LTS** 머신이며, 이 머신의 로컬 아티팩트·캐시 지도는 아래 절을 참조하세요.

---

## 💾 H100 서버 로컬 아티팩트·캐시 지도 및 재현 가이드

이 저장소가 `/home/gpuuser/woosung/Dreambench-Meticulous`에 클론된 H100 서버 기준, **git 추적 제외(gitignore)된 대용량 산출물·캐시**의 위치와 생성 주체 지도입니다. 다른 서버(또는 다른 에이전트)에서 동일 실험을 이어서 하거나 재현할 때 이 절을 먼저 읽으세요.

### 1. 경로 개요

| 경로 | 역할 | 비고 |
|---|---|---|
| `/home/gpuuser/woosung/Dreambench-Meticulous` | git 저장소(코드) + 소규모 로컬 산출물 | `outputs/`(~2.5M), `rating/`(~32M, 2,233개 JSON), `logs/benchmark/runtime-full/`, `.venv-*` |
| `/dataset/woosung/Dreambench-Meticulous` | 대용량 데이터 루트 (~22G, **git 저장소 아님**) | 평가 스크립트들의 절대경로 기본값이 이 트리를 향함 |
| `/dataset/woosung/models` | 전 모델 가중치 | 저장소 루트의 `models` symbolic link가 이 경로를 가리킴 |
| `/dataset/woosung/Dreambench-plus` | DreamBench++ 원본/평가 데이터 | `scripts/evaluation/build_pairs_dreambench_plus.py --dataset_root` 기본값 |
| `/dataset/woosung/{hf_cache,hf_datasets,uv_cache}` | HF / uv 캐시 | 오프라인 재실행 시 재사용 |

### 2. `/dataset/woosung/Dreambench-Meticulous` (대용량 트리)

| 하위 경로 | 크기 | 내용 | 생성 주체 / 복원 방법 |
|---|---|---|---|
| `assets/data/amzn/` | (assets 전체 253M) | ASIN별 `reference.jpg` + `variation_*.jpg`, `category_keywords.json`, `dataset_stats.{json,html}` | 원본 데이터셋. **복원**: 위 Dataset Setup 절의 HF dataset 다운로드(`mung3477/Dreambench-Meticulous`) 또는 이 머신으로부터 rsync. 생성 코드는 이 저장소에 없음(`scripts/dataset-generation`은 gitignore 대상이며 현재 워크스페이스에도 부재) |
| `assets/rubrics/amzn{,-coarse,-fine}/` | 〃 | ASIN별 rubric JSON 3종 세트(coarse/fine/기본) | `scripts/evaluation/generate_rubrics_efficient.py` + `prompts/user_prompt_generate_rubric_comprehensive_bbox-titles{,-coarse,-fine}.txt`. ⚠️ 스크립트 기본 `--data_dir`가 구 머신 경로(`/root/Desktop/workspace/woosung/commercial-dreambench/assets/data/amzn`)이므로 실행 시 반드시 오버라이드 |
| `samples/amzn/<8종 모델>/` | ~3.6G | flux-klein, flux-kontext, GPT-image-2, qwen-image-edit, diptych, ominicontrol 및 `*_refined` 생성 결과 | `scripts/sampling/amzn/`의 생성 스크립트: `flux-klein.py`, `flux_kontext_generation.py`, `gpt_generation.py`, `QWEN-Image-Edit_generation.py`, `qwen-image.py`, `diptych_generation.py`, `download_ominicontrol.py`, `*_seed_study.py`, `sample_all_beauty_flux.py` |
| `samples/amzn_distorted/<flux-klein, flux-kontext, qwen-image-edit>/` | ~5.0G | 왜곡 SDG 샘플(`noised-*` 하위 디렉토리) | `scripts/sampling/amzn/sample_distorted-SDG_*.py` (원본 왜곡 생성: `scripts/distortion/noise_denoise_amzn_variation_masked_batch.py`) |
| `samples/amzn/{klein,kontext,qwenedit}_refined/` | ~1.5G | SubjectDPO 학습 후 refined 모델 샘플 | `scripts/sampling/amzn/SubjectDPO/` (서드파티 클론 — §4 참조, 로컬 미커밋 작업 포함) |
| `outputs/bbox_crop_eval/` | 11G | 메트릭별 평가 실행 결과(날짜 스탬프 디렉토리) + `stress-test/`, `stress-test-fullpool/flux-klein/cache_*.json`(17개 조건 캐시 + `cache_build_report.json`) | `scripts/evaluation/evaluate_bbox-crop_efficient.py`(`--output_dir` 기본값이 이 경로). stress 캐시: `scripts/evaluation/stress-test/build_stress_runtime_caches.py`, `build_fullpool_stress_caches.py` — 두 스크립트 모두 **REPO_ROOT 상대 경로**라서 실행.cwd에 따라 저장 위치가 갈릴 수 있음(현재는 이 트리에 존재) |
| `outputs/bbox_crop_{fine,coarse}_eval/`, `outputs/bbox_overlay_eval/` | 891M / 873M / 527M | fine·coarse·overlay 평가 실행 결과 | 같은 평가 스크립트의 변형 실행. fine 실행의 스냅샷이 저장소 루트 `bbox-crop-fine-eval.tar.gz`(400M, gitignore) |
| `outputs/{spatial-patch-swap*,sdg-spatial-swap*}_2026-11-15/` | ~1.3G | spatial patch swap 스트레스 실행 결과 | `scripts/evaluation/stress-test/build_spatial_patch_swap.py` 및 관련 analyze/run 스크립트 |
| `fineonly-rubrics.tar.gz` | 288K | `assets/rubrics/amzn-fine/` 아카이브 | - |

### 3. 저장소 루트의 gitignore된 로컬 산출물

*   `outputs/`: `human-agreed-stress_2026-11-16/`(pairacc CI, bootstrap config, rank alignment, localization), `crop-size-ladder-human-pool_2026-11-16/`, `crop-size-method-comparison_2026-11-16/`, `natural-occlusion-verifier-32b-conservative*` 실행 로그, `dreambench-plus_analysis/correlations_object_category.csv`, `bbox_crop_score_demo/`
*   `rating/` (2,233개 JSON): `amzn/`, `amzn_distorted/`, `dreambench-plus/`의 모델별 `*_results.json`, `ocr_cache/`(`scripts/evaluation/eval_ocr.py` 생성), `stress-test{,-fullpool}/`
*   `logs/benchmark/runtime-full/`: `bench_runtime_full.py`의 manifest/table JSON + `table2_ablation_*.md`(**md만 커밋됨**)
*   `.venv-*`: 환경별 가상환경(README 의존성 표 참조), `debug.log`

### 4. gitignore된 서드파티 클론 (로컬 전용 — push 되지 않음)

| 경로 | upstream @ 커밋 | 로컬 상태 |
|---|---|---|
| `omniglue/` | `google-research/omniglue` @ `4826503` | dirty 3개 파일 |
| `scripts/RL/SimpleTuner/` | `bghira/SimpleTuner` @ `3f8891ba` (blob:none partial clone) | clean |
| `scripts/sampling/amzn/SubjectDPO/` | `chaehunshin/SubjectDPO` @ `3fefac6` | **dirty 30개 + `dataset/` 2.9G — 미커밋 로컬 작업 포함. 서버 이관 시 rsync 필수** |

### 5. 캐시 재사용 요령

*   **평가 실행 재사용**: `evaluate_bbox-crop_efficient.py --cache_file <bbox_detections_cache.json> --skip_if_done` — detection 캐시는 `get_cache_key(이미지 경로, rubric title 목록)` 키의 JSON
*   **reference detection 사전 계산(M3)**: M2 실행의 `--emit_reference_cache` 산출물을 `_load_reference_cache`가 동일 키로 그대로 재사용
*   **stress 캐시**: `outputs/bbox_crop_eval/stress-test{,-fullpool}/flux-klein/cache_<cond>.json` — `build_*_caches.py`로 언제든 재생성 가능
*   **OCR 캐시**: `rating/ocr_cache/`
*   **경로 오버라이드 환경변수**: stress 계열 스크립트는 `STRESS_DATA_ROOT`(기본 `/dataset/woosung/Dreambench-Meticulous`), `preview_crop_perturbations.py`는 `DATA_ROOT`

### 6. 다른 서버에서 이어서 작업할 때 (체크리스트)

1.  **코드**: 이 git 저장소를 clone/pull (origin: `github.com/mung3477/Dreambench-Meticulous`)
2.  **데이터**: `/dataset/woosung/Dreambench-Meticulous/{assets,samples,outputs}`, `/dataset/woosung/models`, `/dataset/woosung/Dreambench-plus`를 rsync. 대안: `assets/`는 HF dataset 다운로드, `rubrics/`·`samples/`·`outputs/`는 각 생성 스크립트로 GPU 재실행(rubric 생성은 VLM, detection은 Qwen3-VL-32B-Instruct 필요)
3.  **git에 없는 로컬 작업**: SubjectDPO 클론의 dirty 상태(§4), 저장소 루트의 `rating/`·`outputs/`·`logs/`(md 외)는 rsync 대상
4.  **절대경로 기본값**: 다수 스크립트의 기본값이 `/dataset/woosung/...` 인수를 향함(`eval_ocr.py`, `evaluate_bbox-crop_efficient.py`, stress 계열 등). 이식 시 `--data_dir`, `--output_dir`, `--samples_dir`, `STRESS_DATA_ROOT` 등으로 조정
