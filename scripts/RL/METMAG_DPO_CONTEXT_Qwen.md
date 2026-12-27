# MetMag-guided Qwen-Image-Edit-Lightning Flow-DPO — Codex Plan

> **2026-11-18 업데이트. 아래 Qwen 계획이 우선이며, 문서 하단의 기존 FLUX 계획은 이전 기록으로만 보존한다. 초기 통합 코드는 별도 worktree에서 구현·검증 중이며, Qwen GPU smoke test와 학습은 아직 수행하지 않았다.**

> **사전 준비 현황:** Qwen 2511 base와 BF16 4-step Lightning adapter를 `/dataset/woosung/models/qwen-image-edit-2511_2026-11-18/`에 고정 revision으로 다운로드하고 파일 크기를 확인했다. SimpleTuner 초기 변경은 `qwen-initial-flow-dpo` 브랜치/worktree에서 진행하며 기존 FLUX checkout 및 결과는 수정하지 않았다. Source/rejected latent 분리와 fixed Lightning adapter 토글 변경을 구현했고, Qwen/Flow-DPO 관련 53개 targeted unittest가 통과했다. 전체 테스트 결과와 최종 diff 검토가 남았으며, 모델 로드·실제 adapter 호환성·scheduler 동작은 GPU smoke 전까지 미검증이다. 변경사항은 아직 commit/push하지 않았다.

## Codex에 가장 먼저 전달할 지시

이 문서를 읽고 **1단계 소스 분석만 먼저 수행**한다. SimpleTuner의 Qwen-Image-Edit와 Flow-DPO 통합 지점을 함수 수준으로 확인하고, 막히는 지점을 보고한다. 사용자 승인 없이 대규모 모델 다운로드, 전체 GPU 예약, 장시간 학습을 시작하지 않는다.

## 1. 확정된 목표 및 자원

- 목적: MetMag가 평가 지표를 넘어 **subject-specific detail preservation의 학습 신호로도 유용할 가능성**을 소규모로 증명. 완전한 온라인 GRPO 구현은 목적이 아니다.
- 새 온라인 샘플링 모델: **`Qwen/Qwen-Image-Edit-2511` + 호환되는 4-step Lightning LoRA** (`lightx2v/Qwen-Image-Lightning`의 2511 계열; 정확한 파일명 및 revision 확인).
- 하드웨어: **H100 80GB × 4장**. 총 320GB는 단일 GPU 연속 메모리가 아니다.
- 학습: **한 차례 Qwen 샘플링 → MetMag 평가 → 오프라인 Flow-DPO + 별도 LoRA**. 이는 온라인 GRPO가 아니며 학습 중 새 rollout을 반복하지 않는다.
- 초기 규모: 10 subjects × 4장 작은 예비 실험, 성공하면 50 subjects × 4장, 필요하면 100 subjects × 4장 확대. Subject-disjoint train/validation/test split.

## 2. 기존 데이터와 새 데이터의 구분

기존 데이터: 같은 프롬프트와 **FLUX.2-klein-9B 증류 모델**에서 생성된 subject당 3장. 서로 **다른 열화 reference**를 조건으로 사용하였고, 전반적 유사성 및 세부 요소 열화 차이는 인간 검증됨. 이미지별 MetMag 점수 존재. 전체 평가 643쌍, 쌍당 12초(두 이미지, 단일 GPU 배치)였음. 이 데이터는 **Qwen on-policy 샘플이 아니고**, 열화 reference 조건도 서로 다르다. 직접적인 같은 조건 DPO 그룹이라고 간주하지 않는다. 기존 세 장은 별도 off-policy 분석에만 선택적으로 사용한다.

새 Qwen 데이터: 동일 subject에 대해 **원본 reference와 prompt를 고정**, Qwen Lightning으로 seed만 바꿔 4장을 생성한다. 각 이미지에 대한 MetMag 점수를 얻고 최고점 `winner`, 최저점 `loser`를 선택한다. 동률·점수 격차 부족·평가 실패를 기록하고 제외 기준을 사전에 정한다. **원본 reference는 winner/loser 모두에 동일하게 공급**한다.

추천 데이터 레코드:

```json
{
  "subject_id": "subject_001",
  "original_reference_path": "...",
  "prompt": "...",
  "sampling_seed": 123,
  "generated_image_path": "...",
  "metmag_score": 0.0,
  "model_id": "Qwen/Qwen-Image-Edit-2511",
  "lightning_adapter_revision": "verified_revision",
  "metmag_revision": "verified_revision"
}
```

MetMag의 기존 reference target extraction을 캐싱할 수 있으면 캐싱하고, **undetected target 처리 규칙**을 바꾸지 않는다. 6초/이미지는 과거 12초/쌍에서 환산한 대략적 처리량일 뿐. 50×4=200장의 MetMag 평가 약 20분, 100×4=400장 약 40분은 단일 평가 GPU 가정이며 Qwen 생성/학습 시간 제외.

## 3. 확인된 코드와 핵심 구현 장애물

1. **SimpleTuner Qwen-Image-Edit LoRA:** https://github.com/bghira/SimpleTuner/blob/main/documentation/quickstart/QWEN_EDIT.md — `edit-v2` 등 참조 이미지 조건부 학습 경로 확인.
2. **SimpleTuner 실험적 Flow-DPO:** https://docs.simpletuner.io/experimental/FLOW_DPO/ — `--model_type=lora`, `--distillation_method=flow_dpo`, preferred/rejected pair, 공유 timestep/noise, LoRA-off reference forward, `auto_beta`, mask 등을 이미 제공.
3. **Lightning 2511:** 공식 저장소는 [`lightx2v/Qwen-Image-Edit-2511-Lightning`](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)이며, BF16 LoRA 파일은 `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`다. 파일 업로드 revision은 `fd3a43ffb5bc98c7d09b2238e5b09a63284a16f8` (2026-11-18 조회), 모델 카드는 base를 `Qwen/Qwen-Image-Edit-2511`로 명시하고 두 저장소 모두 Apache-2.0으로 표시한다. 이 BF16 LoRA를 우선 후보로 삼고, **다운로드 전** base 모델 revision과 scheduler/timestep 세부값을 다시 고정한다. 2509 adapter를 2511과 혼용하지 않는다.

**장애물 A — 서로 다른 두 종류의 reference (소스에서 확인):** `simpletuner/helpers/distillation/flow_dpo/distiller.py::FlowDPODistiller._validate_batch`, `_conditioning_latents`, `compute_distill_loss`는 `conditioning_type=reference_strict`의 `conditioning_latents`를 rejected target latent로 사용하고 `_build_rejected_batch`에서 target latents를 교체한다. `helpers/training/collate.py::collate_fn`은 conditioning dataset latent를 `conditioning_latents`에 모으고, `helpers/models/qwen_image/model.py::QwenImage.prepare_batch` → `_prepare_edit_batch_v2` → `_model_predict_edit_plus`는 이를 `control_latent_list`로 바꿔 edit source control로 입력한다. 즉 rejected target과 edit source가 같은 latent 채널을 공유한다. `source_reference`와 `loser_target`을 독립 batch key로 전달해야 하며, winner/rejected 두 forward가 동일 source latent와 prompt를 사용하고 target만 다르게 처리하는지 확인해야 한다. 수정 범위는 우선 이 세 경로의 연결부로 제한한다. 코드는 아직 수정하지 않았다.

**장애물 B — Lightning + 새 DPO LoRA (소스에서 확인):** `helpers/distillation/common.py::DistillationBase.toggle_adapter`는 표준 LoRA reference forward에서 `teacher_model.get_trained_component().disable_lora()`를 호출한다. 이는 adapter별 토글이 아니어서 Lightning까지 끌 위험이 있다. `QwenImage.ASSISTANT_LORA_FLAVOURS`에는 `edit-v3`가 없고 `tests/test_qwen_assistant_default.py`도 해당 flavour에서 assistant adapter를 불러오지 않음을 확인한다. Lightning을 base에 병합할 수 있다고 가정하지 않는다. 최소 안전안은 Lightning이 고정된 reference policy를 별도로 두거나, Lightning을 계속 활성화한 채 MetMag-DPO adapter만 선택적으로 토글하는 것이다. policy/reference 출력 일치, reference forward 중 Lightning 활성 상태, 학습 가능 parameter 및 gradient를 테스트한다.

**장애물 C — 4-step 증류:** `QwenImage.setup_training_noise_schedule()`은 dynamic shifting 및 `shift_terminal=0.02`인 1000-step FlowMatchEuler 스케줄을 구성하지만, 이것만으로 Lightning 4-step sampling과 일치한다고 볼 수 없다. 공식 adapter 카드에서 4-step distilled LoRA임은 확인했으나 정확한 timestep/sigma 값은 아직 확인되지 않았다. `flow_custom_timesteps=801,694,548,338`은 **범용 예시**이지 Qwen-2511-Lightning 검증값이 아니다. 다운로드 전에 공식 추론 구현에서 scheduler, shift, timestep convention을 확인하고 4-step target levels를 우선 시험한다.

## 4. Flow-DPO 손실 및 테스트

같은 조건 `c=(original_reference,prompt)`, 같은 noise `epsilon`과 timestep `t`로 winner/loser target latents를 노이즈화한다. 모델의 패킹, timestep convention, VAE/encoder 및 condition-token 형식을 실제 코드와 일치시킨다. **이미지 생성 target tokens에 대해서만** velocity prediction MSE를 계산한다.

\[
\Delta(x)=E_{\theta}(x)-E_{\rm ref}(x),\qquad
\mathcal L_{\rm DPO}=-\log\sigma\left(-\frac{\beta}{2}[\Delta(x^+)-\Delta(x^-)]\right).
\]

손실의 부호·reduction(`sum`/`mean`)·beta는 SimpleTuner 실제 구현에 맞출 것. `auto_beta` 활용 가능. 최소한 다음을 시험:

- 업데이트 전 `policy == reference` → DPO margin ≈ 0, loss ≈ ln(2).
- Winner와 loser의 prompt/source-reference/noise/timestep 동일 확인.
- **MetMag-DPO LoRA에만 gradient**. Base, Lightning, frozen reference, text encoder에는 gradient 없음.
- 생성 대상 image tokens에 대해서만 loss mask; 참조 이미지 조건 토큰 제외.
- 1-step 업데이트 후 checkpoint 저장/로드, 4-step 생성 화질 및 instruction adherence 유지 여부.

## 5. H100 4장 배치 전략

초기에는 **단계별로 GPU를 재활용**한다. FLUX가 GPU 4–7을 점유하는 동안 Qwen은 CPU 기반 읽기 전용 조사만 수행하고 GPU를 예약하지 않는다. FLUX 종료 후에도 Qwen 단계를 순차 진행하며, GPU를 공유하는 독립 실험을 겹쳐 실행하지 않는다.

| 단계 | GPU 활용 제안 | 검증 |
|---|---|---|
| 소스/메모리 검사 | 우선 1장 | Qwen Edit + Lightning + 학습 LoRA 로드와 forward/backward; peak VRAM/OOM 측정 |
| 4-step rollout | 최대 4장 | Subject/seed shard 분산, 실제 추론 처리량과 재현성 측정 |
| MetMag scoring | 최대 4장 | GPU별 모델 1개 원칙으로 shard 평가; 처리량과 캐시 효과 측정 |
| Offline Flow-DPO | 우선 1장, 측정 후 최대 4장 | microbatch/gradient accumulation을 먼저 측정하고 필요할 때 DDP; GPU마다 모델을 무조건 복제하지 않음 |

각 단계의 GPU 사용량과 메모리를 확인하고 끝난 뒤 다음 단계로 넘긴다. 독립적인 MetMag 평가와 자원 여유가 확인된 경우에만 단계 중첩을 고려한다. 총 GPU 메모리를 단일 장치 메모리처럼 취급하지 않는다.

Qwen-Edit는 큰 모델이므로 메모리 절감(캐시된 텍스트/VAE latents, gradient checkpointing, 필요 시 양자화/오프로딩)이 중요하다. **4개 예측(정책 winner/loser + reference winner/loser)**이 필요하나 반드시 모델 4개 복사본을 동시에 올릴 필요는 없다.

## 6. 필수 비교 및 평가

1. **Original:** Qwen-Image-Edit-2511 + Lightning (학습 없음).
2. **Winner-only:** 동일 초기화 + positive 이미지에 대한 일반 flow-matching LoRA.
3. **MetMag-DPO:** 동일 초기화 + MetMag 선호 기반 Flow-DPO LoRA.
4. 가능하면 **Baseline-DPO:** 다른 기존 평가 지표로 똑같은 rollout 이미지에서 winner/loser 선택.

동일한 held-out subject, reference, prompt, sampling seeds, inference step으로 비교한다. **독립적인 인간 세부 요소 평가**를 주된 성공 기준으로 삼고, OCR/text fidelity, prompt adherence, global image quality, 다양성/보수적인 reference 복사 여부를 함께 확인한다. MetMag 자기 점수 상승만으로 성공이라고 주장하지 않는다. Subject-clustered uncertainty/반복 seed도 검토한다.

## 7. Codex 작업 순서 — Milestone

### A. 소스 분석 (완료: 2026-11-18, 읽기 전용)

- [x] SimpleTuner checkout `3f8891bac0b7d1a886e8a86ba2b70f7524473169`에서 Qwen `edit-v3`와 Flow-DPO 경로 확인.
- [x] source control latent와 rejected target latent의 `conditioning_latents` 충돌 확인. 수정 후보: `collate.py::collate_fn`, `QwenImage.prepare_batch` / `_prepare_edit_batch_v2` / `_model_predict_edit_plus`, `FlowDPODistiller._validate_batch` / `_conditioning_latents` / `_build_rejected_batch` / `compute_distill_loss`.
- [x] 전체 `disable_lora()` 위험 확인. `edit-v3`는 assistant-LoRA 허용 flavour가 아니며 Lightning 별도 로딩/토글은 미검증.
- [x] 공식 base/adapter 파일명, BF16 LoRA blob revision, Apache-2.0 표기 확인. Scheduler/timestep 및 GPU 메모리는 미확정.
- [x] 최소 patch와 smoke-test 설계 작성. 이 단계에서는 다운로드, Qwen GPU 작업, 코드 수정 없음.

**구현 전 최소 변경안:** Qwen edit source control latent와 Flow-DPO loser target latent를 별도 batch key로 전달한다. Rejected batch 구성 시 source control과 prompt는 보존하고 target latent/noisy target만 교체한다. Reference 예측에서는 Lightning을 유지하고 trainable DPO adapter만 비활성화한다. 일반 adapter 시스템을 재설계하지 않고 Qwen `edit-v3` + Flow-DPO 결합 경로로 제한한다.

**FLUX 재실행 보존 및 후속 실행 원칙:** 진행 중인 FLUX 실험을 먼저 완료한다. 이후 Qwen 설정·실행 파일과 가능한 구현 변경을 FLUX와 별도로 구성하고, 기존 FLUX 파일·설정·결과를 덮어쓰지 않는다. SimpleTuner 공통 코드 수정이 불가피하면 수정 전에 범위와 기존 FLUX 동작을 보존하는 방식을 사용자에게 제안한다. Qwen 경로 구현 시 기존 FLUX 실행 경로의 회귀 테스트도 수행한다. Qwen 모델 체크포인트는 `/dataset/woosung/models`에 저장한다.

**후속 해결 순서:** (1) source reference, winner target, loser target을 분리하고 synthetic latent로 경로를 검증한다. (2) 고정 reference는 base+Lightning, policy는 base+Lightning+DPO LoRA로 구성한다. Lightning은 유지하고 DPO LoRA만 선택적으로 비활성화하는 방법을 우선 검증하며, 불가능하면 병합 또는 별도 frozen reference를 메모리 비용과 함께 검토한다. (3) 공식 2511 Lightning 추론 구현의 scheduler·4-step sigma/timestep을 확인하고, 학습 전후 동일 조건 생성 품질을 비교한다. 추론 timestep이 최적의 학습 분포라고 가정하지 않는다. (4) 단일 GPU smoke test 성공 후 실측에 따라 최대 GPU 4장으로 확대한다.

**최소 검증 순서:** (1) synthetic latent batch test로 source/target 분리 확인, (2) 동일 source/prompt/noise/timestep을 사용한 winner/rejected forward와 target-only loss 확인, (3) 초기 `policy == reference`에서 margin≈0/loss≈ln(2), DPO adapter만 gradient 발생, (4) 별도 승인 후 GPU 1장으로 BF16 base+Lightning+학습 LoRA 로드, 4-step edit generation, backward/update, post-update 4-step sample 확인. 다운로드 및 GPU smoke는 FLUX 종료 후 별도 승인으로 시작한다.

### B. 단일 단계 smoke test

- [ ] Qwen Lightning 4-step 단일 reference-conditioned generation.
- [ ] Winner/loser forward와 생성 target-token loss; 초기 margin≈0/loss≈ln2.
- [ ] LoRA 1회 backward/update + checkpoint + post-update sample.

### C. 데이터 수집과 평가

- [ ] 데이터 path, MetMag scorer API, subject splits를 사용자에게 확인.
- [ ] 10 subjects × 4장 pilot; MetMag 점수 분포/동률/시간 측정.
- [ ] 리뷰 후 50~100 subjects × 4장 확대.

### D. 실험과 보고

- [ ] Original/Winner-only/MetMag-DPO/(가능하면 baseline-DPO) 동일 예산 비교.
- [ ] 독립 human evaluation 및 non-MetMag metrics, GPU 비용·실패 사례 보고.
- [ ] 결과가 없으면 feasibility 검증까지만 기술; **온라인 GRPO 실행이라고 주장 금지**.

## 8. Codex에 그대로 붙여 넣을 프롬프트

```text
METMAG_DPO_CONTEXT.md의 맨 앞에 있는 최신 Qwen 계획을 끝까지 읽어줘.
목표는 Qwen-Image-Edit-2511 + matching Lightning 4-step에서 한 차례
온라인 샘플링하고, MetMag로 winner/loser를 만든 뒤, SimpleTuner의
Flow-DPO로 오프라인 LoRA 미세조정을 하는 feasibility 실험이야.
GPU는 H100 80GB 4장이고, 완전한 online GRPO가 목표는 아니야.

우선 Milestone A의 읽기 전용 소스 분석만 진행해. 특히 SimpleTuner
Flow-DPO에서 rejected 이미지에 쓰는 reference_strict 필드와
Qwen-Edit 입력 원본 reference 필드가 충돌하는지, Lightning을 고정한
reference policy에서 DPO LoRA만 비활성화할 수 있는지 확인해 줘.
실제 수정할 파일/함수, 예상 메모리, 1-step smoke-test 계획을 보고해.
대규모 다운로드·GPU job·학습은 내가 승인하기 전까지 하지 마.
```

## 9. Codex가 확인할 미정 정보

- MetMag 평가 코드 엔트리 포인트 및 데이터 마운트 경로, per-image reward 방식
- 실험할 원본 subject 목록과 데이터셋 split
- Qwen-Edit 2511 및 정확한 Lightning 4-step weight/revision/라이선스 접근
- 최종 이미지 해상도 및 edit prompt 형식

---

# 이전 FLUX 계획 — 역사적 참고만 (아래부터 최신 작업 지시 아님)

## Deprecated: MetMag-guided Flow-DPO on FLUX.2-klein-9B

> Codex handoff document · 2026-11-18 · 상태: 설계 완료, 구현 및 학습 미실행

## 1. 목표

MetMag가 평가 지표를 넘어 **subject-specific detail preservation의 학습 신호로도 유용할 수 있음**을 소규모 실험으로 보인다. 완전한 온라인 GRPO나 대규모 강화학습 구현은 목적이 아니다. 1차 시도는 **기존 데이터 기반 오프라인 Flow-DPO + LoRA**다.

**성공 기준:** 학습하지 않은 subject에 대해, 원본 모델보다 세부 요소 보존이 독립적인 인간 평가에서 개선되고 프롬프트 준수 및 전반적 화질이 크게 떨어지지 않는 것. 학습 보상인 MetMag 점수만 올라가는 것은 충분한 증거가 아니다.

## 2. 사용자에게 확인된 사실

- 기존 평가 데이터는 643쌍이며, 한 쌍의 두 이미지 평가를 **단일 GPU 배치 처리로 평균 12초**에 수행했다. 이미지 한 장당 6초는 단순 처리량 환산치일 뿐 독립 평가의 측정치는 아니다.
- 한 subject에는 동일한 프롬프트와 생성 모델로부터 얻은 **세 개의 생성 이미지**가 있다. 세 이미지의 생성 입력은 **서로 다른 열화 reference**이며, 원본 reference도 존재한다.
- 세 출력은 전체적인 외관이 거의 같고 subject 디테일의 열화 정도가 다르다는 사실을 **사람이 검증했다**.
- 생성 이미지별 MetMag 평가 점수가 존재한다. 이 점수를 재활용하고 싶다.
- 이미지 생성에 사용한 모델은 **FLUX.2-klein-9B 증류 모델**이다. 앞으로도 이 모델을 우선 대상으로 한다.
- 목적은 feasibility demonstration이며 계산 비용을 낮추는 것이 중요하다.

**아직 확인이 필요한 것:** (1) 643쌍과 subject의 정확한 대응 및 subject 개수, (2) 이미지별 점수의 저장 형식 및 범위, (3) 데이터 파일 경로/라이선스, (4) GPU 종류와 VRAM, (5) 생성 시 실제 reference와 prompt 및 가공·전처리 방법. 643쌍 = 643 subjects라고 가정하지 말 것.

## 3. 중요한 통계적/인과적 제약

세 출력은 서로 다른 조건에서 생성되었다:

\[
 I_i \sim p_{\mathrm{old}}(I\mid R_i,p),\quad i\in\{1,2,3\},
\]

여기서 \(R_i\)는 서로 다른 열화 reference. 따라서 원래부터 동일 조건에서 생성된 DPO/GRPO 샘플은 아니다. 사람의 검증은 전반적인 이미지 차이의 교란을 줄이지만 **조건 불일치 문제 자체를 제거하지는 않는다**.

제안하는 실험적 학습 구성은 모든 이미지에 대해 공통의 **원본 reference \(R\) + prompt \(p\)**를 조건으로 사용하고, 최고/최저 MetMag 점수 이미지를 winner/loser로 선택하는 것이다. 이는 **원래 생성 조건을 바꾼 반사실적 선호 데이터 구성**이며, standard same-condition DPO라고 설명하지 말 것. 실제 효과는 독립적으로 평가한다.

원본 reference를 조건으로 사용하는 것이 문제라면 대안으로 (a) 실제 \(R_i\) 조건을 유지한 보상 가중 flow-matching 실험, (b) 동일 원본 reference 조건에서 새로운 두 출력을 샘플링해 정식 DPO 쌍 구성 등을 고려한다.

## 4. 학습 방법 선택

| 후보 | 기존 이미지 재사용 | 핵심 제약 | 권장 |
|---|---|---|---|
| Online Flow-GRPO | 기존 최종 이미지만으로 불가 | 현재 정책에서 rollout/transition log-prob 필요 | 후속 실험 |
| Offline Flow-DPO | 가능, 위 반사실적 조건 가정 필요 | winner/loser와 고정 reference 모델의 예측 오차 | **1차 실험** |
| Winner-only flow matching | 가능 | 단순 positive SFT, 선호 최적화 아님 | **필수 비교군** |
| Reward-weighted flow matching | 가능 | 원래 열화 조건을 유지 가능하지만 목표와 다름 | 보조 비교군 |

원본 모델, winner-only, MetMag-Flow-DPO를 **동일 예산·동일 평가 프로토콜**로 비교. 가능하다면 다른 지표를 사용한 선호 학습도 추가.

## 5. 구현 참고 코드 및 문서

- SimpleTuner FLUX.2 LoRA: https://github.com/bghira/SimpleTuner
- SimpleTuner FLUX.2 문서: https://docs.simpletuner.io/quickstart/FLUX2/
- SimpleTuner는 `model_family=flux2`, `model_flavour=klein-9b`, reference/edit `conditioning_data`를 문서화했다. 그러나 **증류 9B 체크포인트에서 이 학습 경로가 정상 작동하는지는 미검증**. 문서의 많은 예제는 9B Base 대상.
- Ostris AI Toolkit: https://github.com/ostris/ai-toolkit (주로 `FLUX.2-klein-base-9B` 대상): https://ostris.com/docs/ai-toolkit/models/flux2-klein-9b
- NVIDIA 모델 독립적인 Flow-DPO: https://github.com/NVIDIA/cosmos-framework/blob/main/cosmos_framework/posttrain/algorithm/dpo.py
- VeRL-Omni Diffusion-DPO 설명: https://verl-omni.readthedocs.io/en/stable/algo/diffusion_dpo.html
- Diffusers Klein pipeline: https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py
- FLUX.2 공식 추론 저장소/모델 구분: https://github.com/black-forest-labs/flux2

**중요:** 공개된 두 코드베이스가 이미 통합되어 있다는 뜻이 아니다. 검증된 즉시 실행 가능 FLUX.2-klein-9B-distilled Flow-DPO 학습 스크립트는 확인하지 못했다. 라이선스(9B: FLUX Non-Commercial License) 확인.

## 6. Flow-DPO 목적함수

Flow matching latent를 \(x_0\), Gaussian noise를 \(\epsilon\), noise level을 \(t\)라고 하면 (이 문서의 convention):

\[
 x_t=(1-t)x_0+t\epsilon, \qquad u=\epsilon-x_0.
\]

현재 정책의 target velocity 예측을 \(v_\theta(x_t,t,c)\), 고정된 원본의 예측을 \(v_{\rm ref}\)라고 한다. 생성 이미지 토큰에 대해서만 평균 제곱 오차를 계산:

\[
 E_\theta(x;c,t,\epsilon)=\operatorname{mean}_{\rm target\ tokens}\|v_\theta(x_t,t,c)-u\|^2,
\quad \Delta(x)=E_\theta(x)-E_{\rm ref}(x).
\]

동일 조건 \(c=(R,p)\) 및 winner/loser 사이 **공통 timestep과 noise**를 사용해:

\[
 \boxed{\mathcal L_{\rm DPO}=-\mathbb E\log\sigma\left(-\frac{\beta}{2}[\Delta(x^+)-\Delta(x^-)]\right)}.
\]

이 식의 \(\beta\)는 오차 계산 방식·스케일에 의존한다. `beta=1.0`을 확정된 하이퍼파라미터로 취급하지 말 것. 해당 형태는 NVIDIA Flow-DPO 및 VeRL-Omni 문서를 참고했다. 구현별 timestep/noise convention이 다르면 부호·스케일을 맞춰야 한다.

```python
import torch.nn.functional as F

def flow_dpo_loss(err_policy_win, err_policy_lose,
                  err_ref_win, err_ref_lose, beta):
    delta_win = err_policy_win - err_ref_win
    delta_lose = err_policy_lose - err_ref_lose
    margin = -0.5 * beta * (delta_win - delta_lose)
    return -F.logsigmoid(margin).mean()
```

## 7. 연결할 코드 경로

1. **데이터 로더:** `(original_reference, prompt, winner, loser, score_win, score_lose, subject_id)` 반환. 원본 열화 reference provenance도 별도 저장. 우선 subject별 최고/최저 점수 한 쌍만 사용하고 인간 검증 및 충분한 점수 격차를 확인.
2. **조건 인코더:** 원본 reference를 두 branch 모두에 동일하게 공급. SimpleTuner `conditioning_data`, `reference_strict/reference_loose` 참조. winner/loser의 크기·VAE 스케일·패킹·위치 ID를 모델과 일치시킬 것.
3. **Flow prediction:** 각 branch에서 동일한 timestep과 noise로 노이즈화, Transformer velocity 예측. FLUX.2-klein에서는 reference image tokens가 생성 target latent tokens에 결합되므로 **loss mask를 생성 target tokens에만 적용**.
4. **고정 reference:** 초기 증류 체크포인트 복사본을 freeze하거나 같은 frozen base에서 LoRA off로 추론; 두 branch 각각 `torch.no_grad()`. 모델 상태와 LoRA on/off가 정확한지 확인.
5. **Policy:** 원본 증류 9B + trainable LoRA만 업데이트. Gradient checkpointing, cached text/reference/image latents, low-memory 설정 고려.
6. **Loss:** 위 4개 오차로 Flow-DPO. `margin`, winner/loser policy/reference error, gradient norm, generated quality 로깅.
7. **검증:** 학습 전/후 동일 seed·동일 original reference·prompt 조건에서 생성한 이미지에 대해 held-out subject 성능 비교.

## 8. 증류 모델의 별도 리스크

- FLUX.2-klein-9B는 **4-step step-distilled** 모델이고, Base는 별도 모델이다. Base용 일반 flow-matching timestep 학습을 그대로 증류 모델에 적용하면 4-step 생성 품질이 손상될 수 있다.
- 우선 **증류 9B에서 단일 reference-conditioned LoRA forward/backward smoke test** 수행. 성공하면 학습 스케줄의 4-step noise levels 중심의 작은 실험과 비교하고, 원래 4-step 생성 품질을 체크한다.
- 일반적인 Flow-DPO는 stochastic forward noising에 대한 근사 목적함수이다. 4-step 증류 모델에서의 타당성과 최적 timestep 분포는 검증되지 않았다. **확립된 FLUX.2-klein-distilled DPO 방법이라고 주장하지 않는다.**

## 9. 구현 순서와 테스트

1. GPU/VRAM, 데이터 디렉터리, HF 모델 접근권한 확인. 파일을 임의로 다운로드하거나 대규모 학습 시작하지 말 것.
2. SimpleTuner의 정확한 버전 및 소스 트리 고정. `FLUX.2-klein-9B` 증류 체크포인트로 **1-step reference-conditioned LoRA smoke test**.
3. Winner/loser 데이터셋 로더 및 subject-wise train/val/test split. 세 이미지가 동일 subject에 속한다면 모두 같은 split에 보관.
4. 공통 \((t,\epsilon)\)에서 네 가지 오차 계산 검증. 초기 정책 == reference일 때 DPO margin ≈ 0, loss ≈ log(2), policy gradient finite 테스트.
5. 학습 단계 1~5번, 저장/재개, seed 재현, generated-target-only mask 확인.
6. 50~200 updates의 소규모 pilot; LoRA learning rate/beta/timestep 및 보상 격차 임계값은 실험으로 조정.
7. 원본 vs winner-only vs DPO를 held-out subject에서 비교. **MetMag 이외의 인간 평가·OCR/세부 요소 지표·prompt alignment·image quality** 보고. 가능하면 반복 seed와 신뢰구간.

## 10. Codex에 전달할 첫 프롬프트

> `METMAG_DPO_CONTEXT.md`를 읽고 작업해 줘. 먼저 SimpleTuner의 FLUX.2-klein-9B **증류** 모델과 reference-conditioned LoRA 훈련 경로를 코드에서 확인하고, Flow-DPO에 필요한 수정 지점을 파일·함수 수준으로 분석해 줘. 아직 사용자 데이터 경로·GPU 환경을 확인하지 못했으므로 대규모 다운로드나 학습은 시작하지 마. 구현을 진행한다면 공통 노이즈/timestep, 생성 대상 토큰 마스킹, 고정 reference, 초기 margin=0 테스트를 필수로 해 줘. 오프라인 기존 이미지가 서로 다른 열화 reference에서 생성되었다는 조건 불일치를 명확히 유지해 줘.`

## 11. 주장을 제한할 것

- 결과가 성공해도 **MetMag-guided offline preference fine-tuning의 실현 가능성**을 주장할 수 있는 것이지, Flow-GRPO/온라인 RL을 실행했다고 주장하면 안 된다.
- 사람 검증은 차이를 통제하는 데 도움을 주지만 동일한 sampling condition의 DPO 데이터임을 증명하지는 않는다.
- 점수가 개선되었다는 사실만으로 인간 지각적 품질이나 세부 요소 보존이 개선되었다고 결론내리지 않는다.
- 파일/모델/학습 완료 상태는 실제 Codex 실행 검증 전까지 **미구현·미검증**으로 유지한다.
