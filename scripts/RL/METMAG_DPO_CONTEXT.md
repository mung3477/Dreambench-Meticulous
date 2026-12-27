# MetMag-guided Flow-DPO on FLUX.2-klein-9B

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
