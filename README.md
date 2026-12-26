# AI Agent Action Prediction

**5인 팀장으로 코딩 AI의 다음 행동을 14종으로 분류하는 모델을 개발하고 검증과 최종 모델 선정을 맡았습니다.**

같은 대화가 학습과 검증에 섞이지 않게 나눴습니다. 행동 순서 보정으로 내부 점수가 약 0.0068 올랐지만 공개 점수가 그대로여서 제외했습니다. Qwen과 LightGBM을 결합해 공개 Macro-F1 0.7894를 기록했습니다.

[사례 해설](https://project-lab.wjddn5829.chatgpt.site/#agent) · [실험 기록](docs/RESULT_REPORT.md#L84-L123) · [전체 포트폴리오](https://github.com/a77315829-byte/ai-engineer-portfolio)

> 장바구니 오류를 고치는 예시로 다음 행동이 달라지는 이유를 설명합니다. 실제 제출 기록은 별도로 표시합니다.

2026.07 | 5인 팀장 | 모델 개발 · 입력 표현 · 검증과 최종 구성 선택  
`Python · PyTorch · Transformers · PEFT / LoRA · scikit-learn · LightGBM`

![코드를 기준으로 정리한 처리 흐름](docs/portfolio/architecture.png)

[구성도 SVG 원본](docs/portfolio/architecture.svg)

## 본인 기여

대화·행동 문맥을 모델 입력으로 구성하고, 언어모델 분류기와 구조화 특징을 결합했습니다. 비교 실험과 검증 오류 점검, 최종 제출 구성 선택을 맡았습니다.

## 기술 구조

| 구성 | 구현 내용 |
|---|---|
| 문맥 표현과 특징 결합 | Qwen2.5-Coder-0.5B의 current·action·history·전체 구간을 따로 pooling합니다. 구조화 특징 MLP를 결합하고 14개 action head와 상위 family head를 공동 학습합니다. |
| 지식 증류와 앙상블 | 교사 모델의 OOF logits를 soft target으로 활용합니다. Qwen 예측과 LightGBM 확률을 log-probability 공간에서 결합하며 최종 tree weight는 0.15입니다. |
| 세션 단위 검증 | 같은 세션의 여러 step이 학습과 평가에 동시에 들어가지 않게 그룹으로 분리했습니다. 초기 체크포인트가 검증 행을 이미 본 fold 1-4 결과는 비교에서 제외했습니다. |
| 실제 추론 구조로 선택 | Viterbi의 OOF 개선 약 +0.0068은 제출 평가에서 개선으로 재현되지 않았습니다. 1.5B 확대는 검증 성능과 제출 용량 측면에서 불리해 0.5B 구성을 유지했습니다. |

## 구현 결과와 확인 범위

최종 Public Macro-F1 0.7894를 기록했습니다. 로컬 최고점, 독립 holdout, Public 결과와 추론 시 이용 가능한 정보를 구분해 모델을 선택했습니다.

최종 student의 독립적인 전체 5-fold OOF는 완료하지 못했습니다. Viterbi 관련 직접 진단은 로컬 sample test 5행 기준이며, 전체 test의 세션 구조를 단정하지 않습니다.

## 코드와 실행

[LoRA · 그룹 분리](src/core/train_qwen_segment_v4.py) · [교사 지식 증류](src/core/train_qwen_distill_v12.py) · [결과 보고서](docs/RESULT_REPORT.md) · [제외한 실험](docs/INVALID_EXPERIMENTS.md)

모델 체크포인트와 대회 데이터는 포함하지 않습니다. 실행·설정과 실험 표는 [기술 문서](README_DETAILS.md) 및 [결과 보고서](docs/RESULT_REPORT.md)를 참고합니다.
