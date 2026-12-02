# 식각 장비 FDC/SPC: 결함 센서는 정상인데 결함인 웨이퍼를 어떻게 잡는가

**LAM 9600 금속 식각기 공개 데이터 · 단변량 SPC와 PCA 다변량 모니터링 비교**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-23%20passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

> **Abstract (EN).** Public sensor data from a LAM 9600 metal etcher (Wise et al., 1999): 108 normal and
> 21 intentionally faulted wafers, 19 tool sensors per wafer. In 19 of the 21 faults, the step-4 mean of the
> sensor named in the fault label stayed within ±3σ of training normals, so per-sensor Shewhart charts
> on those 6 sensors caught only 4/21. PCA Q (SPE) caught 21/21, but also alarmed on 6 of 35 held-out
> normal wafers. The top contributors were mostly the RF matching network (RF Load / RF Tuner) and the
> throttle valve. My reading, not verified against the original paper, is that these are compensating
> actuators. Pairing SPC with a multivariate residual
> chart covers the case where the faulted sensor's own reading still looks normal. Contribution plots point to the subsystem
> where a fault shows up, not to the root cause (strict top-1 match 3/21). Evaluation set n = 56; AUC 1.0
> on that sample does not mean perfect detection.

---

## 30초 요약

**문제.** 식각 장비 한 대에서 정상 웨이퍼 108장과 결함 웨이퍼 21장의 센서 데이터를 받았다. 결함은 TCP 소스 전력, 하부 RF 바이어스 전력, 챔버 압력, BCl3·Cl2 유량, He 척 압력을 일부러 바꿔 만든 것이다. 웨이퍼마다 센서 19개(+ Time, Step Number = 21개 변수)가 기록된다. 질문은 하나다. **센서별 관리도(SPC)만으로 이 결함들을 잡을 수 있나?**

**핵심 발견.**

1. 결함 21장 중 **19장은 결함 라벨이 가리키는 센서 자신의 step-4 평균이 정상 범위(학습 정상 대비 |z| ≤ 3) 안에** 있었다. 크게 벗어난 것은 `RF +8`(z 16.4)과 `BCl3 -5`(z −283.0) 두 장뿐이다. [데이터]
2. 그래서 키 센서 6개에 건 Shewhart 관리도(규칙 1)는 **4/21**만 잡았다. Nelson 8규칙을 모두 켜도 10/21이었고, 그때는 정상 35장 중 7장에서 경보가 났다.
3. 변수 사이의 상관 구조가 깨졌는지를 보는 **PCA Q(SPE)는 21/21을 잡았다.** 대신 정상 35장 중 **6장에서도 경보가 났다**(오경보 6/35).
4. Q 기여도 1위 센서는 21장 중 12장에서 **RF 정합기(RF Load·RF Tuner) 또는 스로틀 밸브(Vat Valve)** 였다. 정합기나 스로틀 밸브가 상위 3위 안에 든 경우는 19/21이다(TCP 정합기 포함). [데이터: `results/summary.json`의 웨이퍼별 기여도 표]
5. **[해석]** 전력·압력·유량은 피드백 제어 변수다. 설정이 틀어져도 제어기가 판독값을 붙잡아 두므로, 흔적은 그 값을 유지하려고 움직인 **보상 액추에이터**에 남는다. 다만 원 논문이 결함을 어떻게 주입했는지(예: 센서 판독값에 offset을 넣어 센서 바이어스를 흉내 냈는지)는 아직 원문으로 확인하지 못했다. 어느 쪽이든 운영상 교훈은 같다. **결함이 있어도 그 결함의 센서는 정상으로 읽힐 수 있다.**

**운영상 의미.**

- 팹이 SPC에 다변량 FDC를 함께 쓰는 이유가 이 데이터에 그대로 드러난다. **SPC는 1차 통제**(개별 파라미터의 이탈·추세)를 맡고, **다변량 잔차(Q)는 SPC가 구조적으로 못 보는 경우**, 즉 개별 값은 정상인데 변수 사이 관계가 깨진 경우를 보완한다.
- 단일 센서 알람이 초록인데 Q가 울리면 먼저 이 순서로 본다. **기여도 상위 센서 → 그 센서가 속한 하위시스템(RF 정합, 압력 제어, 가스 공급, 척 냉각) → 그 하위시스템의 액추에이터 위치가 이력 대비 어디에 있는지 → 독립 계측으로 교차 확인.**
- 기여도는 **증상이 나타난 곳**을 알려 줄 뿐 원인 부품을 짚어 주지는 않는다. 기여도 1위가 라벨 센서와 정확히 일치한 경우는 3/21이었다.

| 방법 (기본 모드: 실험별 중심화) | 결함 검출 | 정상 오경보 |
|---|---|---|
| Shewhart I-chart, 키 센서 6개 중 하나라도 규칙 1 | 4 / 21 | 0 / 35 |
| Nelson 8규칙 전체 | 10 / 21 | 7 / 35 |
| EWMA (λ 0.2, L 3) | 4 / 21 | 2 / 35 |
| CUSUM (k 0.5, h 5) | 3 / 21 | 1 / 35 |
| PCA Hotelling T² | 11 / 21 | 0 / 35 |
| **PCA Q (SPE)** | **21 / 21** | **6 / 35** |
| PCA T² 또는 Q, 학습 정상 LOO 경험 한계 | 8 / 21 | 0 / 35 |
| Isolation Forest (학습 정상 점수 99% 분위수) | 1 / 21 | 0 / 35 |

순위 성능(ROC AUC, 결함 21 vs held-out 정상 35)은 PCA 1.0, Isolation Forest 0.947이다. **평가 표본이 56장뿐이므로 AUC 1.0을 "완벽"으로 읽으면 안 된다.** 실제 운영 한계에서는 오경보 6/35가 함께 따라온다. 모든 수치는 [`results/summary.json`](results/summary.json)에서 가져왔다.

---

## 그림으로 보기

![I-MR chart of TCP Top Pwr](results/lam_etch_2_imr_tcp.png)
*TCP 전력 결함(TCP +50, +30, +20, +10, −15, −20)인데도 TCP Top Pwr 평균은 모두 관리 한계 안에 있다. 한계를 넘은 점은 RF +8 하나다. 단변량 관리도만 보면 놓치는 지점이다.*

![T2 and Q charts](results/lam_etch_4_t2_q.png)
*같은 웨이퍼를 T²(왼쪽)와 Q(오른쪽)로 본 결과. T²는 결함 절반가량을 한계 아래에 남기고, Q는 결함 21장을 모두 한계 위로 올린다. 대신 파란 점(정상) 몇 개도 한계를 넘는다. 이것이 오경보 6/35다.*

![Contribution heatmap](results/lam_etch_5_contributions.png)
*주황 상자 = 결함 라벨 센서, 진한 칸 = 실제 기여. 진한 칸은 대부분 상자 밖, 즉 RF Load·RF Tuner·Vat Valve·Pressure 열에 몰려 있다. 기여도는 "어디서 보였나"를 알려 줄 뿐 원인은 아니다.*

나머지 그림: [`lam_etch_1_eda_trajectories.png`](results/lam_etch_1_eda_trajectories.png)(센서 궤적), [`lam_etch_3_ewma_cusum_tcp.png`](results/lam_etch_3_ewma_cusum_tcp.png)(EWMA/CUSUM), [`lam_etch_6_pca_vs_iforest_roc.png`](results/lam_etch_6_pca_vs_iforest_roc.png)(ROC).

---

## 이 역량이 현장에서 기여하는 방식

분석 원칙은 **통계 변동 → 장비 물리 → 원인 부품 → 제어 방침** 순서다. 통계가 "무엇이 정상과 다른가"를 말하면, 장비 구조로 "왜 그 센서인가"를 해석하고, 확인할 부품과 관리 방침으로 넘긴다.

| 기여 | 근거가 된 결과 |
|---|---|
| **단일 센서 알람이 초록일 때 놓치는 결함을 줄인다.** 제어 변수의 판독값만 보지 않고, 그 값을 유지하려고 움직이는 액추에이터(정합기 위치, 스로틀 밸브 개도)를 함께 감시 대상에 넣는다. | 라벨 센서 정상 범위 19/21, Shewhart 4/21 → Q 21/21. 기여도 1위가 정합기·스로틀 밸브 12/21 |
| **관리 한계를 정할 때 오경보 비용을 명시적으로 고른다.** 같은 PCA 모델이라도 한계를 어떻게 정하느냐에 따라 운영 성능이 갈린다. 검출과 오경보를 한 표에 놓고 고르게 한다. | 이론 한계 21/21·오경보 6/35 vs LOO 경험 한계 8/21·오경보 0/35. 학습 정상 경보율 0.027(명목 α 0.01보다 높음) |
| **캠페인·PM 뒤에 기준선을 다시 잡는다.** 실험(캠페인) 사이 평균 이동을 보정하지 않으면 단변량 SPC는 쓸 수 없는 수준이 된다. | 전역 모델: 압력 하나 때문에 단변량 오경보 35/35. 실험별 중심화 후 0/35 (Shewhart) |
| **알람 → 기여 센서 → 하위시스템 → 조치 순서로 정리한다.** 기여도를 원인 판정으로 쓰지 않고, 점검할 하위시스템의 우선순위로만 쓴다. | 엄격 매칭(1위 = 라벨 센서) 3/21, 상위 3위 5/21. 하위시스템 단위 8/21(사후 정의라 검증된 정확도 아님) |
| **ML을 관성으로 쓰지 않는다.** 같은 전처리에서 Isolation Forest는 순위(AUC 0.947)는 괜찮았지만 운영 임계에서 1/21만 잡았다. 상관 구조 깨짐을 직접 보는 Q가 이 문제에 더 맞았다. | IF 1/21 vs Q 21/21 (같은 학습 정상, 같은 99% 기준) |

---

## 무엇을 했나 (방법 요약)

1. **특징**: step 4(주 식각)만 사용. 센서 19개 각각의 step-4 평균과 표준편차 → 웨이퍼당 38개 특징.
2. **분할**: 실험(29/31/33)별로 웨이퍼 이름순 정렬, 3장마다 1장을 held-out. 학습 정상 73 / held-out 정상 35 / 결함 21. 한계·스케일·모델은 모두 학습 정상으로만 적합했다.
3. **단변량**: 라벨 센서 6개의 step-4 평균에 I-MR(σ = MR̄/1.128, MR은 실험 안에서만), Nelson 8규칙, EWMA, CUSUM.
4. **다변량**: autoscale 후 PCA(누적 설명분산 80%가 되는 최소 k = 13). T² 한계는 F분포(신규 관측치용), Q 한계는 Jackson–Mudholkar 근사, α = 0.01. 비교용으로 학습 정상 leave-one-out 99% 분위수 한계도 구했다. 기여도는 T² 완전분해와 Q 변수별 잔차 제곱을 센서 단위로 합산했다.
5. **ML 비교**: Isolation Forest(300 trees, 기본 설정), 임계 = 학습 정상 점수 99% 분위수.

코드: [`src/spc_rules.py`](src/spc_rules.py)(Nelson/I-MR/EWMA/CUSUM/PCA 모니터, 순수 numpy·scipy), [`src/lam_etch_fdc.py`](src/lam_etch_fdc.py)(파이프라인).

---

## 설계 결정 기록 (Decision log)

| 결정 | 이유 | 검토한 대안과 버린 이유 |
|---|---|---|
| **step 4만 사용** | 파일에는 step 4·5만 있다. step 5는 endpoint 이후 과식각이라 웨이퍼마다 길이와 의미가 다르고, 정상 1장은 step 5가 아예 없다. | step 4+5 결합: 결측 웨이퍼 처리와 길이 차이가 판정에 섞인다. step별 별도 모델: 가능하지만 step 5 정상 표본이 모자란다. |
| **평균 + 표준편차로 요약 (unfolding 대신)** | 웨이퍼마다 시점 수가 다르다(정상 약 95–112, 결함 56–108). 평균은 수준 이동을, 표준편차는 흔들림을 잡는다. He Chuck 결함은 표준편차 특징으로 드러났다. | 시점별 펼침(MPCA): 정렬·보간이 필요하고, n = 73에 수천 차원이 되어 한계 추정이 불안정하다. **잃는 것**: 궤적 모양(언제 튀었나). 한계에 기록했다. |
| **분할과 누수 통제** | 실험별 이름순(= 런 순서로 가정)에서 3장마다 1장을 held-out으로 뺐다. 실험마다 정상이 고르게 들어간다. 결함 21장은 한계·특징·하이퍼파라미터 어디에도 쓰지 않았다. | 무작위 분할: 실험 구성이 치우칠 수 있다. 결함으로 임계 튜닝: 검출률이 부풀려지므로 하지 않았다. |
| **실험별 중심화 (기본) vs 전역** | 데이터 설명문에 실험마다 평균이 다르다고 명시되어 있다. 각 실험의 학습 정상 평균을 빼는 것은 캠페인/PM 후 기준선을 다시 잡는 것과 같다. | 전역 모델도 같이 보고했다. 단변량 오경보 35/35(압력 평균 차이), PCA는 18/21·5/35. 운영에서는 재기준선 절차가 필요하다는 근거로 남겼다. |
| **이론 한계 vs 경험 한계** | 이론 한계(F분포, Jackson–Mudholkar)는 표준이고 재현이 쉽다. 하지만 n = 73에 특징 38개라 학습 잔차가 작게 잡혀서, 학습 정상 경보율이 0.027로 명목치보다 높았다. | LOO 경험 한계: 오경보 0/35지만 검출 8/21. 어느 쪽이 맞는지는 놓친 결함 비용 대 불필요한 정지 비용으로 정할 문제라 **둘 다 보고**했다. |
| **기여도 top-1 일치가 3/21뿐인 것** | 라벨 센서 자신이 거의 움직이지 않았기 때문이다(|z| > 3은 2/21). Q 기여도는 "모델로 설명되지 않는 잔차"가 어디에 있는지를 보여 준다. 그래서 상관이 깨진 보상 변수가 크게 나온다. | 하위시스템 매칭(8/21)을 주 지표로 쓰는 안: 엄격 매칭이 실패한 것을 본 **뒤에** 정의한 매핑이라 검증된 정확도로 쓸 수 없다. 두 결과를 모두 보고하고, 기여도를 "점검 우선순위"로만 쓰기로 했다. |

---

## 한계

- **데이터가 작고 오래됐다.** 1999년 장비 1대, 캠페인 3개, 평가 56장, 분할은 한 번이다. 검출률에 신뢰구간이 없고, 결함 1장이 바뀌면 비율이 약 5%p 움직인다.
- **결함은 의도적으로 주입한 것이다.** 실제 팹에서 생기는 드리프트, 부품 열화, 간헐 결함과는 분포가 다르다. 주입 방식(판독값 처리 포함)은 원 논문으로 확인하지 않았다. 그래서 "보상 액추에이터" 해석은 **[해석]**으로 표시했다.
- **센서 단위와 정의가 파일에 없다.** 변수 이름에서 의미를 추정했다.
- **궤적 정보를 버렸다.** 평균·표준편차 요약이라, step 안 특정 시점에서만 튀는 결함에는 둔감할 수 있다.
- **`RF +8` 웨이퍼는 step 4 시점이 3개뿐**이라 특징값이 step 전이 과도구간에 지배될 수 있다. 이 웨이퍼의 기여도 1위(BCl3 Flow)는 그 영향일 수 있다.
- **"런 순서 = 이름순"은 가정이다.** 단변량 시계열 규칙(Nelson 2–8, EWMA, CUSUM)은 이 가정에 의존한다.
- **원인 확인을 하지 않았다.** 장비를 직접 점검한 것이 아니므로, 하위시스템 해석은 점검 우선순위 제안이지 확인된 원인이 아니다.

---

## 재현 (명령 3개)

```bash
cd etch-fdc
pip install -r requirements.txt
python scripts/download_data.py      # data/MACHINE_Data.mat (sha256 확인 포함)
python src/lam_etch_fdc.py           # results/*.png + results/summary.json 재생성
```

테스트: `pytest` (23개. Nelson 8규칙 발동/미발동, EWMA 한계식, CUSUM, PCA T²/Q·기여도 합 같은 합성 데이터 검증과, README 수치가 `summary.json` 웨이퍼별 표에서 다시 세어지는지 확인).

```
etch-fdc-portfolio/
├── src/            spc_rules.py (SPC/MSPC 모듈), lam_etch_fdc.py (파이프라인)
├── scripts/        download_data.py
├── tests/          test_spc_rules.py, test_pipeline.py
├── results/        그림 6개 + summary.json
├── data/           README.md만 커밋 (데이터는 스크립트로 받음)
└── docs/           interview-prep.md, verification-log.md
```

---

## 연결된 실제 경험

나는 연구실에서 ALD·Sputter 장비를 운용하고 1차 진단을 맡고 있다. 이 분석의 두 질문은 그 일에서 매일 하는 판단과 같다. 첫째, **계측 산포인가 실제 변화인가.** 전구체 평가에서 같은 기판을 XRF로 10회 반복 측정해 측정 오차 범위를 정했고, 그 범위를 벗어난 GPC 변화만 실제 변화로 판단했다. 학습 정상의 산포로 관리 한계를 정하는 것과 같은 구조다. 둘째, **센서가 틀렸나 공정이 틀렸나.** 로드락 진공도 이상 때 정상 게이지를 교차 장착해 원인을 게이지 불량으로 확정했다. ALD leak 의심 때는 MFC 교차검증으로 유량 경로를 하나씩 끊어 솔레노이드 밸브 leak을 특정했다. 이 데이터에서 "결함 센서는 정상으로 읽히는데 다른 센서가 움직였다"는 결과는 같은 질문을 변수 간 상관(Q)으로 푼 것이다.

---

## 투명성

Analysis designed and verified by the author; implementation assisted by Claude Code (AI).
분석 설계(특징·분할·한계·해석)와 결과 검증은 저자가 했고, 코드 구현은 Claude Code의 도움을 받았다. 저자의 재실행·재유도 기록은 [`docs/verification-log.md`](docs/verification-log.md)에 남긴다. 면접 예상 질문은 [`docs/interview-prep.md`](docs/interview-prep.md)에 있다.

같은 저장소의 다른 프로젝트: [SECOM 수율 불량 예측](../README.md) (공정 데이터 불량 예측·drift).

## 데이터 출처와 인용

- Eigenvector Research, *Metal Etch Data for Fault Detection Evaluation*: https://eigenvector.com/data/Etch/index.html (`MACHINE_Data.mat`)
- B.M. Wise, N.B. Gallagher, S.W. Butler, D.D. White, Jr., G.G. Barna, "A comparison of principal component analysis, multiway principal component analysis, trilinear decomposition and parallel factor analysis for fault detection in a semiconductor etch process", *Journal of Chemometrics* **13**(3-4), 379–396 (1999). DOI: [10.1002/(SICI)1099-128X(199905/08)13:3/4<379::AID-CEM556>3.0.CO;2-N](https://doi.org/10.1002/(SICI)1099-128X(199905/08)13:3/4%3C379::AID-CEM556%3E3.0.CO;2-N)

데이터 파일은 재배포 조건이 명시되지 않아 저장소에 포함하지 않았다([`data/README.md`](data/README.md)). 코드는 MIT License.
