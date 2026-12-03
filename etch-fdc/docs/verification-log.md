# Verification log (저자 직접 작성용 템플릿)

> 이 파일은 **저자가 직접 채운다.** 코드 구현은 Claude Code의 도움을 받았으므로, 저자가 무엇을 직접 다시 실행하고 어떤 결정을 스스로 다시 유도했는지를 여기에 기록한다.
> 아직 작성된 항목은 없다. 아래 빈칸은 미리 채우지 않았다.

## 작성 방법

- 항목 하나 = 확인 작업 하나. 날짜, 실행한 명령, 확인한 수치, 관찰을 적는다.
- 수치는 `results/summary.json`이나 터미널 출력에서 그대로 옮긴다.
- 결과가 README와 다르면 그대로 적고 원인을 찾는다. README를 먼저 고치지 않는다.

## 체크리스트 (참고용)

- [ ] `python scripts/download_data.py` → sha256 일치 확인
- [ ] `python src/lam_etch_fdc.py` → summary.json 주요 수치(Q 21/21·6/35, Shewhart 4/21, LOO 8/21·0/35)
- [ ] `pytest` → 전체 통과
- [ ] step 4 선택과 평균·표준편차 요약의 이유, 잃는 정보를 내 말로 설명
- [ ] 이론 한계 vs LOO 한계 트레이드오프를 내 말로 설명
- [ ] 실험별 중심화를 빼면 단변량 오경보 35/35가 되는 이유 확인
- [ ] 기여도 top-1 3/21과 라벨 센서 |z| > 3 2/21을 연결해 설명
- [ ] 그림 2(I-MR)와 그림 5(기여도)를 직접 다시 그려 봄
- [ ] Wise et al. 1999 원문에서 결함 주입 방식 확인 (README에 [해석]으로 둔 부분)

---

## AI 재현 기록 (작성: Claude Code, 저자 기록 아님)

> 아래는 구현을 도운 AI가 공개 저장소의 재현성을 확인한 기록이다. 저자 본인의 검증은 "기록" 절에 따로 적는다.

- 날짜: 2026-12-03
- 환경: Windows 11, Python 3.13.13
- 절차: 공개 저장소를 새 폴더에 `git clone`(커밋 `46f4be5`) → `python scripts/download_data.py` → `python -m pytest -q` → `python src/lam_etch_fdc.py` 순서로 실행
- 결과:
  - 데이터 파일 2,170,264 bytes, sha256 `8d4e40f2c692c0a80a3e307665d31207037f52ed4bba89ecad60d8de86aa24c7`. 스크립트에 기록된 값과 일치
  - 테스트 23개 모두 통과
  - 다시 만든 `results/summary.json`이 커밋된 파일과 내용이 완전히 같음
  - 콘솔 `[per_experiment]` 블록: Shewhart 4/21·FA 0/35, Nelson 8규칙 10/21·7/35, EWMA 4/21·2/35, CUSUM 3/21·1/35, T² 11/21·0/35, Q 21/21·6/35, Isolation Forest 1/21·0/35, LOO 한계 8/21·0/35. README 표와 일치
- 확인하지 못한 것: 원 논문(Wise et al., 1999)의 결함 주입 방식. README의 [해석] 부분은 그대로 열려 있음

## 기록 (저자 작성)

### 항목 1

- 날짜: 2026-12-03
- 실행한 명령: `python src/lam_etch_fdc.py` (본인 PC에서 직접 실행)
- 확인한 수치 (터미널 출력 그대로):
  - `[per_experiment]`: Shewhart 4/21·FA 0/35, Nelson 8규칙 10/21·FA 7/35, EWMA 4/21·FA 2/35, CUSUM 3/21·FA 1/35, PCA T² 11/21·FA 0/35, PCA Q 21/21·FA 6/35, Isolation Forest 1/21·FA 0/35 (AUC PCA 1.0 vs IF 0.947), 기여도 top1 3/21·top3 5/21, 라벨 센서 |z|>3 2/21, LOO 한계 8/21·FA 0/35 (학습 정상 경보율 0.027)
  - `[global]` (실험별 중심화 없음): Shewhart·Nelson·EWMA 21/21·FA 35/35, CUSUM 19/21·FA 35/35, PCA T² 5/21·FA 0/35, PCA Q 18/21·FA 5/35, Isolation Forest 1/21·FA 0/35 (AUC PCA 0.974 vs IF 0.837), LOO 한계 3/21·FA 0/35
- 다시 유도한 결정: (작성 예정)
- 관찰 / README와 다른 점: README 표의 수치와 모두 같음

### 항목 2

- 날짜:
- 실행한 명령:
- 확인한 수치:
- 다시 유도한 결정:
- 관찰 / README와 다른 점:

### 항목 3

- 날짜:
- 실행한 명령:
- 확인한 수치:
- 다시 유도한 결정:
- 관찰 / README와 다른 점:
