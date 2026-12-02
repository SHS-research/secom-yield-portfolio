# data/

이 폴더의 데이터 파일은 저장소에 포함하지 않는다. 아래 명령으로 받는다.

```bash
python scripts/download_data.py
```

## 출처

- **Metal Etch Data for Fault Detection Evaluation**, Eigenvector Research — https://eigenvector.com/data/Etch/index.html
- 파일: `MACHINE_Data.mat` (2,170,264 bytes, sha256 `8d4e40f2…aa24c7`, 2026-12-03 다운로드). 같은 페이지의 `OES_DATA.mat`, `RFM_DATA.mat`는 쓰지 않는다.
- 인용: B.M. Wise, N.B. Gallagher, S.W. Butler, D.D. White, Jr., G.G. Barna, "A comparison of principal component analysis, multiway principal component analysis, trilinear decomposition and parallel factor analysis for fault detection in a semiconductor etch process", *Journal of Chemometrics* 13(3-4), 379–396 (1999). DOI: [10.1002/(SICI)1099-128X(199905/08)13:3/4<379::AID-CEM556>3.0.CO;2-N](https://doi.org/10.1002/(SICI)1099-128X(199905/08)13:3/4%3C379::AID-CEM556%3E3.0.CO;2-N) (Crossref에서 확인)

## 이용 조건

원 페이지에 명시적 라이선스 문구가 없다. 등록 없이 공개 다운로드로 제공되고 "fault detection evaluation" 용도로 소개되어 있다. 그래서 이 저장소는 파일을 재배포하지 않고 다운로드 스크립트만 제공하며, 위 논문을 인용한다.

## 구조 (scipy.io.loadmat로 확인)

최상위 변수 `LAMDATA` (1×1 struct): `calibration` 정상 108장, `test` 결함 21장, `calib_names`/`test_names` (예: `l2901.txm` = 실험 29), `fault_names` (`TCP +50`, `RF -12`, `Pr +3`, `BCl3 +5`, `Cl2 -5`, `He Chuck` 등), `variables` 21개.

21개 열: `Time`, `Step Number` + 센서 19개 — `BCl3 Flow`, `Cl2 Flow`, `RF Btm Pwr`, `RF Btm Rfl Pwr`, `Endpt A`, `He Press`, `Pressure`, `RF Tuner`, `RF Load`, `RF Phase Err`, `RF Pwr`, `RF Impedance`, `TCP Tuner`, `TCP Phase Err`, `TCP Impedance`, `TCP Top Pwr`, `TCP Rfl Pwr`, `TCP Load`, `Vat Valve`. 단위는 파일에 없다(raw 값).

데이터 설명문: 실험 29/31/33은 몇 주 간격으로 진행되어 실험마다 평균이 다르고 공분산 구조도 약간 다르다. 파일에는 step 4·5만 있으며, 결함 `RF +8` 웨이퍼는 step 4 시점이 3개뿐이다.
