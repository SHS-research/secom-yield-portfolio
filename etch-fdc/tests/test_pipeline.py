"""
lam_etch_fdc.py 전처리 도우미 + 커밋된 results/summary.json 내부 일관성 테스트.
실행:  pytest  (저장소 루트)
- 전처리 테스트는 합성 데이터만 사용 (MACHINE_Data.mat 불필요).
- summary 테스트는 README에 인용한 수치가 summary.json 안에서 서로 모순되지 않는지 확인한다
  (예: 집계값 = 웨이퍼별 표에서 다시 센 값). 파이프라인을 다시 돌리면 같은 파일이 재생성된다.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import lam_etch_fdc as fdc  # noqa: E402

SUMMARY = os.path.join(HERE, "..", "results", "summary.json")


# ── 1. 전처리 도우미 (합성) ──────────────────────
def _run(step4_vals, step5_vals):
    """열: Time, Step Number, A, B — step 4/5 구간을 가진 합성 웨이퍼 1장."""
    rows = [[t, 4, a, b] for t, (a, b) in enumerate(step4_vals)]
    rows += [[len(rows) + t, 5, a, b] for t, (a, b) in enumerate(step5_vals)]
    return np.array(rows, dtype=float)


def test_featurize_uses_step4_only_mean_and_std():
    variables = ["Time", "Step Number", "A", "B"]
    run = _run([(1, 10), (3, 10), (5, 10)], [(100, 100), (200, 200)])   # step 5는 무시돼야 함
    F, names, sensors = fdc.featurize([run], variables)
    assert sensors == ["A", "B"]
    assert names == ["A mean", "B mean", "A std", "B std"]
    assert np.allclose(F[0], [3.0, 10.0, 2.0, 0.0])                     # std는 ddof=1


def test_center_per_experiment_removes_campaign_offset_using_train_only():
    F = np.array([[0.0], [2.0], [100.0], [10.0], [12.0], [999.0]])
    exps = np.array(["29", "29", "29", "31", "31", "31"])
    train = np.array([True, True, False, True, True, False])          # 3번째 행은 학습 평균에 안 들어감
    G = fdc.center(F, exps, train, "per_experiment")
    assert np.allclose(G[:, 0], [-1, 1, 99, -1, 1, 988])
    assert np.allclose(fdc.center(F, exps, train, "global"), F)


def test_rates_counts_and_denominators():
    r = fdc.rates(np.array([True, True, False]), np.array([False, True, False, False]))
    assert (r["detected"], r["n_fault"], r["false_alarms"], r["n_normal_test"]) == (2, 3, 1, 4)
    assert r["detection_rate"] == round(2 / 3, 3) and r["false_alarm_rate"] == 0.25


def test_experiment_id_from_wafer_name():
    assert fdc.experiment_of("l2915.txm") == "29"
    assert fdc.experiment_of("l3301.txm") == "33"


# ── 2. 커밋된 summary.json 내부 일관성 ──────────
def _summary():
    with open(SUMMARY, encoding="utf-8") as f:
        return json.load(f)


def test_split_sizes_and_no_fault_in_training():
    s = _summary()
    p = s["preprocessing"]
    assert p["n_train_normal"] + p["n_heldout_normal"] == s["dataset"]["n_calibration_normal"] == 108
    assert s["dataset"]["n_fault"] == 21
    q = s["results"]["per_experiment"]["pca"]["Q"]
    assert (q["n_fault"], q["n_normal_test"]) == (21, 35)


def test_headline_numbers_recount_from_per_wafer_table():
    pca = _summary()["results"]["per_experiment"]["pca"]
    rows = pca["contributions"]
    cm = pca["contribution_match_on_detected"]
    assert len(rows) == 21
    assert sum(abs(r["labeled_sensor_mean_z"]) > 3 for r in rows) == cm["labeled_sensor_abs_z_gt3"] == 2
    det = [r for r in rows if r["detected"]]
    assert len(det) == pca["T2_or_Q"]["detected"] == 21
    assert sum(r["top1_match"] for r in det) == cm["top1_match"] == 3
    assert sum(r["top3_match"] for r in det) == cm["top3_match"] == 5
    assert (pca["Q"]["detected"], pca["Q"]["false_alarms"]) == (21, 6)
    assert (pca["T2"]["detected"], pca["T2"]["false_alarms"]) == (11, 0)
    loo = pca["empirical_loo_limits"]["T2_or_Q"]
    assert (loo["detected"], loo["false_alarms"]) == (8, 0)


def test_univariate_shewhart_vs_pca_gap():
    r = _summary()["results"]["per_experiment"]
    sh = r["univariate"]["any_key_sensor"]["shewhart_rule1"]
    assert (sh["detected"], sh["false_alarms"]) == (4, 0)
    assert r["pca"]["Q"]["detected"] > sh["detected"]
