"""
spc_rules.py 검증 테스트 — Nelson 8규칙 발동/미발동, EWMA 한계, CUSUM, PCA T²/Q 평균이동 검출.
실행:  pytest  (저장소 루트)  |  python tests/test_spc_rules.py   (pytest 없이)
합성·결정론적 fixture만 사용 (실데이터 없음). 설치: pip install -r requirements.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import spc_rules as sr  # noqa: E402

MU, SIG = 0.0, 1.0


def _quiet(n=30):
    """어떤 규칙도 걸리지 않는 기준열: ±1.5σ 사이 교대지만 14점 교대는 깨지도록 구성."""
    base = [0.5, -0.5, 1.5, -1.5, 0.2, 0.3, -0.2, -1.2]   # 1σ 밖 점은 이웃하지 않게
    return np.array((base * 10)[:n], dtype=float)


def _only(x, rule):
    f = sr.nelson_rules(x, MU, SIG)
    return f[rule].any(), [r for r in range(1, 9) if r != rule and f[r].any()]


# ── 1. Nelson rules: 기준열은 아무 규칙도 안 걸림 ──
def test_quiet_series_triggers_nothing():
    f = sr.nelson_rules(_quiet(), MU, SIG)
    assert not any(f[r].any() for r in range(1, 9)), {r: np.where(f[r])[0] for r in f}


def test_rule1_beyond_3sigma():
    x = _quiet(); x[10] = 3.5
    f = sr.nelson_rules(x, MU, SIG)
    assert f[1][10] and f[1].sum() == 1
    x[10] = 2.9
    assert not sr.nelson_rules(x, MU, SIG)[1].any()


def test_rule2_nine_same_side():
    x = np.array([-0.5] * 5 + [0.3] * 9 + [-0.5] * 5)
    f = sr.nelson_rules(x, MU, SIG)
    assert f[2][13] and not f[2][12]
    x8 = np.array([-0.5] * 5 + [0.3] * 8 + [-0.5] * 5)
    assert not sr.nelson_rules(x8, MU, SIG)[2].any()


def test_rule3_six_trending():
    x = np.array([0.0, -0.1, 0.1, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5, -0.3])  # 6점 증가: idx 3..8
    f = sr.nelson_rules(x, MU, SIG)
    assert f[3][8] and f[3].sum() == 1
    x5 = np.array([0.0, -0.1, 0.1, -0.1, 0.1, 0.2, 0.3, 0.4, -0.3])     # 5점 증가만
    assert not sr.nelson_rules(x5, MU, SIG)[3].any()


def test_rule4_fourteen_alternating():
    x = np.array([0.2, -0.2] * 7)          # 14점 교대
    assert sr.nelson_rules(x, MU, SIG)[4][13]
    assert not sr.nelson_rules(x[:13], MU, SIG)[4].any()


def test_rule5_two_of_three_beyond_2sigma():
    x = np.array([0.1, -0.1, 2.5, 0.1, 2.4, -0.1])
    f = sr.nelson_rules(x, MU, SIG)
    assert f[5][4]
    y = np.array([0.1, -0.1, 2.5, 0.1, -2.4, -0.1])   # 반대쪽이면 미발동
    assert not sr.nelson_rules(y, MU, SIG)[5].any()


def test_rule6_four_of_five_beyond_1sigma():
    x = np.array([0.0, 1.5, 1.2, 0.3, 1.8, 1.1, 0.0])
    assert sr.nelson_rules(x, MU, SIG)[6][5]
    y = np.array([0.0, 1.5, 1.2, 0.3, 0.8, 1.1, 0.0])   # 5점 중 3점만
    assert not sr.nelson_rules(y, MU, SIG)[6].any()


def test_rule7_fifteen_within_1sigma():
    x = np.array([0.5, -0.5] * 7 + [0.4])   # 15점 모두 ±1σ 안 (교대 14점이 같이 걸리는 건 허용)
    assert sr.nelson_rules(x, MU, SIG)[7][14]
    assert not sr.nelson_rules(x[:14], MU, SIG)[7].any()


def test_rule8_eight_outside_1sigma_both_sides():
    x = np.array([1.5, -1.5, 1.6, 1.4, -1.6, -1.3, 1.2, -1.7])
    assert sr.nelson_rules(x, MU, SIG)[8][7]
    y = x.copy(); y[3] = 0.5
    assert not sr.nelson_rules(y, MU, SIG)[8].any()


# ── 2. EWMA ──
def test_ewma_limits_formula_and_asymptote():
    lam, L = 0.2, 3.0
    z, ucl, lcl, a = sr.ewma(np.full(200, 10.0), 10.0, 2.0, lam=lam, L=L)   # 중심선 고정 → 경보 없음
    assert not a.any()
    w1 = L * 2.0 * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** 2))
    assert np.isclose(ucl[0], 10.0 + w1) and np.isclose(lcl[0], 10.0 - w1)
    assert np.isclose(ucl[-1] - 10.0, L * 2.0 * np.sqrt(lam / (2 - lam)), rtol=1e-6)
    assert np.all(np.diff(ucl[:20]) > 0)               # 시변 한계는 점점 넓어짐


def test_ewma_detects_small_sustained_shift_not_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 50)
    _, _, _, a0 = sr.ewma(noise, 0, 1)
    shifted = np.concatenate([noise, rng.normal(1.0, 1, 50)])   # 1σ 지속 이동
    _, _, _, a1 = sr.ewma(shifted, 0, 1)
    assert a0.sum() <= 1                 # 순수 잡음: 50점 중 경보 0~1 (ARL0≈500 수준)
    assert a1[50:].sum() >= 3            # 1σ 지속 이동: 반복 경보


# ── 3. CUSUM ──
def test_cusum_detects_shift_and_stays_quiet_in_control():
    rng = np.random.default_rng(1)
    _, _, a0 = sr.cusum(rng.normal(0, 1, 100), 0, 1)
    _, _, a1 = sr.cusum(np.r_[np.zeros(20), np.full(20, 1.5)], 0, 1)
    assert a0.sum() == 0
    assert a1[20:].any() and not a1[:20].any()


# ── 4. I-MR ──
def test_imr_sigma_from_moving_range_within_groups():
    x = np.r_[np.zeros(10), np.full(10, 100.0)]   # 그룹 경계 점프만 존재
    g = np.r_[np.zeros(10), np.ones(10)]
    assert sr.imr_limits(x, g)["mr_bar"] == 0      # 그룹 내 MR만 쓰면 점프 무시
    assert sr.imr_limits(x)["mr_bar"] > 0


# ── 5. PCA T² / Q ──
def _correlated(n, rng):
    lat = rng.normal(0, 1, (n, 2))
    W = np.array([[1, 0.8, 0.5, 0, 0, 0.3], [0, 0.2, 0.5, 1, 0.9, 0]])
    return lat @ W + 0.1 * rng.normal(0, 1, (n, 6))


def test_pca_limits_and_false_alarm_rate_reasonable():
    rng = np.random.default_rng(2)
    m = sr.PCAMonitor(n_components=2, alpha=0.01).fit(_correlated(300, rng))
    Xn = _correlated(2000, rng)
    fa_t2 = np.mean(m.t2(Xn) > m.t2_lim_)
    fa_q = np.mean(m.q(Xn) > m.q_lim_)
    assert fa_t2 < 0.03 and fa_q < 0.04, (fa_t2, fa_q)


def test_pca_flags_injected_mean_shift_and_contribution_points_to_it():
    rng = np.random.default_rng(3)
    m = sr.PCAMonitor(n_components=2, alpha=0.01).fit(_correlated(300, rng))
    Xf = _correlated(50, rng)
    Xf[:, 5] += 1.5                     # 변수 5만 평균 이동 (상관구조 위반 → Q)
    assert np.mean(m.q(Xf) > m.q_lim_) > 0.9
    top = np.argmax(m.q_contrib(Xf).mean(0))
    assert top == 5
    Xt = _correlated(50, rng)
    Xt[:, [3, 4]] += 6.0                # 상관구조 따라 큰 이동 → T²
    assert np.mean(m.t2(Xt) > m.t2_lim_) > 0.9
    assert set(np.argsort(m.t2_contrib(Xt).mean(0))[-2:]) == {3, 4}


def test_contributions_sum_to_statistics():
    rng = np.random.default_rng(4)
    m = sr.PCAMonitor(n_components=2).fit(_correlated(100, rng))
    X = _correlated(5, rng)
    assert np.allclose(m.t2_contrib(X).sum(1), m.t2(X))
    assert np.allclose(m.q_contrib(X).sum(1), m.q(X))


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t(); passed += 1; print(f"  ok    {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(0 if _run() else 1)
