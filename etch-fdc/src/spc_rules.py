"""
SPC / MSPC 재사용 모듈 — Nelson 8규칙, I-MR, EWMA, CUSUM, PCA(Hotelling T² + Q/SPE)
실행: 직접 실행하지 않음 (import 전용).  검증: pytest  (tests/test_spc_rules.py)
사용처: src/lam_etch_fdc.py (공개 LAM 9600 식각 데이터 FDC). 순수 numpy/scipy.
설치: pip install numpy scipy

규칙 정의(Nelson, J. Quality Technology 16(4), 1984 / 일반 교재 표기):
  1. 1점이 3σ 밖                       5. 연속 3점 중 2점이 같은 쪽 2σ 밖
  2. 연속 9점이 중심선 같은 쪽          6. 연속 5점 중 4점이 같은 쪽 1σ 밖
  3. 연속 6점이 계속 증가 또는 감소     7. 연속 15점이 모두 ±1σ 안 (층화 의심)
  4. 연속 14점이 위·아래 교대           8. 연속 8점이 모두 ±1σ 밖 (양쪽 혼합 의심)
  패턴이 완성되는 '마지막 점' 인덱스에 True를 표시한다 (실시간 경보 시점과 같음).
"""
import numpy as np
from scipy import stats

D2_N2 = 1.128      # MR(n=2)의 d2 상수: sigma = MRbar / d2
D4_N2 = 3.267      # MR 차트 UCL 계수


# ── 1. Nelson rules ─────────────────────────────
def nelson_rules(x, mu, sigma):
    """x: 1D 시계열, mu/sigma: 학습 정상에서 구한 중심·표준편차.
    반환: {1..8: bool 배열(len(x))} — 각 규칙이 완성되는 점에 True."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    z = (x - mu) / sigma
    out = {r: np.zeros(n, dtype=bool) for r in range(1, 9)}

    def window_rule(w, cond):
        flags = np.zeros(n, dtype=bool)
        for i in range(w - 1, n):
            flags[i] = cond(z[i - w + 1:i + 1])
        return flags

    def alternating(s):
        d = np.sign(np.diff(s))
        return np.all(d != 0) and np.all(d[1:] * d[:-1] < 0)

    out[1] = np.abs(z) > 3
    out[2] = window_rule(9, lambda s: np.all(s > 0) or np.all(s < 0))
    out[3] = window_rule(6, lambda s: np.all(np.diff(s) > 0) or np.all(np.diff(s) < 0))
    out[4] = window_rule(14, alternating)
    out[5] = window_rule(3, lambda s: np.sum(s > 2) >= 2 or np.sum(s < -2) >= 2)
    out[6] = window_rule(5, lambda s: np.sum(s > 1) >= 4 or np.sum(s < -1) >= 4)
    out[7] = window_rule(15, lambda s: np.all(np.abs(s) < 1))
    out[8] = window_rule(8, lambda s: np.all(np.abs(s) > 1))
    return out


def any_rule(flags, rules=range(1, 9)):
    """선택한 규칙 중 하나라도 걸린 점."""
    return np.any([flags[r] for r in rules], axis=0)


# ── 2. I-MR (개별값-이동범위) ─────────────────────
def imr_limits(x_train, groups=None):
    """학습 정상(시간순)에서 I-MR 한계. groups가 주어지면 MR을 그룹(캠페인) 안에서만 계산
    (캠페인 경계의 평균 점프가 단기 σ를 부풀리지 않게). 반환 dict(mu, sigma, mr_bar, mr_ucl)."""
    x = np.asarray(x_train, dtype=float)
    if groups is None:
        mr = np.abs(np.diff(x))
    else:
        g = np.asarray(groups)
        mr = np.concatenate([np.abs(np.diff(x[g == k])) for k in np.unique(g)])
    mr_bar = mr.mean()
    return {"mu": float(x.mean()), "sigma": float(mr_bar / D2_N2),
            "mr_bar": float(mr_bar), "mr_ucl": float(D4_N2 * mr_bar)}


# ── 3. EWMA ─────────────────────────────────────
def ewma(x, mu, sigma, lam=0.2, L=3.0, reset_on_alarm=True):
    """EWMA 통계량과 시변(time-varying) 한계. 반환 (z, ucl, lcl, alarm).
    한계: mu ± L·sigma·sqrt(lam/(2-lam)·(1-(1-lam)^(2t))). 경보 후 z를 mu로 리셋(조치 가정)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    z = np.empty(n); ucl = np.empty(n); lcl = np.empty(n); alarm = np.zeros(n, bool)
    prev, t = mu, 0
    for i in range(n):
        t += 1
        prev = lam * x[i] + (1 - lam) * prev
        w = L * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
        z[i], ucl[i], lcl[i] = prev, mu + w, mu - w
        if prev > mu + w or prev < mu - w:
            alarm[i] = True
            if reset_on_alarm:
                prev, t = mu, 0
    return z, ucl, lcl, alarm


# ── 4. CUSUM (tabular) ──────────────────────────
def cusum(x, mu, sigma, k=0.5, h=5.0, reset_on_alarm=True):
    """표 형식 CUSUM. C+ = max(0, x-(mu+kσ)+C+), C- = max(0, (mu-kσ)-x+C-), 경보: C > hσ.
    반환 (c_plus, c_minus, alarm)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    cp = np.zeros(n); cm = np.zeros(n); alarm = np.zeros(n, bool)
    sp = sm = 0.0
    for i in range(n):
        sp = max(0.0, x[i] - (mu + k * sigma) + sp)
        sm = max(0.0, (mu - k * sigma) - x[i] + sm)
        cp[i], cm[i] = sp, sm
        if sp > h * sigma or sm > h * sigma:
            alarm[i] = True
            if reset_on_alarm:
                sp = sm = 0.0
    return cp, cm, alarm


# ── 5. PCA 모니터링 (Hotelling T² + Q/SPE) ─────────
class PCAMonitor:
    """정상 학습데이터로 autoscale + PCA. 한계:
      T²: Tracy·Young·Mason(1992) 신규 관측치용 F분포  k(n-1)(n+1)/(n(n-k)) · F(k, n-k; 1-α)
      Q : Jackson & Mudholkar(1979) 근사 (잔차 고유값 θ1,θ2,θ3 사용)
    기여도: T² 완전분해 c_j = x_j·(P Λ⁻¹ Pᵀ x)_j (합=T²), Q 기여 e_j² (합=Q)."""

    def __init__(self, n_components=None, var_target=0.80, alpha=0.01):
        self.n_components = n_components
        self.var_target = var_target
        self.alpha = alpha

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, m = X.shape
        self.mean_ = X.mean(0)
        self.std_ = X.std(0, ddof=1)
        if np.any(self.std_ == 0):
            raise ValueError("학습 정상에서 분산 0인 변수가 있습니다 — 호출 전에 제거하세요.")
        Z = (X - self.mean_) / self.std_
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        eig = s ** 2 / (n - 1)
        self.explained_ratio_ = eig / eig.sum()
        k = self.n_components
        if k is None:
            k = int(np.searchsorted(np.cumsum(self.explained_ratio_), self.var_target) + 1)
        self.k_ = k
        self.P_ = vt[:k].T
        self.lam_ = eig[:k]
        # T² 한계
        self.t2_lim_ = float(k * (n - 1) * (n + 1) / (n * (n - k))
                             * stats.f.ppf(1 - self.alpha, k, n - k))
        # Q 한계 (Jackson–Mudholkar)
        res = eig[k:]
        th1, th2, th3 = res.sum(), (res ** 2).sum(), (res ** 3).sum()
        h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
        ca = stats.norm.ppf(1 - self.alpha)
        self.q_lim_ = float(th1 * (ca * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1
                                   + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0))
        return self

    def _z(self, X):
        return (np.atleast_2d(np.asarray(X, dtype=float)) - self.mean_) / self.std_

    def t2(self, X):
        T = self._z(X) @ self.P_
        return np.sum(T ** 2 / self.lam_, axis=1)

    def q(self, X):
        Z = self._z(X)
        E = Z - Z @ self.P_ @ self.P_.T
        return np.sum(E ** 2, axis=1)

    def t2_contrib(self, X):
        Z = self._z(X)
        M = self.P_ @ np.diag(1 / self.lam_) @ self.P_.T
        return Z * (Z @ M)

    def q_contrib(self, X):
        Z = self._z(X)
        return (Z - Z @ self.P_ @ self.P_.T) ** 2
