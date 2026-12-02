"""
LAM 9600 금속 식각 FDC/SPC 분석 (공개 데이터 트랙)
실행: python src/lam_etch_fdc.py       (저장소 루트에서; 경로는 이 파일 위치 기준으로 잡으므로 다른 곳에서도 동작)
출력: results/lam_etch_*.png  +  results/summary.json  +  터미널 요약
데이터: data/MACHINE_Data.mat  (python scripts/download_data.py 로 받음. Eigenvector Research "Metal Etch Data";
        Wise et al., J. Chemometrics 13 (1999) 379-396). 출처·변수 설명은 data/README.md
설치: pip install -r requirements.txt

무엇을 하는가: 정상(calibration) 108장 vs 의도적 결함(test) 21장 웨이퍼의 장비 센서(MACHINE) 궤적을
    웨이퍼당 특징으로 요약한 뒤, (1) 단변량 SPC(I-MR + Nelson 8규칙, EWMA, CUSUM),
    (2) 다변량 PCA(T², Q) + 기여도 → 결함 라벨 변수와 일치 여부, (3) Isolation Forest 비교.

전처리 결정 (README에도 기록):
  - 파일에는 step 4, 5만 들어 있다. step 4(주 식각, main etch)만 사용 — 과식각 step 5는 endpoint
    이후 구간이라 웨이퍼마다 길이·의미가 다르고, 정상 1장은 step 5가 아예 없다.
  - 특징 = step 4 구간의 센서별 평균 + 표준편차 (Time, Step Number 제외 19센서 → 38특징).
    학습 정상에서 분산 0인 특징은 제거.
  - 분할: 실험(29/31/33)별로 웨이퍼 이름순(=런 순서로 가정) 정렬, 3장마다 1장을 held-out 정상.
    모든 한계·스케일·모델은 학습 정상에서만 적합. 결함 21장은 평가에만 사용(튜닝 없음).
  - 실험 간 평균이 다르다(데이터 설명문 명시). 기본 = 실험별 중심화(각 실험의 학습 정상 평균을 뺌,
    캠페인/PM 후 재기준선 설정에 해당). 비교용으로 전역 모델(중심화 없음)도 같이 보고한다.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve

import spc_rules as sr

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── 설정 ─────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "MACHINE_Data.mat")
OUT_DIR = os.path.join(ROOT, "results")
STEEL, CORAL = "steelblue", "coral"
MAIN_STEP = 4
ALPHA = 0.01                 # PCA T²/Q 한계 유의수준 (99%)
VAR_TARGET = 0.80            # PCA 성분 수: 누적 설명분산 80%에 도달하는 최소 k
EWMA_LAM, EWMA_L = 0.2, 3.0
CUSUM_K, CUSUM_H = 0.5, 5.0
# 결함 라벨 접두어 → 그 결함이 직접 바뀌는 센서 (물리적 대응)
FAULT_SENSOR = {"TCP": "TCP Top Pwr", "RF": "RF Btm Pwr", "Pr": "Pressure",
                "BCl3": "BCl3 Flow", "Cl2": "Cl2 Flow", "He": "He Press"}
KEY_SENSORS = list(dict.fromkeys(FAULT_SENSOR.values()))
# 결함이 '보상 동작'으로 드러날 수 있는 같은 하위시스템 센서 (장비 구조 기반 해석, [추론]).
# 주의: 엄격 매칭(라벨 센서 1개)이 실패한 것을 본 뒤 정의한 사후 해석이므로 두 결과를 모두 보고한다.
FAULT_SUBSYSTEM = {
    "TCP": ["TCP Top Pwr", "TCP Tuner", "TCP Load", "TCP Impedance", "TCP Phase Err", "TCP Rfl Pwr"],
    "RF": ["RF Btm Pwr", "RF Tuner", "RF Load", "RF Impedance", "RF Phase Err", "RF Pwr", "RF Btm Rfl Pwr"],
    "Pr": ["Pressure", "Vat Valve"],
    "BCl3": ["BCl3 Flow", "Pressure", "Vat Valve"],
    "Cl2": ["Cl2 Flow", "Pressure", "Vat Valve"],
    "He": ["He Press"],
}
os.makedirs(OUT_DIR, exist_ok=True)


# ── 1. 로드 & 특징 추출 ───────────────────────────
def load():
    if not os.path.exists(DATA_PATH):
        sys.exit(f"데이터 없음: {DATA_PATH} — 먼저 실행: python scripts/download_data.py")
    s = sio.loadmat(DATA_PATH)["LAMDATA"][0, 0]
    variables = [v.strip() for v in s["variables"]]
    calib = [s["calibration"][i, 0] for i in range(s["calibration"].shape[0])]
    test = [s["test"][i, 0] for i in range(s["test"].shape[0])]
    return {"variables": variables, "calib": calib, "test": test,
            "calib_names": [n.strip() for n in s["calib_names"]],
            "test_names": [n.strip() for n in s["test_names"]],
            "fault_names": [f.strip() for f in s["fault_names"]]}


def featurize(runs, variables):
    """웨이퍼당 step-4 구간 센서별 평균·표준편차."""
    step_col = variables.index("Step Number")
    sensors = [v for v in variables if v not in ("Time", "Step Number")]
    idx = [variables.index(v) for v in sensors]
    F = []
    for r in runs:
        seg = r[r[:, step_col] == MAIN_STEP][:, idx]
        F.append(np.r_[seg.mean(0), seg.std(0, ddof=1)])
    names = [f"{v} mean" for v in sensors] + [f"{v} std" for v in sensors]
    return np.array(F), names, sensors


def experiment_of(name):
    return name[1:3]          # 'l2915.txm' → '29'


# ── 2. 지표 도우미 ────────────────────────────────
def rates(flag_fault, flag_norm):
    return {"detected": int(flag_fault.sum()), "n_fault": int(len(flag_fault)),
            "detection_rate": round(float(flag_fault.mean()), 3),
            "false_alarms": int(flag_norm.sum()), "n_normal_test": int(len(flag_norm)),
            "false_alarm_rate": round(float(flag_norm.mean()), 3)}


def center(F, exps, train_mask, mode):
    """mode='per_experiment': 각 실험의 학습 정상 평균을 뺌. 'global': 그대로."""
    if mode == "global":
        return F.copy()
    G = F.copy()
    for e in np.unique(exps):
        m = (exps == e)
        G[m] -= F[m & train_mask].mean(0)
    return G


# ── 3. 단변량 SPC ─────────────────────────────────
def univariate(G, feat_names, exps, order, is_train, is_fault):
    """키 센서의 step 평균 특징에 I-MR(규칙1) + Nelson 8규칙 + EWMA + CUSUM.
    한계: 학습 정상(시간순, 실험 내 MR)에서. 평가 시퀀스: held-out 정상+결함을 실험별 시간순."""
    res = {}
    test_seq = [i for i in order if not is_train[i]]          # held-out 정상 + 결함 (시간순)
    seq_exp = exps[test_seq]
    fault_seq = is_fault[test_seq]
    any_r1 = np.zeros(len(test_seq), bool)
    any_nel = np.zeros(len(test_seq), bool)
    any_ewma = np.zeros(len(test_seq), bool)
    any_cusum = np.zeros(len(test_seq), bool)
    rule_counts = {}
    charts = {}
    for sensor in KEY_SENSORS:
        j = feat_names.index(f"{sensor} mean")
        tr = [i for i in order if is_train[i]]
        lim = sr.imr_limits(G[tr, j], exps[tr])
        x = G[test_seq, j]
        nel = {r: np.zeros(len(x), bool) for r in range(1, 9)}
        ew = np.zeros(len(x), bool); cu = np.zeros(len(x), bool)
        for e in np.unique(seq_exp):                          # 실험(캠페인)마다 시퀀스 재시작
            m = seq_exp == e
            f = sr.nelson_rules(x[m], lim["mu"], lim["sigma"])
            for r in nel:
                nel[r][m] = f[r]
            ew[m] = sr.ewma(x[m], lim["mu"], lim["sigma"], EWMA_LAM, EWMA_L)[3]
            cu[m] = sr.cusum(x[m], lim["mu"], lim["sigma"], CUSUM_K, CUSUM_H)[2]
        r1 = nel[1]
        any_r1 |= r1; any_nel |= sr.any_rule(nel); any_ewma |= ew; any_cusum |= cu
        res[sensor] = {"limits": {k: round(v, 4) for k, v in lim.items()},
                       "rule1": rates(r1[fault_seq], r1[~fault_seq])}
        rule_counts[sensor] = {f"rule{r}": {"on_fault": int(nel[r][fault_seq].sum()),
                                            "on_normal": int(nel[r][~fault_seq].sum())}
                               for r in range(1, 9)}
        charts[sensor] = {"x": x, "lim": lim, "r1": r1, "nel": sr.any_rule(nel),
                          "ewma": ew, "cusum": cu}
    summary = {
        "per_sensor_rule1": res,
        "any_key_sensor": {
            "shewhart_rule1": rates(any_r1[fault_seq], any_r1[~fault_seq]),
            "nelson_all8": rates(any_nel[fault_seq], any_nel[~fault_seq]),
            "ewma": rates(any_ewma[fault_seq], any_ewma[~fault_seq]),
            "cusum": rates(any_cusum[fault_seq], any_cusum[~fault_seq])},
        "nelson_rule_counts": rule_counts,
    }
    return summary, charts, test_seq, fault_seq, seq_exp


# ── 4. 다변량 PCA + Isolation Forest ─────────────
def multivariate(G, feat_names, sensors, is_train, is_fault, is_test_norm, fault_labels):
    mon = sr.PCAMonitor(var_target=VAR_TARGET, alpha=ALPHA).fit(G[is_train])
    t2, q = mon.t2(G), mon.q(G)
    ft2, fq = t2 > mon.t2_lim_, q > mon.q_lim_
    either = ft2 | fq
    out = {"n_components": mon.k_,
           "cum_explained_var": round(float(np.cumsum(mon.explained_ratio_)[mon.k_ - 1]), 3),
           "t2_limit": round(mon.t2_lim_, 3), "q_limit": round(mon.q_lim_, 3),
           "limit_method": f"T2: F-dist (Tracy-Young-Mason, new obs), Q: Jackson-Mudholkar; alpha={ALPHA}",
           "train_normal_alarm_rate_either": round(float(either[is_train].mean()), 3),
           "T2": rates(ft2[is_fault], ft2[is_test_norm]),
           "Q": rates(fq[is_fault], fq[is_test_norm]),
           "T2_or_Q": rates(either[is_fault], either[is_test_norm])}

    # 경험적 한계: 학습 정상 leave-one-out(같은 k)으로 T²/Q 분포 → 99% 분위수.
    # 이론 한계는 정규성·대표본 가정이라 n=73, 38특징에서는 in-sample 잔차가 작아 한계가 낮게 잡힌다.
    tr_idx = np.where(is_train)[0]
    loo_t2, loo_q = [], []
    for i in tr_idx:
        m_i = sr.PCAMonitor(n_components=mon.k_, alpha=ALPHA).fit(G[tr_idx[tr_idx != i]])
        loo_t2.append(m_i.t2(G[i])[0]); loo_q.append(m_i.q(G[i])[0])
    t2_emp = float(np.quantile(loo_t2, 1 - ALPHA)); q_emp = float(np.quantile(loo_q, 1 - ALPHA))
    e_emp = (t2 > t2_emp) | (q > q_emp)
    out["empirical_loo_limits"] = {
        "method": f"leave-one-out on training normals, {100 * (1 - ALPHA):.0f}th percentile",
        "t2_limit": round(t2_emp, 3), "q_limit": round(q_emp, 3),
        "T2_or_Q": rates(e_emp[is_fault], e_emp[is_test_norm])}

    # 라벨 센서 자체(step 평균)가 학습 정상 대비 몇 σ 움직였나 — 데이터 사실 확인용
    sd_train = G[is_train].std(0, ddof=1); mu_train = G[is_train].mean(0)

    # 기여도 → 센서 단위 합산 (mean·std 특징 합)
    sens_of = np.array([n.rsplit(" ", 1)[0] for n in feat_names])
    contrib_rows, contrib_table = [], []
    for i in np.where(is_fault)[0]:
        use_q = (q[i] / mon.q_lim_) >= (t2[i] / mon.t2_lim_)
        c = (mon.q_contrib(G[i]) if use_q else mon.t2_contrib(G[i]))[0]
        cs = np.array([c[sens_of == s].sum() for s in sensors])
        share = cs / cs.sum()
        top = [sensors[k] for k in np.argsort(cs)[::-1][:3]]
        label = fault_labels[i]
        expected = FAULT_SENSOR[label.split()[0]]
        subsystem = FAULT_SUBSYSTEM[label.split()[0]]
        jm = feat_names.index(f"{expected} mean")
        contrib_rows.append(share)
        contrib_table.append({"fault": label, "detected": bool(either[i]),
                              "statistic_used": "Q" if use_q else "T2",
                              "T2/lim": round(float(t2[i] / mon.t2_lim_), 2),
                              "Q/lim": round(float(q[i] / mon.q_lim_), 2),
                              "top3_sensors": top, "expected_sensor": expected,
                              "expected_rank": int(np.where(np.argsort(cs)[::-1] ==
                                                            sensors.index(expected))[0][0] + 1),
                              "top1_match": top[0] == expected, "top3_match": expected in top,
                              "labeled_sensor_mean_z": round(float((G[i, jm] - mu_train[jm]) / sd_train[jm]), 1),
                              "top1_in_subsystem": top[0] in subsystem})
    det = [r for r in contrib_table if r["detected"]]
    out["contribution_match_on_detected"] = {
        "n_detected": len(det),
        "top1_match": sum(r["top1_match"] for r in det),
        "top3_match": sum(r["top3_match"] for r in det),
        "top1_in_subsystem_posthoc": sum(r["top1_in_subsystem"] for r in det),
        "labeled_sensor_abs_z_gt3": sum(abs(r["labeled_sensor_mean_z"]) > 3 for r in contrib_table)}
    out["contributions"] = contrib_table

    # Isolation Forest — 같은 전처리(중심화 후 학습정상 기준 autoscale), 기본 하이퍼파라미터
    Z = (G - mon.mean_) / mon.std_
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z[is_train])
    score = -iso.score_samples(Z)                     # 클수록 이상
    thr = np.quantile(score[is_train], 1 - ALPHA)     # 학습 정상 99% 분위수
    fiso = score > thr
    pca_score = np.maximum(t2 / mon.t2_lim_, q / mon.q_lim_)
    ev = is_fault | is_test_norm
    y = is_fault[ev].astype(int)
    out_if = {"threshold_rule": "99th percentile of training-normal anomaly score",
              **rates(fiso[is_fault], fiso[is_test_norm]),
              "roc_auc_fault_vs_heldout_normal": round(float(roc_auc_score(y, score[ev])), 3)}
    out["roc_auc_fault_vs_heldout_normal"] = round(float(roc_auc_score(y, pca_score[ev])), 3)
    plot_data = {"t2": t2, "q": q, "mon": mon, "contrib": np.array(contrib_rows),
                 "pca_score": pca_score, "iso_score": score, "ev": ev, "y": y}
    return out, out_if, plot_data


# ── 5. 플롯 ──────────────────────────────────────
def plot_eda(D, is_fault_ix):
    v = D["variables"]
    st, tcol = v.index("Step Number"), v.index("Time")
    show = ["TCP Top Pwr", "RF Btm Pwr", "Pressure", "Cl2 Flow"]
    fi = D["fault_names"].index("TCP +50")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, sname in zip(axes.ravel(), show):
        j = v.index(sname)
        for k, r in enumerate(D["calib"][:36]):
            ax.plot(r[:, tcol], r[:, j], color=STEEL, alpha=0.25, lw=0.8,
                    label="Normal (calib, 36 shown)" if k == 0 else None)
        r = D["test"][fi]
        ax.plot(r[:, tcol], r[:, j], color=CORAL, lw=1.6, label="Fault: TCP +50")
        s5 = r[r[:, st] == 5][0, tcol]
        ax.axvline(s5, color="gray", ls=":", lw=1)
        ax.set_title(f"{sname}  (dotted: step 4 -> 5)")
        ax.set_xlabel("Time [s]"); ax.set_ylabel(f"{sname} [raw units]")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_1_eda_trajectories.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


def plot_imr(charts, fault_seq, sensor, seq_labels):
    c = charts[sensor]; x, lim = c["x"], c["lim"]
    n = np.arange(len(x))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    a1.plot(n, x, "-o", color=STEEL, ms=4, lw=1, label="Held-out normal / fault wafers")
    a1.scatter(n[fault_seq], x[fault_seq], color=CORAL, s=55, zorder=3, label="Induced fault")
    for k in np.where(fault_seq)[0]:
        a1.annotate(seq_labels[k], (n[k], x[k]), fontsize=7, xytext=(3, 4),
                    textcoords="offset points")
    for m, ls in [(0, "-"), (3, "--"), (-3, "--")]:
        a1.axhline(lim["mu"] + m * lim["sigma"], color="gray", ls=ls, lw=1)
    a1.scatter(n[c["nel"] & ~c["r1"]], x[c["nel"] & ~c["r1"]], marker="s", facecolor="none",
               edgecolor="black", s=80, label="Nelson rule 2-8 only")
    a1.set_ylabel(f"{sensor} step-4 mean\n(centered per experiment)")
    a1.set_title(f"I-MR chart: {sensor} (limits from training normals, sigma = MRbar/1.128)")
    a1.legend(fontsize=8); a1.grid(True, linestyle="--", alpha=0.4)
    mr = np.r_[np.nan, np.abs(np.diff(x))]
    a2.plot(n, mr, "-o", color=STEEL, ms=3, lw=1)
    a2.axhline(lim["mr_ucl"], color="gray", ls="--", lw=1, label="MR UCL = 3.267 MRbar")
    a2.set_ylabel("Moving range"); a2.set_xlabel("Evaluation sequence index (time order)")
    a2.legend(fontsize=8); a2.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_2_imr_tcp.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


def plot_ewma_cusum(charts, fault_seq, seq_exp, sensor):
    c = charts[sensor]; x, lim = c["x"], c["lim"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    n = np.arange(len(x))
    zs, us, ls_, cps, cms = [], [], [], [], []
    for e in np.unique(seq_exp):
        m = seq_exp == e
        z, u, l, _ = sr.ewma(x[m], lim["mu"], lim["sigma"], EWMA_LAM, EWMA_L)
        cp, cm, _ = sr.cusum(x[m], lim["mu"], lim["sigma"], CUSUM_K, CUSUM_H)
        zs.append(z); us.append(u); ls_.append(l); cps.append(cp); cms.append(cm)
    z, u, l = np.concatenate(zs), np.concatenate(us), np.concatenate(ls_)
    cp, cm = np.concatenate(cps), np.concatenate(cms)
    a1.plot(n, z, "-o", color=STEEL, ms=3, lw=1, label=f"EWMA (lambda={EWMA_LAM})")
    a1.plot(n, u, color="gray", ls="--", lw=1, label=f"Limits (L={EWMA_L})"); a1.plot(n, l, color="gray", ls="--", lw=1)
    a1.scatter(n[fault_seq], z[fault_seq], color=CORAL, s=45, zorder=3, label="Induced fault")
    a1.set_ylabel(f"EWMA of {sensor}"); a1.legend(fontsize=8); a1.grid(True, linestyle="--", alpha=0.4)
    a1.set_title("EWMA / CUSUM (statistic reset after alarm; restart per experiment)")
    a2.plot(n, cp / lim["sigma"], color=STEEL, lw=1.2, label="C+ / sigma")
    a2.plot(n, cm / lim["sigma"], color=CORAL, lw=1.2, label="C- / sigma")
    a2.axhline(CUSUM_H, color="gray", ls="--", lw=1, label=f"h = {CUSUM_H}")
    a2.scatter(n[fault_seq], np.maximum(cp, cm)[fault_seq] / lim["sigma"], color="black", s=20,
               zorder=3, label="Fault wafer position")
    a2.set_ylabel("CUSUM [sigma units]"); a2.set_xlabel("Evaluation sequence index (time order)")
    a2.legend(fontsize=8); a2.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_3_ewma_cusum_tcp.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


def plot_t2q(pdat, is_train, is_test_norm, is_fault):
    mon = pdat["mon"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, lim, name in [(axes[0], "t2", mon.t2_lim_, "Hotelling T2"),
                               (axes[1], "q", mon.q_lim_, "Q (SPE)")]:
        v = pdat[key]
        idx = np.arange(len(v))
        ax.scatter(idx[is_train], v[is_train], s=14, color="lightgray", label="Train normal")
        ax.scatter(idx[is_test_norm], v[is_test_norm], s=18, color=STEEL, label="Held-out normal")
        ax.scatter(idx[is_fault], v[is_fault], s=30, color=CORAL, label="Induced fault")
        ax.axhline(lim, color="black", ls="--", lw=1, label=f"99% limit = {lim:.1f}")
        ax.set_yscale("log"); ax.set_xlabel("Wafer index (normals first, then faults)")
        ax.set_ylabel(f"{name} [-]"); ax.set_title(f"{name} (PCA, k={mon.k_})")
        ax.grid(True, linestyle="--", alpha=0.4); ax.legend(fontsize=8)
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_4_t2_q.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


def plot_contrib(pdat, table, sensors):
    C = pdat["contrib"]
    fig, ax = plt.subplots(figsize=(12, 7.5))
    im = ax.imshow(np.clip(C, 0, None), aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(sensors))); ax.set_xticklabels(sensors, rotation=60, ha="right", fontsize=8)
    ylab = [f"{r['fault']} [{r['statistic_used']}{'' if r['detected'] else ', NOT detected'}]" for r in table]
    ax.set_yticks(range(len(table))); ax.set_yticklabels(ylab, fontsize=8)
    for i, r in enumerate(table):
        j = sensors.index(r["expected_sensor"])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=CORAL, lw=2))
    ax.set_title("Sensor contribution share per fault wafer (orange box = labeled fault sensor)")
    ax.set_xlabel("Sensor (step-4 mean + std contributions summed)"); ax.set_ylabel("Fault wafer")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.colorbar(im, ax=ax, label="Contribution share [-]")
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_5_contributions.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


def plot_roc(pdat, auc_pca, auc_if):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ev, y = pdat["ev"], pdat["y"]
    for s, col, lab in [(pdat["pca_score"], STEEL, f"PCA max(T2/lim, Q/lim)  AUC={auc_pca}"),
                        (pdat["iso_score"], CORAL, f"Isolation Forest  AUC={auc_if}")]:
        fpr, tpr, _ = roc_curve(y, s[ev])
        ax.plot(fpr, tpr, color=col, lw=1.8, label=lab)
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    ax.set_xlabel("False alarm rate (held-out normals) [-]"); ax.set_ylabel("Detection rate (faults) [-]")
    ax.set_title(f"ROC: {int(y.sum())} faults vs {int((1 - y).sum())} held-out normals")
    ax.grid(True, linestyle="--", alpha=0.4); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fn = os.path.join(OUT_DIR, "lam_etch_6_pca_vs_iforest_roc.png")
    fig.savefig(fn, dpi=150); print(f"Saved: {fn}"); plt.close(fig)


# ── 6. 실행 ──────────────────────────────────────
def run_mode(F, feat_names, sensors, exps, names, is_train, is_fault, is_test_norm, labels, mode):
    G = center(F, exps, is_train, mode)
    order = np.argsort(names, kind="stable")       # 이름(l29NN…) = 실험·런 순서로 가정
    uni, charts, test_seq, fault_seq, seq_exp = univariate(G, feat_names, exps, order, is_train, is_fault)
    mv, iso, pdat = multivariate(G, feat_names, sensors, is_train, is_fault, is_test_norm, labels)
    return {"univariate": uni, "pca": mv, "isolation_forest": iso}, charts, test_seq, fault_seq, seq_exp, pdat


def main():
    D = load()
    print("Variables:", D["variables"])
    print(f"Calibration wafers: {len(D['calib'])}, test (fault) wafers: {len(D['test'])}")
    Fc, feat_names, sensors = featurize(D["calib"], D["variables"])
    Ft, _, _ = featurize(D["test"], D["variables"])
    F = np.vstack([Fc, Ft])
    names = np.array(D["calib_names"] + D["test_names"])
    exps = np.array([experiment_of(n) for n in names])
    is_fault = np.r_[np.zeros(len(Fc), bool), np.ones(len(Ft), bool)]
    labels = [""] * len(Fc) + D["fault_names"]

    # 분할: 실험별 이름순, 3장마다 1장(i%3==2) held-out
    is_train = np.zeros(len(F), bool)
    for e in np.unique(exps):
        idx = [i for i in np.argsort(names) if exps[i] == e and not is_fault[i]]
        for r, i in enumerate(idx):
            is_train[i] = (r % 3 != 2)
    is_test_norm = ~is_train & ~is_fault

    # 학습 정상에서 분산 0인 특징 제거 (실험별 중심화 후에도 0이면 정보 없음)
    keep = F[is_train].std(0, ddof=1) > 0
    dropped = [n for n, k in zip(feat_names, keep) if not k]
    F = F[:, keep]; feat_names = [n for n, k in zip(feat_names, keep) if k]
    print(f"Features: {len(feat_names)} kept, dropped (zero variance in training normals): {dropped}")
    print(f"Split: train normal {is_train.sum()}, held-out normal {is_test_norm.sum()}, fault {is_fault.sum()}")

    results = {}
    for mode in ["per_experiment", "global"]:
        res, charts, test_seq, fault_seq, seq_exp, pdat = run_mode(
            F, feat_names, sensors, exps, names, is_train, is_fault, is_test_norm, labels, mode)
        results[mode] = res
        if mode == "per_experiment":          # 플롯은 기본 모드로만
            seq_labels = [labels[i] for i in test_seq]
            plot_eda(D, is_fault)
            plot_imr(charts, fault_seq, "TCP Top Pwr", seq_labels)
            plot_ewma_cusum(charts, fault_seq, seq_exp, "TCP Top Pwr")
            plot_t2q(pdat, is_train, is_test_norm, is_fault)
            plot_contrib(pdat, res["pca"]["contributions"], sensors)
            plot_roc(pdat, res["pca"]["roc_auc_fault_vs_heldout_normal"],
                     res["isolation_forest"]["roc_auc_fault_vs_heldout_normal"])

    summary = {
        "dataset": {"source": "Eigenvector Research, Metal Etch Data (MACHINE_Data.mat)",
                    "url": "https://eigenvector.com/data/Etch/index.html",
                    "citation": "Wise, Gallagher, Butler, White, Barna, J. Chemometrics 13 (1999) 379-396",
                    "n_calibration_normal": len(Fc), "n_fault": len(Ft),
                    "experiments": {e: int((exps == e).sum()) for e in np.unique(exps)}},
        "preprocessing": {"step_used": MAIN_STEP,
                          "features": "per-sensor mean and std over step 4 (19 sensors, Time/Step excluded)",
                          "n_features": len(feat_names), "dropped_zero_variance": dropped,
                          "split": "per experiment, name order, every 3rd normal wafer held out",
                          "n_train_normal": int(is_train.sum()),
                          "n_heldout_normal": int(is_test_norm.sum()),
                          "default_mode": "per_experiment (subtract each experiment's training-normal mean)"},
        "settings": {"pca_alpha": ALPHA, "pca_var_target": VAR_TARGET, "ewma_lambda": EWMA_LAM,
                     "ewma_L": EWMA_L, "cusum_k": CUSUM_K, "cusum_h": CUSUM_H,
                     "key_sensors_univariate": KEY_SENSORS, "fault_to_sensor": FAULT_SENSOR},
        "results": results,
    }
    fn = os.path.join(OUT_DIR, "summary.json")
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved: {fn}")

    for mode, r in results.items():
        u, p, i = r["univariate"]["any_key_sensor"], r["pca"], r["isolation_forest"]
        print(f"\n[{mode}]")
        for k, v in u.items():
            print(f"  {k:15s} det {v['detected']}/{v['n_fault']}  FA {v['false_alarms']}/{v['n_normal_test']}")
        for k in ["T2", "Q", "T2_or_Q"]:
            v = p[k]
            print(f"  PCA {k:11s} det {v['detected']}/{v['n_fault']}  FA {v['false_alarms']}/{v['n_normal_test']}")
        print(f"  IForest         det {i['detected']}/{i['n_fault']}  FA {i['false_alarms']}/{i['n_normal_test']}"
              f"  | AUC PCA {p['roc_auc_fault_vs_heldout_normal']} vs IF {i['roc_auc_fault_vs_heldout_normal']}")
        cm = p["contribution_match_on_detected"]
        print(f"  Contribution: top1 {cm['top1_match']}/{cm['n_detected']}, top3 {cm['top3_match']}/{cm['n_detected']}, "
              f"top1 in subsystem (post-hoc) {cm['top1_in_subsystem_posthoc']}/{cm['n_detected']}, "
              f"labeled sensor |z|>3: {cm['labeled_sensor_abs_z_gt3']}/21")
        ee = p["empirical_loo_limits"]["T2_or_Q"]
        print(f"  PCA LOO-limits  det {ee['detected']}/{ee['n_fault']}  FA {ee['false_alarms']}/{ee['n_normal_test']}"
              f"  (theory-limit train-normal alarm rate {p['train_normal_alarm_rate_either']})")
        if mode == "per_experiment":
            for row in p["contributions"]:
                print(f"    {row['fault']:9s} det={row['detected']!s:5s} {row['statistic_used']:2s} "
                      f"top3={row['top3_sensors']}  expected={row['expected_sensor']} (rank {row['expected_rank']}, z={row['labeled_sensor_mean_z']})")


if __name__ == "__main__":
    main()
