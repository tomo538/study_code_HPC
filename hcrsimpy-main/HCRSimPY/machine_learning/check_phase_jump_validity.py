#!/usr/bin/env python3
"""
cond 111 で見えた「位相の急な跳び」が、計算のバグか、モデル本来の動きかを確かめる。
  1. 状態の不連続: 最適化コードが返した状態 (x, xc, n) に、0.1時間の1ステップで不自然に大きな変化がないか
  2. 独立した再計算: 最適化で得た照明スケジュールを、最適化コードを通さずに、t=0 から別の解法
     （DOP853, rtol=1e-10, atol=1e-12, max_step=0.05h）で積分し直し、同じ跳びが出るか
  3. 振れ幅: 跳びの前後で、リズムの振れ幅 R = sqrt(x^2 + xc^2) が小さくなっているか
最適化の設定は brute_force と同じ（rtol=1e-5、睡眠中は最適化しない）。既存のコードは書き換えない。
"""
import os
import sys
import copy
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import scipy.integrate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "off_time_check", "位相の跳びの検証_cond111")
BACK, TAUX, DAYS = 12.0, [23.8, 24.25], 12
POINTS = [("off21（達成）", 500, 1200.0, 14.0, 21.0), ("off19（未達成）", 500, 1200.0, 14.0, 19.0)]


def phase_h(x, xc):
    return -np.arctan2(xc, x)


def run(point):
    name, ts, pre, on, off = point
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.vdp_forger99_model.SOLVER_RTOL = 1e-5
    bom.vdp_forger99_model.SOLVER_ATOL = 1e-8
    bom.tqdm = lambda it, **k: it
    last = {}
    orig = bom.J_calc_for_everyhour

    def recording(models, opt, tf_idx, t0_idx, Jth, dt):
        last.update(results=[m.results.copy() for m in models], light=[np.array(m.light_schedule, dtype=float) for m in models],
                    tgrid=models[0].ts.copy(), opt=copy.deepcopy(opt), t0_idx=t0_idx, tf_idx=tf_idx, dt=dt)
        return orig(models, opt, tf_idx, t0_idx, Jth, dt)

    bom.J_calc_for_everyhour = recording
    _, _, gc, _, _, _, days, _ = bom.run_single_optimization(
        ts=ts, optimize_days=DAYS, pre_optlux=pre, on_time=on, off_time=off, back_time=BACK, taux=TAUX)

    rows, checks = [], []
    tg, dt = last["tgrid"], last["dt"]
    for i, res in enumerate(last["results"]):
        # 2. 独立した再計算（同じモデル式・同じ照明、最適化コードは通さない）
        m = bom.vdp_forger99_model(TAUX[i], tg[-1], dt)
        m.light_schedule = last["light"][i]
        r = sp.integrate.solve_ivp(m.derv, (tg[0], tg[-1]), res[0], t_eval=tg, method="DOP853",
                                   rtol=1e-10, atol=1e-12, max_step=0.05)
        ind = r.y.T
        opt = np.asarray(last["opt"][i])
        spd = len(opt)
        idx = np.arange(len(tg))
        tgt = phase_h(opt[idx % spd, 0], opt[idx % spd, 1])
        d_opt = np.unwrap(np.angle(np.exp(1j * (phase_h(res[:, 0], res[:, 1]) - tgt)))) * 24 / (2 * np.pi)
        d_ind = np.unwrap(np.angle(np.exp(1j * (phase_h(ind[:, 0], ind[:, 1]) - tgt)))) * 24 / (2 * np.pi)
        R = np.hypot(res[:, 0], res[:, 1])
        step = np.abs(np.diff(res[:, :2], axis=0)).max(axis=1)
        # 1ステップの変化の目安: 振れ幅 R の円を 24 時間で一周する速さ × dt の数倍
        k = int(np.argmax(step))
        jump_k = int(np.argmin(np.diff(d_opt[last["t0_idx"]:]))) + last["t0_idx"]   # 位相の差が一番速く減った時刻
        checks.append({
            "point": name, "person": i + 1, "taux": TAUX[i], "goal_complete": bool(gc),
            "goal_achieved_day": float(days[i]),
            "max_step_change_xy": float(step.max()), "at_hour": float(tg[k]),
            "median_step_change_xy": float(np.median(step)),
            "step_at_t0": float(step[last["t0_idx"] - 1]),
            "max_abs_diff_x_vs_independent": float(np.abs(res[:, 0] - ind[:, 0]).max()),
            "max_abs_diff_phase_h_vs_independent": float(np.abs(d_opt - d_ind).max()),
            "fastest_phase_change_hour": float(tg[jump_k]),
            "R_min_after_t0": float(R[last["t0_idx"]:].min()),
            "R_min_hour": float(tg[last["t0_idx"] + int(np.argmin(R[last["t0_idx"]:]))]),
            "R_median_before_t0": float(np.median(R[:last["t0_idx"]])),
        })
        for j in range(0, len(tg), 2):
            rows.append({"point": name, "person": i + 1, "hour": tg[j], "phase_diff_opt_h": d_opt[j],
                         "phase_diff_independent_h": d_ind[j], "R": R[j], "light": last["light"][i][j]})
    return rows, checks, last["t0_idx"] * dt


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(POINTS)) as pool:
        out = pool.map(run, POINTS)
    traj = pd.DataFrame([r for rows, _, _ in out for r in rows])
    chk = pd.DataFrame([c for _, cs, _ in out for c in cs])
    t0h = out[0][2]
    traj.to_csv(os.path.join(OUT, "trajectory.csv"), index=False)
    chk.to_csv(os.path.join(OUT, "checks.csv"), index=False)

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    for col, (name, *_rest) in enumerate(POINTS):
        d = traj[(traj.point == name) & (traj.person == 1)]
        x = d.hour / 24
        a = axes[0, col]
        a.plot(x, d.phase_diff_opt_h, color="#2a78d6", lw=2, label="最適化コードの結果")
        a.plot(x, d.phase_diff_independent_h, color="#eb6834", lw=1, ls="--", label="独立に再計算（DOP853, rtol=1e-10）")
        a.set_ylabel("目標との位相の差 [h]")
        a.set_title(f"{name}：1人目（taux=23.8）")
        a.legend(fontsize=8, frameon=False)
        axes[1, col].plot(x, d.R, color="#1baf7a", lw=1.5)
        axes[1, col].set_ylabel("振れ幅 R")
        axes[2, col].plot(x, d.light, color="#eda100", lw=1)
        axes[2, col].set_ylabel("照度 [lux]")
        axes[2, col].set_xlabel("日")
        for r in range(3):
            axes[r, col].axvline(t0h / 24, color="#bbbbbb", lw=1, ls=":")
            axes[r, col].grid(color="#e5e5e5")
            axes[r, col].set_xlim(t0h / 24 - 1, None)
    fig.suptitle("cond 111：位相の跳びの検証（1人目）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "phase_jump_check.png"), dpi=150)


if __name__ == "__main__":
    main()
