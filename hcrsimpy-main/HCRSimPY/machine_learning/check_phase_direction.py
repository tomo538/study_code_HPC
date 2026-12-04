#!/usr/bin/env python3
"""
BACK 12h で目標を達成できる点とできない点で、体内時計の位相が目標に向かってどちら向き
（進める／戻す）に動いているかを確かめる（cond 111: 2人, taux 23.8 / 24.25, BACK 12h, 12日間）。

最適化の最後の評価（J_calc_for_everyhour の最後の呼び出し）のときの各人の状態 (x, xc) と目標 (opt) を記録し、
位相の差 = 実際の位相 − 同じ時刻の目標の位相 を時間（h）に直して、時間とともにどう変わるかを描く。
差が 0 に近づけば目標に到達。どちら側（+ / −）から 0 に近づくかで、動いた向きが分かる。
計算の設定は brute_force と同じ（rtol=1e-5、睡眠中は最適化しない）。既存のコードは書き換えない。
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "off_time_check", "位相の向き_cond111")
BACK, TAUX, DAYS = 12.0, [23.8, 24.25], 12

new_mlp = pd.read_csv(os.path.join(ROOT, "datasets", "off_time_search_MLP", "retrain_MLP_bestband",
                                   "compare_with_brute_force.csv"))
m = new_mlp[(new_mlp.cond_id == 111) & (new_mlp.model == "新しいMLP")].iloc[0]
POINTS = [
    ("off17 (BF)", 500, 1200.0, 14.0, 17.0),
    ("off19 (BF)", 500, 1200.0, 14.0, 19.0),
    ("off21 (BF)", 500, 1200.0, 14.0, 21.0),
    ("off23 (BF)", 500, 1200.0, 14.0, 23.0),
    ("on8 off21 (BF)", 500, 1200.0, 8.0, 21.0),
    ("新しいMLP", int(m.ts), float(m.pre_optlux), float(m.on_time), float(m.off_time)),
]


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
        last.update(results=[mm.results[:, :2].copy() for mm in models], opt=copy.deepcopy(opt),
                    tf_idx=tf_idx, t0_idx=t0_idx, dt=dt)
        return orig(models, opt, tf_idx, t0_idx, Jth, dt)

    bom.J_calc_for_everyhour = recording
    _, Each_J, gc, _, _, _, days, _ = bom.run_single_optimization(
        ts=ts, optimize_days=DAYS, pre_optlux=pre, on_time=on, off_time=off, back_time=BACK, taux=TAUX)
    rows = []
    tf, t0, dt = last["tf_idx"], last["t0_idx"], last["dt"]
    for i, res in enumerate(last["results"]):
        opt = np.asarray(last["opt"][i])
        spd = len(opt)
        idx = np.arange(0, tf + 1, 10)                 # 1時間ごと
        ph = -np.arctan2(res[idx, 1], res[idx, 0])
        ph_t = -np.arctan2(opt[idx % spd, 1], opt[idx % spd, 0])
        diff = np.unwrap(np.angle(np.exp(1j * (ph - ph_t))))
        for k, t in enumerate(idx):
            rows.append({"point": name, "person": i + 1, "taux": TAUX[i], "hour": t * dt,
                         "opt_start_hour": t0 * dt, "phase_diff_h": diff[k] * 24 / (2 * np.pi)})
    summary = {"point": name, "ts": ts, "pre_optlux": pre, "on_time": on, "off_time": off,
               "goal_complete": bool(gc), "goal_achieved_days": "/".join(f"{d:.3f}" for d in days),
               "goal_achieved_day_sum": float(np.sum(days))}
    return rows, summary


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(POINTS)) as pool:
        out = pool.map(run, POINTS)
    traj = pd.DataFrame([r for rows, _ in out for r in rows])
    summ = pd.DataFrame([s for _, s in out])
    traj.to_csv(os.path.join(OUT, "phase_diff.csv"), index=False)
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = ["#eb6834", "#eda100", "#2a78d6", "#1baf7a", "#e87ba4", "#555555"]
    for ax, p in zip(axes, (1, 2)):
        for c, s in zip(colors, summ.to_dict("records")):
            d = traj[(traj.point == s["point"]) & (traj.person == p)]
            ok = "達成" if s["goal_complete"] else "未達成"
            ax.plot(d.hour / 24, d.phase_diff_h, color=c, lw=2 if s["goal_complete"] else 1.5,
                    ls="-" if s["goal_complete"] else "--", label=f"{s['point']}（{ok}）")
        ax.axhline(0, color="#999999", lw=1)
        ax.axvline(d.opt_start_hour.iloc[0] / 24, color="#bbbbbb", lw=1, ls=":")
        ax.set_title(f"{p}人目（taux={TAUX[p - 1]}）")
        ax.set_xlabel("日")
        ax.grid(color="#e5e5e5")
    axes[0].set_ylabel("目標との位相の差 [h]（0 で目標に到達）")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("cond 111（BACK 12h）: 目標との位相の差の時間変化", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "phase_diff.png"), dpi=150)


if __name__ == "__main__":
    main()
