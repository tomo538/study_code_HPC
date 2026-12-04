#!/usr/bin/env python3
"""
同じ1点を rtol=1e-5〜1e-9（atol は rtol の 1e-3 倍）で最適化・評価し、結果が変わらないか（収束しているか）を比べる。
条件: cond 31（3人, taux 23.8 / 24.025 / 24.475, BACK 8h, 8日間）
パラメータ: 高精度 brute_force の最良点（ts=500, pre_optlux=1350, on_time=14, off_time=23）
今のコード、睡眠中は最適化しない。既存のコードは書き換えない。

比べるもの:
  - target, 達成日（これまでどおり）
  - 体内時計の推移: 最適化の最後の評価のときの各人の状態 (x, xc) から位相を求め、
    最適化期間中の位相が rtol=1e-9 の位相と何時間違うか（平均・最大）
  - 最終時刻での目標との位相の差 [h]
  - 照明（制御できる時間帯の 0.1時間ごとの照度）の rtol=1e-9 との差
"""
import os
import sys
import copy
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "off_time_check", "rtol収束の確認_cond31")
TAUX, BACK, DAYS = [23.8, 24.025, 24.475], 8.0, 8
PARAMS = dict(ts=500, pre_optlux=1350.0, on_time=14.0, off_time=23.0)
RTOLS = [1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
REF = 1e-9


def phase(x, xc):
    return -np.arctan2(xc, x)


def run(rtol):
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.vdp_forger99_model.SOLVER_RTOL = rtol
    bom.vdp_forger99_model.SOLVER_ATOL = rtol * 1e-3
    it = {"n": 0}

    def counting(iterable, *a, **k):
        for x in iterable:
            it["n"] += 1
            yield x

    bom.tqdm = counting
    last = {}
    orig = bom.J_calc_for_everyhour

    def recording(models, opt, tf_idx, t0_idx, Jth, dt):
        last.update(results=[m.results[:, :2].copy() for m in models], opt=copy.deepcopy(opt),
                    t0_idx=t0_idx, tf_idx=tf_idx, dt=dt)
        return orig(models, opt, tf_idx, t0_idx, Jth, dt)

    bom.J_calc_for_everyhour = recording
    start = time.time()
    final_J, Each_J, gc, schedule, _, _, days, _ = bom.run_single_optimization(
        optimize_days=DAYS, back_time=BACK, taux=TAUX, **PARAMS)
    r = {"rtol": rtol, "target": float(-10 * np.sum(Each_J[:, 0])), "final_J": float(final_J[0]),
         "goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(days)),
         "iterations": it["n"], "seconds": round(time.time() - start)}
    for i, d in enumerate(days, 1):
        r[f"goal_achieved_day_{i}"] = float(d)
        r[f"Each_J_{i}"] = float(Each_J[i - 1, 0])
    # 最適化期間（t0〜tf）の各人の位相と、目標との位相の差
    t0, tf = last["t0_idx"], last["tf_idx"]
    idx = np.arange(t0, tf + 1)
    ph, diff_to_target = [], []
    for i, res in enumerate(last["results"]):
        opt = np.asarray(last["opt"][i])
        p = phase(res[idx, 0], res[idx, 1])
        pt = phase(opt[idx % len(opt), 0], opt[idx % len(opt), 1])
        ph.append(p)
        diff_to_target.append(np.angle(np.exp(1j * (p - pt))) * 24 / (2 * np.pi))
    return r, np.asarray(schedule, dtype=float), np.array(ph), np.array(diff_to_target), idx * last["dt"]


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(RTOLS)) as pool:
        out = pool.map(run, RTOLS)
    k = RTOLS.index(REF)
    ref_sched, ref_ph = out[k][1], out[k][2]
    rows, traj = [], []
    for (r, sched, ph, dtt, hours) in out:
        d = np.abs(np.angle(np.exp(1j * (ph - ref_ph)))) * 24 / (2 * np.pi)   # [人数, 時刻] の位相の差 [h]
        r["clock_diff_vs_1e-9_mean_h"] = float(d.mean())
        r["clock_diff_vs_1e-9_max_h"] = float(d.max())
        for i in range(len(TAUX)):
            r[f"clock_diff_vs_1e-9_max_h_{i + 1}"] = float(d[i].max())
            r[f"phase_diff_to_target_at_end_h_{i + 1}"] = float(dtt[i, -1])
        r["schedule_mean_abs_diff_vs_1e-9_lux"] = float(np.abs(sched - ref_sched).mean())
        r["schedule_max_abs_diff_vs_1e-9_lux"] = float(np.abs(sched - ref_sched).max())
        rows.append(r)
        for i in range(len(TAUX)):
            for j in range(0, len(hours), 5):
                traj.append({"rtol": r["rtol"], "person": i + 1, "hour": hours[j],
                             "phase_diff_to_target_h": dtt[i, j], "clock_diff_vs_1e-9_h": d[i, j]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_1e-5_to_1e-9.csv"), index=False)
    pd.DataFrame(traj).to_csv(os.path.join(OUT, "clock_trajectory_1e-5_to_1e-9.csv"), index=False)
    np.save(os.path.join(OUT, "schedules_1e-5_to_1e-9.npy"), np.array([o[1] for o in out]))


if __name__ == "__main__":
    main()
