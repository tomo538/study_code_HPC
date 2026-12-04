#!/usr/bin/env python3
"""
最適化ループ1周あたりの照度の移動量の上限（max_move=50、睡眠中の SLEEP_MAX_MOVE）を外し、
ts を低めにして最適化が機能するかを見る。
cond 31（3人, taux 23.8/24.025/24.475, BACK 8h, 8日間）、pre_optlux=1350, on_time=14, off_time=23、
rtol=1e-7（収束した精度）。ts = 5, 20, 50, 150。終了条件はいつもどおり。
照度の範囲（l_j_min〜MAX_LUX）の制限は残す。
毎回の J と、1周ごとの移動量（上限をかける前）の最大値を記録する。
既存のコードは書き換えない（run_single_optimization のソースをこのスクリプトの中でだけ置き換えて使う）。
"""
import os
import sys
import inspect
import textwrap
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "off_time_check", "移動量上限なし_cond31")
TAUX, BACK, DAYS = [23.8, 24.025, 24.475], 8.0, 8
PARAMS = dict(pre_optlux=1350.0, on_time=14.0, off_time=23.0)
TS_LIST = [5, 20, 50, 150]
RTOL = 1e-7
BIG = 10**9


def patched():
    src = textwrap.dedent(inspect.getsource(bom.run_single_optimization))
    for old, new in [("    max_move = 50\n", f"    max_move = {BIG}\n"),
                     ("        l_j[:, 1]  += clipped\n",
                      "        _MOVES.append((iteration, float(np.abs(move_amount).max()), float(ts_current)))\n"
                      "        l_j[:, 1]  += clipped\n")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = {}
    exec(compile(src, "patched_run_single_optimization", "exec"), bom.__dict__, ns)
    return ns["run_single_optimization"]


def run(ts):
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.SLEEP_MAX_MOVE = BIG
    bom.vdp_forger99_model.SOLVER_RTOL = RTOL
    bom.vdp_forger99_model.SOLVER_ATOL = RTOL * 1e-3
    bom.tqdm = lambda it, **k: it
    bom._MOVES = []
    calls = []
    orig = bom.J_calc_for_everyhour

    def recording(*a, **k):
        out = orig(*a, **k)
        calls.append(float(np.asarray(out[0]).reshape(-1)[0]))
        return out

    bom.J_calc_for_everyhour = recording
    start = time.time()
    final_J, Each_J, gc, _, _, _, days, _ = patched()(ts=ts, optimize_days=DAYS, back_time=BACK, taux=TAUX, **PARAMS)
    mv = np.array([m[1] for m in bom._MOVES]) if bom._MOVES else np.array([0.0])
    r = {"ts": ts, "rtol": RTOL, "iterations": len(calls) - 2, "initial_J": calls[0], "final_J": float(final_J[0]),
         "goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(days)),
         "max_move_any_iter": float(mv.max()), "median_max_move_per_iter": float(np.median(mv)),
         "iters_over_50": int((mv > 50).sum()), "seconds": round(time.time() - start)}
    for i, d in enumerate(days, 1):
        r[f"goal_achieved_day_{i}"] = float(d)
    hist = [{"ts": ts, "call": k, "J": j} for k, j in enumerate(calls)]
    moves = [{"ts": ts, "iteration": it, "max_move": m, "ts_current": t} for it, m, t in bom._MOVES]
    return r, hist, moves


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(TS_LIST)) as pool:
        out = pool.map(run, TS_LIST)
    res = pd.DataFrame([o[0] for o in out])
    res.to_csv(os.path.join(OUT, "results.csv"), index=False)
    pd.DataFrame([h for o in out for h in o[1]]).to_csv(os.path.join(OUT, "J_history.csv"), index=False)
    pd.DataFrame([m for o in out for m in o[2]]).to_csv(os.path.join(OUT, "moves.csv"), index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
