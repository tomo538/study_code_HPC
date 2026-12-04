#!/usr/bin/env python3
"""
実験記録33で「rtol=1e-5 は終了条件（J_slight_tremor / cost_add_allow）を早く満たして止まるため結果が少し悪い」
と考えた点を確かめる。cond 31（3人, taux 23.8/24.025/24.475, BACK 8h, 8日間）、
点は ts=500, pre_optlux=1350, on_time=14, off_time=23（check_rtol_convergence.py と同じ）。
  A: rtol=1e-5、終了条件を外して 47 回（1e-6〜1e-9 が止まった回数）まで回す
  B: rtol=1e-5、いつもどおり（37 回で止まる）
  C: rtol=1e-7、いつもどおり（47 回、収束した結果の基準）
毎回の J（最適化ループ中の評価）も記録して、A/B と C の経路がいつ分かれるかを見る。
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
OUT = os.path.join(ROOT, "datasets", "off_time_check", "rtol収束の確認_cond31", "終了条件の確認")
TAUX, BACK, DAYS = [23.8, 24.025, 24.475], 8.0, 8
PARAMS = dict(ts=500, pre_optlux=1350.0, on_time=14.0, off_time=23.0)
RUNS = [("A_1e-5_終了条件なし47回", 1e-5, 47), ("B_1e-5_通常", 1e-5, None), ("C_1e-7_通常", 1e-7, None)]


def patched_run_single_optimization(n_iter):
    src = textwrap.dedent(inspect.getsource(bom.run_single_optimization))
    for old, new in [("    max_iterations = 100\n", f"    max_iterations = {n_iter}\n"),
                     ("    cost_add_allow = 3\n", "    cost_add_allow = 10**9\n")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = {}
    exec(compile(src, "patched_run_single_optimization", "exec"), bom.__dict__, ns)
    return ns["run_single_optimization"]


def run(spec):
    name, rtol, n_iter = spec
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.vdp_forger99_model.SOLVER_RTOL = rtol
    bom.vdp_forger99_model.SOLVER_ATOL = rtol * 1e-3
    bom.tqdm = lambda it, **k: it
    calls = []
    orig = bom.J_calc_for_everyhour

    def recording(*a, **k):
        out = orig(*a, **k)
        calls.append(float(np.asarray(out[0]).reshape(-1)[0]))
        return out

    bom.J_calc_for_everyhour = recording
    f = patched_run_single_optimization(n_iter) if n_iter else bom.run_single_optimization
    start = time.time()
    final_J, Each_J, gc, _, _, _, days, _ = f(optimize_days=DAYS, back_time=BACK, taux=TAUX, **PARAMS)
    # calls: [初期J, 1回目, 2回目, ..., 最後の評価(final)]
    r = {"run": name, "rtol": rtol, "iterations": len(calls) - 2, "final_J": float(final_J[0]),
         "goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(days)),
         "seconds": round(time.time() - start)}
    for i, d in enumerate(days, 1):
        r[f"goal_achieved_day_{i}"] = float(d)
    return r, calls


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(RUNS)) as pool:
        out = pool.map(run, RUNS)
    pd.DataFrame([r for r, _ in out]).to_csv(os.path.join(OUT, "results.csv"), index=False)
    rows = [{"run": r["run"], "call": k, "J": j} for r, calls in out for k, j in enumerate(calls)]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "J_history.csv"), index=False)
    print(pd.DataFrame([r for r, _ in out]).to_string())


if __name__ == "__main__":
    main()
