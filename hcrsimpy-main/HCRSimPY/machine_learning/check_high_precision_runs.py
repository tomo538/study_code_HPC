#!/usr/bin/env python3

import os
import sys
import csv
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

"""
高精度で最適化・評価する実験（条件 C の続き と 収束の確認）
  - off_time 18.0〜23.0 時（0.5時間刻み）を rtol=1e-6 で計算する
  - いくつかの点を rtol=1e-7 でも計算し、1e-6 の結果が収まっているか確かめる
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


# ============================================================
# 実験条件（check_off_time_sweep.py・check_precision_decompose.py と同じ）
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

BACK_TIME = 8.0
TAUX = [23.8, 24.25, 24.7]
FIXED = dict(ts=500, optimize_days=9, pre_optlux=1000.0, on_time=12.0)

TASKS = (
    [(float(o), 1e-6) for o in np.round(np.arange(18.0, 23.0 + 1e-9, 0.5), 1)]
    + [(o, 1e-7) for o in (17.0, 19.5, 21.0, 23.0)]
)

# 達成日の判定は1時間ごと（これまでの結果と揃える）
J_SAMPLE_STEP = 10

N_CPU = 16

SAVE_ROOT = os.path.join(
    ROOT, "datasets", "off_time_check",
    "BACK_8h_taux_23.800_24.250_24.700_高精度_18-23時",
)
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")

CSV_HEADER = [
    "off_time", "rtol", "target", "final_J",
    "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete",
    "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "seconds", "error",
]


def run_one(args):
    off_time, rtol = args
    ls.J_SAMPLE_STEP = J_SAMPLE_STEP
    bom.J_SAMPLE_STEP = J_SAMPLE_STEP
    bom.vdp_forger99_model.SOLVER_RTOL = rtol
    bom.vdp_forger99_model.SOLVER_ATOL = rtol * 1e-3
    result = {"off_time": off_time, "rtol": rtol, "error": ""}
    start = time.time()
    try:
        r = bom.run_single_optimization(
            ts=FIXED["ts"], optimize_days=FIXED["optimize_days"],
            pre_optlux=FIXED["pre_optlux"], on_time=FIXED["on_time"],
            off_time=off_time, back_time=BACK_TIME, taux=TAUX,
        )
        final_J, Each_J, goal_complete, days = r[0], r[1], r[2], r[6]
        result.update({
            "target": float(-(10 * np.sum(Each_J[:, 0]))),
            "final_J": float(final_J[0]),
            "goal_complete": bool(goal_complete),
        })
        for i in range(len(TAUX)):
            result[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            result[f"goal_achieved_day_{i + 1}"] = float(days[i])
    except Exception as e:
        result["error"] = repr(e)
    result["seconds"] = round(time.time() - start)
    return result


def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    print(f"条件数 = {len(TASKS)}", flush=True)
    with open(SAVE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        with Pool(processes=N_CPU) as pool:
            for n, result in enumerate(pool.imap_unordered(run_one, TASKS, chunksize=1), 1):
                writer.writerow(result)
                f.flush()
                print(
                    f"[{n}/{len(TASKS)}] off={result['off_time']:.1f} rtol={result['rtol']:g} "
                    f"target={result.get('target', float('nan')):.4f} {result['seconds']}秒 {result['error']}",
                    flush=True,
                )
    print(f"結果: {SAVE_FILE}")


if __name__ == "__main__":
    main()
