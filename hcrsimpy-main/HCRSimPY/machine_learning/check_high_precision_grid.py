#!/usr/bin/env python3

import os
import sys
import csv
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom

"""
今のコードで、高精度（rtol=1e-6）の結果を複数条件で確かめる。
  - taux 2組 × 睡眠中も最適化する／しない × off_time 7点（17, 19, 20, 20.5, 21, 22, 23時）
  - 収束の確認として、4点を rtol=1e-7 でも計算する
睡眠中も最適化する場合の設定は bayes_opt_main の今の値（しきい値・移動量の上限・初期値）を使う。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

BACK_TIME = 8.0
FIXED = dict(ts=500, pre_optlux=1000.0, on_time=12.0)

# (taux, 最適化日数)
CONDITIONS = {
    "A": ([23.8, 24.25, 24.7], 9),
    "B": ([23.8, 24.1, 24.3], 8),
}
OFF_TIMES = [17.0, 19.0, 20.0, 20.5, 21.0, 22.0, 23.0]

# 収束の確認（rtol=1e-7）: (条件, 睡眠中も最適化するか, off_time)
CHECKS = [("A", False, 20.0), ("A", True, 20.0), ("B", False, 22.0), ("B", True, 22.0)]

N_CPU = 16

SAVE_ROOT = os.path.join(ROOT, "datasets", "off_time_check", "高精度_複数条件")
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")

CSV_HEADER = [
    "condition", "taux", "optimize_days", "optimize_sleep", "off_time", "rtol",
    "target", "final_J", "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete", "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "seconds", "error",
]


def make_tasks():
    # 時間のかかる点（1e-7、睡眠中も最適化する点）から先に始める
    tasks = [(c, s, o, 1e-7) for c, s, o in CHECKS]
    tasks += [(c, True, o, 1e-6) for c in CONDITIONS for o in OFF_TIMES]
    tasks += [(c, False, o, 1e-6) for c in CONDITIONS for o in OFF_TIMES]
    return tasks


def run_one(task):
    cond, sleep, off_time, rtol = task
    taux, days = CONDITIONS[cond]
    bom.OPTIMIZE_SLEEP = sleep
    bom.vdp_forger99_model.SOLVER_RTOL = rtol
    bom.vdp_forger99_model.SOLVER_ATOL = rtol * 1e-3
    result = {
        "condition": cond, "taux": "/".join(map(str, taux)), "optimize_days": days,
        "optimize_sleep": sleep, "off_time": off_time, "rtol": rtol, "error": "",
    }
    start = time.time()
    try:
        final_J, Each_J, goal_complete, _, _, _, day, _ = bom.run_single_optimization(
            ts=FIXED["ts"], optimize_days=days, pre_optlux=FIXED["pre_optlux"],
            on_time=FIXED["on_time"], off_time=off_time, back_time=BACK_TIME, taux=taux,
        )
        result.update({
            "target": float(-(10 * np.sum(Each_J[:, 0]))),
            "final_J": float(final_J[0]),
            "goal_complete": bool(goal_complete),
        })
        for i in range(len(taux)):
            result[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            result[f"goal_achieved_day_{i + 1}"] = float(day[i])
    except Exception as e:
        result["error"] = repr(e)
    result["seconds"] = round(time.time() - start)
    return result


def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    tasks = make_tasks()
    print(f"条件数 = {len(tasks)}", flush=True)
    with open(SAVE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        with Pool(processes=N_CPU) as pool:
            for n, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
                writer.writerow(r)
                f.flush()
                print(f"[{n}/{len(tasks)}] {r['condition']} sleep={r['optimize_sleep']} off={r['off_time']} "
                      f"rtol={r['rtol']:g} target={r.get('target', float('nan')):.4f} {r['seconds']}秒 {r['error']}",
                      flush=True)
    print(f"結果: {SAVE_FILE}")


if __name__ == "__main__":
    main()
