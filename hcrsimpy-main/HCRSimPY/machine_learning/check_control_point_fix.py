#!/usr/bin/env python3

import os
import sys
import csv
import time
import importlib.util
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

"""
制御点の修正（16）の前後で、高精度（rtol=1e-6）の結果を比べる。
backup/bayes_opt_main_制御点修正前.py（制御点の修正だけがない版）を読み込んで計算する。
睡眠中は最適化しないので、今のコードとの違いは制御点の修正だけになる。
既存の実験コードは書き換えない。
"""

OLD_CODE = os.path.join(HERE, "backup", "bayes_opt_main_制御点修正前.py")
spec = importlib.util.spec_from_file_location("bom_old_control_points", OLD_CODE)
bom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bom)
bom.OPTIMIZE_SLEEP = False

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BACK_TIME = 8.0
FIXED = dict(ts=500, pre_optlux=1000.0, on_time=12.0)
CONDITIONS = {"A": ([23.8, 24.25, 24.7], 9), "B": ([23.8, 24.1, 24.3], 8)}
TASKS = [("A", 17.0), ("A", 20.0), ("A", 20.5), ("A", 22.0), ("B", 20.0), ("B", 22.0)]
RTOL = 1e-6

SAVE_FILE = os.path.join(ROOT, "datasets", "off_time_check", "高精度_複数条件", "results_制御点修正前.csv")
CSV_HEADER = ["condition", "off_time", "target", "goal_achieved_day_1", "goal_achieved_day_2",
              "goal_achieved_day_3", "seconds", "error"]


def run_one(task):
    cond, off_time = task
    taux, days = CONDITIONS[cond]
    bom.vdp_forger99_model.SOLVER_RTOL = RTOL
    bom.vdp_forger99_model.SOLVER_ATOL = RTOL * 1e-3
    r = {"condition": cond, "off_time": off_time, "error": ""}
    start = time.time()
    try:
        out = bom.run_single_optimization(
            ts=FIXED["ts"], optimize_days=days, pre_optlux=FIXED["pre_optlux"],
            on_time=FIXED["on_time"], off_time=off_time, back_time=BACK_TIME, taux=taux,
        )
        r["target"] = float(-(10 * np.sum(out[1][:, 0])))
        for i in range(3):
            r[f"goal_achieved_day_{i + 1}"] = float(out[6][i])
    except Exception as e:
        r["error"] = repr(e)
    r["seconds"] = round(time.time() - start)
    return r


def main():
    with open(SAVE_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        w.writeheader()
        with Pool(len(TASKS)) as pool:
            for r in pool.imap_unordered(run_one, TASKS, chunksize=1):
                w.writerow(r)
                f.flush()
                print(r, flush=True)
    print(f"結果: {SAVE_FILE}")


if __name__ == "__main__":
    main()
