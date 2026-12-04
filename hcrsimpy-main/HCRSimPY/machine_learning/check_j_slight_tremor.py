#!/usr/bin/env python3

import os
import sys
import csv
import time
import importlib.util
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

"""
収束の判定の閾値 J_slight_tremor（bayes_opt_main.run_single_optimization の中で 1e-5）を変えると、
結果（達成日・J）と繰り返し回数がどう変わるかを確かめる。

off_time_search_MLP/runs.csv から選んだ10点を、閾値 1e-4 と 5e-4 で計算し直す（1e-5 は runs.csv の値。
2点だけ 1e-5 でも計算し直して一致を確かめる）。設定は off_time の探索と同じ（rtol=1e-5、睡眠中は最適化しない）。
J_slight_tremor は関数の中の値なので、その1行だけを書き換えたコピー（bom_tremor_*.py）を使う。
既存の実験コードは書き換えない。
"""

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRATCH = sys.argv[1]
POINTS = os.path.join(SCRATCH, "tremor_points.csv")
OUT_DIR = os.path.join(ROOT, "datasets", "J_slight_tremor_check")
OUT = os.path.join(OUT_DIR, "results.csv")

HEADER = ["cond_id", "n_people", "back_time", "taux_1", "taux_2", "taux_3", "optimize_days",
          "ts", "pre_optlux", "on_time", "off_time", "tremor", "target", "final_J",
          "goal_complete", "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
          "goal_achieved_day_sum", "iterations", "seconds", "error"]


def load(tremor_name):
    spec = importlib.util.spec_from_file_location(
        f"bom_tremor_{tremor_name}", os.path.join(SCRATCH, f"bom_tremor_{tremor_name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(task):
    p, tremor_name, tremor = task
    bom = load(tremor_name)
    import HCRSimPY.light_schedules.LightSchedule修論 as ls
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.OPTIMIZE_SLEEP = False
    bom.vdp_forger99_model.SOLVER_RTOL = 1e-5
    bom.vdp_forger99_model.SOLVER_ATOL = 1e-8
    count = {"n": 0}

    def counting(it, *a, **k):
        count["n"] = 0
        for x in it:
            count["n"] += 1
            yield x

    bom.tqdm = counting
    taux = [p[f"taux_{i}"] for i in range(1, int(p["n_people"]) + 1)]
    r = {k: p[k] for k in HEADER[:11]}
    r.update({"tremor": tremor, "error": ""})
    start = time.time()
    try:
        final_J, Each_J, gc, _, _, _, days, _ = bom.run_single_optimization(
            ts=int(p["ts"]), optimize_days=int(p["optimize_days"]), pre_optlux=float(p["pre_optlux"]),
            on_time=float(p["on_time"]), off_time=float(p["off_time"]), back_time=float(p["back_time"]), taux=taux)
        r.update({"target": float(-10 * np.sum(Each_J[:, 0])), "final_J": float(final_J[0]),
                  "goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(days))})
        for i, d in enumerate(days, 1):
            r[f"goal_achieved_day_{i}"] = float(d)
    except Exception as e:
        r["error"] = repr(e)
    r["iterations"] = count["n"]
    r["seconds"] = round(time.time() - start)
    return r


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pts = pd.read_csv(POINTS).to_dict("records")
    tasks = [(p, "1e_5", 1e-5) for p in pts if p["cond_id"] in (31, 145)]
    tasks += [(p, n, t) for t, n in ((1e-4, "1e_4"), (5e-4, "5e_4")) for p in pts]
    # 時間のかかる点（人数×日数が大きい点）から始める
    tasks.sort(key=lambda x: -x[0]["n_people"] * x[0]["optimize_days"])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, extrasaction="ignore")
        w.writeheader()
        # 1e-5 の結果は runs.csv の値を書き写す
        for p in pts:
            w.writerow({**p, "tremor": "1e-05(runs.csv)", "error": ""})
        f.flush()
        with Pool(16) as pool:
            for r in pool.imap_unordered(run, tasks, chunksize=1):
                w.writerow(r)
                f.flush()
                print(r["cond_id"], r["tremor"], r.get("goal_achieved_day_sum"), r["iterations"], r["seconds"], r["error"], flush=True)
    print("結果:", OUT)


if __name__ == "__main__":
    main()
