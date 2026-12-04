#!/usr/bin/env python3

import os
import sys
import csv
import json
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom

"""
睡眠中も最適化する効果を、複数条件・高精度で確かめる実験。
  - taux の組 6つ（3人の差は0.5以内）
  - ts 3通り（100, 250, 500）
  - 睡眠中は最適化しない: off_time 17, 17.5, 19〜23時（0.5刻み）
    睡眠中も最適化する:   上と同じ ＋ 23.5〜26時（0.5刻み）
  - 精度 rtol=1e-5。各組4点を rtol=1e-6 でも計算する
  - 最適化の繰り返し回数を記録する（bayes_opt_main の tqdm を数えるだけのものに差し替える）
最適化日数は、ベイズ最適化と同じ方法（determine_optimize_days、既定の精度）で組ごとに決める。
途中で止まっても、results.csv にある条件は飛ばして再開できる。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAVE_ROOT = os.path.join(ROOT, "datasets", "off_time_check", "睡眠中の最適化の検証_高精度")
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")
DAYS_FILE = os.path.join(SAVE_ROOT, "optimize_days.json")

BACK_TIME = 8.0
PRE_OPTLUX = 1000.0
ON_TIME = 12.0

TAUX_SETS = {
    "B": [23.8, 24.1, 24.3],
    "C": [24.0, 24.2, 24.4],
    "D": [24.2, 24.5, 24.7],
    "E": [24.1, 24.2, 24.3],
    "F": [23.8, 23.9, 24.0],
    "G": [24.5, 24.6, 24.7],
}
TS_VALUES = [500, 250, 100]

OFF_AWAKE = [17.0, 17.5] + [float(o) for o in np.round(np.arange(19.0, 23.0 + 1e-9, 0.5), 1)]
OFF_SLEEP = OFF_AWAKE + [float(o) for o in np.round(np.arange(23.5, 26.0 + 1e-9, 0.5), 1)]

# rtol=1e-6 でも計算する点: (睡眠中も最適化するか, off_time)、ts=500
CHECK_POINTS = [(False, 20.0), (False, 23.0), (True, 22.0), (True, 25.0)]

RTOL = 1e-5
N_CPU = 16

CSV_HEADER = [
    "set", "taux", "optimize_days", "ts", "optimize_sleep", "off_time", "rtol",
    "target", "final_J", "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete", "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "iterations", "seconds", "error",
]


# ---- 最適化の繰り返し回数を数える（進捗表示の代わり） ----
ITERATIONS = {"n": 0}


def counting_tqdm(iterable, *args, **kwargs):
    ITERATIONS["n"] = 0
    for x in iterable:
        ITERATIONS["n"] += 1
        yield x


bom.tqdm = counting_tqdm


def set_precision(rtol):
    bom.vdp_forger99_model.SOLVER_RTOL = rtol
    bom.vdp_forger99_model.SOLVER_ATOL = rtol * 1e-3


# ---- 最適化日数（ベイズ最適化と同じ方法・既定の精度） ----
def find_days(name):
    bom.OPTIMIZE_SLEEP = False
    set_precision(1e-3)
    d = bom.determine_optimize_days(
        ts=bom.FIXED_DEFAULTS["ts"], pre_optlux=bom.FIXED_DEFAULTS["pre_optlux"],
        on_time=bom.FIXED_DEFAULTS["on_time"], off_time=bom.FIXED_DEFAULTS["off_time"],
        back_time=BACK_TIME, taux=TAUX_SETS[name],
    )
    return name, int(d)


def make_tasks(days):
    tasks = []
    for ts in TS_VALUES:
        for name in TAUX_SETS:
            tasks += [(name, days[name], ts, True, o, RTOL) for o in OFF_SLEEP]
            tasks += [(name, days[name], ts, False, o, RTOL) for o in OFF_AWAKE]
        if ts == 500:
            for name in TAUX_SETS:
                tasks += [(name, days[name], 500, s, o, 1e-6) for s, o in CHECK_POINTS]
    return tasks


def key(name, ts, sleep, off, rtol):
    return (name, int(ts), bool(sleep), round(float(off), 1), float(rtol))


def run_one(task):
    name, days, ts, sleep, off_time, rtol = task
    bom.OPTIMIZE_SLEEP = sleep
    set_precision(rtol)
    taux = TAUX_SETS[name]
    r = {"set": name, "taux": "/".join(map(str, taux)), "optimize_days": days, "ts": ts,
         "optimize_sleep": sleep, "off_time": off_time, "rtol": rtol, "error": ""}
    start = time.time()
    try:
        final_J, Each_J, goal_complete, _, _, _, day, _ = bom.run_single_optimization(
            ts=ts, optimize_days=days, pre_optlux=PRE_OPTLUX, on_time=ON_TIME,
            off_time=off_time, back_time=BACK_TIME, taux=taux,
        )
        r.update({"target": float(-(10 * np.sum(Each_J[:, 0]))), "final_J": float(final_J[0]),
                  "goal_complete": bool(goal_complete)})
        for i in range(3):
            r[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            r[f"goal_achieved_day_{i + 1}"] = float(day[i])
    except Exception as e:
        r["error"] = repr(e)
    r["iterations"] = ITERATIONS["n"]
    r["seconds"] = round(time.time() - start)
    return r


def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)

    if os.path.exists(DAYS_FILE):
        days = json.load(open(DAYS_FILE))
    else:
        with Pool(len(TAUX_SETS)) as pool:
            days = dict(pool.map(find_days, list(TAUX_SETS)))
        json.dump(days, open(DAYS_FILE, "w"), indent=2)
    print(f"最適化日数: {days}", flush=True)

    tasks = make_tasks(days)
    done = set()
    if os.path.exists(SAVE_FILE):
        with open(SAVE_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["error"] == "":
                    done.add(key(row["set"], row["ts"], row["optimize_sleep"] == "True",
                                 row["off_time"], row["rtol"]))
    pending = [t for t in tasks if key(t[0], t[2], t[3], t[4], t[5]) not in done]
    print(f"条件数 = {len(tasks)}, 完了 = {len(tasks) - len(pending)}, 残り = {len(pending)}", flush=True)

    file_exists = os.path.exists(SAVE_FILE)
    with open(SAVE_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if not file_exists:
            w.writeheader()
        with Pool(N_CPU) as pool:
            for n, r in enumerate(pool.imap_unordered(run_one, pending, chunksize=1), 1):
                w.writerow(r)
                f.flush()
                print(f"[{n}/{len(pending)}] {r['set']} ts={r['ts']} sleep={r['optimize_sleep']} off={r['off_time']} "
                      f"rtol={r['rtol']:g} target={r.get('target', float('nan')):.4f} it={r['iterations']} "
                      f"{r['seconds']}秒 {r['error']}", flush=True)
    print(f"結果: {SAVE_FILE}")


if __name__ == "__main__":
    main()
