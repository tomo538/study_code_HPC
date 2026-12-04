#!/usr/bin/env python3

import os
import sys
import csv
import time
import shutil
from datetime import datetime
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

"""
高精度（rtol=1e-5）・今のコードでの brute_force（総当たり）。
パラメータの格子は元の brute_force（brute_force_compare.py）と同じ:
  ts 50,100,150,200,250,300,400,500 / pre_optlux 150〜1500（150刻み）/ on_time 7〜14 / off_time 17〜24
ただし off_time=24 は計算せず、off_time=23 の結果をそのまま使う
（睡眠中を最適化しない場合、23時以降は照明を制御しないので必ず同じ結果になる）。
条件は off_time_search_MLP/conditions.csv の150条件（最適化日数も同じ）。
cond 31 → 59 → 57 → 15 → 残り（人数×最適化日数が小さい順）に、1条件ずつ計算する。
優先度は最低（nice 19）。途中で止まっても、同じコマンドで続きから再開できる。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "brute_force_highprec")
CONDITIONS_CSV = os.path.join(ROOT, "datasets", "off_time_search_MLP", "conditions.csv")

TS_VALUES = [50, 100, 150, 200, 250, 300, 400, 500]
PRE_VALUES = [150.0, 300.0, 450.0, 600.0, 750.0, 900.0, 1050.0, 1200.0, 1350.0, 1500.0]
ON_VALUES = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
OFF_VALUES = [17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]    # 24 は 23 の結果を使う
FIRST = [31, 59, 57, 15]
RTOL = 1e-5
N_CPU = 16

HEADER = [
    "cond_id", "back_time", "n_people", "taux_1", "taux_2", "taux_3", "optimize_days",
    "ts", "pre_optlux", "on_time", "off_time", "off_time_from_23", "rtol",
    "target", "final_J", "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete", "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "goal_achieved_day_sum", "iterations", "seconds", "error",
]

bom.OPTIMIZE_SLEEP = False
ls.J_SAMPLE_STEP = 1
bom.J_SAMPLE_STEP = 1
bom.vdp_forger99_model.SOLVER_RTOL = RTOL
bom.vdp_forger99_model.SOLVER_ATOL = RTOL * 1e-3
ITER = {"n": 0}


def counting_tqdm(iterable, *args, **kwargs):
    ITER["n"] = 0
    for x in iterable:
        ITER["n"] += 1
        yield x


bom.tqdm = counting_tqdm


def cond_dir(c):
    taux = "_".join(f"{c[f'taux_{i}']:.3f}" for i in range(1, int(c["n_people"]) + 1))
    return os.path.join(OUT, f"cond{int(c['cond_id']):03d}_BACK{c['back_time']:g}h_{int(c['n_people'])}person_taux_{taux}")


def run_one(task):
    c, ts, pre, on, off = task
    taux = [c[f"taux_{i}"] for i in range(1, int(c["n_people"]) + 1)]
    r = {k: c[k] for k in HEADER[:7]}
    r.update({"ts": ts, "pre_optlux": pre, "on_time": on, "off_time": off,
              "off_time_from_23": False, "rtol": RTOL, "error": ""})
    start = time.time()
    try:
        final_J, Each_J, gc, _, _, _, days, _ = bom.run_single_optimization(
            ts=ts, optimize_days=int(c["optimize_days"]), pre_optlux=pre, on_time=on,
            off_time=off, back_time=float(c["back_time"]), taux=taux)
        r.update({"target": float(-10 * np.sum(Each_J[:, 0])), "final_J": float(final_J[0]),
                  "goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(days))})
        for i, d in enumerate(days, 1):
            r[f"Each_J_{i}"] = float(Each_J[i - 1, 0])
            r[f"goal_achieved_day_{i}"] = float(d)
    except Exception as e:
        r["error"] = repr(e)
    r["iterations"] = ITER["n"]
    r["seconds"] = round(time.time() - start)
    return r


def write_readme(order):
    text = f"""高精度 brute_force（今のコード）
作成: {datetime.now():%Y-%m-%d %H:%M}

■ 目的
off_time の探索（datasets/off_time_search_MLP）や機械学習モデルの結果が、その条件で出せる最適解の近くにあるかを
確かめるための基準。元の brute_force（datasets/brute_force、既定の精度・修正前のコード）と同じ格子を、
今のコード・高精度で計算し直す。

■ パラメータの格子（元の brute_force と同じ）
ts: {TS_VALUES}
pre_optlux: {PRE_VALUES}
on_time: {ON_VALUES}
off_time: 17〜24（1時間刻み）。ただし 24 は計算せず、23 の結果を off_time_from_23=True として記録
  （睡眠中を最適化しない場合、23時以降は照明を制御しないので 23 と 24 は必ず同じ結果になる）
1条件あたり 5120 点（計算は 4480 点）

■ 条件
off_time_search_MLP/conditions.csv の150条件（BACK_TIME 2〜12時間 × 1〜3人の taux の組）。最適化日数も同じ値。
計算の順番: cond {', '.join(map(str, FIRST))} → 残り（人数×最適化日数が小さい順）

■ 計算の設定
- 今のコード（制御点の修正、0.1時間ごとの判定、最終結果での goal_complete）
- rtol={RTOL:g}、睡眠中は最適化しない、J_slight_tremor は 1e-5 のまま（実験記録 29 の確認による）
- 優先度は最低（nice 19）

■ ファイル
- cond<番号>_BACK<時間>h_<人数>person_taux_<taux>/results.csv  条件ごとの全結果（1行 = 1つのパラメータの組）
- code_snapshot/  実行時のコードのコピー

■ 実行・再開
python HCRSimPY/machine_learning/run_brute_force_highprec.py   （続きから再開する）
"""
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    dst = os.path.join(OUT, "code_snapshot")
    os.makedirs(dst, exist_ok=True)
    for p in [os.path.abspath(__file__), os.path.join(HERE, "bayes_opt_main.py"),
              os.path.join(ROOT, "HCRSimPY", "light_schedules", "LightSchedule修論.py"),
              os.path.join(ROOT, "HCRSimPY", "models", "vdp_forger99_model修論.py")]:
        shutil.copy2(p, dst)


def main():
    os.nice(19)
    os.makedirs(OUT, exist_ok=True)
    cond = pd.read_csv(CONDITIONS_CSV)
    cond["cost"] = cond.n_people * cond.optimize_days
    rest = cond[~cond.cond_id.isin(FIRST)].sort_values(["cost", "cond_id"])
    order = [cond.set_index("cond_id").loc[i].to_dict() | {"cond_id": i} for i in FIRST]
    order += rest.to_dict("records")
    if not os.path.exists(os.path.join(OUT, "README.txt")):
        write_readme(order)

    with Pool(N_CPU) as pool:
        for c in order:
            d = cond_dir(c)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, "results.csv")
            done = set()
            if os.path.exists(path):
                prev = pd.read_csv(path)
                prev = prev[(prev.error.fillna("") == "") & (~prev.off_time_from_23.astype(bool))]
                done = set(zip(prev.ts, prev.pre_optlux, prev.on_time, prev.off_time))
            tasks = [(c, ts, pre, on, off) for ts, pre, on, off in product(TS_VALUES, PRE_VALUES, ON_VALUES, OFF_VALUES)
                     if off > on and (ts, pre, on, off) not in done]
            print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}: 残り {len(tasks)} 点", flush=True)
            if not tasks:
                continue
            exists = os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=HEADER)
                if not exists:
                    w.writeheader()
                for r in pool.imap_unordered(run_one, tasks, chunksize=1):
                    w.writerow(r)
                    if r["off_time"] == 23.0 and r["error"] == "":
                        w.writerow({**r, "off_time": 24.0, "off_time_from_23": True, "seconds": 0})
                    f.flush()
            print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}: 完了", flush=True)


if __name__ == "__main__":
    main()
