#!/usr/bin/env python3

import os
import sys
import csv
import shutil
from datetime import datetime
from itertools import product
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_brute_force_highprec as rbf   # 精度などの設定（rtol=1e-5、睡眠中は最適化しない など）はここで入る

"""
格子を減らした高精度 brute_force（20条件、5日以内に終わる規模）。
計算の中身・設定は run_brute_force_highprec.py と同じ（その run_one をそのまま使う）。
  ts 50,150,300,500 / pre_optlux 300,750,1200 / on_time 8,11,14 / off_time 17,19,21,23（1条件 144点）
条件は off_time_search_MLP/conditions.csv から、人数・BACK_TIME・taux が散らばるように選んだ20条件。
20条件が終わったら、run_brute_force_highprec の cond 31（全格子）の残りだけを計算して終わる（cond 59 以降には進まない）。
途中で止まっても、同じコマンドで続きから再開できる。既存の実験コードは書き換えない。
"""

OUT = os.path.join(rbf.ROOT, "datasets", "brute_force_highprec_reduced")

TS_VALUES = [50, 150, 300, 500]
PRE_VALUES = [300.0, 750.0, 1200.0]
ON_VALUES = [8.0, 11.0, 14.0]
OFF_VALUES = [17.0, 19.0, 21.0, 23.0]
CONDS = [122, 133, 139, 145,                        # 1人
         63, 74, 87, 91, 103, 109, 111,             # 2人
         4, 15, 19, 27, 35, 46, 49, 57, 59]         # 3人
FINISH_AFTER = 31                                   # 最後に全格子で仕上げる条件


def cond_dir(c):
    return os.path.join(OUT, os.path.basename(rbf.cond_dir(c)))


def run_grid(pool, c, path, grid):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path)
        prev = prev[(prev.error.fillna("") == "") & (~prev.off_time_from_23.astype(bool))]
        done = set(zip(prev.ts, prev.pre_optlux, prev.on_time, prev.off_time))
    tasks = [(c, ts, pre, on, off) for ts, pre, on, off in product(*grid)
             if off > on and (ts, pre, on, off) not in done]
    print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}: 残り {len(tasks)} 点", flush=True)
    if not tasks:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rbf.HEADER)
        if not exists:
            w.writeheader()
        for r in pool.imap_unordered(rbf.run_one, tasks, chunksize=1):
            w.writerow(r)
            f.flush()
    print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}: 完了", flush=True)


def write_readme(cond):
    text = f"""格子を減らした高精度 brute_force（20条件）
作成: {datetime.now():%Y-%m-%d %H:%M}

■ 目的
高精度では、パラメータの組み合わせによる差がほとんどないか（cond 31 の途中結果では98%の点が最良から0.05日以内）を、
人数・BACK_TIME・taux の違う20条件で確かめる。5日以内に終わる規模にした。

■ パラメータの格子（1条件 144点）
ts: {TS_VALUES}
pre_optlux: {PRE_VALUES}
on_time: {ON_VALUES}
off_time: {OFF_VALUES}

■ 条件（off_time_search_MLP/conditions.csv の cond_id、最適化日数も同じ）
{cond.set_index('cond_id').loc[CONDS, ['back_time', 'n_people', 'taux_1', 'taux_2', 'taux_3', 'optimize_days']].to_string()}

■ 計算の設定（run_brute_force_highprec.py と同じ）
今のコード、rtol={rbf.RTOL:g}（atol={rbf.RTOL * 1e-3:g}）、睡眠中は最適化しない、J_slight_tremor=1e-5、優先度は最低（nice 19）

■ そのあと
20条件が終わったら、datasets/brute_force_highprec の cond 31（全格子 4480点）の残りを計算して止まる。

■ ファイル
cond<番号>_.../results.csv  条件ごとの全結果（列は brute_force_highprec と同じ）
code_snapshot/  実行時のコードのコピー

■ 実行・再開
python HCRSimPY/machine_learning/run_brute_force_reduced.py
"""
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    dst = os.path.join(OUT, "code_snapshot")
    os.makedirs(dst, exist_ok=True)
    for p in [os.path.abspath(__file__), os.path.join(HERE, "run_brute_force_highprec.py"),
              os.path.join(HERE, "bayes_opt_main.py"),
              os.path.join(rbf.ROOT, "HCRSimPY", "light_schedules", "LightSchedule修論.py"),
              os.path.join(rbf.ROOT, "HCRSimPY", "models", "vdp_forger99_model修論.py")]:
        shutil.copy2(p, dst)


def main():
    os.nice(19)
    os.makedirs(OUT, exist_ok=True)
    cond = pd.read_csv(rbf.CONDITIONS_CSV)
    if not os.path.exists(os.path.join(OUT, "README.txt")):
        write_readme(cond)
    rows = {r["cond_id"]: r for r in cond.to_dict("records")}
    order = sorted(CONDS, key=lambda i: (rows[i]["n_people"] * rows[i]["optimize_days"], i))

    with Pool(rbf.N_CPU) as pool:
        grid = (TS_VALUES, PRE_VALUES, ON_VALUES, OFF_VALUES)
        for i in order:
            run_grid(pool, rows[i], os.path.join(cond_dir(rows[i]), "results.csv"), grid)
        # cond 31 の全格子の残り（元の実験の結果ファイルに追記する）
        c = rows[FINISH_AFTER]
        full = (rbf.TS_VALUES, rbf.PRE_VALUES, rbf.ON_VALUES, rbf.OFF_VALUES)
        run_grid_full(pool, c, os.path.join(rbf.cond_dir(c), "results.csv"), full)


def run_grid_full(pool, c, path, grid):
    # 元の run_brute_force_highprec と同じく、off_time=23 の結果を off_time=24 の行としても書く
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path)
        prev = prev[(prev.error.fillna("") == "") & (~prev.off_time_from_23.astype(bool))]
        done = set(zip(prev.ts, prev.pre_optlux, prev.on_time, prev.off_time))
    tasks = [(c, ts, pre, on, off) for ts, pre, on, off in product(*grid)
             if off > on and (ts, pre, on, off) not in done]
    print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}（全格子）: 残り {len(tasks)} 点", flush=True)
    if not tasks:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rbf.HEADER)
        if not exists:
            w.writeheader()
        for r in pool.imap_unordered(rbf.run_one, tasks, chunksize=1):
            w.writerow(r)
            if r["off_time"] == 23.0 and r["error"] == "":
                w.writerow({**r, "off_time": 24.0, "off_time_from_23": True, "seconds": 0})
            f.flush()
    print(f"{datetime.now():%m-%d %H:%M} cond {int(c['cond_id'])}（全格子）: 完了", flush=True)


if __name__ == "__main__":
    main()
