#!/usr/bin/env python3

import os
import sys
import csv
import copy
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

"""
精度の効果の切り分け実験（条件 A と B）
  A: 既定の精度（rtol=1e-3）で最適化し、既定の精度で評価する（datasets と同じ）
  B: A で最適化した最終スケジュールを、高精度（rtol=1e-6）で評価し直す
A と B の差は「評価（測り方）の誤差」、B と C（高精度で最適化・評価）の差は
「誤差によって最適化そのものが悪くなった分」を表す。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


# ============================================================
# 実験条件（check_off_time_sweep.py と同じ）
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

BACK_TIME = 8.0
TAUX = [23.8, 24.25, 24.7]
FIXED = dict(ts=500, optimize_days=9, pre_optlux=1000.0, on_time=12.0)
OFF_TIME_VALUES = np.round(np.arange(15.0, 23.0 + 1e-9, 0.1), 1)

LOW = dict(rtol=1e-3, atol=1e-6)    # 既定（scipy の既定値と同じ）
HIGH = dict(rtol=1e-6, atol=1e-9)

# 達成日の判定は1時間ごと（datasets・これまでの高精度の30点と揃える）
J_SAMPLE_STEP = 10

N_CPU = 15

SAVE_ROOT = os.path.join(
    ROOT, "datasets", "off_time_check",
    "BACK_8h_taux_23.800_24.250_24.700_精度の切り分け",
)
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")

CSV_HEADER = (
    ["off_time"]
    + [f"{c}_{k}" for c in ("A", "B", "A再評価") for k in ("target", "days_sum", "day_1", "day_2", "day_3")]
    + ["error"]
)


def set_precision(tol):
    bom.vdp_forger99_model.SOLVER_RTOL = tol["rtol"]
    bom.vdp_forger99_model.SOLVER_ATOL = tol["atol"]


def goal_days(models, optimize_days):
    """run_single_optimization の最後と同じ方法で達成日を求める"""
    days = np.zeros(len(models))
    for i, model in enumerate(models):
        achieved = model.goal_achieved[::-1]
        if np.any(achieved):
            reversed_achieved = achieved[::-1]
            false_idx = np.argmax(~reversed_achieved) if np.any(~reversed_achieved) else len(reversed_achieved)
            first_continuous_idx = len(achieved) - false_idx
            days[i] = first_continuous_idx * J_SAMPLE_STEP * bom.dt / 24
        else:
            days[i] = optimize_days
    return days


def evaluate(off_time, schedule, tol):
    """最終スケジュール（照度 l_j）を、指定した精度で初期化から計算し直して評価する"""
    set_precision(tol)
    days_n = FIXED["optimize_days"]
    md = bom.initialize_models_for_optimization(
        taux=TAUX, back_time=BACK_TIME, pre_optlux=FIXED["pre_optlux"],
        on_time=FIXED["on_time"], off_time=off_time, optimize_days=days_n,
    )
    models = copy.deepcopy(md["models_copy"])
    l_j = copy.deepcopy(md["l_j_copy"])
    l_j[:, 1] = schedule
    for i, model in enumerate(models):
        model.light_schedule = bom.apply_optimized_intensities_to_schedule(
            md["base_schedules_copy"][i], l_j, bom.dt, bom.dt_used,
            lunch_times=[md["lunch"][i], md["lunch_fin"][i]],
            office_times=[md["into_office"][i], md["leave_office"][i]],
            pre_period=md["pre_period"], optimize_days=days_n,
            person_windows=md["person_windows"][i],
            include_weekends=False,
        )
        model.finalcalc(md["t0_idx"], md["tf_idx"])
    _, Each_J = bom.J_calc_for_everyhour(
        models, md["bodyclock_opt"], md["tf_idx"], md["t0_idx"], md["Jth"], bom.dt)
    return float(-(10 * np.sum(Each_J[:, 0]))), goal_days(models, days_n)


def put(result, name, target, days):
    result[f"{name}_target"] = target
    result[f"{name}_days_sum"] = float(np.sum(days))
    for i, d in enumerate(days):
        result[f"{name}_day_{i + 1}"] = float(d)


def run_one(off_time):
    ls.J_SAMPLE_STEP = J_SAMPLE_STEP
    bom.J_SAMPLE_STEP = J_SAMPLE_STEP
    result = {"off_time": off_time, "error": ""}
    try:
        # A: 既定の精度で最適化・評価
        set_precision(LOW)
        r = bom.run_single_optimization(
            ts=FIXED["ts"], optimize_days=FIXED["optimize_days"],
            pre_optlux=FIXED["pre_optlux"], on_time=FIXED["on_time"],
            off_time=off_time, back_time=BACK_TIME, taux=TAUX,
        )
        Each_J, schedule, days = r[1], r[3], r[6]
        put(result, "A", float(-(10 * np.sum(Each_J[:, 0]))), days)

        # 確認: 評価の手順が正しいか（既定の精度で評価し直すと A と一致するはず）
        put(result, "A再評価", *evaluate(off_time, schedule, LOW))

        # B: 同じスケジュールを高精度で評価
        put(result, "B", *evaluate(off_time, schedule, HIGH))
    except Exception as e:
        result["error"] = repr(e)
    return result


def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)
    print(f"条件数 = {len(OFF_TIME_VALUES)}", flush=True)
    with open(SAVE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        with Pool(processes=N_CPU) as pool:
            for n, result in enumerate(pool.imap_unordered(run_one, [float(o) for o in OFF_TIME_VALUES], chunksize=1), 1):
                writer.writerow(result)
                f.flush()
                print(f"[{n}/{len(OFF_TIME_VALUES)}] off={result['off_time']:.1f} {result['error']}", flush=True)
    print(f"結果: {SAVE_FILE}")


if __name__ == "__main__":
    main()
