#!/usr/bin/env python3

import os
import sys
import csv
import copy
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom

"""
off_time を 17〜31時（0.5時間刻み）で変えて最適化し、
run_single_optimization の中のコメントアウトされた図（アクトグラム）と同じ描き方で、各人の結果を図にする。
24時より後の off_time に意味を持たせるため、このスクリプトの中でだけ睡眠中も最適化する（OPTIMIZE_SLEEP = True）。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


# ============================================================
# 実験条件（これまでの確認実験と同じ）
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

BACK_TIME = 8.0
# 環境変数で切り替え（既定はこれまでの条件）
TAUX = [float(t) for t in os.environ.get("TAUX", "23.8,24.25,24.7").split(",")]
FIXED = dict(ts=500, optimize_days=int(os.environ.get("OPTIMIZE_DAYS", "9")), pre_optlux=1000.0, on_time=12.0)
OFF_TIME_VALUES = np.round(np.arange(17.0, 31.0 + 1e-9, 0.5), 1)

bom.OPTIMIZE_SLEEP = os.environ.get("OPTIMIZE_SLEEP", "1") == "1"

N_CPU = 16

SAVE_ROOT = os.path.join(
    ROOT, "datasets", "off_time_check",
    f"BACK_{BACK_TIME:g}h_taux_" + "_".join(f"{t:.3f}" for t in TAUX)
    + ("_睡眠中も最適化_off17-31"
       + (f"_睡眠しきい値{bom.SLEEP_LIGHT_THRESHOLD}lux" if bom.SLEEP_LIGHT_THRESHOLD > 0 else "")
       + (f"_睡眠maxmove{bom.SLEEP_MAX_MOVE}" if getattr(bom, "SLEEP_MAX_MOVE", 50) != 50 else "")
       + ("" if getattr(bom, "SLEEP_INIT_FOLLOW_ONOFF", True) else "_睡眠初期値0")
       if bom.OPTIMIZE_SLEEP else "_睡眠中は最適化しない_off17-31"),
)
FIG_DIR = os.path.join(SAVE_ROOT, "actogram")
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")

CSV_HEADER = (
    ["off_time", "target", "final_J", "goal_complete"]
    + [f"Each_J_{i + 1}" for i in range(len(TAUX))]
    + [f"goal_achieved_day_{i + 1}" for i in range(len(TAUX))]
    + ["sleep_lit_hours_per_day", "sleep_lit_mean_lux"]
    + ["error"]
)


def rebuild_models(off_time, schedule):
    """最適化後の照度で各人の体内時計を計算し直す（run_single_optimization の最後と同じ状態にする）"""
    days = FIXED["optimize_days"]
    md = bom.initialize_models_for_optimization(
        taux=TAUX, back_time=BACK_TIME, pre_optlux=FIXED["pre_optlux"],
        on_time=FIXED["on_time"], off_time=off_time, optimize_days=days,
    )
    models = copy.deepcopy(md["models_copy"])
    l_j = copy.deepcopy(md["l_j_copy"])
    l_j[:, 1] = schedule
    # 最適化の中と同じく、睡眠中にしきい値未満の照度は0にしてから当てる
    l_j = bom.effective_l_j(l_j, md["l_j_min"])
    for i, model in enumerate(models):
        model.light_schedule = bom.apply_optimized_intensities_to_schedule(
            md["base_schedules_copy"][i], l_j, bom.dt, bom.dt_used,
            lunch_times=[md["lunch"][i], md["lunch_fin"][i]],
            office_times=[md["into_office"][i], md["leave_office"][i]],
            pre_period=md["pre_period"], optimize_days=days,
            person_windows=md["person_windows"][i],
            include_weekends=False,
        )
        model.finalcalc(md["t0_idx"], md["tf_idx"])
    return models, md["pre_period"], l_j, md["l_j_min"]


def run_one(off_time):
    result = {"off_time": off_time, "error": ""}
    try:
        final_J, Each_J, goal_complete, schedule, worktime, Jth, goal_achieved_day, _ = bom.run_single_optimization(
            ts=FIXED["ts"], optimize_days=FIXED["optimize_days"],
            pre_optlux=FIXED["pre_optlux"], on_time=FIXED["on_time"],
            off_time=off_time, back_time=BACK_TIME, taux=TAUX,
        )
        result.update({
            "target": float(-(10 * np.sum(Each_J[:, 0]))),
            "final_J": float(final_J[0]),
            "goal_complete": bool(goal_complete),
        })
        for i in range(len(TAUX)):
            result[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            result[f"goal_achieved_day_{i + 1}"] = float(goal_achieved_day[i])

        # ---- run_single_optimization の 930〜953行目と同じ描き方 ----
        models, pre_period, l_j_eff, l_j_min = rebuild_models(off_time, schedule)
        sleep = l_j_min < bom.MIN_LUX
        lit = sleep & (l_j_eff[:, 1] > 0)
        result["sleep_lit_hours_per_day"] = float(lit.sum() * bom.dt_used / FIXED["optimize_days"])
        result["sleep_lit_mean_lux"] = float(l_j_eff[lit, 1].mean()) if lit.any() else 0.0
        optimize_days = FIXED["optimize_days"]
        for i, model in enumerate(models):
            tsdf = model.getTS()

            fig = plt.figure(figsize=(6.4, 4.8))
            ax = plt.gca()

            bom.actogram(ax, tsdf,
                         opt_start_day=pre_period,
                         opt_end_day=pre_period + optimize_days - 1)

            plt.title(f'Model {i+1} (taux={model.taux:.2f}), off_time={off_time:.1f}')

            each_j_val = float(Each_J[i, 0]) if Each_J.ndim == 2 else float(Each_J[i])
            fig.text(
                0.5, 0,
                f"J={float(final_J[0]):.4f}, Each_J={each_j_val:.4f}, goal={goal_complete}, "
                f"day={goal_achieved_day[i]:.2f}",
                ha='center', va='bottom', fontsize=10, color='dimgray'
            )

            plt.tight_layout()

            fname = os.path.join(FIG_DIR, f"off{off_time:04.1f}_model{i+1}_tau{model.taux:.2f}.svg")
            fig.savefig(fname)
            plt.close(fig)
    except Exception as e:
        result["error"] = repr(e)
    return result


def plot_summary(rows):
    rows = sorted(rows, key=lambda r: r["off_time"])
    off = np.array([r["off_time"] for r in rows])
    target = np.array([r["target"] for r in rows])
    days = np.array([[r[f"goal_achieved_day_{i + 1}"] for i in range(len(TAUX))] for r in rows])

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(off, target, "o-")
    axes[0].set_ylabel("target = -10 x sum(J)  (higher is better)")
    sleep_note = (f"sleep optimized, threshold={bom.SLEEP_LIGHT_THRESHOLD} lux, "
                  f"sleep max_move={getattr(bom, 'SLEEP_MAX_MOVE', 50)}"
                  if bom.OPTIMIZE_SLEEP else "sleep not optimized")
    axes[0].set_title(f"off_time sweep ({sleep_note}), BACK_{BACK_TIME:g}h, taux={TAUX}, "
                      f"{FIXED['optimize_days']} days", fontsize=10)
    for i, tau in enumerate(TAUX):
        axes[1].plot(off, days[:, i], "o-", ms=4, label=f"model{i+1} (taux={tau})")
    axes[1].set_ylabel("goal_achieved_day")
    axes[1].set_xlabel("off_time [h]  (24 = 0:00, 31 = 7:00 next day)")
    axes[1].legend()
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.axvline(23.0, color="gray", lw=0.8)   # 就寝
        ax.axvline(31.0, color="gray", lw=0.8)   # 起床
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_ROOT, "summary.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"条件数 = {len(OFF_TIME_VALUES)}", flush=True)
    rows = []
    with open(SAVE_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        with Pool(processes=N_CPU) as pool:
            for n, result in enumerate(pool.imap_unordered(run_one, [float(o) for o in OFF_TIME_VALUES], chunksize=1), 1):
                writer.writerow(result)
                f.flush()
                if result["error"] == "":
                    rows.append(result)
                print(f"[{n}/{len(OFF_TIME_VALUES)}] off={result['off_time']:.1f} "
                      f"target={result.get('target', float('nan')):.4f} {result['error']}", flush=True)
    plot_summary(rows)
    print(f"結果: {SAVE_FILE}")
    print(f"図  : {SAVE_ROOT}")


if __name__ == "__main__":
    main()
