#!/usr/bin/env python3

import os
import sys
import csv
import json
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom

# 積分の精度（環境変数 SOLVER_RTOL で切り替え。既定は scipy と同じ 1e-3）
SOLVER_RTOL = float(os.environ.get("SOLVER_RTOL", "1e-3"))
SOLVER_ATOL = SOLVER_RTOL * 1e-3
bom.vdp_forger99_model.SOLVER_RTOL = SOLVER_RTOL
bom.vdp_forger99_model.SOLVER_ATOL = SOLVER_ATOL

"""
off_time の確認実験
既存のベイズ最適化ログ（修正前のコード）と同じ条件で、
修正後のコードで off_time を細かく全点評価して比べる。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


# ============================================================
# 実験条件
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

BACK_TIME = 8

TAUX = [23.8, 24.25, 24.7]

# 比較に使う既存ログ（修正前のコードの結果）
OLD_LOG = os.path.join(
    ROOT, "datasets",
    f"BACK_{BACK_TIME}h",
    f"{len(TAUX)}person",
    "taux_" + "_".join(f"{t:.3f}" for t in TAUX),
    "params_off_time",
    "bayes_opt_log.json",
)

OFF_TIME_VALUES = np.round(np.arange(15.0, 23.0 + 1e-9, 0.1), 1)

N_CPU = 15

SAVE_ROOT = os.path.join(
    ROOT, "datasets", "off_time_check",
    f"BACK_{BACK_TIME}h_taux_" + "_".join(f"{t:.3f}" for t in TAUX)
    + os.environ.get("OUT_SUFFIX", ""),
)
SAVE_FILE = os.path.join(SAVE_ROOT, "results.csv")
PLOT_FILE = os.path.join(SAVE_ROOT, "off_time_compare.png")

CSV_HEADER = [
    "off_time", "target", "final_J",
    "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete",
    "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "error",
]


# ============================================================
# 既存ログ
# ============================================================

def load_old_log():
    with open(OLD_LOG) as f:
        log = [json.loads(line) for line in f if line.strip()]
    return log


# ============================================================
# 1条件を実行
# ============================================================

def run_one(args):
    off_time, fixed = args
    try:
        (
            final_J, Each_J, goal_complete, schedule, worktime,
            Jth, goal_achieved_day, optimization_windows,
        ) = bom.run_single_optimization(
            ts=fixed["ts"],
            optimize_days=fixed["optimize_days"],
            pre_optlux=fixed["pre_optlux"],
            on_time=fixed["on_time"],
            off_time=off_time,
            back_time=float(BACK_TIME),
            taux=TAUX,
        )
        result = {
            "off_time": off_time,
            # ベイズ最適化の objective() と同じ target
            "target": float(-(10 * np.sum(Each_J[:, 0]))),
            "final_J": float(final_J[0]),
            "goal_complete": bool(goal_complete),
            "error": "",
        }
        for i in range(len(TAUX)):
            result[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            result[f"goal_achieved_day_{i + 1}"] = float(goal_achieved_day[i])
        return result
    except Exception as e:
        return {"off_time": off_time, "error": repr(e)}


# ============================================================
# CSV
# ============================================================

def load_completed():
    completed = set()
    if os.path.exists(SAVE_FILE):
        with open(SAVE_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("error", "") == "":
                    completed.add(round(float(row["off_time"]), 1))
    return completed


def save_result(result):
    file_exists = os.path.exists(SAVE_FILE)
    with open(SAVE_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


def load_new_results():
    rows = []
    with open(SAVE_FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("error", "") == "":
                rows.append(row)
    rows.sort(key=lambda r: float(r["off_time"]))
    return rows


# ============================================================
# 図
# ============================================================

def plot(old_log, new_rows):
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    old_off = np.array([e["params"]["off_time"] for e in old_log])
    old_target = np.array([e["target"] for e in old_log])
    old_days = np.array([sum(e["goal_achieved_day"]) for e in old_log])
    order = np.argsort(old_off)

    new_off = np.array([float(r["off_time"]) for r in new_rows])
    new_target = np.array([float(r["target"]) for r in new_rows])
    new_days = np.array([
        sum(float(r[f"goal_achieved_day_{i + 1}"]) for i in range(len(TAUX)))
        for r in new_rows
    ])

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    axes[0].plot(old_off[order], old_target[order], "o-", ms=3, alpha=0.6, label="修正前（ベイズ最適化ログ）")
    axes[0].plot(new_off, new_target, "o-", ms=3, label="修正後（0.1h刻み）")
    axes[0].set_ylabel("target = -10ΣJ（大きいほど良い）")
    axes[0].legend()

    axes[1].plot(old_off[order], old_days[order], "o-", ms=3, alpha=0.6, label="修正前")
    axes[1].plot(new_off, new_days, "o-", ms=3, label="修正後")
    axes[1].set_ylabel("達成日の合計 [日]（小さいほど良い）")
    axes[1].set_xlabel("off_time [h]")
    axes[1].legend()

    fig.suptitle(f"BACK_{BACK_TIME}h, taux={TAUX}, rtol={SOLVER_RTOL:g}")
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=150)
    plt.close(fig)


def summarize(name, off, target):
    off = np.asarray(off)
    target = np.asarray(target)
    order = np.argsort(off)
    off, target = off[order], target[order]
    jump = np.mean(np.abs(np.diff(target)))
    evening = off >= 19.0
    corr = np.corrcoef(off[evening], target[evening])[0, 1]
    print(
        f"{name}: 最良 off_time={off[target.argmax()]:.2f} "
        f"(target={target.max():.4f}), "
        f"隣り合う点の target 差の平均={jump:.4f}, "
        f"19〜23時の相関={corr:.2f}"
    )


# ============================================================
# メイン
# ============================================================

def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)

    old_log = load_old_log()
    p = old_log[0]["params"]
    fixed = {
        "ts": p["ts"],
        "optimize_days": p["optimize_days"],
        "pre_optlux": p["pre_optlux"],
        "on_time": p["on_time"],
    }
    print(f"既存ログ: {OLD_LOG}")
    print(f"固定値: {fixed}")

    completed = load_completed()
    pending = [(float(o), fixed) for o in OFF_TIME_VALUES if round(float(o), 1) not in completed]
    print(f"条件数 = {len(OFF_TIME_VALUES)}, 未完了 = {len(pending)}")

    with Pool(processes=N_CPU) as pool:
        for n, result in enumerate(pool.imap_unordered(run_one, pending, chunksize=1), 1):
            save_result(result)
            print(
                f"[{n}/{len(pending)}] off={result['off_time']:.1f} "
                f"target={result.get('target', float('nan')):.4f} {result['error']}",
                flush=True,
            )

    new_rows = load_new_results()
    plot(old_log, new_rows)

    print("=" * 70)
    summarize("修正前", [e["params"]["off_time"] for e in old_log], [e["target"] for e in old_log])
    summarize("修正後", [float(r["off_time"]) for r in new_rows], [float(r["target"]) for r in new_rows])
    print(f"結果: {SAVE_FILE}")
    print(f"図  : {PLOT_FILE}")


if __name__ == "__main__":
    main()
