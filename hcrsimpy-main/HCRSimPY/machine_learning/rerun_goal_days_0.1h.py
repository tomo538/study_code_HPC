#!/usr/bin/env python3

import os
import sys
import json
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

"""
dataset/plots/goal_achieved_days/{PARAM}_goal_achieved_days.png（2026-07-08）と同じ条件で、
今のコードを使い、目標達成の判定を 1時間ごと と 0.1時間ごと の両方で作り直す。
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""


# ============================================================
# 条件（7月の版の run_parameter_experiment と同じ）
# ============================================================

DOCS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.path.join(DOCS, "dataset")
# 調べるパラメータ（7月の版と同じ範囲）
PARAM = "off_time"
PARAM_VALUES = {
    "off_time": np.arange(16.0, 24.0 + 0.01, 0.1),    # (起床8 + 就寝24) / 2 〜 就寝24
    "pre_optlux": np.arange(150.0, 1500.0 + 0.01, 5.0),
}[PARAM]

OLD_JSON = os.path.join(DATA_DIR, f"{PARAM}_results.json")
OUT_DIR = os.path.join(DATA_DIR, "plots", "goal_achieved_days_0.1h")

# 7月の版の生活スケジュール（1人）
OLD_FIXED = dict(
    taux=[24.1], homelux=[150],
    wake=[8.0], go_out_home=[9.5], into_office=[10.5], lunch=[12.0], lunch_fin=[12.7],
    leave_office=[18.0], into_home=[19.0], bedtime=[24.0],
    wake_holi=[10.5], go_out_home_holi=[12.0], into_home_holi=[20.0], Bedtime_holi=[24.0],
)

FIXED = dict(ts=500.0, pre_optlux=1000.0, on_time=12.5, off_time=24.0, optimize_days=7, back_time=8.0)

# 判定の間隔（ステップ数）: 10 = 1時間ごと、1 = 0.1時間ごと
SAMPLE_STEPS = {"1h": 10, "0.1h": 1}

N_CPU = 15

# 今のコードの FIXED_PARAMS を7月の版のスケジュールに置き換える
# （run_single_optimization は FIXED_PARAMS を使うため。中身を入れ替えて既定値ごと差し替える）
bom.FIXED_PARAMS.clear()
bom.FIXED_PARAMS.update(OLD_FIXED)


# ============================================================
# 1条件を実行
# ============================================================

def run_one(args):
    value, step = args
    ls.J_SAMPLE_STEP = step
    bom.J_SAMPLE_STEP = step
    p = dict(FIXED)
    p[PARAM] = value
    (
        final_J, Each_J, goal_complete, schedule, worktime,
        Jth, goal_achieved_day, optimization_windows,
    ) = bom.run_single_optimization(
        ts=p["ts"],
        optimize_days=p["optimize_days"],
        pre_optlux=p["pre_optlux"],
        on_time=p["on_time"],
        off_time=p["off_time"],
        back_time=p["back_time"],
        taux=OLD_FIXED["taux"],
    )
    # 7月の版と同じ score
    score = -(np.sum(goal_achieved_day) + (np.sum(Each_J[:, 0]) ** 2) * 5)
    return step, {
        "parameter": PARAM,
        "value": float(value),
        "score": float(score),
        "Each_J0": float(Each_J[0, 0]),
        "goal_achieved_days": goal_achieved_day.tolist(),
        "goal_complete": bool(goal_complete),
    }


# ============================================================
# 図
# ============================================================

def style_plot(ax):
    ax.set_xlabel(PARAM)
    ax.set_ylabel("goal_achieved_days")
    ax.grid(True, linestyle="--", alpha=0.4)


def xy(results):
    results = sorted(results, key=lambda d: d["value"])
    x = np.array([d["value"] for d in results])
    y = np.array([d["goal_achieved_days"][0] if d["goal_achieved_days"] else np.nan for d in results])
    return x, y


def plot(new, old):
    # 元のグラフと同じ形（0.1時間ごとの判定だけ）
    fig, ax = plt.subplots(figsize=(6, 4))
    x, y = xy(new["0.1h"])
    ax.plot(x, y, "o-")
    ax.set_title(f"{PARAM} - goal_achieved_days (0.1h)")
    style_plot(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{PARAM}_goal_achieved_days.png"), dpi=200)
    plt.close(fig)

    # 比較（7月のデータ、今のコードの1時間ごと、0.1時間ごと）
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x, y = xy(old)
    ax.plot(x, y, "o-", ms=3, alpha=0.35, label="2026-07-08 data (1h)")
    x, y = xy(new["1h"])
    ax.plot(x, y, "o-", ms=3, alpha=0.7, label="current code, 1h")
    x, y = xy(new["0.1h"])
    ax.plot(x, y, "o-", ms=3, label="current code, 0.1h")
    ax.set_title(f"{PARAM} - goal_achieved_days")
    ax.legend()
    style_plot(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{PARAM}_goal_achieved_days_compare.png"), dpi=200)
    plt.close(fig)


# ============================================================
# メイン
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    tasks = [(float(v), step) for step in SAMPLE_STEPS.values() for v in PARAM_VALUES]
    print(f"条件数 = {len(tasks)}（{PARAM} {len(PARAM_VALUES)}点 × 判定 {len(SAMPLE_STEPS)}通り）", flush=True)

    new = {name: [] for name in SAMPLE_STEPS}
    step_to_name = {s: n for n, s in SAMPLE_STEPS.items()}
    with Pool(processes=N_CPU) as pool:
        for n, (step, result) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            new[step_to_name[step]].append(result)
            if n % 15 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}]", flush=True)

    for name, results in new.items():
        results.sort(key=lambda d: d["value"])
        path = os.path.join(DATA_DIR, f"{PARAM}_{name}_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
        print(f"保存: {path}")

    with open(OLD_JSON, encoding="utf-8") as f:
        old = json.load(f)
    plot(new, old)
    print(f"図: {OUT_DIR}")


if __name__ == "__main__":
    main()
