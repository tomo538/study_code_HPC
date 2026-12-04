#!/usr/bin/env python3

import os
import sys
import importlib.util
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from custom_regressors import RBFInterpolatorRegressor  # noqa: F401  （RBFInterpolator.joblib の読み込みに必要）

"""
学習済みモデルの予測パラメータでシミュレーションし、brute_force の結果の中での順位を出す
（predict_single_condition.py の順位比較と同じ方法）。

brute_force と同じ基準で比べるため、シミュレーションは brute_force を作ったときのコード
（backup/bayes_opt_main_セッション前.py、既定の精度、達成日の判定は1時間ごと）で行う。
off_time は、23.5 に固定した場合と、モデルの予測値の場合の両方で計算する。
既存の実験コードは書き換えない。
"""

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL_DIR = os.path.join(ROOT, "datasets", "ml_results")

N_PEOPLE = 3
TAUX = [24.1, 24.4, 24.7]
BACK_TIME = 12.0
OPTIMIZE_DAYS = 9
FIXED_OFF_TIME = 23.5

BRUTE_FORCE_CSV = os.path.join(
    ROOT, "datasets", "brute_force", f"BACK_{BACK_TIME:g}h", f"{N_PEOPLE}person",
    "taux_" + "_".join(f"{t:.3f}" for t in TAUX), "results.csv",
)
OUT_CSV = os.path.join(MODEL_DIR, f"rank_vs_brute_force_BACK{BACK_TIME:g}h_taux_" +
                       "_".join(f"{t:.3f}" for t in TAUX) + ".csv")

MODEL_NAMES = ["ExtraTrees", "RandomForest", "GradientBoosting", "MLP",
               "KernelRidge", "SVR", "RBFInterpolator", "GaussianProcess"]

# brute_force を作ったときのコード
OLD_CODE = os.path.join(HERE, "backup", "bayes_opt_main_セッション前.py")
spec = importlib.util.spec_from_file_location("bom_session_start", OLD_CODE)
bom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bom)
import HCRSimPY.light_schedules.LightSchedule修論 as ls
ls.J_SAMPLE_STEP = 10   # 達成日の判定は1時間ごと（brute_force と同じ）
bom.tqdm = lambda it, **k: it


# 今のモデルのファイルは目標値を1日240点（0.1時間ごと）で返すため、しきい値もその点の数だけ作る。
# 判定を1時間ごと（J_SAMPLE_STEP=10）にすれば、セッション前のコードと同じ結果になる。
def J_calc_threshold_for_everyhour(opt, threshold):
    Jth = []
    for i in range(len(opt)):
        higher = np.sqrt((threshold[i, 0, 0] - opt[i, 0]) ** 2 + (threshold[i, 0, 1] - opt[i, 1]) ** 2)
        lower = np.sqrt((threshold[i, 1, 0] - opt[i, 0]) ** 2 + (threshold[i, 1, 1] - opt[i, 1]) ** 2)
        Jth.append([higher, lower])
    return Jth


bom.J_calc_threshold_for_everyhour = J_calc_threshold_for_everyhour


def predict(model_name):
    model = joblib.load(os.path.join(MODEL_DIR, f"{model_name}.joblib"))
    x = pd.DataFrame([{"n_people": N_PEOPLE, "taux_1": TAUX[0], "taux_2": TAUX[1],
                       "taux_3": TAUX[2], "back_time": BACK_TIME}])
    p = model.predict(x)[0]
    return {
        "ts": max(1, round(p[0])),
        "pre_optlux": min(1500.0, max(150.0, float(p[1]))),
        "on_time": float(p[2]),
        "off_time_predicted": float(p[3]),
    }


def run(task):
    model_name, off_mode, params = task
    off_time = FIXED_OFF_TIME if off_mode == "固定23.5" else min(24.0, max(0.0, params["off_time_predicted"]))
    row = {"model": model_name, "off_time_mode": off_mode, **params, "off_time": off_time, "error": ""}
    if off_time <= params["on_time"]:
        row["error"] = "off_time <= on_time"
        return row
    try:
        final_J, Each_J, goal_complete, _, _, _, days, _ = bom.run_single_optimization(
            ts=params["ts"], optimize_days=OPTIMIZE_DAYS, pre_optlux=params["pre_optlux"],
            on_time=params["on_time"], off_time=off_time, back_time=BACK_TIME, taux=TAUX,
        )
        row.update({"goal_complete": bool(goal_complete), "final_J": float(final_J[0]),
                    "goal_achieved_day_sum": float(np.sum(days))})
        for i, d in enumerate(days, 1):
            row[f"goal_achieved_day_{i}"] = float(d)
    except Exception as e:
        row["error"] = repr(e)
    return row


def main():
    preds = {m: predict(m) for m in MODEL_NAMES}
    tasks = [(m, mode, preds[m]) for m in MODEL_NAMES for mode in ("固定23.5", "予測値")]
    # 確認用: brute_force の最良の点（達成日合計 26.708）を同じ方法で計算し直す
    tasks.append(("確認_brute_force最良", "予測値",
                  {"ts": 300, "pre_optlux": 1050.0, "on_time": 9.0, "off_time_predicted": 23.0}))
    with Pool(len(tasks)) as pool:
        rows = pool.map(run, tasks)
    res = pd.DataFrame(rows)

    # ---- brute_force の中での順位（predict_single_condition.py と同じ方法） ----
    bf = pd.read_csv(BRUTE_FORCE_CSV)
    cols = [f"goal_achieved_day_{i}" for i in range(1, N_PEOPLE + 1)]
    for c in cols:
        bf[c] = pd.to_numeric(bf[c], errors="coerce")
    bf["sum"] = bf[cols].sum(axis=1, min_count=N_PEOPLE)
    bf = bf.dropna(subset=["sum"])
    bf = bf[bf.goal_complete.astype(str).str.lower().isin(["true", "1"])]
    # 達成日は1時間刻みなので、時間単位の整数で比べる
    unique_hours = sorted((bf["sum"] * 24).round().astype(int).unique())
    res["total_unique_ranks"] = len(unique_hours)
    res["rank"] = np.nan
    for i, r in res.iterrows():
        if r.get("error", "") == "" and bool(r.get("goal_complete")):
            h = int(round(r["goal_achieved_day_sum"] * 24))
            res.loc[i, "rank"] = sum(u < h for u in unique_hours) + 1

    res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    best = bf.loc[bf["sum"].idxmin()]
    print(f"brute_force: {len(bf)}件（目標達成のみ）、順位の数 {len(unique_hours)}、"
          f"最良の達成日合計 {best['sum']:.3f}（ts={best.ts}, pre={best.pre_optlux}, on={best.on_time}, off={best.off_time}）")
    print(res[["model", "off_time_mode", "ts", "pre_optlux", "on_time", "off_time", "goal_complete",
               "goal_achieved_day_sum", "rank", "total_unique_ranks", "error"]].round(3).to_string(index=False))
    print(f"\n保存: {OUT_CSV}")


if __name__ == "__main__":
    main()
