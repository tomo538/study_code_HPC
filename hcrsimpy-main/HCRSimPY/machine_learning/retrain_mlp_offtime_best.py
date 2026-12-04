#!/usr/bin/env python3

import os
import sys
import time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.abspath(os.path.join(HERE, "..", "..")))   # train_regression の相対パスに合わせる

import train_regression as tr
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls

"""
off_time の教師データを「各条件で一番良かった値」に変えて、MLP だけを学習し直し、テストする。

一番良かった値の選び方（select_ml_dataset.py と同じ規則）:
  目標達成した点の中で達成日の合計が最小。同じ値の点が複数あれば target（-10ΣJ）が最大の点。
  目標達成した点がない条件は、全点の中で同じ規則で選ぶ。
ts, pre_optlux, on_time は MLP の推定値（off_time_search_MLP と同じ）。

テスト:
  1. 元の train_regression と同じ GroupKFold（5分割）で、元のデータと新しいデータの MLP の予測精度を比べる
  2. 元の MLP と新しい MLP の予測値で最適化を計算し、達成日を比べる（今のコード、rtol=1e-5、睡眠中は最適化しない）
今ある MLP（datasets/ml_results/MLP.joblib）や既存の実験コードは書き換えない。
"""

ROOT = os.getcwd()
SRC = os.path.join(ROOT, "datasets", "off_time_search_MLP")
OUT = os.path.join(SRC, "retrain_MLP_best")
DATASET = os.path.join(SRC, "ml_dataset_offtime_MLP_best.csv")
OLD_MODEL = os.path.join(ROOT, "datasets", "ml_results", "MLP.joblib")

# シミュレーションで比べる条件: (名前, 人数, taux, BACK_TIME, 最適化日数)
TEST_CONDITIONS = [
    ("brute_force BACK_8h", 3, [23.8, 24.1, 24.3], 8.0, 8),
    ("brute_force BACK_12h", 3, [24.1, 24.4, 24.7], 12.0, 9),
]


# ============================================================
# 1. 教師データ
# ============================================================

def build_dataset():
    runs = pd.read_csv(os.path.join(SRC, "runs.csv"))
    runs = runs[runs.error.fillna("") == ""]
    rows, detail = [], []
    for cid, g in runs.groupby("cond_id"):
        ok = g[g.goal_complete.astype(str) == "True"]
        pool = ok if len(ok) else g
        m = pool.goal_achieved_day_sum.min()
        ties = pool[np.isclose(pool.goal_achieved_day_sum, m, atol=1e-9)]
        best = ties.loc[ties.target.idxmax()]
        rows.append({
            "back_time": best.back_time, "n_people": int(best.n_people),
            "taux_1": best.taux_1, "taux_2": best.taux_2, "taux_3": best.taux_3,
            "ts": int(best.ts), "pre_optlux": best.pre_optlux, "on_time": best.on_time,
            "off_time": best.off_time,
            "source_ts": "MLP", "source_pre_optlux": "MLP", "source_on_time": "MLP",
            "source_off_time": f"off_time_search_MLP/runs.csv cond_id={cid} (best: min day sum, then max target)",
        })
        detail.append({"cond_id": cid, "off_time": best.off_time, "goal_achieved_day_sum": m,
                       "target": best.target, "n_ties": len(ties), "all_failed": len(ok) == 0})
    pd.DataFrame(rows).to_csv(DATASET, index=False)
    pd.DataFrame(detail).to_csv(os.path.join(OUT, "selected_points.csv"), index=False)
    return pd.DataFrame(rows)


# ============================================================
# 2. 学習と交差検証
# ============================================================

def cv_mlp(df):
    X, y, _, targets = tr.prepare_data(df)
    groups = tr.make_groups(df)
    cv = tr.GroupKFold(n_splits=min(tr.N_SPLITS, groups.nunique()))
    res = []
    for tri, tei in cv.split(X, y, groups):
        m = tr.create_models()["MLP"]
        m.fit(X.iloc[tri], y.iloc[tri])
        p = m.predict(X.iloc[tei])
        for j, t in enumerate(targets):
            res.append({"target": t, "MAE": tr.mean_absolute_error(y.iloc[tei, j], p[:, j]),
                        "R2": tr.r2_score(y.iloc[tei, j], p[:, j])})
    return pd.DataFrame(res).groupby("target").agg(MAE=("MAE", "mean"), R2=("R2", "mean"))


# ============================================================
# 3. シミュレーション
# ============================================================

def features(n, taux, back):
    t = taux + [0.0] * (3 - len(taux))
    return pd.DataFrame([{"n_people": n, "taux_1": t[0], "taux_2": t[1], "taux_3": t[2], "back_time": back}])


def simulate(task):
    model_name, cond_name, n, taux, back, days, p = task
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.vdp_forger99_model.SOLVER_RTOL = 1e-5
    bom.vdp_forger99_model.SOLVER_ATOL = 1e-8
    bom.tqdm = lambda it, **k: it
    r = {"model": model_name, "condition": cond_name, "back_time": back, "taux": "/".join(map(str, taux)),
         "optimize_days": days, **p, "error": ""}
    start = time.time()
    try:
        _, Each_J, gc, _, _, _, d, _ = bom.run_single_optimization(
            ts=p["ts"], optimize_days=days, pre_optlux=p["pre_optlux"], on_time=p["on_time"],
            off_time=p["off_time"], back_time=back, taux=taux)
        r.update({"goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(d)),
                  "goal_achieved_days": "/".join(f"{x:.3f}" for x in d),
                  "target": float(-10 * np.sum(Each_J[:, 0]))})
    except Exception as e:
        r["error"] = repr(e)
    r["seconds"] = round(time.time() - start)
    return r


def predict_params(model, n, taux, back):
    p = model.predict(features(n, taux, back))[0]
    return {"ts": max(1, int(round(p[0]))), "pre_optlux": float(min(1500.0, max(150.0, p[1]))),
            "on_time": float(p[2]), "off_time": float(min(23.0, max(15.0, p[3])))}


def main():
    os.makedirs(OUT, exist_ok=True)
    new_df = build_dataset()
    print(f"教師データ: {DATASET}\n  off_time の分布: {new_df.off_time.describe().round(2).to_dict()}")

    old_df = pd.read_csv(os.path.join(ROOT, "datasets", "ml_dataset.csv"))
    cv_old, cv_new = cv_mlp(old_df), cv_mlp(new_df)
    cv = cv_old.add_suffix("_元のデータ").join(cv_new.add_suffix("_新しいデータ"))
    cv.to_csv(os.path.join(OUT, "cv_MLP.csv"))
    print("\n交差検証（GroupKFold）:\n", cv.round(3).to_string())

    X, y, _, _ = tr.prepare_data(new_df)
    new_model = tr.create_models()["MLP"]
    new_model.fit(X, y)
    joblib.dump(new_model, os.path.join(OUT, "MLP.joblib"))
    old_model = joblib.load(OLD_MODEL)

    # テストする条件: brute_force がある2条件 + off_time の探索の4条件
    cond = pd.read_csv(os.path.join(SRC, "conditions.csv")).set_index("cond_id")
    tests = list(TEST_CONDITIONS)
    for cid in (31, 59, 15, 103):
        c = cond.loc[cid]
        taux = [c[f"taux_{i}"] for i in range(1, int(c.n_people) + 1)]
        tests.append((f"cond {cid}", int(c.n_people), taux, float(c.back_time), int(c.optimize_days)))

    tasks, preds = [], []
    for name, model in (("元のMLP", old_model), ("新しいMLP", new_model)):
        for cname, n, taux, back, days in tests:
            p = predict_params(model, n, taux, back)
            preds.append({"model": name, "condition": cname, **p})
            tasks.append((name, cname, n, taux, back, days, p))
    pd.DataFrame(preds).to_csv(os.path.join(OUT, "predictions.csv"), index=False)
    with Pool(len(tasks)) as pool:
        res = pd.DataFrame(pool.map(simulate, tasks))
    res.to_csv(os.path.join(OUT, "simulation.csv"), index=False)
    print("\nシミュレーション:\n", res[["condition", "model", "ts", "pre_optlux", "on_time", "off_time",
                                      "goal_complete", "goal_achieved_day_sum", "goal_achieved_days",
                                      "target", "seconds", "error"]].round(3).to_string(index=False))
    print(f"\n保存先: {OUT}")


if __name__ == "__main__":
    main()
