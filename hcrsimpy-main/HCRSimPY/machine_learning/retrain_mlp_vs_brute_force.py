#!/usr/bin/env python3

import os
import sys
import glob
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
off_time の教師データ（厳密な最良の時間帯の真ん中、ml_dataset_offtime_MLP_bestband.csv。
make_offtime_bestband_dataset.py で作成）で MLP を学習し直し、
元の MLP と一緒に、高精度 brute_force を計算した21条件で比べる。
  - 目標を一度も達成しなかった cond 57, 141 は学習から外す
  - 4つのパラメータ（ts, pre_optlux, on_time, off_time）すべてを MLP で予測し、その値で最適化を計算
    （rtol=1e-5、睡眠中は最適化しない、最適化日数は brute_force と同じ conditions.csv の値）
  - 達成日の合計が brute_force の点の中で何位に当たるかを出す
今ある MLP や既存の実験コード・結果は書き換えない。
"""

ROOT = os.getcwd()
SRC = os.path.join(ROOT, "datasets", "off_time_search_MLP")
OUT = os.path.join(SRC, "retrain_MLP_bestband")
DATASET = os.path.join(SRC, "ml_dataset_offtime_MLP_bestband.csv")
OLD_MODEL = os.path.join(ROOT, "datasets", "ml_results", "MLP.joblib")
BF_DIRS = [os.path.join(ROOT, "datasets", "brute_force_highprec_reduced"),
           os.path.join(ROOT, "datasets", "brute_force_highprec")]
EXCLUDE = [57, 141]
KEYS = ["back_time", "n_people", "taux_1", "taux_2", "taux_3"]


def load_training():
    df = pd.read_csv(DATASET)
    cond = pd.read_csv(os.path.join(SRC, "conditions.csv"))
    df = df.merge(cond[["cond_id"] + KEYS], on=KEYS, how="left", validate="one_to_one")
    return df[~df.cond_id.isin(EXCLUDE)].reset_index(drop=True)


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


def predict_params(model, c):
    x = pd.DataFrame([{k: c[k] for k in ["n_people", "taux_1", "taux_2", "taux_3", "back_time"]}])
    p = model.predict(x)[0]
    return {"ts": max(1, int(round(p[0]))), "pre_optlux": float(min(1500.0, max(150.0, p[1]))),
            "on_time": float(p[2]), "off_time": float(min(23.0, max(15.0, p[3])))}


def simulate(task):
    model_name, c, p = task
    bom.OPTIMIZE_SLEEP = False
    ls.J_SAMPLE_STEP = 1
    bom.J_SAMPLE_STEP = 1
    bom.vdp_forger99_model.SOLVER_RTOL = 1e-5
    bom.vdp_forger99_model.SOLVER_ATOL = 1e-8
    bom.tqdm = lambda it, **k: it
    taux = [c[f"taux_{i}"] for i in range(1, int(c["n_people"]) + 1)]
    r = {"model": model_name, "cond_id": int(c["cond_id"]), **p, "error": ""}
    start = time.time()
    try:
        _, Each_J, gc, _, _, _, d, _ = bom.run_single_optimization(
            ts=p["ts"], optimize_days=int(c["optimize_days"]), pre_optlux=p["pre_optlux"],
            on_time=p["on_time"], off_time=p["off_time"], back_time=float(c["back_time"]), taux=taux)
        r.update({"goal_complete": bool(gc), "goal_achieved_day_sum": float(np.sum(d)),
                  "target": float(-10 * np.sum(Each_J[:, 0]))})
    except Exception as e:
        r["error"] = repr(e)
    r["seconds"] = round(time.time() - start)
    return r


def bf_results():
    out = {}
    for d in BF_DIRS:
        for f in glob.glob(os.path.join(d, "cond*", "results.csv")):
            r = pd.read_csv(f)
            r = r[(r.error.fillna("") == "") & (~r.off_time_from_23.astype(bool))]
            cid = int(r.cond_id.iloc[0])
            if cid not in out or len(r) > len(out[cid]):
                out[cid] = r
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_training()
    df.to_csv(os.path.join(OUT, "training_data.csv"), index=False)

    cv = cv_mlp(df)
    cv.to_csv(os.path.join(OUT, "cv_MLP.csv"))

    X, y, _, _ = tr.prepare_data(df)
    new_model = tr.create_models()["MLP"]
    new_model.fit(X, y)
    joblib.dump(new_model, os.path.join(OUT, "MLP.joblib"))
    old_model = joblib.load(OLD_MODEL)

    bf = bf_results()
    cond = pd.read_csv(os.path.join(SRC, "conditions.csv")).set_index("cond_id")
    tasks = []
    for cid in sorted(bf):
        c = cond.loc[cid].to_dict() | {"cond_id": cid}
        for name, model in (("元のMLP", old_model), ("新しいMLP", new_model)):
            tasks.append((name, c, predict_params(model, c)))
    with Pool(16) as pool:
        res = pd.DataFrame(pool.map(simulate, tasks, chunksize=1))

    rows = []
    for r in res.to_dict("records"):
        b = bf[r["cond_id"]]
        d = b.goal_achieved_day_sum
        ok = b[b.goal_complete.astype(str) == "True"]
        r.update({"n_people": int(cond.loc[r["cond_id"], "n_people"]),
                  "back_time": cond.loc[r["cond_id"], "back_time"],
                  "bf_points": len(b), "bf_best": d.min(), "bf_median": d.median(),
                  "bf_best_goal_complete": ok.goal_achieved_day_sum.min() if len(ok) else np.nan})
        if r["error"] == "":
            r["diff_from_bf_best"] = r["goal_achieved_day_sum"] - d.min()
            r["bf_rank"] = int((d < r["goal_achieved_day_sum"] - 1e-9).sum()) + 1
            r["bf_rank_percent"] = 100.0 * (r["bf_rank"] - 1) / len(b)
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(["n_people", "back_time", "cond_id", "model"])
    out.to_csv(os.path.join(OUT, "compare_with_brute_force.csv"), index=False)


if __name__ == "__main__":
    main()
