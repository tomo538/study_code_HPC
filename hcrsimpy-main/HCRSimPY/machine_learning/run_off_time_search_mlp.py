#!/usr/bin/env python3

import os
import sys
import csv
import json
import time
import shutil
from datetime import datetime
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bayes_opt_main as bom
import HCRSimPY.light_schedules.LightSchedule修論 as ls
from custom_regressors import RBFInterpolatorRegressor  # noqa: F401

"""
MLP で推定したパラメータ（ts, pre_optlux, on_time）を固定し、off_time だけを探索して、
条件ごとに一番良い off_time を求める。

条件は元の実験（datasets/ml_dataset.csv の150条件）と同じ。
  - 最適化日数: 条件ごとに determine_optimize_days（FIXED_DEFAULTS、既定の精度）で決める（元の実験と同じ方法）
  - off_time: 15〜23時を0.2時間刻み（41点）。睡眠中は最適化しない
  - 計算精度: rtol=1e-5
一番良い off_time の選び方:
  達成日の合計で比べ、最良から 0.05日以内の off_time の範囲の真ん中を選ぶ（範囲も記録する）。

使い方:
  python run_off_time_search_mlp.py            準備（初回のみ）→ 計算（途中から再開できる）→ まとめ
  python run_off_time_search_mlp.py summarize  まとめだけ作り直す（計算の途中でも使える）
既存の実験コードは書き換えず、bayes_opt_main を import して使うだけ。
"""

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "datasets", "off_time_search_MLP")
CONDITIONS_CSV = os.path.join(OUT, "conditions.csv")
RUNS_CSV = os.path.join(OUT, "runs.csv")
BEST_CSV = os.path.join(OUT, "best_off_time.csv")
DATASET_CSV = os.path.join(OUT, "ml_dataset_offtime_MLP.csv")
README = os.path.join(OUT, "README.txt")

SOURCE_DATASET = os.path.join(ROOT, "datasets", "ml_dataset.csv")
MLP_MODEL = os.path.join(ROOT, "datasets", "ml_results", "MLP.joblib")

OFF_TIMES = [float(o) for o in np.round(np.arange(15.0, 23.0 + 1e-9, 0.2), 1)]
RTOL = 1e-5
TOLERANCE_DAYS = 0.05
N_CPU = 16

RUN_HEADER = [
    "cond_id", "back_time", "n_people", "taux_1", "taux_2", "taux_3", "optimize_days",
    "ts", "pre_optlux", "on_time", "off_time", "rtol",
    "target", "final_J", "Each_J_1", "Each_J_2", "Each_J_3",
    "goal_complete", "goal_achieved_day_1", "goal_achieved_day_2", "goal_achieved_day_3",
    "goal_achieved_day_sum", "iterations", "seconds", "error",
]

# ---- 設定（元の実験と同じ・修正済みの部分はそのまま） ----
bom.OPTIMIZE_SLEEP = False
ls.J_SAMPLE_STEP = 1
bom.J_SAMPLE_STEP = 1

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


def taux_of(row):
    return [float(row[f"taux_{i}"]) for i in range(1, int(row["n_people"]) + 1)]


# ============================================================
# 準備
# ============================================================

def find_days(args):
    cond_id, back_time, taux = args
    set_precision(1e-3)   # 元の実験と同じ（既定の精度）
    d = bom.determine_optimize_days(
        ts=bom.FIXED_DEFAULTS["ts"], pre_optlux=bom.FIXED_DEFAULTS["pre_optlux"],
        on_time=bom.FIXED_DEFAULTS["on_time"], off_time=bom.FIXED_DEFAULTS["off_time"],
        back_time=back_time, taux=taux,
    )
    return cond_id, int(d)


def prepare():
    src = pd.read_csv(SOURCE_DATASET)
    cond = src[["back_time", "n_people", "taux_1", "taux_2", "taux_3"]].copy()
    # 3人 → 2人 → 1人 の順に計算する（途中で止めても3人の条件から使えるように）
    cond = cond.sort_values(["n_people", "back_time", "taux_1", "taux_2", "taux_3"],
                            ascending=[False, True, True, True, True]).reset_index(drop=True)
    cond.insert(0, "cond_id", range(len(cond)))

    mlp = joblib.load(MLP_MODEL)
    pred = mlp.predict(cond[["n_people", "taux_1", "taux_2", "taux_3", "back_time"]])
    cond["ts"] = [max(1, int(round(p[0]))) for p in pred]
    cond["pre_optlux"] = [min(1500.0, max(150.0, float(p[1]))) for p in pred]
    cond["on_time"] = [float(p[2]) for p in pred]
    cond["off_time_MLP"] = [float(p[3]) for p in pred]   # 参考（探索には使わない）

    tasks = [(int(r["cond_id"]), float(r["back_time"]), taux_of(r)) for r in cond.to_dict("records")]
    with Pool(N_CPU) as pool:
        days = dict(pool.map(find_days, tasks, chunksize=1))
    cond["optimize_days"] = cond.cond_id.map(days)
    cond.to_csv(CONDITIONS_CSV, index=False)
    return cond


def write_readme(cond):
    text = f"""off_time の探索（MLP の推定値を使用）
作成: {datetime.now():%Y-%m-%d %H:%M}

■ 目的
MLP（datasets/ml_results/MLP.joblib）で推定した ts, pre_optlux, on_time を固定し、
off_time だけを探索して、条件ごとに一番良い off_time を求める。
（元のデータでは off_time の探索結果が計算誤差のノイズで信頼できなかったため）

■ 条件（元の実験 = run_back_time_grid.py / datasets/ml_dataset.csv と同じ）
- 条件: ml_dataset.csv の {len(cond)} 条件（BACK_TIME 2〜12時間 × 1〜3人の taux の組）
- 生活スケジュール: bayes_opt_main.FIXED_PARAMS（起床7時、就寝23時）
- 最適化日数: 条件ごとに determine_optimize_days（FIXED_DEFAULTS、既定の精度 rtol=1e-3）で決定
- ts, pre_optlux, on_time: MLP の推定値（ts は四捨五入、pre_optlux は150〜1500に制限）
- off_time: 15〜23時を0.2時間刻み（{len(OFF_TIMES)}点）
- 睡眠中は最適化しない（OPTIMIZE_SLEEP = False）
- 計算精度: rtol={RTOL:g}（元の実験は既定の 1e-3。既定の精度では off_time の差より計算誤差の方が大きいため）

■ 元の実験から修正済みのまま使っている点
1. 制御点の修正: 時刻を0.1ずつ足す誤差で、9時の制御点が重複し、最終日の22〜23時が最適化されていなかったバグを修正済み
2. 目標達成の判定は0.1時間ごと（J_SAMPLE_STEP=1）。目標値・しきい値も1日240点
3. goal_complete は最終結果で「全員がある時刻から最後まで目標の範囲に入っている」ときだけ True
4. 睡眠中の最適化・しきい値・移動量の上限などの追加設定はすべて無効
5. max_iterations=100 は上限であり、100回より前に止まること自体は問題ではない

■ 一番良い off_time の選び方
達成日の合計（goal_achieved_day_sum、小さいほど良い）で比べ、最良から {TOLERANCE_DAYS} 日以内の
off_time の範囲（最早〜最遅）の真ん中を選び、0.2時間刻みに丸める。
全 off_time で目標未達成の条件は、達成日の合計で同じように選び、best_off_time.csv の all_failed を True にする。

■ ファイル
- conditions.csv               条件ごとの MLP 推定値と最適化日数（off_time_MLP は参考値で探索には使っていない）
- runs.csv                     全計算の結果（1行 = 1条件 × 1 off_time）。iterations は最適化の繰り返し回数
- best_off_time.csv            条件ごとに選んだ off_time、ほぼ同じ範囲（off_time_min〜off_time_max）、その時の結果
- ml_dataset_offtime_MLP.csv   ml_dataset.csv と同じ列の形。そのまま学習に使える
                               （ts, pre_optlux, on_time は MLP の推定値、off_time は今回の探索結果）
- code_snapshot/               実行時のコードのコピー

■ 使うときの注意
新しい off_time は「MLP が推定した他のパラメータのもとで一番良い off_time」。
他のパラメータも MLP の推定値と組み合わせて使う前提のデータ。

■ 実行
python HCRSimPY/machine_learning/run_off_time_search_mlp.py            （途中から再開できる）
python HCRSimPY/machine_learning/run_off_time_search_mlp.py summarize  （まとめだけ作り直す）
"""
    with open(README, "w", encoding="utf-8") as f:
        f.write(text)


def snapshot_code():
    dst = os.path.join(OUT, "code_snapshot")
    os.makedirs(dst, exist_ok=True)
    for p in [
        os.path.abspath(__file__),
        os.path.join(HERE, "bayes_opt_main.py"),
        os.path.join(ROOT, "HCRSimPY", "light_schedules", "LightSchedule修論.py"),
        os.path.join(ROOT, "HCRSimPY", "models", "vdp_forger99_model修論.py"),
    ]:
        shutil.copy2(p, dst)


# ============================================================
# 計算
# ============================================================

def run_one(task):
    c, off_time = task
    taux = taux_of(c)
    set_precision(RTOL)
    r = {k: c[k] for k in ["cond_id", "back_time", "n_people", "taux_1", "taux_2", "taux_3",
                           "optimize_days", "ts", "pre_optlux", "on_time"]}
    r.update({"off_time": off_time, "rtol": RTOL, "error": ""})
    start = time.time()
    try:
        final_J, Each_J, goal_complete, _, _, _, days, _ = bom.run_single_optimization(
            ts=int(c["ts"]), optimize_days=int(c["optimize_days"]), pre_optlux=float(c["pre_optlux"]),
            on_time=float(c["on_time"]), off_time=off_time, back_time=float(c["back_time"]), taux=taux,
        )
        r.update({"target": float(-(10 * np.sum(Each_J[:, 0]))), "final_J": float(final_J[0]),
                  "goal_complete": bool(goal_complete), "goal_achieved_day_sum": float(np.sum(days))})
        for i in range(len(taux)):
            r[f"Each_J_{i + 1}"] = float(Each_J[i, 0])
            r[f"goal_achieved_day_{i + 1}"] = float(days[i])
    except Exception as e:
        r["error"] = repr(e)
    r["iterations"] = ITERATIONS["n"]
    r["seconds"] = round(time.time() - start)
    return r


def run_all(cond):
    done = set()
    if os.path.exists(RUNS_CSV):
        prev = pd.read_csv(RUNS_CSV)
        prev = prev[prev.error.fillna("") == ""]
        done = set(zip(prev.cond_id.astype(int), prev.off_time.round(1)))
    tasks = [(c, o) for c in cond.to_dict("records") for o in OFF_TIMES
             if o > c["on_time"] and (int(c["cond_id"]), round(o, 1)) not in done]
    print(f"計算: 全{len(cond) * len(OFF_TIMES)}点, 残り {len(tasks)}点", flush=True)
    exists = os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_HEADER)
        if not exists:
            w.writeheader()
        with Pool(N_CPU) as pool:
            for n, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
                w.writerow(r)
                f.flush()
                print(f"[{n}/{len(tasks)}] cond={r['cond_id']} off={r['off_time']} "
                      f"days={r.get('goal_achieved_day_sum', float('nan')):.3f} it={r['iterations']} "
                      f"{r['seconds']}秒 {r['error']}", flush=True)


# ============================================================
# まとめ
# ============================================================

def summarize():
    cond = pd.read_csv(CONDITIONS_CSV)
    runs = pd.read_csv(RUNS_CSV)
    runs = runs[runs.error.fillna("") == ""]
    best_rows, ds_rows = [], []
    for c in cond.itertuples():
        g = runs[runs.cond_id == c.cond_id].sort_values("off_time")
        n_expected = sum(o > c.on_time for o in OFF_TIMES)
        if len(g) < n_expected:
            continue   # 未完了の条件は飛ばす
        ok = g[g.goal_complete == True]  # noqa: E712
        pool = ok if len(ok) else g
        best_sum = pool.goal_achieved_day_sum.min()
        near = pool[pool.goal_achieved_day_sum <= best_sum + TOLERANCE_DAYS]
        lo, hi = near.off_time.min(), near.off_time.max()
        chosen = round(round((lo + hi) / 2 / 0.2) * 0.2, 1)
        chosen_row = g.iloc[(g.off_time - chosen).abs().argmin()]
        best = pool.loc[pool.goal_achieved_day_sum.idxmin()]
        best_rows.append({
            "cond_id": c.cond_id, "back_time": c.back_time, "n_people": c.n_people,
            "taux_1": c.taux_1, "taux_2": c.taux_2, "taux_3": c.taux_3, "optimize_days": c.optimize_days,
            "ts": c.ts, "pre_optlux": c.pre_optlux, "on_time": c.on_time,
            "off_time": chosen, "off_time_min": lo, "off_time_max": hi, "n_near": len(near),
            "best_goal_achieved_day_sum": best_sum, "best_off_time_single": best.off_time,
            "chosen_goal_achieved_day_sum": chosen_row.goal_achieved_day_sum,
            "chosen_target": chosen_row.target, "chosen_goal_complete": chosen_row.goal_complete,
            "all_failed": len(ok) == 0, "off_time_MLP": c.off_time_MLP,
        })
        ds_rows.append({
            "back_time": c.back_time, "n_people": c.n_people,
            "taux_1": c.taux_1, "taux_2": c.taux_2, "taux_3": c.taux_3,
            "ts": c.ts, "pre_optlux": c.pre_optlux, "on_time": c.on_time, "off_time": chosen,
            "source_ts": "MLP", "source_pre_optlux": "MLP", "source_on_time": "MLP",
            "source_off_time": f"off_time_search_MLP/runs.csv cond_id={c.cond_id}",
        })
    pd.DataFrame(best_rows).to_csv(BEST_CSV, index=False)
    pd.DataFrame(ds_rows).to_csv(DATASET_CSV, index=False)
    print(f"まとめ: {len(best_rows)}/{len(cond)} 条件が完了。{BEST_CSV}, {DATASET_CSV}")


def main():
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize()
        return
    if os.path.exists(CONDITIONS_CSV):
        cond = pd.read_csv(CONDITIONS_CSV)
    else:
        print("準備: MLP の推定値と最適化日数を求めています", flush=True)
        cond = prepare()
        write_readme(cond)
        snapshot_code()
    print(f"条件数 {len(cond)}, 最適化日数 {cond.optimize_days.value_counts().sort_index().to_dict()}", flush=True)
    run_all(cond)
    summarize()


if __name__ == "__main__":
    main()
