#!/usr/bin/env python3
"""
off_time の教師データを「厳密な最良の時間帯の真ん中」にする。
  - 条件ごとに、目標達成した点（なければ全点）の中で、達成日の合計が最小値と完全に一致する off_time を集める
  - 0.2時間刻みで連続している off_time を1つの帯とする
  - 帯が複数あるときは一番広い帯。同じ広さの帯が複数あるときは、帯の中の target（-10ΣJ）の平均が最大の帯
  - その帯の真ん中（(始まり + 終わり) / 2）を off_time の教師データにする
ts, pre_optlux, on_time は今までどおり MLP の推定値（off_time_search_MLP/runs.csv の値）。
目標を一度も達成しなかった cond 57, 141 は外す。
既存のデータ・コードは書き換えない（新しいファイルに保存する）。
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "datasets", "off_time_search_MLP"))
OUT_DATASET = os.path.join(SRC, "ml_dataset_offtime_MLP_bestband.csv")
OUT_DETAIL = os.path.join(SRC, "ml_dataset_offtime_MLP_bestband_detail.csv")
STEP = 0.2
EXCLUDE = [57, 141]


def best_bands(g):
    g = g.sort_values("off_time")
    o, d, t = g.off_time.values, g.goal_achieved_day_sum.values, g.target.values
    is_best = np.isclose(d, d.min(), atol=1e-9)
    bands, cur = [], []
    for i, b in enumerate(is_best):
        if b and cur and o[i] - o[cur[-1]] <= STEP + 1e-6:
            cur.append(i)
        elif b:
            if cur:
                bands.append(cur)
            cur = [i]
        elif cur:
            bands.append(cur)
            cur = []
    if cur:
        bands.append(cur)
    return [(o[b[0]], o[b[-1]], len(b), t[b].mean()) for b in bands], d.min()


def main():
    runs = pd.read_csv(os.path.join(SRC, "runs.csv"))
    runs = runs[runs.error.fillna("") == ""]
    rows, detail = [], []
    for cid, g in runs.groupby("cond_id"):
        if cid in EXCLUDE:
            continue
        ok = g[g.goal_complete.astype(str) == "True"]
        pool = ok if len(ok) else g
        bands, m = best_bands(pool)
        lo, hi, n, _ = max(bands, key=lambda b: (b[2], b[3]))
        first = g.iloc[0]
        rows.append({
            "back_time": first.back_time, "n_people": int(first.n_people),
            "taux_1": first.taux_1, "taux_2": first.taux_2, "taux_3": first.taux_3,
            "ts": int(first.ts), "pre_optlux": first.pre_optlux, "on_time": first.on_time,
            "off_time": round((lo + hi) / 2, 3),
            "source_ts": "MLP", "source_pre_optlux": "MLP", "source_on_time": "MLP",
            "source_off_time": f"off_time_search_MLP/runs.csv cond_id={cid} (middle of exact-best band)",
        })
        detail.append({"cond_id": cid, "goal_achieved_day_sum_best": m, "band_lo": lo, "band_hi": hi,
                       "band_points": n, "off_time": round((lo + hi) / 2, 3), "n_bands": len(bands),
                       "all_bands": " ".join(f"{a:g}-{b:g}" for a, b, _, _ in bands),
                       "all_failed": len(ok) == 0})
    pd.DataFrame(rows).to_csv(OUT_DATASET, index=False)
    pd.DataFrame(detail).to_csv(OUT_DETAIL, index=False)


if __name__ == "__main__":
    main()
