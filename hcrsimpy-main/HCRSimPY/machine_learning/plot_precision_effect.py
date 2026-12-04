#!/usr/bin/env python3
"""
計算精度（rtol）を上げると最適化の結果が良くなることを示す図（実験記録 9・13・14 のデータを使う）。

条件: BACK_8h, taux=23.8/24.25/24.7, ts=500, pre_optlux=1000, on_time=12, 9日間, 修正前のコード, 達成日は1時間ごとの判定
  A: 既定の精度 rtol=1e-3 で最適化・評価
  C: 高精度 rtol=1e-6 で最適化・評価
新しい計算はしない。既存の results.csv を読むだけ。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.abspath(os.path.join(HERE, "..", "..", "datasets", "off_time_check"))
COND = "BACK_8h_taux_23.800_24.250_24.700"
OUT = os.path.join(CHECK, f"{COND}_精度の効果まとめ")

COLORS = {"A": "#eb6834", "C": "#2a78d6"}
LABELS = {"A": "rtol=1e-3 で最適化・評価（これまで）",
          "C": "rtol=1e-6 で最適化・評価"}

plt.rcParams["font.family"] = "Noto Sans CJK JP"


def load():
    ab = pd.read_csv(os.path.join(CHECK, f"{COND}_精度の切り分け", "results.csv"))
    ab = ab[ab.error.fillna("") == ""]
    a = ab[["off_time", "A_target", "A_days_sum"]].set_axis(["off_time", "target", "days_sum"], axis=1)

    c1 = pd.read_csv(os.path.join(CHECK, f"{COND}_元コード_rtol1e-6", "results.csv"))
    c2 = pd.read_csv(os.path.join(CHECK, f"{COND}_高精度_18-23時", "results.csv"))
    c2 = c2[np.isclose(c2.rtol, 1e-6)]
    c = pd.concat([c1, c2])
    c = c[c.error.fillna("") == ""]
    c["days_sum"] = c.goal_achieved_day_1 + c.goal_achieved_day_2 + c.goal_achieved_day_3
    c = c[["off_time", "target", "days_sum"]]
    return {k: d.assign(off_time=d.off_time.round(1)).sort_values("off_time").reset_index(drop=True)
            for k, d in (("A", a), ("C", c))}


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()

    # C がある off_time だけで比べる（同じ点どうし）
    common = set(data["C"].off_time)
    rows = []
    for k, d in data.items():
        s = d[d.off_time.isin(common)]
        rows.append({"series": k, "n": len(s),
                     "target_median": s.target.median(), "target_best": s.target.max(),
                     "days_sum_median": s.days_sum.median(), "days_sum_best": s.days_sum.min(),
                     "days_sum_max": s.days_sum.max()})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    paired = data["A"].merge(data["C"], on="off_time", how="left", suffixes=("_A", "_C"))
    paired.to_csv(os.path.join(OUT, "paired.csv"), index=False)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, col, ylabel in ((axes[0], "target", "target（= -10ΣJ、大きいほど良い）"),
                            (axes[1], "days_sum", "目標達成日の合計 [日]（小さいほど良い）")):
        for k in ("A", "C"):
            d = data[k]
            ax.plot(d.off_time, d[col], color=COLORS[k], lw=2,
                    ls="-", marker="o", ms=4 if k != "C" else 6,
                    label=LABELS[k], zorder=3 if k == "C" else 2)
        ax.set_ylabel(ylabel)
        ax.grid(color="#dddddd", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    axes[1].set_xlabel("off_time [時]")
    fig.suptitle("計算精度を変えたときの最適化結果（BACK_8h, taux=23.8/24.25/24.7, ts=500, pre_optlux=1000, on_time=12）",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "precision_effect.png"), dpi=150)

    # 同じ点どうしの中央値（棒グラフ）
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, col, title in ((axes[0], "target_median", "target の中央値（大きいほど良い）"),
                           (axes[1], "days_sum_median", "達成日の合計の中央値 [日]（小さいほど良い）")):
        vals = summary.set_index("series")[col]
        names = ["rtol=1e-3", "rtol=1e-6"]
        if col == "target_median":
            bars = ax.bar(names, vals.values, color=[COLORS[k] for k in vals.index], width=0.6)
            ax.set_ylim(min(vals) * 1.15, 0)
            pos = [(b.get_x() + b.get_width() / 2, v) for b, v in zip(bars, vals.values)]
        else:
            # 0 から始めない軸なので棒ではなく点で示す
            ax.scatter(names, vals.values, color=[COLORS[k] for k in vals.index], s=120, zorder=3)
            ax.set_ylim(min(vals) - 1, max(vals) + 1)
            ax.set_xlim(-0.5, 1.5)
            pos = list(zip(range(len(vals)), vals.values))
        for (x, v) in pos:
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, -14 if col == "target_median" else 9),
                        textcoords="offset points", ha="center", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#dddddd", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"同じ off_time の点（{len(common)}点）での比較", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "precision_effect_summary.png"), dpi=150)


if __name__ == "__main__":
    main()
