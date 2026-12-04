#!/usr/bin/env python3

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

"""
check_sleep_effect_full.py の結果（ts=500）をまとめる図。
組ごとに、off_time と達成日の合計（小さいほど良い）を、睡眠中を最適化しない／する で比べる。
"""

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.join(ROOT, "datasets", "off_time_check", "睡眠中の最適化の検証_高精度")
TS = int(sys.argv[1]) if len(sys.argv) > 1 else 500  # 図にする ts（引数で指定）

BLUE, ORANGE = "#2a78d6", "#eb6834"         # 標準パレットの1番目・2番目
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
})

d = pd.read_csv(os.path.join(DIR, "results.csv"))
d = d[(d.error.fillna("") == "") & (d.ts == TS)]
d["sum"] = d[[f"goal_achieved_day_{i}" for i in (1, 2, 3)]].sum(axis=1)
main = d[d.rtol == 1e-5]
check = d[d.rtol == 1e-6]

sets = sorted(main.set.unique())
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for ax, s in zip(axes.flat, sets):
    m = main[main.set == s]
    off = m[~m.optimize_sleep].sort_values("off_time")
    on = m[m.optimize_sleep].sort_values("off_time")

    ax.axvspan(23.0, 26.3, color="#f0efec", zorder=0)
    ax.axvline(23.0, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.plot(off.off_time, off["sum"], "-o", color=BLUE, lw=2, ms=6, zorder=3, label="睡眠中は最適化しない")
    ax.plot(on.off_time, on["sum"], "-s", color=ORANGE, lw=2, ms=6, zorder=3, label="睡眠中も最適化する")
    # 最適化しない場合、23時より後は23時と同じ結果になる
    if len(off):
        ax.plot([23.0, 26.0], [off["sum"].iloc[-1]] * 2, ":", color=BLUE, lw=1.5, zorder=2)

    c = check[check.set == s]
    for _, r in c.iterrows():
        ax.plot(r.off_time, r["sum"], "o", ms=10, mfc="none", mec=INK, mew=1.2, zorder=4)

    ax.set_title(f"{s}：taux {m.taux.iloc[0]}（{int(m.optimize_days.iloc[0])}日間）", color=INK, fontsize=10)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

for ax in axes[1]:
    ax.set_xlabel("off_time [時]（24 = 0時、26 = 2時）")
    ax.set_xticks(range(17, 27))
for ax in axes[:, 0]:
    ax.set_ylabel("達成日の合計 [日]（小さいほど良い）")

handles, labels = axes.flat[0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], ls="none", marker="o", ms=10, mfc="none", mec=INK, mew=1.2))
labels.append("rtol=1e-6 で計算した確認点")
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, fontsize=10)
fig.suptitle(f"睡眠中の最適化と off_time（ts={TS}、rtol=1e-5、灰色の範囲は就寝後の23時以降。縦軸は組ごとに異なる）",
             color=INK, fontsize=11, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.91))
out = os.path.join(DIR, f"summary_ts{TS}.png")
fig.savefig(out, dpi=150)
print(out)

# ---- off_time を23時より後に広げる効果（睡眠中も最適化する場合） ----
print("\n組  する(17〜23時)の最良  する(23.5〜26時)の最良  しない(17〜23時)の最良")
for s in sets:
    m = main[main.set == s]
    on = m[m.optimize_sleep]
    early, late = on[on.off_time <= 23.0], on[on.off_time > 23.0]
    off = m[~m.optimize_sleep]
    print(f"{s}   {early['sum'].min():6.2f} @{early.loc[early['sum'].idxmin(), 'off_time']:4.1f}"
          f"       {late['sum'].min():6.2f} @{late.loc[late['sum'].idxmin(), 'off_time']:4.1f}"
          f"         {off['sum'].min():6.2f} @{off.loc[off['sum'].idxmin(), 'off_time']:4.1f}")
