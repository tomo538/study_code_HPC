#!/usr/bin/env python3
"""
check_phase_jump_validity.py の結果（trajectory.csv）から、1人目と2人目を並べた図を作る（計算はしない）。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, "..", "..", "datasets", "off_time_check", "位相の跳びの検証_cond111"))
T0_DAY = 10.0                         # 最適化の開始（0〜10日目は最適化前）
POINTS = ["off21（達成）", "off19（未達成）"]
PERSONS = {1: ("1人目（taux=23.8）", "#2a78d6"), 2: ("2人目（taux=24.25）", "#eb6834")}

plt.rcParams["font.family"] = "Noto Sans CJK JP"
traj = pd.read_csv(os.path.join(D, "trajectory.csv"))
fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), sharex=True)
for col, name in enumerate(POINTS):
    for p, (label, color) in PERSONS.items():
        d = traj[(traj.point == name) & (traj.person == p)]
        x = d.hour / 24 - T0_DAY       # 最適化の開始を0日目にする
        axes[0, col].plot(x, d.phase_diff_opt_h, color=color, lw=2, label=f"{label} 最適化コード")
        axes[0, col].plot(x, d.phase_diff_independent_h, color="#333333", lw=0.8, ls="--",
                          label="独立に再計算（DOP853）" if p == 2 else None)
        axes[1, col].plot(x, d.R, color=color, lw=1.8, label=label)
    axes[0, col].set_title(name)
    axes[0, col].set_ylabel("目標との位相の差 [h]")
    axes[1, col].set_ylabel("振れ幅 R")
    axes[1, col].set_ylim(0, None)
    axes[1, col].set_xlabel("最適化開始からの日数 [日]")
    for r in range(2):
        axes[r, col].grid(color="#e5e5e5")
        axes[r, col].set_xlim(0, traj.hour.max() / 24 - T0_DAY)
        axes[r, col].xaxis.set_major_locator(MultipleLocator(1))
axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
axes[1, 0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("cond 111（BACK 12h）：1人目と2人目の位相の差・振れ幅", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(D, "phase_jump_check_2persons.png"), dpi=150)
