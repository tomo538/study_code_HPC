"""
Brute force の rank 1 (同着が多数) と、実験 (ML) で得たパラメータを比較する。
比較対象: ts, pre_optlux, on_time, off_time

rank 1 と goal_achieved_day_sum が同じ値の行を「同着 1 位」として扱う。

上段: パラメータごとの分布
      青 = 同着 1 位の全件 (箱ひげ + 値ごとの件数を点の大きさで表示)
      橙 = 実験値 (◆ と横破線)
下段: 平行座標プロット
      青線 = rank 1 の各組み合わせ (重なりが多いほど濃い)
      橙線 = 実験値の組み合わせ
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

BRUTE_PATH = Path(
    "/home/ubuntu/Documents/hcrsimpy-main/datasets/brute_force/BACK_8h/3person/"
    "taux_23.800_24.100_24.300/results_ranked.csv"
)
EXP_PATH = Path(
    "/home/ubuntu/Documents/hcrsimpy-main/datasets/single_condition/BACK_8h/3person/"
    "taux_23.800_24.100_24.300/single_condition_rank_comparison.csv"
)
OUT_PATH = EXP_PATH.parent / "rank1_vs_experiment.png"

PARAMS = ["ts", "pre_optlux", "on_time", "off_time"]
UNITS = {"ts": "", "pre_optlux": "[lux]", "on_time": "[h]", "off_time": "[h]"}
COLOR_BRUTE = "tab:blue"
COLOR_EXP = "tab:orange"
EXP_MARKERS = ["D", "^", "s", "v", "P", "X", "o", "*"]


def fmt(v):
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


def exp_label(row):
    if "rank" in row and pd.notna(row["rank"]):
        return f"{row['model']} (rank {int(row['rank'])})"
    return str(row["model"])


def plot_distribution(ax, p, top, exp):
    vals = top[p].to_numpy(dtype=float)

    # 箱ひげ (rank 1 の分布)
    ax.boxplot(vals, positions=[0], widths=0.5, patch_artist=True,
               boxprops=dict(facecolor=COLOR_BRUTE, alpha=0.15, edgecolor=COLOR_BRUTE),
               medianprops=dict(color=COLOR_BRUTE, lw=2),
               whiskerprops=dict(color=COLOR_BRUTE), capprops=dict(color=COLOR_BRUTE),
               showfliers=False)

    # 値ごとの件数を点の大きさで表示 (グリッド探索で値が重なるため)
    uniq, cnt = np.unique(vals, return_counts=True)
    ax.scatter(np.zeros_like(uniq), uniq, s=30 + 400 * cnt / cnt.max(),
               color=COLOR_BRUTE, alpha=0.6, edgecolor="black", zorder=3)
    if len(uniq) <= 15:
        for u, c in zip(uniq, cnt):
            ax.annotate(f"×{c}", (0, u), xytext=(14, 0), textcoords="offset points",
                        va="center", fontsize=8, color=COLOR_BRUTE)

    # 実験値
    for i, (_, row) in enumerate(exp.iterrows()):
        v = row[p]
        ax.axhline(v, color=COLOR_EXP, ls="--", lw=1, alpha=0.7, zorder=1)
        ax.scatter(1, v, s=110, color=COLOR_EXP, edgecolor="black",
                   marker=EXP_MARKERS[i % len(EXP_MARKERS)], zorder=4)
        ax.annotate(f"{v:.2f}", (1, v), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color="saddlebrown")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Brute force\ntied rank 1 (n={len(vals)})", "Experiment"], fontsize=9)
    ax.set_xlim(-0.7, 1.7)
    ax.set_title(p)
    ax.set_ylabel(f"{p} {UNITS[p]}".strip())
    ax.grid(axis="y", alpha=0.3)


def plot_parallel(ax, top, exp):
    both = pd.concat([top[PARAMS], exp[PARAMS]]).astype(float)
    lo, hi = both.min(), both.max()
    span = (hi - lo).replace(0, 1)
    norm = lambda df: (df[PARAMS].astype(float) - lo) / span
    x = np.arange(len(PARAMS))

    # 同じ組み合わせは 1 本にまとめ、件数で太さを変える
    combos = top[PARAMS].astype(float).value_counts().reset_index(name="n")
    combos_n = norm(combos)
    nmax = combos["n"].max()
    alpha = max(0.08, min(0.6, 3 / len(combos)))
    for (_, r), n in zip(combos_n.iterrows(), combos["n"]):
        ax.plot(x, r.to_numpy(), color=COLOR_BRUTE, alpha=alpha,
                lw=1 + 3 * n / nmax, zorder=2)

    for i, ((_, r), (_, row)) in enumerate(zip(norm(exp).iterrows(), exp.iterrows())):
        ax.plot(x, r.to_numpy(), color=COLOR_EXP, lw=2.5, zorder=3,
                marker=EXP_MARKERS[i % len(EXP_MARKERS)], ms=8, mec="black")

    for xi, p in zip(x, PARAMS):
        ax.axvline(xi, color="gray", lw=0.8, zorder=1)
        ax.text(xi, -0.07, fmt(lo[p]), ha="center", va="top", fontsize=8)
        ax.text(xi, 1.07, fmt(hi[p]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p} {UNITS[p]}".strip() for p in PARAMS])
    ax.tick_params(axis="x", pad=18)
    ax.set_yticks([])
    ax.set_ylim(-0.15, 1.15)
    ax.set_xlim(-0.3, len(PARAMS) - 0.7)
    ax.set_title(f"Parameter combinations ({len(combos)} unique among tied rank 1)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)


def main():
    brute = pd.read_csv(BRUTE_PATH)
    # rank 1 と goal_achieved_day_sum が同じ行を「同着 1 位」とみなす
    best = brute.sort_values("rank").iloc[0]
    tie_key = best["goal_achieved_day_sum"]
    top = brute.loc[np.isclose(brute["goal_achieved_day_sum"], tie_key)]
    exp = pd.read_csv(EXP_PATH)
    print(f"tied with rank 1 (goal_achieved_day_sum = {tie_key}): {len(top)} rows")
    print(top[PARAMS].describe().T[["min", "50%", "max"]])

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9], hspace=0.45, wspace=0.4)
    for j, p in enumerate(PARAMS):
        plot_distribution(fig.add_subplot(gs[0, j]), p, top, exp)
    plot_parallel(fig.add_subplot(gs[1, :]), top, exp)

    handles = [Line2D([], [], color=COLOR_BRUTE, marker="o", ls="-", alpha=0.7,
                      label=f"Brute force tied rank 1 (n={len(top)})")]
    handles += [Line2D([], [], color=COLOR_EXP, marker=EXP_MARKERS[i % len(EXP_MARKERS)],
                       mec="black", ls="-", label=exp_label(row))
                for i, (_, row) in enumerate(exp.iterrows())]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.92, 0.9),
               fontsize=9, frameon=False)

    r = best
    fig.suptitle(f"Rank 1 (tie: goal_achieved_day_sum = {tie_key:g}) vs Experiment\n"
                 f"taux = {r['taux_1']}, {r['taux_2']}, {r['taux_3']},"
                 f"  back_time = {r['back_time']}h", fontsize=13)
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()