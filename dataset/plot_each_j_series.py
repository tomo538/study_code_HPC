#!/usr/bin/env python3
"""
run_single_optimization() の戻り値 Each_J を時系列順に並べた折れ線グラフを
作成して dataset/plots に保存します。

使い方例:
  python dataset/plot_each_j_series.py \
    --ts 500 --optimize-days 7 --pre-optlux 594 --on-time 12.5 --off-time 24.0 \
    --back-time 8.0 --output dataset/plots/each_j_series.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
BAYES_DIR = REPO_ROOT / "hcrsimpy-main" / "HCRSimPY" / "machine_learning"
PLOTS_DIR = SCRIPT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def setup_import_path() -> None:
    if str(BAYES_DIR) not in sys.path:
        sys.path.insert(0, str(BAYES_DIR))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def import_bayes_opt_main():
    setup_import_path()
    try:
        import bayes_opt_main
    except Exception as exc:
        raise ImportError(
            "bayes_opt_main をインポートできませんでした。"
            "workspace のルート直下に hcrsimpy-main/HCRSimPY/machine_learning が存在し、"
            "依存パッケージがインストールされていることを確認してください。"
        ) from exc
    return bayes_opt_main


def get_each_j_series(ts: float, optimize_days: int, pre_optlux: float, on_time: float, off_time: float, back_time: float):
    bayes = import_bayes_opt_main()
    result = bayes.run_single_optimization(
        ts=int(round(ts)),
        optimize_days=int(round(optimize_days)),
        pre_optlux=float(pre_optlux),
        on_time=float(on_time),
        off_time=float(off_time),
        back_time=float(back_time),
    )

    if len(result) < 9:
        raise RuntimeError("run_single_optimization の戻り値が予期された形式ではありません。")

    final_J, Each_J, goal_complete, schedule, worktime, Jth, goal_achieved_day, optimization_windows, J_history = result

    each_j = np.asarray(Each_J, dtype=np.float32)
    if each_j.ndim == 1:
        each_j = each_j.reshape(1, -1)
    each_j = np.flip(each_j, axis=-1)

    j_history = np.asarray(J_history, dtype=np.float32)
    j_history = np.flip(j_history, axis=-1)

    return each_j, j_history, {
        "final_J": float(final_J[0]) if hasattr(final_J, "__len__") else float(final_J),
        "goal_complete": bool(goal_complete),
        "worktime": float(worktime),
        "goal_achieved_day": np.asarray(goal_achieved_day, dtype=np.float32),
        "Jth": np.asarray(Jth, dtype=np.float32),
    }


def plot_each_j_series(each_j: np.ndarray, j_history: np.ndarray, jth: np.ndarray, out_path: Path) -> None:
    
    threshold = np.min(jth)
    arr = np.asarray(each_j, dtype=np.float32)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(14, 8),
        sharex=False,
    )

    # -----------------------------
    # Each_J
    # -----------------------------
    x = np.arange(arr.shape[1])

    # 24時間ごとに目盛り
    ticks = np.arange(0, arr.shape[1] + 1, 24)

    axes[0].set_xticks(ticks)
    axes[0].grid(True, which="major", axis="x", linestyle="--", linewidth=2.0)

    for i in range(arr.shape[0]):
        axes[0].plot(
            x,
            arr[i],
            linewidth=1.3,
            alpha=0.9,
            label=f"Model {i+1}",
        )

    axes[0].set_title("Each_J")
    axes[0].set_xlabel("Index")
    axes[0].set_ylabel("Each_J")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()
    axes[0].axhline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {threshold:.4f}",
    )
    axes[0].text(
        x[-1],
        threshold,
        f"Threshold = {threshold:.4f}",
        color="red",
        fontsize=10,
        va="bottom",
        ha="left",
    )

    # -----------------------------
    # Each_J history
    # -----------------------------
    jh = np.squeeze(j_history)

    cmap = plt.get_cmap("viridis")

    if jh.ndim == 2:

        # jh.shape = (最適化回数, 時間)
        for i in range(jh.shape[0]):
            axes[1].plot(
                jh[i],
                color=cmap(i / max(jh.shape[0] - 1, 1)),
                linewidth=1.5,
                alpha=0.8,
            )

    elif jh.ndim == 3:

        # jh.shape = (最適化回数, モデル数, 時間)
        for itr in range(jh.shape[0]):
            for model in range(jh.shape[1]):
                axes[1].plot(
                    jh[itr, model],
                    color=cmap(itr / max(jh.shape[0] - 1, 1)),
                    linewidth=1.2,
                    alpha=0.8,
                )
    
    axes[1].set_xticks(ticks)
    axes[1].grid(True, which="major", axis="x", linestyle="--", linewidth=2.0)

    axes[1].set_title("Each_J history")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Each_J")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].axhline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {threshold:.4f}",
    )
    axes[1].text(
        x[-1],
        threshold,
        f"Threshold = {threshold:.4f}",
        color="red",
        fontsize=10,
        va="bottom",
        ha="left",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def main() -> None:
    pre_optlux_use = [616]#, 585.0, 590.0, 591.0, 592.0, 593.0, 594.0, 595.0, 600.0, 605.0, 610.0]

    for pre_optlux in pre_optlux_use:
        parser = argparse.ArgumentParser(description="Run bayes_opt_main and plot the returned Each_J values in order.")
        parser.add_argument("--ts", type=float, default=500.0, help="Bayes ts parameter")#500
        parser.add_argument("--optimize-days", type=int, default=7, help="Bayes optimize_days")
        parser.add_argument("--pre-optlux", type=float, default=pre_optlux, help="Bayes pre_optlux")
        parser.add_argument("--on-time", type=float, default=12.5, help="Bayes on_time")#12.5
        parser.add_argument("--off-time", type=float, default=24.0, help="Bayes off_time")#24.0
        parser.add_argument("--back-time", type=float, default=8.0, help="Bayes back_time")
        parser.add_argument("--output", default=PLOTS_DIR / f"each_j_series_preopt_{pre_optlux}_1miss.svg", type=Path, help="Output plot path")
        args = parser.parse_args()

        each_j, j_history, meta = get_each_j_series(
            ts=args.ts,
            optimize_days=args.optimize_days,
            pre_optlux=args.pre_optlux,
            on_time=args.on_time,
            off_time=args.off_time,
            back_time=args.back_time,
        )

        print(f"Loaded Each_J from run_single_optimization(): shape={each_j.shape}, goal_complete={meta['goal_complete']}")
        print(f"Saving plot to {args.output}")
        plot_each_j_series(each_j, j_history, meta["Jth"], args.output)


if __name__ == "__main__":
    main()
