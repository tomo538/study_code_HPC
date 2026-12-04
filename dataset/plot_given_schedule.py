#!/usr/bin/env python3
"""
plot_given_schedule.py

bayes_opt_main.run_single_optimization() を実行して得られた schedule を
DATA に入れ、散布図を生成して dataset/plots に保存します。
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
            "bayes_opt_main をインポートできませんでした。" \
            "workspace のルート直下に hcrsimpy-main/HCRSimPY/machine_learning が存在し、" \
            "依存パッケージがインストールされていることを確認してください。"
        ) from exc
    return bayes_opt_main


def get_schedule_from_bayes(ts: float, optimize_days: int, pre_optlux: float, on_time: float, off_time: float, back_time: float):
    bayes = import_bayes_opt_main()
    result = bayes.run_single_optimization(
        ts=int(round(ts)),
        optimize_days=int(round(optimize_days)),
        pre_optlux=float(pre_optlux),
        on_time=float(on_time),
        off_time=float(off_time),
        back_time=float(back_time),
    )

    if len(result) < 8:
        raise RuntimeError("run_single_optimization の戻り値が予期された形式ではありません。")

    final_J, Each_J, goal_complete, schedule, worktime, Jth, goal_achieved_day, optimization_windows = result
    schedule = np.asarray(schedule, dtype=np.float32)
    return schedule, {
        "final_J": float(final_J[0]) if hasattr(final_J, "__len__") else float(final_J),
        "goal_complete": bool(goal_complete),
        "worktime": float(worktime),
        "optimization_windows": optimization_windows,
    }


def plot_schedule(schedule: np.ndarray, out_path: Path) -> None:
    x = np.arange(schedule.shape[0])
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.scatter(x, schedule, c="tab:blue", s=20, alpha=0.8)
    ax.plot(x, schedule, color="tab:blue", alpha=0.25, linewidth=0.8)
    ax.set_xlabel("Index")
    ax.set_ylabel("Lux")
    ax.set_title("BayesOpt generated schedule")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run bayes_opt_main and plot the generated schedule.")
    parser.add_argument("--ts", type=float, default=500.0, help="Bayes ts parameter")
    parser.add_argument("--optimize-days", type=int, default=7, help="Bayes optimize_days")
    parser.add_argument("--pre-optlux", type=float, default=1000.0, help="Bayes pre_optlux")
    parser.add_argument("--on-time", type=float, default=12.5, help="Bayes on_time")
    parser.add_argument("--off-time", type=float, default=19.3, help="Bayes off_time")
    parser.add_argument("--back-time", type=float, default=8.0, help="Bayes back_time")
    parser.add_argument("--output", default=PLOTS_DIR / "bayes_schedule_scatter19.3.png", type=Path, help="Output plot path")
    args = parser.parse_args()

    schedule, meta = get_schedule_from_bayes(
        ts=args.ts,
        optimize_days=args.optimize_days,
        pre_optlux=args.pre_optlux,
        on_time=args.on_time,
        off_time=args.off_time,
        back_time=args.back_time,
    )

    print(f"Loaded schedule from run_single_optimization(): shape={schedule.shape}, goal_complete={meta['goal_complete']}")
    print(f"Saving plot to {args.output}")
    plot_schedule(schedule, args.output)


if __name__ == "__main__":
    main()
