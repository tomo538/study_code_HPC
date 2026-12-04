#!/usr/bin/env python3
"""
plot_schedule_difference.py

2つの実験スケジュールを比較し、差分をグラフとして保存します。

使い方例:
  python dataset/plot_schedule_difference.py \
    --file-a dataset/result_a_schedule.npy \
    --file-b dataset/result_b_schedule.npy \
    --output dataset/plots/schedule_difference.png

またはファイル指定がない場合は、bayes_opt_main の run_single_optimization() を
呼び出して 2 つのスケジュールを生成し、比較できます。
"""

import argparse
import json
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


def load_schedule_file(path: Path) -> np.ndarray:
    schedule = np.load(path)
    schedule = np.asarray(schedule, dtype=np.float32)
    if schedule.ndim != 1:
        schedule = schedule.reshape(-1)
    return schedule


def get_schedule_from_bayes(ts, optimize_days, pre_optlux, on_time, off_time, back_time):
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
    return np.asarray(schedule, dtype=np.float32)


def sanitize_value(value):
    text = str(value)
    text = text.replace("-", "m")
    text = text.replace(".", "p")
    text = text.replace(" ", "")
    return text


def build_param_diff_name(args):
    params = ["ts", "optimize_days", "pre_optlux", "on_time", "off_time", "back_time"]
    segments = []
    for param in params:
        a_val = getattr(args, f"{param}_a")
        b_val = getattr(args, f"{param}_b")
        if a_val != b_val:
            segments.append(f"{param}_{sanitize_value(a_val)}_vs_{sanitize_value(b_val)}")
    if not segments:
        return "same_params"
    return "__".join(segments)


def build_default_output_path(args):
    if args.file_a and args.file_b:
        name_a = Path(args.file_a).stem
        name_b = Path(args.file_b).stem
        filename = f"schedule_difference_{name_a}_vs_{name_b}.png"
    else:
        filename = f"schedule_difference_{build_param_diff_name(args)}.png"
    return PLOTS_DIR / filename


def get_schedule(args, prefix: str) -> np.ndarray:
    file_arg = getattr(args, f"file_{prefix}")
    if file_arg:
        return load_schedule_file(Path(file_arg))
    return get_schedule_from_bayes(
        ts=getattr(args, f"ts_{prefix}"),
        optimize_days=getattr(args, f"optimize_days_{prefix}"),
        pre_optlux=getattr(args, f"pre_optlux_{prefix}"),
        on_time=getattr(args, f"on_time_{prefix}"),
        off_time=getattr(args, f"off_time_{prefix}"),
        back_time=getattr(args, f"back_time_{prefix}"),
    )


def plot_schedule_difference(
    schedule_a: np.ndarray,
    schedule_b: np.ndarray,
    label_a: str,
    label_b: str,
    out_path: Path,
) -> None:
    if schedule_a.shape != schedule_b.shape:
        raise ValueError(f"スケジュール長が一致しません: {schedule_a.shape} vs {schedule_b.shape}")

    diff = schedule_a - schedule_b
    x = np.arange(schedule_a.shape[0])

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 10), sharex=True)
    axes[0].plot(x, schedule_a, label=label_a, color="tab:blue")
    axes[0].plot(x, schedule_b, label=label_b, color="tab:orange")
    axes[0].set_ylabel("lux")
    axes[0].set_title("Schedule comparison")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(x, diff, color="tab:red")
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_ylabel("difference")
    axes[1].set_title(f"Difference: {label_a} - {label_b}")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].plot(x, np.abs(diff), color="tab:green")
    axes[2].set_xlabel("index")
    axes[2].set_ylabel("absolute diff")
    axes[2].set_title("Absolute difference")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two experiment schedules and plot their difference.")
    parser.add_argument("--file-a", help="Path to first schedule .npy file")
    parser.add_argument("--file-b", help="Path to second schedule .npy file")
    parser.add_argument("--label-a", default="Experiment A", help="Label for first schedule")
    parser.add_argument("--label-b", default="Experiment B", help="Label for second schedule")
    parser.add_argument("--output", default=None, type=Path, help="Output image path. default uses differing params in filename")

    # BayesOpt params for A
    parser.add_argument("--ts-a", type=float, default=500.0)
    parser.add_argument("--optimize-days-a", type=int, default=7)
    parser.add_argument("--pre-optlux-a", type=float, default=594.0)
    parser.add_argument("--on-time-a", type=float, default=12.5)
    parser.add_argument("--off-time-a", type=float, default=24.0)
    parser.add_argument("--back-time-a", type=float, default=8.0)

    # BayesOpt params for B
    parser.add_argument("--ts-b", type=float, default=500.0)
    parser.add_argument("--optimize-days-b", type=int, default=7)
    parser.add_argument("--pre-optlux-b", type=float, default=595.0)
    parser.add_argument("--on-time-b", type=float, default=12.5)
    parser.add_argument("--off-time-b", type=float, default=24.0)
    parser.add_argument("--back-time-b", type=float, default=8.0)
    """
    parser.add_argument("--ts-b", type=float, default=500.0)
    parser.add_argument("--optimize-days-b", type=int, default=7)
    parser.add_argument("--pre-optlux-b", type=float, default=1000.0)
    parser.add_argument("--on-time-b", type=float, default=12.5)
    parser.add_argument("--off-time-b", type=float, default=24.0)
    parser.add_argument("--back-time-b", type=float, default=8.0)
    """

    args = parser.parse_args()

    schedule_a = get_schedule(args, "a")
    schedule_b = get_schedule(args, "b")
    output_path = args.output if args.output is not None else build_default_output_path(args)

    print(f"Schedule A shape={schedule_a.shape}")
    print(f"Schedule B shape={schedule_b.shape}")
    print(f"Saving difference plot to {output_path}")
    plot_schedule_difference(schedule_a, schedule_b, args.label_a, args.label_b, output_path)


if __name__ == "__main__":
    main()
