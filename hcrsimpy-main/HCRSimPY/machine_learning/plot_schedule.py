#!/usr/bin/env python3
"""
plot_schedule.py
保存済みのスケジュールファイル（*_schedule.npy と *_meta.json）を読み込み、
日ごとの照度ヒートマップと日ごとの平均強度をプロットして画像保存/表示します。

使い方例:
  python plot_schedule.py --file dataset/result_20230701_123456_000000_schedule.npy --meta dataset/result_20230701_123456_000000_meta.json
  python plot_schedule.py --dir dataset  # dataset 内の最新ファイルを自動選択

出力: 同じディレクトリに `schedule_plot.png` を保存（上書き可）
"""

import argparse
import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt


def load_latest_schedule_in_dir(directory):
    files = sorted(glob.glob(os.path.join(directory, "*_schedule.npy")))
    if not files:
        raise FileNotFoundError(f"no *_schedule.npy in {directory}")
    return files[-1]


def infer_meta_path(schedule_path):
    return schedule_path.replace("_schedule.npy", "_meta.json")


def plot_schedule(schedule, meta=None, out_path=None, show=True, mode="heatmap"):
    # schedule: (N_days, N_timesteps)
    n_days, n_steps = schedule.shape

    dt = None
    time_start_h = None
    if meta is not None:
        dt = float(meta.get("dt", dt))
        opt_windows = meta.get("optimization_windows")
        if opt_windows and len(opt_windows) > 0:
            time_start_h = float(opt_windows[0][0])

    # x 軸時間を作る
    if dt is None:
        # デフォルト: 0..n_steps-1 in arbitrary units
        x = np.arange(n_steps)
        xlabel = "timestep"
    else:
        x = np.arange(n_steps) * dt
        if time_start_h is not None:
            x = time_start_h + x
            xlabel = "time [h]"
        else:
            xlabel = "time [h since start]"

    fig = plt.figure(figsize=(10, 6))

    if mode == "heatmap":
        # ヒートマップ
        ax1 = fig.add_subplot(2, 1, 1)
        im = ax1.imshow(schedule, aspect="auto", origin="lower", extent=[x[0], x[-1], 0, n_days])
        ax1.set_ylabel("day index")
        ax1.set_title("Schedule heatmap (days x timesteps)")
        cbar = fig.colorbar(im, ax=ax1)
        cbar.set_label("lux")

        # 平均スケジュール
        ax2 = fig.add_subplot(2, 1, 2)
        mean_profile = schedule.mean(axis=0)
        ax2.plot(x, mean_profile, '-o', markersize=3)
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel("mean lux (across days)")
        ax2.set_title("Average daily profile")

    elif mode == "scatter":
        # 散布図: 全日分の時刻-照度点を重ねて表示、色でdayを表現
        ax = fig.add_subplot(1, 1, 1)
        n_steps = schedule.shape[1]
        X = np.tile(x, n_days)
        Y = schedule.flatten()
        day_idx = np.repeat(np.arange(n_days), n_steps)
        sc = ax.scatter(X, Y, c=day_idx, cmap="viridis", s=8, alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("lux")
        ax.set_title("Schedule scatter (time vs lux, colored by day)")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("day index")

    else:
        raise ValueError(f"unknown plot mode: {mode}")

    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", help="path to *_schedule.npy file")
    p.add_argument("--meta", help="path to corresponding *_meta.json (optional)")
    p.add_argument("--dir", help="directory to search for latest *_schedule.npy (optional)")
    p.add_argument("--out", help="output image path (png). default: schedule_plot.png in same dir", default=None)
    p.add_argument("--no-show", help="do not display GUI window", action="store_true")
    p.add_argument("--mode", help="plot mode: heatmap or scatter", choices=["heatmap", "scatter"], default="heatmap")
    args = p.parse_args()

    if args.dir and not args.file:
        schedule_path = load_latest_schedule_in_dir(args.dir)
    elif args.file:
        schedule_path = args.file
    else:
        print("ERROR: --file or --dir must be specified")
        return

    if not os.path.exists(schedule_path):
        print(f"ERROR: schedule file not found: {schedule_path}")
        return

    meta_path = args.meta if args.meta else infer_meta_path(schedule_path)
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
    else:
        meta = None

    schedule = np.load(schedule_path)
    # ensure 2D
    if schedule.ndim == 1:
        schedule = schedule.reshape(1, -1)

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(os.path.dirname(schedule_path), "schedule_plot.png")

    plot_schedule(schedule, meta=meta, out_path=out_path, show=(not args.no_show), mode=args.mode)
    print(f"Saved plot to: {out_path}")


if __name__ == "__main__":
    main()
