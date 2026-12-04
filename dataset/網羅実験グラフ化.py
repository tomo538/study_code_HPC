#!/usr/bin/env python3

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("dataset")
OUT_DIR = DATA_DIR / "plots"
OUT_DIR.mkdir(exist_ok=True)


FILES = [
    "ts_25loops_results.json",
    "optimize_days_25loops_results.json",
    "pre_optlux_25loops_results.json",
    "on_time_25loops_results.json",
    "off_time_25loops_results.json",
]


for filename in FILES:

    path = DATA_DIR / filename

    if not path.exists():
        print(f"Skip : {filename}")
        continue

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    parameter = data[0]["parameter"]

    x = np.array([d["value"] for d in data])

    score = np.array([d["score"] for d in data])

    each_j = np.array([d["Each_J0"] for d in data])

    goal = np.array([
        d["goal_achieved_days"][0]
        if len(d["goal_achieved_days"]) else np.nan
        for d in data
    ])

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # score
    axes[0].scatter(x, score, s=20)
    axes[0].plot(x, score)
    axes[0].set_ylabel("Score")
    axes[0].grid(True)

    # Each_J0
    axes[1].scatter(x, each_j, s=20)
    axes[1].plot(x, each_j)
    axes[1].set_ylabel("Each_J0")
    axes[1].grid(True)

    # Goal day
    axes[2].scatter(x, goal, s=20)
    axes[2].plot(x, goal)
    axes[2].set_ylabel("Goal achieved day")
    axes[2].set_xlabel(parameter)
    axes[2].grid(True)

    fig.suptitle(parameter)
    fig.tight_layout()

    save_path = OUT_DIR / f"{parameter}.png"
    fig.savefig(save_path, dpi=200)
    plt.close(fig)

    print(f"Saved -> {save_path}")