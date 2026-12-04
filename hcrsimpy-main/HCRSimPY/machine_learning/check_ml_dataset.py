
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# CSVの場所
candidates = [
    Path("ml_dataset.csv"),
    Path("datasets/ml_dataset.csv"),
]

csv_path = next((p for p in candidates if p.exists()), None)

if csv_path is None:
    raise FileNotFoundError(
        "ml_dataset.csv が見つかりません。CSVの保存場所を確認してください。"
    )

df = pd.read_csv(csv_path)

# 予測対象の4つのパラメータ
targets = ["ts", "pre_optlux", "on_time", "off_time"]

print("=" * 60)
print("データセットの基本情報")
print("=" * 60)
print(f"ファイル: {csv_path}")
print(f"行数: {len(df)}")
print(f"列名: {df.columns.tolist()}")

print("\n" + "=" * 60)
print("目的変数の統計量")
print("=" * 60)

print(
    df[targets].describe().T[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    ].round(3)
)

print("\n" + "=" * 60)
print("欠損値の数")
print("=" * 60)
print(df[targets].isna().sum())

# 各目的変数の分布を可視化
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

for ax, target in zip(axes.flat, targets):
    ax.hist(df[target].dropna(), bins=20, edgecolor="black")
    ax.set_title(target)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_path = csv_path.parent / "target_distributions.png"
plt.savefig(output_path, dpi=200)
plt.show()

print(f"\nヒストグラムを保存しました: {output_path}")
