from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

from custom_regressors import RBFInterpolatorRegressor
from bayes_opt_main import run_single_optimization


"""
単一条件の予測とシミュレーション実行コード
各モデルの goal_achieved_day の合計を縦棒グラフで比較する
"""

# ============================================================
# 設定
# ============================================================

MODEL_DIR = Path("datasets/ml_results")

N_PEOPLE = 3

TAUX = [
    23.8,
    24.1,
    24.3,
]

BACK_TIME = 8.0
OPTIMIZE_DAYS = 8

MODEL_NAMES = [
    "ExtraTrees",
    "RandomForest",
    "GradientBoosting",
    "MLP",
    "KernelRidge",
    "SVR",
    "RBFInterpolator",
    "GaussianProcess",
]

FEATURE_COLUMNS = [
    "n_people",
    "taux_1",
    "taux_2",
    "taux_3",
    "back_time",
]


# ============================================================
# 入力条件の確認
# ============================================================

if len(TAUX) != N_PEOPLE:
    raise ValueError(
        f"N_PEOPLE={N_PEOPLE} ですが、TAUXが{len(TAUX)}個あります。"
    )

taux_features = TAUX + [0.0] * (3 - len(TAUX))

input_data = pd.DataFrame([{
    "n_people": N_PEOPLE,
    "taux_1": taux_features[0],
    "taux_2": taux_features[1],
    "taux_3": taux_features[2],
    "back_time": BACK_TIME,
}])


# ============================================================
# 入力条件表示
# ============================================================

print("=" * 70)
print("入力条件")
print("=" * 70)

print(f"n_people  : {N_PEOPLE}")
print(f"taux      : {TAUX}")
print(f"back_time : {BACK_TIME}")
print(f"days      : {OPTIMIZE_DAYS}")


# ============================================================
# 各モデルで予測 → シミュレーション
# ============================================================

results = []

for model_name in MODEL_NAMES:
    print("\n")
    print("=" * 70)
    print(f"MODEL: {model_name}")
    print("=" * 70)

    model_path = MODEL_DIR / f"{model_name}.joblib"

    if not model_path.exists():
        print(f"モデルが見つからないためスキップ: {model_path}")
        continue

    try:
        model = joblib.load(model_path)

        # ----------------------------------------------------
        # パラメータ予測
        # ----------------------------------------------------

        prediction = model.predict(input_data)[0]

        ts = max(1, round(prediction[0]))
        pre_optlux = min(1500.0, max(150.0, prediction[1]))
        on_time = float(prediction[2])
        off_time = 23.5 #min(24.0, max(0.0, float(prediction[3])))

        print("\n【予測パラメータ】")
        print(f"ts         = {ts}")
        print(f"pre_optlux = {pre_optlux:.2f}")
        print(f"on_time    = {on_time:.2f}")
        print(f"off_time   = {off_time:.2f}")

        # ----------------------------------------------------
        # 時刻の妥当性確認
        # ----------------------------------------------------

        if off_time <= on_time:
            print(
                f"スキップ: off_time ({off_time:.2f}) "
                f"<= on_time ({on_time:.2f})"
            )

            results.append({
                "model": model_name,
                "ts": ts,
                "pre_optlux": pre_optlux,
                "on_time": on_time,
                "off_time": off_time,
                "goal_complete": None,
                "goal_achieved_day_sum": None,
                "error": "off_time <= on_time",
            })
            continue

        # ----------------------------------------------------
        # シミュレーション
        # ----------------------------------------------------

        print("\nシミュレーション実行中...")

        (
            final_J,
            Each_J,
            goal_complete,
            schedule,
            worktime,
            Jth,
            goal_achieved_day,
            optimization_windows,
        ) = run_single_optimization(
            ts=ts,
            optimize_days=OPTIMIZE_DAYS,
            pre_optlux=pre_optlux,
            on_time=on_time,
            off_time=off_time,
            back_time=BACK_TIME,
            taux=TAUX,
        )

        print("\n【シミュレーション結果】")
        print(f"goal_complete     : {goal_complete}")
        print(f"goal_achieved_day : {goal_achieved_day}")
        print(f"final_J           : {final_J[0]}")

        # ----------------------------------------------------
        # 各人の達成日と合計値を計算
        # ----------------------------------------------------

        days = np.asarray(goal_achieved_day, dtype=float).reshape(-1)

        # NaN・無限大を含む場合は合計を計算しない
        if len(days) == N_PEOPLE and np.all(np.isfinite(days)):
            goal_achieved_day_sum = float(np.sum(days))
        else:
            goal_achieved_day_sum = None

        print(f"goal_achieved_day_sum : {goal_achieved_day_sum}")

        row = {
            "model": model_name,
            "ts": ts,
            "pre_optlux": pre_optlux,
            "on_time": on_time,
            "off_time": off_time,
            "goal_complete": goal_complete,
            "goal_achieved_day_sum": goal_achieved_day_sum,
            "final_J": float(final_J[0]),
            "error": "",
        }

        # 各人の達成日を個別の列に保存
        for i, day in enumerate(days, start=1):
            row[f"goal_achieved_day_{i}"] = float(day)

        # 各人の評価値を保存
        each_j = np.asarray(Each_J)

        if each_j.ndim == 2 and each_j.shape[1] > 0:
            for i, value in enumerate(each_j[:, 0], start=1):
                row[f"Each_J_{i}"] = float(value)

        results.append(row)

    except Exception as e:
        print(f"シミュレーション失敗: {e}")

        results.append({
            "model": model_name,
            "goal_complete": None,
            "goal_achieved_day_sum": None,
            "error": str(e),
        })


# ============================================================
# CSV保存
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)

csv_path = MODEL_DIR / "single_condition_comparison_fixed_off_time.csv"

results_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print(f"比較結果を保存しました: {csv_path}")
print("=" * 70)


# ============================================================
# goal_achieved_day の合計を縦棒グラフで表示・保存
# ============================================================

plot_df = results_df.dropna(
    subset=["goal_achieved_day_sum"]
).copy()

if not plot_df.empty:
    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        plot_df["model"],
        plot_df["goal_achieved_day_sum"],
    )

    # 棒の上に合計値を表示
    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    plt.title("Total goal_achieved_day by Model")
    plt.xlabel("Model")
    plt.ylabel("Total goal_achieved_day (days)")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    graph_path = MODEL_DIR / "goal_achieved_day_comparison_fixed_off_time.png"

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close()

    print(f"グラフを保存しました: {graph_path}")

else:
    print("グラフを生成できませんでした。有効なシミュレーション結果がありません。")

# ============================================================
# 予測パラメータと総当たり最良パラメータの比較グラフ
# ============================================================

PARAMETERS = {
    "ts": {
        "ylabel": "ts",
        "filename": "predicted_ts.png",
    },
    "pre_optlux": {
        "ylabel": "Illuminance (lux)",
        "filename": "predicted_pre_optlux.png",
    },
    "on_time": {
        "ylabel": "Time (hour)",
        "filename": "predicted_on_time.png",
    },
    "off_time": {
        "ylabel": "Time (hour)",
        "filename": "predicted_off_time.png",
    },
}

# 総当たり探索のCSVを読み込む
BRUTE_FORCE_DIR = Path(
    f"datasets/brute_force/BACK_{BACK_TIME:g}h/"
    f"{N_PEOPLE}person/"
    f"taux_{TAUX[0]:.3f}_{TAUX[1]:.3f}_{TAUX[2]:.3f}"
)

csv_files = list(BRUTE_FORCE_DIR.glob("*.csv"))

if not csv_files:
    print(f"総当たり探索のCSVが見つかりません: {BRUTE_FORCE_DIR}")
else:
    brute_df = pd.concat(
        [pd.read_csv(path) for path in csv_files],
        ignore_index=True,
    )

    # 対象条件に絞る
    brute_df = brute_df[
        (brute_df["back_time"] == BACK_TIME)
        & (brute_df["taux_1"] == TAUX[0])
        & (brute_df["taux_2"] == TAUX[1])
        & (brute_df["taux_3"] == TAUX[2])
    ].copy()

    # 全員が目標を達成した実験だけを対象にする
    if "goal_complete" in brute_df.columns:
        complete = brute_df["goal_complete"].astype(str).str.lower()
        brute_df = brute_df[complete.isin(["true", "1"])]

    # 各人の達成日を合計する
    day_cols = [
        f"goal_achieved_day_{i}"
        for i in range(1, N_PEOPLE + 1)
    ]

    for col in day_cols:
        brute_df[col] = pd.to_numeric(
            brute_df[col], errors="coerce"
        )

    brute_df["goal_achieved_day_sum"] = brute_df[day_cols].sum(
        axis=1, min_count=N_PEOPLE
    )

    brute_df = brute_df.dropna(
        subset=["goal_achieved_day_sum"]
    )

    if brute_df.empty:
        print("総当たり探索に有効な結果がありません。")
    else:
        # 達成日合計が最小の実験を最良とする

        # 全員が目標を達成した実験に絞る
        complete = brute_df["goal_complete"].astype(str).str.lower()
        brute_valid = brute_df[complete.isin(["true", "1"])].copy()

        # 各人の達成日合計を計算
        day_cols = [
            f"goal_achieved_day_{i}"
            for i in range(1, N_PEOPLE + 1)
        ]

        for col in day_cols:
            brute_valid[col] = pd.to_numeric(
                brute_valid[col], errors="coerce"
            )

        brute_valid["goal_achieved_day_sum"] = brute_valid[
            day_cols
        ].sum(axis=1, min_count=N_PEOPLE)

        brute_valid = brute_valid.dropna(
            subset=["goal_achieved_day_sum"]
        )

        if brute_valid.empty:
            print("全員が目標を達成した有効な実験がありません。")
        else:
            # 達成日合計が最小の実験を選ぶ
            best_idx = brute_valid["goal_achieved_day_sum"].idxmin()
            best_row = brute_valid.loc[best_idx]

            best_params = {
                "ts": best_row["ts"],
                "pre_optlux": best_row["pre_optlux"],
                "on_time": best_row["on_time"],
                "off_time": best_row["off_time"],
            }

            print("総当たり最良パラメータ:")
            print(best_params)


# ============================================================
# Brute forceとの順位比較
# ============================================================


BRUTE_FORCE_DIR = Path(
    f"datasets/brute_force/BACK_{BACK_TIME:g}h/"
    f"{N_PEOPLE}person/"
    f"taux_{TAUX[0]:.3f}_{TAUX[1]:.3f}_{TAUX[2]:.3f}"
)

# 全探索結果のCSVを取得
csv_files = list(BRUTE_FORCE_DIR.glob("*.csv"))

if not csv_files:
    print(f"Brute forceのCSVが見つかりません: {BRUTE_FORCE_DIR}")

else:
    brute_df = pd.concat(
        [pd.read_csv(path) for path in csv_files],
        ignore_index=True,
    )

    # 同一条件のデータに絞る
    brute_df = brute_df[
        (brute_df["back_time"] == BACK_TIME)
        & (brute_df["taux_1"] == TAUX[0])
        & (brute_df["taux_2"] == TAUX[1])
        & (brute_df["taux_3"] == TAUX[2])
    ].copy()

    day_cols = [
        f"goal_achieved_day_{i}"
        for i in range(1, N_PEOPLE + 1)
    ]

    # 日数を数値に変換
    for col in day_cols:
        brute_df[col] = pd.to_numeric(
            brute_df[col], errors="coerce"
        )

    # 全員の達成日がそろっている行だけを対象にする
    brute_df["goal_achieved_day_sum"] = brute_df[day_cols].sum(
        axis=1, min_count=N_PEOPLE
    )

    brute_valid = brute_df.dropna(
        subset=["goal_achieved_day_sum"]
    ).copy()

    # 全員の目標達成を条件にする
    if "goal_complete" in brute_valid.columns:
        complete = brute_valid["goal_complete"].astype(str).str.lower()
        brute_valid = brute_valid[complete.isin(["true", "1"])]

    if brute_valid.empty:
        print("順位比較に使えるBrute force結果がありません。")

    else:
        # 達成日は1時間刻みなので、浮動小数の誤差を避けるため時間単位の整数で比較する
        # 同じ合計日数を1つの順位にまとめる
        unique_hours = sorted(
            (brute_valid["goal_achieved_day_sum"] * 24).round().astype(int).unique()
        )

        # 機械学習モデルの結果を比較
        comparison = results_df.copy()
        comparison["rank"] = np.nan
        comparison["total_unique_ranks"] = len(unique_hours)

        for idx, row in comparison.iterrows():
            model_sum = row.get("goal_achieved_day_sum")

            if pd.isna(model_sum):
                continue

            if str(row.get("goal_complete", "")).lower() not in ["true", "1"]:
                continue

            model_hours = int(round(model_sum * 24))
            rank = sum(hours < model_hours for hours in unique_hours) + 1
            comparison.loc[idx, "rank"] = rank

        # CSV保存
        rank_path = MODEL_DIR / "single_condition_rank_comparison.csv"

        comparison.to_csv(
            rank_path,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n【Brute forceとの順位比較】")
        print(
            comparison[
                [
                    "model",
                    "goal_achieved_day_sum",
                    "rank",
                    "total_unique_ranks",
                ]
            ].to_string(index=False)
        )

        print(f"\n順位比較を保存しました: {rank_path}")