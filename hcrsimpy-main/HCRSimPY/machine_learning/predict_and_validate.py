import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# HCRSimPYの機械学習モジュールから
# 実際のシミュレーション関数を読み込む
from bayes_opt_main import run_single_optimization


# ============================================================
# 設定
# ============================================================

DATASET_FILE = Path("datasets/ml_dataset.csv")

MODEL_DIR = Path(
    "datasets/ml_results"
)

OUTPUT_FILE = (
    MODEL_DIR
    / "prediction_validation.csv"
)

MODEL_NAMES = [
    "ExtraTrees",
    "RandomForest",
    "GradientBoosting",
]


# ============================================================
# データ読み込み
# ============================================================

def load_dataset():

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"データセットがありません: {DATASET_FILE}"
        )

    df = pd.read_csv(
        DATASET_FILE
    )

    print("=" * 70)
    print("MLデータセット読み込み")
    print("=" * 70)
    print(f"データ数: {len(df)}")

    return df


# ============================================================
# モデル読み込み
# ============================================================

def load_models():

    models = {}

    for model_name in MODEL_NAMES:

        model_path = (
            MODEL_DIR
            / f"{model_name}.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"モデルがありません: {model_path}\n"
                "先に train_regression.py を実行してください。"
            )

        models[model_name] = joblib.load(
            model_path
        )

        print(
            f"モデル読み込み: {model_path}"
        )

    return models


# ============================================================
# 入力データ作成
# ============================================================

FEATURE_COLUMNS = [
    "n_people",
    "taux_1",
    "taux_2",
    "taux_3",
    "back_time",
]


TARGET_COLUMNS = [
    "ts",
    "pre_optlux",
    "on_time",
    "off_time",
]


def make_input(row):

    return pd.DataFrame(
        [[
            row["n_people"],
            row["taux_1"],
            row["taux_2"],
            row["taux_3"],
            row["back_time"],
        ]],
        columns=FEATURE_COLUMNS
    )


# ============================================================
# 予測値の補正
# ============================================================

def sanitize_prediction(prediction):

    """
    MLが出した値を、HCRSimPYで使用可能な範囲に補正する。

    ts:
        1以上

    pre_optlux:
        150～1500 lux

    on_time:
        起床時刻～bedtime-6h程度

    off_time:
        最大24h
    """

    ts = max(
        1,
        int(round(prediction[0]))
    )

    pre_optlux = float(
        np.clip(
            prediction[1],
            150,
            1500
        )
    )

    on_time = float(
        prediction[2]
    )

    off_time = float(
        np.clip(
            prediction[3],
            0,
            24
        )
    )

    return {
        "ts": ts,
        "pre_optlux": pre_optlux,
        "on_time": on_time,
        "off_time": off_time,
    }


# ============================================================
# HCRSimPYによる検証
# ============================================================

def run_validation(
    taux,
    back_time,
    optimize_days,
    params,
):
    """
    MLが予測したパラメータを使って
    HCRSimPYを実際に1回実行する。
    """

    try:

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

            ts=params["ts"],

            optimize_days=optimize_days,

            pre_optlux=params["pre_optlux"],

            on_time=params["on_time"],

            off_time=params["off_time"],

            back_time=float(back_time),

            taux=taux,
        )

    except Exception as e:

        print(
            "[ERROR] HCRSimPY実行失敗"
        )

        print(
            f"taux={taux}"
        )

        print(
            f"back_time={back_time}"
        )

        print(
            f"params={params}"
        )

        print(e)

        return None

    goal_achieved_day = np.asarray(
        goal_achieved_day,
        dtype=float
    )

    Each_J = np.asarray(
        Each_J,
        dtype=float
    )

    final_J_value = float(
        np.asarray(final_J).reshape(-1)[0]
    )

    return {
        "goal_complete": bool(
            goal_complete
        ),

        "goal_achieved_day_sum":
            float(
                np.sum(goal_achieved_day)
            ),

        "goal_achieved_day_max":
            float(
                np.max(goal_achieved_day)
            ),

        "goal_achieved_day_range":
            float(
                np.max(goal_achieved_day)
                - np.min(goal_achieved_day)
            ),

        "final_J":
            final_J_value,

        "Each_J_sum":
            float(
                np.sum(Each_J[:, 0])
            ),

        "Each_J":
            json.dumps(
                Each_J[:, 0].tolist()
            ),

        "goal_achieved_day":
            json.dumps(
                goal_achieved_day.tolist()
            ),
    }


# ============================================================
# メイン処理
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. データ読み込み
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # 2. モデル読み込み
    # --------------------------------------------------------

    models = load_models()

    # --------------------------------------------------------
    # 3. 各モデルについて検証
    # --------------------------------------------------------

    results = []

    for model_name, model in models.items():

        print()
        print("=" * 70)
        print(
            f"MODEL: {model_name}"
        )
        print("=" * 70)

        for index, row in df.iterrows():

            print(
                f"\n[{index + 1}/{len(df)}]"
            )

            # ------------------------------------------------
            # 入力作成
            # ------------------------------------------------

            X = make_input(row)

            # ------------------------------------------------
            # ML予測
            # ------------------------------------------------

            prediction = model.predict(
                X
            )[0]

            params = sanitize_prediction(
                prediction
            )

            taux = [
                float(row["taux_1"])
            ]

            if int(row["n_people"]) >= 2:
                taux.append(
                    float(row["taux_2"])
                )

            if int(row["n_people"]) >= 3:
                taux.append(
                    float(row["taux_3"])
                )

            back_time = float(
                row["back_time"]
            )

            optimize_days = int(
                round(row["optimize_days"])
            )

            print(
                f"taux={taux}"
            )

            print(
                f"BACK_TIME={back_time}"
            )

            print(
                f"予測パラメータ={params}"
            )

            # ------------------------------------------------
            # HCRSimPY実行
            # ------------------------------------------------

            validation = run_validation(
                taux=taux,
                back_time=back_time,
                optimize_days=optimize_days,
                params=params,
            )

            if validation is None:
                continue

            # ------------------------------------------------
            # 実験条件 + ML予測 + 実測結果
            # ------------------------------------------------

            result = {

                "model":
                    model_name,

                "dataset_index":
                    index,

                "n_people":
                    int(row["n_people"]),

                "taux_1":
                    row["taux_1"],

                "taux_2":
                    row["taux_2"],

                "taux_3":
                    row["taux_3"],

                "back_time":
                    back_time,

                "optimize_days":
                    optimize_days,

                # ----------------------------
                # ML予測値
                # ----------------------------

                "pred_ts":
                    params["ts"],

                "pred_pre_optlux":
                    params["pre_optlux"],

                "pred_on_time":
                    params["on_time"],

                "pred_off_time":
                    params["off_time"],

                # ----------------------------
                # 実際のHCRSimPY結果
                # ----------------------------

                "goal_complete":
                    validation[
                        "goal_complete"
                    ],

                "goal_achieved_day_sum":
                    validation[
                        "goal_achieved_day_sum"
                    ],

                "goal_achieved_day_max":
                    validation[
                        "goal_achieved_day_max"
                    ],

                "goal_achieved_day_range":
                    validation[
                        "goal_achieved_day_range"
                    ],

                "final_J":
                    validation[
                        "final_J"
                    ],

                "Each_J_sum":
                    validation[
                        "Each_J_sum"
                    ],

                "Each_J":
                    validation[
                        "Each_J"
                    ],

                "goal_achieved_day":
                    validation[
                        "goal_achieved_day"
                    ],

                # ----------------------------
                # 元のBO結果
                # ----------------------------

                "original_ts":
                    row["ts"],

                "original_pre_optlux":
                    row["pre_optlux"],

                "original_on_time":
                    row["on_time"],

                "original_off_time":
                    row["off_time"],

                "original_target":
                    row["target"],

                "original_final_J":
                    row["final_J"],

                "original_goal_complete":
                    row["goal_complete"],
            }

            results.append(result)

    # --------------------------------------------------------
    # 4. 保存
    # --------------------------------------------------------

    if not results:

        print(
            "\n[ERROR] 検証結果がありません。"
        )

        return

    result_df = pd.DataFrame(
        results
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("=" * 70)
    print("検証完了")
    print("=" * 70)

    print(
        f"結果数: {len(result_df)}"
    )

    print(
        f"保存先: {OUTPUT_FILE}"
    )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":
    main()