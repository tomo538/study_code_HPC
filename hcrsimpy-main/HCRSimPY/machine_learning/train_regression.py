import pandas as pd
import numpy as np
import joblib
from custom_regressors import RBFInterpolatorRegressor

from pathlib import Path
from scipy.interpolate import RBFInterpolator

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor


# ============================================================
# 設定
# ============================================================

DATASET_FILE = Path("datasets/ml_dataset.csv")
OUTPUT_DIR = Path("datasets/ml_results")

RANDOM_STATE = 42
N_SPLITS = 5

# ============================================================
# データ読み込み
# ============================================================

def load_dataset():

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"データセットが見つかりません: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

    print(f"データ数: {len(df)}")
    print(f"列数: {len(df.columns)}")

    return df


# ============================================================
# 入力・出力の作成
# ============================================================

def prepare_data(df):

    feature_columns = [
        "n_people",
        "taux_1",
        "taux_2",
        "taux_3",
        "back_time",
    ]

    target_columns = [
        "ts",
        "pre_optlux",
        "on_time",
        "off_time",
    ]

    X = df[feature_columns].copy()
    y = df[target_columns].copy()

    # 欠損値があれば、学習前にエラーにする
    if X.isna().any().any() or y.isna().any().any():
        raise ValueError(
            "入力特徴量または予測対象に欠損値があります。"
        )

    return X, y, feature_columns, target_columns


# ============================================================
# Group作成
# ============================================================

def make_groups(df):

    group_columns = [
        "n_people",
        "taux_1",
        "taux_2",
        "taux_3",
        "back_time",
    ]

    return df[group_columns].astype(str).agg("_".join, axis=1)


# ============================================================
# スケーリングを行うモデル
# ============================================================

def scaled_model(regressor):

    # 入力特徴量を標準化し、
    # 出力も標準化して学習後、予測値を元の尺度に戻す
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            regressor,
        ),
        transformer=StandardScaler(),
    )


# ============================================================
# モデル作成
# ============================================================

def create_models():

    models = {

        # 既存モデル1
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        # 既存モデル2
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        # 既存モデル3
        "GradientBoosting": MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            )
        ),

        # 追加モデル1：ニューラルネットワーク
        "MLP": scaled_model(
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=2000,
                early_stopping=True,
                random_state=RANDOM_STATE,
            )
        ),

        # 追加モデル2：カーネルリッジ回帰
        "KernelRidge": scaled_model(
            KernelRidge(
                alpha=1.0,
                kernel="rbf",
                gamma=0.1,
            )
        ),

        # 追加モデル3：サポートベクター回帰
        "SVR": scaled_model(
            MultiOutputRegressor(
                SVR(
                    kernel="rbf",
                    C=10.0,
                    epsilon=0.1,
                    gamma="scale",
                )
            )
        ),

        # 追加モデル4：RBF補間
        "RBFInterpolator": scaled_model(
            RBFInterpolatorRegressor(
                kernel="thin_plate_spline",
                smoothing=1.0,
            )
        ),

        # 追加モデル5：ガウス過程回帰
        "GaussianProcess": scaled_model(
            MultiOutputRegressor(
                GaussianProcessRegressor(
                    kernel=(
                        ConstantKernel(1.0, (1e-3, 1e3))
                        * RBF(length_scale=1.0,length_scale_bounds=(1e-3, 1e3),)
                    ),
                    alpha=1e-4,
                    normalize_y=True,
                    n_restarts_optimizer=3,
                    random_state=RANDOM_STATE,
                )
            )
        ),
    }

    return models


# ============================================================
# モデル評価
# ============================================================


def evaluate_models(X, y, groups):
    models = create_models()

    unique_groups = groups.nunique()
    n_splits = min(N_SPLITS, unique_groups)

    if n_splits < 2:
        raise ValueError("GroupKFoldに必要なグループ数が足りません。")

    cv = GroupKFold(n_splits=n_splits)
    target_names = ["ts", "pre_optlux", "on_time", "off_time"]
    results = []

    print("\n" + "=" * 60)
    print("機械学習モデル評価")
    print("=" * 60)

    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")

        for train_idx, test_idx in cv.split(X, y, groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            for j, target_name in enumerate(target_names):
                results.append({
                    "model": model_name,
                    "target": target_name,
                    "MAE": mean_absolute_error(
                        y_test.iloc[:, j], pred[:, j]
                    ),
                    "RMSE": np.sqrt(mean_squared_error(
                        y_test.iloc[:, j], pred[:, j]
                    )),
                    "R2": r2_score(
                        y_test.iloc[:, j], pred[:, j]
                    ),
                })

    df = pd.DataFrame(results)

    summary = df.groupby(["model", "target"]).agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
    ).reset_index()

    print(summary.to_string(index=False))
    return summary


# ============================================================
# 全データで学習・保存
# ============================================================

def train_final_models(X, y):

    models = create_models()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trained_models = {}

    print("\n" + "=" * 60)
    print("全データで最終モデルを学習")
    print("=" * 60)

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        model.fit(X, y)

        model_path = OUTPUT_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)

        trained_models[model_name] = model

        print(f"保存: {model_path}")

    return trained_models


# ============================================================
# 予測例
# ============================================================

def show_example_prediction(models, X, y):

    sample = X.iloc[[0]]

    print("\n" + "=" * 60)
    print("予測例")
    print("=" * 60)

    print("入力:")
    print(sample.to_string(index=False))

    print("\n実際のパラメータ:")
    print(y.iloc[0].to_string())

    for model_name, model in models.items():

        prediction = model.predict(sample)[0]

        print(f"\n{model_name}:")

        for name, value in zip(y.columns, prediction):
            print(f"  {name:12s}: {value:.4f}")


# ============================================================
# メイン
# ============================================================

def main():

    df = load_dataset()

    X, y, feature_columns, target_columns = prepare_data(df)

    groups = make_groups(df)

    print("\n入力特徴量:", feature_columns)
    print("予測対象:", target_columns)
    print("実験条件のグループ数:", groups.nunique())

    # 1. GroupKFoldでモデル比較
    evaluation = evaluate_models(X, y, groups)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    evaluation_path = OUTPUT_DIR / "model_evaluation.csv"
    evaluation.to_csv(evaluation_path, index=False)

    print(f"\n評価結果保存: {evaluation_path}")

    # 2. 全データで最終モデルを学習
    trained_models = train_final_models(X, y)

    # 3. 予測例を表示
    show_example_prediction(trained_models, X, y)


if __name__ == "__main__":
    main()