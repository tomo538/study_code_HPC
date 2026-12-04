# datasets/（実験の出力・読み取り専用）

上書き・削除しない。新しい実験は新しいフォルダに出す。

| フォルダ / ファイル | 作ったスクリプト | 中身 |
|---|---|---|
| `BACK_{2,4,6,8,10,12}h/{1,2,3}person/.../bayes_opt_log.json` | `run_back_time_grid.py`（bayes_opt_main を1パラメータずつ） | ベイズ最適化のログ。target = -10 × ΣJ（大きいほど良い） |
| `brute_force/BACK_{8,12}h/` | `brute_force_compare.py` | 格子点の総当たり（results.csv） |
| `brute_force_highprec*/` | `run_brute_force_highprec.py`, `run_brute_force_reduced.py` | 高精度の総当たり。`code_snapshot/` に実行時のコードあり |
| `ml_dataset.csv` | `select_ml_dataset.py`（未確認） | 機械学習の教師データ |
| `ml_results/` | `train_regression.py` | 学習済みモデル（*.joblib）と比較グラフ |
| `off_time_search_MLP/`, `off_time_check/` | `run_off_time_search_mlp.py`, `check_off_time_*.py`（未確認） | off_time の調査 |
| `J_slight_tremor_check/` | `check_j_slight_tremor.py`（未確認） | J の小さな揺れの確認 |

「未確認」は、ファイル名から推測した対応。確かめたら書き直す。
詳しい経緯は `../実験記録_off_time調査.txt`。
