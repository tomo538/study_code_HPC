# 研究リポジトリのルール（Claude Code / Codex 共通）

概日リズムモデル（VDP / Forger99）で照明スケジュールを最適化し、
目標の位相に早く合わせる条件をベイズ最適化・総当たり（brute_force）・機械学習で調べる研究。

## どこに何があるか
- `hcrsimpy-main/` … 研究コード本体（元は HCRSimPY パッケージを改造したもの）
  - `HCRSimPY/models/` … モデル。`vdp_forger99_model{修論,先行,提案}.py` の3種類
  - `HCRSimPY/light_schedules/` … 照明スケジュールとコスト J。`LightSchedule{修論,先行,提案}.py`
  - **今使われているのは「修論」版**（`models/__init__.py` と `light_schedules/__init__.py` が修論版を import している）
  - `HCRSimPY/machine_learning/` … 実験スクリプト
    - `bayes_opt_main.py` … ベイズ最適化（探索5次元: ts, optimize_days, pre_optlux, on_time, off_time）
    - `run_back_time_grid.py` … ベイズ最適化をパラメータ1つずつ実行（環境変数 BACK_TIME, PARAM_SET）
    - `brute_force_compare.py`, `run_brute_force_*.py` … 格子点の総当たり
    - `train_regression.py`, `retrain_*.py`, `predict_*.py`, `rank_*.py` … 機械学習と比較
    - `check_*.py` … 個別の確認実験、`plot_*.py` … グラフ
  - `datasets/` … 実験の出力（BACK_*h, brute_force*, ml_results など）。詳しくは `datasets/README.md`
  - `tests/` … テスト（古い。下の「既知の問題」を参照）
  - `実験記録_off_time調査.txt` … 調査記録（仮説・方法・結果・考察の形式）
- `dataset/` … off_time などの結果 JSON とグラフ用スクリプト
- `修論実験/` `卒論結果/` `外れ値実験/` `確認用/` `実験結果後期先行*/` `修士条件/` … 過去の結果 SVG（git 管理外）
- `docs/` … サーバー情報（`servers.md`）、決めたこと（`decisions.md`）、セカンドプランの計画と最初の作業指示書（`second_plan.md`）
- `reports/` … 実験ごとのレポート（`reports/README.md` の形式で書く）
- `meetings/` … 会議の文字起こし・議事録・作業指示書
- `.claude/skills/` … Skill（transcribe → meeting-notes → work-order）

## 実行方法
- Python 環境: `~/Documents/.venv`（`source ~/Documents/.venv/bin/activate`）
- 実験スクリプトは `hcrsimpy-main/` で実行する（`datasets/` などの相対パスがここ基準）
  - 例: `cd hcrsimpy-main && BACK_TIME=8 PARAM_SET='on_time,off_time' python HCRSimPY/machine_learning/run_back_time_grid.py`
- 長い実験は tmux で動かす（例: `run_parallel.sh`）
- テスト: pytest は未インストール。`python -m unittest discover -s hcrsimpy-main/tests` は動くか未確認

## ルール
- **datasets/ dataset/ data/ と結果フォルダは読み取り専用**。上書き・削除・移動はしない。新しい結果は新しいフォルダに出す
- **削除・git push・git commit・長時間の実験の開始・サーバーの再起動は、必ず先に聞く**
- 推測でファイルパスや関数名を書かない。先にコードを読んで確かめる
- 実験をしたら `reports/` にレポートを書く。確かめていないことは「未確認」と書く
- 数値は丸めずにそのまま書く（J の比較は浮動小数の誤差に注意。合計日数は24倍して整数で比べる）
- GPU を使う前に `nvidia-smi` で空きを確認する。他の人のジョブは止めない
- パスワード・トークン・鍵をファイルやノートに書かない

## マシン
- このPC: 16コア、GPU は GTX 1060 6GB
- 研究室の GPU PC / Jetson: まだ未登録（`docs/servers.md`）

## 既知の問題
- `hcrsimpy-main/HCRSimPY/machine_learning/bayes_opt_main.py` 20行目に Windows の絶対パス（`sys.path.insert`）が残っている
- `tests/test_vdp_simple.py` は古い。モデルの初期値が今のコードと合っているか未確認
- `hcrsimpy-main/requirements.txt` は古く、bayes_opt・scikit-learn などが入っていない
- git のルートは `~/Documents`（hcrsimpy-main ではない）。remote は `tomo538/study_code_HPC`
