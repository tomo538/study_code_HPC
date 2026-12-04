"""
save_data.py
最適化結果をデータセットとして保存するスクリプト。
既存の最適化コードから呼び出して使う。

【使い方】
既存の最適化ループの中で save_result() を呼び出すだけ。

    from save_data import save_result

    # 最適化が1回終わるたびに呼ぶ
    save_result(
        tau_c_list     = [23.8, 24.1, 24.3],   # 各人のτ_c（時間）
        delta_phi_list = [8.0, 6.0, 10.0],     # 各人の体内時計のズレ（時間）
        schedule       = schedule_array,        # 照度時系列 shape: (N_days, N_timesteps)
        cost_J         = cost_value,            # 最終コストJ
        time_start_h   = 7.0,                   # 照明制御の開始時刻（時）
        time_end_h     = 23.0,                  # 照明制御の終了時刻（時）
        dt             = 0.1,                   # 時間ステップ（時）
        save_dir       = "dataset"              # 保存先ディレクトリ
    )
"""

import numpy as np
import os
import json
from datetime import datetime


def save_result(
    tau_c_list: list,
    delta_phi_list: list,
    schedule: np.ndarray,
    cost_J: float,
    Each_J: list,
    optimization_windows: list,
    dt: float = 0.1,
    save_dir: str = "dataset",
):
    """
    1回の最適化結果を保存する。

    Parameters
    ----------
    tau_c_list     : 各人のτ_c リスト [h]。例: [23.8, 24.1, 24.3]
    delta_phi_list : 各人の体内時計のズレ リスト [h]。例: [8.0, 6.0, 10.0]
                     tau_c_list と同じ長さであること。
    schedule       : 照明照度の時系列。shape = (N_days, N_timesteps_per_day)
                     N_timesteps_per_day = (time_end_h - time_start_h) / dt
    cost_J         : 最終コスト値
    Each_J         : 個人の最終コスト値
    optimization_windows : 最適化ウィンドウのリスト [(start, end), ...]
    dt             : タイムステップ [h]
    save_dir       : 保存先ディレクトリ
    """
    os.makedirs(save_dir, exist_ok=True)

    # ---- 人数の整合性チェック ----
    if len(tau_c_list) != len(delta_phi_list):
        raise ValueError(
            f"tau_c_list の長さ ({len(tau_c_list)}) と "
            f"delta_phi_list の長さ ({len(delta_phi_list)}) が一致しません。"
        )

    # ---- スケジュールの形状チェック ----
    expected_steps = sum(
        round((end - start) / dt)
        for start, end in optimization_windows
    )
    schedule = np.array(schedule)

    if schedule.ndim == 1:
        schedule = schedule.reshape(1, -1)

    assert schedule.shape[1] == expected_steps, (
        f"schedule の列数 {schedule.shape[1]} が期待値 {expected_steps} と一致しません。"
        f" (optimization_windows={optimization_windows}, dt={dt})"
    )

    # ---- メタデータ ----
    meta = {
        "tau_c_list":    [float(v) for v in tau_c_list],
        "delta_phi_list": [float(v) for v in delta_phi_list],
        "n_persons":     len(tau_c_list),
        "cost_J":        float(np.asarray(cost_J).reshape(-1)[0]),
        "Each_J":        [float(v[-1]) for v in Each_J],# "Each_J":        [float(v[-1]) for v in Each_J],
        "n_days":        int(schedule.shape[0]),
        "n_timesteps":   int(schedule.shape[1]),
        "optimization_windows": optimization_windows,
        "dt":            dt,
        "timestamp":     datetime.now().isoformat(),
    }

    # ---- ファイル名：重複しないようタイムスタンプ付き ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = os.path.join(save_dir, f"result_{ts}")

    np.save(f"{base}_schedule.npy", schedule.astype(np.float32))
    with open(f"{base}_meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    """print(
        f"[saved] cost_J={cost_J:.4f}"
        f"  τ_c={tau_c_list}"
        f"  Δφ={delta_phi_list}h"
        f"  → {base}"
    )"""


def load_dataset(
    save_dir: str = "dataset",
    cost_threshold: float = None,
    n_persons: int = None,
):
    """
    保存済みの全結果を読み込み、学習用配列を返す。

    Parameters
    ----------
    save_dir        : データセットのディレクトリ
    cost_threshold  : この値以下のコストJのサンプルのみ使用（省略時は全サンプル）
    n_persons       : 使用する人数を明示指定（省略時はデータセット内の最頻値を自動選択）

    Returns
    -------
    X : np.ndarray, shape (N_samples, n_persons * 2)
        入力特徴量: [τ_c_1, ..., τ_c_n, Δφ_1, ..., Δφ_n]
    Y : np.ndarray, shape (N_samples, N_days * N_timesteps)
        出力: 照明スケジュール（全日分を1次元に展開）
    meta_list : list of dict
        各サンプルのメタデータ
    """
    meta_files = sorted([
        f for f in os.listdir(save_dir) if f.endswith("_meta.json")
    ])

    if len(meta_files) == 0:
        raise FileNotFoundError(f"{save_dir} にデータが見つかりません。")

    # ---- 全メタデータを一旦読み込み ----
    all_metas = []
    for mf in meta_files:
        with open(os.path.join(save_dir, mf)) as f:
            meta = json.load(f)
        meta["_filename"] = mf
        all_metas.append(meta)

    # ---- コスト閾値フィルタ ----
    if cost_threshold is not None:
        all_metas = [m for m in all_metas if m["cost_J"] <= cost_threshold]

    if len(all_metas) == 0:
        raise ValueError(f"cost_threshold={cost_threshold} を満たすサンプルがありません。")

    # ---- 人数の決定 ----
    persons_counts = [m["n_persons"] for m in all_metas]
    unique_persons = sorted(set(persons_counts))

    if len(unique_persons) > 1:
        if n_persons is None:
            n_persons = max(set(persons_counts), key=persons_counts.count)
            print(
                f"[info] データセットに {unique_persons} 人分のサンプルが混在しています。"
                f" n_persons={n_persons} のサンプルのみ使用します。"
                f"（明示指定する場合は load_dataset(..., n_persons=N) を使用）"
            )
        all_metas = [m for m in all_metas if m["n_persons"] == n_persons]
    else:
        n_persons = unique_persons[0]

    # ---- 各サンプルを読み込み ----
    X_list, Y_list, meta_list = [], [], []

    for meta in all_metas:
        mf = meta["_filename"]
        schedule_file = mf.replace("_meta.json", "_schedule.npy")
        schedule_path = os.path.join(save_dir, schedule_file)
        if not os.path.exists(schedule_path):
            print(f"[skip] スケジュールファイルが見つかりません: {schedule_file}")
            continue

        schedule = np.load(schedule_path).astype(np.float32)

        # 入力: [τ_c_1, ..., τ_c_n, Δφ_1, ..., Δφ_n]
        x = np.array(
            meta["tau_c_list"] + meta["delta_phi_list"],
            dtype=np.float32,
        )

        # 出力: 全日分を1次元に展開
        y = schedule.flatten().astype(np.float32)

        X_list.append(x)
        Y_list.append(y)
        meta_list.append(meta)

    if len(X_list) == 0:
        raise ValueError("有効なサンプルが1件もありません。")

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    print(
        f"[load] {len(X)} サンプル読み込み完了"
        f"  人数={n_persons}"
        f"  入力次元={X.shape[1]} (τ_c×{n_persons} + Δφ×{n_persons})"
        f"  出力次元={Y.shape[1]}"
    )
    return X, Y, meta_list


# ---- 動作確認用のダミーデータ生成 ----
if __name__ == "__main__":
    print("=== ダミーデータ生成テスト ===")

    rng = np.random.default_rng(42)

    TIME_START = 7.0
    TIME_END   = 23.0
    DT         = 0.1
    N_STEPS    = round((TIME_END - TIME_START) / DT)  # 160
    N_DAYS     = 7

    # --- 3人・Δφ個人差あり ---
    for i in range(10):
        tau_c_list     = list(rng.uniform(23.5, 25.0, size=3).round(2))
        delta_phi_list = list(rng.uniform(4.0, 12.0, size=3).round(1))
        schedule       = rng.uniform(0, 10000, size=(N_DAYS, N_STEPS)).astype(np.float32)
        cost_J         = float(rng.uniform(0.01, 1.0))

        save_result(
            tau_c_list     = tau_c_list,
            delta_phi_list = delta_phi_list,
            schedule       = schedule,
            cost_J         = cost_J,
            time_start_h   = TIME_START,
            time_end_h     = TIME_END,
            dt             = DT,
            save_dir       = "dataset_test",
        )

    # --- 人数が異なるサンプルも追加（混在テスト）---
    for i in range(5):
        n              = rng.integers(2, 6)
        tau_c_list     = list(rng.uniform(23.5, 25.0, size=n).round(2))
        delta_phi_list = list(rng.uniform(4.0, 12.0, size=n).round(1))
        schedule       = rng.uniform(0, 10000, size=(N_DAYS, N_STEPS)).astype(np.float32)
        cost_J         = float(rng.uniform(0.01, 1.0))
        save_result(
            tau_c_list=tau_c_list, delta_phi_list=delta_phi_list,
            schedule=schedule, cost_J=cost_J,
            time_start_h=TIME_START, time_end_h=TIME_END, dt=DT,
            save_dir="dataset_test",
        )

    print("\n--- 人数を自動選択して読み込み ---")
    X, Y, _ = load_dataset("dataset_test")
    print(f"X shape: {X.shape}")   # (10, 6)  ← τ_c×3 + Δφ×3
    print(f"Y shape: {Y.shape}")   # (10, 1120)

    print("\n--- 人数を明示指定（3人）して読み込み ---")
    X3, Y3, _ = load_dataset("dataset_test", n_persons=3)
    print(f"X shape: {X3.shape}")  # (10, 6)
    print(f"Y shape: {Y3.shape}")  # (10, 1120)
