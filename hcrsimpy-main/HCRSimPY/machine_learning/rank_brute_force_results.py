from pathlib import Path
import pandas as pd
import ast
import json

# ==========================================
# 設定
# ==========================================

INPUT_FILE = Path(
    "datasets/brute_force/BACK_8h/3person/"
    "taux_23.800_24.100_24.300/results.csv"
)

OUTPUT_FILE = INPUT_FILE.parent / "results_ranked.csv"


# ==========================================
# goal_complete を True / False に変換
# ==========================================

def parse_bool(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return value == 1

    return str(value).strip().lower() in ("true", "1")


# ==========================================
# goal_achieved_day の合計を計算
# ==========================================

def parse_goal_days(value):
    """
    CSVに保存された配列を読み取る。
    例:
        "[3.2, 4.1, 3.8]" -> [3.2, 4.1, 3.8]
    """
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]

    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            parsed = json.loads(text)
        except (ValueError, json.JSONDecodeError):
            return []

    if isinstance(parsed, (list, tuple)):
        return [float(x) for x in parsed]

    return [float(parsed)]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"入力ファイルがありません: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    # 必要な列を確認
    required_columns = [
        "goal_complete",
        "goal_achieved_day_1",
        "goal_achieved_day_2",
        "goal_achieved_day_3",
        "final_J",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"必要な列がありません: {missing}\n"
            f"CSVの列名: {df.columns.tolist()}"
        )

    day_cols = [
        "goal_achieved_day_1",
        "goal_achieved_day_2",
        "goal_achieved_day_3",
    ]

    required_cols = ["goal_complete", "final_J", *day_cols]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(
            f"必要な列がありません: {missing}\n"
            f"CSVの列名: {list(df.columns)}"
        )

    # 全員の達成日が記録されている行を対象にする
    for col in day_cols + ["final_J"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        (df["goal_complete"].astype(str).str.lower() == "true")
        & df[day_cols].notna().all(axis=1)
    ].copy()

    # 3人の達成日の合計
    df["goal_achieved_day_sum"] = df[day_cols].sum(axis=1)

    # 達成日合計が小さい順、同じならfinal_Jが小さい順
    df = df.sort_values(
        ["goal_achieved_day_sum", "final_J"],
        ascending=[True, True],
    ).reset_index(drop=True)

    df.insert(0, "rank", range(1, len(df) + 1))

    # 保存
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"元の実験件数: {len(pd.read_csv(INPUT_FILE))}")
    print(f"goal_complete=True の件数: {len(df)}")
    print(f"順位付き結果を保存しました: {OUTPUT_FILE}")

    # 上位10件を表示
    display_columns = [
        "rank",
        "goal_achieved_day_sum",
        "final_J",
        "ts",
        "pre_optlux",
        "on_time",
        "off_time",
    ]
    display_columns = [
        col for col in display_columns if col in df.columns
    ]

    print("\n【上位10件】")
    print(df[display_columns].head(10).to_string(index=False))


if __name__ == "__main__":
    main()