import json
import csv
from pathlib import Path


# ============================================================
# 設定
# ============================================================

DATASET_ROOT = Path("datasets")
OUTPUT_FILE = DATASET_ROOT / "ml_dataset.csv"


# ============================================================
# 使用する最適化パラメータ
# ============================================================

PARAMETERS = [
    "ts",
    "pre_optlux",
    "on_time",
    "off_time",
]


# ============================================================
# ログ読み込み
# ============================================================

def load_log_file(log_path):
    """
    bayes_opt_log.jsonを読み込む。

    1行につき1試行のJSONが入っている
    JSON Lines形式を想定。
    """

    records = []

    with open(log_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
                records.append(record)

            except json.JSONDecodeError as e:
                print(
                    f"[WARNING] JSON読み込み失敗: "
                    f"{log_path}:{line_number}"
                )
                print(e)

    return records


# ============================================================
# 試行の選別
# ============================================================

def select_best_trial(records):
    """
    1つの実験条件について、最も適切な試行を1つ選ぶ。

    優先順位
    ------------------------------------------------
    1. goal_complete == True
    2. sum(goal_achieved_day) が小さい
    3. target が大きい

    goal_complete=Trueが1件もない場合は、
    target最大の試行を選択する。
    """

    if not records:
        return None

    # --------------------------------------------------------
    # 成功試行だけ抽出
    # --------------------------------------------------------

    successful_records = [
        r for r in records
        if r.get("goal_complete", False)
    ]

    # --------------------------------------------------------
    # 成功試行が存在しない場合
    # --------------------------------------------------------

    if not successful_records:

        best = max(
            records,
            key=lambda r: r.get("target", float("-inf"))
        )

        return best

    # --------------------------------------------------------
    # 成功試行の中から選択
    # --------------------------------------------------------

    def selection_key(record):

        goal_days = record.get(
            "goal_achieved_day",
            []
        )

        if not goal_days:
            goal_sum = float("inf")
        else:
            goal_sum = sum(goal_days)

        target = record.get(
            "target",
            float("-inf")
        )

        return (
            goal_sum,
            -target
        )

    return min(
        successful_records,
        key=selection_key
    )


# ============================================================
# パラメータ種類の取得
# ============================================================

def get_parameter_type(log_path):
    """
    ログの親ディレクトリ名から、
    どのパラメータを変化させた実験なのか取得する。

    例:
        datasets/.../params_ts/bayes_opt_log.json
            → ts

        datasets/.../params_pre_optlux/bayes_opt_log.json
            → pre_optlux
    """

    parent_name = log_path.parent.name

    if not parent_name.startswith("params_"):
        return None

    parameter = parent_name[len("params_"):]

    if parameter not in PARAMETERS:
        return None

    return parameter


# ============================================================
# 条件情報の取得
# ============================================================

def get_condition_key(record):
    """
    「同じ実験条件」を識別するためのキーを作る。

    パラメータの種類(params_ts等)は含めない。
    """

    taux = record.get("taux", [])

    return (
        record.get("back_time"),
        tuple(taux),
    )


# ============================================================
# データセット作成
# ============================================================

def collect_dataset():

    # bayes_opt_log.jsonを全探索
    log_files = sorted(
        DATASET_ROOT.glob(
            "BACK_*h/*person/taux_*/params_*/bayes_opt_log.json"
        )
    )

    print(f"ログファイル数: {len(log_files)}")

    if not log_files:
        print("[ERROR] bayes_opt_log.jsonが見つかりません。")
        return []

    # ========================================================
    # まず各ログから「そのパラメータの最良値」を取得
    # ========================================================

    condition_data = {}

    for log_path in log_files:

        # ----------------------------------------------------
        # どのパラメータを変化させた実験か確認
        # ----------------------------------------------------

        parameter = get_parameter_type(log_path)

        if parameter is None:
            print(
                f"[WARNING] 対象外のparamsディレクトリ: "
                f"{log_path}"
            )
            continue

        # ----------------------------------------------------
        # ログ読み込み
        # ----------------------------------------------------

        records = load_log_file(log_path)

        if not records:
            print(
                f"[WARNING] 空のログ: {log_path}"
            )
            continue

        # ----------------------------------------------------
        # そのログ内で最良の試行を選択
        # ----------------------------------------------------

        best = select_best_trial(records)

        if best is None:
            continue

        # ----------------------------------------------------
        # 同じ実験条件を識別
        # ----------------------------------------------------

        condition_key = get_condition_key(best)

        # 条件がまだ存在しなければ作成
        if condition_key not in condition_data:

            condition_data[condition_key] = {
                "record": best,
                "parameters": {},
                "source_logs": {},
            }

        # ----------------------------------------------------
        # そのパラメータの最良値を保存
        # ----------------------------------------------------

        params = best.get("params", {})

        condition_data[condition_key]["parameters"][parameter] = \
            params.get(parameter)

        condition_data[condition_key]["source_logs"][parameter] = \
            str(log_path)

        print(
            f"[SELECT] "
            f"condition={condition_key} "
            f"parameter={parameter} "
            f"value={params.get(parameter)} "
            f"goal_complete={best.get('goal_complete')} "
            f"target={best.get('target')}"
        )

    # ========================================================
    # 4つのパラメータを1行に統合
    # ========================================================

    dataset = []

    for condition_key, data in condition_data.items():

        record = data["record"]
        params = data["parameters"]
        source_logs = data["source_logs"]

        # ----------------------------------------------------
        # 4パラメータが全て揃っているか確認
        # ----------------------------------------------------

        missing_parameters = [
            parameter
            for parameter in PARAMETERS
            if parameter not in params
            or params[parameter] is None
        ]

        if missing_parameters:

            print(
                f"[WARNING] "
                f"パラメータ不足: "
                f"condition={condition_key}, "
                f"missing={missing_parameters}"
            )

            continue

        taux = record.get("taux", [])
        taux_values = list(taux)

        # ----------------------------------------------------
        # 1条件 = 1行
        # ----------------------------------------------------

        row = {
            # 実験条件
            "back_time": record.get("back_time"),
            "n_people": len(taux_values),

            # ML入力
            "taux_1": (
                taux_values[0]
                if len(taux_values) >= 1
                else 0
            ),

            "taux_2": (
                taux_values[1]
                if len(taux_values) >= 2
                else 0
            ),

            "taux_3": (
                taux_values[2]
                if len(taux_values) >= 3
                else 0
            ),

            # ML出力
            "ts": params["ts"],
            "pre_optlux": params["pre_optlux"],
            "on_time": params["on_time"],
            "off_time": params["off_time"],

            # どのログから取得したか
            "source_ts": source_logs["ts"],
            "source_pre_optlux": source_logs["pre_optlux"],
            "source_on_time": source_logs["on_time"],
            "source_off_time": source_logs["off_time"],
        }

        dataset.append(row)

    return dataset


# ============================================================
# CSV保存
# ============================================================

def save_dataset(dataset):

    if not dataset:
        print("[ERROR] 保存するデータがありません。")
        return

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        # 条件
        "back_time",
        "n_people",
        "taux_1",
        "taux_2",
        "taux_3",

        # MLの教師データ
        "ts",
        "pre_optlux",
        "on_time",
        "off_time",

        # 元ログ
        "source_ts",
        "source_pre_optlux",
        "source_on_time",
        "source_off_time",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(dataset)

    print()
    print("=" * 60)
    print("データセット作成完了")
    print(f"保存先: {OUTPUT_FILE}")
    print(f"教師データ数: {len(dataset)}")
    print("=" * 60)


# ============================================================
# メイン
# ============================================================

def main():

    dataset = collect_dataset()

    save_dataset(dataset)


if __name__ == "__main__":
    main()