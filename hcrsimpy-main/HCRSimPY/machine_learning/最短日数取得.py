import glob
import json
import os
import re
import csv


# ============================================================
# 設定
# ============================================================

PROJECT_ROOT = "/home/ubuntu/Documents/hcrsimpy-main"

JSON_GLOB = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "BACK_*h",
    "*person",
    "taux_*",
    "params_*",
    "bayes_opt_log.json",
)

OUTPUT_CSV = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "ml_dataset.csv"
)


# ============================================================
# パスから条件を取得
# ============================================================

def parse_condition(json_path):

    normalized = json_path.replace("\\", "/")

    # BACK_6h
    back_match = re.search(
        r"BACK_([0-9.]+)h",
        normalized
    )

    if not back_match:
        return None

    back_time = float(
        back_match.group(1)
    )

    # taux_24.025_24.250_24.700
    taux_match = re.search(
        r"/taux_([^/]+)/",
        normalized
    )

    if not taux_match:
        return None

    try:
        taux = [
            float(x)
            for x in taux_match.group(1).split("_")
        ]
    except ValueError:
        return None

    return back_time, tuple(taux)


# ============================================================
# JSON 1ファイルから最良試行を取得
# ============================================================

def get_best_trial(json_path):

    best_trial = None
    best_day = None
    best_goal_days = None

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            # ------------------------------------------------
            # 全員が目標達成した試行だけ対象
            # ------------------------------------------------

            if data.get("goal_complete") is not True:
                continue

            goal_days = data.get(
                "goal_achieved_day"
            )

            if not isinstance(
                goal_days,
                list
            ):
                continue

            if not goal_days:
                continue

            try:
                goal_days = [
                    float(x)
                    for x in goal_days
                ]
            except (
                TypeError,
                ValueError
            ):
                continue

            # ------------------------------------------------
            # 全員が達成するまでにかかった日数
            # → 最も遅い人の日数
            # ------------------------------------------------

            completion_day = max(
                goal_days
            )

            # ------------------------------------------------
            # 最短の試行を保存
            #
            # 比較には max(goal_days) を使うが、
            # 保存するのは各人の goal_days
            # ------------------------------------------------

            if (
                best_day is None
                or completion_day < best_day
            ):
                best_day = completion_day
                best_goal_days = goal_days
                best_trial = data

    if best_trial is None:
        return None

    return {
        "goal_achieved_day": best_goal_days,
        "trial": best_trial,
    }


# ============================================================
# メイン処理
# ============================================================

def main():

    json_files = glob.glob(
        JSON_GLOB
    )

    if not json_files:
        print(
            "JSONファイルが見つかりません。"
        )
        return

    print(
        f"対象JSON数: {len(json_files)}"
    )

    # --------------------------------------------------------
    # ① 各JSONについて最良試行を取得
    # --------------------------------------------------------

    json_best = {}

    for json_path in json_files:

        condition = parse_condition(
            json_path
        )

        if condition is None:
            print(
                f"条件を取得できないためスキップ: "
                f"{json_path}"
            )
            continue

        back_time, taux = condition

        result = get_best_trial(
            json_path
        )

        if result is None:
            continue

        # ----------------------------------------------------
        # パラメータ名を取得
        # ----------------------------------------------------

        param_match = re.search(
            r"/params_([^/]+)/",
            json_path.replace(
                "\\",
                "/"
            )
        )

        if param_match:
            param_name = (
                param_match.group(1)
            )
        else:
            param_name = "unknown"

        # ----------------------------------------------------
        # 同じBACK_TIME × tauxの中に
        # パラメータごとの結果を保存
        # ----------------------------------------------------

        key = (
            back_time,
            taux
        )

        json_best.setdefault(
            key,
            {}
        )[param_name] = {
            "goal_achieved_day":
                result[
                    "goal_achieved_day"
                ],

            "trial":
                result["trial"],

            "json_path":
                json_path,
        }

    # --------------------------------------------------------
    # ② 同じ BACK_TIME × taux の
    #    4パラメータを比較
    #
    #    → 最も改善日数が短いパラメータを選択
    # --------------------------------------------------------

    back_taux_best = {}

    for key, param_results in json_best.items():

        back_time, taux = key

        best_param = None
        best_result = None
        best_completion_day = None

        for param_name, result in param_results.items():

            goal_days = result[
                "goal_achieved_day"
            ]

            # 全員の中で最も遅い人の日数
            completion_day = max(
                goal_days
            )

            if (
                best_completion_day is None
                or completion_day
                < best_completion_day
            ):
                best_param = param_name
                best_result = result
                best_completion_day = (
                    completion_day
                )

        if best_result is None:
            continue

        # ----------------------------------------------------
        # BACK_TIME同士は比較しない
        #
        # BACK_2h → 1行
        # BACK_4h → 1行
        # BACK_6h → 1行
        # ...
        # ----------------------------------------------------

        back_taux_best[key] = {
            "back_time": back_time,
            "taux": taux,

            "param_name":
                best_param,

            # 各対象者の達成日数
            "goal_achieved_day":
                best_result[
                    "goal_achieved_day"
                ],

            "trial":
                best_result["trial"],

            "json_path":
                best_result["json_path"],
        }

    # --------------------------------------------------------
    # ③ CSV出力
    #
    #    BACK_TIME × 人数 × taux
    #    ごとに1行
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_CSV
        ),
        exist_ok=True
    )

    fieldnames = [
        "n_people",
        "taux_1",
        "taux_2",
        "taux_3",
        "back_time",
        "goal_achieved_day_1",
        "goal_achieved_day_2",
        "goal_achieved_day_3",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # ----------------------------------------------------
        # BACK_TIME → 人数 → taux の順で並べる
        # ----------------------------------------------------

        for result in sorted(
            back_taux_best.values(),
            key=lambda x: (
                x["back_time"],
                len(x["taux"]),
                x["taux"],
            )
        ):

            # ------------------------------------------------
            # JSONパスから人数を取得
            # ------------------------------------------------

            path = result[
                "json_path"
            ].replace(
                "\\",
                "/"
            )

            people_match = re.search(
                r"/([0-9]+)person/",
                path
            )

            if not people_match:
                continue

            n_people = int(
                people_match.group(1)
            )

            taux = result[
                "taux"
            ]

            goal_days = result[
                "goal_achieved_day"
            ]

            writer.writerow({

                "n_people":
                    n_people,

                "taux_1":
                    taux[0]
                    if len(taux) > 0
                    else "",

                "taux_2":
                    taux[1]
                    if len(taux) > 1
                    else "",

                "taux_3":
                    taux[2]
                    if len(taux) > 2
                    else "",

                "back_time":
                    result[
                        "back_time"
                    ],

                "goal_achieved_day_1":
                    goal_days[0]
                    if len(goal_days) > 0
                    else "",

                "goal_achieved_day_2":
                    goal_days[1]
                    if len(goal_days) > 1
                    else "",

                "goal_achieved_day_3":
                    goal_days[2]
                    if len(goal_days) > 2
                    else "",
            })

    print()
    print(
        f"出力: {OUTPUT_CSV}"
    )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":
    main()