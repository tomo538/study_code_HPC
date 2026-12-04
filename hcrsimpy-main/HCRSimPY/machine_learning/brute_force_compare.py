#!/usr/bin/env python3

import os
import csv
import time
import traceback
import glob
from itertools import product
from multiprocessing import Pool

import bayes_opt_main as bom

"""
パラメータ値組み合わせの実験の実行コード
"""


# ============================================================
# 実験条件
# ============================================================

BACK_TIME = 12

TAUX = [24.1, 24.4, 24.7]

# 約8000条件
TS_VALUES = [
    50, 100, 150, 200,
    250, 300, 400, 500
]

PRE_OPT_LUX_VALUES = [
    150, 300, 450, 600, 750,
    900, 1050, 1200, 1350, 1500
]

ON_TIME_VALUES = [
    7.0, 8.0, 9.0, 10.0,
    11.0, 12.0, 13.0, 14.0
]

OFF_TIME_VALUES = [
    17.0, 18.0, 19.0, 20.0,
    21.0, 22.0, 23.0, 24.0
]

N_CPU = 15

SAVE_ROOT = os.path.join(
    "datasets",
    "brute_force",
    f"BACK_{BACK_TIME}h",
    f"{len(TAUX)}person",
    f"taux_{TAUX[0]:.3f}_{TAUX[1]:.3f}_{TAUX[2]:.3f}"
)

# 新しく作る統合CSV
SAVE_FILE = os.path.join(
    SAVE_ROOT,
    "results.csv"
)


# ============================================================
# CSV
# ============================================================

CSV_HEADER = [
    "index",

    "back_time",

    "taux_1",
    "taux_2",
    "taux_3",

    "ts",
    "pre_optlux",
    "on_time",
    "off_time",

    "optimize_days",

    "goal_complete",

    "goal_achieved_day_1",
    "goal_achieved_day_2",
    "goal_achieved_day_3",

    "target",
    "final_J",

    "Each_J_1",
    "Each_J_2",
    "Each_J_3",

    "error",
]


# ============================================================
# 条件生成
# ============================================================

def make_conditions():

    conditions = []

    index = 0

    for ts, pre_optlux, on_time, off_time in product(
        TS_VALUES,
        PRE_OPT_LUX_VALUES,
        ON_TIME_VALUES,
        OFF_TIME_VALUES,
    ):

        # 照明ON時刻よりOFF時刻が前になる条件は除外
        if off_time <= on_time:
            continue

        conditions.append(
            (
                index,
                ts,
                pre_optlux,
                on_time,
                off_time,
            )
        )

        index += 1

    return conditions


# ============================================================
# 既存コードと同じ optimize_days を取得
# ============================================================

def determine_fixed_optimize_days():

    print("optimize_days を決定しています...")

    optimize_days = bom.determine_optimize_days(
        ts=bom.FIXED_DEFAULTS["ts"],
        pre_optlux=bom.FIXED_DEFAULTS["pre_optlux"],
        on_time=bom.FIXED_DEFAULTS["on_time"],
        off_time=bom.FIXED_DEFAULTS["off_time"],
        back_time=BACK_TIME,
        taux=TAUX,
    )

    print(
        f"既存Bayesian Optimizationと同じ "
        f"optimize_days = {optimize_days}"
    )

    return optimize_days


# ============================================================
# 1条件を実行
# ============================================================

def run_one_condition(args):

    (
        index,
        ts,
        pre_optlux,
        on_time,
        off_time,
        optimize_days,
    ) = args

    try:

        start = time.time()

        # ----------------------------------------------------
        # 既存コードと同じ run_single_optimization()
        # ----------------------------------------------------

        (
            final_J,
            Each_J,
            goal_complete,
            schedule,
            worktime,
            Jth,
            goal_achieved_day,
            optimization_windows,
        ) = bom.run_single_optimization(
            ts=ts,
            optimize_days=optimize_days,
            pre_optlux=pre_optlux,
            on_time=on_time,
            off_time=off_time,
            back_time=BACK_TIME,
            taux=TAUX,
        )

        # ----------------------------------------------------
        # 既存 objective() と全く同じ target
        # ----------------------------------------------------

        target = -(
            10 * sum(
                float(x)
                for x in Each_J[:, 0]
            )
        )

        elapsed = time.time() - start

        print(
            f"[{index:05d}] "
            f"ts={ts}, "
            f"pre={pre_optlux}, "
            f"on={on_time}, "
            f"off={off_time} "
            f"-> target={target:.6f}, "
            f"goal={goal_complete}, "
            f"time={elapsed:.1f}s",
            flush=True,
        )

        return {
            "index": index,

            "back_time": BACK_TIME,

            "taux_1": TAUX[0],
            "taux_2": TAUX[1],
            "taux_3": TAUX[2],

            "ts": ts,
            "pre_optlux": pre_optlux,
            "on_time": on_time,
            "off_time": off_time,

            "optimize_days": optimize_days,

            "goal_complete": bool(goal_complete),

            "goal_achieved_day_1": float(goal_achieved_day[0]),
            "goal_achieved_day_2": float(goal_achieved_day[1]),
            "goal_achieved_day_3": float(goal_achieved_day[2]),

            "target": float(target),

            "final_J": float(final_J[0]),

            "Each_J_1": float(Each_J[0, 0]),
            "Each_J_2": float(Each_J[1, 0]),
            "Each_J_3": float(Each_J[2, 0]),

            "error": "",
        }

    except Exception as e:

        print(
            f"[ERROR] index={index} "
            f"ts={ts}, "
            f"pre={pre_optlux}, "
            f"on={on_time}, "
            f"off={off_time}",
            flush=True,
        )

        traceback.print_exc()

        return {
            "index": index,

            "back_time": BACK_TIME,

            "taux_1": TAUX[0],
            "taux_2": TAUX[1],
            "taux_3": TAUX[2],

            "ts": ts,
            "pre_optlux": pre_optlux,
            "on_time": on_time,
            "off_time": off_time,

            "optimize_days": optimize_days,

            "goal_complete": "",
            "goal_achieved_day_1": "",
            "goal_achieved_day_2": "",
            "goal_achieved_day_3": "",

            "target": "",
            "final_J": "",

            "Each_J_1": "",
            "Each_J_2": "",
            "Each_J_3": "",

            "error": repr(e),
        }


# ============================================================
# 完了済み条件を読み込む
# ============================================================

def load_completed():

    completed = set()

    # --------------------------------------------------------
    # 新しい統合CSV
    # --------------------------------------------------------

    csv_files = []

    if os.path.exists(SAVE_FILE):
        csv_files.append(SAVE_FILE)

    # --------------------------------------------------------
    # 旧形式のCPU別CSV
    #
    # results_cpu00.csv
    # results_cpu01.csv
    # ...
    # results_cpu15.csv
    # --------------------------------------------------------

    old_csv_pattern = os.path.join(
        SAVE_ROOT,
        "results_cpu*.csv"
    )

    csv_files.extend(
        glob.glob(old_csv_pattern)
    )

    print(
        f"既存結果ファイル数 = {len(csv_files)}"
    )

    # --------------------------------------------------------
    # 各CSVから成功済み条件を取得
    # --------------------------------------------------------

    for csv_path in csv_files:

        print(
            f"読み込み: {csv_path}"
        )

        try:

            with open(
                csv_path,
                "r",
                newline="",
                encoding="utf-8",
            ) as f:

                reader = csv.DictReader(f)

                for row in reader:

                    # エラーだった条件は未完了扱い
                    if row.get("error", "") != "":
                        continue

                    try:

                        key = (
                            int(row["ts"]),
                            float(row["pre_optlux"]),
                            float(row["on_time"]),
                            float(row["off_time"]),
                        )

                        completed.add(key)

                    except (ValueError, TypeError, KeyError):

                        continue

        except Exception as e:

            print(
                f"[WARNING] CSV読み込み失敗: "
                f"{csv_path}"
            )

            print(e)

    return completed


# ============================================================
# CSV保存
# ============================================================

def save_result(csv_path, result):

    file_exists = os.path.exists(csv_path)

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=CSV_HEADER,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)


# ============================================================
# CPU worker
# ============================================================

def worker(args):

    (
        index,
        ts,
        pre_optlux,
        on_time,
        off_time,
        optimize_days,
    ) = args

    return run_one_condition(
        (
            index,
            ts,
            pre_optlux,
            on_time,
            off_time,
            optimize_days,
        )
    )


# ============================================================
# メイン
# ============================================================

def main():

    os.makedirs(
        SAVE_ROOT,
        exist_ok=True,
    )

    print("=" * 70)
    print("Brute-force comparison experiment")
    print("=" * 70)

    print(f"BACK_TIME = {BACK_TIME}")
    print(f"taux      = {TAUX}")
    print(f"CPU       = {N_CPU}")

    # --------------------------------------------------------
    # 約8000条件を作成
    # --------------------------------------------------------

    conditions = make_conditions()

    total_conditions = len(conditions)

    print(
        f"総条件数 = {total_conditions}"
    )

    # --------------------------------------------------------
    # optimize_days
    #
    # 既存 run_bayesian_optimization() と同じ方法
    # --------------------------------------------------------

    optimize_days = determine_fixed_optimize_days()

    # --------------------------------------------------------
    # 既存結果を読み込む
    # --------------------------------------------------------

    print("=" * 70)
    print("既存結果を確認しています...")

    completed = load_completed()

    print(
        f"完了済み条件 = {len(completed)}"
    )

    # --------------------------------------------------------
    # 未完了条件だけ残す
    # --------------------------------------------------------

    pending_conditions = []

    for condition in conditions:

        (
            index,
            ts,
            pre_optlux,
            on_time,
            off_time,
        ) = condition

        key = (
            int(ts),
            float(pre_optlux),
            float(on_time),
            float(off_time),
        )

        if key not in completed:

            pending_conditions.append(
                (
                    index,
                    ts,
                    pre_optlux,
                    on_time,
                    off_time,
                    optimize_days,
                )
            )

    print(
        f"未完了条件 = {len(pending_conditions)}"
    )

    print(
        f"進捗       = "
        f"{len(completed)}/{total_conditions} "
        f"({100 * len(completed) / total_conditions:.2f}%)"
    )

    # --------------------------------------------------------
    # 全部終わっている場合
    # --------------------------------------------------------

    if not pending_conditions:

        print("=" * 70)
        print("全条件がすでに完了しています。")
        print("=" * 70)

        return

    # --------------------------------------------------------
    # 動的並列実行
    # --------------------------------------------------------

    print("=" * 70)
    print(
        f"{N_CPU}プロセスで動的に条件を割り当てます。"
    )
    print(
        "条件は1件ずつCPUへ割り当てます。"
    )
    print("=" * 70)

    completed_count = len(completed)

    # --------------------------------------------------------
    # Pool
    # --------------------------------------------------------

    with Pool(
        processes=N_CPU
    ) as pool:

        # chunksize=1 にすることで、
        # 1条件終了するたびに次の条件を割り当てる
        results = pool.imap_unordered(
            worker,
            pending_conditions,
            chunksize=1,
        )

        # ----------------------------------------------------
        # 親プロセスで結果を受け取る
        # ----------------------------------------------------

        for result in results:

            # CSVへの書き込みは親プロセスだけが行う
            save_result(
                SAVE_FILE,
                result,
            )

            completed_count += 1

            progress = (
                completed_count
                / total_conditions
                * 100
            )

            print(
                f"[PROGRESS] "
                f"{completed_count}/{total_conditions} "
                f"({progress:.2f}%) "
                f"保存完了",
                flush=True,
            )

    # --------------------------------------------------------
    # 終了
    # --------------------------------------------------------

    print("=" * 70)
    print("全実験終了")
    print("=" * 70)

    print(
        f"結果ファイル: {SAVE_FILE}"
    )

    print(
        f"総条件数: {total_conditions}"
    )

    print(
        f"完了条件: {completed_count}"
    )


if __name__ == "__main__":
    main()