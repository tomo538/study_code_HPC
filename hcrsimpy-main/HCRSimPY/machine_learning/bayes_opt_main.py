"""
bayes_opt.py
ベイズ最適化で最適な照明制御パラメータを探索するスクリプト。

【実行方法】
    python bayes_opt_main.py

【探索パラメータ（5次元）】
    ① ts            : ステップサイズ          1 〜 100
    ② optimize_days : 最適化日数（離散整数）   1 〜 20
    ③ pre_optlux    : 照明初期照度             150 〜 1500
    ④ on_time       : 照明ON時刻              min(wake) 〜 max(bedtime)
    ⑤ off_time      : 照明OFF時刻             on_time 〜 max(bedtime)

【目的】
    cost_J < J_threshold を満たす最短 optimize_days を見つける
    （制約を満たさない場合はペナルティ）
"""
import sys
from bayes_opt import BayesianOptimization
import numpy as np
import copy
import time
import json
import os
from datetime import datetime
import tracemalloc

import pylab as plt
import matplotlib as mpl
mpl.use('Agg')

from HCRSimPY.light_schedules import *
from HCRSimPY.light_schedules import LuminusPreOptimised
from HCRSimPY.light_schedules import LuminusPreOptimised_initial
from HCRSimPY.light_schedules import J_calc, J_calc_for_everyhour, J_SAMPLE_STEP
from HCRSimPY.light_schedules import apply_optimized_intensities_to_schedule
from HCRSimPY.models import *
#from HCRSimPY.models.phillips_Hilaire_model import phillips_Hilaire_model
from tqdm import tqdm
import time
#print関数で10000個まで要素を省かずに記述させる
np.set_printoptions(threshold=10000)

# save_data.pyと接続
#from save_data import save_result
dt = 0.1 # 時間ステップ [h]（固定）
dt_used = 0.1 # 最適化で使用する時間ステップ [h]（固定）

# ============================================================
# 固定パラメータ（個人差・生活スケジュール）
# ここを変更して実験条件を設定する
# ============================================================

FIXED_PARAMS = dict(
    taux        = [23.8, 23.9, 24.0, 24.1, 24.2, 24.3, 24.4, 24.5, 24.6, 24.7],

    homelux     = [150, 150, 150, 150, 150, 150, 150, 150, 150, 150],
    # 平日
    wake        = [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],

    go_out_home = [8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5],

    into_office = [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],

    lunch       = [12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0],

    lunch_fin   = [13.0, 13.0, 13.0, 13.0, 13.0, 13.0, 13.0, 13.0, 13.0, 13.0],

    leave_office= [18.0, 18.0, 18.0, 18.0, 18.0,18.0, 18.0, 18.0, 18.0, 18.0],

    into_home   = [19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 19.0],

    bedtime     = [23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0],

    # 休日
    wake_holi           = [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],

    go_out_home_holi    = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],

    into_home_holi      = [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0],

    Bedtime_holi        = [23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 23.0],
    )
"""taux            = [24.1],        # ← 1人分だけ
    homelux         = [150],
    # 平日スケジュール
    wake            = [8.0],
    go_out_home     = [9.5],
    into_office     = [10.5],
    lunch           = [12.0],
    lunch_fin       = [12.7],
    leave_office    = [18.0],
    into_home       = [19.0],
    bedtime         = [24.0],
    # 休日スケジュール
    wake_holi       = [10.5],
    go_out_home_holi= [12.0],
    into_home_holi  = [20.0],
    Bedtime_holi    = [24.0],"""
"""
FIXED_PARAMS = dict(
    taux            = [23.8, 24.1, 24.3],
    homelux         = [150, 150, 150],
    # 平日スケジュール
    wake            = [6.5,  8.0,  7.5],
    go_out_home     = [8.3,  9.5, 10.0],
    into_office     = [9.7, 10.5, 10.7],
    lunch           = [12.0, 12.0, 12.5],
    lunch_fin       = [13.0, 12.7, 13.0],
    leave_office    = [16.5, 18.0, 18.0],
    into_home       = [17.8, 19.0, 19.0],
    bedtime         = [23.5, 24.0, 24.5],
    # 休日スケジュール
    wake_holi       = [8.0, 10.5,  9.5],
    go_out_home_holi= [11.5, 12.0, 11.0],
    into_home_holi  = [12.5, 20.0, 13.0],
    Bedtime_holi    = [22.5, 24.0, 26.0],
)
"""
# ベイズ最適化の設定
N_INIT_POINTS   = 20    # ランダム探索回数（最初の探索）
N_ITER          = 40    # ベイズ最適化の反復回数
J_THRESHOLD     = 0.5   # cost_J < この値を「達成」とみなす ← 実験結果から設定
SAVE_DIR        = "datasets"
LOG_PATH        = "bayes_opt_log.json"
# バック時間(Δφ)のデフォルト値 [h]。外部から上書き可能。
BACK_TIME = 8.0

# 固定の最適化設定
MIN_LUX         = 150
MAX_LUX         = 1500

# 睡眠中（全員が寝ている時間帯）も照明を最適化するか。False にすると変更前と同じ動き
OPTIMIZE_SLEEP  = False
SLEEP_MIN_LUX   = 0     # 睡眠中の最低照度（上限は MAX_LUX）
SLEEP_LIGHT_THRESHOLD = 150  # 睡眠中は、照度の値がこれ未満なら実際の照度を0にする（0 で無効）
SLEEP_INIT_FOLLOW_ONOFF = True  # 睡眠中の照度の初期値: False = 常に SLEEP_MIN_LUX、True = on/off の時間帯の中なら pre_optlux
SLEEP_MAX_MOVE  = 100   # 睡眠中の制御点の、1回の最適化で動かせる照度の上限（それ以外は max_move = 50）

_WAKE_MIN    = float(min(FIXED_PARAMS["wake"]))
_BED_MAX     = float(max(FIXED_PARAMS["bedtime"]))
#_TIME_RANGE  = _BED_MAX - _WAKE_MIN
# off_time の探索上限 [h]。24を超える値（例: 26 = 翌2時）も指定できる
OFF_TIME_MAX = _BED_MAX

FIXED_DEFAULTS = {
    "ts":                 500.0,
    "pre_optlux":         1000.0,
    "on_time":            12.0,
    "off_time":           _BED_MAX,
}

def effective_l_j(l_j, l_j_min):
    """
    実際に当てる照度にした l_j を返す。
    睡眠中の制御点（最低照度が MIN_LUX 未満の点）で、照度の値が SLEEP_LIGHT_THRESHOLD 未満なら 0 にする。
    """
    l_j_eff = l_j.copy()
    low = (l_j_min < MIN_LUX) & (l_j_eff[:, 1] < SLEEP_LIGHT_THRESHOLD)
    l_j_eff[low, 1] = 0
    return l_j_eff


def is_in_window(time_in_day, on_time, off_time):
    """
    time_in_day : 0 <= time < 24
    on_time, off_time : 照明ON/OFF時刻
    """

    ws = float(on_time)

    # off_time=24 は特別扱い
    if float(off_time) == 24:
        we = 24.0
    else:
        we = float(off_time) % 24.0

    # 通常 (例 8→17, 8→24)
    if ws < we or we == 24.0:
        return ws <= time_in_day < we

    # 日をまたぐ (例 22→6)
    return (time_in_day >= ws) or (time_in_day < we)

def J_calc_threshold(opt, threshold):
    """コスト関数Jの個々のモデルを計算する"""
    #for i, model in enumerate(models):
        # 各モデルの結果から最終状態を取得
    higher_x    = threshold[0,0]
    higher_xc   = threshold[0,1]
    lower_x     = threshold[1,0]
    lower_xc    = threshold[1,1]
    # 目標値との誤差の二乗和を計算
    higher_squared_error = np.sqrt(pow((higher_x - opt[0]),2) + pow((higher_xc - opt[1]),2))
    lower_squared_error = np.sqrt(pow((lower_x - opt[0]),2) + pow((lower_xc - opt[1]),2))

    Jth = np.array([higher_squared_error, lower_squared_error])
    print(f"Jの閾値Jth = {Jth}") # デバッグ用に追加
    return (Jth)

def J_calc_threshold_for_everyhour(opt, threshold):
    """コスト関数Jの閾値を計算する(後期修正版と同等)"""

    Jth = []  # 各時間帯の上限と下限の距離を格納するリスト

    for i in range(len(opt)):
        higher_squared_error = np.sqrt((threshold[i, 0, 0] - opt[i, 0]) ** 2 + (threshold[i, 0, 1] - opt[i, 1]) ** 2)
        lower_squared_error = np.sqrt((threshold[i, 1, 0] - opt[i, 0]) ** 2 + (threshold[i, 1, 1] - opt[i, 1]) ** 2)
        Jth.append([higher_squared_error, lower_squared_error])
    # Jth は shape (目標値の点の数, 2) のリストで、各時刻の上限と下限の距離を格納
    #print(f"Jの閾値Jth = {Jth[0]}") # デバッグ用に追加
    return Jth

def initialize_models_for_optimization(
    taux, 
    back_time, 
    pre_optlux,
    on_time,
    off_time,
    optimize_days,
    fixed=FIXED_PARAMS
):
    """
    モデル初期化のみ。run_bayesian_optimization 内で1回だけ実行される。
    
    Returns
    -------
    dict : モデル情報と状態を格納
    """
    
    if taux is None:
        taux = fixed["taux"]
    
    n = len(taux)
    
    # ---- 固定パラメータの展開 ----
    homelux          = fixed["homelux"][:n]
    wake             = fixed["wake"][:n]
    go_out_home      = fixed["go_out_home"][:n]
    into_office      = fixed["into_office"][:n]
    lunch            = fixed["lunch"][:n]
    lunch_fin        = fixed["lunch_fin"][:n]
    leave_office     = fixed["leave_office"][:n]
    into_home        = fixed["into_home"][:n]
    bedtime          = fixed["bedtime"][:n]
    wake_holi        = fixed["wake_holi"][:n]
    go_out_home_holi = fixed["go_out_home_holi"][:n]
    into_home_holi   = fixed["into_home_holi"][:n]
    Bedtime_holi     = fixed["Bedtime_holi"][:n]

    # ---- シミュレーション設定 ----
    optimize_days   = round(optimize_days)
    pre_period      = 10
    sim_time        = 24 * (pre_period + optimize_days + 1)
    t0_idx          = int(24 * pre_period / dt)
    tf_idx          = int(24 * (pre_period + optimize_days) / dt)
    
    opt_t           = 24 - back_time
    train_lux       = 150
    dining_lux      = 200
    office_lux_transient = 150
    office_lux      = 150
    include_weekends = False
    numdays = 50

    # ---- 外部照度（固定） ----
    Outside_lux = [
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,7300,7300,8200,8000,8900,8000,7900,9400,
        8300,7200,7000,6700,7500,6900,6300,6800,8400,6100,
        6400,6800,8400,8900,10000,9300,8600,7600,7400,6800,
        0,0,0,0,0,0,0,0,0,10100,
        10000,9900,10200,10500,10800,11200,11500,11800,11600,11400,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,1241,1174,1106,948,700,451,
        414,378,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,
    ]

    person_windows = []
    for i in range(len(taux)):
        person_windows.append([
                (wake           [i],   go_out_home [i]),
                (into_office    [i],   lunch       [i]),
                (lunch_fin      [i],   leave_office[i]),
                (into_home      [i],   bedtime     [i])
            ])
        if OPTIMIZE_SLEEP:
            # 就寝〜翌朝の起床（日付をまたぐ時間帯は apply_optimized_intensities_to_schedule が対応済み）
            person_windows[i].append((bedtime[i], wake[i] + 24.0))

    # ---- 最適化ウィンドウ ----
    morning_start = int(np.floor(np.min(wake)))
    morning_end   = int(np.ceil(np.max(go_out_home)))
    office_start  = int(np.floor(np.min(into_office)))
    office_end    = int(np.ceil(np.max(leave_office)))
    evening_start = int(np.floor(np.min(into_home)))
    evening_end   = int(np.ceil(np.max(bedtime)))

    optimization_windows = [
        (morning_start, morning_end),
        (office_start,  office_end),
        (evening_start, evening_end)
    ]

    # 全員が寝ている時間帯（最後の就寝〜最初の起床）。
    # 最終日の翌朝の分が抜けないよう、日付をまたがない時間帯に分けて追加する
    sleep_windows = []
    if OPTIMIZE_SLEEP:
        if evening_end <= 24:
            sleep_windows = [(0, morning_start), (evening_end, 24)]
        else:
            sleep_windows = [(evening_end - 24, morning_start)]
    optimization_windows += sleep_windows

    worktime = sum(max(0, end - start) for (start, end) in optimization_windows)
    if worktime <= 0:
        raise ValueError("最適化ウィンドウの合計が0です。")
    
    q = int(worktime * optimize_days / dt)

    # ---- l_j の初期化 ----
    l_j = np.zeros((q, 2), dtype=int)
    l_j_min = np.full(q, MIN_LUX, dtype=int)  # 制御点ごとの最低照度
    idx = 0
    for day in range(optimize_days):
        day_base = (pre_period + day) * 24.0

        for (start_h, end_h) in optimization_windows:
            # 睡眠中の制御点は最低照度を SLEEP_MIN_LUX にし、SLEEP_MIN_LUX から始める
            # （SLEEP_INIT_FOLLOW_ONOFF = True なら on/off の時間帯の中は pre_optlux から始める）
            is_sleep = (start_h, end_h) in sleep_windows
            base_lux = SLEEP_MIN_LUX if is_sleep else office_lux

            if end_h <= 24.0:
                # 0.1を足していくと誤差で余分な点ができるため、点の数を整数で決めて時刻を作る
                n_steps = int(round((end_h - start_h) / dt_used))
                for k in range(n_steps):
                    if idx >= q:
                        break
                    t = start_h + k * dt_used
                    abs_hour = day_base + t
                    l_j[idx, 0] = int(round(abs_hour / dt))
                    if is_sleep:
                        l_j_min[idx] = SLEEP_MIN_LUX

                    if (on_time is not None) and (off_time is not None):
                        time_in_day_tmp = abs_hour % 24.0
                        in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                        if is_sleep and not SLEEP_INIT_FOLLOW_ONOFF:
                            in_win = False
                        l_j[idx, 1] = int(pre_optlux) if in_win else base_lux
                    else:
                        l_j[idx, 1] = base_lux

                    idx += 1

            else:
                n_steps = int(round((24.0 - start_h) / dt_used))
                for k in range(n_steps):
                    if idx >= q:
                        break
                    t = start_h + k * dt_used
                    abs_hour = day_base + t
                    l_j[idx, 0] = int(round(abs_hour / dt))

                    if (on_time is not None) and (off_time is not None):
                        time_in_day_tmp = abs_hour % 24.0
                        in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                        l_j[idx, 1] = int(pre_optlux) if in_win else office_lux
                    else:
                        l_j[idx, 1] = office_lux

                    idx += 1

                morning_end = end_h - 24.0

                if (day + 1) < optimize_days:
                    next_day_base = (pre_period + day + 1) * 24.0

                    n_steps = int(round(morning_end / dt_used))
                    for k in range(n_steps):
                        if idx >= q:
                            break
                        t2 = k * dt_used
                        abs_hour = next_day_base + t2
                        l_j[idx, 0] = int(round(abs_hour / dt))

                        if (on_time is not None) and (off_time is not None):
                            time_in_day_tmp = abs_hour % 24.0
                            in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                            l_j[idx, 1] = int(pre_optlux) if in_win else office_lux
                        else:
                            l_j[idx, 1] = office_lux

                        idx += 1

            if idx >= q:
                break

        if idx >= q:
            break

    if idx < q:
        fill_idx = int(round((pre_period * 24.0) / dt))
        for k in range(idx, q):
            l_j[k, 0] = fill_idx
            l_j[k, 1] = int(pre_optlux)

    # ---- モデル初期化 ----
    models = []
    Jth = [None] * len(taux)
    bodyclock_init = []
    bodyclock_opt  = []
    bodyclock_threshold = []
    base_schedules = []
    tran_ts = np.arange(0.0, numdays*24.0 + dt, dt)

    for i in range(len(taux)):
        model = vdp_forger99_model(taux[i], sim_time, dt)
        
        transient_schedule = np.array([LuminusPreOptimised_initial(
            t, homelux[i], pre_optlux, t0_idx, tf_idx, opt_t, dt,
            Outside_lux, train_lux, dining_lux,
            wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i],
            leave_office[i], into_home[i], bedtime[i],
            wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i],
            office_lux=office_lux_transient, on_time=on_time, off_time=off_time
        ) for t in tran_ts])
        
        model.light_schedule = transient_schedule
        final_state, target_state, threshold = model.integrateTransients_for_everyhour(back_time, numdays=numdays)

        bodyclock_init.append(final_state)
        bodyclock_opt.append(target_state)
        bodyclock_threshold.append(threshold)

        Jth[i] = J_calc_threshold_for_everyhour(bodyclock_opt[i][:, 0:2], bodyclock_threshold[i])

        base_schedule = np.array([LuminusPreOptimised(
            t, homelux[i], pre_optlux, t0_idx, tf_idx, opt_t, dt,
            Outside_lux, train_lux, dining_lux, office_lux,
            wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i],
            leave_office[i], into_home[i], bedtime[i],
            wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i],
            include_weekends=include_weekends,
            on_time=on_time, off_time=off_time)
            for t in model.ts
        ])
        base_schedules.append(base_schedule)

        initial_schedule = apply_optimized_intensities_to_schedule(
            base_schedules[i], effective_l_j(l_j, l_j_min), dt, dt_used,
            lunch_times=[lunch[i], lunch_fin[i]],
            office_times=[into_office[i], leave_office[i]],
            pre_period=pre_period, optimize_days=optimize_days,
            person_windows=person_windows[i],
            include_weekends=include_weekends,
        )

        model.light_schedule = initial_schedule
        model.integrateModel(sim_time, bodyclock_init[i])
        models.append(model)

    # ---- 戻り値 ----
    # 返す辞書に追加すべきもの
    return {
        "models_copy": copy.deepcopy(models),
        "base_schedules_copy": copy.deepcopy(base_schedules),
        "l_j_copy": copy.deepcopy(l_j),
        "l_j_min": l_j_min,  # 制御点ごとの最低照度
        "bodyclock_init": bodyclock_init,  # ← これ必要
        "bodyclock_opt": bodyclock_opt,
        "Jth": Jth,
        "t0_idx": t0_idx,
        "tf_idx": tf_idx,
        "optimization_windows": optimization_windows,
        "person_windows": person_windows,
        "lunch": lunch,
        "lunch_fin": lunch_fin,  # ← これ必要
        "leave_office": leave_office,
        "into_office": into_office,
        "into_home": into_home,  # ← これ必要
        "bedtime": bedtime,  # ← これ必要
        "wake_holi": wake_holi,  # ← これ必要
        "go_out_home_holi": go_out_home_holi,  # ← これ必要
        "into_home_holi": into_home_holi,  # ← これ必要
        "Bedtime_holi": Bedtime_holi,  # ← これ必要
        "pre_period": pre_period,
        "worktime": worktime,
        "q": q,  # ← これ必要
        "office_lux": office_lux,  # ← これ必要
        "include_weekends": include_weekends,  # ← これ必要
    }

# ============================================================
# 1回の最適化を実行する関数
# ============================================================

def run_single_optimization(
    ts,
    optimize_days,
    pre_optlux,
    on_time,
    off_time,
    back_time=BACK_TIME,
    fixed=FIXED_PARAMS,
    taux=None,
    #models_cache=None  # ← 追加
):
    """
    1回の最適化（ポントリャーギン法）を実行し、結果を返す。

    Parameters
    ----------
    ts            : ステップサイズ
    optimize_days : 最適化日数（整数）
    pre_optlux    : 照明初期照度 [lux]
    on_time       : 照明ON時刻 [h]
    off_time      : 照明OFF時刻 [h]（> on_time であること）
    fixed         : 固定パラメータ辞書（FIXED_PARAMS）

    Returns
    -------
    final_J       : 最終コストJ
    goal_complete : 全員目標達成フラグ
    schedule      : 照明スケジュール l_j[:,1]  shape: (q,)
    """
    """if taux is None:
        taux = fixed["taux"]
    # ---- 固定パラメータの展開 ----
    #taux             = fixed["taux"]
    n = len(taux)

    homelux          = fixed["homelux"][:n]
    wake             = fixed["wake"][:n]
    go_out_home      = fixed["go_out_home"][:n]
    into_office      = fixed["into_office"][:n]
    lunch            = fixed["lunch"][:n]
    lunch_fin        = fixed["lunch_fin"][:n]
    leave_office     = fixed["leave_office"][:n]
    into_home        = fixed["into_home"][:n]
    bedtime          = fixed["bedtime"][:n]
    wake_holi        = fixed["wake_holi"][:n]
    go_out_home_holi = fixed["go_out_home_holi"][:n]
    into_home_holi   = fixed["into_home_holi"][:n]
    Bedtime_holi     = fixed["Bedtime_holi"][:n]

    # ---- シミュレーション設定 ----
    optimize_days   = round(optimize_days) # 四捨五入

    pre_period      = 10
    pre_ON_OFF_time = (on_time, off_time)
    #dt              = 0.1
    #dt_used         = 0.1
    sim_time        = 24 * (pre_period + optimize_days + 1)
    t0_idx          = int(24 * pre_period / dt)
    tf_idx          = int(24 * (pre_period + optimize_days) / dt)
    max_iterations  = 100
    J_slight_tremor = 0.00001
    cost_add_allow  = 3
    max_move        = 50
    # back_time はグローバル BACK_TIME を使う（外部から上書き可能）
    opt_t           = 24 - back_time
    train_lux       = 150
    dining_lux      = 200
    # 制御（ON/OFF）を on_time/off_time で管理するため、
    # ベース側は OFF 相当（=0）にしておく
    office_lux_transient      = 150
    office_lux      = 150
    include_weekends = False
    goal_complete = False
    goal_achieved_day = np.zeros(len(taux))
    numdays = 50

    ts_current = ts
    last_l_j = None
    last_J = None

    # ---- 外部照度（固定） ----
    Outside_lux = [
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,7300,7300,8200,8000,8900,8000,7900,9400,
        8300,7200,7000,6700,7500,6900,6300,6800,8400,6100,
        6400,6800,8400,8900,10000,9300,8600,7600,7400,6800,
        0,0,0,0,0,0,0,0,0,10100,
        10000,9900,10200,10500,10800,11200,11500,11800,11600,11400,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,1241,1174,1106,948,700,451,
        414,378,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,
    ]

    person_windows = []  # 各個人の最適化ウィンドウを格納するリスト
    for i in range(len(taux)):
        person_windows.append([
                (wake           [i],   go_out_home [i]),
                (into_office    [i],   lunch       [i]),
                (lunch_fin      [i],   leave_office[i]),
                (into_home      [i],   bedtime     [i])
            ])


    # オフィス時間のみだった既存の生成を置換：
    # 朝 / オフィス / 夕 のウィンドウ（参加者全体の最小/最大）を作り、1日分の最適化候補を並べる
    morning_start = int(np.floor(np.min(wake)))         # floorは小数点以下の切り捨て
    morning_end   = int(np.ceil(np.max(go_out_home)))   # ceilは小数点以下の切り上げ
    office_start  = int(np.floor(np.min(into_office)))
    office_end    = int(np.ceil(np.max(leave_office)))
    evening_start = int(np.floor(np.min(into_home)))
    evening_end   = int(np.ceil(np.max(bedtime)))

    optimization_windows = [
        (morning_start, morning_end),
        (office_start,  office_end),
        (evening_start, evening_end)
    ]

            # 1日あたりの時間長（hours）
    worktime = sum(max(0, end - start) for (start, end) in optimization_windows)
    if worktime <= 0:
        raise ValueError("最適化ウィンドウの合計が0です。wake/office/bedtimeの設定を確認してください。")
    q = int(worktime * optimize_days / dt)  # 制御点数
    

    # ---- l_j の初期化 ----
    l_j = np.zeros((q, 2), dtype=int)
    idx = 0
    for day in range(optimize_days):
        day_base = (pre_period + day) * 24.0

        for (start_h, end_h) in optimization_windows:

            # case 1: ウィンドウが当日内に収まる
            if end_h <= 24.0:
                t = start_h
                while t < end_h and idx < q:
                    abs_hour = day_base + t
                    l_j[idx, 0] = int(round(abs_hour / dt))

                    if (on_time is not None) and (off_time is not None):
                        time_in_day_tmp = abs_hour % 24.0
                        in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                        l_j[idx, 1] = int(pre_optlux) if in_win else office_lux
                    else:
                        l_j[idx, 1] = office_lux

                    idx += 1
                    t += dt_used

            # case 2: ウィンドウが日をまたぐ (例 end_h=26)
            else:

                # 当日の分: start_h ～ 24
                t = start_h
                while t < 24.0 and idx < q:
                    abs_hour = day_base + t
                    l_j[idx, 0] = int(round(abs_hour / dt))

                    if (on_time is not None) and (off_time is not None):
                        time_in_day_tmp = abs_hour % 24.0
                        in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                        l_j[idx, 1] = int(pre_optlux) if in_win else office_lux
                    else:
                        l_j[idx, 1] = office_lux

                    idx += 1
                    t += dt_used

                # 翌日の早朝分
                morning_end = end_h - 24.0

                if (day + 1) < optimize_days:
                    t2 = 0.0
                    next_day_base = (pre_period + day + 1) * 24.0

                    while t2 < morning_end and idx < q:
                        abs_hour = next_day_base + t2
                        l_j[idx, 0] = int(round(abs_hour / dt))

                        if (on_time is not None) and (off_time is not None):
                            time_in_day_tmp = abs_hour % 24.0
                            in_win = is_in_window(time_in_day_tmp, on_time, off_time)
                            l_j[idx, 1] = int(pre_optlux) if in_win else office_lux
                        else:
                            l_j[idx, 1] = office_lux

                        idx += 1
                        t2 += dt_used

            if idx >= q:
                break

        if idx >= q:
            break

    # safety 填充（dt基準のインデックス）
    if idx < q:
        fill_idx = int(round((pre_period * 24.0) / dt))
        for k in range(idx, q):
            l_j[k, 0] = fill_idx
            l_j[k, 1] = int(pre_optlux)

    # print(l_j)

    # ---- モデル初期化 ----
    models = []
    Jth = [None] * len(taux)
    bodyclock_init = []
    bodyclock_opt  = []
    bodyclock_threshold = []
    base_schedules = []
    tran_ts = np.arange(0.0, numdays*24.0 + dt, dt)


    for i in range(len(taux)):
        model = vdp_forger99_model(taux[i], sim_time, dt)
        #model = vdp_forger99_model(taux[i], sim_time, dt)
        transient_schedule = np.array([LuminusPreOptimised_initial( # 過渡期除去用の照明スケジュールの初期化
            t, homelux[i], pre_optlux, t0_idx, tf_idx, opt_t, dt,
            Outside_lux, train_lux, dining_lux,
            wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i],
            leave_office[i], into_home[i], bedtime[i],
            wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i]
            , office_lux=office_lux_transient, on_time=on_time, off_time=off_time
        ) for t in tran_ts])
        model.light_schedule = transient_schedule
        #print(f"light_schedule max={model.light_schedule.max():.1f}")
        #print(f"light_schedule mean={model.light_schedule.mean():.1f}")
        final_state, target_state, threshold = model.integrateTransients_for_everyhour(back_time, numdays=numdays)#_for_everyhour

        bodyclock_init.append(final_state) # 要素の形は (7,) のリストで、各時間帯の体内時計の初期値を格納
        bodyclock_opt.append(target_state) # 要素の形は (24, 7) のリストで、各時間帯の最適な体内時計の値を格納
        bodyclock_threshold.append(threshold) # 要素の形は (24, 2, 7) のリストで、各時間帯の上限と下限の値を格納

        Jth[i] = J_calc_threshold_for_everyhour(bodyclock_opt[i][:, 0:2], bodyclock_threshold[i])#_for_everyhour

        base_schedule = np.array([LuminusPreOptimised( # 照明スケジュールの初期化
            t, homelux[i], pre_optlux, t0_idx, tf_idx, opt_t, dt,
            Outside_lux, train_lux, dining_lux, office_lux,
            wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i],
            leave_office[i], into_home[i], bedtime[i],
            wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i],
            include_weekends=include_weekends,
            on_time=on_time, off_time=off_time)
            for t in model.ts
        ])
        base_schedules.append(base_schedule)

        initial_schedule = apply_optimized_intensities_to_schedule(
            base_schedules[i], l_j, dt, dt_used,
            lunch_times=[lunch[i], lunch_fin[i]],
            office_times=[into_office[i], leave_office[i]],
            pre_period=pre_period, optimize_days=optimize_days,
            person_windows=person_windows[i],
            include_weekends=include_weekends,
        )

        model.light_schedule = initial_schedule
        model.integrateModel(sim_time, bodyclock_init[i])
        models.append(model)"""

    """
    models_cache: 初期化済みモデル情報。Noneなら新規初期化
    """
    # 注意: max_iterations は処理が長くなりすぎないための「上限」であって、
    # この回数まで最適化を続けなければならないという意味ではない。
    # 100回より前に終了条件（cost_add_allow など）で止まっても、それ自体は問題ではない。
    max_iterations = 100
    J_slight_tremor = 0.00001
    cost_add_allow = 3
    max_move = 50
    include_weekends = False
    goal_complete = False
    """if models_cache is None:

    else:
        # キャッシュを使う
        models_data = models_cache"""
            # 従来通り初期化
    models_data = initialize_models_for_optimization(
        taux=taux,
        back_time=back_time,
        pre_optlux=pre_optlux,
        on_time=on_time,
        off_time=off_time,
        optimize_days=optimize_days,
    )

    """models_copy         = copy.deepcopy(models)
    base_schedules_copy = copy.deepcopy(base_schedules)
    l_j_copy            = copy.deepcopy(l_j)

    # ---- 最適化ループ ----
    initial_J, _ = J_calc_for_everyhour(models, bodyclock_opt, tf_idx, t0_idx, Jth, dt)#_for_everyhour
    # J[]:最適化期間中の1時間ごとの達成bool値
    J            = [initial_J]
    cost_add_num = 0

    models       = copy.deepcopy(models_copy)
    base_schedules = copy.deepcopy(base_schedules_copy)
    l_j          = copy.deepcopy(l_j_copy)"""
    # models_data から取り出す
    models_copy = models_data["models_copy"]
    base_schedules_copy = models_data["base_schedules_copy"]
    l_j_copy = models_data["l_j_copy"]
    l_j_min = models_data["l_j_min"]
    bodyclock_opt = models_data["bodyclock_opt"]
    Jth = models_data["Jth"]
    t0_idx = models_data["t0_idx"]
    tf_idx = models_data["tf_idx"]
    optimization_windows = models_data["optimization_windows"]
    person_windows = models_data["person_windows"]
    lunch = models_data["lunch"]
    lunch_fin = models_data["lunch_fin"]
    leave_office = models_data["leave_office"]
    into_office = models_data["into_office"]
    into_home = models_data["into_home"]
    bedtime = models_data["bedtime"]
    pre_period = models_data["pre_period"]
    worktime = models_data["worktime"]
    q = models_data["q"]  # ← 追加

    # ---- 最適化ループ用の初期化 ----
    goal_achieved_day = np.zeros(len(models_copy))
    ts_current = ts
    last_l_j = None
    last_J = None

    initial_J, _ = J_calc_for_everyhour(models_copy, bodyclock_opt, tf_idx, t0_idx, Jth, dt)
    J = [initial_J]  # ← ここで初期化
    cost_add_num = 0

    models = copy.deepcopy(models_copy)
    base_schedules = copy.deepcopy(base_schedules_copy)
    l_j = copy.deepcopy(l_j_copy)

    for iteration in tqdm(range(max_iterations), desc="Optimization Iterations"):
        """
        step2: スイッチング時間を用いて、システム方程式をx0から順方向に積分し、状態軌跡x(t)を決定します。
        """
        # 前回の更新が悪化していたらtsを縮小
        if last_J is not None:

            if J[-1][0] > last_J:

                # 前回更新を取り消す
                l_j[:, 1] = last_l_j.copy()

                # ステップサイズ半減
                ts_current *= 0.5

                print(f"Backtracking: ts -> {ts_current:.3f}")

            else:
                # 少し戻す
                ts_current = min(ts_current * 1.05, ts)
        for i, model in enumerate(models):
            #before_schedule = model.light_schedule[t0_idx:tf_idx].mean()
            current_schedule = apply_optimized_intensities_to_schedule(
                base_schedules[i], effective_l_j(l_j, l_j_min), dt, dt_used,
                lunch_times=[lunch[i], lunch_fin[i]],
                office_times=[into_office[i], leave_office[i]],
                pre_period=pre_period, optimize_days=optimize_days,
                person_windows=person_windows[i],
                include_weekends=include_weekends,
            )
            model.light_schedule = current_schedule
            #after_schedule = model.light_schedule[t0_idx:tf_idx].mean()
            model.recalculate_dynamics(t0_idx, tf_idx)                

        
        current_J, Each_J = J_calc_for_everyhour(models, bodyclock_opt, tf_idx, t0_idx, Jth, dt)#_for_everyhour
        J.append(current_J)
        if J[-1][0] > J[-2][0]:
            cost_add_num += 1
            if cost_add_num > cost_add_allow:
                break

        goal_achieved_num = sum(1 for m in models if np.any(np.asarray(m.goal_achieved)))# goal_achieved_num = sum(1 for m in models if m.goal_achieved)#
        """goal_achieved_num = sum(
            1 for m in models
            if np.asarray(m.goal_achieved).reshape(-1)[-1]
        )"""
        if goal_achieved_num == len(models):
            goal_complete = True
            """print("収束しました。")
            break"""
        
        
        if 0 <= J[-2][0] - J[-1][0] < J_slight_tremor:
            cost_add_num += 1
            if cost_add_num > cost_add_allow:
                break
        """
        step3 共状態方程式をtfから逆方向に積分し、スイッチング時間におけるλTを決定します。
        """
        for i,model in enumerate(models):# 各インスタンスに操作するためのループ
            model.calculate_adjoint_dynamics(bodyclock_opt[i][0,0:2], tf_idx, t0_idx)

        """
        step4 式に従ってコストJを減少させる最適な摂動(o˙u)を計算します。
        """
        sens_tf_list = [
            abs(m.calculate_sensitivity_for_intensity_tf(tf_idx))
            for m in models
        ]
        dl_j_array = np.zeros(q)
        for j in range(q):
            start_idx = int(l_j[j, 0])
            end_idx   = start_idx + int(1 / dt)
            sens_list = [
                m.calculate_sensitivity_for_intensity(start_idx, end_idx)
                / sens_tf_list[models.index(m)]
                for m in models
            ]
            dl_j_array[j] = np.mean(sens_list)
        """
        step5: スイッチング時間を調整する
        """
        move_amount = (ts_current  * dl_j_array).astype(int)
        # 睡眠中の制御点だけ移動量の上限を SLEEP_MAX_MOVE にする
        max_move_j  = np.where(l_j_min < MIN_LUX, SLEEP_MAX_MOVE, max_move)
        clipped     = np.clip(move_amount, -max_move_j, max_move_j).astype(int)
        l_j[:, 1]  += clipped
        l_j[:, 1]   = np.clip(l_j[:, 1], l_j_min, MAX_LUX)
        #print(f"  Final move amount: {clipped}")
        last_l_j = l_j[:, 1].copy()
        last_J = J[-1][0]

    for i, model in enumerate(models):
        model.finalcalc(t0_idx, tf_idx)

    final_J, Each_J = J_calc_for_everyhour(models, bodyclock_opt, tf_idx, t0_idx, Jth, dt)#_for_everyhour
    #結果の図は見たいときだけ作れ
    """for i, model in enumerate(models):
        tsdf = model.getTS()
        
        fig = plt.figure(figsize=(6.4, 4.8))
        ax = plt.gca()
        
        actogram(ax, tsdf,
                opt_start_day=pre_period,
                opt_end_day=pre_period + optimize_days - 1)
        
        plt.title(f'Model {i+1} (taux={model.taux:.1f})')
        
        each_j_val = float(Each_J[i,0]) if Each_J.ndim == 2 else float(Each_J[i])
        fig.text(
            0.5, 0,
            f"J={float(final_J[0]):.4f}, Each_J={each_j_val:.4f}, goal={goal_complete}",
            ha='center', va='bottom', fontsize=10, color='dimgray'
        )
        
        plt.tight_layout()
        
        fname = f"確認用/model{i+1}_tau{model.taux:.1f}_days{optimize_days}_J{float(final_J[0]):.4f}.svg"
        fig.savefig(fname)
        plt.close(fig)"""

    for i, model in enumerate(models):
        achieved = model.goal_achieved[::-1]
        #print(f"Model {i+1} (taux={model.taux:.1f}) goal_achieved: {achieved[::-1]}")
        if np.any(achieved):
            # 末尾からTrueが連続している期間を見つける
            reversed_achieved = achieved[::-1]  # 末尾から見た逆順
            
            # Falseが出現する最初のインデックスを探す
            false_idx = np.argmax(~reversed_achieved) if np.any(~reversed_achieved) else len(reversed_achieved)
            
            # 元の配列でのインデックス（最後まで達成し続けている最初の時刻）
            first_continuous_idx = len(achieved) - false_idx
            # 判定は J_SAMPLE_STEP ステップ（= J_SAMPLE_STEP * dt 時間）ごと
            goal_achieved_day[i] = first_continuous_idx * J_SAMPLE_STEP * dt / 24
        else:
            goal_achieved_day[i] = optimize_days

    # 目標達成は最終結果で判定する: 全員が、ある時刻から最後までずっと目標の範囲に入っている
    # （goal_achieved は [tf, tf-step, ...] の順なので、[0] が最後の時刻）
    goal_complete = all(bool(np.asarray(model.goal_achieved).reshape(-1)[0]) for model in models)
    return final_J, Each_J, goal_complete, l_j[:, 1], worktime, Jth, goal_achieved_day, optimization_windows


# ============================================================
# ベイズ最適化の目的関数
# ====================================================




def objective(
        ts, 
        optimize_days,
        pre_optlux, 
        on_time, 
        off_time, 
        back_time=8.0, 
        taux=None,
    #    models_cache=None
        ):
    """
    ベイズ最適化の目的関数。

    Parameters（全て連続値として受け取りベイズ最適化に渡す）
    ----------
    ts               : ステップサイズ（1〜100）
    optimize_days_cont: 最適化日数（1.0〜20.0 → 内部で整数に変換)
    pre_optlux       : 照明初期照度（150〜1500）
    on_time     : ON時刻
    off_time      : OFF時刻
    """
    # ---- 連続値 → 実際のパラメータに変換 ----
    ts_int           = max(1, int(round(ts)))
    #optimize_days    = max(1, int(round(optimize_days_cont))) # 四捨五入して整数化
    pre_optlux_val   = float(np.clip(pre_optlux, 150, 1500))

    on_time_max = _BED_MAX - 6.0  # = 18.5h
    """on_time  = on_time
    if off_time > _BED_MAX:
        off_time = _BED_MAX

    # off_time が bed_max を超えないようにクリップ
    off_time = min(off_time, _BED_MAX)

    # 最低6時間の照射時間を保証
    if off_time - on_time < 6.0:
        return -9999.0"""

    """print  (f"\n[試行] ts={ts_int}, days={optimize_days}, "
            f"pre_lux={pre_optlux_val:.0f}, "
            f"on={on_time:.2f}h, off={off_time:.2f}h")"""

    try:
        final_J, Each_J, goal_complete, schedule, worktime, Jth, goal_achieved_day, optimization_windows = run_single_optimization(
            ts            = ts_int,
            optimize_days = optimize_days,
            pre_optlux    = pre_optlux_val,
            on_time       = on_time,
            off_time      = off_time,
            back_time     = back_time,
            taux          = taux,
    #        models_cache = models_cache  # ← キャッシュを渡す
        )
    except Exception as e:
        import traceback
        print(f"  [エラー] {traceback.format_exc()}")
        print(f"  [エラー] {e}")
        return -9999.0

    #print(f"  → J={final_J[0]:.4f}, Each_J={np.round(Each_J[:,0], 4)}, 達成={goal_complete}")

    # ---- 結果を save_data.py で保存 ----
    tau_c_list     = taux #FIXED_PARAMS["taux"]
    delta_phi_list = [BACK_TIME] * len(tau_c_list)   # ← 実験のΔφに合わせて変更

    # scheduleをday×timestepに整形（近似：全日同じ形と仮定して分割）
    steps_per_day = int(worktime / 0.1)
    n_days_actual = len(schedule) // steps_per_day if steps_per_day > 0 else optimize_days
    schedule_2d = schedule[:n_days_actual * steps_per_day].reshape(n_days_actual, steps_per_day)

    time_start_h = min(start for start, end in optimization_windows)
    time_end_h   = time_start_h + worktime  # worktimeは3ウィンドウの合計

    """save_result(
        tau_c_list     = tau_c_list,
        delta_phi_list = delta_phi_list,
        schedule       = schedule_2d,
        cost_J         = final_J[0],
        Each_J         = Each_J,
        optimization_windows = optimization_windows,
        dt              = dt,
        save_dir       = SAVE_DIR,
    )"""

    # ---- 目的関数の値を返す ----
    """if not goal_complete:
        score =  -((np.sum(goal_achieved_day)) + (sum(Each_J[:, 0]))*5 + 100)  # 達成できなかった場合はペナルティを追加
    else:"""
    score = -(10 * np.sum(Each_J[:,0]))

    # 達成できた → 日数が短いほど良い（最大化問題なので符号反転）

    # ---- ログを直接保存 ----
    log_entry = {
    # ベイズ最適化の評価値
    "target": score,

    # 実験条件
    "back_time": back_time,
    "taux": taux,

    # 探索パラメータ
    "params": {
        "ts": ts_int,
        "optimize_days": optimize_days,
        "pre_optlux": pre_optlux_val,
        "on_time": on_time,
        "off_time": off_time,
    },

    # 評価結果
    "final_J": float(final_J[0]),
    "Each_J": np.asarray(Each_J[:, 0]).tolist(),
    "goal_complete": bool(goal_complete),
    "goal_achieved_day": np.asarray(goal_achieved_day).tolist(),

    # その他
    "optimization_windows": optimization_windows,
    "worktime": worktime,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    return score


# ============================================================
# ベイズ最適化の実行
# ============================================================
class JSONLogger:
    """バージョン3.x用の自前JSONロガー"""
    def __init__(self, path):
        self.path = path
        # ファイルを初期化
        with open(self.path, "w") as f:
            pass

    def update(self, event, instance):
        res = instance.res[-1]
        with open(self.path, "a") as f:
            f.write(json.dumps(res) + "\n")

def determine_optimize_days(
    ts,
    pre_optlux,
    on_time,
    off_time,
    back_time,
    taux,
    max_days=30,
):
    print("optimize_daysを決定中...")
    for days in range(1, max_days + 1):

        (
            final_J,
            Each_J,
            goal_complete,
            schedule,
            worktime,
            Jth,
            goal_achieved_day,
            optimization_windows,
            #J_history,
        ) = run_single_optimization(
            ts=ts,
            optimize_days=days,
            pre_optlux=pre_optlux,
            on_time=on_time,
            off_time=off_time,
            back_time=back_time,
            taux=taux
        )

        if np.all(goal_achieved_day < days):
            return days

    return max_days

def run_bayesian_optimization(back_time=None, taux=None, param_subset=None, save_dir=None):
    """ベイズ最適化を実行する。

    Parameters:
    - back_time: オプションのバック時間(Δφ)[h]。None の場合はグローバル BACK_TIME を使用。
    - taux: オプションのtaux値のリスト。None の場合はグローバル taux を使用。
    - param_subset: オプションのパラメータのサブセット。None の場合はすべてのパラメータを対象とする。
    - save_dir: オプションの保存ディレクトリ。None の場合は自動生成される。
    """
    # 外部から渡された場合はグローバルを更新
    """global BACK_TIME
    if back_time is not None:
        BACK_TIME = float(back_time)
    if taux is None:
        taux = [24.1]"""
    global BACK_TIME, SAVE_DIR, LOG_PATH
    
    if back_time is not None:
        BACK_TIME = float(back_time)
    if taux is None:
        taux = [24.1]
    
    # save_dir を自動生成（セッション識別子から）
    if save_dir is None:
        param_str = "_".join(param_subset) if param_subset else "all"
        tau_str = "_".join(f"{t:.2f}" for t in taux)
        save_dir = f"datasets/back{back_time}h_params{param_str}_tau{tau_str}"
    
    os.makedirs(save_dir, exist_ok=True)
    SAVE_DIR = save_dir
    LOG_PATH = os.path.join(save_dir, "bayes_opt_log.json")

    tracemalloc.start()  # ← 計測開始


    optimize_days = determine_optimize_days(
            ts=FIXED_DEFAULTS["ts"],
            pre_optlux=FIXED_DEFAULTS["pre_optlux"],
            on_time=FIXED_DEFAULTS["on_time"],
            off_time=FIXED_DEFAULTS["off_time"],
            back_time=back_time,
            taux=taux
        )

    """models_cache = initialize_models_for_optimization(
        taux=taux,
        back_time=back_time,
        pre_optlux=FIXED_DEFAULTS["pre_optlux"],
        on_time=FIXED_DEFAULTS["on_time"],
        off_time=FIXED_DEFAULTS["off_time"],
        optimize_days=optimize_days,
    )"""

    FIXED_DEFAULTS["optimize_days_cont"] = max(1, int(round(optimize_days))) # 四捨五入して整数化

    param_configs = {
        "ts":                 (1.0, 500.0),
        #"optimize_days_cont": (1.0, 30.0),
        "pre_optlux":         (150.0, 1500.0),
        "on_time":            (_WAKE_MIN, (_WAKE_MIN + _BED_MAX)/2),
        "off_time":           ((_WAKE_MIN + _BED_MAX)/2, OFF_TIME_MAX),
    }

    # param_subset で絞る
    if param_subset is not None:
        param_configs = {k: v for k, v in param_configs.items() if k in param_subset}
    

    all_results = {}
    
    # ここでは、各パラメータを個別に最適化するためのループを作成
    for param_name, bounds in param_configs.items():
        #fixed = {k: v for k, v in FIXED_DEFAULTS.items() if k != param_name}
        fixed = FIXED_DEFAULTS.copy()

        print(f"\n{'='*50}")
        print(f"back_time={back_time}h, 探索パラメータ: {param_name}")
        print(f"固定値: {fixed}")
        print(f"{'='*50}")

        def objective_single(**kwargs):
            params = dict(fixed)
            params.update(kwargs)
            return objective(
                ts                 = params["ts"],
                optimize_days = params["optimize_days_cont"],
                pre_optlux         = params["pre_optlux"],
                on_time            = params["on_time"],
                off_time           = params["off_time"],
                back_time          = back_time,
                taux               = taux,
            #    models_cache = models_cache  # ← キャッシュを渡す
            )

        pbounds = {param_name: bounds}
        """    def objective_with_backtime(**kwargs):
                return objective(**kwargs, back_time=back_time)  # ← back_timeを渡す"""

        optimizer = BayesianOptimization(
            f           = objective_single,
            pbounds     = pbounds,
            random_state= 48, # 乱数シード（再現性のため）
            verbose     = 2, # ログの出力レベル。0は静か、1は重要ポイントのみ、2は全ステップ出力
        )

        # 最適化実行
        optimizer.maximize(
            init_points = N_INIT_POINTS,
            n_iter      = N_ITER,
        )

        all_results[param_name] = optimizer.max
        print(f"[{param_name}] 最良値={optimizer.max['params'][param_name]:.4f}, "
              f"score={optimizer.max['target']:.4f}")
    # 最後にメモリ状況を確認
    snapshot = tracemalloc.take_snapshot()
    stats = snapshot.statistics('lineno')
    print("\n[メモリ使用量 上位5件]")
    for stat in stats[:5]:
        print(f"  {stat}")

    # ---- 結果サマリー ----
    # 探索しなかったパラメータは固定値で埋める
    best_params = dict(FIXED_DEFAULTS)
    best_params.update({
        name: result["params"][name]
        for name, result in all_results.items()
    })

    best_ts = int(round(best_params["ts"]))
    best_days = optimize_days
    best_pre_optlux = best_params["pre_optlux"]
    """best_ts = FIXED_DEFAULTS["ts"]
    best_days = FIXED_DEFAULTS["optimize_days_cont"]
    best_pre_optlux = FIXED_DEFAULTS["pre_optlux"]"""

    best_on_time = best_params["on_time"]
    best_off_time = best_params["off_time"]
    """best = optimizer.max # ベストなパラメータと目的関数値の辞書
    best_ts           = int(round(best["params"]["ts"]))
    best_days         = int(round(best["params"]["optimize_days_cont"]))
    best_pre_optlux   = best["params"]["pre_optlux"]
    best_on_time      = best["params"]["on_time"]
    best_off_time     = best["params"]["off_time"]"""

    print("\n" + "="*50)
    print("【最適化結果】")
    print(f"  ステップサイズ  : {best_ts}")
    print(f"  最適化日数      : {best_days} 日")
    print(f"  初期照度        : {best_pre_optlux:.0f} lux")
    print(f"  ON時刻          : {best_on_time:.2f} h")
    print(f"  OFF時刻         : {best_off_time:.2f} h")
    #print(f"  目的関数値      : {best['target']:.4f}")
    print("="*50)

    # 結果をJSONに保存
    result = {
        "timestamp":    datetime.now().isoformat(),
        "best_params": {
            "ts":           best_ts,
            "optimize_days":best_days,
            "pre_optlux":   best_pre_optlux,
            "on_time":      best_on_time,
            "off_time":     best_off_time,
        },
        #"best_target": best["target"], #最適化日数
        "J_threshold": J_THRESHOLD,
    }

    tau_str = "_".join(f"{t:.2f}" for t in taux)

    fname = os.path.join(
        SAVE_DIR,
        f"best_params_tau{tau_str}_back{back_time:.1f}.json"
    )

    with open(fname, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"最良パラメータを {fname} に保存しました。")

    return all_results


if __name__ == "__main__":

    taux = [23.8]

    final_J, Each_J, goal_complete, schedule, worktime, \
    Jth, goal_achieved_day, optimization_windows = run_single_optimization(
        ts=57,
        optimize_days=11,
        pre_optlux=1000,
        on_time=12.0,
        off_time=23.0,
        back_time=12.0,
        taux=taux,
    )
    print("final_J:", final_J[0])
    print("goal_complete:", goal_complete)
    print("goal_achieved_day:", goal_achieved_day)

    #run_bayesian_optimization(back_time=None, taux=None)
