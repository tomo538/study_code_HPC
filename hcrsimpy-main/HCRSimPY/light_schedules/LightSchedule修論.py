"""
このPythonモジュールには、照明レベルをルクス単位で時間（時間）の関数として与える照明スケジュールを作成する関数が含まれています。

概日リズムモデルのシミュレーション入力として使用されます。

一般的なスケジュールに加え、カスタムデータ駆動スケジュールもいくつか含まれています。

"""
from __future__ import division
from __future__ import print_function

from builtins import map
from builtins import object
from builtins import range
from builtins import zip
from math import fmod

import numpy as np
import pandas as pd
import pylab as plt
import scipy as sp
from numba import jit
from scipy import interpolate  
import random as rd

pd.options.mode.chained_assignment = None  # default='warn'


def cal_days_diff(a, b):
    """2つの日付間のカレンダー日数を取得します"""
    A = a.replace(hour=0, minute=0, second=0, microsecond=0)
    B = b.replace(hour=0, minute=0, second=0, microsecond=0)
    return (A - B).days


@jit(nopython=True)
def interpolateLinear(t, xvals, yvals):
    """光関数の線形補間をより高速に行うためのメソッドを実装する"""

    if (t >= xvals[-1]):
        return (0.0)
    if (t <= xvals[0]):
        t += 24.0

    i = np.searchsorted(xvals, t) - 1
    ans = (yvals[i + 1] - yvals[i]) / \
          ((xvals[i + 1] - xvals[i]) * (t - xvals[i])) + yvals[i]
    return (ans)


@jit(nopython=True)
def interpolateLinearExt(t, xvals, yvals):
    """光関数の線形補間をより高速に取得するメソッドを実装します。ただし、満日ではない日は除外します。"""
    i = np.searchsorted(xvals, t) - 1
    ans = (yvals[i + 1] - yvals[i]) / \
          ((xvals[i + 1] - xvals[i]) * (t - xvals[i])) + yvals[i]
    return (ans)


def parse_dt(date, time):
    strDate = date + ' ' + time
    return pd.to_datetime(strDate, format='%m/%d/%Y %I:%M %p')


@jit(nopython=True)
def LightLog(lightlevel, threshold=1.0):
    """光レベルのlog10をとりますが、0を0にマッピングし、負の数にはマッピングしません。"""
    if (lightlevel < threshold):
        return (0.0)
    if (lightlevel >= threshold):
        return (np.log10(lightlevel))


# 目標達成を判定する間隔（ステップ数）。1 = 0.1時間ごと、10 = 1時間ごと（変更前）
J_SAMPLE_STEP = 1

def J_calc_for_everyhour(models, opt, tf_idx, t0_idx, Jth, dt):
    """コスト関数Jの個々のモデルを計算する"""
    # 初期化
    sample_x = models[0].results[tf_idx:t0_idx:-J_SAMPLE_STEP, 0]
    J = np.zeros(len(sample_x))
    squared_error = np.zeros((len(models), len(sample_x)))

    for i, model in enumerate(models):
        # 各モデルの結果から最終状態を取得
        x  = model.results[tf_idx:t0_idx:-J_SAMPLE_STEP, 0] # [tf,tf-J_SAMPLE_STEP,...,t0]の逆順のx配列
        xc = model.results[tf_idx:t0_idx:-J_SAMPLE_STEP, 1]
        #print(f"Model {i+1} final state: x={x_tf}, xc={xc_tf}")  # デバッグ用に追加
        #print(f"Model {i+1} target state: x={opt[i][0]}, xc={opt[i][1]}")  # デバッグ用に追加
        steps_per_day = len(opt[i]) # 目標値の1日の点の数（0.1時間ごとなら240）
        Jth_min = np.array([ # Jthの中で、時刻jに対応する値の小さい方を取る
            min(Jth[i][(tf_idx - J_SAMPLE_STEP*j) % steps_per_day])
            for j in range(len(sample_x))
        ])
        # shape: (24,) ← 各時刻jのJthの小さい方
        # 目標値との誤差の二乗和を計算
        for j in range(len(sample_x)): # sample_xはtfからt0までのxの値の配列
            # 実際の時刻インデックス
            t_idx = tf_idx - J_SAMPLE_STEP * j
            # 時刻（時間単位）
            t_hour = (t_idx * dt) % 24
            # 目標値・Jthのインデックス（1日の中で何ステップ目か）
            jth_idx = t_idx % steps_per_day
            squared_error[i, j] = np.sqrt(pow((x[j] - opt[i][jth_idx, 0]),2) + pow((xc[j] - opt[i][jth_idx, 1]),2))
            # squrded_errorのshapeは (人数, 最適化期間の数) 逆順
            # print(f"Each J = {squared_error[i, j]}    Jth = {Jth[i]}") # デバッグ用に追加
            J[j] += squared_error[i,j] 
        # goal_achievedの判定
        model.goal_achieved = squared_error[i] < Jth_min

    return (J, squared_error)



# 卒論までのver。改訂したらもういらないか？
def J_calc(models, opt, tf_idx, t0_idx, Jth, dt):
    """コスト関数Jの個々のモデルを計算する"""
    J = 0
    squared_error = np.zeros(len(models))
    for i, model in enumerate(models):
        # 各モデルの結果から最終状態を取得
        x_tf  = model.results[tf_idx, 0]
        xc_tf = model.results[tf_idx, 1]
        #print(f"Model {i+1} final state: x={x_tf}, xc={xc_tf}")  # デバッグ用に追加
        #print(f"Model {i+1} target state: x={opt[i][0]}, xc={opt[i][1]}")  # デバッグ用に追加
        # 目標値との誤差の二乗和を計算
        squared_error[i] = np.sqrt(pow((x_tf - opt[i][0]),2) + pow((xc_tf - opt[i][1]),2))
        print(f"Each J = {squared_error[i]}    Jth = {Jth[i]}") # デバッグ用に追加
        if squared_error[i] < min(Jth[i][0], Jth[i][1]):  # 目標達成フラグを更新
            model.goal_achieved = True  # 目標達成フラグを更新
        else:
            model.goal_achieved = False
        J += squared_error[i]

    return (J, squared_error)




# 後期追加部分以下より
def apply_optimized_intensities_to_schedule_t_j(
        optimize_days, t0_idx, tf_idx, dt, office_time,
        into_office, leave_office, lunch, lunch_fin,
        t_j, pre_optlux, i, updated_schedule
    ):
    """
    最適化された明るさの配列(t_j)を、ベーススケジュールに反映させる。
    準備期間・最適化期間後や、指定された保護期間は上書きしない。
    """
    for day in range(optimize_days):
        # 最適化期間内のオフィス時間（昼食時間を除く）のみを暗期(0)で一旦リセット
        day_start_idx = t0_idx + int(day * 24 / dt)
        office_start_idx = day_start_idx + int(into_office / dt)
        office_end_idx = day_start_idx + int(leave_office / dt)
        lunch_start_idx = day_start_idx + int(lunch / dt)
        lunch_end_idx = day_start_idx + int(lunch_fin / dt)
    
        # オフィス時間の前半（昼食前）
        updated_schedule[office_start_idx:lunch_start_idx] = 0.0
        # オフィス時間の後半（昼食後）
        updated_schedule[lunch_end_idx:office_end_idx] = 0.0
        # オフィス時間を考えない上書き
        # 最適化期間内のオフィス時間（昼食時間を除く）のみをpre_optluxで上書き

        """
        for j in range(0, len(t_j), 2):
            updated_schedule[t_j[j]:t_j[j+1]] = pre_optlux
        """
        
        # 2区間だけpre_optluxで上書き
        allowed_ranges = [
            (office_start_idx, lunch_start_idx),
            (lunch_end_idx, office_end_idx)
        ]

        for j in range(0, len(t_j), 2):
            start_idx = t_j[j]
            end_idx = t_j[j+1] if j+1 < len(t_j) else tf_idx
            for rng_start, rng_end in allowed_ranges:
                s = max(start_idx, rng_start)
                e = min(end_idx, rng_end)
                if s < e:
                    updated_schedule[s:e] = pre_optlux

def apply_optimized_intensities_to_schedule(
        base_schedule, l_j, dt, dt_used,
        lunch_times, office_times,
        pre_period, optimize_days, person_windows, include_weekends
    ):
    """
    最適化された明るさの配列(l_j)を、ベーススケジュールに反映させる。
    optimization_windows: [(start_h,end_h), ...] を与えれば、そのウィンドウ内のみ上書きする。
    include_weekends: True にすれば土日も最適化対象にする（デフォルトは False）。
    """
    optimized_part = np.zeros_like(base_schedule) # zeros_likeで要素だけ0のスケジュールを作成
    filled_mask = np.zeros_like(base_schedule, dtype=bool) #　変更可能な部分をあとでTrueにする
    steps_per_hour = int(dt_used/dt)

    for i in range(len(l_j)):
        start_idx = int(l_j[i, 0])
        intensity = l_j[i, 1]
        end_idx = start_idx + steps_per_hour
        if end_idx > len(optimized_part):
            end_idx = len(optimized_part)
        if start_idx < end_idx:
            optimized_part[start_idx:end_idx] = intensity
            filled_mask[start_idx:end_idx] = True   # ← ここで「候補位置」をマーク

    new_schedule = base_schedule.copy() # ベーススケジュールをコピーして、これを上書きしていく

    # 最適化期間の絶対時間(h)
    pre_period_end_h = pre_period * 24.0
    opt_period_end_h = (pre_period + optimize_days) * 24.0

    for idx in range(len(new_schedule)):
        current_abs_hour = idx * dt

        # 最適化期間外は無視
        if not (pre_period_end_h <= current_abs_hour < opt_period_end_h):
            continue

        # 候補が無ければスキップ（これで optimized_part が意図しない時間に適用されるのを防ぐ）
        if not filled_mask[idx]:
            continue

        time_in_day = current_abs_hour % 24.0
        day_index = int(current_abs_hour // 24) - pre_period
        day_of_week = day_index % 7

        # 昼休み・勤務ウィンドウ情報
        lunch_start, lunch_end = lunch_times
        office_start, office_end = office_times

        # person_windows が与えられた場合は、そのウィンドウとオフィス時間の
        # 交差を取り、オフィス内の実際の滞在区間のみを最適化対象とする。
        if person_windows is None:
            windows = [(office_start, office_end)]
        else: # person_windows とオフィス時間の交差を取る
            windows = person_windows

        # 曜日制約（オプション）
        if (include_weekends) and (day_of_week >= 5):
            continue

        """# 指定ウィンドウ内かを判定
        in_windows = False
        for (ws, we) in windows:
            if ws <= time_in_day < we:
                in_windows = True
                break"""
        in_windows = False
        for (ws, we) in windows:
            ws_f = float(ws) % 24.0
            we_f = float(we) % 24.0
            # 普通のケース（終了が24以下で開始<終了）
            if (we <= 24.0 and ws < we):
                if ws <= time_in_day < we:
                    in_windows = True
                    break
            else:
                # wrap-around（例: ws=19, we=26 -> 翌日の 0..2 を含む）
                if time_in_day >= ws_f or time_in_day < we_f:
                    in_windows = True
                    break

        should_optimize_this_hour = in_windows and not (lunch_start <= time_in_day < lunch_end)

        if should_optimize_this_hour:
            new_schedule[idx] = optimized_part[idx]

    return new_schedule
#後期追加ここまで




def apply_optimized_intensities_to_schedule_office(
        base_schedule, l_j, dt,
        lunch_times, office_times,
        pre_period, optimize_days # ★ 引数に optimize_days を追加
    ):
    """
    最適化された明るさの配列(l_j)を、ベーススケジュールに反映させる（最終版）。
    準備期間・最適化期間後や、指定された保護期間は上書きしない。
    """
    # --- Step 1: 「理想の」最適化スケジュールを作成 ---
    optimized_part = np.zeros_like(base_schedule)
    steps_per_hour = int(1.0 / dt)

    for i in range(len(l_j)):
        start_idx = int(l_j[i, 0])
        intensity = l_j[i, 1]
        end_idx = start_idx + steps_per_hour
        if end_idx > len(optimized_part):
            end_idx = len(optimized_part)
        if start_idx < end_idx:
            optimized_part[start_idx:end_idx] = intensity

    # --- Step 2: ベーススケジュールを元に、保護しつつ上書き ---
    new_schedule = base_schedule.copy()
    
    # スケジュールの全時間ステップをループ
    for idx in range(len(new_schedule)):
        
        # 1. 現在のインデックスを絶対時間に変換
        current_abs_hour = idx * dt
        
        # --- ★★★ ここからが修正箇所 ★★★ ---
        
        # 2. 準備期間と最適化期間の開始・終了時刻を定義
        pre_period_end_h = pre_period * 24.0
        opt_period_end_h = (pre_period + optimize_days) * 24.0
        
        # 3. 「現在は最適化期間内か？」を判定
        is_in_opt_period = (pre_period_end_h <= current_abs_hour < opt_period_end_h)
        
        # 4. もし最適化期間「外」なら、何もせずに次のステップへ
        if not is_in_opt_period:
            continue # この時間ステップでは上書きしない

        # --- 最適化期間内である場合のみ、以降の判定を行う ---
        
        # 時刻と曜日の計算
        time_in_day = current_abs_hour % 24
        day_index = int(current_abs_hour // 24) - pre_period
        day_of_week = day_index % 7
        
        # 各時間帯の情報を取得
        lunch_start, lunch_end = lunch_times
        office_start, office_end = office_times
        
        # 最適化対象は「平日のオフィス滞在中（昼休み除く）」
        should_optimize_this_hour = (day_of_week < 5) and \
                                    (office_start <= time_in_day < office_end) and \
                                    (not (lunch_start <= time_in_day < lunch_end))

        # --- もし上書き対象「である」なら、理想スケジュールの値で上書き ---
        if should_optimize_this_hour:
            new_schedule[idx] = optimized_part[idx]
    return new_schedule

def RegularLight(t, Intensity, PP, period):
    """基本的な照明スケジュールを定義します。"""
    val = 0.5 * np.tanh(100 * (fmod(t, period))) - 0.5 * \
        np.tanh(100 * (fmod(t, period) - PP))
    return (Intensity * val)

"つくった関数"
def LuminusPreOptimised(t, homelux, pre_optlux, t0_idx, tf_idx, opt_t, dt, 
        Outside_lux, train_lux, dining_lux, office_lux,
        wake, go_out_home, into_office, lunch, lunch_fin, leave_office, into_home, bedtime, 
        wake_holi, go_out_home_holi, into_home_holi, bedtime_holi, include_weekends,
        on_time=None, off_time=None):
    """
    各個人の生活リズムや好みに基づいて、1週ぶんの照明スケジュールを自由に構築し、
    スケジュールを初期化する。
    --必要な照度--
    睡眠時      (照度:0)
    制御外(家)  (照度:家の固定値)
    制御外(不定)(照度:ランダム)
    制御光下(社)(照度:最)
    休日(土日)、平日(月～金)によって、スケジュールを変える。
    """
    t_orig = t
    t_alta = t
    # 準備期間用に時刻をシフトする（ただし最適化判定は元の時刻で行う）
    if t_alta < t0_idx*dt:
        t_alta += 24 - opt_t
    day_of_week = int(t_alta // 24) % 7
    time_in_day = t_alta % 24
    # 最適化期間判定は元時刻 t を基準に行う（最適化期間全体で on/off を有効にするため）
    optdays_or_not = (t_orig >= t0_idx*dt) and (t_orig < tf_idx*dt)

    # 平日と休日のスケジュールを分ける
    if include_weekends and day_of_week >= 5:  # 土日のスケジュール
        # 睡眠時の判定
        if bedtime_holi > 24:
            bedtime_holi_alta = bedtime_holi - 24  # 24時間を超える場合は調整
            if bedtime_holi_alta <= time_in_day < wake_holi:     # 睡眠時
                return 0  # 照度0
        elif    (time_in_day >= bedtime_holi) or \
                (time_in_day < wake_holi):     # 睡眠時
            return 0
        
        # 在宅時の判定
        if bedtime_holi > 24:
            if  (wake_holi <= time_in_day < go_out_home_holi) or \
                (into_home_holi <= time_in_day) or \
                (time_in_day < bedtime_holi_alta):        # 在宅の判定 10～400lux程度。
                if not optdays_or_not: # 最適化期間外の場合
                    return homelux  # 家の照度
                elif (on_time is not None) and (off_time is not None):
                    ws_f = float(on_time) % 24.0
                    we_f = float(off_time) % 24.0
                    if ws_f < we_f: # 終了が24以下で開始<終了
                        in_window = (ws_f <= time_in_day < we_f)
                    elif we_f <= ws_f: # 終了が24以下で開始>終了
                        in_window = (ws_f <= time_in_day or time_in_day < we_f)
                    return pre_optlux if in_window else homelux
                return homelux  # 家の照度
        elif    (wake_holi <= time_in_day < go_out_home_holi) or \
                (into_home_holi <= time_in_day < bedtime_holi):        # 在宅の判定 10～400lux程度。
            if not optdays_or_not: # 最適化期間外の場合
                return homelux  # 家の照度
            if (on_time is not None) and (off_time is not None):
                ws_f = float(on_time) % 24.0
                we_f = float(off_time) % 24.0
                if ws_f < we_f:
                    in_window = (ws_f <= time_in_day < we_f)
                elif ws_f > we_f:
                    in_window = (time_in_day >= ws_f or time_in_day < we_f)
                return pre_optlux if in_window else homelux
            return homelux  # 家の照度
        
        # 外出時の判定
        if (go_out_home_holi <= time_in_day < into_home_holi):   # 外にいるとき　ランダムな照度を得る
            # 照度はその時間帯に合った外の明るさとする
            
            digit = rd.randint(0,4)                 # 照度の桁(1～4)
            num   = round(rd.randint(1.0, 10.0), 2) # 照度の値(1.0～10.0)
            return ((10**digit) * num)
            
            #elif =="opt": # 最適化制御を受けられる時間帯   社畜タイムはなし
            #    model.lightschedule[t] = pre_optlux

    #else: # 平日のスケジュール
    # 就寝が24時以降の場合
    if bedtime > 24:
        # 睡眠時の判定
        bedtime_alta = bedtime - 24  # 24時間を超える場合は調整
        if  (bedtime_alta <= time_in_day < wake):     # 睡眠時
            return 0  # 照度0
    
    # 在宅時の判定
        if  (wake <= time_in_day < go_out_home) or \
            (into_home <= time_in_day) or \
            (time_in_day < bedtime_alta):        # 家にいるとき。10～400lux程度。
            if not optdays_or_not: # 最適化期間外の場合
                return homelux  # 家の照度
            elif (on_time is not None) and (off_time is not None):# 最適化期間内の場合
                ws_f = float(on_time) % 24.0
                we_f = float(off_time) % 24.0
                if ws_f < we_f:
                    in_window = (ws_f <= time_in_day < we_f)
                elif ws_f > we_f:
                    in_window = (time_in_day >= ws_f or time_in_day < we_f)
                return pre_optlux if in_window else homelux
    
    # 就寝が24時以内の場合
    elif bedtime <= 24:
        if  (bedtime <= time_in_day or time_in_day < wake):     # 睡眠時
            return 0  # 照度0
        
        # 在宅の判定 
        if (wake <= time_in_day < go_out_home) or \
            (into_home <= time_in_day < bedtime):
            if not optdays_or_not: # 最適化期間外の場合
                    return homelux  # 家の照度
            if (on_time is not None) and (off_time is not None):
                ws_f = float(on_time) % 24.0
                we_f = float(off_time) % 24.0
                if ws_f < we_f:
                    in_window = (ws_f <= time_in_day < we_f)
                elif ws_f > we_f:
                    in_window = (time_in_day >= ws_f or time_in_day < we_f)

                return pre_optlux if in_window else homelux
    
    # 外出時の判定
    if  (go_out_home <= time_in_day < into_office):
        if go_out_home <= time_in_day <= go_out_home + 0.2 or into_office - 0.2 <= time_in_day <= into_office:
            brightness = Outside_lux[int(time_in_day/dt)]
        else:
            brightness = train_lux # 通勤時間帯の照度
        return brightness

    if  (lunch <= time_in_day < lunch_fin): # 昼休みの判定　外にいるとき　ランダムな照度を得る
        if lunch <= time_in_day <= lunch + 0.1 or lunch_fin - 0.1<= time_in_day <= lunch_fin:
            brightness = Outside_lux[int(time_in_day/dt)]
        else:
            brightness = dining_lux # 通勤時間帯の照度
        return brightness

    if  (leave_office <= time_in_day < into_home):   # 外出時　ランダムな照度を得る
        if leave_office <= time_in_day <= leave_office + 0.2 or into_home - 0.2 <= time_in_day <= into_home:
            brightness = Outside_lux[int(time_in_day/dt)]
        else:
            brightness = train_lux # 通勤時間帯の照度
        return brightness
    
    # オフィス時間の判定（昼休みを除く）
    if    (into_office <= time_in_day < lunch) or \
            (lunch_fin <= time_in_day < leave_office): # 最適化制御を受けられる時間帯
        # on_time/off_time が指定されている場合は、その区間内のみ pre_optlux を返す
        if not optdays_or_not: # 最適化期間外の場合
            return office_lux  # オフィスの照度
        if (on_time is not None) and (off_time is not None):
            # wrap-around（例: on=20, off=26 -> 20..24 と 0..2 を含む）に対応
            ws_f = float(on_time) % 24.0
            we_f = float(off_time) % 24.0
            if ws_f < we_f:
                in_window = (ws_f <= time_in_day < we_f)
            elif ws_f > we_f:
                in_window = (time_in_day >= ws_f or time_in_day < we_f)
            else:
                in_window = True
            return pre_optlux if in_window else office_lux
        else:
            # on_time/off_time が指定されていない場合は最適化期間中のオフィス時間全体で適用
            return pre_optlux
    return 0

def LuminusPreOptimised_initial(t, homelux, pre_optlux, t0_idx, tf_idx, opt_t, dt, 
        Outside_lux, train_lux, dining_lux,
        wake, go_out_home, into_office, lunch, lunch_fin, leave_office, into_home, bedtime, 
        wake_holi, go_out_home_holi, into_home_holi, bedtime_holi,
        office_lux=150, on_time=None, off_time=None):
    """
    各個人の生活リズムや好みに基づいて、1週ぶんの照明スケジュールを自由に構築し、
    スケジュールを初期化する。
    --必要な照度--
    睡眠時      (照度:0)
    制御外(家)  (照度:家の固定値)
    制御外(不定)(照度:ランダム)
    制御光下(社)(照度:最)
    休日(土日)、平日(月～金)によって、スケジュールを変える。
    """
    t_alta = t
    """体内時計の目標値、初期値用なので、目標時刻分はずらさない
    if t_alta < t0_idx*dt:
        t_alta += 24 - opt_t # opt_t時間、tをずらすことで準備期間中のスケジュールにする
        day_of_week = int((t_alta - (opt_t)) // 24) % 7
    else:
        day_of_week = int(t_alta // 24) % 7"""
    time_in_day = t_alta % 24

    """休日と平日でスケジュールを分けない
    # 平日と休日のスケジュールを分ける
    if day_of_week >= 5:  # 土日のスケジュール
        # 睡眠時の判定
        if bedtime_holi > 24:
            bedtime_holi_alta = bedtime_holi - 24  # 24時間を超える場合は調整
            if bedtime_holi_alta <= time_in_day < wake_holi:     # 睡眠時
                return 0  # 照度0
        elif    (time_in_day >= bedtime_holi) or \
                (time_in_day < wake_holi):     # 睡眠時
            return 0
        
        # 在宅時の判定
        if bedtime_holi > 24:
            if  (wake_holi <= time_in_day < go_out_home_holi) or \
                (into_home_holi <= time_in_day) or \
                (time_in_day < bedtime_holi_alta):        # 家にいるとき。10～400lux程度。
                if (on_time is not None) and (off_time is not None):
                    ws_f = float(on_time) % 24.0
                    we_f = float(off_time) % 24.0
                    if (off_time - on_time) >= 24.0:
                        in_window = True
                    elif ws_f < we_f:
                        in_window = (ws_f <= time_in_day < we_f)
                    elif ws_f > we_f:
                        in_window = (time_in_day >= ws_f or time_in_day < we_f)
                    else:
                        in_window = True
                    return homelux if in_window else 0
                return homelux  # 家の照度
        elif    (wake_holi <= time_in_day < go_out_home_holi) or \
                (into_home_holi <= time_in_day < bedtime_holi):        # 家にいるとき。10～400lux程度。
            if (on_time is not None) and (off_time is not None):
                ws_f = float(on_time) % 24.0
                we_f = float(off_time) % 24.0
                if (off_time - on_time) >= 24.0:
                    in_window = True
                elif ws_f < we_f:
                    in_window = (ws_f <= time_in_day < we_f)
                elif ws_f > we_f:
                    in_window = (time_in_day >= ws_f or time_in_day < we_f)
                else:
                    in_window = True
                return homelux if in_window else 0
            return homelux  # 家の照度
        
        # 外出時の判定
        if (go_out_home_holi <= time_in_day < into_home_holi):   # 外にいるとき　ランダムな照度を得る
            digit = rd.randint(0,4)                 # 照度の桁(1～4)
            num   = round(rd.randint(1.0, 10.0), 2) # 照度の値(1.0～10.0)
            return ((10**digit) * num)

        
        #elif =="opt": # 最適化制御を受けられる時間帯   社畜タイムはなし
        #    model.lightschedule[t] = pre_optlux


    else: # 平日のスケジュール
        # 睡眠時の判定"""
    if bedtime > 24:
        bedtime_alta = bedtime - 24  # 24時間を超える場合は調整
        if  (bedtime_alta <= time_in_day < wake):     # 睡眠時
            return 0  # 照度0
    elif    (time_in_day >= bedtime) or \
            (time_in_day < wake):     # 睡眠時
        return 0  # 照度0

    
    if bedtime > 24: # 在宅時の判定
        if  (wake <= time_in_day < go_out_home) or \
            (into_home <= time_in_day) or \
            (time_in_day < bedtime_alta):        # 家にいるとき。10～400lux程度。
            """if (on_time is not None) and (off_time is not None):
                ws_f = float(on_time) % 24.0 # 例えば on_time=19.5 -> ws_f=19.5, off_time=26 -> we_f=2.0 として、24時間表記に丸める
                we_f = float(off_time) % 24.0 # これで、on_time と off_time がどちらも 0..24 の範囲に入るようになる
                if (off_time - on_time) >= 24.0: #
                    in_window = True
                elif ws_f < we_f: # 普通のケース（就寝が24時以下で開始<終了）
                    in_window = (ws_f <= time_in_day < we_f)
                elif ws_f > we_f: # 日を跨ぐケース(就寝が24時を超える)
                    in_window = (time_in_day >= ws_f or time_in_day < we_f)
                else:
                    in_window = True
                return homelux if in_window else 0"""
            return homelux  # 家の照度
    elif    (wake <= time_in_day < go_out_home) or \
            (into_home <= time_in_day < bedtime):        # 家にいるとき。10～400lux程度。
        """if (on_time is not None) and (off_time is not None):
            ws_f = float(on_time) % 24.0
            we_f = float(off_time) % 24.0
            if (off_time - on_time) >= 24.0:
                in_window = True
            elif ws_f < we_f:
                in_window = (ws_f <= time_in_day < we_f)
            elif ws_f > we_f:
                in_window = (time_in_day >= ws_f or time_in_day < we_f)
            else:
                in_window = True
            return homelux if in_window else 0"""
        return homelux  # 家の照度
    
    
    
    if  (go_out_home <= time_in_day < into_office): # 外出時の判定
        if go_out_home <= time_in_day <= go_out_home + 0.2 or into_office - 0.2 <= time_in_day <= into_office:
            brightness = Outside_lux[int(time_in_day/dt)]
        else:
            brightness = train_lux # 通勤時間帯の照度
        return brightness

    if  (lunch <= time_in_day < lunch_fin):
        brightness = dining_lux
        return brightness

    if  (leave_office <= time_in_day < into_home):   # 外にいるとき　ランダムな照度を得る
        if leave_office <= time_in_day <= leave_office + 0.2 or into_home - 0.2 <= time_in_day <= into_home:
            brightness = Outside_lux[int(time_in_day/dt)]
        else:
            brightness = train_lux # 通勤時間帯の照度
        return brightness

        """# 外出時の判定
        if  (go_out_home <= time_in_day < into_office) or \
            (lunch <= time_in_day < lunch_fin) or \
            (leave_office <= time_in_day < into_home):   # 外にいるときランダムな照度を得る
            digit = rd.randint(0,3)                 # 照度の桁(1～3)
            num   = round(rd.randint(1.0, 10.0), 1) # 照度の値(1.0～10.0)
            return (num * (10**digit))"""
    
    # 最適化制御を受けられる時間帯の判定
    elif    (into_office <= time_in_day < lunch) or \
            (lunch_fin <= time_in_day < leave_office): # オフィス時の判定
        """# on_time/off_time が指定されている場合は、その区間内だけ pre_optlux を返す
        if (on_time is not None) and (off_time is not None):
            ws_f = float(on_time) % 24.0
            we_f = float(off_time) % 24.0
            if (off_time - on_time) >= 24.0:
                in_window = True
            elif ws_f < we_f:
                in_window = (ws_f <= time_in_day < we_f)
            elif ws_f > we_f:
                in_window = (time_in_day >= ws_f or time_in_day < we_f)
            else:
                in_window = True
            return pre_optlux if in_window else office_lux"""

        # 指定なし（後方互換）
        return office_lux

    return 0

def RegularLightSimple(t, wakeUp, workday, opt_t, Intensity):
    """指定された照明強度、起床時刻、アクティブ期間の長さ（非スリープ期間）で、基本的な照明スケジュールを定義します。

    このスケジュールは毎日自動的に繰り返されるため、毎日同じスケジュールになります.....
    """
    # tはself.tsの各時間。sには起床後の時間が格納される。
    s = fmod(t, 24.0) - (wakeUp) # fmod() 2つの浮動小数点数を引数として受け取り、1つ目の引数を2つ目の引数で割った余りを返す関数。0.0 から 24.0 の範囲に変換

    if (s < 0):
        s += 24.0

    val = 0.5 * np.tanh(100 * (s)) - 0.5 * np.tanh(100 * (s - workday)) 
    # このvalはwakeUp時～workDay時間点灯し、消灯、という矩形波を描く。
    return (Intensity * val) 
    #その値がIntensity（光の最大強度）に乗算されることで、その時点の実際の光の強さが決定されます。

def ShiftWorkLight(t, dayson=5, daysoff=2):
    """夜勤労働者をシミュレートします。dayson日間夜勤を行い、その後、
    dayoff日間通常の勤務日を経て、通常のスケジュールに戻ると仮定します。
    ShiftWorkLight(t, dayson=5, daysoff=2)
    """

    t = fmod(t, (dayson + daysoff) * 24)  # make it repeat
    if (t <= 24 * dayson):

        return (
            RegularLightSimple(
                t,
                Intensity=150.0,
                wakeUp=16.0,
                workday=16.0))

    else:
        return (
            RegularLightSimple(
                t,
                Intensity=250.0,
                wakeUp=9.0,
                workday=16.0))


def SocialJetLag(
        t,
        weekdayWake=7.0,
        weekdayBed=24.0,
        weekendWake=11.0,
        weekendBed=2.0):
    """ソーシャルジェットラグのスケジュールをシミュレートします。 """

    t = fmod(t, (7) * 24)  # 毎週繰り返す
    if (t <= 24 * 5):
        # 月曜日から木曜日
        duration = fmod(weekdayBed - weekdayWake, 24.0)
        if duration < 0.0:
            duration += 24.0
        return (
            RegularLightSimple(
                t,
                Intensity=150.0,
                wakeUp=weekdayWake,
                workday=duration))
    if (t > 24 * 5 and t <= 24 * 7):
        # 金曜日、夜更かし
        duration = fmod(weekendBed - weekendWake, 24.0)
        if duration < 0.0:
            duration += 24.0
        return (
            RegularLightSimple(
                t,
                Intensity=250.0,
                wakeUp=weekendWake,
                workday=duration))


def SlamShift(t, shift=8.0, intensity=150.0, beforeDays=10):
    """照明スケジュールの突然の変更をシミュレートする"""

    t = fmod(t, 40 * 24)  # 40日ごとに繰り返す

    if (t <= 24 * beforeDays):
        return (RegularLightSimple(t, intensity, wakeUp=8.0, workday=16.0))
    else:
        newVal = fmod(8.0 + shift, 24.0)
        if (newVal < 0):
            newVal += 24.0
        return (RegularLightSimple(t, intensity, wakeUp=newVal, workday=16.0))


def OneDayShift(t, pulse=23.0, wakeUp=8.0, workday=16.0, shift=8.0):
    t = fmod(t, 40 * 24)

    beforeDays = 10.0

    if (t < 24 * beforeDays - 3 * 24.0):
        return (RegularLightSimple(t, 150.0, wakeUp=wakeUp, workday=workday))

    if ((t >= 24 * beforeDays - 3 * 24.0) and (t <= 24 * beforeDays)):
        # 調整日には明るい光を1時間追加します
        pulse += 24 * beforeDays
        Light = RegularLightSimple(t, 150.0, wakeUp=wakeUp, workday=workday)
        Light += 10000.0 * (0.5 * np.tanh(100 * (t - pulse + 72.0)) -
                            0.5 * np.tanh(100 * (t - 1.0 - pulse + 72.0)))
        Light += 10000.0 * (0.5 * np.tanh(100 * (t - pulse + 48.0)) -
                            0.5 * np.tanh(100 * (t - 1.0 - pulse + 48.0)))
        Light += 10000.0 * (0.5 * np.tanh(100 * (t - pulse + 24.0)) -
                            0.5 * np.tanh(100 * (t - 1.0 - pulse + 24.0)))
        return (Light)

    if (t > 24 * (beforeDays)):
        newVal = fmod(8.0 + shift, 24.0)
        if (newVal < 0):
            newVal += 24.0
        return (RegularLightSimple(t, 150.0, wakeUp=newVal, workday=16.0))


class WrightLightData(object):

    def __init__(self):

        self.art_data = np.array(sorted(map(tuple, list(np.loadtxt(
            '../ExpData/Wright/Wright_Artificial.csv', delimiter=','))), key=lambda x: x[0]))
        self.nat_data = np.array(sorted(map(tuple, list(np.loadtxt(
            '../ExpData/Wright/Wright_Natural.csv', delimiter=','))), key=lambda x: x[0]))

        # データが [0,24] のみをカバーするようにする
        self.nat_data = self.nat_data[self.nat_data[:, 0] <= 24.0]
        self.art_data = self.art_data[self.art_data[:, 0] <= 24.0]

        self.nat_data = np.vstack(([0, 1], self.nat_data))

        self.art_data = np.vstack((self.art_data, [24.0, 11.4]))
        self.art_data = np.vstack(([0.0, 11.5589392], self.art_data))

        self.LightFunNat = interpolate.interp1d(
            self.nat_data[:, 0], self.nat_data[:, 1])
        self.LightFunArt = interpolate.interp1d(
            self.art_data[:, 0], self.art_data[:, 1])

        # self.plotLight()

    def LightFunction(self, t, art=False):

        s = fmod(t, 24.0)

        if art:
            return (self.LightFunArt(s))
        else:
            return (self.LightFunNat(s))

    def plotLight(self):
        plt.plot(self.art_data[:, 0], np.log10(
            self.art_data[:, 1]), color='blue')
        plt.plot(self.nat_data[:, 0], np.log10(
            self.nat_data[:, 1]), color='red')
        plt.show()


class NoisyLightInput(object):

    def __init__(self):
        # アクティブ期間の長さ
        self.ap_sd = 2.0
        self.ap_loc = 16.0

        # 光変動
        self.nl_sd = 2.0  # 自然光の標準偏差をこの数値の10乗倍に設定
        self.al_sd = 50.0 # 人工光の標準偏差

        # 背景光
        # 活動期間中、光レベルはこの値より低くなることはありません
        self.background_ll = 150.0

        self.generateTS()

    def generateTS(self):

        dt = 1.0 / 60.0  # minute long bins
        self.time = np.arange(0.0, 24.0 * 1000 + dt, dt)

        self.lightVals = []

        period = 24.0 # 日周期
        AP = 16.0 # 活動期間（日によって変動します）
        #    光周期（屋外で日光が当たる時間。固定）
        PP = 12.0
        IntLast = 0.0
        # AP の起動時間を制御します（デフォルトは夜明け）。起床はできません
        # 今のところ夜明けより早い
        LightOnset = 0.0

        for t in self.time:

            day = t / 24.0

            if (day.is_integer()):
                AP = np.random.normal(loc=self.ap_loc, scale=self.ap_sd)
                if (AP > 22.0):
                    AP = 22.0
                if (PP < 12.0):
                    AP = 12.0

                # LightOnset=np.random.uniform(0.0,2.0)

            val = 0.5 * np.tanh(10 * (fmod(t, period) - LightOnset)) - 0.5 * np.tanh(
                10 * (fmod(t, period) - (AP + LightOnset)))  # 睡眠時の光入力変調
            if (fmod(t, period) <= PP):
                # ランダム光自然光露出を考慮した光強度
                Int = self.background_ll + \
                    10 ** np.random.normal(0.0, self.nl_sd)
            else:
                # 屋内範囲のみのランダム光強度
                Int = self.background_ll + \
                    np.random.normal(loc=0.0, scale=self.al_sd)

            if (Int > 10000):
                Int = 10000.0
            if (Int < 0.0):
                Int = 0.0
            self.lightVals.append(Int * val)

            IntLast = Int

        self.lightVals = np.array(self.lightVals)

        # データの平滑化を行う
        LightTS = pd.Series(self.lightVals, self.time)
        b = LightTS.rolling(window=10, center=False).mean()
        self.lightVals[10:] = b.values[10:]

        self.LightFunc = interpolate.interp1d(self.time, self.lightVals)

    def plotNoisyLight(self, numdays=10):

        plt.plot(self.time[0:numdays * 24 * 60] / 24.0,
                 np.log10(self.lightVals[0:numdays * 24 * 60] + 1.0))
        plt.show()

    def plotAverageLight(self):

        dt = 1.0 / 60.0  # 分単位のビン
        avgLightLevels = dict()
        possibleKeys = Set()
        for tt in self.time:
            possibleKeys.add(np.round(fmod(tt, 24.0), 3))

        for h in possibleKeys:
            avgLightLevels[h] = list()

        for j in range(len(self.time)):
            s = np.round(fmod(self.time[j], 24.0), 3)
            avgLightLevels[s].append(self.lightVals[j])

        averageVal = []
        for k in list(avgLightLevels.keys()):
            averageVal.append((k, np.mean(avgLightLevels[k])))

        averageVal = sorted(averageVal, key=lambda x: x[0])

        x, y = list(zip(*averageVal))
        y = np.array(y)
        plt.plot(x, y + 1.0)
        plt.show()


class hchs_light(object):

    def __init__(self, filename, smoothWindow=20):

        fileData = pd.read_csv(filename, delimiter=',', skiprows=0)
        # fileData=fileData.set_index('Date_Time')
        fileData['Lux'] = fileData.whitelight + fileData.bluelight + \
            fileData.redlight + fileData.greenlight
        fileData.time = pd.to_datetime(fileData.time, format='%H:%M:%S')
        self.data = fileData

        startingDay = self.data.dayofweek.iloc[0]
        dow = list(self.data.dayofweek)
        count = 0
        day_list = [0]
        for i in range(1, len(dow)):
            if dow[i - 1] == dow[i]:
                day_list.append(count)
            else:
                count += 1
                day_list.append(count)

        self.data.day = day_list

        # データの時間をカウントするためのインデックスを作成します（単位は時間です）。

        self.data['TimeTotal'] = (self.data.day) * 24.0 + pd.DatetimeIndex(self.data.time).hour + pd.DatetimeIndex(
            self.data.time).minute / 60.0 + pd.DatetimeIndex(self.data.time).second / 3600.0
        self.data['TimeCount'] = pd.DatetimeIndex(self.data.time).hour + pd.DatetimeIndex(
            self.data.time).minute / 60.0 + pd.DatetimeIndex(self.data.time).second / 3600.0
        self.data['Lux'] = self.data.Lux.rolling(
            smoothWindow, center=True).max()
        # ウェイクスコアも平滑化します
        self.data['wake'] = self.data.wake.rolling(
            smoothWindow, center=True).mean()

        # 欠損値を削除します
        self.data = self.data.dropna()

        self.startTime = self.data.TimeTotal.iloc[0]
        self.endTime = self.data.TimeTotal.iloc[-1]

        # 光量を返す関数を作成します
        self.LightFunction = lambda t: interpolateLinear(
            fmod(
                t, self.endTime), np.array(
                self.data['TimeTotal']), np.array(
                self.data['Lux']))

        # 長時間シミュレーション用の拡張関数を作成
        xvals = np.array(self.data['TimeTotal'])
        yvals = np.array(self.data.Lux)
        yvals = yvals[xvals >= 24.0]
        xvals = xvals[xvals >= 24.0]

        num_days = int(xvals[-1] / 24.0)
        final_time = num_days * 24.0
        # 最終日を除外
        yvals = yvals[xvals <= final_time]
        xvals = xvals[xvals <= final_time]

        # start at zero
        xvals = xvals - 24.0

        self.LightFunctionInitial = lambda t: np.absolute(
            interpolateLinearExt(fmod(t, xvals[-1]), xvals, yvals))
        # データセット内の完全な日数ではない日を削除し、そのデータを使った簡易関数を作成します

    def findMidSleep(self, cutoff=0.5, show=False):
        """睡眠の中間点を推定します。実際には、睡眠時間の角度平均です。"""

        av_data = self.data.groupby(by=['TimeCount']).mean()

        # Now round the sleep scores:
        av_data.loc[av_data['wake'] >= cutoff, 'wake'] = 1.0
        av_data.loc[av_data['wake'] < cutoff, 'wake'] = 0.0

        sleepTimes = pd.Series(av_data.loc[av_data['wake'] == 0.0, :].index)

        def toangle(x): return np.exp(complex(0, 1) * (2 * np.pi * x / 24.0))

        all_angles = np.angle(list(map(toangle, sleepTimes)))
        Z = np.mean(list(map(toangle, sleepTimes)))
        angle = np.fmod(np.angle(Z) + 2.0 * np.pi, 2.0 * np.pi)
        amp = abs(Z)

        timeEquivalent = old_div(angle * 24.0, (2.0 * np.pi))

        if (show):
            plt.scatter(sp.cos(all_angles), sp.sin(all_angles))
            plt.scatter(sp.cos(angle), sp.sin(angle), color='green')
            plt.xlim(-1, 1)
            plt.ylim(-1, 1)
            plt.show()

            plt.plot(av_data.index, av_data.wake, color='green')
            plt.plot(av_data.index, list(
                map(LightLog, list(av_data.Lux))), color='blue')
            plt.show()

        return (timeEquivalent)

    def plot_light(self):
        """各日の照明スケジュールを、前日の照明スケジュールの上にプロットします。"""
        ts = np.arange(
            self.data.TimeTotal.iloc[0], self.data.TimeTotal.iloc[-1], 0.01)
        y = list(map(self.LightFunction, ts))
        plt.plot(ts, list(map(LightLog, y)))
        # plt.scatter(np.array(self.data.TimeTotal), map(LightLog, self.data.Lux), color='red', s=0.1)
        plt.plot(np.array(self.data.TimeTotal), self.data.wake)
        plt.show()


class JennyDataReader(object):
    """BL は学年、P1 は夏期の月を表します"""

    def __init__(self, filename):

        if (('BL' in filename) or ('B0' in filename)):
            self.label = 'school'
        if ('P1' in filename):
            self.label = 'summer'

        if not ('HumanData' in filename):
            Fullfilename = "~/work/Research/gpu/Human/HumanData/DATA/" + filename
        else:
            Fullfilename = filename

        fileData = pd.read_csv(
            Fullfilename,
            delimiter=',',
            skiprows=3,
            parse_dates={
                'Date_Time': [
                    'Date',
                    'Time']},
            date_parser=parse_dt)
        fileData = fileData.set_index('Date_Time')
        # Sleep 列をカテゴリ型にする
        fileData['Sleep'] = fileData['Sleep or Awake?'].astype('category')
        fileData = fileData.drop(columns=['Sleep or Awake?'])

        self.data = fileData[['Lux', 'Sleep']]

        # 数値の睡眠スコア列を追加する
        sleep_score_dict = {'S': 1.0, 'W': 0.0}

        def sleepscoref(x):
            return sleep_score_dict[x]

        self.data.loc[:, 'Sleep_Score'] = pd.Series(data=list(
            map(sleepscoref, self.data['Sleep'])), index=self.data.index, dtype=np.float64)

        self.removeNaps()

        self.findFirstLight()

        self.data = self.data.first('8D')  # 最初の8日間のデータのみ取得
# 過去5分間の最大値として光レベルを定義する
        self.data.loc[:, 'Lux'] = self.data['Lux'].rolling(
            window=10, center=True).max()
        self.data = self.data.dropna()

        days = np.array([cal_days_diff(d, pd.DatetimeIndex(self.data.index)[
            0]) for d in pd.DatetimeIndex(self.data.index)])

        self.data['TimeCount'] = pd.DatetimeIndex(
            self.data.index).hour * 60 + pd.DatetimeIndex(self.data.index).minute
        self.data['TimeCount'] = self.data['TimeCount'] / 60.0

        # 点灯時間を時間単位で計算
        self.data['TimeTotal'] = (days * 24.0 * 60 + pd.DatetimeIndex(
            self.data.index).hour * 60 + pd.DatetimeIndex(self.data.index).minute) / 60.0

        # 使いやすさを考慮して、時間範囲を保存します
        self.startTime = self.data.TimeTotal.iloc[0]
        self.endTime = self.data.TimeTotal.iloc[-1]

        self.LightFunctionAvg = lambda t: interpolateLinear(
            t, np.array(
                self.avg_data.index), np.array(
                self.avg_data['Lux']), period=24.0)
        self.LightFunction = lambda t: interpolateLinear(
            t, np.array(
                self.data['TimeTotal']), np.array(
                self.data['Lux']))

        # 長時間シミュレーション用の拡張関数を作成
        xvals = np.array(self.data['TimeTotal'])
        yvals = np.array(self.data.Lux)
        yvals = yvals[xvals >= 24.0]
        xvals = xvals[xvals >= 24.0]

        # 最後に二日酔いの部分をカット
        num_days = int(xvals[-1] / 24.0)
        final_time = num_days * 24.0
        # 最終日を除外
        yvals = yvals[xvals <= final_time]
        xvals = xvals[xvals <= final_time]

        ind_included_day = []

        for i in range(0, self.data.shape[0]):
            ttVal = self.data['TimeTotal'].iloc[i]
            if ((ttVal >= xvals[0]) and (ttVal <= xvals[-1])):
                ind_included_day.append(1)
            else:
                ind_included_day.append(0)

        self.data['Included_Day'] = pd.Series(
            ind_included_day, index=self.data.index)

        # start at zero
        xvals = xvals - 24.0

        self.total_days = num_days

        # データセット内の日数を切り捨て、そのデータを使ってライト関数を作成する
        spInterp = sp.interpolate.UnivariateSpline(xvals, yvals, ext=3)
        self.LightFunctionInitial = lambda t: np.absolute(
            spInterp(fmod(t, xvals[-1])))

        # 睡眠データとの比較に使用する日付を、included_days のみ抽出します。

        self.data['Date_Only'] = self.data.index.date

    def findFirstLight(self):
        """データセット内で最初に光が記録された時刻を検索"""

        threshold = 10.0
        firstLight = 0
        for j in range(0, self.data.shape[0]):
            if self.data.iloc[j, 0] > threshold:
                firstLight = j
                break

        lastLight = 0
        for j in range(1, self.data.shape[0]):
            if self.data.iloc[-j, 0] > threshold:
                lastLight = self.data.shape[0] - j
                break

        self.data = self.data.iloc[firstLight:lastLight, :]

    def plotLightSleep(self):
        """光関数のプロットを作成"""

        x = np.arange(0, 10 * 24.0, 0.1)
        y = np.array(list(map(self.LightFunctionInitial, x)))

        plt.plot(x / 24.0, list(map(LightLog, y)))
        plt.show()

    def removeNaps(self):
        """睡眠の列から昼寝時間を取り除いてみてください""""""Try and remove nap times from the sleep column"""

        hours = pd.DatetimeIndex(self.data.index).hour
        selection_criteria = (hours < 18.0) & (hours > 11.0)

        self.data.loc[selection_criteria, 'Sleep_Score'] = 0.0

    def estimateAvgSleepMidpoint(self, cutoff=0.50, show=False):

        av_data = self.data.groupby(by=['TimeCount']).mean()

        # 次に睡眠スコアを四捨五入します。
        av_data.loc[av_data['Sleep_Score'] >= cutoff, 'Sleep_Score'] = 1.0
        av_data.loc[av_data['Sleep_Score'] < cutoff, 'Sleep_Score'] = 0.0

        sleepTimes = pd.Series(
            av_data.loc[av_data['Sleep_Score'] == 1.0, :].index)

        def toangle(x): return np.exp(complex(0, 1) * (2 * np.pi * x / 24.0))

        all_angles = np.angle(list(map(toangle, sleepTimes)))
        Z = np.mean(list(map(toangle, sleepTimes)))
        angle = np.fmod(np.angle(Z) + 2.0 * np.pi, 2.0 * np.pi)
        amp = abs(Z)

        timeEquivalent = old_div(angle * 24.0, (2.0 * np.pi))

        if (show):
            plt.scatter(sp.cos(all_angles), sp.sin(all_angles))
            plt.scatter(sp.cos(angle), sp.sin(angle), color='green')
            plt.xlim(-1, 1)
            plt.ylim(-1, 1)
            plt.show()

        return ((timeEquivalent, amp))

    def estimateAvgSleepOnset(self):
        pass

    def estimateAvgSleepOffset(self):
        pass


class WrightLightData(object):

    def __init__(self):

        self.art_data = np.array(sorted(map(tuple, list(np.loadtxt(
            '../../ExpData/Wright/Wright_Artificial.csv', delimiter=','))), key=lambda x: x[0]))
        self.nat_data = np.array(sorted(map(tuple, list(np.loadtxt(
            '../../ExpData/Wright/Wright_Natural.csv', delimiter=','))), key=lambda x: x[0]))

        # データが [0,24] のみをカバーするようにしてください
        self.nat_data = self.nat_data[self.nat_data[:, 0] <= 24.0]
        self.art_data = self.art_data[self.art_data[:, 0] <= 24.0]

        self.nat_data = np.vstack(([0, 1], self.nat_data))

        self.art_data = np.vstack((self.art_data, [24.0, 11.4]))
        self.art_data = np.vstack(([0.0, 11.5589392], self.art_data))

        self.LightFunNat = interpolate.interp1d(
            self.nat_data[:, 0], self.nat_data[:, 1])
        self.LightFunArt = interpolate.interp1d(
            self.art_data[:, 0], self.art_data[:, 1])

        # self.plotLight()

    def LightFunction(self, t, art=False):

        s = fmod(t, 24.0)

        if art:
            return (self.LightFunArt(s))
        else:
            return (self.LightFunNat(s))

    def plotLight(self):
        plt.plot(self.art_data[:, 0], np.log10(
            self.art_data[:, 1]), color='blue')
        plt.plot(self.nat_data[:, 0], np.log10(
            self.nat_data[:, 1]), color='red')
        plt.show()


if __name__ == '__main__':
    hc = hchs_light('../../HumanData/HCHS/hchs-sol-sueno-00579338.csv')
    hc.plot_light()
    print(hc.findMidSleep(show=True))
