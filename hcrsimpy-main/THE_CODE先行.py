import pylab as plt
import numpy as np
import time as time
import matplotlib as mpl
import copy as copy
mpl.use('Agg')  # 画面表示をしない設定

from HCRSimPY.plots import *
from HCRSimPY.light_schedules import *
from HCRSimPY.light_schedules import LuminusPreOptimised
from HCRSimPY.light_schedules import J_calc
from HCRSimPY.light_schedules import apply_optimized_intensities_to_schedule_t_j
from HCRSimPY.models import vdp_forger99_model
from HCRSimPY.plots import actogram
from tqdm import tqdm
from numba import jit
from numba import njit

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

whole_time_start = time.perf_counter() #処理時間計測、開始

#print関数で10000個まで要素を省かずに記述させる
np.set_printoptions(threshold=10000)
#ts_pattern = [0.5, 1.5, 5]# 6種
#pre_optlux_pattern = [1000, 500, 100]# 10種
#pre_ONOFF_time_pattern = [[0,0], [0,5], [5,0], [5,5], [10,0],]
#optimize_days_pattern = [7, 14]# 8種
optimize_days_pattern = [7,8,9,10]# 6種7～12まで
pre_optlux_pattern = [1000]#,900,800,700,600,500,400]# 7種 　は完了
pre_ONOFF_time_pattern = [[4,0]]#  10種
ts_pattern = [1]#0.3, 0.5, 1, 1.5, 2, 3, 5, 7.5]# 8種

# 9日、900, [2,4], 0.3までは実行確認済み
# 逆から9日、500, [0,6], 7.5まで実行済み
"""
                          , [0,2], [0,4], [0,6],
                          [2,0], [2,2], [2,4], 
                          [4,0], [4,2], [6,0]
"""
# 一旦追加部分は後回し
#  [0,6], [0,8],
# [2,4], [2,6], [4,0], [4,2]. [4,4], [4,4]
# [6,0], [6,2], [0,8]
# [0,0], [0,2], [0,4], [2,0], [2,2], [4,0]

#Optimization_conditions = [pre_optlux_pattern, pre_ONOFF_time_pattern]  # 2種

# 最適化条件4種のループ
for d in range(len(optimize_days_pattern)): # 2種
    optimize_days   = optimize_days_pattern[d]     # 最適化制御を行う日数。その後はあまり。
    for c in range(len(pre_optlux_pattern)): # 15種
        pre_optlux      = pre_optlux_pattern[c]
        for b in range(len(pre_ONOFF_time_pattern)):
            pre_ON_OFF_time = pre_ONOFF_time_pattern[b] # 準備期間のON,OFF時間のパターン
            # taux_diff = [23.8] # 他人のスケジュールを使うときの関数
            minimum_lux     = 30   # 最小照度
            pre_period      = 10     # 準備期間の日数[days]
            dt              = 0.1   # 時間の最小
            sim_time        = 24*(pre_period + optimize_days + 1) # シミュレーション期間(月曜からスタート)
            #office_time     = [9, 18]   # 最適化を受ける時間帯はオフィス時間と仮定
            t0_idx          = int(24 * pre_period / dt) # 最適化開始のidx
            tf_idx          = int((24 * (pre_period + optimize_days)) / dt)   # 最適化終了のidx
            goal_complete   = False  # 目標達成フラグ

            max_iterations  = 100     # 無限ループ防止
            J_slight_tremor = 0.00001   # Jの変化量が小さすぎる場合、ループ終了
            cost_add_allow  = 3     # コスト増加の許容回数
            cost_add_num    = 0     # コストの増加回数
            max_move        = 50    # 最適化の移動距離を制限
            # 最初の体内時計のスケジュール用時間と、それに合わせた初期体内時計の位相と、目標の時間が必要。
            back_time       = 8    # 最適化開始時刻からの過去時間[hours]。opt_tの8時間前
            opt_t           = 24-back_time    # 準備中の時間帯決める？(opt_t時の位相を目標位相とする)
            Outside_lux     = [0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,7300,7300,8200,8000,8900,8000,7900,9400,
                                8300,7200,7000,6700,7500,6900,6300,6800,8400,6100,
                                6400,6800,8400,8900,10000,9300,8600,7600,7400,6800,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,10100,
                                10000,9900,10200,10500,10800,11200,11500,11800,11600,11400,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,1241,1174,1106,948 ,700 ,451 ,
                                414 ,378 ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,
                                0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0   ,0]
            train_lux       = 150      # 通勤時間帯の照明の明るさ
            dining_lux      = 200   # 食事時間帯の照明の明るさ
            office_lux     = 400   # 準備期間中におけるオフィス時間帯の照明の明るさ


            taux            = [23.8, 24.1, 24.3] #体内時計の設定。個人差を表す。
            # 最適化する予定となる時間帯の初期化
            homelux     = [150, 150, 150]   # 家の照明の明るさ
            # 平日(仕事あり)の予定
                            # [田中, 高橋, 川野輪]
            wake            = [6.5 , 8.0 , 7.5]#, 7.5]    # 起床時刻[h]
            go_out_home     = [8.3 , 9.5, 10.0]#, 8]    # 外出時刻[h]
            into_office     = [9.7 ,10.5, 10.7]#, 10.5]    # 出社時刻[h]
            lunch           = [12.0, 12.0, 12.5]#, 12]    # 昼食離席[h]
            lunch_fin       = [13.0, 12.7, 13.0]#, 13]    # 昼食終了[h]
            leave_office    = [16.5, 18.0, 18.0]#, 17.5]    # 退社時刻[h]
            into_home       = [17.8, 19.0, 19.0]#, 18.5]    # 帰宅時刻[h]
            bedtime         = [23.5, 24.0, 24.5]    # 就寝時刻[h]
            # 休日の予定
            wake_holi       = [8.0 ,10.5, 9.5]    # 起床時刻[h]
            go_out_home_holi= [11.5,12.0,11.0]#, 10]    # 外出時刻[h]
            into_home_holi  = [12.5,20.0,13.0]#, 10]    # 帰宅時刻[h]
            Bedtime_holi    = [22.5,24.0,26.0]    # 就寝時刻[h]

            """
            taux            = [23.8]#, 24.1]#, 24.3] #体内時計の設定。個人差を表す。
            # 最適化する予定となる時間帯の初期化
            homelux     = [150]#, 150]#, 150]   # 家の照明の明るさ
            pre_optlux  = 200   # 最適化前の照明の明るさ
            # 平日(仕事あり)の予定
                            # [田中, 高橋, 川野輪]
            wake            = [6.5]# , 8.0]# , 7.5]#, 7.5]    # 起床時刻[h]
            go_out_home     = [8.3]# , 9.5]#, 10.0]#, 8]    # 外出時刻[h]
            into_office     = [9.7]# ,10.5]#, 10.7]#, 10.5]    # 出社時刻[h]
            lunch           = [12.0]#, 12.0]#, 12.5]#, 12]    # 昼食離席[h]
            lunch_fin       = [13.0]#, 12.7]#, 13.0]#, 13]    # 昼食終了[h]
            leave_office    = [16.5]#, 18.0]#, 18.0]#, 17.5]    # 退社時刻[h]
            into_home       = [17.8]#, 19.0]#, 19.0]#, 18.5]    # 帰宅時刻[h]
            bedtime         = [23.5]#, 24.0]#, 24.5]    # 就寝時刻[h]
            # 休日の予定
            wake_holi       = [8.0]# ,10.5]#, 9.5]    # 起床時刻[h]
            go_out_home_holi= [11.5]#,12.0]#,11.0]#, 10]    # 外出時刻[h]
            into_home_holi  = [12.5]#,20.0]#,13.0]#, 10]    # 帰宅時刻[h]
            Bedtime_holi    = [22.5]#,24.0]#,26.0]    # 就寝時刻[h]


            taux            = [24.1]#, 24.1, 24.3] #体内時計の設定。個人差を表す。
            # 最適化する予定となる時間帯の初期化
            homelux     = [150]#, 150, 150]   # 家の照明の明るさ
            pre_optlux  = 200   # 最適化前の照明の明るさ
            # 平日(仕事あり)の予定
                            # [高橋]
            wake            = [8.0]# , 8.0 , 7.5]#, 7.5]    # 起床時刻[h]
            go_out_home     = [9.5]# , 9.5, 10.0]#, 8]    # 外出時刻[h]
            into_office     = [10.5]# ,10.5, 10.7]#, 10.5]    # 出社時刻[h]
            lunch           = [12.0]#, 12.0, 12.5]#, 12]    # 昼食離席[h]
            lunch_fin       = [12.7]#, 12.7, 13.0]#, 13]    # 昼食終了[h]
            leave_office    = [18.0]#, 18.0, 18.0]#, 17.5]    # 退社時刻[h]
            into_home       = [19.0]#, 19.0, 19.0]#, 18.5]    # 帰宅時刻[h]
            bedtime         = [24.0]#, 24.0, 24.5]    # 就寝時刻[h]
            # 休日の予定
            wake_holi       = [10.5]# ,10.5, 9.5]    # 起床時刻[h]
            go_out_home_holi= [12.0]#,12.0,11.0]#, 10]    # 外出時刻[h]
            into_home_holi  = [20.0]#,20.0,13.0]#, 10]    # 帰宅時刻[h]
            Bedtime_holi    = [24.0]#,24.0,26.0]    # 就寝時刻[h]


            taux            = [24.3] #体内時計の設定。個人差を表す。
            # 最適化する予定となる時間帯の初期化
            homelux     = [150]   # 家の照明の明るさ
            pre_optlux  = 200   # 最適化前の照明の明るさ
            # 平日(仕事あり)の予定
                            # [川野輪]
            wake            = [7.5]    # 起床時刻[h]
            go_out_home     = [10.0]    # 外出時刻[h]
            into_office     = [10.7]    # 出社時刻[h]
            lunch           = [12.5]    # 昼食離席[h]
            lunch_fin       = [13.0]    # 昼食終了[h]
            leave_office    = [18.0]    # 退社時刻[h]
            into_home       = [19.0]    # 帰宅時刻[h]
            bedtime         = [24.5]    # 就寝時刻[h]
            # 休日の予定
            wake_holi       = [9.5]    # 起床時刻[h]
            go_out_home_holi= [11.0]    # 外出時刻[h]
            into_home_holi  = [13.0]    # 帰宅時刻[h]
            Bedtime_holi    = [26.0]    # 就寝時刻[h]


            taux            = [23.8, 24.1]#, 24.3] #体内時計の設定。個人差を表す。
            # 最適化する予定となる時間帯の初期化
            homelux     = [150, 150]#, 150]   # 家の照明の明るさ
            pre_optlux  = 200   # 最適化前の照明の明るさ
            # 平日(仕事あり)の予定
                            # [田中, 高橋, 川野輪]
            wake            = [6.5 , 8.0]# , 7.5]#, 7.5]    # 起床時刻[h]
            go_out_home     = [8.3 , 9.5]#, 10.0]#, 8]    # 外出時刻[h]
            into_office     = [9.7 ,10.5]#, 10.7]#, 10.5]    # 出社時刻[h]
            lunch           = [12.0, 12.0]#, 12.5]#, 12]    # 昼食離席[h]
            lunch_fin       = [13.0, 12.7]#, 13.0]#, 13]    # 昼食終了[h]
            leave_office    = [16.5, 18.0]#, 18.0]#, 17.5]    # 退社時刻[h]
            into_home       = [17.8, 19.0]#, 19.0]#, 18.5]    # 帰宅時刻[h]
            bedtime         = [23.5, 24.0]#, 24.5]    # 就寝時刻[h]
            # 休日の予定
            wake_holi       = [8.0 ,10.5]#, 9.5]    # 起床時刻[h]
            go_out_home_holi= [11.5,12.0]#,11.0]#, 10]    # 外出時刻[h]
            into_home_holi  = [12.5,20.0]#,13.0]#, 10]    # 帰宅時刻[h]
            Bedtime_holi    = [22.5,24.0]#,26.0]    # 就寝時刻[h]
            """

            office_time     = [int(np.min(into_office)), int(np.max(leave_office)+1)] # オフィス時間の最小値と最大値を取得
            print("オフィス時間:", office_time)
            day_time        = [int(np.min(wake)), int(np.max(bedtime)+1)] # 日中の最小値と最大値を取得
            print("日中時間:", day_time)
            waketime        = day_time[1] - day_time[0] # 日中時間の長さを計算
            worktime        = office_time[1] - office_time[0] # オフィス時間の長さを計算
            q               = 2 * optimize_days  # 照明の制御回数qを設定する（ON/OFFペア）
            print ("照明の制御回数:", q)
            print("worktime:", worktime)

            # スイッチング時間の配列を初期化（ON/OFFペア）
            t_j = np.zeros(q, dtype=int)
            for i in range(q):
                if i % 2 == 0: # 点灯時刻
                    day_offset = i // 2
                    # オフィス時間内の点灯開始時刻（例：9時）
                    abs_hour = (pre_period + day_offset) * 24 + office_time[0] + pre_ON_OFF_time[0] # 後期追加部分
                    t_j[i] = int(abs_hour / dt)
                else: # 消灯時刻
                    day_offset = (i - 1) // 2
                    # オフィス時間内の点灯終了時刻（例：17時）
                    abs_hour = (pre_period + day_offset) * 24 + office_time[1] - pre_ON_OFF_time[1] # 後期追加部分
                    t_j[i] = int(abs_hour / dt)


            # LightFunReg=lambda t: RegularLightFixed(t,intensity,wake,duration)  # 無名関数。defと同じ。tが引数、↓ここに式。ここでは、代わりに他の関数(式群)をいれている。
            # LightFunReg=lambda t: LuminusPreOptimised(t, homelux, pre_optlux,
            #        wake, go_out_home, into_office, lunch, lunch_fin, leave_office, into_home, bedtime, 
            #        wake_holi, go_out_home_holi, into_home_holi, Bedtime_holi)
            # LightFunRegに照明スケジュール(Intensity*val)が格納されている。
            # forgerの処理でLightFunRegがself.lightscheduleという名前になる

            process_time_start = time.perf_counter() #処理時間計測、開始

            #以下のコードで、体内時計の目標値を設定し、個人インスタンスを作成する。
            models = []     # 体内時計の個数分の個人インスタンスを作成
            Jth = np.zeros((len(taux), 2), dtype=float)    # Jの目標位相との差の目標
            bodyclock_opt = []        # 目標位相を格納
            bodyclock_init = []       # 初期位相を格納
            bodyclock_threshold = []   # 目標位相との閾値を格納
            base_schedules = []
            stable_initial_state = [[], []] # 過渡状態からの初期値を格納する
            for i in range(len(taux)):
                # 各個人のインスタンスを生成。初期状態を設定する。
                model = vdp_forger99_model(taux[i], sim_time, dt)       #各個人のインスタンス生成。パラメーターが設定される。
                
                # --- 修正: 初期化(目標値/初期値取得)にはシフトしないスケジュールを使う ---
                transient_schedule = np.array([LuminusPreOptimised_initial(
                    t, homelux[i], pre_optlux, t0_idx, opt_t, dt,
                    Outside_lux, train_lux, dining_lux,
                    wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i], leave_office[i], into_home[i], bedtime[i],
                    wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i]
                ) for t in model.ts])
                model.light_schedule = transient_schedule
                stable_state = model.integrateTransients(back_time, numdays=50)

                """base_schedule = np.array([RegularLightSimple(t,wake[i],bedtime[i] - wake[i],opt_t, 1000)for t in model.ts])
                model.light_schedule = base_schedule # 初期スケジュールを設定
                #print(f"モデル {i+1} の初期スケジュール: {base_schedule}") # デバッグ用に追加
                stable_initial_state = model.integrateTransients(back_time, numdays=20) # 過渡状態を取り除くためにモデルを50日間積分し、初期条件として使用する終点を返す。
                initial = stable_initial_state[0]   # 過渡状態から、初期位相(0時の位相)を取得
                """
                bodyclock_init.append(stable_state[0])   # 過渡状態から、初期位相(0時の位相)を取得
                bodyclock_opt.append(stable_state[1]) # 過渡状態から、目標位相(opt_t時の位相)を取得
                bodyclock_threshold.append(stable_state[2]) # 過渡状態から、目標位相の閾値を取得

                Jth[i, :] = J_calc_threshold(bodyclock_opt[i], bodyclock_threshold[i]) # 各モデルのJ計算用の閾値を設定する

                #　ここから自由なスケジュールに書き変える
                base_schedule = np.array([LuminusPreOptimised(t, homelux[i], pre_optlux, t0_idx, opt_t, dt, 
                    Outside_lux, train_lux, dining_lux, office_lux,
                    wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i], leave_office[i], into_home[i], bedtime[i], 
                    wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i]) 
                    for t in model.ts
                ])# 初期スケジュールを作成
                base_schedules.append(base_schedule) # スケジュールを入れる
                
                # スイッチング時間ベースの初期スケジュールを作成
                initial_schedule = base_schedule.copy()
                apply_optimized_intensities_to_schedule_t_j(
                    optimize_days, t0_idx, tf_idx, dt, office_time,
                    into_office[i], leave_office[i], lunch[i], lunch_fin[i],
                    t_j, pre_optlux, i, initial_schedule,
                    wake[i], go_out_home[i], into_home[i], bedtime[i], minimum_lux
                )
                model.light_schedule = initial_schedule        # 初期スケジュールを設定
                model.integrateModel(sim_time, bodyclock_init[i]) #引数は24時間 × n日ぶんの意。モデルを時間単位ごとに順方向積分し、モデルに入れ、位相を計算する。
                models.append(model)                                    # インスタンスをmodels配列に格納
                #print("初期位相 = ", initial) # 初期位相を表示
                #print("目標位相 = ", opt[i])
            
            models_copy         = copy.deepcopy(models)
            base_schedules_copy = copy.deepcopy(base_schedules)
            t_j_copy            = copy.deepcopy(t_j)


            process_time_end = time.perf_counter() #処理時間計測、終了
            print('光スケ初期化処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示

            J = []                                  # コスト関数
            initial_J, initial_Each_J = J_calc(models, bodyclock_opt, tf_idx, Jth) # Jの初期値を求める
            J.append(initial_J)                     # Jに入れる
            print(f"Initial Cost J = {initial_J}")


            for a in range(len(ts_pattern)): 
                ts              = ts_pattern[a]    # ステップサイズ
                print(f"--- {d+1}/{len(optimize_days_pattern)}番目の最適化日数: {optimize_days_pattern[d]} ---")
                print(f"--- {c+1}/{len(pre_optlux_pattern)}番目の最適化条件: {pre_optlux_pattern[c]} ---")
                print(f"--- {b+1}/{len(pre_ONOFF_time_pattern)}番目のON/OFF時刻: {pre_ONOFF_time_pattern[b]} ---")
                print(f"--- {a+1}/{len(ts_pattern)}番目のステップサイズ: {ts_pattern[a]} ---")
                
                models = copy.deepcopy(models_copy)
                base_schedules = copy.deepcopy(base_schedules_copy)
                t_j = copy.deepcopy(t_j_copy)
                cost_add_num    = 0     # コストの増加回数
                goal_complete  = False  # 目標達成フラグ
                J = [initial_J]  # Jの初期化

                # ここから最適化処理のstep2～7のループ
                for iteration in range(max_iterations): # このループで一周(q個ぶんのt_j)回すこれを条件満たすまで繰り返す。
                    print(f"--- Iteration {iteration + 1} ---")
                    print(f"ts:{a+1}/{len(ts_pattern)},    ON/OFF:{b+1}/{len(pre_ONOFF_time_pattern)},    pre_optlux:{c+1}/{len(pre_optlux_pattern)},    optimize_days:{d+1}/{len(optimize_days_pattern)}")

                    """
                    step2: スイッチング時間を用いて、システム方程式をx0から順方向に積分し、状態軌跡x(t)を決定します。
                    """
                    process_time_start = time.perf_counter() #処理時間計測、開始
                    for i, model in enumerate(models):
                        # スイッチング時間ベースのスケジュールを更新
                        current_schedule = base_schedules[i].copy()
                        apply_optimized_intensities_to_schedule_t_j(
                            optimize_days, t0_idx, tf_idx, dt, office_time,
                            into_office[i], leave_office[i], lunch[i], lunch_fin[i], 
                            t_j, pre_optlux, i, current_schedule,
                            wake[i], go_out_home[i], into_home[i], bedtime[i], minimum_lux
                            
                        )
                        model.light_schedule = current_schedule
                        model.recalculate_dynamics(t0_idx, tf_idx)
                    process_time_end = time.perf_counter() #処理時間計測、終了
                    print('step2処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示
                    
                    # step7: コスト関数Jを計算し、収束判定を行う
                    current_J, Each_J = J_calc(models, bodyclock_opt, tf_idx, Jth)
                    J.append(current_J) # Jにj+1番目のJであるtotalを追加
                    print(f"Current Cost J = {current_J}")

                    if J[-1] > J[-2]:
                        cost_add_num += 1
                        if cost_add_num > cost_add_allow:                        # コスト増加時は終了
                            print("コストが増加したため、前のステップで終了します。")
                            break
                    goal_achieved_num = 0
                    for i, model in enumerate(models):
                        if model.goal_achieved == True:
                            goal_achieved_num += 1
                    if goal_achieved_num == len(models):
                        goal_complete = True
                        print("収束しました。")
                        break
                    if (0 <= J[-2] - J[-1] < J_slight_tremor): # J<0.01 か、ΔJ<0.00001のとき終了
                        print("Jの変化量が小さすぎるため、前のステップで終了します。")
                        break
                    
                    """
                    step3 共状態方程式をtfから逆方向に積分し、スイッチング時間におけるλTを決定します。
                    """
                    process_time_start = time.perf_counter() #処理時間計測、開始
                    for i,model in enumerate(models):# 各インスタンスに操作するためのループ
                        # --- ★★★ ここで随伴方程式の計算方法を比較 ★★★ ---
                        """if iteration == 0 and i == 0: # 最初の1回だけ比較
                            print("--- Adjoint Method Comparison ---")
                            model.compare_adjoint_methods(opt[i], tf_idx)
                            print("---------------------------------")
                        # --- ★★★ 比較ここまで ★★★ ---"""
                        model.calculate_adjoint_dynamics(bodyclock_opt[i], tf_idx, t0_idx) # 逆方向に積分し、λTを決定
                        
                        
                    process_time_end = time.perf_counter() #処理時間計測、終了
                    print('step3処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示
                    """
                    # step4: スイッチング時間の感度を計算
                    dt_j_array = np.zeros(q)  # このイテレーションで使う微小移動dt_jを格納する配列
                    for j in range(q):
                        dt_j_list = []
                        for i, model in enumerate(models):
                            # step4: 感度計算のみ（step2,3は既に実行済み）
                            dt_j_N = model.calculate_dtj(j, t_j)
                            dt_j_list.append(dt_j_N)
                        
                        avg_dt_j = np.mean(dt_j_list)   # モデル間の平均を取って、そのスイッチ時間jの移動量を決定
                        dt_j_array[j] = avg_dt_j        # 一周分の微動値を入れる
                    """


                    """
                    step4 式に従ってコストJを減少させる最適な摂動(o˙u)を計算します。
                    """
                    process_time_start = time.perf_counter() #処理時間計測、開始
                    sens_tf_list = [] # 各モデルの感度の最終値を格納するリスト
                    # 後期の改善点ここから
                    # o・u = dJ/dI_tf　での正規化？を追加
                    for model in models: # 各モデルに対して、dt_jを計算する
                        sens_tf_list.append(abs(model.calculate_sensitivity_for_intensity_t_j(tf_idx)))
                        #print(f"lambda_tf: {model.lambda_t[tf_idx]}")
                        #print(f"df_dI")
                    #print(f"sens_tf_list :{sens_tf_list}")
                    dt_j_array = np.zeros(q)# このイテレーションで使うd_tの微小移動dl_jを格納する配列
                    for j in range(q):
                        sens_list = [] # 各モデルの感度を格納するリスト
                        for model in models: # 各モデルに対して、dt_jを計算する
                            sens_list.append((model.calculate_sensitivity_for_intensity_t_j(t_j[j]))/sens_tf_list[models.index(model)]) # 各モデルの感度を正規化してリストに追加
                        # 後期の改善点ここまで
                        #print(f"sens_list :{sens_list}")
                        dt_j_array[j] = np.mean(sens_list)              # 時刻t_j[j～j+1]のdJ/dIを入れる
                    process_time_end = time.perf_counter() #処理時間計測、終了
                    print('step4処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示
                    """
                    step5: スイッチング時間を調整する
                    """
                    process_time_start = time.perf_counter() #処理時間計測、開始
                    move_amount = (ts * dt_j_array / dt).astype(int) # dt_jを整数の値にする。
                    #print(f"  move amount: {move_amount}")           # 表示
                    
                    clipped_move_amount = np.clip(move_amount, -max_move, max_move) # np.clip(配列, 最小値, 最大値) で範囲内に収める
                    final_move = clipped_move_amount.astype(int) # 整数に変換
                    #print(f"  Final move amount: {final_move}")# デバッグ用に追加
                    t_j += final_move # t_jが最適化された時間の番号を指すように更新する
                    # ... move_amount, final_move, t_j += final_move の直後に追加 ...

                    # ここからt_jの時刻クリップ部分
                    for idx in range(q):
                        # 何日目かを計算
                        day_offset = idx // 2
                        """# その日のオフィス開始・終了時刻（絶対時刻で計算）
                        office_start = int(((pre_period + day_offset) * 24 + office_time[0]) / dt)
                        office_end   = int(((pre_period + day_offset) * 24 + office_time[1]) / dt)"""
                        # その日の家・オフィス開始・終了時刻（絶対時刻で計算）
                        day_start = int(((pre_period + day_offset) * 24 + day_time[0]) / dt)
                        day_end   = int(((pre_period + day_offset) * 24 + day_time[1]) / dt)
                        # クリッピング
                        t_j[idx] = np.clip(t_j[idx], day_start, day_end)
                    # ここまでt_jの時刻クリップ部分

                    print('t_j =' ,t_j)
                    process_time_end = time.perf_counter() #処理時間計測、終了
                    print('step5処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示
                    """
                    Step 6: ONがOFFを追い越した場合は削除せずクランプする（ON=OFF）
                    """
                    process_time_start = time.perf_counter() #処理時間計測、開始
                    
                    k = 0 # ループ用の値
                    while k < q - 1: # 配列の最後までチェックする (k+1 が配列の範囲内である必要があるため q-1 まで)
                        # 偶数インデックスkをON、k+1をOFFとみなす
                        if k % 2 == 0 and t_j[k] > t_j[k+1]:
                            # 追い越しをクランプで解決（ON=OFF）
                            t_j[k] = t_j[k+1]
                            k += 2
                            continue
                        # 逆にOFF<前のOFF/ONの順序を壊すケースも一応ガード
                        if k % 2 == 1 and t_j[k-1] > t_j[k]:
                            t_j[k-1] = t_j[k]
                            k += 1
                            continue
                        k += 1 # 問題がなければ、次のインデックスに進む
                    

                    """# 更新されたスケジュールを各モデルに適用
                    for i, model in enumerate(models):
                        updated_schedule = base_schedules[i].copy()
                        apply_optimized_intensities_to_schedule_t_j(
                            optimize_days, t0_idx, tf_idx, dt, office_time,
                            into_office[i], leave_office[i], lunch[i], lunch_fin[i], 
                            t_j, pre_optlux, i, updated_schedule,
                            wake[i], go_out_home[i], into_home[i], bedtime[i], minimum_lux
                        )
                        model.light_schedule = updated_schedule
                        model.recalculate_dynamics(t0_idx, tf_idx)
                    
                    process_time_end = time.perf_counter() #処理時間計測、終了
                    print('step6処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示"""
                    
                    # すると、前より微小に照度が最適化されたスケジュールがつくられる
                    """
                    step7: 更新されたスイッチング時間を用いて、システム方程式をx0から順方向に積分し、状態軌跡x(t)を決定します。
                    """
                    

                    """current_J = J_calc(models, bodyclock_opt, tf_idx, Jth)
                    J.append(current_J) # Jにj+1番目のJであるtotalを追加
                    print(f"Current Cost J = {current_J}")

                    if J[-1] > J[-2]:
                        cost_add_num += 1
                        if cost_add_num > cost_add_allow:                        # コスト増加時は終了
                            print("コストが増加したため、前のステップで終了します。")
                            break
                    goal_achieved_num = 0
                    for i, model in enumerate(models):
                        if model.goal_achieved == True:
                            goal_achieved_num += 1
                    if goal_achieved_num == len(models):
                        goal_complete = True
                        print("収束しました。")
                        break
                    if (0 <= J[-2] - J[-1] < J_slight_tremor): # J<0.01 か、ΔJ<0.00001のとき終了
                        print("Jの変化量が小さすぎるため、前のステップで終了します。")
                        break"""

                #print('light_schedule =' ,models[0].light_schedule)

                """if iteration == max_iterations - 1:
                    print("Max iterations reached.")""" # 最適化回数が上限に達した場合
                # 他人のスケジュールを使う際のコード
                #for i in range(len(taux_diff)):
                #    modelz = vdp_forger99_model(taux_diff[i], sim_time, dt)#各個人のインスタンス生成。パラメーターが設定される。
                #    modelz.integrateModel(sim_time, initial = [1.0, 1.0, 0])#引数は24時間 × n日ぶんの意。モデルを時間単位ごとに順方向積分し、モデルに入れ、位相を計算する。
                #    models.append(modelz)
                for i,model in enumerate(models):
                    model.finalcalc(t0_idx, tf_idx)


                # --- 最適化後の最終コストを取得 ---
                final_J = J[-1]

                process_time_start = time.perf_counter() #処理時間計測、開始
                # 以上までで最適化スケジュールが完成するので、そのスケジュールを用いた作図を↓と同様に行う。
                for i, model in enumerate(models): # ★ enumerateを使って、モデルのインデックスも取得
                    tsdf = model.getTS() # Time、Light_Level (lux)、Phase (radians)、R (振幅)、n (光活性化変数) を列とするpandasデータフレーム取得する。
                    
                    #以下は図(アクトグラム)を描くためのコード
                    fig = plt.figure(figsize=(6.4, 4.8)) # ★ figオブジェクトを取得するために、plt.figure()を変数に代入
                    ax = plt.gca()
                    start_day_marker = pre_period 
                    end_day_marker = pre_period + optimize_days - 1

                    acto = actogram(ax, tsdf, 
                                    opt_start_day=start_day_marker, 
                                    opt_end_day=end_day_marker
                                    )

                    # --- ★★★ ここからが追加・修正部分 ★★★ ---
                    
                    # グラフのタイトルを設定
                    plt.title(f'Optimized Schedule for Model {i+1} (taux={model.taux})')
                    
                    # fig.text()を使って、グラフの下部にJの値を書き込む
                    # Jの値が数値の場合のみフォーマットする
                    if isinstance(final_J, (int, float)):
                        j_text = f"Final Cost J = {final_J:.4f}, Each J = {Each_J[i]:.4f}"
                    else:
                        j_text = f"Final Cost J = {final_J}"

                    fig.text(
                        0.5,                             # x座標: 0.5 (図の水平方向の中央)
                        0,                            # y座標: 0 (図の非常に下の方)
                        j_text,                          # 表示するテキスト
                        ha='center',                     # 水平方向の揃え: 中央揃え
                        va='bottom',                     # 垂直方向の揃え: 下揃え
                        fontsize=12,
                        color='dimgray'
                    )
                    
                    # レイアウトの調整
                    # tight_layout()の代わりに、subplots_adjust()で手動調整する方が確実
                    plt.tight_layout() # 上下のマージンを調整
                    # --- ★★★ 追加・修正ここまで ★★★ ---
                    
                    """  体内時計の位相を別グラフで表示するためのコード。エラーが出るのでコメントアウト
                    ...
                    """
                    
                    # plt.show() は、すべてのグラフの生成が終わった後に一度だけ呼び出すのが一般的
                    fig.savefig(f'論文用追加/モデル{i+1}_全員達成{goal_complete}_目標達成{model.goal_achieved}_ONOFF時刻初期値{pre_ON_OFF_time}_最適化照度{pre_optlux}_最低照度{minimum_lux}_最適化日数{optimize_days}_ステップサイズ{ts}_J{final_J:.4f}_Each J{Each_J[i]:.4f}.svg') # グラフを保存する
                    #plt.show()
                    plt.close(fig) # 各図を閉じる。メモリを節約するため。
                process_time_end = time.perf_counter() #処理時間計測、終了
                print('表作成処理時間：{:.3f}'.format((process_time_end-process_time_start))) #分単位で表示

                    # 以上までで最適化スケジュールが完成するので、そのスケジュールを用いた作図を↓と同様に行う。
                """
                for model in models:
                    tsdf=model.getTS() # Time、Light_Level (lux)、Phase (radians)、R (振幅)、n (光活性化変数) を列とするpandasデータフレーム取得する。
                    
                    #以下は図(アクトグラム)を描くためのコード
                    plt.figure()
                    ax=plt.gca()
                    start_day_marker = pre_period 
                    end_day_marker = pre_period + optimize_days -1 # 4+7-1 = 10日目

                    acto=actogram(ax, tsdf, 
                                opt_start_day=start_day_marker, 
                                opt_end_day=end_day_marker
                                )
                    #acto=actogram(ax, tsdf) # アクトグラムというあの独特なグラフを描くための関数を呼び出す。

                    plt.title('Forger 1999 VDP Entrainment under Regular Light Conditions')
                    plt.tight_layout()

                    体内時計の位相を別グラフで表示するためのコード。エラーが出るのでコメントアウト
                    fig_acto, ax_acto = plt.subplots() # アクトグラム用の図と軸
                    acto_obj = actogram(ax_acto, tsdf)
                    ax_acto.set_title(f"Actogram for Model {i+1} (taux={model.taux})")
                    
                    # 3. 新しいメソッドを呼び出して、時系列グラフをプロット
                    fig_dyn, ax_dyn = acto_obj.plot_rhythm_dynamics(
                        title_suffix=f" for Model {i+1} (taux={model.taux})"
                    )
                """
                #plt.show()
whole_time_end = time.perf_counter() #処理時間計測、終了
print('全体処理時間：{:.3f}'.format((whole_time_end-whole_time_start))) #分単位で表示

# --- ここから追加: 実行時間をログファイルに保存 ---
from datetime import datetime
log_line = f"{datetime.now().isoformat()} total_seconds={whole_time_end-whole_time_start:.3f}\n"
with open("run_times.log", "a") as lf:
    lf.write(log_line)
# --- ここまで追加 ---