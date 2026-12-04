import pylab as plt


from HCRSimPY.plots import *
from HCRSimPY.light_schedules import *
from HCRSimPY.light_schedules import LuminusPreOptimised
from HCRSimPY.light_schedules import J_calc
from HCRSimPY.light_schedules import apply_optimized_intensities_to_schedule
from HCRSimPY.models import *
from HCRSimPY.plots import actogram
from tqdm import tqdm


#print関数で10000個まで要素を省かずに記述させる
np.set_printoptions(threshold=10000)
ts_pattern = [500000, 1000000, 1500000, 2000000, 5000000]# 5種
#min_lux_pattern = [0, 1, 50, 200, 300]# 5種
#max_lux_pattern = [1000, 10000]# 2種
pre_optlux_pattern = [0, 150, 250, 300, 500, 1000]# 7種 200しかやってなかった 
optimize_days_pattern = [1]#19, 22, 23, 24, 25]# 11種

Optimization_conditions = [pre_optlux_pattern]

# 最適化条件3種のループ

for c in tqdm(range(len(Optimization_conditions))):
    print(f"--- {c+1}番目の最適化条件: {Optimization_conditions[c]} ---")
    # 最適化条件の一つをその要素数[5,2,7]ぶんループ
    for b in tqdm(range(len(Optimization_conditions[c]))):
        print(f"--- 要素{Optimization_conditions[c]}: {Optimization_conditions[c][b]} ---")
        # 最適化日数11種のループ
        for d in tqdm(range(len(optimize_days_pattern))):
            print(f"--- {d+1}番目の最適化日数: {optimize_days_pattern[d]} ---")
            # ステップサイズ5種のループ
            for a in tqdm(range(len(ts_pattern))): 
                print(f"--- {a+1}番目のステップサイズ: {ts_pattern[a]} ---")
                # taux_diff = [23.8] # 他人のスケジュールを使うときの関数
                pre_period      = 1     # 準備期間の日数[days]
                dt              = 0.1   # 時間の最小
                ts              = ts_pattern[a]    # ステップサイズ
                Jth             = 0.01  # Jの目標位相との差の目標
                optimize_days   = optimize_days_pattern[d]     # 最適化制御を行う日数。その後はあまり。
                sim_time        = 24*(pre_period + optimize_days + 1) # シミュレーション期間(月曜からスタート)
                #office_time     = [9, 18]   # 最適化を受ける時間帯はオフィス時間と仮定
                t0_idx          = int(24 * pre_period / dt) # 最適化開始のidx
                tf_idx          = int((24 * (pre_period + optimize_days)) / dt)   # 最適化終了のidx


                min_lux         = 150
                max_lux         = 1000
                
                max_iterations  = 1     # 無限ループ防止
                J_slight_tremor = 0.00001   # Jの変化量が小さすぎる場合、ループ終了
                cost_add_allow  = 2     # コスト増加の許容回数
                cost_add_num    = 0     # コストの増加回数
                max_move        = 50    # 最適化の移動距離を制限
                # 最初の体内時計のスケジュール用時間と、それに合わせた初期体内時計の位相と、目標の時間が必要。
                back_time       = 8    # 最適化開始時刻からの過去時間[hours]。opt_tの8時間前
                opt_t           = 24-back_time    # 準備中の時間帯決める？(opt_t時の位相を目標位相とする)

                
                taux            = [23.8, 24.1, 24.3] #体内時計の設定。個人差を表す。
                # 最適化する予定となる時間帯の初期化
                homelux     = [150, 150, 150]   # 家の照明の明るさ
                if Optimization_conditions[c] == pre_optlux_pattern:
                    pre_optlux         = Optimization_conditions[c][b]
                else:
                    pre_optlux         = 150
                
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
                if Optimization_conditions[c] == pre_optlux_pattern:
                    pre_optlux         = Optimization_conditions[c][b]
                else:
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

                office_time = [int(np.min(into_office)), int(np.max(leave_office)+1)] # オフィス時間の最小値と最大値を取得
                print("オフィス時間:", office_time)
                worktime        = office_time[1] - office_time[0] # オフィス時間の長さを計算
                q               = int(worktime * optimize_days)  # 照明の制御回数qを設定する
                print ("照明の制御回数:", q)
                print("worktime:", worktime)

                l_j = np.zeros((q,2))    # l_j(点灯時のidx, 照度)照明の照射開始時刻(時間刻み)の配列番号を格納
                for i in range(q):
                    day_offset = i // worktime # 0日目, 1日目, ...
                    hour_offset = i % worktime # 0時間目, 1時間目, ...

                    # (pre_period + day_offset)日目の、office_time[0] + hour_offset 時
                    abs_hour = (pre_period + day_offset) * 24 + (office_time[0] + hour_offset) # 絶対時間を計算
                    l_j[i, 0] = int(abs_hour / dt)         # # l_jの時間のidxを計算
                    l_j[i,1] = pre_optlux   # 最適化前の照度


                # LightFunReg=lambda t: RegularLightFixed(t,intensity,wake,duration)  # 無名関数。defと同じ。tが引数、↓ここに式。ここでは、代わりに他の関数(式群)をいれている。
                # LightFunReg=lambda t: LuminusPreOptimised(t, homelux, pre_optlux,
                #        wake, go_out_home, into_office, lunch, lunch_fin, leave_office, into_home, bedtime, 
                #        wake_holi, go_out_home_holi, into_home_holi, Bedtime_holi)
                # LightFunRegに照明スケジュール(Intensity*val)が格納されている。
                # forgerの処理でLightFunRegがself.lightscheduleという名前になる


                models = []     # 体内時計の個数分の個人インスタンスを作成
                opt = []        # 目標とする位相を格納[-0.922, 0.492, 0.037],[-1.026, 0.315, 0.037],[-1.084, 0.145, 0.037]    [23.8,24.0,24.2]の並び順　[1,1,0]の約8時間後の位相
                base_schedules = []
                stable_initial_state = [[], []] # 過渡状態からの初期値を格納する
                for i in range(len(taux)):
                    # 各個人のインスタンスを生成。初期状態を設定する。
                    model = vdp_forger99_model(taux[i], sim_time, dt)       #各個人のインスタンス生成。パラメーターが設定される。
                    base_schedule = np.array([RegularLightSimple(t,wake[i],bedtime[i] - wake[i],opt_t, 10000)for t in model.ts])
                    model.light_schedule = base_schedule # 初期スケジュールを設定
                    #print(f"モデル {i+1} の初期スケジュール: {base_schedule}") # デバッグ用に追加
                    stable_initial_state = model.integrateTransients(back_time, numdays=20) # 過渡状態を取り除くためにモデルを50日間積分し、初期条件として使用する終点を返す。
                    initial = stable_initial_state[0]   # 過渡状態から、初期位相(0時の位相)を取得
                    opt.append(stable_initial_state[1]) # 過渡状態から、目標位相(opt_t時の位相)を取得


                    #　ここから自由なスケジュールに書き変える
                    base_schedule = np.array([LuminusPreOptimised(t, homelux[i], pre_optlux, t0_idx, opt_t, dt, 
                        wake[i], go_out_home[i], into_office[i], lunch[i], lunch_fin[i], leave_office[i], into_home[i], bedtime[i], 
                        wake_holi[i], go_out_home_holi[i], into_home_holi[i], Bedtime_holi[i]) 
                        for t in model.ts
                    ])# 初期スケジュールを作成
                    base_schedules.append(base_schedule) # スケジュールを入れる
                    initial_schedule = apply_optimized_intensities_to_schedule(base_schedules[i], l_j, dt, lunch_times=[lunch[i], lunch_fin[i]], office_times=[into_office[i], leave_office[i]], pre_period=pre_period, optimize_days=optimize_days) # 最適化前のスケジュールを作成
                    model.light_schedule = initial_schedule        # 初期スケジュールを設定
                    model.integrateModel(sim_time, initial) #引数は24時間 × n日ぶんの意。モデルを時間単位ごとに順方向積分し、モデルに入れ、位相を計算する。
                    models.append(model)                                    # インスタンスをmodels配列に格納
                    #print("初期位相 = ", initial) # 初期位相を表示
                    #print("目標位相 = ", opt[i])


                J = []                                  # コスト関数
                initial_J = J_calc(models, opt, tf_idx) # Jの初期値を求める
                J.append(initial_J)                     # Jに入れる






                # ここから最適化処理のstep2～7のループ
                for iteration in range(max_iterations): # このループで一周(q個ぶんのl_j)回すこれを条件満たすまで繰り返す。
                    print(f"--- Iteration {iteration + 1} ---")
                    # step2 スイッチング時間を用いて、システム方程式をx0から順方向に積分し、状態軌跡x(t)を決定します。

                    for i,model in enumerate(models):
                        current_schedule = apply_optimized_intensities_to_schedule(base_schedules[i], l_j, dt, lunch_times=[lunch[i], lunch_fin[i]], office_times=[into_office[i], leave_office[i]], pre_period=pre_period, optimize_days=optimize_days)
                        model.light_schedule = current_schedule
                        model.recalculate_dynamics(t0_idx, tf_idx)
                    for i,model in enumerate(models):# 各インスタンスに操作するためのループ
                        # step3
                        model.calculate_adjoint_dynamics(opt[i], tf_idx, t0_idx)
                    
                    dl_j_array = np.zeros(q)# このイテレーションで使うd_tの微小移動dl_jを格納する配列
                    for j in range(q):
                        start_idx = int(l_j[j, 0])
                        end_idx = start_idx + int(1/dt)
                        sens_list = [] # 各モデルの感度を格納するリスト
                        for model in models: # 各モデルに対して、dl_jを計算する
                            sens_list.append(model.calculate_sensitivity_for_intensity(start_idx, end_idx))
                            
                        #print(f"sens_list :{sens_list}")
                        dl_j_array[j] = np.mean(sens_list)              # 時刻l_j[j～j+1]のdJ/dIを入れる
                        #for i in range(len(dl_j_list)): # 重みづけを変えたいとき用
                        #avg_dl_j = 0
                        #avg_dl_j += (dl_j_list[0]*0.6) + (dl_j_list[1]*0.25) + (dl_j_list[2]*0.15)
                        # モデル間の平均を取って、照度の移動量を決定
                        # 一周分の微動値が入る
                    
                    #print(f"dl_j_array :{dl_j_array}")
                    # step5 照明スケジュールのある時間帯における照度をずらす
                    move_amount = (ts * dl_j_array).astype(int) # dl_jを整数の値にする。
                    #print(f"  move amount: {move_amount}")           # 表示
                    clipped_move_amount = np.clip(move_amount, -max_move, max_move) # np.clip(配列, 最小値, 最大値) で範囲内に収める
                    final_move = clipped_move_amount.astype(int) # 整数に変換
                    print(f"  Final move amount: {final_move}")# デバッグ用に追加
                    l_j[:, 1] += final_move # l_jが最適化された時間の番号を指すように更新する
                    l_j[:, 1] = np.clip(l_j[:, 1], min_lux, max_lux) # 明るさの上下限制限


                    "ここやってる"
                    # ここで光スケジュールに変化を反映
                    for i, model in enumerate(models):
                        updated_schedule = apply_optimized_intensities_to_schedule(base_schedules[i], l_j, dt,
                                lunch_times=[lunch[i], lunch_fin[i]], office_times=[into_office[i], leave_office[i]], pre_period=pre_period,  optimize_days=optimize_days)
                        model.light_schedule = updated_schedule
                        model.recalculate_dynamics(t0_idx, tf_idx)

                        # すると、前より微小に照度が最適化されたスケジュールがつくられる
                        # step7
                    current_J = J_calc(models, opt, tf_idx)
                    J.append(current_J) # Jにj+1番目のJであるtotalを追加
                    print(f"Current Cost J = {current_J}")

                    if J[-1] > J[-2]:
                        cost_add_num += 1
                        if cost_add_num > cost_add_allow:                        # コスト増加時は終了
                            print("コストが増加したため、前のステップで終了します。")
                            break
                    if J[-1] < Jth:
                        print("収束しました。")
                        break
                    if (0 < J[-2] - J[-1] < J_slight_tremor): # J<0.01 か、ΔJ<0.00001のとき終了
                        print("Jの変化量が小さすぎるため、前のステップで終了します。")
                        break
                #print('light_schedule =' ,models[0].light_schedule)

                if iteration == max_iterations - 1:
                    print("Max iterations reached.") # 最適化回数が上限に達した場合
                # 他人のスケジュールを使う際のコード
                #for i in range(len(taux_diff)):
                #    modelz = vdp_forger99_model(taux_diff[i], sim_time, dt)#各個人のインスタンス生成。パラメーターが設定される。
                #    modelz.integrateModel(sim_time, initial = [1.0, 1.0, 0])#引数は24時間 × n日ぶんの意。モデルを時間単位ごとに順方向積分し、モデルに入れ、位相を計算する。
                #    models.append(modelz)
                for i,model in enumerate(models):
                    model.finalcalc(t0_idx, tf_idx)


                # --- 最適化後の最終コストを取得 ---
                final_J = J[-1]
                                # THE_CODE.py の作図ループ内

                # ... (final_J の取得の後) ...

                for i, model in enumerate(models):
                    tsdf = model.getTS()
                    
                    # --- 1. アクトグラムのプロット ---
                    fig_acto = plt.figure(figsize=(12, 5))
                    ax_acto = plt.gca()
                    acto = actogram(ax_acto, tsdf, ...)
                    # ... (アクトグラムのタイトルやJの値の書き込み) ...
                    
                    # アクトグラムを保存
                    fig_acto.savefig(f"actogram_model_{i+1}.png")
                    plt.close(fig_acto) # アクトグラムの図を閉じる


                    # --- ★★★ ここからが位相グラフのプロット ★★★ ---

                    # 2. 位相（x, xcのダイナミクス）グラフのプロット
                    # actogramオブジェクトはすでにtsdfを持っているので、それを利用する
                    # (acto_objという変数名にしておくと分かりやすい)
                    acto_obj = actogram(ax_acto, tsdf) # 描画はしないが、メソッド呼び出しのためにインスタンス化
                    
                    fig_dyn, ax_dyn = acto_obj.plot_rhythm_dynamics(
                        title_suffix=f" for Model {i+1} (taux={model.taux})"
                    )
                    
                    # 位相グラフを保存
                    fig_dyn.savefig(f"dynamics_model_{i+1}.png")
                    plt.close(fig_dyn) # 位相グラフの図を閉じる
                    """
                # 以上までで最適化スケジュールが完成するので、そのスケジュールを用いた作図を↓と同様に行う。
                for i, model in enumerate(models): # ★ enumerateを使って、モデルのインデックスも取得
                    tsdf = models[i].getTS() # Time、Light_Level (lux)、Phase (radians)、R (振幅)、n (光活性化変数) を列とするpandasデータフレーム取得する。
                    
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
                    plt.title(f'Optimized Schedule for Model {1} (taux={models[i].taux})')
                    
                    # fig.text()を使って、グラフの下部にJの値を書き込む
                    # Jの値が数値の場合のみフォーマットする
                    if isinstance(final_J, (int, float)):
                        j_text = f"Final Cost J = {final_J:.4f}"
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
                    
                    #  体内時計の位相を別グラフで表示するためのコード。エラーが出るのでコメントアウト

                    
                    
                    # plt.show() は、すべてのグラフの生成が終わった後に一度だけ呼び出すのが一般的
                    fig.savefig(f'実行結果c23.8/モデル{i+1}_目標達成{models[i].goal_achieved}_最低照度{min_lux}_最大照度{max_lux}_最適化前照度{pre_optlux}_最適化日数{optimize_days}_ステップサイズ{ts}.png') # グラフを保存する
                    #plt.show()
                    plt.close(fig) # 各図を閉じる。メモリを節約するため。

                    # 以上までで最適化スケジュールが完成するので、そのスケジュールを用いた作図を↓と同様に行う。
                    """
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