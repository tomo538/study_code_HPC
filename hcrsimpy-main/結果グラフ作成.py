import os
import matplotlib.pyplot as plt
import matplotlib

# 日本語フォントを指定（IPAexGothicがインストールされている場合）
matplotlib.rcParams['font.family'] ='MS Gothic'

# 対象ディレクトリ
#target_dir = "本実験提案コスト増加揃え結果"
target_dir = "本実験先行改2結果"


"""ts_pattern              = [7.5, 10, 12.5, 15, 20, 25, 30, 35]# 8種 大きい方がよい
#ts_pattern              = [50, 60, 75, 100]# 8種 大きい方がよい
min_lux_pattern         = [0,15,30,50]# 2種　小さい方がよい
max_lux_pattern         = [1000, 10000]#, 10000]# 2種　どちらでもほとんど差はない
pre_optlux_pattern      = [0, 150, 200, 250, 300, 500, 1000]#,   7種 150付近が一番多い
optimize_days_pattern   = [7, 8, 9, 10, 11, 12]#  6種"""

optimize_days_pattern   = [7, 8, 9, 10, 11, 12]#,,   6種
pre_optlux_pattern      = [400,500,600,700,800,900,1000]# 7種 　1000,900,800,700,600,500,400,300,200は完了
pre_ONOFF_time_pattern  = [[0, 0]]
ts_pattern              = [0.3, 0.5, 1, 1.5, 2, 3, 5, 7.5]# 8種
min_lux_pattern         = [0,15,30,50]# 2種　小さい方がよい

""", [0, 2], [0, 4], [0, 6],
                          [2, 0], [2, 2], [2, 4], 
                          [4, 0], [4, 2], [6, 0], ]#  10種"""

pattern_num = int(len(ts_pattern) * len(min_lux_pattern) * len(pre_ONOFF_time_pattern) * len(pre_optlux_pattern) * len(optimize_days_pattern))

counts = []
labels = []

search_target = pre_optlux_pattern

#モデル1_全員達成False_目標達成False_ONOFF時刻初期値[0, 0]_最適化照度400_最低照度0_最適化日数7_ステップサイズ0.3_J1.4166_Each J0.6263
for current_value in search_target:
    target_labels = [
        "モデル1",
        "全員達成True",
        f"最適化前照度{current_value}_",
    ]

    svg_files = [f for f in os.listdir(target_dir) if f.endswith('.svg')]

    count = 0
    for f in svg_files:
        if all(label in f for label in target_labels):
            count += 1
    print("該当数",count,"母数",pattern_num)


    counts.append((count/pattern_num) * 100)
    labels.append(str(current_value))

# グラフ描画・保存
plt.figure(figsize=(10,5))
plt.bar(labels, counts, color='darkturquoise')
plt.xlabel("最適化前照度[lux]", fontsize=20)
plt.ylabel("目標達成割合[%]", fontsize=20)
plt.xticks(rotation=45, fontsize=20)
plt.yticks(fontsize=20)
plt.tight_layout()
plt.savefig("pre_optlux_count_bar.svg")
plt.close()