import os

# 対象ディレクトリ
target_dir = "修士条件"#maxmove撤廃結果先行

# カウントしたいラベルをリストで指定（例を変更して使ってください）
optimize_days_pattern = [5,6,7]#,,   6種
pre_optlux_pattern = [400,500,600,700,800,900,1000]# 7種 　1000,900,800,700,600,500,400,300,200は完了
pre_ONOFF_time_pattern = [[0, 0], [0, 2], [0, 4], [0, 6],
                          [2, 0], [2, 2], [2, 4], 
                          [4, 0], [4, 2], [6, 0], ]#  10種
ts_pattern = [0.3, 0.5, 1, 1.5, 2, 3, 5, 7.5]# 8種
minimum_lux_pattern = [0,15,30,50]

search_target = optimize_days_pattern

for i in range(len(search_target)):
    current_value = search_target[i]
    target_labels = [
        "全員達成True",
        f"最適化日数{current_value}",
    ]
    """"目標達成True",
        "最適化前照度400",
        "最適化日数7",
        "ステップサイズ0.3"
        ]"""

    # SVGファイル一覧を取得
    svg_files = [f for f in os.listdir(target_dir) if f.endswith('.svg')]

    # ラベル一致ファイルをカウント
    count = 0
    matched_files = []
    for f in svg_files:
        if all(label in f for label in target_labels):
            count += 1
            matched_files.append(f)

    print(f"指定したラベル {target_labels} に一致するファイル数: {count}個")
    """if count > 0:
        print("一致したファイル名一覧:")
        for fname in matched_files:
            print("  ", fname)"""