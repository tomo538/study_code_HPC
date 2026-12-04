import numpy as np
import scipy as sp

a = 11.23456789
b = round(a,1)
c = [1,2,3,4,5,6,7,8,9,0,11,12,13,14,15,16,17,18,19,10]
d = round(a*10)

l_j = np.zeros((63,2))    # l_j(点灯時のidx, 照度)照明の照射開始時刻(時間刻み)の配列番号を格納
for i in range(9*7):
    l_j[i,0] = 960 + ((9 + (i % 9) + (i // 9)*24) / 0.1)           # ここに照度の時刻のidx
    l_j[i,1] = 450   # 最適化前の照度

print(l_j)