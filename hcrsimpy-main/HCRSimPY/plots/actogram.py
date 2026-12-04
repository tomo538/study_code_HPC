"""

This class can be used to make some actogram plots of circadian rhythms


CBT=DLMO+7hrs
CBT=DLMO_mid+2hrs
CBT=circadian phase pi in the model
DLMO=circadian phase 5pi/12=1.309 in the model

"""

import sys
from builtins import map
from builtins import object
from builtins import range
from math import *

import numpy as np
import pylab as plt
import scipy as sp
from scipy.integrate import *


class actogram(object):

    def __init__(self, ax, tsdf, threshold=10.0, opt_start_day=None, opt_end_day=None):#引数追加
        """Pandasデータフレームとして与えられた時系列データから、
        Time、Phase、Light_Levelの列を持つアクトグラムオブジェクトを作成します。
        列は複数あっても構いませんが、少なくともこれらの列が必要です。
        Timeは時間単位で、Phaseはラップされていないラジアン単位の位相、光レベルはルクス単位で指定します。
        """
        self.tsdf = tsdf
        self.num_days = ceil(tsdf['Time'].iloc[-1] / 24.0) # シミュレーション日数。小数点切り上げた整数
        self.threshold = threshold #光を受けてるか否かの閾値[lx]
        self.ax = ax # アクトグラムを描画するための座標軸オブジェクト

        # グラフを設定。内容はまだ。
        self.ax.set_ylim(0, self.num_days) # y軸の範囲を0から日数までに設定
        self.ax.set_xlim(0, 48) # 48時間分のアクトグラムを表示
        self.ax.set_yticks(np.arange(self.num_days)) # y軸の目盛りを設定
        ylabels_list = list(range(1, int(self.num_days) + 1)) # y軸のラベルを1からnum_daysまでの整数に設定
        ylabels_list.reverse()  # ラベルを逆順にして、上から下に日数が増えるようにする
        self.ax.set_yticklabels(ylabels_list) # y軸のラベルを設定
        self.ax.set_xticks(np.arange(0, 48 + 6, 6)) # x軸の目盛りを6時間ごとに設定
        xlabels_list = list(range(0, 30, 6)) + list(range(6, 30, 6)) # x軸のラベルを0から24まで6時間ごとに設定を2回で48時間時間
        self.ax.set_xticklabels(xlabels_list) # x軸のラベルを設定
        self.ax.set_xticks(np.arange(0, 48, 1), minor=True) # x軸のマイナー目盛りを1時間ごとに設定

        self.ax.yaxis.grid(True, linewidth=1.0, color='k') # y軸のグリッド線を設定
        self.ax.xaxis.grid(True, which='minor', linestyle='-', color='blue', alpha=0.1) # x軸のグリッド線を設定
        self.ax.plot(24.0 * np.ones(100),np.linspace(0,self.num_days,100),
            ls='--',lw=2.0,color='black',zorder=9)
        
        # 最適化期間の線を描画する
        if opt_start_day is not None and opt_end_day is not None:
            self.add_optimization_period_marker(opt_start_day, opt_end_day)

        # 照明スケジュールを色付きの長方形として軸に追加
        self.addLightSchedule()
        # DLMOとCBTをグラフに追加
        self.dlmo = self.addCircadianPhases()

    def getRectangles(self, timeon, timeoff, colorIn='yellow'):
        bottom_x = fmod(timeon, 24.0)
        bottom_y = self.num_days - int(timeon / 24.0) - 1
        r1 = plt.Rectangle((bottom_x, bottom_y), timeoff -
                            timeon, 1, fc=colorIn, alpha=0.5)
        r2 = plt.Rectangle((bottom_x + 24.0, bottom_y),
                            timeoff - timeon, 1, fc=colorIn, alpha=0.5)
        return ((r1, r2))

    def addRect(self, timeon, timeoff, colorIn='yellow'):
        """軸に四角形を追加するために使用されます"""
        r = self.getRectangles(timeon, timeoff, colorIn)
        self.ax.add_patch(r[0])
        self.ax.add_patch(r[1])

    """作った関数ここから"""
    # --- ここからが新しいヘルパーメソッド群 ---

    def add_optimization_period_marker(self, start_day, end_day):
        """最適化期間を示す赤い横線をアクトグラムに追加する。"""
        
        # --- 開始日の線 ---
        # y座標は、該当日付の下側の境界線になる
        # アクトグラムのy軸は下が0、上がnum_daysなので、
        # (例) 4日目(day 4)の下に線を引く場合、y座標は (num_days - 4)
        y_start = self.num_days - start_day
        
        # x座標はグラフの左端から右端まで (0時から48時まで)
        self.ax.hlines(y=y_start, xmin=0, xmax=48, 
                        colors='red', linestyles='-', linewidth=2.0, zorder=11)

        # --- 終了日の線 ---
        # 終了日の「下」に線を引くので、y座標は (num_days - (end_day + 1)) のようになる
        # 例えば7日間の最適化なら、4日目から10日目まで。11日目の朝に終わるので、
        # 10日目の下に線を引くイメージ。
        y_end = self.num_days - (end_day + 1)
        
        self.ax.hlines(y=y_end, xmin=0, xmax=48, 
                        colors='red', linestyles='-', linewidth=2.0, zorder=11)

    def _lux_to_db(self, lux, reference_lux=1.0, zero_lux_db=-40.0):
        """照度（ルクス）をデシベルスケールに変換する。"""
        if lux <= 0:
            return zero_lux_db
        return 10 * np.log10(lux / reference_lux)

    def _hex_int_to_color_code(self, hex_int):
        """0-15の整数を、3桁の16進数カラーコードに変換する。"""
        if not (0 <= hex_int <= 15):
            return '#000' # 範囲外は黒にする
        hex_char = format(hex_int, 'x')
        return f"#{hex_char}{hex_char}{hex_char}"

    def _get_color_for_lux(self, lux):
        """光の強度(lux)から、16段階のカラーコードを決定する。"""
        # 0.1 lux (-10 dB) から 10000 lux (40 dB) までを0-15の16段階に分ける
        min_db = 10
        max_db = 30.0
        
        db_value = self._lux_to_db(lux)
        db_clipped = np.clip(db_value, min_db, max_db)
        normalized_value = (db_clipped - min_db) / (max_db - min_db)
        level = int(normalized_value * 15.999)
        
        return self._hex_int_to_color_code(level)

    # --- ここが新しい addLightSchedule メソッド ---
    def addLightSchedule(self):
        """
        照明スケジュールを、光の強度を16段階で表現した
        色付きの長方形として軸に追加します。
        """
        light_levels = np.array(self.tsdf['Light_Level'])
        time_data = np.array(self.tsdf['Time'])
        
        start_time = time_data[0]
        current_color = self._get_color_for_lux(light_levels[0])

        for i in range(1, len(light_levels)):
            new_color = self._get_color_for_lux(light_levels[i])
            day_changed = int(time_data[i] / 24.0) != int(time_data[i-1] / 24.0)

            if new_color != current_color or day_changed:
                end_time = time_data[i] # 境界を明確にするため i-1 ではなく i にする
                
                # 非常に暗い色は描画しない（背景色とする）
                if current_color > '#111':
                    self.addRect(start_time, end_time, colorIn=current_color)
                else:
                    self.addRect(start_time, end_time, colorIn='black')
                
                start_time = time_data[i]
                current_color = new_color

        # 最後の区間を描画
        end_time = time_data[-1]
        if current_color > '#111':
            self.addRect(start_time, end_time, colorIn=current_color)



    # 体内時計の波を表示するためのメソッド
    def plot_rhythm_dynamics(self, title_suffix=""):
        """
        このアクトグラムが保持するデータ(self.tsdf)から、
        状態変数xとxcの時系列グラフを新しいウィンドウでプロットする。
        
        Args:
            title_suffix (str, optional): 
                グラフタイトルの末尾に追加する文字列。
                (例: " - Initial")
        
        Returns:
            matplotlib.figure.Figure: 生成された図(figure)オブジェクト。
            matplotlib.axes._axes.Axes: 生成された軸(axes)オブジェクト。
        """
        
        # --- データの準備 (インスタンスのプロパティから取得) ---
        time = self.tsdf['Time']
        x = self.tsdf['x']
        xc = self.tsdf['xc']
        
        # --- 新しい図と軸を生成 ---
        # アクトグラムとは別のウィンドウで表示するため
        fig, ax = plt.subplots(figsize=(15, 5))
        
        # --- x と xc をプロット ---
        ax.plot(time, x, label='State x (Core Body Temp)', color='royalblue')
        ax.plot(time, xc, label='State xc (Complementary)', color='seagreen', linestyle='--')
        
        # --- グラフの装飾 ---
        base_title = "Circadian Rhythm Dynamics"
        if title_suffix:
            base_title += title_suffix
        
        ax.set_title(base_title, fontsize=16)
        ax.set_xlabel("Time (hours)", fontsize=12)
        ax.set_ylabel("State Variable Value", fontsize=12)
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)
        
        # x軸の目盛りを24時間（1日）ごとに設定
        max_time = time.iloc[-1]
        ax.set_xticks(np.arange(0, max_time + 24, 24))
        ax.set_xlim(0, max_time)
        
        # y軸の範囲を適切に設定
        y_min = min(x.min(), xc.min()) - 0.2
        y_max = max(x.max(), xc.max()) + 0.2
        ax.set_ylim(y_min, y_max)
        
        plt.tight_layout()
        # plt.show() はメインスクリプト側で制御する方が柔軟性が高いので、
        # ここではコメントアウトしておくか、削除します。
        
        return fig, ax

    """作った関数ここまで"""

    def addCircadianPhases(self, tsdf2=None, col='blue'):
        """
        このメソッドは、概日周期のセットを軸に追加するために使用できます。時系列データフレームを渡してください。
        光データは同一であると想定しており、比較モデル用に概日周期マーカーのセットを別途追加するだけです。
        addCircadian(self, tsdf2=None, col='blue')
        """

        if (tsdf2 is None):
            tsdf2 = self.tsdf

        # 推定dlmo時間を与える関数を見つける
        dlmo_func = sp.interpolate.interp1d(    # 線形補間を行う関数
            np.array(
                tsdf2['Phase']), np.array(
                tsdf2['Time']), bounds_error=False)

        real_days = self.tsdf['Time'].iloc[-1] / 24.0 # シミュレーション日数を計算

        "実験に合わせて調節する必要がある"
        # DLMOとCBTの時間を計算する  ただ、作図してるだけなので、計算は別のところと同調させる必要がある。
        if (tsdf2.Phase.iloc[0] < 1.309):
            # 1.309をDLMOのセミ位相として用いたすべてのDLMO位相
            # np.arange(初期値、終端値、ステップ幅)よって、DLMOの初期値は1.309≒5π/12
            dlmo_phases = np.arange(1.309, real_days * 2.0 * np.pi, 2 * np.pi) # DLMO位相の配列
            dlmo_times = np.array(
                list(([fmod(x, 24.0) for x in list(map(dlmo_func, dlmo_phases))]))) # 
            dlmo_times = dlmo_times[np.isfinite(dlmo_times)]
            dayYvalsDLMO = self.num_days - \
                np.arange(0.5, len(dlmo_times) + 0.5, 1.0)
        else:
            # 1.309をDLMOのセミ位相として用いたすべてのDLMO位相
            dlmo_phases = np.arange(1.309 + 2 * np.pi,real_days * 2.0 * np.pi,2 * np.pi)
            dlmo_times = np.array(
                list([fmod(x, 24.0) for x in list(map(dlmo_func, dlmo_phases))]))
            dlmo_times = dlmo_times[np.isfinite(dlmo_times)]
            dayYvalsDLMO = self.num_days - \
                np.arange(1.5, len(dlmo_times) + 1.5, 1.0)

        if (tsdf2.Phase.iloc[0] < np.pi):
            # np.arange(初期値、終端値、ステップ幅)　よって、CBTの初期値はπ
            cbt_phases = np.arange(np.pi * 12/12, real_days * 2.0 * np.pi, 2 * np.pi)
            cbt_times = np.array(
                list([fmod(x, 24.0) for x in list(map(dlmo_func, cbt_phases))]))
            cbt_times = cbt_times[np.isfinite(cbt_times)]
            dayYvalsCBT = self.num_days - (np.arange(0.5, len(cbt_times) + 0.5, 1.0)) # その日の真ん中にCBTのアイコンを置くための配列
        else:
            cbt_phases = np.arange(
                np.pi + 2 * np.pi,
                real_days * 2.0 * np.pi,
                2 * np.pi)
            cbt_times = np.array(
                list([fmod(x, 24.0) for x in list(map(dlmo_func, cbt_phases))]))
            cbt_times = cbt_times[np.isfinite(cbt_times)]
            dayYvalsCBT = self.num_days - \
                np.arange(1.5, len(cbt_times) + 1.5, 1.0)

        # DLMOとCBTについて、アクトグラムにマーカーを追加します
        # DLMO（Dim Light Melatonin Onset）のマーカー■を追加
        # 0～24時間のDLMOマーカーを追加q
        self.ax.scatter(
            dlmo_times,
            dayYvalsDLMO,
            color=col,
            zorder=10,
            marker="s")
        # 24～48時間のDLMOマーカーを追加
        self.ax.scatter(
            dlmo_times + 24.0,
            dayYvalsDLMO,
            color=col,
            zorder=10,
            marker="s")

        # 0～24時間のCBTマーカー×を追加
        self.ax.scatter(
            cbt_times,
            dayYvalsCBT,
            color=col,
            marker='x',
            zorder=10)
        # 24～48時間のCBTマーカー×を追加
        self.ax.scatter(
            cbt_times + 24.0,
            dayYvalsCBT,
            color=col,
            marker='x',
            zorder=10)

        return dlmo_times

    def addMarker(self, time, col='red'):
        """特定の時間、例えばキャリーのメラトニン投与時間にアクトグラムに別のマーカーを追加します。"""
        time2 = [fmod(time, 24.0), fmod(time, 24.0), fmod(time, 24.0)]
        yval = [self.num_days - int(time / 24.0) + 0.5,
                self.num_days - int(time / 24.0) + 0.5 - 1,
                self.num_days - int(time / 24.0) + 0.5 - 2]

        self.ax.scatter(time2, yval, color='red', marker="v")
        self.ax.scatter(np.array(time2) + 24.0, yval, color='red', marker="v")

    def addMarker2(self, time, col='red'):
        """特定の時間、例えばキャリーのメラトニン投与時間にアクトグラムに別のマーカーを追加します。"""
        time2 = [fmod(time, 24.0), fmod(time, 24.0), fmod(time, 24.0)]
        yval = [self.num_days - int(time / 24.0) + 0.5,
                self.num_days - int(time / 24.0) + 0.5 - 1,
                self.num_days - int(time / 24.0) + 0.5 - 2]

        self.ax.scatter(time2, yval, color='red', marker="P")
        self.ax.scatter(np.array(time2) + 24.0, yval, color='red', marker="P")

    def getDLMOtimes(self):
        return (self.dlmo)

