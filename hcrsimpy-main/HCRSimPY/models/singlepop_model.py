"""
このファイルは、以下の論文からの単一集団モデルを定義しています。

Hannay, K. M., Booth, V., & Forger, D. B. (2019). Macroscopic Models for Human Circadian Rhythms.
Journal of Biological Rhythms, 34(6), 658–671. https://doi.org/10.1177/0748730419878298

このモデルのいくつかのマーカーステートは以下の通りです（すべての等号は約と読み替えてください）。

CBT=DLMO+7時間
CBT=DLMO_mid+2時間
CBT=モデル内の概日位相π
DLMO=モデル内の概日位相5π/12=1.309
MelatoninOffset=DLMO+10時間

注：このモデルは、数学の通常の慣例に従って**反時計回り**に回転します。
VDP（Van der Pol）モデルのファミリーは時計回りに回転します。
これは、モデル間で位相空間プロットを比較しようとすると混乱を招く可能性がありますが、
簡単な回転で修正可能です。

このパッケージに実装されているすべてのモデル間で、コアメソッドを整合させる努力がなされます。
"""
from __future__ import print_function

from builtins import map
from builtins import object
from builtins import range
from math import *

import numpy as np
import pandas as pd
import scipy as sp


# from plots import *
# from HCRSimPY.light_schedules import *


# 概日モデルのシミュレーションに関連するメソッドを格納するクラスを作成します


class SinglePopModel(object):
    """与えられた光スケジュールに対するヒト概日リズムモデル（Hannay et al 2019）を積分するためのシンプルなPythonプログラムです。"""

    def __init__(self, LightFun):
        """
        時間関数としての**光関数**を渡すことで、単一集団モデルを作成します。

        これにより、Hannay et al 2019に示されているデフォルトのパラメータ値を持つモデルが作成されます。

        このクラスは、与えられた光スケジュールが概日位相と振幅に与える影響をシミュレートし、プロットするために使用できます。
        """
        # ファイルからパラメータを読み込みます
        self.setParameters()
        self.Light = LightFun

    def setParameters(self):
        """
        モデルパラメータを読み込みます。useFileがFalseの場合、ローカルディレクトリでoptimalParams.datファイルを探します。

        setParameters()

        戻り値はありません。
        """
        self.w0, self.K, self.gamma, self.Beta1, self.A1, self.A2, self.BetaL1, self.BetaL2, self.sigma, self.G, \
            self.alpha_0, self.delta, self.p, self.I0 = [
                0.263524, 0.06358, 0.024, -0.09318, 0.3855, 0.1977, -0.0026, -0.957756, 0.0400692, 33.75, 0.05, 0.0075,
                1.5,
                9325.0]

    def updateParameters(self, paramDict):
        """
        渡されたパラメータ辞書を使用してモデルパラメータを更新します。
        辞書に含まれていないパラメータは、デフォルト値に設定されます。

        updateParameters(paramDict)

        戻り値はnullで、クラスインスタンスに格納されているパラメータが変更されます。
        """

        params = [
            'w0',
            'K',
            'gamma',
            'Beta1',
            'A1',
            'A2',
            'BetaL1',
            'BetaL2',
            'sigma',
            'G',
            'alpha_0',
            'delta',
            'p',
            'I0']

        if 'tau' in paramDict.keys():
            paramDict['w0'] = 2 * np.pi / paramDict['tau']

        # パラメータを設定します
        for k in paramDict.keys():
            mycode = 'self.' + k + "=paramDict[\'" + k + "\']"
            exec(mycode)

    def getParameters(self):
        """モデルオブジェクトで使用されている現在のパラメータの辞書を取得します。

        getParameters()

        パラメータの辞書を返します。
        """

        current_params = {
            'w0': self.w0,
            'K': self.K,
            'gamma': self.gamma,
            'Beta1': self.Beta1,
            'A1': self.A1,
            'A2': self.A2,
            'BetaL1': self.BetaL1,
            'BetaL2': self.BetaL2,
            'sigma': self.sigma,
            'G': self.G,
            'alpha_0': self.alpha_0,
            'delta': self.delta,
            'p': self.p,
            'I0': self.I0}

        return (current_params)

    def updatePeriod(self, newVal):
        """
        概日時計の周期を変更します。**時間単位**で入力する必要があります。

        updatePeriod(newVal)

        モデルの`self.w0`パラメータを変更します。
        """
        if (newVal >= 10.0 and newVal <= 35.0):
            self.w0 = 2 * np.pi / newVal
        else:
            print(
                "新しい概日周期は時間単位で入力する必要があります。これを忘れたため、周期は更新されませんでした。")

    def alpha0(self, t):
        """光入力処理をモデル化するためのヘルパー関数です。"""
        assert self.Light(t) >= 0.0
        return (self.alpha_0 * pow(self.Light(t), self.p) /
                (pow(self.Light(t), self.p) + self.I0))

    def derv(self, t, y):
        """
        この関数は、単一集団モデルのODE（常微分方程式）システムを定義します。

        derv(self,t,y)

        `dydt` numpy配列を返します。
        """
        R = y[0]
        Psi = y[1]
        n = y[2]

        Bhat = self.G * (1.0 - n) * self.alpha0(t)
        LightAmp = self.A1 * 0.5 * Bhat * (1.0 - pow(R, 4.0)) * sp.cos(Psi + self.BetaL1) + self.A2 * 0.5 * Bhat * R * (
            1.0 - pow(R, 8.0)) * sp.cos(2.0 * Psi + self.BetaL2)
        LightPhase = self.sigma * Bhat - self.A1 * Bhat * 0.5 * (pow(R, 3.0) + 1.0 / R) * sp.sin(
            Psi + self.BetaL1) - self.A2 * Bhat * 0.5 * (1.0 + pow(R, 8.0)) * sp.sin(2.0 * Psi + self.BetaL2)

        dydt = np.zeros(3)

        dydt[0] = -1.0 * self.gamma * R + self.K * \
            sp.cos(self.Beta1) / 2.0 * R * (1.0 - pow(R, 4.0)) + LightAmp
        dydt[1] = self.w0 + self.K / 2.0 * \
            sp.sin(self.Beta1) * (1 + pow(R, 4.0)) + LightPhase
        dydt[2] = 60.0 * (self.alpha0(t) * (1.0 - n) - self.delta * n)

        return (dydt)

    def integrateModel(self, tend, initial=[1.0, 0.0, 0.0]):
        """モデルを時間的に順方向積分します。

        integrateModel(tend, initial=[1.0,0.0, 0.0])

        `tend`: 積分を停止する最終時間を表すfloatです。
        `initial`: 初期動的状態です。
        パラメータは、`tend`=シミュレーションを停止する終了時間、`initial`=[R, Psi, n]です。

        積分結果をscipy配列`self.results`に書き込みます。

        システムの終了時刻における概日位相（時間単位）を返します。
        """
        dt = 0.1
        self.ts = np.arange(0.0, tend, dt)
        # 初期位相を0から2piの間にします
        initial[1] = fmod(initial[1], 2 * np.pi)

        r = sp.integrate.solve_ivp(
            self.derv, (0, tend), initial, t_eval=self.ts, method='Radau')
        self.results = np.transpose(r.y)

        # 光が当たっている期間の角度
        ent_angle = fmod(self.results[-1, 1], 2 * np.pi) * 24.0 / (2.0 * np.pi)
        return (ent_angle)

    def integrateModelData(self, timespan, initial, dt=0.1):
        """
        データによって定義された光関数を使用してモデルを積分します。

        integrateModelData(timespan, initial, dt=0.1)

        `timespan`は、開始時間と終了時間のタプルです（例：(0.0, 10.0)）。
        `initial`は、動的システムの初期条件です。
        `dt`は、scipyにシステムの動的状態を保存する頻度を伝えます。

        結果をnumpy配列`self.results`に書き込みます。
        """
        self.ts = np.arange(timespan[0], timespan[1], dt)
        # 初期位相を0から2piの間にします
        initial[1] = fmod(initial[1], 2 * np.pi)
        r = sp.integrate.solve_ivp(
            self.derv,
            (timespan[0],
             timespan[1]),
            initial,
            t_eval=self.ts,
            method='Radau')

        self.results = np.transpose(r.y)

    def integrateTransients(self, numdays=50):
        """
        過渡現象を取り除くためにモデルを`numdays`日間積分し、
        初期条件として使用する終点を返します。

        integrateTransients(numdays=50)

        モデルの最終状態を示すnumpy配列を返します。
        """

        tend = numdays * 24.0  # これを500に戻す必要があります
        r = sp.integrate.solve_ivp(
            self.derv, (0, tend), [
                0.7, 0.0, 0.01], t_eval=[tend], method='Radau')
        results_trans = np.transpose(r.y)
        return (results_trans[-1, :])

    def getTS(self, addMelatonin=True):
        """
        システムの時系列データフレームを返します。非常に単純なメラトニン状態予測機能があり、デフォルトではオフです。

        getTS(self, addMelatonin=True)

        Time、Light_Level (lux)、Phase (radians)、R (振幅)、n (光活性化変数) を列とする**pandasデータフレーム**を返します。
        """

        light_ts = list(map(self.Light, self.ts))
        ts = pd.DataFrame({'Time': self.ts,
                           'Light_Level': light_ts,
                           'Phase': self.results[:,
                                                 1],
                           'R': self.results[:,
                                             0],
                           'n': self.results[:,
                                             2]})

        if (addMelatonin):
            melatonin = []
            light_threshold = 100.0  # メラトニン抑制のハーフマックス

            for i in range(self.results.shape[0]):
                phase = fmod(self.results[i, 1], 2 * np.pi)

                if ((phase >= 1.309) and (phase <= 3.92)
                        and (light_ts[i] <= light_threshold)):
                    melatonin.append(1.0)
                else:
                    melatonin.append(0.0)

            ts['Melatonin'] = np.array(melatonin)

        return (ts)

    def findKeyTimes(self):
        """データセットの異なる時点での平均概日位相と変動を見つけます。

        findKeyTimes()

        各時間点での位相コヒーレンスの円形平均を持つpandasデータフレームを返します。
        """
        wrapped_time = np.round([fmod(x, 24.0) for x in self.ts], 2)
        df = pd.DataFrame({'Time': wrapped_time, 'Phase': self.results[:, 1]})

        # 各時間点での概日位相データの円形統計を見つけます
        df2 = df.groupby('Time')['Phase'].agg(
            {'Circular_Mean': circular_mean, 'Phase_Coherence': phase_coherence, 'Samples': np.size})

        mean_func = sp.interpolate.interp1d(
            np.array(
                df2['Circular_Mean']), np.array(
                df2.index))
        return ((mean_func(np.pi), mean_func(1.309)))

    def findAveragePhase(self):
        """シミュレーション内の各クロック時間における平均概日位相を見つけます。

        findAveragePhase()

        ラップされた時間によって与えられるインデックス、シミュレーション全体の平均位相、位相コヒーレンス、およびサンプル数を持つpandasデータフレームを返します。
        """

        wrapped_time = np.round([fmod(x, 24.0) for x in self.ts], 2)
        df = pd.DataFrame({'Time': wrapped_time, 'Phase': self.results[:, 1]})

        df2 = df.groupby('Time')['Phase'].agg(
            {'Circular_Mean': circular_mean, 'Phase_Coherence': phase_coherence, 'Samples': np.size})

        return (df2)


def guessICData(LightFunc, time_zero, length=150, show=False):
    """
    個人の光スケジュールを使用してモデルの初期条件を推測します。
    システムが全く同調しているかどうかを確認するチェックを追加する必要があります...

    guessICData(LightFunc, time_zero, length=150, show=False)
    """

    a = SinglePopModel(LightFunc)
    # 初期位相を大まかに推測します
    init = [0.7, fmod(time_zero / 24.0 * 2 * np.pi + np.pi, 2 * np.pi), 0.1]

    a.integrateModel(int(length) * 24.0, initial=init)
    init = a.results[-1, :]
    a.integrateModel(48.0, initial=init)

    limit_cycle = a.results
    def timeDay(x): return fmod(x, 48.0)
    lc_ts = np.array(list(map(timeDay, a.ts)))

    idx = np.searchsorted(lc_ts, time_zero) - 1
    initial = limit_cycle[idx, :]
    initial[1] = fmod(initial[1], 2 * np.pi)

    if (show):
        print(("Time zero, initial ", time_zero, initial))
    return (initial)