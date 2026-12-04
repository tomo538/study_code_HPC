#!/usr/bin/env python3
"""
cond 145（1人, taux=23.8, BACK 12h, 最適化日数 7日）を rtol=1e-8（atol=1e-11）で、
格子を減らした brute_force（run_brute_force_reduced.py）と同じ 144点で計算し、rtol=1e-5 の結果と比べる。
計算の中身・設定は run_brute_force_highprec.run_one と同じ（rtol だけ変える）。既存のコードは書き換えない。
途中で止まっても、同じコマンドで続きから再開できる。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_brute_force_highprec as rbf
import run_brute_force_reduced as rbr

RTOL = 1e-8
rbf.RTOL = RTOL
rbf.bom.vdp_forger99_model.SOLVER_RTOL = RTOL
rbf.bom.vdp_forger99_model.SOLVER_ATOL = RTOL * 1e-3

OUT = os.path.join(rbf.ROOT, "datasets", "off_time_check", "rtol1e-8_cond145")
COND = 145


def main():
    import pandas as pd
    from multiprocessing import Pool
    os.nice(19)
    os.makedirs(OUT, exist_ok=True)
    cond = pd.read_csv(rbf.CONDITIONS_CSV)
    c = cond[cond.cond_id == COND].iloc[0].to_dict()
    grid = (rbr.TS_VALUES, rbr.PRE_VALUES, rbr.ON_VALUES, rbr.OFF_VALUES)
    with Pool(rbf.N_CPU) as pool:
        rbr.run_grid(pool, c, os.path.join(OUT, "results.csv"), grid)


if __name__ == "__main__":
    main()
