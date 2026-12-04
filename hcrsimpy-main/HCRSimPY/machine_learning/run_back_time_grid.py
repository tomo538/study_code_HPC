
from bayes_opt_main import run_bayesian_optimization, SAVE_DIR, LOG_PATH
import os
import time
import traceback
from itertools import combinations

import bayes_opt_main as bom


def main():

    base_save_root = bom.SAVE_DIR
    os.makedirs(base_save_root, exist_ok=True)

    taux_candidates = [23.8, 24.025, 24.25, 24.475, 24.7]

    back_time_candidates = [
        int(os.environ.get('BACK_TIME', 3))
    ]

    param_set_str = os.environ.get(
        'PARAM_SET',
        'ts,pre_optlux'
    )
    param_subsets = [param_set_str.split(',')]

    for h in back_time_candidates:

        for num_people in range(1, 4):
            
            for taux_list in combinations(
                taux_candidates,
                num_people
            ):

                for param_subset in param_subsets:
                     for param_name in param_subset:


                        taux_name = "_".join(
                            f"{t:.3f}" for t in taux_list
                        )

                        run_dir = os.path.join(
                            base_save_root,
                            f"BACK_{h}h",
                            f"{num_people}person",
                            f"taux_{taux_name}",
                            f"params_{param_name}"
                        )

                        os.makedirs(run_dir, exist_ok=True)

                        print("=" * 70)
                        print(f"BACK_TIME   = {h} h")
                        print(f"人数         = {num_people}")
                        print(f"taux         = {list(taux_list)}")
                        print(f"param_subset = {param_subset}")
                        print(f"保存先       = {run_dir}")
                        print("=" * 70)

                        start = time.time()

                        try:
                            bom.SAVE_DIR = run_dir
                            bom.LOG_PATH = os.path.join(
                                run_dir,
                                "bayes_opt_log.json"
                            )

                            bom.run_bayesian_optimization(
                                back_time=float(h),
                                taux=list(taux_list),
                                param_subset=[param_name],
                                save_dir=run_dir
                            )

                        except Exception as e:
                            print("[ERROR]")
                            print(f"BACK_TIME = {h}")
                            print(f"taux      = {list(taux_list)}")
                            print(e)
                            traceback.print_exc()

                        elapsed = time.time() - start

                        print(
                            f"Finished "
                            f"(BACK_TIME={h}, "
                            f"taux={list(taux_list)}), "
                            f"param_subset={param_name}) "
                            f"{elapsed:.1f} sec\n"
                        )

                        time.sleep(1)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3