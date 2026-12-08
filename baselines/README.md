# Baselines: 5 published ways to sample action sequences

Every row uses `testbed/wm.py` with a 3 x 128 MLP world model trained on 300 trajectories (`--depth 3 --traj 300 --rand_frac 0.5`) or the true dynamics (`--planner true_*`), 5-block plans, replanning every block, 14-block episodes, goal offset 50 and 96 test episodes. Cells are success with the learned model / the true dynamics. Random shooting uses K 512; CEM and MPPI use 2 iterations of 256 plans.

| # | Sampling | Source | Flags | reach | rooms | push | wind |
|---|---|---|---|---|---|---|---|
| 1 | Random shooting, uniform actions | Nagabandi et al. 2017, arXiv:1708.02596 | `--planner rs --K 512` | 0.59 / 0.62 | 0.24 / 0.31 | 0.97 / 1.00 | 0.57 / 0.80 |
| 2 | CEM, independent Gaussian | Chua et al. 2018 (PETS), arXiv:1805.12114 | `--planner cem --K 256 --iters 2 --beta 0` | 0.71 / 0.74 | 0.29 / 0.24 | 1.00 / 1.00 | 0.77 / 0.79 |
| 3 | MPPI, time-filtered noise | Nagabandi et al. 2019 (PDDM), arXiv:1909.11652 | `--planner mppi --K 256 --iters 2 --ar 0.7` | 0.92 / 0.92 | 0.50 / 0.18 | 0.94 / 0.86 | 0.79 / 0.70 |
| 4 | CEM, colored noise beta 2 | Pinneri et al. 2020 (iCEM), arXiv:2008.06389 | `--planner cem --K 256 --iters 2 --beta 2` | 0.89 / 0.89 | 0.33 / 0.28 | 1.00 / 1.00 | 0.78 / 0.85 |
| 5 | MPPI, low-frequency colored noise | Vlahov et al. 2024, arXiv:2404.03094 | `--planner mppi --K 256 --iters 2 --beta 2` | 1.00 / 1.00 | 0.53 / 0.44 | 0.90 / 0.92 | 0.74 / 0.80 |

Rows 3-5 keep only the sampling rule of each paper: no elite memory or shift initialisation from iCEM, no ensemble from PDDM. The PDDM filter is written as AR(1) noise rescaled to unit variance. The setting this starter recommends: for free-motion tasks, random shooting or CEM with AR 0.95 or constant actions per plan (0.95-1.00); for contact tasks, independent samples or AR at most 0.9; for MPPI, independent Gaussian samples.
