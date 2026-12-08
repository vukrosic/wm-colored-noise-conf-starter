# Open questions

Each run takes 1-7 s on one CPU thread. Base command: `python3 testbed/wm.py --task rooms --depth 3 --traj 300 --planner cem --K 256 --iters 2 --ar 0.95 --tag NAME --out runs/ideas.jsonl`.

1. **A mixture of correlations.** Draw half the plans with `--ar 1` and half independent in one search (edit `noise` in `testbed/wm.py`): does the mixture match the best single noise on both task types?
2. **Longer plans.** `--H 10` or `--H 15` with `--beta 2` and `--ar 0.9`: colored noise builds more correlation over longer plans; does iCEM's recommendation start to matter?
3. **Correlation from the previous plan.** Set the AR coefficient each step from the lag-1 correlation of the last chosen plan: does it find 1 on rooms and below 0.9 on push without tuning?
4. **Why MPPI loses.** `--planner mppi --mppi_temp 0.01` and `0.2` with `--ar 0.9`: is the loss from averaging correlated samples, and does a lower temperature (closer to keeping the best sample) remove it?
5. **Mixed task.** A rooms variant with a disk to push after the door: does the best correlation change inside an episode?
6. **Out-of-range actions.** Train with `--rand_frac 0.8` or more saturated random actions and rerun CEM `--ar 0.95` on push: does the learned-only loss (0.17-0.33) close?
