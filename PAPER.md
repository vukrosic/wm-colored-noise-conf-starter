# Correlated Action Samples Help Free-Motion Planning and Hurt Contact Planning

## Abstract

Sampling planners draw candidate action sequences either independently per step or correlated in time, as in PDDM's filtered noise, the colored noise of iCEM (Pinneri et al. 2020) and low-frequency MPPI. We ask whether the best correlation is set by the task or by the world model. MLP world models trained on 100 or 300 logged trajectories, and the true dynamics, drive random shooting, CEM and MPPI with 5-block plans on two free-motion tasks (an arm, a point in two rooms) and two contact tasks (pushing a disk, with and without drift), with sampled actions ranging from uniform to constant over the plan (592 runs of at most 6.5 s). With random shooting and CEM, constant-action plans raise free-motion success from 0.24-0.71 to 0.95-1.00 and lower contact success from 0.57-1.00 to 0.34-0.62. Learned and true models respond alike: the change from the base noise correlates at 0.91 over 232 settings. iCEM's colored noise is weak at this horizon and moves success by at most 0.18. With MPPI, correlation lowers arm success from 0.99 to 0.72.

![](figs/fig1_main.png)

**Figure 1.** (a, b) Planning success against the AR(1) coefficient of the sampled action noise (0 = independent Gaussian, 1 = one constant action per plan), goal offset 50, with a model trained on 300 trajectories (solid) and the true dynamics (dashed). (c) Change in success from the base noise (uniform for random shooting, Gaussian for CEM) for every correlated arm, learned model against true model, 232 settings; colors as in (a).

## 1 Introduction

A sampling planner scores many random action sequences with a world model and executes the first action of the best one. Random shooting (Nagabandi et al. 2017) and CEM in PETS (Chua et al. 2018) sample each step independently. PDDM (Nagabandi et al. 2019) filters MPPI's noise over time, iCEM (Pinneri et al. 2020) samples colored noise with power spectrum 1/f^beta and recommends beta = 2-2.5, and Vlahov et al. (2024) sample low-frequency noise for MPPI. Each reports that smoother samples help on its own tasks, iCEM in part with the true dynamics. Whether the gain belongs to the task or to the world model, for example because smooth plans exploit fewer model errors, is not separated, and the tasks where correlation hurts are not mapped.

We sweep the correlation of the sampled actions from none to a single constant action per plan, for three planners, four tasks, three data settings and the true dynamics, in a testbed where a run takes under 7 s. Contributions. (1) With random shooting and CEM, constant-action plans solve the free-motion tasks (0.95-1.00 against 0.24-0.71) and break the contact tasks (0.34-0.62 against 0.57-1.00); the sign of the effect follows the task type at every goal distance. (2) The response is a property of the search, not the model: learned and true models change alike (correlation 0.91 over 232 settings, 0.90 without the arm task, whose model is exact), and the model's optimism about its chosen plan stays below 0.06 under every noise. (3) iCEM's beta = 2 has a lag-1 correlation of only 0.35 over 5 blocks and moves success by at most 0.18, while MPPI, whose weighted mean already smooths plans, loses up to 0.32 from correlated noise.

## 2 Setup

Tasks (`testbed/world.py`): reach, a 2-link arm whose action changes the two joint angles; rooms, a point that crosses a wall through a door; push, a dot that pushes a disk to a goal; wind, push with a drift around the table's centre. Reach and rooms are free motion (the action moves the agent directly), push and wind need contact. An action is 2 numbers in [-1, 1] held for one block of 5 simulator steps; an episode has 14 blocks; the goal is where a noisy expert got after 25, 50 (default) or 75 steps. Model (`testbed/wm.py`): an MLP with 3 hidden layers of 128 SiLU units predicting the state change per block, trained with Adam (learning rate 3e-3, 1,500 steps) on 100 or 300 trajectories of 24 blocks, half smooth random and half noisy expert (d100, d300), or 300 expert trajectories (e300). The true planners score plans with the simulator. Planners over 5-block plans, replanning every block: random shooting with K = 64-1,024 plans (default 512), CEM with 2 iterations of 256 plans and 10% elites, MPPI with 2 iterations of 256 plans and temperature 0.05. Noise (`--ar`, `--beta`, `--nstd`): uniform on [-1, 1]; Gaussian with std 0.6, clipped; AR(1) with coefficient 0.5, 0.7, 0.9, 0.95 or 1 (constant), rescaled to unit variance; colored 1/f^beta with beta 1, 2, 3 and exact unit variance; Gaussian with std 2 (mostly saturated actions). CEM and MPPI draw the second iteration from the same noise around their mean (Gaussian for the uniform arm). Diagnostics: plan roughness (mean absolute change between blocks) and optimism gap (true minus predicted cost of the chosen plans). Test: 96 episodes per run (standard error about 0.05). 592 runs of 0.06-6.5 s, none over 10 s.

## 3 Results

| Method (L: 300 traj. / T: true) | Source | reach | rooms | push | wind |
|---|---|---|---|---|---|
| 1. Random shooting, uniform | Nagabandi et al. 2017 | 0.59 / 0.62 | 0.24 / 0.31 | 0.97 / **1.00** | 0.57 / **0.80** |
| 2. CEM, Gaussian | Chua et al. 2018 | 0.71 / 0.74 | 0.29 / 0.24 | **1.00** / **1.00** | 0.77 / 0.79 |
| 3. MPPI, filtered 0.7 | Nagabandi et al. 2019 | 0.92 / 0.92 | 0.50 / 0.18 | 0.94 / 0.86 | **0.79** / 0.70 |
| 4. CEM, colored beta 2 | Pinneri et al. 2020 | 0.89 / 0.89 | 0.33 / 0.28 | **1.00** / **1.00** | 0.78 / 0.85 |
| 5. MPPI, colored beta 2 | Vlahov et al. 2024 | **1.00** / **1.00** | 0.53 / 0.44 | 0.90 / 0.92 | 0.74 / 0.80 |
| MPPI, Gaussian | | 0.99 / 0.99 | 0.65 / 0.50 | 0.73 / 0.73 | 0.77 / 0.77 |
| random shooting, AR 0.9 | | 0.93 / 0.93 | 0.40 / 0.42 | 0.98 / **1.00** | 0.75 / 0.79 |
| random shooting, constant | | **1.00** / **1.00** | **0.96** / **1.00** | 0.62 / 0.63 | 0.42 / 0.37 |
| CEM, AR 0.95 | | 0.99 / **1.00** | 0.95 / 0.82 | 0.83 / 0.97 | 0.53 / 0.63 |
| CEM, constant | | **1.00** / **1.00** | 0.95 / **1.00** | 0.58 / 0.60 | 0.34 / 0.42 |
| random shooting, Gaussian std 2 | | 0.38 / 0.42 | 0.12 / 0.12 | 0.77 / 0.99 | 0.50 / 0.74 |

**Table 1.** Planning success at goal offset 50, model trained on 300 trajectories / true dynamics. Bold marks the best in each column. Each cell is one run of 96 episodes.

### 3.1 Correlation helps free motion and hurts contact, with learned and true models alike

With random shooting at goal offset 50, AR 0.9 adds 0.25 (learned) and 0.21 (true) to the mean of reach and rooms, and a constant action per plan adds 0.56 and 0.54; with CEM against Gaussian samples, AR 0.95 adds 0.47 and 0.42 and constant actions 0.47 and 0.51 (Figure 1a, b). On push and wind the same constant actions cost random shooting 0.26 (learned) and 0.41 (true) and CEM 0.42 and 0.39. Moderate correlation is neutral on contact for random shooting (AR 0.9: +0.09 learned, -0.01 true) and already harmful for CEM at 0.95 (-0.20, -0.10). The pattern holds at goal offsets 25 and 75: constant actions change free-motion success by +0.36 to +0.64 and contact success by -0.15 to -0.46 in all 24 comparisons (means over the two tasks of each type, both planners, learned and true; Figure 2a). In the free-motion tasks the best 5-block plan is close to a straight line; independent samples cancel, so their summed action has a standard deviation of 1.29 against 2.74 for constant samples. Spread alone is not the cause: Gaussian samples with std 2 (summed std 1.92) lower the mean of reach and rooms by 0.15-0.20. Correlated samples also replace sampling effort: on reach, 64 AR 0.9 plans beat 1,024 uniform ones (0.70 against 0.67), and on rooms they match them (0.27 against 0.28; Figure 2b).

Over all 232 pairs of a correlated arm and its base noise, the change in success with a learned model and with the true dynamics correlates at 0.91, and the two have the same sign in 103 of the 113 pairs where both exceed 0.05 (Figure 1c). The reach model is exact (validation loss below 1e-4, since the dynamics are linear in the joint angles); without reach, the correlation is 0.90 and the signs agree in 56 of 64. The optimism gap of the chosen plans is at most 0.053 under any noise and shrinks with correlation (random shooting on rooms 0.053 to 0.024, push 0.030 to 0.015), so smooth samples do not win by avoiding model exploitation here.

### 3.2 Where learned models lose more

The largest learned-only losses come from actions the data rarely contains. Against Gaussian samples, CEM with AR 0.95 on push loses 0.23 with 100 trajectories and 0.17 with 300, against 0.03 for the true model, and 0.33 against 0.12 at goal offset 75; saturated Gaussian samples (std 2) on push cost random shooting 0.20 with the learned model and 0.01 with the true one. At goal offset 75 on rooms, constant actions reach 0.73 with the learned model and 0.98 with the true one, the one free-motion setting where the model limits the gain.

### 3.3 iCEM's colored noise is weak at short horizons, and MPPI does not want correlation

Over 5 blocks, colored noise with beta 2 has a lag-1 correlation of 0.35 and a mean absolute step change of 0.91 at unit variance (independent noise: 0 and 1.12; AR 0.7: 0.7 and 0.62); its CEM gains over Gaussian samples are +0.18, +0.04, 0 and +0.01 on the four tasks, and beta 1 and 3 do no better (Appendix A). MPPI behaves differently: its weighted average of samples already gives plans 2-5 times smoother than random shooting's (roughness 0.13-0.25 against 0.58-0.69), Gaussian MPPI already reaches 0.99 on reach, and AR 0.9-0.95 lowers it to 0.72-0.75 with learned and true models alike; on rooms correlated noise lowers MPPI with the true model from 0.50 to 0.18-0.23. The recommendation to smooth samples applies to planners that keep the best sample, not to ones that average samples.

## 4 Related work

Random shooting with learned dynamics (Nagabandi et al. 2017) and CEM in PETS (Chua et al. 2018) sample independent actions; MPPI (Williams et al. 2017) weights Gaussian samples by their cost. PDDM (Nagabandi et al. 2019) filters MPPI's noise over time for dexterous manipulation. iCEM (Pinneri et al. 2020) adds colored noise, memory of elites and other changes to CEM, reports 2.7-22 times fewer samples, and runs ablations with the true dynamics. Vlahov et al. (2024) sample low-frequency noise in MPPI and report equal or better results on systems with different input response speeds, and Walker et al. (2026) smooth MPPI with deterministic samples. Jia et al. (2026) separate search failures from scoring failures in visual world-model planners. This starter maps the sign of the correlation effect by task type, from none to constant actions, and shows that learned and true models respond alike.

## 5 Limits and open questions

Four 2D tasks with 2-number actions, one model shape, 5-block plans, one run per setting with 96 episodes (standard error about 0.05). Differences below 0.1 in a single cell are within noise; the free-motion and contact effects of constant actions (0.36-0.64 and 0.15-0.46 in 24 of 24 comparisons) are larger. Longer horizons would let colored noise build more correlation, and tasks that mix free motion and contact may want a correlation that changes inside the plan. `direction/IDEAS.md` lists next runs: a mixture of correlations in one sample set, longer plans, contact-rich tasks with more joints, and correlation chosen per task from the previous plan.

## References

- Nagabandi, A., Kahn, G., Fearing, R. S., and Levine, S. Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning. arXiv:1708.02596, 2017.
- Chua, K., Calandra, R., McAllister, R., and Levine, S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models. arXiv:1805.12114, 2018.
- Nagabandi, A., Konoglie, K., Levine, S., and Kumar, V. Deep dynamics models for learning dexterous manipulation. arXiv:1909.11652, 2019.
- Pinneri, C., Sawant, S., Blaes, S., Achterhold, J., Stueckler, J., Rolinek, M., and Martius, G. Sample-efficient cross-entropy method for real-time planning. arXiv:2008.06389, 2020.
- Vlahov, B., Gibson, J., Fan, D. D., Spieler, P., Agha-mohammadi, A., and Theodorou, E. A. Low frequency sampling in model predictive path integral control. arXiv:2404.03094, 2024.
- Williams, G., Drews, P., Goldfain, B., Rehg, J. M., and Theodorou, E. A. Information theoretic model predictive control: theory and applications to autonomous driving. arXiv:1707.02342, 2017.
- Walker, M., Reith-Braun, M., Hoang, T., Neumann, G., and Hanebeck, U. D. Smooth sampling-based model predictive control using deterministic samples. arXiv:2601.03893, 2026.
- Jia, H., Liu, Y., Luo, S., Wu, C., Ni, Z., Yang, Y., et al. Search or scoring? Diagnosing why visual world-model planners fail. arXiv:2611.25347, 2026.

## Appendix A: Goal distance and sampling effort

![](figs/fig2_offset_K.png)

**Figure 2.** Random shooting with the model trained on 300 trajectories. (a) Success against goal offset for uniform samples (dotted) and constant-action plans (solid). (b) Success against plans per search for uniform samples (dotted) and AR 0.9 samples (solid). CEM with colored noise at beta 1, 2, 3: reach 0.73, 0.89, 0.77; rooms 0.38, 0.33, 0.38; push 1.00, 1.00, 0.99; wind 0.73, 0.78, 0.76.
