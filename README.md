<!-- starter-top:start -->
# Correlated Action Samples Help Free-Motion Planning and Hurt Contact Planning

**Paper starter** · World models for planning · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Is the best time correlation of a sampling planner's action sequences set by the task or by the world model, and when does correlation hurt?

**Result:** With random shooting and CEM, constant-action plans raise free-motion success from 0.24-0.71 to 0.95-1.00 and lower contact success from 0.57-1.00 to 0.34-0.62, learned and true models respond alike (correlation 0.91 over 232 settings), iCEM's beta 2 is too weak at 5 blocks to matter much, and MPPI loses from correlated noise.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/wm-colored-noise-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/wm-colored-noise-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/wm-colored-noise-conf-starter
cd wm-colored-noise-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 1-7 s on one CPU thread. Base command: `python3 testbed/wm.py --task rooms --depth 3 --traj 300 --planner cem --K 256 --iters 2 --ar 0.95 --tag NAME --out runs/ideas.jsonl`.

**A mixture of correlations.** Draw half the plans with `--ar 1` and half independent in one search (edit `noise` in `testbed/wm.py`): does the mixture match the best single noise on both task types?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Correlated Action Samples Help Free-Motion Planning and Hurt Contact Planning".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Random shooting, CEM and MPPI plan 5-block action sequences with MLP world models trained on 100 or 300 logged trajectories, or with the true dynamics, on two free-motion tasks (an arm, a point in two rooms) and two contact tasks (pushing a disk, with and without drift). The sampled actions range from uniform to one constant action per plan. Constant-action plans raise free-motion success from 0.24-0.71 to 0.95-1.00 and lower contact success from 0.57-1.00 to 0.34-0.62, and learned and true models respond alike (correlation 0.91 over 232 settings). iCEM's colored noise is weak at this horizon, and MPPI loses from correlated noise. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: when a planner tries random action sequences, making each sequence keep one direction helps when the agent just has to move somewhere and hurts when it has to push something around, and this depends on the task, not on how good the world model is.

| Path | What it is |
|---|---|
| `testbed/world.py` | Small 2D control tasks in numpy (reach, rooms, push, wind are used here), scripted experts, test episodes at goal offsets 25, 50, 75. |
| `testbed/wm.py` | MLP world model predicting the state change per 5-step action block; random shooting, CEM and MPPI over 5-block plans. `--ar` (AR(1) noise, 1 = constant action), `--beta` (colored noise 1/f^beta; -1 = uniform), `--nstd` (Gaussian std); `--planner true_*` plans with the simulator. One JSON row per run with success, plan roughness and the optimism gap. |
| `runs/new.jsonl` | All 592 runs (0.06-6.5 s). `runs/jobs1.jsonl` main grid (400 runs), `runs/jobs2.jsonl` goal offsets and constant actions (176), `runs/jobs3.jsonl` Gaussian std 2 (16). |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published sampling schemes and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each success rate. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 25 s
for i in 1 2 3; do python3 analysis/run_many.py runs/jobs$i.jsonl runs/new.jsonl; done   # all 592 runs, about 11 min
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 3 x 128 MLP world models (34k parameters) on 2- or 4-number states, up to 7,200 logged transitions, 96 test episodes per setting, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
