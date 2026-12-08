"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py

Tags: <task>-<data>-<planner>-<noise>[-o<offset>]
  task     reach, rooms (free motion: the action moves the agent directly), push, wind (contact: a dot pushes a disk)
  data     d100 / d300: 100 or 300 logged trajectories, half random and half expert; e300: 300 expert trajectories;
           true: the planner scores plans with the simulator
  planner  rs (random shooting, K 512), cem (2 iterations, K 256), mppi (2 iterations, K 256), rsK<K> (random shooting with K plans)
  noise    U uniform on [-1, 1]; W white Gaussian; C1/C2/C3 colored 1/f^beta (iCEM); A5/A7/A9/A95 AR(1) with that
           coefficient (PDDM-style filtering); A1 constant action over the plan; Wbig white Gaussian with std 2, clipped
  offset   goal distance: the goal is where a noisy expert got after 25, 50 (default) or 75 steps
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}
for l in open(os.path.join(ROOT, "runs", "new.jsonl")):
    d = json.loads(l)
    if d["wall_s"] <= 10: D[d["tag"]] = d
FREE = ("reach", "rooms"); CONTACT = ("push", "wind"); TASKS = FREE + CONTACT
DATA = ("d100", "d300", "e300")
r3 = lambda x: round(float(x), 3)
S = lambda t: D[t]["success"]


def L(task, pl, n, sfx=""):  # learned, mean of the 3 data settings where all exist, else d300
    ts = [f"{task}-{d}-{pl}-{n}{sfx}" for d in DATA]
    return np.mean([S(t) for t in ts]) if all(t in D for t in ts) else S(f"{task}-d300-{pl}-{n}{sfx}")


Tt = lambda task, pl, n, sfx="": S(f"{task}-true-{pl}-{n}{sfx}")
out = {"runs": len(D), "wall_max": max(d["wall_s"] for d in D.values()),
       "over_10s_dropped": sum(1 for l in open(os.path.join(ROOT, "runs", "new.jsonl")) if json.loads(l)["wall_s"] > 10)}

# 1. success by noise, planner and task: learned (mean of data settings) / true, goal offset 50
NOISE = ("U", "W", "C1", "C2", "C3", "A5", "A7", "A9", "A95", "A1", "Wbig")
grid = {}
for pl in ("rs", "cem", "mppi"):
    for task in TASKS:
        for n in NOISE:
            if f"{task}-true-{pl}-{n}" in D:
                grid[f"{pl}-{task}-{n}"] = {"learned": r3(L(task, pl, n)), "true": r3(Tt(task, pl, n)),
                                            "d300": r3(S(f"{task}-d300-{pl}-{n}"))}
out["grid"] = grid

# 2. free motion against contact: best noise and the change from U (rs) or W (cem) to strong correlation
cmp = {}
for pl, base in (("rs", "U"), ("cem", "W")):
    for kind, ts in (("free", FREE), ("contact", CONTACT)):
        for n in ("A9", "A95", "A1", "C2", "Wbig"):
            for off in (25, 50, 75):
                sfx = "" if off == 50 else f"-o{off}"
                if not all(f"{t}-d300-{pl}-{n}{sfx}" in D for t in ts): continue
                dl = [S(f"{t}-d300-{pl}-{n}{sfx}") - S(f"{t}-d300-{pl}-{base}{sfx}") for t in ts]
                dt = [S(f"{t}-true-{pl}-{n}{sfx}") - S(f"{t}-true-{pl}-{base}{sfx}") for t in ts]
                cmp[f"{pl}-{kind}-{n}-o{off}"] = {"learned_change": r3(np.mean(dl)), "true_change": r3(np.mean(dt))}
out["change_vs_base_d300"] = cmp

# 3. offsets: d300 and true, rs and cem, noise U W A9 A95 A1
offs = {}
for pl in ("rs", "cem"):
    for task in TASKS:
        for off in (25, 50, 75):
            sfx = "" if off == 50 else f"-o{off}"
            offs[f"{pl}-{task}-o{off}"] = {n: [r3(S(f"{task}-d300-{pl}-{n}{sfx}")), r3(Tt(task, pl, n, sfx))] for n in ("U", "W", "A9", "A95", "A1")}
out["offsets_d300_true"] = offs

# 4. learned and true react alike: correlation over all settings of the change from the base noise
pairs = []
for t in D:
    p = t.split("-")
    if len(p) < 4 or p[1] == "true" or p[2] not in ("rs", "cem"): continue
    task, data, pl, n = p[:4]; sfx = "-" + p[4] if len(p) > 4 else ""
    base = "U" if pl == "rs" else "W"
    if n == base: continue
    b, tt, tb = f"{task}-{data}-{pl}-{base}{sfx}", f"{task}-true-{pl}-{n}{sfx}", f"{task}-true-{pl}-{base}{sfx}"
    if b in D and tt in D and tb in D: pairs.append((S(t) - S(b), S(tt) - S(tb), task, n))
a = np.array([(x, y) for x, y, _, _ in pairs])
out["learned_vs_true_change"] = {"pairs": len(pairs), "corr": r3(np.corrcoef(a[:, 0], a[:, 1])[0, 1]),
                                 "same_sign_when_both_over_0.05": f"{sum(1 for x, y in a if abs(x) > .05 and abs(y) > .05 and x * y > 0)} of {sum(1 for x, y in a if abs(x) > .05 and abs(y) > .05)}",
                                 "mean_abs_diff": r3(np.mean(np.abs(a[:, 0] - a[:, 1])))}
b = np.array([(x, y) for x, y, t, _ in pairs if t != "reach"])  # reach dynamics are linear, so its model is exact
out["learned_vs_true_change_without_reach"] = {"pairs": len(b), "corr": r3(np.corrcoef(b[:, 0], b[:, 1])[0, 1]),
    "same_sign_when_both_over_0.05": f"{sum(1 for x, y in b if abs(x) > .05 and abs(y) > .05 and x * y > 0)} of {sum(1 for x, y in b if abs(x) > .05 and abs(y) > .05)}"}
out["reach_val_loss_max"] = max(d["val_loss"] for t, d in D.items() if t.startswith("reach-") and "-true-" not in t)
big = sorted(pairs, key=lambda q: q[1] - q[0])[-6:]
out["largest_learned_only_losses"] = [(q[2], q[3], r3(q[0]), r3(q[1])) for q in big]

# 5. optimism gap and plan roughness (learned, mean of the 3 data settings)
og = {}
for pl in ("rs", "cem", "mppi"):
    for task in TASKS:
        for n in ("U", "W", "C2", "A9", "A95"):
            ts = [f"{task}-{d}-{pl}-{n}" for d in DATA]
            if all(t in D for t in ts):
                og[f"{pl}-{task}-{n}"] = {"opt_gap": r3(np.mean([D[t]["opt_gap"] for t in ts])), "rough": r3(np.mean([D[t]["plan_rough"] for t in ts]))}
out["opt_gap_rough"] = og

# 6. samples: random shooting with K plans, uniform against AR 0.9
ks = {}
for task in TASKS:
    for n in ("U", "A9"):
        row = {}
        for K in (64, 128, 256, 512, 1024):
            tl = f"{task}-d300-rs-{n}" if K == 512 else f"{task}-d300-rsK{K}-{n}"
            tt = f"{task}-true-rs-{n}" if K == 512 else f"{task}-true-rsK{K}-{n}"
            row[K] = [r3(S(tl)), r3(S(tt))]
        ks[f"{task}-{n}"] = row
out["K_scaling_d300_true"] = ks

# 7. Table 1: offset 50, d300 and true
T1 = [("1. Random shooting, uniform", "rs", "U"), ("2. CEM, Gaussian", "cem", "W"), ("3. MPPI, filtered noise 0.7", "mppi", "A7"),
      ("4. CEM, colored noise beta 2", "cem", "C2"), ("5. MPPI, colored noise beta 2", "mppi", "C2"),
      ("MPPI, Gaussian", "mppi", "W"), ("random shooting, AR 0.9", "rs", "A9"), ("random shooting, constant", "rs", "A1"),
      ("CEM, AR 0.95", "cem", "A95"), ("CEM, constant", "cem", "A1"), ("random shooting, Gaussian std 2", "rs", "Wbig")]
out["table1"] = {name: {t: [r3(S(f"{t}-d300-{pl}-{n}")), r3(Tt(t, pl, n))] for t in TASKS} for name, pl, n in T1}
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__": print(json.dumps({k: out[k] for k in ("runs", "wall_max", "over_10s_dropped", "learned_vs_true_change", "largest_learned_only_losses", "table1")}, indent=None))
