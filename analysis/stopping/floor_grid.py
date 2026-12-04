"""
Exploratory, logs only (plan 2.17, addendum of 2026-12-04): a stopping rule with two numbers,
a floor (share of the budget that must be spent) and a patience (wait without a new best
validation score), with the patience in three units. Run after the frozen rule's validation-level
numbers were known and before any test score. Also prints the waits between new bests.

usage (repo root): python3 -I analysis/stopping/floor_grid.py > analysis/outputs/stopping_floor_grid.txt
"""
import json, sys, os, gzip, glob, itertools
sys.path.insert(0, os.getcwd())
from analysis.stopping import replay_stop as R

dirs = sorted(glob.glob("results/table1_h100/seed_*/*_GEPA_qwen3-8b") + glob.glob("results/pupa_gptoss/seed_*/*_GEPA_qwen3-8b"))
rep = json.load(open("analysis/outputs/stopping_replay.json"))
nval = {r["run_dir"]: r["n_val"] for r in rep["runs"]["calibration"]}
runs = []
for d in dirs:
    n = nval[d]
    task, budget, opt, seed = R.describe(d)
    starts, vs, total, props, last = R.trajectory(d, n)
    ca, seen = [n], 0
    for k in sorted(starts):
        while seen + 1 < starts[k][2]:
            seen += 1; ca.append(starts[k][0])
    while len(ca) < len(vs): ca.append(total)
    # proposals at the time of each candidate's acceptance
    pa, seen = [0], 0
    for k in sorted(starts):
        while len(pa) < starts[k][2]: pa.append(starts[k][1])
    while len(pa) < len(vs): pa.append(props)
    runs.append(dict(task=task, seed=seed, B=budget, n=n, starts=starts, vs=vs, total=total, props=props, last=last, ca=ca, pa=pa))

def stop(r, floor, unit, w):
    full = R.best_first(r["vs"])
    for k in range(1, r["last"] + 1):
        c, p, nc = r["starts"][k]
        sc = r["vs"][:nc]; b = R.best_first(sc)
        if unit == "share": waited = (c - r["ca"][b]) >= w * r["B"]
        elif unit == "rollouts": waited = (c - r["ca"][b]) >= w
        else: waited = (p - r["pa"][b]) >= w
        if c >= floor * r["B"] and waited:
            return dict(saved=1 - c / r["total"], loss=r["vs"][full] - sc[b], same=b == full, refl=1 - p / r["props"])
    return dict(saved=0.0, loss=0.0, same=True, refl=0.0)

def agg(rs, floor, unit, w):
    s = [stop(r, floor, unit, w) for r in rs]
    m = lambda k: sum(x[k] for x in s) / len(s)
    return m("saved"), m("loss"), sum(x["same"] for x in s), max(x["loss"] for x in s)

FLOORS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6]
UNITS = {"share": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], "rollouts": [100, 200, 300, 500, 1000, 1500], "proposals": [5, 10, 15, 20, 30, 40]}
print("18 calibration runs. cell = rollouts saved % / mean val loss / same program of 18")
for unit, ws in UNITS.items():
    print(f"\npatience in {unit}:      " + "".join(f"{str(w):>17}" for w in ws))
    for f in FLOORS:
        print(f"  floor {f:.1f} of budget " + "".join("{:>17}".format("{:.0f}% / {:.2f} / {}".format(100 * a, b, c)) for a, b, c, _ in (agg(runs, f, unit, w) for w in ws)))

# leave-one-task-out for the family: among cells with mean loss <= 1.0 on the other tasks, the one with the largest saving there
tasks = sorted({r["task"] for r in runs})
cells = [(f, u, w) for u, ws in UNITS.items() for f in FLOORS for w in ws]
for fam, sel in [("all three units", cells), ("share only", [c for c in cells if c[1] == "share"]), ("rollouts only", [c for c in cells if c[1] == "rollouts"]), ("proposals only", [c for c in cells if c[1] == "proposals"]),
                 ("floor 0, share only (the frozen rule's family)", [c for c in cells if c[1] == "share" and c[0] == 0.0])]:
    held = []; picks = []
    for t in tasks:
        tr = [r for r in runs if r["task"] != t]; te = [r for r in runs if r["task"] == t]
        ok = [(agg(tr, *c)[0], c) for c in sel if agg(tr, *c)[1] <= 1.0]
        c = max(ok)[1] if ok else None
        picks.append(c)
        held += [stop(r, *c) if c else dict(saved=0, loss=0, same=True) for r in te]
    m = lambda k: sum(x[k] for x in held) / len(held)
    okall = [(agg(runs, *c)[0], c) for c in sel if agg(runs, *c)[1] <= 1.0]
    print(f"\nLOTO, {fam}: held-out saved {100*m('saved'):.1f}%, val loss {m('loss'):.2f}, same {sum(x['same'] for x in held)}/18; picks {picks}; on all 18: {max(okall)[1] if okall else None} saves {100*max(okall)[0]:.1f}%")

# gaps between consecutive new bests, as a share of the budget (the wait a rule must survive to catch the next jump)
gaps = []; lastgap=[]
for r in runs:
    best, prev = r["vs"][0], r["ca"][0]
    for i in range(1, len(r["vs"])):
        if r["vs"][i] > best:
            gaps.append((r["ca"][i] - prev) / r["B"]); best, prev = r["vs"][i], r["ca"][i]
    lastgap.append((r["total"]-prev)/r["B"])
gaps.sort()
q = lambda p: gaps[min(len(gaps)-1, int(p*len(gaps)))]
print(f"\n{len(gaps)} waits before a new best in 18 runs: median {q(.5):.2f}, 75% {q(.75):.2f}, 90% {q(.9):.2f}, max {gaps[-1]:.2f} of the budget")
print("share of new bests that arrive within a wait of: " + ", ".join(f"{w:.2f}: {100*sum(g<=w for g in gaps)/len(gaps):.0f}%" for w in (0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40)))
print(f"budget left idle after the last new best: mean {100*sum(lastgap)/len(lastgap):.0f}%, median {100*sorted(lastgap)[9]:.0f}%")
