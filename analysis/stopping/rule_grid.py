"""
Replay of further stopping rules on finished GEPA runs (plan section 2.17, addendum of 2026-12-09 15:51).
Exploratory, validation-level, no model is called.

Every rule is checked at the start of an iteration, uses GEPA's counter total_num_evals as the clock
(rebuilt from the log as in replay_stop.py) and returns the first candidate with the best validation
score among those accepted so far. B = budget, t = counter, scores in points.

  R0  best(P)             no strict new best validation score for P*B rollouts (the rule of plan 2.17)
  R1  passes(K)           the last K accepted candidates set no new best
  R2  min_gain(P, d)      R0, the clock restarts only when the best score is >= d above its value at the last restart
  R3a front(P)            the validation Pareto front score has not risen for P*B rollouts
  R3b front_gain(P, d)    R3a, the clock restarts only when the front score is >= d above its value at the last restart
  R3c front_window(P, d)  the front score rose by less than d during the last P*B rollouts
  R3d front_parent(P, k)  R3a, the clock restarts only when the new candidate is among the k candidates sampled
                          most often as parent (frequency on the front after GEPA's dominance filter)
  R4  accept(F, K, x)     t >= F*B and fewer than a share x of the last K proposals passed the minibatch check
  R5  gain_noise(W, c)    (gain of the best score in the last W*B) * (rollouts left / (W*B)) < c standard errors

Comparison: per family and held-out task, the setting with the largest mean rollout saving among those
whose mean validation loss on the runs of the other tasks is <= 1.0 point; applied to the held-out task.

usage (repo root): python3 -I analysis/stopping/rule_grid.py --replay analysis/outputs/stopping_replay.json \
           --md analysis/outputs/stopping_rule_grid.md --csv analysis/outputs/stopping_rule_grid.csv \
           --json analysis/outputs/stopping_rule_grid.json
"""

import argparse
import ast
import collections
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.module_swap.rebuild_programs import read_log  # noqa: E402

MINIBATCH, MAX_LOSS, TOL = 3, 1.0, 0.01
P_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
D_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]


def best_first(scores):
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def parent_rank(sets, scores):
    """Rank of the newest candidate among the parents GEPA samples from: the number of candidates with a larger
    frequency on the front after the dominance filter of gepa_artifact/gepa/entropy_utils.py (same procedure,
    with equal fronts counted once and weighted). None if the newest candidate is filtered out."""
    fronts = collections.Counter(frozenset(s) for s in sets)
    programs = sorted({p for f in fronts for p in f}, key=lambda x: scores[x])
    dominated = set()
    found = True
    while found:
        found = False
        for y in programs:
            if y in dominated:
                continue
            others = set(programs) - {y} - dominated
            if all(f & others for f in fronts if y in f):
                dominated.add(y)
                found = True
                break
    freq = collections.Counter()
    for f, n in fronts.items():
        for p in f:
            if p not in dominated:
                freq[p] += n
    new = len(scores) - 1
    if new not in freq:
        return None
    return sum(1 for p, n in freq.items() if n > freq[new])


def parse(run_dir, n_val):
    counter = proposals = last_iter = 0
    cands, outcomes, starts, pend = [], [], {}, {}
    for it, kind, rest in read_log(run_dir):
        if it > last_iter:
            for k in range(last_iter + 1, it + 1):
                starts[k] = (counter, proposals, len(cands), len(outcomes))
            last_iter = it
        if kind == "proposal":
            counter += MINIBATCH
            proposals += 1
            continue
        m = re.match(r"Base program full valset score: (-?\d+(?:\.\d+)?)", rest)
        if m:
            counter += n_val
            cands.append({"val": float(m.group(1)), "after": counter, "front": float(m.group(1)), "rank": 0})
            continue
        if rest.startswith("New subsample score:"):
            counter += MINIBATCH
        elif rest.startswith("New subsample score is better"):
            outcomes.append(True)
        elif rest.startswith("New subsample score is not better"):
            outcomes.append(False)
        elif rest.startswith("Full valset score for new program:"):
            pend = {"val": float(rest.split(":", 1)[1])}
        elif rest.startswith("New valset pareto front scores:"):
            xs = ast.literal_eval(rest.split(":", 1)[1].strip())
            assert len(xs) == n_val, (run_dir, len(xs), n_val)
            pend["front"] = 100 * sum(float(x) for x in xs) / len(xs)
        elif rest.startswith("Updated valset pareto front programs:"):
            pend["sets"] = ast.literal_eval(rest.split(":", 1)[1].strip())
        elif re.match(r"New program candidate index: (\d+)", rest):
            counter += n_val
            scores = [c["val"] for c in cands] + [pend["val"]]
            cands.append({"val": pend["val"], "after": counter, "front": pend["front"],
                          "rank": parent_rank(pend["sets"], scores)})
            pend = {}
    return {"cands": cands, "outcomes": outcomes, "starts": starts, "total": counter, "proposals": proposals,
            "iterations": last_iter}


def restart_times(values, afters, gain):
    """ref[n] = counter of the last restart among the first n candidates: a candidate restarts the clock when its
    value is at least `gain` above the value at the last restart (gain None: any rise above the tolerance)."""
    ref, level, when = [None], values[0], afters[0]
    for v, a in zip(values, afters):
        if (v > level + TOL) if gain is None else (v >= level + gain - 1e-9):
            level, when = v, a
        ref.append(when)
    return ref


def settings():
    S = []
    S += [("R0 best", {"P": p}) for p in P_GRID]
    S += [("R1 passes", {"K": k}) for k in (2, 3, 4, 5, 6, 8, 10)]
    S += [("R2 min_gain", {"P": p, "d": d}) for p in P_GRID for d in D_GRID]
    S += [("R3a front", {"P": p}) for p in P_GRID]
    S += [("R3b front_gain", {"P": p, "d": d}) for p in P_GRID for d in D_GRID]
    S += [("R3c front_window", {"P": p, "d": d}) for p in P_GRID for d in D_GRID]
    S += [("R3d front_parent", {"P": p, "k": k}) for p in P_GRID for k in (1, 3, 5)]
    S += [("R4 accept", {"F": f, "K": k, "x": x}) for f in (0.2, 0.3, 0.4) for k in (20, 30, 40) for x in (0.05, 0.10, 0.15, 0.20, 0.25)]
    S += [("R5 gain_noise", {"W": w, "c": c}) for w in (0.15, 0.2, 0.3, 0.4) for c in (0.1, 0.25, 0.5, 1.0)]
    return S


def label(family, par):
    return family + "(" + ", ".join(f"{k}={v}" for k, v in par.items()) + ")"


def apply_rule(run, family, par):
    T, B, n_val = run["traj"], run["budget"], run["n_val"]
    cands = T["cands"]
    val = [c["val"] for c in cands]
    front = [c["front"] for c in cands]
    after = [c["after"] for c in cands]
    fam = family.split()[0]
    ref = None
    if fam == "R2":
        ref = restart_times(val, after, par["d"])
    elif fam == "R3a":
        ref = restart_times(front, after, None)
    elif fam == "R3b":
        ref = restart_times(front, after, par["d"])
    elif fam == "R3d":
        ref, when = [None], after[0]
        level = front[0]
        for c in cands:
            rose = c["front"] > level + TOL
            level = max(level, c["front"])
            if rose and c["rank"] is not None and c["rank"] < par["k"]:
                when = c["after"]
            ref.append(when)

    def at(values, tau, n):
        """Value held at counter tau among the first n candidates."""
        out = values[0]
        for i in range(n):
            if after[i] <= tau:
                out = values[i]
        return out

    for k in range(1, T["iterations"] + 1):
        t, _, n, n_out = T["starts"][k]
        if n == 0:
            continue
        best = best_first(val[:n])
        if fam == "R0":
            stop = t - after[best] >= par["P"] * B
        elif fam == "R1":
            stop = n - 1 - best >= par["K"]
        elif fam in ("R2", "R3a", "R3b", "R3d"):
            stop = t - ref[n] >= par["P"] * B
        elif fam == "R3c":
            w = par["P"] * B
            stop = t >= after[0] + w and front[n - 1] - at(front, t - w, n) < par["d"] - 1e-9
        elif fam == "R4":
            K = par["K"]
            stop = t >= par["F"] * B and n_out >= K and sum(T["outcomes"][n_out - K:n_out]) / K < par["x"] - 1e-9
        elif fam == "R5":
            w = par["W"] * B
            if t < after[0] + w:
                stop = False
            else:
                best_before = max(val[i] for i in range(n) if after[i] <= t - w)
                p = min(0.95, max(0.05, val[best] / 100))
                se = 100 * math.sqrt(p * (1 - p) / n_val)
                stop = (val[best] - best_before) * max(0, B - t) / w < par["c"] * se
        else:
            raise ValueError(family)
        if stop:
            return finish(run, k, t, best)
    return finish(run, None, T["total"], best_first(val))


def finish(run, k, t, returned):
    val = [c["val"] for c in run["traj"]["cands"]]
    full = best_first(val)
    return {"stop_before_iteration": k, "counter": t, "returned": returned, "val_loss": round(val[full] - val[returned], 4),
            "same_program": returned == full, "rollouts_saved": round(1 - t / run["traj"]["total"], 4)}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarise(rs):
    return {"runs": len(rs), "saved": mean(r["rollouts_saved"] for r in rs), "loss": mean(r["val_loss"] for r in rs),
            "max_loss": max(r["val_loss"] for r in rs), "same": sum(r["same_program"] for r in rs),
            "no_saving": sum(r["rollouts_saved"] == 0 for r in rs)}


def choose(table, family, runs):
    """Largest mean saving among the family's settings with mean validation loss <= MAX_LOSS on `runs`."""
    best = None
    for (fam, par), res in table.items():
        if fam != family:
            continue
        s = summarise([res[r] for r in runs])
        if s["loss"] <= MAX_LOSS and (best is None or s["saved"] > best[1]["saved"] + 1e-12):
            best = ((fam, par), s)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--specs", default="analysis/outputs/stopping_specs")
    ap.add_argument("--md", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    runs, problems = {}, []
    for group in ("calibration", "fresh", "table3"):
        for r in rep["runs"][group]:
            key = (group, r["task"], r["opt"], r["seed"])
            run = dict(r, group=group, traj=parse(r["run_dir"], r["n_val"]))
            runs[key] = run
            T = run["traj"]
            if T["total"] != r["counter_end"] or len(T["cands"]) != r["n_candidates"] or T["proposals"] != r["proposals"]:
                problems.append(f"{r['run_dir']}: counter, candidates or proposals differ from replay_stop.py")
            if len(T["outcomes"]) != T["proposals"]:
                problems.append(f"{r['run_dir']}: {len(T['outcomes'])} minibatch outcomes for {T['proposals']} proposals")
            for p in P_GRID:   # R0 here must be the rule of replay_stop.py
                a, b = apply_rule(run, "R0 best", {"P": p}), r["by_p"][f"{p:.2f}"]
                if (a["stop_before_iteration"], a["counter"], a["returned"]) != (b["stop_before_iteration"], b["counter"], b["returned"]):
                    problems.append(f"{r['run_dir']}: R0 at P = {p} differs from replay_stop.py")

    table = {}
    for family, par in settings():
        key = (family, tuple(sorted(par.items())))
        table[key] = {k: apply_rule(run, family, par) for k, run in runs.items()}
    cal = [k for k in runs if k[0] == "calibration"]
    fresh = [k for k in runs if k[0] == "fresh"]
    t3 = [k for k in runs if k[0] == "table3"]
    tasks = sorted({k[1] for k in cal})
    families = list(dict.fromkeys(f for f, _ in settings()))
    assert len(cal) == 18

    scored = {}   # (task, seed) -> candidates with a test score or a scoring under way
    short = {"hotpot": "HotpotQA", "hover": "HoVer", "aime": "AIME", "livebench": "LiveBench", "pupa": "PUPA"}
    for path in glob.glob(os.path.join(args.specs, "*.json")):
        s = json.load(open(path, encoding="utf-8"))
        scored.setdefault((short[s["task"]], s["seed"]), set()).update(
            {s["stop_candidate"], s["full_candidate"]} | ({s["unified_candidate"]} if "unified_candidate" in s else set()))

    out = {"problems": problems, "families": {}}
    L = ["# Further stopping rules, replayed on the logs (plan 2.17, addendum of 2026-12-09 15:51)\n",
         "Exploratory and validation-level. Runs: 18 calibration (plain GEPA, six tasks), 4 fresh seeds, 24 Table 3. "
         f"Checks against `replay_stop.py` that failed: {len(problems)}.\n"]
    L += [f"- CHECK {p}" for p in problems]

    L += ["\n## Leave one task out: each task with the setting chosen on the other five tasks (18 runs)\n",
          "Chosen: the largest mean rollout saving among the settings with a mean validation loss of at most 1.0 point on the other tasks.\n",
          "| Rule | settings in the grid | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | settings chosen |",
          "|---|---|---|---|---|---|---|---|"]
    for fam in families:
        held, chosen = [], collections.Counter()
        for t in tasks:
            others = [k for k in cal if k[1] != t]
            c = choose(table, fam, others)
            for k in cal:
                if k[1] != t:
                    continue
                if c is None:
                    held.append(finish(runs[k], None, runs[k]["traj"]["total"], best_first([x["val"] for x in runs[k]["traj"]["cands"]])))
                else:
                    held.append(table[c[0]][k])
            chosen[label(fam, dict(c[0][1])) if c else "never stop"] += 1
        s = summarise(held)
        n_set = sum(1 for f, _ in settings() if f == fam)
        out["families"][fam] = {"held_out": s, "held_out_settings": dict(chosen)}
        L.append(f"| {fam} | {n_set} | {100 * s['saved']:.1f} % | {s['loss']:.2f} | {s['max_loss']:.2f} | {s['same']} of 18 | {s['no_saving']} | "
                 + "; ".join(f"{k.split('(', 1)[1][:-1]} ({v} tasks)" if "(" in k else f"{k} ({v} tasks)" for k, v in chosen.most_common()) + " |")

    L += ["\n## The setting chosen on all 18 runs, applied to the other runs\n",
          "| Rule | setting | 18 calibration runs: saved, loss, same | 4 fresh seeds: saved, loss, same | 24 Table 3 runs: saved, loss, same | "
          "stop-point program has a test score (of 18) |", "|---|---|---|---|---|---|"]
    for fam in families:
        c = choose(table, fam, cal)
        if c is None:
            L.append(f"| {fam} | no setting meets the loss limit | | | | |")
            continue
        res = table[c[0]]
        f = lambda ks: (lambda s: f"{100 * s['saved']:.1f} %, {s['loss']:.2f}, {s['same']} of {s['runs']}")(summarise([res[k] for k in ks]))
        covered = sum(1 for k in cal if res[k]["same_program"] or res[k]["returned"] in scored.get((k[1], k[3]), set()))
        out["families"][fam].update({"all_setting": dict(c[0][1]), "calibration": summarise([res[k] for k in cal]),
                                     "fresh": summarise([res[k] for k in fresh]), "table3": summarise([res[k] for k in t3]),
                                     "stop_program_scored": covered})
        L.append(f"| {fam} | {', '.join(f'{a}={b}' for a, b in c[0][1])} | {f(cal)} | {f(fresh)} | {f(t3)} | {covered} |")

    L += ["\n## Per run: the setting chosen on all 18 runs (rollouts saved; validation loss where the program differs)\n",
          "| task | seed | " + " | ".join(f.split()[0] for f in families) + " |", "|---|---|" + "---|" * len(families)]
    picks = {fam: choose(table, fam, cal) for fam in families}
    for k in sorted(cal, key=lambda k: (k[1], k[3])):
        cells = []
        for fam in families:
            if picks[fam] is None:
                cells.append("-")
                continue
            r = table[picks[fam][0]][k]
            cells.append(f"{100 * r['rollouts_saved']:.0f} %" + ("" if r["same_program"] else f" ({r['val_loss']:.2f})"))
        L.append(f"| {k[1]} | {k[3]} | " + " | ".join(cells) + " |")

    # how often the two signals move, per accepted candidate (18 calibration runs)
    gains_best, gains_front, n_acc, front_up, best_up, parent = [], [], 0, 0, 0, collections.Counter()
    for k in cal:
        cands = runs[k]["traj"]["cands"]
        top = cands[0]["val"]
        for prev, c in zip(cands, cands[1:]):
            n_acc += 1
            g = c["front"] - prev["front"]
            if g > TOL:
                front_up += 1
                gains_front.append(g * runs[k]["n_val"] / 100)
                parent["filtered out" if c["rank"] is None else ("top 1" if c["rank"] < 1 else "top 3" if c["rank"] < 3 else "top 5" if c["rank"] < 5 else "lower")] += 1
            if c["val"] > top:
                best_up += 1
                gains_best.append(c["val"] - top)
                top = c["val"]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
    out["signals"] = {"accepted_candidates": n_acc, "raise_front": front_up, "set_new_best": best_up,
                      "front_gain_examples": {"median": q(gains_front, 0.5), "p75": q(gains_front, 0.75), "p90": q(gains_front, 0.9)},
                      "front_raisers_by_parent_rank": dict(parent)}
    L += ["\n## How often each signal moves (18 calibration runs)\n",
          f"- Accepted candidates (each had a full validation pass): {n_acc}. A new best validation score: {best_up} ({100 * best_up / n_acc:.0f} %). "
          f"A higher front score: {front_up} ({100 * front_up / n_acc:.0f} %).",
          f"- Size of a front rise, in validation examples (score gained x number of examples): median {q(gains_front, 0.5):.1f}, "
          f"75th percentile {q(gains_front, 0.75):.1f}, 90th {q(gains_front, 0.9):.1f}; "
          f"rises of at most one example: {sum(g <= 1 + 1e-6 for g in gains_front)}, of at most three: {sum(g <= 3 + 1e-6 for g in gains_front)}.",
          f"- Size of a new best, in points: median {q(gains_best, 0.5):.2f}, 75th percentile {q(gains_best, 0.75):.2f}.",
          "- Parent rank of the candidates that raised the front: " + ", ".join(f"{k} {v}" for k, v in sorted(parent.items())) + "."]

    with open(args.csv, "w", encoding="utf-8") as fh:
        fh.write("family,setting,cal_saved,cal_loss,cal_max_loss,cal_same,fresh_saved,fresh_loss,fresh_same,table3_saved,table3_loss,table3_same\n")
        for (fam, par), res in table.items():
            a, b, c = (summarise([res[k] for k in g]) for g in (cal, fresh, t3))
            fh.write(f"{fam},{' '.join(f'{x}={y}' for x, y in par)},{a['saved']:.4f},{a['loss']:.3f},{a['max_loss']:.2f},{a['same']},"
                     f"{b['saved']:.4f},{b['loss']:.3f},{b['same']},{c['saved']:.4f},{c['loss']:.3f},{c['same']}\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(args.md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
