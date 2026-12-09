"""
Early stopping on all six Qwen3-8B tasks (plan section 2.17, addendum of 2026-12-09). Run once.

Inputs: the replay (stopping_replay.json, group "calibration": the 18 plain GEPA runs) and the
score_programs outputs stop_<task>_s<seed>.json (programs "stop" and "full" of a run, scored in one
job on a new shared cache) for the runs whose stop-point program differs from the returned one.

Per run and test example: stopped minus full (0 where the program is the same). Per task: the mean
over the three seeds per test example, then the mean over the examples; 95 % bootstrap interval over
groups of test examples with identical inputs (the copies of an AIME problem, PUPA's repeated rows).
Six tasks: the unweighted mean of the task means, resampled inside each task.

usage (repo root): python3 -I analysis/stopping/analyse_all_tasks.py --replay analysis/outputs/stopping_replay.json \
           --scores results/stopping_scores --out analysis/outputs/stopping_all_tasks.md --json analysis/outputs/stopping_all_tasks.json
"""

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.stats import fresh_cache  # noqa: E402

SHORT = {"HotpotQA": "hotpot", "HoVer": "hover", "IFBench": "ifbench", "LiveBench": "livebench", "AIME": "aime", "PUPA": "pupa"}
N_TEST = {"HotpotQA": 300, "HoVer": 300, "IFBench": 294, "LiveBench": 126, "AIME": 150, "PUPA": 221}
MARGIN, MIN_SAVING, B = -2.0, 0.25, 10000


def reported(run_dir):
    with open(os.path.join(run_dir, "evaluation_results", "evaluation_result.txt")) as f:
        return float(f.read().splitlines()[1].split(",")[0])


def cluster_sums(units, groups):
    """Sum and size of every group of test examples with identical inputs."""
    acc = {}
    for u, g in zip(units, groups):
        s, n = acc.get(g, (0.0, 0))
        acc[g] = (s + u, n + 1)
    return list(acc.values())


def boot_tasks(clusters_by_task):
    """Percentile interval of every task mean and of the unweighted mean of the task means; the groups
    of a task are drawn with replacement, and a resampled task mean is its sum over its number of examples."""
    rng = random.Random(0)
    tasks = list(clusters_by_task)
    per_task = {t: [] for t in tasks}
    macro = []
    for _ in range(B):
        means = []
        for t in tasks:
            cl = clusters_by_task[t]
            s = n = 0
            for _ in range(len(cl)):
                a, b = cl[rng.randrange(len(cl))]
                s += a
                n += b
            m = s / n
            per_task[t].append(m)
            means.append(m)
        macro.append(sum(means) / len(means))
    cut = lambda xs: (sorted(xs)[int(0.025 * B) - 1], sorted(xs)[int(0.975 * B) - 1])
    return {t: cut(per_task[t]) for t in tasks}, cut(macro)


def one_rule(runs, scores_dir, rule, unified):
    rows, units, groups = [], {}, {}
    for r in runs:
        t = r["task"]
        s = r["held_out"] if rule == "held_out" else dict(r["by_p"][unified], p=float(unified))
        n = N_TEST[t]
        row = {"task": t, "seed": r["seed"], "p": s["p"], "same": s["same_program"], "rollouts_saved": s["rollouts_saved"],
               "reflections_saved": s["reflections_saved"], "val_loss": s["val_loss"], "stop_iteration": s["stop_before_iteration"],
               "iterations": r["iterations"], "logged_full": reported(r["run_dir"]), "stop": None, "full": None, "notes": {}}
        if s["same_program"]:
            d = [0.0] * n
        else:
            sc = json.load(open(os.path.join(scores_dir, f"stop_{SHORT[t]}_s{r['seed']}.json"), encoding="utf-8"))
            assert sc["mode"] == "server" and fresh_cache(sc) and sc["n_test"] == n and "smoke_test_limit" not in sc, (t, r["seed"])
            assert list(sc["programs"])[:2] == ["stop", "full"]
            name = "stop" if s["returned"] == r["held_out"]["returned"] else "stop_unified"
            assert sc["programs"][name]["instructions"] != sc["programs"]["full"]["instructions"]
            d = [100 * (a - b) for a, b in zip(sc["programs"][name]["per_example"], sc["programs"]["full"]["per_example"])]
            assert len(d) == n
            row.update(stop=sc["programs"][name]["score"], full=sc["programs"]["full"]["score"])
            for prog in (name, "full"):
                v = sc["programs"][prog]
                row["notes"][prog] = {k: v[k] for k in ("n_errors", "metric_errors", "empty_fields") if k in v}
            if "groups" in sc:
                assert groups.setdefault(t, sc["groups"]) == sc["groups"], t
        row["diff"] = statistics.mean(d)
        rows.append(row)
        units.setdefault(t, []).append(d)

    tasks = [t for t in SHORT if t in units]
    assert all(len(units[t]) == 3 for t in tasks), {t: len(units[t]) for t in tasks}
    task_units = {t: [statistics.mean(x[u] for x in units[t]) for u in range(N_TEST[t])] for t in tasks}
    clusters = {t: cluster_sums(task_units[t], groups.get(t, list(range(N_TEST[t])))) for t in tasks}
    ci_task, ci_macro = boot_tasks(clusters)
    per_task = {}
    for t in tasks:
        sel = [r for r in rows if r["task"] == t]
        per_task[t] = {"mean": statistics.mean(task_units[t]), "lo": ci_task[t][0], "hi": ci_task[t][1], "n_test": N_TEST[t],
                       "n_groups": len(clusters[t]), "rollouts_saved": statistics.mean(r["rollouts_saved"] for r in sel),
                       "reflections_saved": statistics.mean(r["reflections_saved"] for r in sel),
                       "val_loss": statistics.mean(r["val_loss"] for r in sel), "same_program": sum(r["same"] for r in sel)}
    macro = {"mean": statistics.mean(per_task[t]["mean"] for t in tasks), "lo": ci_macro[0], "hi": ci_macro[1], "tasks": len(tasks),
             "runs": len(rows), "rollouts_saved": statistics.mean(r["rollouts_saved"] for r in rows),
             "reflections_saved": statistics.mean(r["reflections_saved"] for r in rows), "same_program": sum(r["same"] for r in rows)}
    non_inferior = macro["lo"] > MARGIN
    verdict = ("positive" if macro["rollouts_saved"] >= MIN_SAVING else "safe but small") if non_inferior else "negative"

    L = [f"Verdict (descriptive, see the plan): **{verdict}**. Stopped minus full, unweighted mean of the {len(tasks)} task means: "
         f"{macro['mean']:+.2f} points (95 % interval {macro['lo']:+.2f} to {macro['hi']:+.2f}; margin {MARGIN:+.1f}), with "
         f"{100 * macro['rollouts_saved']:.1f} % of the rollouts and {100 * macro['reflections_saved']:.1f} % of the reflection calls saved "
         f"(mean of {macro['runs']} runs; {macro['same_program']} of them return the same program at the stop).\n",
         "| Task | test examples (groups) | stopped - full (points) | 95 % interval | rollouts saved | validation loss | same program |",
         "|---|---|---|---|---|---|---|"]
    for t in tasks:
        p = per_task[t]
        L.append(f"| {t} | {p['n_test']} ({p['n_groups']}) | {p['mean']:+.2f} | {p['lo']:+.2f} to {p['hi']:+.2f} | "
                 f"{100 * p['rollouts_saved']:.1f} % | {p['val_loss']:.2f} | {p['same_program']} of 3 |")
    L.append(f"| mean of the task means | | {macro['mean']:+.2f} | {macro['lo']:+.2f} to {macro['hi']:+.2f} | "
             f"{100 * macro['rollouts_saved']:.1f} % | {statistics.mean(r['val_loss'] for r in rows):.2f} | {macro['same_program']} of {macro['runs']} |")
    L += ["", "| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | "
              "full, logged by the run | stop - full | errors, metric errors, empty fields (stop; full) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "same program" if x is None else f"{x:.2f}"
    for r in sorted(rows, key=lambda r: (list(SHORT).index(r["task"]), r["seed"])):
        notes = "; ".join(json.dumps(v, sort_keys=True) for v in r["notes"].values()) or "-"
        L.append(f"| {r['task']} | {r['seed']} | {r['p']} | {r['stop_iteration']} ({r['iterations']}) | {100 * r['rollouts_saved']:.1f} % | "
                 f"{r['val_loss']:.2f} | {f(r['stop'])} | {f(r['full'])} | {r['logged_full']:.2f} | {r['diff']:+.2f} | {notes} |")
    return {"verdict": verdict, "macro": macro, "tasks": per_task, "runs": rows, "lines": L}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    runs = [r for r in rep["runs"]["calibration"] if r["opt"] == "GEPA"]
    assert len(runs) == 18 and all(not r["problems"] for r in runs) and {r["task"] for r in runs} == set(SHORT)
    unified = f"{rep['choice']['all_calibration']['p']:.2f}"
    results = {rule: one_rule(runs, args.scores, rule, unified) for rule in ("unified", "held_out")}
    L = ["# Early stopping of GEPA on all six tasks (plan 2.17, addendum of 2026-12-09)\n",
         "The 18 runs are the ones P was chosen on (validation trajectories only), so these figures are descriptive; "
         "the fresh-seed runs of `stopping_result.md` are the test on unseen runs.\n"]
    for rule, title in (("unified", f"One setting for all tasks: P = {float(unified)}"),
                        ("held_out", "Leave one task out: each task with the P chosen on the other tasks")):
        L += [f"## {title}\n"] + results[rule]["lines"] + [""]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump({k: {x: v[x] for x in ("verdict", "macro", "tasks", "runs")} for k, v in results.items()}, fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
