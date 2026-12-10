"""
Analysis of plan section 2.17 (early stopping). Run once.

Inputs: the replay with the fresh seeds included (stopping_replay.json: groups "calibration" and
"fresh"), the score_programs outputs stop_<task>_s<seed>.json (programs "stop" and "full" of a
run, scored fresh in one job with a shared cache) for the runs whose stop-point program differs
from the returned one, and for the fresh seeds the files the optimizer wrote (stop_marker.json,
stop_times.json).

Per test example and task: stopped minus full, averaged over the runs of the task (a run that
returns the same program contributes 0). Primary: the mean over the 600 example-units of HotpotQA
and HoVer, 95 % bootstrap interval; non-inferior if the lower end is above -2.0 points.

usage (repo root): python3 -I analysis/stopping/analyse.py --replay analysis/outputs/stopping_replay.json \
           --scores results/stopping_scores \
           --out analysis/outputs/stopping_result.md --json analysis/outputs/stopping_result.json
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.stats import boot, fresh_cache  # noqa: E402

SHORT = {"HotpotQA": "hotpot", "HoVer": "hover"}
N, MARGIN, MIN_SAVING = 300, -2.0, 0.25


def reported(run_dir):
    """Test score the run logged for its returned program; None for a run whose final test pass did not
    finish (HotpotQA seed 6, plan 2.17, addendum of 2026-12-10)."""
    path = os.path.join(run_dir, "evaluation_results", "evaluation_result.txt")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return float(f.read().splitlines()[1].split(",")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--verdict-on", default="all", choices=["all", "fresh"],
                    help="fresh: the verdict is given for the fresh-seed runs (addendum of 2026-12-09 16:20)")
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    runs = [dict(r, group=g) for g in ("calibration", "fresh") for r in rep["runs"][g]
            if r["task"] in SHORT and r["opt"] == "GEPA"]
    assert len([r for r in runs if r["group"] == "calibration"]) == 6 and len([r for r in runs if r["group"] == "fresh"]) in (4, 8)
    assert all(not r["problems"] for r in runs)

    unified = f"{rep['choice']['all_calibration']['p']:.2f}"
    results = {}
    for rule in ("unified", "held_out"):
        results[rule] = one_rule(runs, args, rule, unified)
    L = ["# Early stopping of GEPA (plan 2.17): test result\n"]
    for rule, title in (("unified", f"One setting for all tasks: P = {float(unified)} (chosen on all 18 calibration runs; addendum of 2026-12-04)"),
                        ("held_out", "Leave one task out: each task with the P chosen on the other tasks (as registered)")):
        L += [f"## {title}\n"] + results[rule]["lines"] + [""]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump({k: {x: v[x] for x in ("verdict", "summary", "runs")} for k, v in results.items()}, fh, indent=1)
    print("\n".join(L))


def one_rule(runs, args, rule, unified):
    rows, diffs = [], {}
    for r in runs:
        s = r["held_out"] if rule == "held_out" else dict(r["by_p"][unified], p=float(unified))
        row = {"task": r["task"], "seed": r["seed"], "group": r["group"], "p": s["p"], "same": s["same_program"],
               "rollouts_saved": s["rollouts_saved"], "reflections_saved": s["reflections_saved"], "val_loss": s["val_loss"],
               "stop_iteration": s["stop_before_iteration"], "iterations": r["iterations"], "logged_full": reported(r["run_dir"])}
        if s["same_program"]:
            d = [0.0] * N
            row.update(stop=None, full=None)
        else:
            sc = json.load(open(os.path.join(args.scores, f"stop_{SHORT[r['task']]}_s{r['seed']}.json"), encoding="utf-8"))
            assert sc["mode"] == "server" and fresh_cache(sc) and sc["n_test"] == N and list(sc["programs"])[:2] == ["stop", "full"]
            name = "stop" if s["returned"] == r["held_out"]["returned"] else "stop_unified"
            d = [100 * (a - b) for a, b in zip(sc["programs"][name]["per_example"], sc["programs"]["full"]["per_example"])]
            row.update(stop=sc["programs"][name]["score"], full=sc["programs"]["full"]["score"])
        row["diff"] = statistics.mean(d)
        if r["group"] == "fresh":
            marker_path = os.path.join(r["run_dir"], "stop_marker.json")
            times = json.load(open(os.path.join(r["run_dir"], "stop_times.json")))
            # seeds 3 and 4: the optimizer recorded the stop of the leave-one-task-out P; from seed 5 on that of
            # the one setting for all tasks (addendum of 2026-12-09 16:20). Another P has no live record
            recorded = r["held_out"]["p"] if r["seed"] in (3, 4) else float(unified)
            live = abs(s["p"] - recorded) < 1e-9
            if live and os.path.exists(marker_path):
                assert abs(json.load(open(marker_path))["patience"] - recorded) < 1e-9, marker_path
            if not live:
                row["live_agrees"], row["time_saved"] = None, None
            elif os.path.exists(marker_path):
                m = json.load(open(marker_path))
                row["live_agrees"] = (m["stop_before_iteration"] == s["stop_before_iteration"] and m["counter"] == s["counter"]
                                      and m["returned"] == s["returned"])
                row["time_saved"] = 1 - m["loop_seconds"] / times["loop_seconds"]
            else:
                row["live_agrees"] = s["rollouts_saved"] == 0
                row["time_saved"] = 0.0
        rows.append(row)
        diffs[(r["task"], "new" if r["group"] == "fresh" and r["seed"] >= 5 else r["group"], r["seed"])] = d
        row["set"] = "new" if r["group"] == "fresh" and r["seed"] >= 5 else r["group"]

    def unit_means(keep):
        out = []
        for t in SHORT:
            ds = [d for (task, g, s), d in diffs.items() if task == t and keep(g)]
            out += [statistics.mean(x[u] for x in ds) for u in range(N)]
        return out

    def summary(keep):
        u = unit_means(keep)
        lo, hi = boot(u)
        sel = [r for r in rows if keep(r["set"])]
        return {"mean": statistics.mean(u), "lo": lo, "hi": hi, "n_units": len(u), "runs": len(sel),
                "rollouts_saved": statistics.mean(r["rollouts_saved"] for r in sel),
                "reflections_saved": statistics.mean(r["reflections_saved"] for r in sel),
                "same_program": sum(r["same"] for r in sel)}

    res = {"all": summary(lambda g: True), "table1_held_out": summary(lambda g: g == "calibration"),
           "fresh": summary(lambda g: g in ("fresh", "new"))}
    has_new = any(r["set"] == "new" for r in rows)
    if has_new:
        res["fresh_new"] = summary(lambda g: g == "new")
    a = res[args.verdict_on]
    non_inferior = a["lo"] > MARGIN
    verdict = ("positive" if a["rollouts_saved"] >= MIN_SAVING else "safe but small") if non_inferior else "negative"
    fresh_rows = [r for r in rows if r["group"] == "fresh"]

    which = "" if args.verdict_on == "all" else " (given for the fresh-seed runs)"
    L = [f"Verdict{which}: **{verdict}**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: {a['mean']:+.2f} points "
         f"(95 % interval {a['lo']:+.2f} to {a['hi']:+.2f}; non-inferiority margin {MARGIN:+.1f}), with {100 * a['rollouts_saved']:.1f} % "
         f"of the rollouts and {100 * a['reflections_saved']:.1f} % of the reflection calls saved (mean of {a['runs']} runs; "
         f"{a['same_program']} of them return the same program at the stop).\n",
         "| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |", "|---|---|---|---|---|---|"]
    names = [("all runs", "all"), ("Table 1 runs", "table1_held_out"), ("fresh-seed runs", "fresh")]
    if has_new:
        names.append(("fresh-seed runs of seeds 5 and 6 alone", "fresh_new"))
    for name, key in names:
        r = res[key]
        name = f"{name} ({r['runs']})"
        L.append(f"| {name} | {r['mean']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | {100 * r['rollouts_saved']:.1f} % | "
                 f"{100 * r['reflections_saved']:.1f} % | {r['same_program']} of {r['runs']} |")
    L += ["", "| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | "
              "full, logged by the run | stop - full | wall-clock saved | live stop = replay |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["task"], r["seed"])):
        f = lambda x: "same program" if x is None else f"{x:.2f}"
        if r["group"] != "fresh" or r["time_saved"] is None:
            live = "- | - |"
        else:
            live = f"{100 * r['time_saved']:.1f} % | {'yes' if r['live_agrees'] else 'NO'} |"
        L.append(f"| {r['task']} | {r['seed']} | {r['p']} | {r['stop_iteration']} ({r['iterations']}) | {100 * r['rollouts_saved']:.1f} % | "
                 f"{r['val_loss']:.2f} | {f(r['stop'])} | {f(r['full'])} | {'not logged' if r['logged_full'] is None else format(r['logged_full'], '.2f')} | {r['diff']:+.2f} | " + live)
    timed = [r for r in fresh_rows if r["time_saved"] is not None]
    if timed:
        L += ["", f"Fresh seeds with a live record of this P ({len(timed)} runs): mean wall-clock saving of the optimization loop "
                  f"{100 * statistics.mean(r['time_saved'] for r in timed):.1f} %; the live stop point equals the replay in "
                  f"{sum(bool(r['live_agrees']) for r in timed)} of {len(timed)} runs."]
    return {"verdict": verdict, "summary": res, "runs": rows, "lines": L}


if __name__ == "__main__":
    main()
