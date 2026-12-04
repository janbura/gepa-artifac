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
from analysis.stopping.stats import boot  # noqa: E402

SHORT = {"HotpotQA": "hotpot", "HoVer": "hover"}
N, MARGIN, MIN_SAVING = 300, -2.0, 0.25


def reported(run_dir):
    with open(os.path.join(run_dir, "evaluation_results", "evaluation_result.txt")) as f:
        return float(f.read().splitlines()[1].split(",")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    runs = [dict(r, group=g) for g in ("calibration", "fresh") for r in rep["runs"][g]
            if r["task"] in SHORT and r["opt"] == "GEPA"]
    assert len([r for r in runs if r["group"] == "calibration"]) == 6 and len([r for r in runs if r["group"] == "fresh"]) == 4
    assert all(not r["problems"] for r in runs)

    rows, diffs = [], {}
    for r in runs:
        s = r["held_out"]
        row = {"task": r["task"], "seed": r["seed"], "group": r["group"], "p": s["p"], "same": s["same_program"],
               "rollouts_saved": s["rollouts_saved"], "reflections_saved": s["reflections_saved"], "val_loss": s["val_loss"],
               "stop_iteration": s["stop_before_iteration"], "iterations": r["iterations"], "logged_full": reported(r["run_dir"])}
        if s["same_program"]:
            d = [0.0] * N
            row.update(stop=None, full=None)
        else:
            sc = json.load(open(os.path.join(args.scores, f"stop_{SHORT[r['task']]}_s{r['seed']}.json"), encoding="utf-8"))
            assert sc["mode"] == "server" and sc["new_cache"] and sc["n_test"] == N and list(sc["programs"]) == ["stop", "full"]
            d = [100 * (a - b) for a, b in zip(sc["programs"]["stop"]["per_example"], sc["programs"]["full"]["per_example"])]
            row.update(stop=sc["programs"]["stop"]["score"], full=sc["programs"]["full"]["score"])
        row["diff"] = statistics.mean(d)
        if r["group"] == "fresh":
            marker_path = os.path.join(r["run_dir"], "stop_marker.json")
            times = json.load(open(os.path.join(r["run_dir"], "stop_times.json")))
            if os.path.exists(marker_path):
                m = json.load(open(marker_path))
                row["live_agrees"] = (m["stop_before_iteration"] == s["stop_before_iteration"] and m["counter"] == s["counter"]
                                      and m["returned"] == s["returned"])
                row["time_saved"] = 1 - m["loop_seconds"] / times["loop_seconds"]
            else:
                row["live_agrees"] = s["rollouts_saved"] == 0
                row["time_saved"] = 0.0
        rows.append(row)
        diffs[(r["task"], r["group"], r["seed"])] = d

    def unit_means(keep):
        out = []
        for t in SHORT:
            ds = [d for (task, g, s), d in diffs.items() if task == t and keep(g)]
            out += [statistics.mean(x[u] for x in ds) for u in range(N)]
        return out

    def summary(keep):
        u = unit_means(keep)
        lo, hi = boot(u)
        sel = [r for r in rows if keep(r["group"])]
        return {"mean": statistics.mean(u), "lo": lo, "hi": hi, "n_units": len(u), "runs": len(sel),
                "rollouts_saved": statistics.mean(r["rollouts_saved"] for r in sel),
                "reflections_saved": statistics.mean(r["reflections_saved"] for r in sel),
                "same_program": sum(r["same"] for r in sel)}

    res = {"all": summary(lambda g: True), "table1_held_out": summary(lambda g: g == "calibration"),
           "fresh": summary(lambda g: g == "fresh")}
    a = res["all"]
    non_inferior = a["lo"] > MARGIN
    verdict = ("positive" if a["rollouts_saved"] >= MIN_SAVING else "safe but small") if non_inferior else "negative"
    fresh_rows = [r for r in rows if r["group"] == "fresh"]

    L = ["# Early stopping of GEPA (plan 2.17): test result\n",
         f"Verdict: **{verdict}**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: {a['mean']:+.2f} points "
         f"(95 % interval {a['lo']:+.2f} to {a['hi']:+.2f}; non-inferiority margin {MARGIN:+.1f}), with {100 * a['rollouts_saved']:.1f} % "
         f"of the rollouts and {100 * a['reflections_saved']:.1f} % of the reflection calls saved (mean of {a['runs']} runs; "
         f"{a['same_program']} of them return the same program at the stop).\n",
         "| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |", "|---|---|---|---|---|---|"]
    for name, key in [("all ten runs (primary)", "all"), ("six held-out Table 1 runs", "table1_held_out"), ("four fresh-seed runs", "fresh")]:
        r = res[key]
        L.append(f"| {name} | {r['mean']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | {100 * r['rollouts_saved']:.1f} % | "
                 f"{100 * r['reflections_saved']:.1f} % | {r['same_program']} of {r['runs']} |")
    L += ["", "## Per run\n",
          "| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | "
          "full, logged by the run | stop - full | wall-clock saved | live stop = replay |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["task"], r["seed"])):
        f = lambda x: "same program" if x is None else f"{x:.2f}"
        L.append(f"| {r['task']} | {r['seed']} | {r['p']} | {r['stop_iteration']} ({r['iterations']}) | {100 * r['rollouts_saved']:.1f} % | "
                 f"{r['val_loss']:.2f} | {f(r['stop'])} | {f(r['full'])} | {r['logged_full']:.2f} | {r['diff']:+.2f} | "
                 + (f"{100 * r['time_saved']:.1f} % | {'yes' if r['live_agrees'] else 'NO'} |" if r["group"] == "fresh" else "- | - |"))
    if fresh_rows:
        L += ["", f"Fresh seeds: mean wall-clock saving of the optimization loop {100 * statistics.mean(r['time_saved'] for r in fresh_rows):.1f} %; "
                  f"the live stop point equals the replay in {sum(r['live_agrees'] for r in fresh_rows)} of {len(fresh_rows)} runs."]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump({"verdict": verdict, "summary": res, "runs": rows}, fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
