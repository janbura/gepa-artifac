"""
Test result for the stopping rule D4 (plan section 2.17, addendum of 2026-12-14): stop when the rollouts since the
last new best validation score are at least the rollouts left in the budget.

D4's program per run comes from the replay (stopping_dynamic_rules.json). A run where D4 returns the run's own
program has difference 0; where it returns the stop-point program of P = 0.30, the two scores of the existing
score file are used; HotpotQA fresh seed 6 uses the two scores of the new scoring (--d4-scores).
Statistics as in analyse.py. Check: the same code, given the programs of P = 0.30, must reproduce the figures of
analyse.py (--check-against) before D4 is computed.

usage (repo root): python3 -I analysis/stopping/analyse_d4.py --replay analysis/outputs/stopping_replay.json \
           --rules analysis/outputs/stopping_dynamic_rules.json --scores results/stopping_scores \
           --check-against analysis/outputs/stopping_result_fresh8.json \
           --d4-scores results/stopping_scores/d4/stop_d4_hotpot_s6.json --spec analysis/outputs/stopping_specs_d4/hotpot_s6.json \
           --out analysis/outputs/stopping_result_d4.md --json analysis/outputs/stopping_result_d4.json
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.rule_grid import parse  # noqa: E402
from analysis.stopping.stats import boot, fresh_cache  # noqa: E402

SHORT = {"HotpotQA": "hotpot", "HoVer": "hover"}
N, MARGIN, MIN_SAVING = 300, -2.0, 0.25
SETS = {"fresh": "the eight fresh-seed runs (verdict)", "table1": "the six Table 1 runs", "all": "all 14 runs"}


def lost(prog):
    return sorted(int(k) for k, v in prog["errors"].items() if v == "InternalServerError")


def pair(sc, name, bound):
    """Per-example difference stop - full in points. bound: None, 'against' (lost examples of full right, of stop
    wrong) or 'for' (the reverse)."""
    a, b = list(sc["programs"][name]["per_example"]), list(sc["programs"]["full"]["per_example"])
    if bound:
        for i in lost(sc["programs"][name]):
            a[i] = 0.0 if bound == "against" else 1.0
        for i in lost(sc["programs"]["full"]):
            b[i] = 1.0 if bound == "against" else 0.0
    return [100 * (x - y) for x, y in zip(a, b)], 100 * sum(a) / N, 100 * sum(b) / N


def load(path):
    sc = json.load(open(path, encoding="utf-8"))
    assert sc["mode"] == "server" and fresh_cache(sc) and sc["n_test"] == N and "limit" not in sc, path
    assert list(sc["programs"])[:2] == ["stop", "full"] and not sc["checks"], path
    return sc


def compute(runs, choice, args, bound=None):
    """choice(run) -> {"returned", "same_program", "rollouts_saved", "reflections_saved", "stop_before_iteration", "source"}"""
    rows, diffs = [], {}
    for r in runs:
        c = choice(r)
        row = {"task": r["task"], "seed": r["seed"], "set": "fresh" if r["group"] == "fresh" else "table1", **c,
               "iterations": r["iterations"], "stop": None, "full": None, "lost": 0}
        if c["same_program"]:
            d = [0.0] * N
        else:
            if c["source"] == "d4":
                sc, name = load(args.d4_scores), "stop"
                spec = json.load(open(args.spec, encoding="utf-8"))
                assert (spec["task"], spec["seed"], spec["stop_candidate"], spec["full_candidate"]) == \
                    (SHORT[r["task"]], r["seed"], c["returned"], r["returned"]), "spec and replay differ"
                for n in ("stop", "full"):
                    got = sc["programs"][n]["instructions"]
                    assert all(got[k] == v for k, v in spec["programs"][n]["instructions"].items()), "scored instructions differ from the spec"
            else:
                sc = load(os.path.join(args.scores, f"stop_{SHORT[r['task']]}_s{r['seed']}.json"))
                name = "stop" if c["returned"] == r["held_out"]["returned"] else "stop_unified"
            d, row["stop"], row["full"] = pair(sc, name, bound)
            row["lost"] = len(lost(sc["programs"][name])) + len(lost(sc["programs"]["full"]))
        row["diff"] = statistics.mean(d)
        rows.append(row)
        diffs[(r["task"], row["set"], r["seed"])] = d
    out = {"runs": rows, "summary": {}}
    for key in SETS:
        keep = (lambda g: True) if key == "all" else (lambda g, key=key: g == key)
        units = []
        for t in SHORT:
            ds = [d for (task, g, s), d in diffs.items() if task == t and keep(g)]
            units += [statistics.mean(x[u] for x in ds) for u in range(N)]
        lo, hi = boot(units)
        sel = [x for x in rows if keep(x["set"])]
        out["summary"][key] = {"mean": statistics.mean(units), "lo": lo, "hi": hi, "n_units": len(units), "runs": len(sel),
                               "rollouts_saved": statistics.mean(x["rollouts_saved"] for x in sel),
                               "reflections_saved": statistics.mean(x["reflections_saved"] for x in sel),
                               "same_program": sum(x["same_program"] for x in sel)}
    a = out["summary"]["fresh"]
    out["verdict"] = ("positive" if a["rollouts_saved"] >= MIN_SAVING else "safe but small") if a["lo"] > MARGIN else "negative"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--check-against", required=True, help="json of analyse.py on the same --scores")
    ap.add_argument("--d4-scores")
    ap.add_argument("--spec", default="analysis/outputs/stopping_specs_d4/hotpot_s6.json")
    ap.add_argument("--out")
    ap.add_argument("--json")
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    rules = json.load(open(args.rules, encoding="utf-8"))["runs"]
    runs = [dict(r, group=g) for g in ("calibration", "fresh") for r in rep["runs"][g] if r["task"] in SHORT and r["opt"] == "GEPA"]
    assert len(runs) == 14

    def r0(r):
        s = r["by_p"]["0.30"]
        return {k: s[k] for k in ("returned", "same_program", "rollouts_saved", "reflections_saved", "stop_before_iteration")} | {"source": "p"}

    def d4(r):
        s = rules[f"{r['group']}|{r['task']}|GEPA|{r['seed']}"]["D4 more than left"]
        T = parse(r["run_dir"], r["n_val"])
        k = s["stop_before_iteration"]
        assert T["total"] == r["counter_end"] and (k is None or T["starts"][k][0] == s["counter"])
        refl = 0.0 if k is None else 1 - T["starts"][k][1] / T["proposals"]
        src = "same" if s["same_program"] else ("p" if s["returned"] == r["by_p"]["0.30"]["returned"] else "d4")
        return {"returned": s["returned"], "same_program": s["same_program"], "rollouts_saved": s["rollouts_saved"],
                "reflections_saved": refl, "stop_before_iteration": k, "source": src}

    # check: the programs of P = 0.30 must give the figures of analyse.py
    ref = json.load(open(args.check_against, encoding="utf-8"))["unified"]["summary"]
    got = compute(runs, r0, args)["summary"]
    for mine, theirs in (("fresh", "fresh"), ("table1", "table1_held_out"), ("all", "all")):
        for k in ("mean", "lo", "hi", "rollouts_saved", "reflections_saved", "same_program"):
            assert abs(got[mine][k] - ref[theirs][k]) < 1e-9, (mine, k, got[mine][k], ref[theirs][k])
    print("check passed: with the programs of P = 0.30 the figures equal those of analyse.py "
          + "; ".join(f"{k} {got[k]['mean']:+.2f} ({got[k]['lo']:+.2f} to {got[k]['hi']:+.2f})" for k in SETS))
    need = [(r["task"], r["seed"], d4(r)["returned"]) for r in runs if d4(r)["source"] == "d4"]
    print("programs of D4 that need the new score file:", need)
    assert need == [("HotpotQA", 6, 15)]
    if not args.d4_scores:
        return

    res = {b or "as scored": compute(runs, d4, args, b) for b in (None, "against", "for")}
    main_res = res["as scored"]
    new = load(args.d4_scores)
    old = load(os.path.join(args.scores, "stop_hotpot_s6.json"))
    L = ["# Stopping rule D4 (stop when the rollouts since the last new best are at least the rollouts left): test result (plan 2.17, addendum of 2026-12-14)\n",
         "Exploratory: D4 was picked from four rules after all trajectories had been seen. A lost request counts as wrong; † marks a run with lost requests.\n",
         f"Verdict (given for the eight fresh-seed runs): **{main_res['verdict']}**.\n",
         "| Runs | D4: stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program | P = 0.30 on the same runs |",
         "|---|---|---|---|---|---|---|"]
    for k, title in SETS.items():
        s, p = main_res["summary"][k], got[k]
        L.append(f"| {title} | {s['mean']:+.2f} | {s['lo']:+.2f} to {s['hi']:+.2f} | {100 * s['rollouts_saved']:.1f} % | "
                 f"{100 * s['reflections_saved']:.1f} % | {s['same_program']} of {s['runs']} | "
                 f"{p['mean']:+.2f} ({p['lo']:+.2f} to {p['hi']:+.2f}), {100 * p['rollouts_saved']:.1f} % saved |")
    L += ["\nBounds for the lost requests in the score files D4 uses:\n",
          "| Runs | lost examples of the returned program right, of the stop-point program wrong | the reverse |", "|---|---|---|"]
    for k, title in SETS.items():
        a, b = res["against"]["summary"][k], res["for"]["summary"][k]
        L.append(f"| {title} | {a['mean']:+.2f} ({a['lo']:+.2f} to {a['hi']:+.2f}) | {b['mean']:+.2f} ({b['lo']:+.2f} to {b['hi']:+.2f}) |")
    L.append(f"\nVerdict at the two bounds: {res['against']['verdict']} / {res['for']['verdict']}.\n")
    L += ["| Task | seed | D4 stops before iteration (of) | rollouts saved | D4 returns | test: stop | test: full (same job) | stop - full |", "|---|---|---|---|---|---|---|---|"]
    for x in sorted(main_res["runs"], key=lambda x: (x["task"], x["seed"])):
        what = {"same": "the run's program", "p": "the stop-point program of P = 0.30", "d4": "candidate %d (new scoring)" % x["returned"]}[x["source"]]
        mark = "†" if x["lost"] else ""
        cells = ("same program", "same program") if x["same_program"] else (f"{x['stop']:.2f}{mark}", f"{x['full']:.2f}{mark}")
        L.append(f"| {x['task']} | {x['seed']} | {x['stop_before_iteration']} ({x['iterations']}) | {100 * x['rollouts_saved']:.1f} % | {what} | "
                 f"{cells[0]} | {cells[1]} | {x['diff']:+.2f} |")
    n_new = {n: (len(lost(new["programs"][n])), len(new["programs"][n]["errors"])) for n in ("stop", "full")}
    L.append(f"\nNew scoring of HotpotQA seed 6: lost requests stop {n_new['stop'][0]}, full {n_new['full'][0]}; examples with any error stop {n_new['stop'][1]}, "
             f"full {n_new['full'][1]}. Candidate 20 scored {new['programs']['full']['score']:.2f} in the new job and "
             f"{old['programs']['full']['score']:.2f} in the scoring under --scores.")
    json.dump({"check_p030": got, "d4": res, "new_scoring": {"lost_and_errors": n_new, "full_new": new["programs"]["full"]["score"],
               "full_earlier": old["programs"]["full"]["score"], "stop_new": new["programs"]["stop"]["score"]}},
              open(args.json, "w", encoding="utf-8"), indent=1)
    open(args.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
