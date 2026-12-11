"""
Replay of four stopping rules without a chosen setting (plan section 2.17, addendum of 2026-12-11 16:32).
Exploratory, validation-level, no model is called.

Like the rules of rule_grid.py, each is checked at the start of an iteration, uses GEPA's counter t as the clock
and returns the first candidate with the best validation score among those accepted so far.
t_best = counter after the validation pass of the current best candidate, d = t - t_best, B = budget.

  D1  as long again     d >= t_best
  D2  longest wait      d > the longest earlier wait for a new best (first wait from the end of the base pass)
  D3  pace test         d >= ln(20) * (t_best - n_val) / k, k = new bests so far
  D4  more than left    d >= B - t

D1 to D3 never stop before the first new best over the base program.

usage (repo root): python3 -I analysis/stopping/dynamic_rules.py --replay analysis/outputs/stopping_replay.json \
           --md analysis/outputs/stopping_dynamic_rules.md --json analysis/outputs/stopping_dynamic_rules.json
"""

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.rule_grid import P_GRID, apply_rule, best_first, finish, parse, summarise  # noqa: E402

RULES = ["D1 as long again", "D2 longest wait", "D3 pace test", "D4 more than left"]
MAX_LOSS, MIN_SAVED = 1.0, 0.25


def apply_dynamic(run, rule):
    T, B = run["traj"], run["budget"]
    val = [c["val"] for c in T["cands"]]
    after = [c["after"] for c in T["cands"]]
    for k in range(1, T["iterations"] + 1):
        t, _, n, _ = T["starts"][k]
        if n == 0:
            continue
        best = best_first(val[:n])
        records = [i for i in range(1, n) if val[i] > max(val[:i])]
        assert (records[-1] if records else 0) == best
        d = t - after[best]
        if rule.startswith("D4"):
            stop = d >= B - t
        elif not records:
            stop = False
        elif rule.startswith("D1"):
            stop = d >= after[best]
        elif rule.startswith("D2"):
            times = [after[0]] + [after[i] for i in records]
            stop = d > max(b - a for a, b in zip(times, times[1:]))
        elif rule.startswith("D3"):
            stop = d >= math.log(20) * (after[best] - after[0]) / len(records)
        else:
            raise ValueError(rule)
        if stop:
            return dict(finish(run, k, t, best), stop_share=t / B)
    return dict(finish(run, None, T["total"], best_first(val)), stop_share=None)


def row(name, rs):
    s = summarise(rs)
    stops = [r["stop_share"] for r in rs if r.get("stop_share") is not None]
    first = f"{100 * min(stops):.0f} %" if stops else "-"
    return (f"| {name} | {100 * s['saved']:.1f} % | {s['loss']:.2f} | {s['max_loss']:.2f} | {s['same']} of {s['runs']} | "
            f"{s['no_saving']} | {first} |"), dict(s, earliest_stop=min(stops) if stops else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--specs", default="analysis/outputs/stopping_specs")
    ap.add_argument("--md", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    runs, problems = {}, []
    for group in ("calibration", "fresh", "table3"):
        for r in rep["runs"][group]:
            run = dict(r, group=group, traj=parse(r["run_dir"], r["n_val"]))
            runs[(group, r["task"], r["opt"], r["seed"])] = run
            T = run["traj"]
            if T["total"] != r["counter_end"] or len(T["cands"]) != r["n_candidates"] or T["proposals"] != r["proposals"]:
                problems.append(f"{r['run_dir']}: counter, candidates or proposals differ from replay_stop.py")
            for p in P_GRID:
                a, b = apply_rule(run, "R0 best", {"P": p}), r["by_p"][f"{p:.2f}"]
                if (a["stop_before_iteration"], a["counter"], a["returned"]) != (b["stop_before_iteration"], b["counter"], b["returned"]):
                    problems.append(f"{r['run_dir']}: R0 at P = {p} differs from replay_stop.py")
    sets = {"calibration": "18 calibration runs", "fresh": "8 fresh-seed runs", "table3": "24 Table 3 runs"}
    assert [sum(k[0] == g for k in runs) for g in sets] == [18, 8, 24]

    res = {rule: {k: apply_dynamic(run, rule) for k, run in runs.items()} for rule in RULES}
    for p in P_GRID:
        res[f"R0 P={p:.2f}"] = {}
        for k, run in runs.items():
            r = apply_rule(run, "R0 best", {"P": p})
            res[f"R0 P={p:.2f}"][k] = dict(r, stop_share=None if r["stop_before_iteration"] is None else r["counter"] / run["budget"])

    scored = {}
    short = {"hotpot": "HotpotQA", "hover": "HoVer", "aime": "AIME", "livebench": "LiveBench", "pupa": "PUPA"}
    for path in glob.glob(os.path.join(args.specs, "*.json")):
        s = json.load(open(path, encoding="utf-8"))
        scored.setdefault((short[s["task"]], s["seed"]), set()).update(
            {s["stop_candidate"], s["full_candidate"]} | ({s["unified_candidate"]} if "unified_candidate" in s else set()))

    out = {"problems": problems, "sets": {}, "runs": {}, "candidate": {}, "test_cover": {}}
    L = ["# Stopping rules without a chosen setting, replayed on the logs (plan 2.17, addendum of 2026-12-11 16:32)\n",
         f"Exploratory and validation-level. Checks against `replay_stop.py` that failed: {len(problems)}.\n"]
    L += [f"- CHECK {p}" for p in problems]
    order = RULES + [f"R0 P={p:.2f}" for p in P_GRID]
    for g, title in sets.items():
        ks = [k for k in runs if k[0] == g]
        L += [f"\n## {title}\n",
              "| Rule | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | earliest stop (share of budget) |",
              "|---|---|---|---|---|---|---|"]
        out["sets"][g] = {}
        for name in order:
            line, s = row(name + (" (the method)" if name == "R0 P=0.30" else ""), [res[name][k] for k in ks])
            L.append(line)
            out["sets"][g][name] = s
    L += ["\n## Candidate to replace P = 0.30 (18 calibration runs: loss at most 1.0 point and at least 25 % saved)\n"]
    for rule in RULES:
        s = out["sets"]["calibration"][rule]
        ok = s["loss"] <= MAX_LOSS and s["saved"] >= MIN_SAVED
        out["candidate"][rule] = ok
        L.append(f"- {rule}: {'yes' if ok else 'no'} ({100 * s['saved']:.1f} % saved, loss {s['loss']:.2f})")

    hh = sorted((k for k in runs if k[1] in ("HotpotQA", "HoVer") and k[2] == "GEPA" and k[0] in ("calibration", "fresh")),
                key=lambda k: (k[1], k[3]))
    assert len(hh) == 14
    L += ["\n## Test scores at hand for the 14 HotpotQA and HoVer runs\n"]
    for rule in RULES:
        need = [f"{k[1]} seed {k[3]} (program {res[rule][k]['returned']})" for k in hh
                if not (res[rule][k]["same_program"] or res[rule][k]["returned"] in scored.get((k[1], k[3]), set()))]
        out["test_cover"][rule] = {"covered": 14 - len(need), "to_score": need}
        L.append(f"- {rule}: {14 - len(need)} of 14 covered" + ("" if not need else "; to score: " + ", ".join(need)))

    L += ["\n## Per run (rollouts saved; validation loss where the program differs; - = never stops)\n",
          "| set | task | optimizer | seed | new bests | best found at | " + " | ".join(r.split()[0] for r in RULES) + " | R0 0.30 |",
          "|---|---|---|---|---|---|" + "---|" * (len(RULES) + 1)]
    for k in sorted(runs, key=lambda k: (list(sets).index(k[0]), k[1], k[2], k[3])):
        run = runs[k]
        val = [c["val"] for c in run["traj"]["cands"]]
        full = best_first(val)
        nrec = sum(1 for i in range(1, len(val)) if val[i] > max(val[:i]))
        cells = []
        for name in RULES + ["R0 P=0.30"]:
            r = res[name][k]
            cells.append("-" if r["stop_before_iteration"] is None else
                         f"{100 * r['rollouts_saved']:.0f} %" + ("" if r["same_program"] else f" ({r['val_loss']:.2f})"))
            out["runs"].setdefault("|".join(map(str, k)), {})[name] = r
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {nrec} | {100 * run['traj']['cands'][full]['after'] / run['budget']:.0f} % | "
                 + " | ".join(cells) + " |")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(args.md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
