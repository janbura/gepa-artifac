"""
Analysis of plan section 2.18 (MIPROv2's demos on GEPA's instructions). Run once.

Input: the score_programs outputs demos_<task>_s<seed>.json (six programs per task and seed,
scored fresh in one job with a shared cache). Per test example a program's score is the mean
over its three seeds, in points.

Primary: (G+D) - G on HotpotQA, on HoVer and pooled: mean, 95 % bootstrap interval over
examples, paired sign-flip test, Holm over the three tests. Gate: pooled >= +2.0 with an
interval above zero, or >= +3.0 on one task with Holm p < 0.05.

usage (repo root): python3 -I analysis/demos/analyse.py --scores results/demos_screen \
           --out analysis/outputs/demos_screen.md --json analysis/outputs/demos_screen.json
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.stats import boot, fresh_cache, holm_adjust, signflip  # noqa: E402

TASKS = {"hotpot": "HotpotQA", "hover": "HoVer"}
PROGS = ["B", "G", "M", "G+D", "B+D", "M-D"]
SEEDS = (0, 1, 2)
N = 300
TABLE1 = {"B": "Baseline", "G": "GEPA", "M": "MIPROv2-Heavy"}
FOLDER = {"hotpot": "HotpotQABench_HotpotMultiHop", "hover": "hoverBench_HoverMultiHop"}
CONTRASTS = [("(B+D) - B: the demos alone", "B+D", "B"), ("M - (M-D): the demos inside MIPROv2", "M", "M-D"),
             ("(M-D) - B: MIPROv2's instructions alone", "M-D", "B"), ("G - B: GEPA's instructions alone", "G", "B"),
             ("(G+D) - M: hybrid against MIPROv2", "G+D", "M")]


def table1(task, prog, seed, root="results/table1_h100"):
    path = os.path.join(root, f"seed_{seed}", f"{FOLDER[task]}_{TABLE1[prog]}_qwen3-8b", "evaluation_results", "evaluation_result.txt")
    with open(path) as f:
        return float(f.read().splitlines()[1].split(",")[0])


def describe(diffs):
    lo, hi = boot(diffs)
    return {"mean": statistics.mean(diffs), "lo": lo, "hi": hi, "p": signflip(diffs), "n": len(diffs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    per, fresh, errors, cont = {}, {}, {}, []
    for t in TASKS:
        for s in SEEDS:
            d = json.load(open(os.path.join(args.scores, f"demos_{t}_s{s}.json"), encoding="utf-8"))
            assert d["task"] == t and d["seed"] == s and d["mode"] == "server" and fresh_cache(d) and d["n_test"] == N, (t, s)
            assert list(d["programs"]) == PROGS, (t, s, list(d["programs"]))
            for p, rp in (d.get("continued") or {}).get("replay", {}).items():
                cont.append(f"{TASKS[t]} seed {s} {p}: {rp['same_examples']} of {rp['n']}")
            for p in PROGS:
                v = d["programs"][p]
                assert len(v["per_example"]) == N and v["demos_that_are_test_examples"] == 0, (t, s, p)
                per[(t, p, s)] = [100 * x for x in v["per_example"]]
                fresh[(t, p, s)] = v["score"]
                errors[(t, p, s)] = v["n_errors"]
    mean_ex = {(t, p): [statistics.mean(per[(t, p, s)][u] for s in SEEDS) for u in range(N)] for t in TASKS for p in PROGS}

    def diff(t, a, b):
        return [x - y for x, y in zip(mean_ex[(t, a)], mean_ex[(t, b)])]

    primary = {t: describe(diff(t, "G+D", "G")) for t in TASKS}
    primary["pooled"] = describe(diff("hotpot", "G+D", "G") + diff("hover", "G+D", "G"))
    keys = ["hotpot", "hover", "pooled"]
    for k, a in zip(keys, holm_adjust([primary[k]["p"] for k in keys])):
        primary[k]["holm"] = a
    gate = (primary["pooled"]["mean"] >= 2.0 and primary["pooled"]["lo"] > 0) or any(
        primary[t]["mean"] >= 3.0 and primary[t]["holm"] < 0.05 for t in TASKS)

    L = ["# MIPROv2's demos on GEPA's instructions (plan 2.18)\n",
         "All six programs of a seed were scored on the 300 test examples with one shared, initially empty cache (in one job, or in two where the last section says so). "
         "Per example: mean over seeds 0 to 2, in points. Intervals: 95 % bootstrap over examples (10,000 resamples); "
         "p: paired sign-flip test (10,000 flips).\n",
         "## Test scores (fresh; seeds 0 / 1 / 2, mean; Table 1 score of the same program in brackets)\n",
         "| Task | " + " | ".join(PROGS) + " |", "|---|" + "---|" * len(PROGS)]
    for t in TASKS:
        cells = []
        for p in PROGS:
            f = [fresh[(t, p, s)] for s in SEEDS]
            c = " / ".join(f"{x:.1f}" for x in f) + f", **{statistics.mean(f):.2f}**"
            if p in TABLE1:
                c += f" [{statistics.mean(table1(t, p, s) for s in SEEDS):.2f}]"
            cells.append(c)
        L.append(f"| {TASKS[t]} | " + " | ".join(cells) + " |")
    L += ["", "## Primary: (G+D) - G\n", "| | mean | 95 % interval | p | Holm p |", "|---|---|---|---|---|"]
    for k in keys:
        r = primary[k]
        L.append(f"| {TASKS.get(k, 'pooled (600 example-units)')} | {r['mean']:+.2f} | {r['lo']:+.2f} to {r['hi']:+.2f} | {r['p']:.4f} | {r['holm']:.4f} |")
    L += ["", f"Gate for a GEPA-then-demo-search run: **{'passed' if gate else 'not passed'}** "
              "(needs pooled >= +2.0 with an interval above zero, or >= +3.0 on one task with Holm p < 0.05).\n",
          "## Descriptive contrasts (no correction)\n", "| Contrast | HotpotQA | HoVer |", "|---|---|---|"]
    desc = {}
    for name, a, b in CONTRASTS:
        cells = []
        for t in TASKS:
            r = describe(diff(t, a, b))
            desc[f"{name} | {t}"] = r
            cells.append(f"{r['mean']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f})")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Test examples that raised (per seed 0 / 1 / 2)\n", "| Task | " + " | ".join(PROGS) + " |", "|---|" + "---|" * len(PROGS)]
    for t in TASKS:
        L.append(f"| {TASKS[t]} | " + " | ".join(" / ".join(str(errors[(t, p, s)]) for s in SEEDS) for p in PROGS) + " |")
    if cont:
        L += ["", "## Scorings that took two jobs on one cache (addendum of 2026-12-04 23:19)\n",
              "Programs finished in the first job keep that record. Scored again from the cache in the second job, "
              "the same examples came out the same in: " + "; ".join(cont) + "."]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump({"primary": primary, "gate_passed": gate, "descriptive": desc,
                   "fresh": {f"{t}|{p}|{s}": v for (t, p, s), v in fresh.items()}}, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
