"""
Plan section 2.17, "E1/E2 at a reduced budget (gate, logs only)".

Applies the frozen stop rule (P chosen on all 18 calibration runs) to the 12 E1/E2 runs of
feat/e2-staged-gate, on their own counter and their own search score (the seed's 100 search
examples), adds the 1,000 calls of the final race, and compares with stopped GEPA after
multiplying by the measured GPU-time factor per rollout (report section 12.4 there).

The E1/E2 counter is read from gepa_state.bin (counter at each candidate's discovery). The stop
is placed at "counter after the last new best + P x B", which is at most one iteration early
(an iteration is at most 106 calls), so the result is slightly in favour of E1/E2.

usage (repo root): python3 -I analysis/stopping/e1e2_gate.py --e1e2 ../gepa-artifac-e2/results/extensions_e1_e2 \
           --out analysis/outputs/stopping_e1e2_gate.md
"""

import argparse
import json
import os
import pickle
import statistics

FOLDER = {"HotpotQA": "HotpotQABench_HotpotMultiHop", "HoVer": "hoverBench_HoverMultiHop"}
BUDGET = {"HotpotQA": 6871, "HoVer": 7051}
FACTOR = {"HotpotQA": 1.82, "HoVer": 1.58}
ARMS = {"E1": "GEPA-SubVal100", "E2": "GEPA-SubVal100-Gate"}
N_SEARCH, RACE, MIN_SAVING = 100, 1000, 0.20


class PlainUnpickler(pickle.Unpickler):
    ALLOWED = {("builtins", "set"), ("builtins", "frozenset"), ("builtins", "list"), ("builtins", "dict"),
               ("builtins", "tuple"), ("random", "Random"), ("builtins", "object"), ("copyreg", "_reconstructor")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"gepa_state.bin wants {module}.{name}")


def stop_e(run, p, budget):
    with open(os.path.join(run, "gepa_state.bin"), "rb") as f:
        st = PlainUnpickler(f).load()
    scores = [sum(0.0 if x is None else float(x) for x in v) / len(v) for v in st["prog_candidate_val_subscores"]]
    calls = st["num_metric_calls_by_discovery"]
    search_end = budget - RACE
    best, c_best, best_idx = scores[0], N_SEARCH, 0
    for i in range(1, len(scores)):
        if calls[i] - 6 - c_best >= p * budget:          # the stop came before this candidate's iteration
            return c_best + p * budget, best_idx, max(scores), best
        if scores[i] > best:
            best, c_best, best_idx = scores[i], calls[i] + N_SEARCH, i
    if search_end - c_best >= p * budget:
        return c_best + p * budget, best_idx, max(scores), best
    return float(search_end), best_idx, max(scores), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1e2", required=True)
    ap.add_argument("--replay", default="analysis/outputs/stopping_replay.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = json.load(open(args.replay, encoding="utf-8"))
    p = rep["choice"]["all_calibration"]
    if isinstance(p, dict):
        p = p["p"]
    assert p is not None, list(rep["choice"])
    key = f"{p:.2f}"
    gepa = {(r["task"], r["seed"]): r["by_p"][key]["counter"] for r in rep["runs"]["calibration"]
            if r["opt"] == "GEPA" and r["task"] in FOLDER}
    lines = [f"# E1/E2 at a reduced budget: gate of plan 2.17 (logs only)\n",
             f"Frozen rule: P = {p} of the budget (chosen on all 18 calibration runs). E1/E2 rollouts at the stop = search calls "
             f"at the stop + {RACE} for the final race. Cost = rollouts x GPU-time factor per rollout "
             f"(HotpotQA {FACTOR['HotpotQA']}, HoVer {FACTOR['HoVer']}).\n",
             "| Task | Method | rollouts at the stop, seeds 0 / 1 / 2 | mean | x factor | stopped GEPA, seeds 0 / 1 / 2 | mean | cost against stopped GEPA | search score lost at the stop (points, mean) |",
             "|---|---|---|---|---|---|---|---|---|"]
    ok = {a: True for a in ARMS}
    for t in FOLDER:
        g = [gepa[(t, s)] for s in (0, 1, 2)]
        for a, folder in ARMS.items():
            rolls, lost = [], []
            for s in (0, 1, 2):
                c, _, full_best, stop_best = stop_e(os.path.join(args.e1e2, f"seed_{s}", f"{FOLDER[t]}_{folder}_qwen3-8b"), p, BUDGET[t])
                rolls.append(c + RACE)
                lost.append(100 * (full_best - stop_best))
            cost = statistics.mean(rolls) * FACTOR[t]
            ratio = cost / statistics.mean(g)
            ok[a] = ok[a] and ratio <= 1 - MIN_SAVING
            lines.append(f"| {t} | {a} | {' / '.join(f'{x:.0f}' for x in rolls)} | {statistics.mean(rolls):.0f} | {cost:.0f} | "
                         f"{' / '.join(str(x) for x in g)} | {statistics.mean(g):.0f} | {ratio:.2f} | {statistics.mean(lost):.2f} |")
    lines.append("")
    for a in ARMS:
        lines.append(f"- {a}: {'passes' if ok[a] else 'fails'} the gate (needs a cost of at most {1 - MIN_SAVING:.2f} of stopped GEPA on both tasks).")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
