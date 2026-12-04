"""
Replay of the stopping rule of plan section 2.17 on finished GEPA runs. No model is called.

The rule: at the start of an iteration the run stops if GEPA's counter total_num_evals has
grown by at least P * B since the validation pass of the last candidate that set a new strict
best of the full validation score (B = the run's budget; before any new best the clock starts
after the base program's pass). The stopped run returns the first candidate with the best
validation score among those accepted so far.

The counter is rebuilt from run_log.txt(.gz): n_val after the base program, +3 at each
"Proposed new instruction", +3 at each "New subsample score", +n_val at each accepted
candidate. Checks per run: the counter at the end is in [B, B + n_val + 6), and the candidates
agree with analysis/module_swap/rebuild_programs.py.

P is chosen leave-one-task-out on the calibration runs: for task T, the smallest grid value
whose mean validation loss over the runs of the other tasks is at most MAX_LOSS points.

usage (repo root): python -I analysis/stopping/replay_stop.py --out analysis/outputs/stopping_replay.json \
           --md analysis/outputs/stopping_replay.md [--extra RUN_DIR ...]
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.module_swap.rebuild_programs import read_log, rebuild  # noqa: E402

GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
MAX_LOSS = 1.0
MINIBATCH = 3
TASKS = {  # run folder prefix -> (task, budget B)
    "HotpotQABench_HotpotMultiHop": ("HotpotQA", 6871),
    "hoverBench_HoverMultiHop": ("HoVer", 7051),
    "IFBench_IFBenchCoT2StageProgram": ("IFBench", 3593),
    "AIMEBench_CoT": ("AIME", 1839),
    "LiveBenchMathBench_CoT": ("LiveBench", 1839),
    "Papillon_PAPILLON": ("PUPA", 2426),
}


def describe(run_dir):
    name = os.path.basename(os.path.normpath(run_dir))
    seed = int(re.search(r"seed_(\d+)", os.path.abspath(run_dir)).group(1))
    for prefix, (task, budget) in TASKS.items():
        if name.startswith(prefix + "_"):
            opt = name[len(prefix) + 1:].rsplit("_", 1)[0]
            return task, budget, opt, seed
    raise ValueError(f"unknown run folder {name}")


def trajectory(run_dir, n_val):
    """Per iteration k >= 1: the state at its start (counter, proposals so far, candidates accepted so far)."""
    events = read_log(run_dir)
    counter, proposals = 0, 0
    val_scores = []            # per candidate, base first
    starts = {}                # iteration -> (counter, proposals, number of candidates) at its start
    last_iter = 0
    for it, kind, rest in events:
        if it > last_iter:
            for k in range(last_iter + 1, it + 1):
                starts[k] = (counter, proposals, len(val_scores))
            last_iter = it
        if kind == "proposal":
            counter += MINIBATCH
            proposals += 1
            continue
        m = re.match(r"Base program full valset score: (-?\d+(?:\.\d+)?)", rest)
        if m:
            val_scores.append(float(m.group(1)))
            counter += n_val
            continue
        if rest.startswith("New subsample score:"):
            counter += MINIBATCH
            continue
        m = re.match(r"Full valset score for new program: (-?\d+(?:\.\d+)?)", rest)
        if m:
            pending = float(m.group(1))
            continue
        if re.match(r"New program candidate index: (\d+)", rest):
            val_scores.append(pending)
            counter += n_val
    return starts, val_scores, counter, proposals, last_iter


def best_first(scores):
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def stop_point(starts, val_scores_at, counters_after, budget, p, last_iter):
    """First iteration k whose start state meets the rule. counters_after[c] = counter right after
    candidate c's validation pass; val_scores_at(n) = scores of the first n candidates."""
    for k in range(1, last_iter + 1):
        counter, proposals, n_cand = starts[k]
        scores = val_scores_at(n_cand)
        best = best_first(scores)
        # the last candidate that set a new strict best is the first one holding the best score
        if counter - counters_after[best] >= p * budget:
            return {"stop_before_iteration": k, "counter": counter, "proposals": proposals,
                    "n_candidates": n_cand, "returned": best, "val_score": scores[best]}
    return None


def replay(run_dir, n_val):
    task, budget, opt, seed = describe(run_dir)
    starts, val_scores, total, proposals, last_iter = trajectory(run_dir, n_val)
    problems = []
    if not (budget <= total < budget + n_val + 2 * MINIBATCH):
        problems.append(f"counter at the end {total} not in [{budget}, {budget + n_val + 2 * MINIBATCH})")
    ref = rebuild(run_dir)
    if ref["problems"]:
        problems.append("rebuild_programs: " + "; ".join(ref["problems"][:3]))
    if ref["n_candidates"] != len(val_scores):
        problems.append(f"{len(val_scores)} candidates here, {ref['n_candidates']} in rebuild_programs")
    full_best = best_first(val_scores)
    if ref["returned_candidate"] != full_best:
        problems.append(f"returned candidate {full_best} here, {ref['returned_candidate']} in rebuild_programs")

    # counter right after each candidate's validation pass
    counters_after, c, seen = [], 0, 0
    counters_after.append(n_val)
    order = sorted(starts)
    for k in order:
        _, _, n_cand = starts[k]
        while seen + 1 < n_cand:      # candidates accepted during iteration k-1
            seen += 1
            counters_after.append(starts[k][0])
    while len(counters_after) < len(val_scores):   # accepted in the last iteration
        counters_after.append(total)

    out = {"run_dir": run_dir, "task": task, "opt": opt, "seed": seed, "budget": budget, "n_val": n_val,
           "counter_end": total, "proposals": proposals, "iterations": last_iter,
           "n_candidates": len(val_scores), "returned": full_best, "val_score": val_scores[full_best],
           "new_bests": sum(1 for i, s in enumerate(val_scores) if i and s > max(val_scores[:i])),
           "returned_found_at": counters_after[full_best] / total, "problems": problems, "by_p": {}}
    for p in GRID:
        s = stop_point(starts, lambda n: val_scores[:n], counters_after, budget, p, last_iter)
        if s is None:
            s = {"stop_before_iteration": None, "counter": total, "proposals": proposals,
                 "n_candidates": len(val_scores), "returned": full_best, "val_score": val_scores[full_best]}
        s["val_loss"] = round(val_scores[full_best] - s["val_score"], 4)
        s["same_program"] = s["returned"] == full_best
        s["rollouts_saved"] = round(1 - s["counter"] / total, 4)
        s["reflections_saved"] = round(1 - s["proposals"] / proposals, 4) if proposals else 0.0
        out["by_p"][f"{p:.2f}"] = s
    return out


def choose_p(runs):
    """Smallest grid value with mean validation loss <= MAX_LOSS; None if no value meets it."""
    table = {}
    for p in GRID:
        key = f"{p:.2f}"
        table[key] = sum(r["by_p"][key]["val_loss"] for r in runs) / len(runs)
    ok = [p for p in GRID if table[f"{p:.2f}"] <= MAX_LOSS]
    return (ok[0] if ok else None), table


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--parsed", default="analysis/outputs/replay_parsed.json.gz", help="n_val per run (plan 2.15)")
    ap.add_argument("--extra", nargs="*", default=[], help="more run folders (fresh seeds); not used for choosing P")
    ap.add_argument("--extra-n-val", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    args = ap.parse_args()

    import gzip
    parsed = json.load(gzip.open(args.parsed, "rt", encoding="utf-8"))["runs"]
    n_val_by_name = {}
    for r in parsed:
        parts = r["run"].split("/")
        n_val_by_name[("/".join(parts[1:]))] = r["n_val"]

    def n_val(run_dir):
        key = "/".join(os.path.normpath(run_dir).split(os.sep)[-3:])
        return n_val_by_name[key]

    groups = {
        "calibration": sorted(glob.glob(os.path.join(args.results, "table1_h100", "seed_*", "*_GEPA_qwen3-8b")))
                       + sorted(glob.glob(os.path.join(args.results, "pupa_gptoss", "seed_*", "*_GEPA_qwen3-8b"))),
        "table3": sorted(glob.glob(os.path.join(args.results, "table3", "seed_*", "*_Abl-*_qwen3-8b"))),
    }
    runs = {g: [replay(d, n_val(d)) for d in dirs] for g, dirs in groups.items()}
    runs["fresh"] = [replay(d, args.extra_n_val) for d in args.extra]

    cal = runs["calibration"]
    tasks = sorted({r["task"] for r in cal})
    loto = {}
    for t in tasks:
        others = [r for r in cal if r["task"] != t]
        p, table = choose_p(others)
        loto[t] = {"p": p if p is not None else GRID[-1], "met": p is not None, "n_calibration_runs": len(others),
                   "mean_val_loss_by_p": {k: round(v, 3) for k, v in table.items()}}
    p_seed0, table_seed0 = choose_p([r for r in cal if r["seed"] == 0])
    p_all, table_all = choose_p(cal)
    choice = {"leave_one_task_out": loto,
              "seed0": {"p": p_seed0 if p_seed0 is not None else GRID[-1], "met": p_seed0 is not None,
                        "mean_val_loss_by_p": {k: round(v, 3) for k, v in table_seed0.items()}},
              "all_calibration": {"p": p_all if p_all is not None else GRID[-1], "met": p_all is not None,
                                  "mean_val_loss_by_p": {k: round(v, 3) for k, v in table_all.items()}}}

    def applied(r, p):
        s = dict(r["by_p"][f"{p:.2f}"])
        s.update({"p": p})
        return s

    for r in cal:
        r["held_out"] = applied(r, loto[r["task"]]["p"])
        r["seed0_rule"] = applied(r, choice["seed0"]["p"]) if r["seed"] != 0 else None
    for r in runs["table3"]:
        r["all_rule"] = applied(r, choice["all_calibration"]["p"])
    for r in runs["fresh"]:
        r["held_out"] = applied(r, loto[r["task"]]["p"])

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"grid": GRID, "max_loss": MAX_LOSS, "choice": choice, "runs": runs}, f, indent=1)

    L = ["# Stopping rule of plan 2.17: replay on the run logs\n"]
    bad = [r for g in runs.values() for r in g if r["problems"]]
    L.append(f"Runs: {len(cal)} calibration (plain GEPA), {len(runs['table3'])} Table 3, {len(runs['fresh'])} fresh seeds. "
             f"Runs with a failed check: {len(bad)}.\n")
    for r in bad:
        L.append(f"- CHECK {r['run_dir']}: {'; '.join(r['problems'])}")
    L.append("\n## P chosen leave-one-task-out (smallest P with mean validation loss <= 1.0 on the other tasks)\n")
    L.append("| held-out task | P | criterion met | " + " | ".join(f"loss at {p:.2f}" for p in GRID) + " |")
    L.append("|---|---|---|" + "---|" * len(GRID))
    for t in tasks:
        c = loto[t]
        L.append(f"| {t} | {c['p']:.2f} | {'yes' if c['met'] else 'no'} | " + " | ".join(f"{c['mean_val_loss_by_p'][f'{p:.2f}']:.2f}" for p in GRID) + " |")
    L.append(f"\nSeed-0 runs only: P = {choice['seed0']['p']:.2f}. All 18 calibration runs: P = {choice['all_calibration']['p']:.2f}.\n")

    def rows(rs, key, title):
        L.append(f"\n## {title}\n")
        L.append("| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | "
                 "program at stop | same program | val loss | rollouts saved | reflections saved |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            s = r.get(key)
            if not s:
                continue
            L.append(f"| {r['task']} | {r['opt']} | {r['seed']} | {s['p']:.2f} | {r['n_candidates']} | {r['new_bests']} | "
                     f"{r['returned_found_at']:.2f} | {s['stop_before_iteration'] or 'never'} of {r['iterations']} | "
                     f"{s['returned']} (full run: {r['returned']}) | {'yes' if s['same_program'] else 'no'} | {s['val_loss']:.2f} | "
                     f"{100 * s['rollouts_saved']:.0f} % | {100 * s['reflections_saved']:.0f} % |")
        got = [r[key] for r in rs if r.get(key)]
        if got:
            L.append(f"\nMean over {len(got)} runs: rollouts saved {100 * mean(s['rollouts_saved'] for s in got):.1f} %, "
                     f"reflections saved {100 * mean(s['reflections_saved'] for s in got):.1f} %, "
                     f"validation loss {mean(s['val_loss'] for s in got):.2f}, same program in {sum(s['same_program'] for s in got)} of {len(got)}.")

    rows(cal, "held_out", "Held-out application (each task with the P chosen on the other tasks)")
    rows([r for r in cal if r["task"] in ("HotpotQA", "HoVer")], "held_out", "HotpotQA and HoVer only (the runs whose stop-point programs are scored on test)")
    rows(cal, "seed0_rule", "Seed 0 chooses P, applied to seeds 1 and 2 (descriptive)")
    rows(runs["table3"], "all_rule", "Table 3 runs with the P of all calibration runs (descriptive)")
    rows(runs["fresh"], "held_out", "Fresh seeds")
    with open(args.md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
