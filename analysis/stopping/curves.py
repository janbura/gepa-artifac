"""
Score against rollouts, in the manner of the paper's Figure 1, for our HotpotQA and HoVer runs
(Qwen3-8B, seeds 0 to 2): GEPA, MIPROv2 and the two extensions E1 and E2, with the stop points
of plan section 2.17 and the test scores.

Top row: best full-validation score so far (300 examples), GEPA and MIPROv2, the score each
optimizer selects on. Bottom row: best score so far on the seed's 100 search examples, GEPA, E1
and E2. E1 and E2 select on these 100 examples and GEPA does not, so the bottom row favours
the extensions; the test score at the right edge is the fair comparison.

x = metric calls spent when the score became known (the candidate's own validation pass included).

Sources: gepa_state.bin of the GEPA-family runs (per-example validation scores and the metric
calls at each candidate's discovery; read with an unpickler that only builds plain containers),
run_log_stderr.txt of MIPROv2 (accounting of analysis/budget_curves.py), evaluation_result.txt,
analysis/outputs/stopping_replay.json.

usage (repo root): python analysis/stopping/curves.py --e1e2 ../gepa-artifac-e2/results/extensions_e1_e2 \
           [--fresh RUN_DIR ...] --out analysis/outputs/fig_rollout_curves.png
"""

import argparse
import csv
import gzip
import json
import os
import pickle
import random
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FOLDER = {"HotpotQA": "HotpotQABench_HotpotMultiHop", "HoVer": "hoverBench_HoverMultiHop"}
BUDGET = {"HotpotQA": 6871, "HoVer": 7051}
SEEDS = (0, 1, 2)
N_VAL, N_SEARCH, MIPRO_MINIBATCH = 300, 100, 35
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"   # validated: dataviz validate_palette.js, light
INK, INK2, GRID = "#191919", "#666666", "#e4e3df"
COLOR = {"GEPA": BLUE, "MIPROv2": ORANGE, "E1": AQUA, "E2": VIOLET}
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


class PlainUnpickler(pickle.Unpickler):
    ALLOWED = {("builtins", "set"), ("builtins", "frozenset"), ("builtins", "list"), ("builtins", "dict"),
               ("builtins", "tuple"), ("random", "Random"), ("builtins", "object"), ("copyreg", "_reconstructor")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"gepa_state.bin wants {module}.{name}, which this script does not load")


def open_text(path):
    if os.path.exists(path):
        return open(path, encoding="utf-8", errors="replace")
    return gzip.open(path + ".gz", "rt", encoding="utf-8", errors="replace")


def f0(x):
    return 0.0 if x is None else float(x)


def reported(run):
    with open(os.path.join(run, "evaluation_results", "evaluation_result.txt")) as f:
        return float(f.read().splitlines()[1].split(",")[0])


def search_ids(seed):
    ids = list(range(N_VAL))
    random.Random(f"search_val_subset:{seed}").shuffle(ids)
    return sorted(ids[:N_SEARCH])


def gepa_points(run, ids=None, own_pass=N_VAL):
    """(calls when the score became known, score) per candidate; ids = examples to score on (None: all)."""
    with open(os.path.join(run, "gepa_state.bin"), "rb") as f:
        st = PlainUnpickler(f).load()
    V, calls = st["prog_candidate_val_subscores"], st["num_metric_calls_by_discovery"]
    assert len(V) == len(calls), run
    pts = []
    for v, c in zip(V, calls):
        s = [f0(v[i]) for i in ids] if ids is not None else [f0(x) for x in v]
        pts.append((c + (own_pass if c > 0 else len(v)), 100 * sum(s) / len(s)))
    return sorted(pts), st["total_num_evals"]


def mipro_points(run):
    """Full validation evaluations of MIPROv2, accounting as in analysis/budget_curves.py (mipro_curve)."""
    valset_size, scores, search_calls, n_minibatch = None, [], [], 0
    with open_text(os.path.join(run, "run_log_stderr.txt")) as f:
        for line in f:
            line = line.strip()
            if valset_size is None and "valset size: " in line:
                valset_size = int(line.split("valset size: ")[1])
            elif "Default program score: " in line:
                scores.append(float(line.split("Default program score: ")[1]))
            elif "on minibatch of size " in line and "Score: " in line:
                n_minibatch += 1
            elif "Full eval scores so far: " in line or "Scores so far: " in line:
                seen = json.loads(line.split("so far: ")[1])
                if len(seen) > len(scores):
                    scores.append(float(seen[-1]))
                    search_calls.append(n_minibatch * MIPRO_MINIBATCH + (len(scores) - 1) * valset_size)
    assert valset_size is not None and len(scores) == len(search_calls) + 1, run
    with open_text(os.path.join(run, "metric_logs", "test.jsonl")) as f:
        first_test = json.loads(f.readline())
    search = n_minibatch * MIPRO_MINIBATCH + len(scores) * valset_size
    bootstrap = first_test["train_counter"] + max(0, first_test["val_counter"] - search)
    pts = [(valset_size, scores[0])] + [(bootstrap + c + valset_size, s) for c, s in zip(search_calls, scores[1:])]
    return sorted(pts), bootstrap + search


def best_so_far(pts, grid):
    out = np.full(len(grid), np.nan)
    best, j = -np.inf, 0
    for i, x in enumerate(grid):
        while j < len(pts) and pts[j][0] <= x:
            best = max(best, pts[j][1])
            j += 1
        if best > -np.inf:
            out[i] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/table1_h100")
    ap.add_argument("--e1e2", required=True)
    ap.add_argument("--replay", default="analysis/outputs/stopping_replay.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    replay = json.load(open(args.replay, encoding="utf-8"))
    p_all = replay["choice"]["all_calibration"]["p"]   # the one setting for all tasks (plan 2.17, addendum)
    stops = {(r["task"], r["seed"]): r["by_p"][f"{p_all:.2f}"] for r in replay["runs"]["calibration"] if r["opt"] == "GEPA"}

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0), constrained_layout=True)
    rows_csv = []
    for col, task in enumerate(("HotpotQA", "HoVer")):
        grid = np.arange(0, BUDGET[task] + N_VAL + 26, 25)
        arms = {
            "GEPA": lambda s: os.path.join(args.results, f"seed_{s}", f"{FOLDER[task]}_GEPA_qwen3-8b"),
            "MIPROv2": lambda s: os.path.join(args.results, f"seed_{s}", f"{FOLDER[task]}_MIPROv2-Heavy_qwen3-8b"),
            "E1": lambda s: os.path.join(args.e1e2, f"seed_{s}", f"{FOLDER[task]}_GEPA-SubVal100_qwen3-8b"),
            "E2": lambda s: os.path.join(args.e1e2, f"seed_{s}", f"{FOLDER[task]}_GEPA-SubVal100-Gate_qwen3-8b"),
        }
        test = {a: float(np.mean([reported(arms[a](s)) for s in SEEDS])) for a in arms}

        for row, (title, names) in enumerate([("best validation score so far (300 examples)", ["MIPROv2", "GEPA"]),
                                              ("best score so far on the seed's 100 search examples", ["E1", "E2", "GEPA"])]):
            ax = axes[row][col]
            ends = {}
            for a in names:
                curves, totals = [], []
                for s in SEEDS:
                    if a == "MIPROv2":
                        pts, total = mipro_points(arms[a](s))
                    elif a == "GEPA":
                        pts, total = gepa_points(arms[a](s), ids=search_ids(s) if row == 1 else None)
                    else:
                        pts, total = gepa_points(arms[a](s), own_pass=N_SEARCH)
                    y = best_so_far(pts, grid)
                    curves.append(y)
                    totals.append(total)
                    ax.plot(grid, y, color=COLOR[a], lw=0.7, alpha=0.35, drawstyle="steps-post", zorder=2)
                    for x, v in zip(grid, y):
                        if not np.isnan(v):
                            rows_csv.append((task, "val300" if row == 0 else "search100", a, s, int(x), round(float(v), 3)))
                    if a == "GEPA" and row == 0:
                        st = stops[(task, s)]
                        if st["stop_before_iteration"] is not None:
                            ax.plot([st["counter"]], [st["val_score"]], marker="v", ms=7, color=COLOR[a], mec="white", mew=1.2, zorder=5)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mean = np.nanmean(np.vstack(curves), axis=0)
                ax.plot(grid, mean, color=COLOR[a], lw=2, drawstyle="steps-post", zorder=3)
                ends[a] = (float(np.mean(totals)), float(mean[~np.isnan(mean)][-1]))
            # test scores in a strip right of the budget line, methods in a fixed order
            xr = BUDGET[task] + 800
            for k, a in enumerate(names):
                ax.plot([xr + 330 * k], [test[a]], marker="*", ms=11, color=COLOR[a], mec="white", mew=0.8, zorder=6)
                ax.annotate(f"{test[a]:.1f}", xy=(xr + 330 * k, test[a]), xytext=(0, 7), textcoords="offset points",
                            rotation=90, fontsize=6.5, color=INK, ha="center", va="bottom")
            ax.axvline(BUDGET[task], color=GRID, lw=1, zorder=1)
            ax.set_xlim(0, xr + 330 * len(names))
            ticks = list(range(0, BUDGET[task] + 1, 1000))
            ax.set_xticks(ticks + [BUDGET[task], xr + 165 * (len(names) - 1)],
                          [f"{t}" for t in ticks] + ["", "test"])
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"{task}: {title}", fontsize=8.5, loc="left", color=INK)
            ax.set_xlabel("metric calls (rollouts); the vertical line is the budget")
            ax.set_ylabel("score (%)")
            top = max(names, key=lambda a: ends[a][1])
            for a in names:
                up = a == top
                ax.annotate(a, xy=ends[a], xytext=(-2, 4 if up else -4), textcoords="offset points", fontsize=7,
                            color=INK, ha="right", va="bottom" if up else "top")

    handles = [Line2D([], [], color=COLOR[a], lw=2, label=l) for a, l in
               [("GEPA", "GEPA"), ("MIPROv2", "MIPROv2"), ("E1", "E1 (search on 100 val examples)"), ("E2", "E2 (E1 + 50-example gate)")]]
    handles += [Line2D([], [], color=INK2, lw=0.7, alpha=0.6, label="one seed"),
                Line2D([], [], color=BLUE, marker="v", ms=7, mec="white", lw=0, label=f"GEPA would stop here (no new best for {p_all:.0%} of budget)"),
                Line2D([], [], color=INK2, marker="*", ms=10, mec="white", lw=0, label="test score, mean of 3 seeds")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.savefig(args.out, dpi=200)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "score", "method", "seed", "metric_calls", "best_so_far"])
        w.writerows(rows_csv)
    print("written", args.out)


if __name__ == "__main__":
    main()
