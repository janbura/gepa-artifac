"""
Validation learning curves of our GEPA runs (Table 1, Qwen3-8B, 3 seeds per task).

x = rollouts, counted the way GEPA counts them against its budget (max_metric_calls). The counter is
rebuilt from the plain-text run log (gepa_artifact/gepa/gepa.py, track_scores_on='val'):
  base program scored on the validation set                      + n_val
  every proposal scored on a minibatch ("New subsample score")    + 6  (3 parent + 3 child calls)
  every merged program scored on a minibatch                      + 5
  every accepted candidate scored on the validation set           + n_val
A candidate is placed at the counter after its own validation pass, so at the moment its score is known.
y = best validation score so far, which is the score of the program GEPA would return if it stopped there.
Drawn in the format of the paper's Figures 12 to 15 (line = best score so far, a dot at every accepted
candidate). No pickle is opened.

Budgets come from get_max_invocations in the artifact's scripts/experiment_configs.py.

usage (repo root):
  python -I analysis/learning_curves/plot_learning_curves.py --logs <dir that holds results/...> [--opt GEPA]
The run logs are in git only (sparse checkout), so extract them first, e.g.
  git archive HEAD <paths of the run_log.txt.gz files> | tar -x -C <dir>
writes analysis/learning_curves/learning_curves_<opt>.pdf, .png and .md
"""

import argparse
import ast
import gzip
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))

# (folder prefix, name, result group, rollout budget)
TASKS = [
    ("HotpotQABench_HotpotMultiHop", "HotpotQA", "table1_h100", 6871),
    ("IFBench_IFBenchCoT2StageProgram", "IFBench", "table1_h100", 3593),
    ("hoverBench_HoverMultiHop", "HoVer", "table1_h100", 7051),
    ("Papillon_PAPILLON", "PUPA", "pupa_gptoss", 2426),
    ("AIMEBench_CoT", "AIME-2025", "table1_h100", 1839),
    ("LiveBenchMathBench_CoT", "LiveBench-Math", "table1_h100", 1839),
]
SEEDS = [0, 1, 2]

# runs with lost requests during the search (report section 3.4)
LOST_IN_SEARCH = {("GEPA", "HoVer", 0), ("GEPA", "HoVer", 1), ("GEPA", "IFBench", 2),
                  ("GEPA-MERGE", "HotpotQA", 2), ("GEPA-MERGE", "HoVer", 0),
                  ("GEPA-MERGE", "HoVer", 1), ("GEPA-MERGE", "HoVer", 2)}

NUM = r"(-?\d+(?:\.\d+)?)"
RE_BASE = re.compile(r"^Iteration 0: Base program full valset score: " + NUM)
RE_SUB = re.compile(r"^Iteration \d+: New subsample score: ")
RE_MERGE = re.compile(r"^Iteration \d+: New program subsample score .*(for merged program is better|is worse than both parent programs)")
RE_FULL = re.compile(r"^Iteration \d+: Full valset score for new program: " + NUM)
RE_IND = re.compile(r"^Iteration \d+: Individual valset scores for new program: (\[.*\])\s*$")
RE_BEST = re.compile(r"^Iteration \d+: Best valset aggregate score so far: " + NUM)
RE_NOFEED = re.compile(r"^Iteration \d+: No feedback samples, skipping")
RE_EXC_PROPOSAL = re.compile(r"^Iteration \d+: Exception during instruction proposal")
RE_EXC = re.compile(r"^Iteration \d+: Exception during optimization")

# drawn in the format of the paper's rollout-vs-score figures (Figures 12 to 15, also Figure 1), copied from
# the authors' notebook scripts/generate_figures.ipynb: 11 x 7 inches per panel, their font sizes, the best
# score so far (cummax) as a line of width 3 with a dot (size 6) at every candidate, no grid. As in the paper
# the colour is the optimizer (GEPA blue, GEPA+Merge dark blue); our three seeds differ by line style.
OPT_COLOURS = {"GEPA": "#1976d2", "GEPA-MERGE": "#0d47a1"}
SEED_STYLES = ["-", "--", "-."]
XTICK_FONT = {"fontsize": 21, "fontweight": "bold"}
YTICK_FONT = {"fontsize": 21, "fontweight": "bold"}
TITLE_FONT = {"fontsize": 26, "fontweight": "bold"}
YLABEL_FONT = {"fontsize": 22, "fontweight": "bold"}
ANNOT_FONT = {"fontsize": 17.5, "fontweight": "bold"}
LEGEND_FONT = FontProperties(family="sans-serif", size=17, weight="bold")
plt.rcParams["pdf.fonttype"] = 42  # fonts embedded as TrueType: looks the same, text stays selectable


def read_run(path):
    events = []
    n_vals = set()
    n_ind = nofeed = exc = exc_prop = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("Iteration"):
                continue
            m = RE_BASE.match(line)
            if m:
                events.append(("base", float(m.group(1))))
                continue
            if RE_SUB.match(line):
                events.append(("sub", None))
                continue
            if RE_MERGE.match(line):
                events.append(("merge", None))
                continue
            m = RE_FULL.match(line)
            if m:
                events.append(("full", float(m.group(1))))
                continue
            m = RE_IND.match(line)
            if m:
                n_vals.add(len(ast.literal_eval(m.group(1))))
                n_ind += 1
                continue
            m = RE_BEST.match(line)
            if m:
                events.append(("logged_best", float(m.group(1))))
                continue
            if RE_NOFEED.match(line):
                nofeed += 1
            elif RE_EXC_PROPOSAL.match(line):
                exc_prop += 1
            elif RE_EXC.match(line):
                exc += 1
    if len(n_vals) != 1:
        raise ValueError(f"{path}: validation lists of different lengths {n_vals}")
    n_val = n_vals.pop()
    counter = 0
    points = []          # (rollouts when the score is known, validation score)
    n_sub = n_merge = 0
    n_logged_best = best_mismatch = 0     # GEPA prints its best validation score after every candidate
    for kind, score in events:
        if kind == "logged_best":
            n_logged_best += 1
            if abs(max(s for _, s in points) - score) > 1e-6:
                best_mismatch += 1
        elif kind == "base":
            counter += n_val
            points.append((counter, score))
        elif kind == "sub":
            counter += 6
            n_sub += 1
        elif kind == "merge":
            counter += 5
            n_merge += 1
        else:
            counter += n_val
            points.append((counter, score))
    n_base = sum(1 for k, _ in events if k == "base")
    n_full = sum(1 for k, _ in events if k == "full")
    return {"n_val": n_val, "points": points, "final": counter, "n_sub": n_sub, "n_merge": n_merge,
            "n_full": n_full, "n_ind": n_ind, "n_base": n_base, "nofeed": nofeed, "exc": exc,
            "exc_prop": exc_prop, "n_logged_best": n_logged_best, "best_mismatch": best_mismatch}


def best_so_far(points):
    """Steps of the best score so far: [(x, best)] at the base program and at every new best."""
    steps = [points[0]]
    for x, s in points[1:]:
        if s > steps[-1][1]:
            steps.append((x, s))
    return steps


def best_at(steps, x):
    b = steps[0][1]
    for xs, s in steps:
        if xs <= x:
            b = s
    return b


def summarise(run, budget):
    steps = best_so_far(run["points"])
    base = steps[0][1]
    final = steps[-1][1]
    gain = final - base
    x_best = steps[-1][0]
    x_90 = None
    if gain > 0:
        for x, s in steps:
            if s - base >= 0.9 * gain - 1e-9:
                x_90 = x
                break
    half = best_at(steps, 0.5 * budget)
    return {"base": base, "final": final, "gain": gain, "x_best": x_best, "x_90": x_90,
            "gain_after_half": final - half, "n_cand": len(run["points"]) - 1, "n_new_best": len(steps) - 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="folder that holds results/table1_h100 and results/pupa_gptoss")
    ap.add_argument("--opt", default="GEPA", choices=["GEPA", "GEPA-MERGE"])
    a = ap.parse_args()

    runs = {}
    for prefix, name, group, budget in TASKS:
        for seed in SEEDS:
            p = os.path.join(a.logs, "results", group, f"seed_{seed}", f"{prefix}_{a.opt}_qwen3-8b", "run_log.txt.gz")
            runs[(name, seed)] = read_run(p)

    # checks: one base line, one list per candidate, and the run stopped right after it passed its budget
    checks = []
    for prefix, name, group, budget in TASKS:
        for seed in SEEDS:
            r = runs[(name, seed)]
            problems = []
            if r["n_base"] != 1:
                problems.append(f"{r['n_base']} base lines")
            if r["n_ind"] != r["n_full"]:
                problems.append(f"{r['n_ind']} score lists for {r['n_full']} candidates")
            if not (budget <= r["final"] < budget + r["n_val"] + 6):
                problems.append(f"rebuilt counter {r['final']} does not end just after the budget {budget}")
            if r["exc"]:
                problems.append(f"{r['exc']} exception lines (their calls may be missing from the counter)")
            if r["n_logged_best"] != r["n_full"] or r["best_mismatch"]:
                problems.append(f"best-so-far differs from GEPA's own line {r['best_mismatch']} times "
                                f"({r['n_logged_best']} lines for {r['n_full']} candidates)")
            checks.append((name, seed, r, problems))

    # figure: one panel per task, each the size of one of the paper's rollout-vs-score figures
    colour = OPT_COLOURS[a.opt]
    fig, axes = plt.subplots(2, 3, figsize=(33, 14))
    for ax, (prefix, name, group, budget) in zip(axes.flat, TASKS):
        lost = []
        for seed in SEEDS:
            r = runs[(name, seed)]
            steps = best_so_far(r["points"])
            # as in the notebook: the cummax of the candidates' validation scores against the rollouts,
            # a dot at every candidate
            xs = [x for x, _ in r["points"]]
            ys = [best_at(steps, x) for x in xs]
            ax.plot(xs, ys, marker="o", color=colour, linewidth=3, markersize=6, linestyle=SEED_STYLES[seed])
            if (a.opt, name, seed) in LOST_IN_SEARCH:
                lost.append(f"s{seed}")
        ax.axvline(budget, color="k", linewidth=2, linestyle=":", alpha=0.6)
        ax.set_title(f"{name}, Qwen3 8B", fontdict=TITLE_FONT)
        ax.set_xlabel("Number of Rollouts", fontdict=XTICK_FONT)
        ax.set_ylabel("Validation Score", fontdict=YLABEL_FONT)
        ax.set_xlim(0, max(runs[(name, s)]["final"] for s in SEEDS) * 1.03)
        ax.tick_params(axis="x", labelsize=XTICK_FONT["fontsize"], width=1)
        ax.tick_params(axis="y", labelsize=YTICK_FONT["fontsize"], width=1)
        for tick in ax.get_xticklabels():
            tick.set_fontweight(XTICK_FONT["fontweight"])
        for tick in ax.get_yticklabels():
            tick.set_fontweight(YTICK_FONT["fontweight"])
        if lost:
            ax.text(0.97, 0.04, "† " + ", ".join(lost), transform=ax.transAxes, ha="right", va="bottom",
                    zorder=5, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), **ANNOT_FONT)
    label = "GEPA" if a.opt == "GEPA" else "GEPA+Merge"
    # the paper's legend: lines without markers, then a black dot for the validation points
    handles = [Line2D([], [], color=colour, linewidth=3, linestyle=SEED_STYLES[s]) for s in SEEDS]
    labels = [f"{label}, seed {s}" for s in SEEDS]
    handles.append(Line2D([], [], marker="o", color="w", markerfacecolor="k", markersize=9, linestyle="None"))
    labels.append("Validation Performance")
    handles.append(Line2D([], [], color="k", linewidth=2, linestyle=":", alpha=0.6))
    labels.append("Rollout Budget")
    fig.legend(handles, labels, title="Optimization Method", prop=LEGEND_FONT, title_fontproperties=LEGEND_FONT,
               framealpha=1.0, loc="upper center", ncol=5, handlelength=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = os.path.join(HERE, f"learning_curves_{a.opt.lower()}")
    fig.savefig(out + ".pdf", dpi=300)
    fig.savefig(out + ".png", dpi=80)
    plt.close(fig)

    # table
    lines = [f"# Validation learning curves of {label} (Table 1 runs, Qwen3-8B)", "",
             "Made by `plot_learning_curves.py`. Rollouts = GEPA's own counter, rebuilt from the run log; a "
             "candidate counts at the end of its own validation pass. Scores are validation scores (%), the "
             "set GEPA selects on, so the best-so-far curve never goes down; the test set is scored only "
             "for the final program.", "",
             "| task | seed | n_val | budget | base | final best | gain | candidates | new bests | "
             "90% of gain at | final best at | gain after 50% of budget | note |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    late_gain = late_best = no_gain = 0
    for prefix, name, group, budget in TASKS:
        for seed in SEEDS:
            r = runs[(name, seed)]
            m = summarise(r, budget)
            late_gain += m["gain_after_half"] > 1e-9
            late_best += m["gain"] > 0 and m["x_best"] >= 0.75 * budget
            no_gain += m["gain"] <= 0
            x90 =f"{m['x_90']:,} ({100 * m['x_90'] / budget:.0f}%)" if m["x_90"] is not None else "no gain"
            xb = f"{m['x_best']:,} ({100 * m['x_best'] / budget:.0f}%)"
            note = "† lost requests in search" if (a.opt, name, seed) in LOST_IN_SEARCH else ""
            lines.append(f"| {name} | {seed} | {r['n_val']} | {budget:,} | {m['base']:.2f} | {m['final']:.2f} | "
                         f"{m['gain']:+.2f} | {m['n_cand']} | {m['n_new_best']} | {x90} | {xb} | "
                         f"{m['gain_after_half']:+.2f} | {note} |")
    n_runs = len(TASKS) * len(SEEDS)
    lines += ["", f"Of the {n_runs} runs, {late_gain} still found a better program after half of the budget, "
              f"{late_best} found their final best only after 75% of the budget, and {no_gain} never beat the "
              f"starting program (GEPA then returns the starting program).",
              "", "## Checks", "",
              "| task | seed | proposals on minibatch | merges tested | skipped iterations (no feedback / "
              "failed proposal) | rebuilt counter at the end | problems |", "|---|---|---|---|---|---|---|"]
    for name, seed, r, problems in checks:
        lines.append(f"| {name} | {seed} | {r['n_sub']} | {r['n_merge']} | {r['nofeed']} / {r['exc_prop']} | "
                     f"{r['final']:,} | {'; '.join(problems) if problems else 'none'} |")
    lines += ["", "Skipped iterations (no feedback, or the proposal failed) scored the parent on 3 examples, but "
              "GEPA does not count those calls against its budget, so they are not on the x axis either."]
    with open(out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
