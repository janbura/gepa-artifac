"""
Plots for the one-page summary of our extensions (extensions_summary.html / .pdf).
All numbers are read from analysis/outputs/: module_swap_results.json (figures 1 and 2),
token_accounting.json, answer_format.json, control_answer.json and gain_and_cost.json (figure 3, plan 2.17).

Drawn in the style of the original paper's figures, like the report figures (make_report_figures.py): the
paper's colours, bold DejaVu Sans text, black bar edges, hatching for the second measure. Each plot keeps its
old size, so the summary still fits on one page. Which figure of the paper (arXiv 2507.19457v2) each follows:
  fig_module_swap          Figure 16: pairs of solid and hatched bars of one colour, with interval marks
  fig_retrieval_vs_answer  Figure 10: one bar per program, the value on top
  fig_tokens_format        left: Figure 18, grouped bars per benchmark with the value on top;
                           right: Figure 16, solid bar = one score, hatched bar = the other, the gap marked

usage (repo root): python -I analysis/extension_summary/make_plots.py
(matplotlib's default font DejaVu Sans, like the original figures; we ran it in WSL)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load(name):
    return json.load(open(os.path.join(ROOT, "analysis", "outputs", name), encoding="utf-8"))


res = load("module_swap_results.json")

# colours of the original paper (color_map in the authors' notebook), used as in make_report_figures.py
GREY = "#888888"        # Baseline
GREEN = "#44b36d"       # MIPROv2
ORANGE = "#f5a142"      # GRPO in the paper; we have no GRPO, so it marks our own control instruction
BLUE = "#1976d2"        # GEPA
MID_BLUE = "#64b5f6"    # a GEPA variant in the paper
LIGHT_BLUE = "#bbdefb"  # a GEPA ablation in the paper
LEGEND_GREY = "#bbbbbb"  # the paper's legend patches for solid / hatched
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 7.6,
                     "axes.labelsize": 6.4, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
                     "legend.fontsize": 6.3, "legend.framealpha": 1.0, "axes.linewidth": 0.8,
                     "hatch.linewidth": 0.6})
BAR = dict(edgecolor="k", linewidth=0.6, zorder=3)


def grid_y(ax):
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def legend_patch(label, hatch=""):
    return Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, hatch=hatch, label=label)


# pipeline order, plain names
NAMES = {"summarize1": "1st\nsummary", "create_query_hop2": "2nd search\nquery", "summarize2": "2nd\nsummary",
         "final_answer": "answer", "create_query_hop3": "3rd search\nquery"}
STEPS = {"hotpot": ["summarize1", "create_query_hop2", "summarize2", "final_answer"],
         "hover": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"]}

# figure 1: effect of each step, both ways (the paper's Figure 16, like report figure 3)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.72), sharey=True)
for ax, task, title in zip(axes, ["hotpot", "hover"], ["HotpotQA", "HoVer"]):
    t = res[task]
    mods = STEPS[task]
    x = np.arange(len(mods))
    w = 0.36
    for k, (key, ci, hatch) in enumerate([("effect_plus", "ci_plus", ""), ("effect_minus", "ci_minus", "//")]):
        vals = [t["modules"][m][key] for m in mods]
        lo = [v - t["modules"][m][ci][0] for v, m in zip(vals, mods)]
        hi = [t["modules"][m][ci][1] - v for v, m in zip(vals, mods)]
        pos = x - w / 2 if k == 0 else x + w / 2
        ax.bar(pos, vals, w, color=BLUE, hatch=hatch, alpha=1.0 if k == 0 else 0.9, **BAR)
        interval = ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor="k", alpha=0.7, elinewidth=0.8,
                               capsize=1.6, zorder=4)
        # the value sits at the bar top, outside the pair (left of the solid bar, right of the hatched one)
        for p, v in zip(pos, vals):
            if abs(v) >= 2:
                ax.text(p - 0.05 if k == 0 else p + 0.05, v + 0.3, f"{v:+.1f}", ha="right" if k == 0 else "left",
                        va="bottom", fontsize=5.7, zorder=5)
    ax.axhline(t["gain"], color="k", lw=0.9, ls="--", zorder=2)
    ax.text(-0.45, t["gain"] + 0.6, f"GEPA's whole gain +{t['gain']:.1f}", ha="left", va="bottom", fontsize=5.7)
    ax.axhline(0, color="k", lw=0.8, zorder=2)
    ax.set_xticks(x, [NAMES[m] for m in mods])
    ax.set_xlim(-0.72, len(mods) - 0.22)
    ax.set_ylim(-3, 26)
    ax.set_title(title)
    grid_y(ax)
axes[0].set_ylabel("Test Points\n(Mean of 3 Seeds)")
handles = [legend_patch("GEPA's instruction put into the plain program"),
           legend_patch("GEPA's instruction taken out of GEPA's program", "//"), interval]
fig.legend(handles=handles, labels=[h.get_label() for h in handles[:2]] + ["95% interval"], loc="upper center",
           ncol=3, bbox_to_anchor=(0.5, 1.0), borderpad=0.35, columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.85), pad=0.3, w_pad=1.2)
fig.savefig(os.path.join(HERE, "fig_module_swap.png"), dpi=220)
plt.close(fig)

# figure 2: HotpotQA, retrieval vs answering (the paper's Figure 10); no longer on the page, still made
r = res["hotpot"]["recall"]
progs = [("B", "Plain\nprogram", GREY), ("B+final_answer", "Plain + GEPA's\nanswer step", MID_BLUE),
         ("G-final_answer", "GEPA without\nits answer step", LIGHT_BLUE), ("G", "GEPA's\nprogram", BLUE)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.75))
for ax, (key, title, ylab) in zip(axes, [("hop2", "Gold Passages Found after Hop 2 (Recall)", "% of Gold Passages"),
                                         ("pc", "Answer Correct when Both Gold Passages Found",
                                          "% of Those Questions")]):
    vals = [100 * (r[p]["recall"][1] if key == "hop2" else r[p]["p_correct_all_found"]) for p, _, _ in progs]
    ax.bar(range(4), vals, 0.6, color=[c for _, _, c in progs], **BAR)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(range(4), [n for _, n, _ in progs])
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    grid_y(ax)
fig.tight_layout(pad=0.3, w_pad=1.5)
fig.savefig(os.path.join(HERE, "fig_retrieval_vs_answer.png"), dpi=220)
plt.close(fig)

# figure 3 (plan 2.17): where GEPA's optimization tokens go, and the HotpotQA answer format
tok = load("token_accounting.json")
fmt = load("answer_format.json")
ctl = load("control_answer.json")
gc = load("gain_and_cost.json")
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 1.8), gridspec_kw={"width_ratios": [0.94, 1.06]})

# left: share of each phase in GEPA's optimization tokens (mean over the 3 seeds of the per-job shares);
# the paper's Figure 18
x = np.arange(len(BENCHES))
gw = 0.8
bw = gw / 3
for i, (phase, col, lab) in enumerate([("val", BLUE, "Validation set"), ("train", MID_BLUE, "3-example check"),
                                       ("writing", LIGHT_BLUE, "Writing prompts")]):
    vals = []
    for b in BENCHES:
        xs = [job[f"{phase}_share_tokens"] for job in tok["T1"] if job["bench"] == b]
        vals.append(100 * sum(xs) / len(xs))
    pos = x - gw / 2 + i * bw + bw / 2
    a1.bar(pos, vals, bw, color=col, label=lab, **BAR)
    for p, v in zip(pos, vals):
        a1.text(p, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.4)
a1.set_xticks(x, BENCHES)
a1.set_ylim(0, 128)
a1.set_yticks(range(0, 101, 25))
a1.set_ylabel("% of GEPA's Tokens\n(Mean of 3 Seeds)")
a1.set_title("Where GEPA's Optimization Tokens Go")
a1.legend(loc="upper center", ncol=3, fontsize=5.6, handlelength=1.1, columnspacing=0.7, borderpad=0.3,
          handletextpad=0.3)
grid_y(a1)

# right: exact match and "gold answer inside the answer", HotpotQA; the paper's Figure 16
# plain, MIPROv2 and GEPA: answers of the Table 1 test logs (plan 2.17 C1), the same source as report figure 4
P = gc["C1"]["programs"]
rows = [("Plain\nprogram", P["Baseline"], GREY),
        ("+ our\ninstruction", ctl["B+C"], ORANGE),
        ("+ GEPA's\nanswer step", fmt["programs"]["B+final_answer"], MID_BLUE),
        ("MIPROv2's\nprogram", P["MIPROv2"], GREEN),
        ("GEPA's\nprogram", P["GEPA"], BLUE)]
x = np.arange(len(rows))
w = 0.34
for xi, (name, d, col) in zip(x, rows):
    a2.bar(xi - w / 2, d["em"], w, color=col, **BAR)
    a2.bar(xi + w / 2, d["contains"], w, color=col, hatch="//", alpha=0.9, **BAR)
    # like the paper: an interval mark between the two bar tops shows the gap
    a2.errorbar(xi, (d["em"] + d["contains"]) / 2, yerr=abs(d["contains"] - d["em"]) / 2, color="k", alpha=0.7,
                elinewidth=0.8, capsize=2, zorder=4)
    a2.text(xi - w / 2, d["em"] + 1.2, f"{d['em']:.0f}", ha="center", va="bottom", fontsize=5.8)
    a2.text(xi + w / 2, d["contains"] + 1.2, f"{d['contains']:.0f}", ha="center", va="bottom", fontsize=5.8)
a2.set_xticks(x, [name for name, _, _ in rows], fontsize=5.7)
a2.set_xlim(-0.55, len(rows) - 0.45)
a2.set_ylim(0, 100)
a2.set_yticks(range(0, 81, 20))
a2.set_ylabel("% of 300 Test Questions\n(Mean of 3 Seeds)")
a2.set_title("HotpotQA: Right Content vs Right Form")
a2.legend(handles=[legend_patch("Exact match (the score)"), legend_patch("Gold answer inside the answer", "//")],
          loc="upper left", ncol=1, fontsize=5.8, handlelength=1.3, borderpad=0.3, handletextpad=0.4,
          labelspacing=0.25)
grid_y(a2)
fig.tight_layout(pad=0.3, w_pad=1.5)
fig.savefig(os.path.join(HERE, "fig_tokens_format.png"), dpi=220)
plt.close(fig)
print("written")
