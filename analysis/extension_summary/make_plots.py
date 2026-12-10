"""
Plots for the one-page summary of our extensions (extensions_summary.html / .pdf).
All numbers are read from analysis/outputs/: module_swap_results.json (figures 1 and 2),
token_accounting.json, answer_format.json, control_answer.json and gain_and_cost.json (figure 3, plan 2.17).

Drawn in the format of the original paper's figures, like the report figures (make_report_figures.py): the
authors' font sizes, colours, bar widths, black bar edges, hatching, grids and legends, at the authors' large
figure sizes, then shown smaller on the page. Each plot keeps its old width-to-height ratio, so the summary
still fits on one page; for that the panels are a little lower than the paper's (e.g. 13 x 6.2 instead of
13 x 7 inches). Which figure of the paper (arXiv 2507.19457v2) each one follows:
  fig_module_swap          Figure 16: pairs of solid and hatched bars of one colour, with interval marks
  fig_retrieval_vs_answer  Figure 10: one bar per program, the value on top
  fig_tokens_format        left: Figure 18, grouped bars per task with the value on top;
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
from matplotlib.font_manager import FontProperties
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

# the authors' font settings for their bar figures (Figures 10, 16, 18), unchanged
XTICK_FONT = {"fontsize": 18, "fontweight": "bold"}
YTICK_FONT = {"fontsize": 18, "fontweight": "bold"}
TITLE_FONT = {"fontsize": 22, "fontweight": "bold"}
YLABEL_FONT = {"fontsize": 20, "fontweight": "bold"}
ANNOT_FONT = {"fontsize": 13.5, "fontweight": "bold"}
LEGEND_FONT = FontProperties(family="sans-serif", size=15, weight="bold")
GROUP_WIDTH = 0.88  # the authors' width of a group of bars


def bold_yticks(ax):
    # as in the notebook: y tick labels set one by one, after the limits
    for label in ax.get_yticklabels():
        label.set_fontsize(YTICK_FONT["fontsize"])
        label.set_fontweight(YTICK_FONT["fontweight"])


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=100)
    plt.close(fig)


# pipeline order, plain names
NAMES = {"summarize1": "1st\nsummary", "create_query_hop2": "2nd search\nquery", "summarize2": "2nd\nsummary",
         "final_answer": "answer", "create_query_hop3": "3rd search\nquery"}
STEPS = {"hotpot": ["summarize1", "create_query_hop2", "summarize2", "final_answer"],
         "hover": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"]}

# figure 1: effect of each step, both ways (the paper's Figure 16, like report figure 3)
fig, axes = plt.subplots(1, 2, figsize=(26, 6.2))
width = 0.35
for ax, task, bench in zip(axes, ["hotpot", "hover"], ["HotpotQA", "HoVer"]):
    t = res[task]
    mods = STEPS[task]
    x = np.arange(len(mods))
    ax.grid(alpha=0.15, axis="y")
    for k, (key, ci, hatch) in enumerate([("effect_plus", "ci_plus", ""), ("effect_minus", "ci_minus", "//")]):
        vals = [t["modules"][m][key] for m in mods]
        lo = [v - t["modules"][m][ci][0] for v, m in zip(vals, mods)]
        hi = [t["modules"][m][ci][1] - v for v, m in zip(vals, mods)]
        pos = x - width / 2 if k == 0 else x + width / 2
        ax.bar(pos, vals, width, color=BLUE, edgecolor="k", hatch=hatch, alpha=0.9 if hatch else 1.0)
        interval = ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", color="k", alpha=0.7, capsize=5, elinewidth=1.5)
        # the value sits at the bar top, outside the pair (left of the solid bar, right of the hatched one)
        for p, v in zip(pos, vals):
            if abs(v) >= 2:
                ax.text(p - 0.05 if k == 0 else p + 0.05, v + 0.3, f"{v:+.1f}", ha="right" if k == 0 else "left",
                        va="bottom", **ANNOT_FONT)
    ax.axhline(t["gain"], color="k", lw=1.5, ls="--")
    ax.text(-0.45, t["gain"] + 0.6, f"GEPA's whole gain +{t['gain']:.1f}", ha="left", va="bottom", **ANNOT_FONT)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Test Points", **YLABEL_FONT)
    ax.set_title(f"GEPA's Instruction per Step on {bench}", **TITLE_FONT)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m] for m in mods], rotation=0, **XTICK_FONT)
    ax.set_xlim(-0.72, len(mods) - 0.22)
    ax.set_ylim(-3, 26)
    bold_yticks(ax)
handles = [Patch(facecolor=LEGEND_GREY, hatch="", label="GEPA's instruction put into the plain program"),
           Patch(facecolor=LEGEND_GREY, hatch="//", label="GEPA's instruction taken out of GEPA's program"),
           Patch(color=BLUE, label="GEPA"), interval]
axes[1].legend(handles=handles, labels=[h.get_label() for h in handles[:3]] + ["95% interval (3 seeds)"],
               loc="upper right", prop=LEGEND_FONT)
plt.tight_layout()
save(fig, "fig_module_swap.png")

# figure 2: HotpotQA, retrieval vs answering (the paper's Figure 10); no longer on the page, still made
r = res["hotpot"]["recall"]
progs = [("B", "Plain\nprogram", GREY), ("B+final_answer", "Plain + GEPA's\nanswer step", MID_BLUE),
         ("G-final_answer", "GEPA without\nits answer step", LIGHT_BLUE), ("G", "GEPA's\nprogram", BLUE)]
fig, axes = plt.subplots(1, 2, figsize=(26, 6.3))
for ax, (key, title, ylab) in zip(axes, [("hop2", "Gold Passages Found after Hop 2 (Recall), HotpotQA", "% of Gold Passages"),
                                         ("pc", "Answer Correct when Both Gold Passages Found, HotpotQA",
                                          "% of Those Questions")]):
    vals = [100 * (r[p]["recall"][1] if key == "hop2" else r[p]["p_correct_all_found"]) for p, _, _ in progs]
    ax.bar(range(4), vals, 0.6, color=[c for _, _, c in progs], edgecolor="k", zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", va="bottom", **ANNOT_FONT)
    ax.set_xticks(range(4))
    ax.set_xticklabels([n for _, n, _ in progs], **XTICK_FONT)
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylab, **YLABEL_FONT)
    ax.set_title(title, **TITLE_FONT)
    bold_yticks(ax)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
plt.tight_layout()
save(fig, "fig_retrieval_vs_answer.png")

# figure 3 (plan 2.17): where GEPA's optimization tokens go, and the HotpotQA answer format
tok = load("token_accounting.json")
fmt = load("answer_format.json")
ctl = load("control_answer.json")
gc = load("gain_and_cost.json")
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(30, 7.5), gridspec_kw={"width_ratios": [16, 14]})

# left: share of each phase in GEPA's optimization tokens (mean over the 3 seeds of the per-job shares);
# the paper's Figure 18
series = [("val", BLUE, "Scoring on the validation set"), ("train", MID_BLUE, "3-example check"),
          ("writing", LIGHT_BLUE, "Writing new prompts")]
x = np.arange(len(BENCHES))
bar_width = GROUP_WIDTH / len(series)
top = 0
for i, (phase, col, lab) in enumerate(series):
    vals = []
    for b in BENCHES:
        xs = [job[f"{phase}_share_tokens"] for job in tok["T1"] if job["bench"] == b]
        vals.append(100 * sum(xs) / len(xs))
    top = max(top, max(vals))
    bar_pos = x - GROUP_WIDTH / 2 + i * bar_width + bar_width / 2
    a1.bar(bar_pos, vals, width=bar_width, label=lab, color=col, edgecolor="k", zorder=3)
    for xi, val in zip(bar_pos, vals):
        a1.text(xi, val + 1, f"{val:.1f}", ha="center", va="bottom", **ANNOT_FONT)
a1.set_ylim(0, top * 1.3)
a1.set_yticks(range(0, 101, 20))
a1.set_xticks(x)
a1.set_xticklabels(BENCHES, **XTICK_FONT)
a1.set_ylabel("Share of Tokens (in %)", **YLABEL_FONT)
a1.set_title("Where GEPA's Optimization Tokens Go (mean of 3 seeds)", **TITLE_FONT)
bold_yticks(a1)
a1.legend(prop=LEGEND_FONT, loc="upper center", ncol=3)
a1.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)

# right: exact match and "gold answer inside the answer", HotpotQA; the paper's Figure 16
# plain, MIPROv2 and GEPA: answers of the Table 1 test logs (plan 2.17 C1), the same source as report figure 4
P = gc["C1"]["programs"]
rows = [("Plain\nprogram", "Plain program", P["Baseline"], GREY),
        ("+ our\ninstruction", "+ our instruction", ctl["B+C"], ORANGE),
        ("+ GEPA's\nanswer step", "+ GEPA's answer step", fmt["programs"]["B+final_answer"], MID_BLUE),
        ("MIPROv2's\nprogram", "MIPROv2", P["MIPROv2"], GREEN),
        ("GEPA's\nprogram", "GEPA", P["GEPA"], BLUE)]
a2.grid(alpha=0.15, axis="y")
x = np.arange(len(rows))
width = 0.35
cols = [c for _, _, _, c in rows]
em = [d["em"] for _, _, d, _ in rows]
contains = [d["contains"] for _, _, d, _ in rows]
a2.bar(x - width / 2, em, width, color=cols, edgecolor="k")
a2.bar(x + width / 2, contains, width, color=cols, edgecolor="k", hatch="//", alpha=0.9)
for xi, score, other in zip(x, em, contains):
    # as in the notebook: an interval mark between the two bar tops, and the difference written next to it
    diff = score - other
    bar_bottom, bar_top = min(score, other), max(score, other)
    pos = xi - 0.05 if score < other else xi + 0.05
    a2.errorbar(pos, (bar_bottom + bar_top) / 2, yerr=abs(diff / 2.05), color="k", alpha=0.7, capsize=5, elinewidth=1.5)
    text_pos = xi - 0.25 if score < other else xi + 0.25
    a2.text(text_pos, (bar_top + bar_bottom) / 2, f"{diff:.2f}%", ha="center", va="bottom", color="k", **ANNOT_FONT)
a2.set_xticks(x)
a2.set_xticklabels([tick for tick, _, _, _ in rows], rotation=0, **XTICK_FONT)
a2.set_xlim(-0.55, len(rows) - 0.45)
a2.set_ylim(0, 100)
a2.set_ylabel("% of the 300 Test Questions", **YLABEL_FONT)
a2.set_title("Right Content vs Right Form on HotpotQA", **TITLE_FONT)
bold_yticks(a2)
handles = [Patch(facecolor=LEGEND_GREY, hatch="", label="Exact match (the score)"),
           Patch(facecolor=LEGEND_GREY, hatch="//", label="Gold answer somewhere in the answer")]
handles += [Patch(color=c, label=name) for _, name, _, c in rows]
a2.legend(handles=handles, loc="upper left", ncol=2, prop=LEGEND_FONT)
plt.tight_layout()
save(fig, "fig_tokens_format.png")
print("written")
