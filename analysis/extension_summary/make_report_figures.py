"""
Figures of our extension for the report (plan 2.15 to 2.17), in the format of the original paper's figures.
We copied the plotting code of the authors' notebook scripts/generate_figures.ipynb in the artifact: the same
figure sizes, font sizes, colours, bar widths, black bar edges, hatching, grids and legends. Like the authors,
we draw each figure large (e.g. 24 x 8 inches with 18 to 22 pt bold text) and let LaTeX scale it down, so the
borders and the text keep the paper's proportions. Every number is read from analysis/outputs/:
token_accounting.json (part A), gain_and_cost.json (part C), module_swap_results.json (2.16),
answer_format.json (B1) and control_answer.json (B2). Nothing is computed here except means over seeds.

Which figure of the paper (arXiv 2507.19457v2) each one copies, and what differs because our content differs:
  fig1_budget_tokens   Figure 18 (same format as Figure 10): grouped bars per task, 24 x 8, value on top of
                       each bar. Only GEPA is in it, so all bars are GEPA blues (in the paper the colour is
                       the optimizer, so green would mean MIPROv2).
  fig2_gain_vs_tokens  Figure 17: scatter, 9 x 7 per panel, dots with white edges, full grid. One panel per
                       task and one dot per seed; the sixth panel holds the legend.
  fig3_module_swap     Figure 16: solid and hatched bar pairs, 13 x 7 per panel, light grid. Our marks are 95%
                       intervals of each bar, not the gap between the bars.
  fig4_hotpotqa_form   Figure 16: solid bar = exact match, hatched bar = gold answer inside, the gap marked and
                       written between the two bars. 15 x 7 instead of 13 x 7, for the longer names.
  fig5_gain_made_of    Figure 10: grouped bars per task, one colour per optimizer, 24 x 8 per panel, two
                       panels stacked like the paper's (a) and (b).
Unlike the paper, every bar axis starts at 0, and we add no aggregate column (it is not in our text).

usage (repo root): python -I analysis/extension_summary/make_report_figures.py
(matplotlib's default font DejaVu Sans, like the original figures; we ran it in WSL)
writes analysis/extension_summary/report_figures/fig{1..5}_*.pdf and .png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "report_figures")
os.makedirs(OUT, exist_ok=True)


def load(name):
    return json.load(open(os.path.join(ROOT, "analysis", "outputs", name), encoding="utf-8"))


tok = load("token_accounting.json")
gc = load("gain_and_cost.json")
swap = load("module_swap_results.json")
fmt = load("answer_format.json")
ctl = load("control_answer.json")

# colours of the original paper (color_map in the authors' notebook)
GREY = "#888888"        # Baseline
GREEN = "#44b36d"       # MIPROv2
ORANGE = "#f5a142"      # GRPO in the paper; we have no GRPO, so it marks our own control instruction
BLUE = "#1976d2"        # GEPA
MID_BLUE = "#64b5f6"    # a GEPA variant in the paper
LIGHT_BLUE = "#bbdefb"  # a GEPA ablation in the paper
LEGEND_GREY = "#bbbbbb"  # the paper's legend patches for solid / hatched

# the authors' font settings for their bar and scatter figures (Figures 10, 16, 17, 18), unchanged
XTICK_FONT = {"fontsize": 18, "fontweight": "bold"}
YTICK_FONT = {"fontsize": 18, "fontweight": "bold"}
TITLE_FONT = {"fontsize": 22, "fontweight": "bold"}
YLABEL_FONT = {"fontsize": 20, "fontweight": "bold"}
ANNOT_FONT = {"fontsize": 13.5, "fontweight": "bold"}
LEGEND_FONT = FontProperties(family="sans-serif", size=15, weight="bold")
plt.rcParams["pdf.fonttype"] = 42  # fonts embedded as TrueType: looks the same, text stays selectable
GROUP_WIDTH = 0.88  # the authors' width of a group of bars
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]
MODEL = "Qwen3 8B"


def bold_yticks(ax):
    # as in the notebook: y tick labels set one by one, after the limits
    for label in ax.get_yticklabels():
        label.set_fontsize(YTICK_FONT["fontsize"])
        label.set_fontweight(YTICK_FONT["fontweight"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=300)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=100)
    plt.close(fig)


def mean_share(key, bench):
    xs = [x[key] for x in tok["T1"] if x["bench"] == bench]
    return 100 * sum(xs) / len(xs)


# Figure 1: where GEPA's optimization budget goes (part A, T1); format of the paper's Figure 18
fig, ax = plt.subplots(figsize=(24, 8))
series = [("val_share_metric_calls", BLUE, "//", "Scoring on the validation set (share of metric calls)"),
          ("val_share_tokens", BLUE, "", "Scoring on the validation set (share of tokens)"),
          ("train_share_tokens", MID_BLUE, "", "3-example check (share of tokens)"),
          ("writing_share_tokens", LIGHT_BLUE, "", "Writing new prompts (share of tokens)")]
x = np.arange(len(BENCHES))
bar_width = GROUP_WIDTH / len(series)
top = 0
for i, (key, col, hatch, lab) in enumerate(series):
    vals = [mean_share(key, b) for b in BENCHES]
    top = max(top, max(vals))
    bar_pos = x - GROUP_WIDTH / 2 + i * bar_width + bar_width / 2
    ax.bar(bar_pos, vals, width=bar_width, label=lab, color=col, hatch=hatch, alpha=0.9 if hatch else 1.0,
           edgecolor="k", zorder=3)
    for xi, val in zip(bar_pos, vals):
        ax.text(xi, val + 1, f"{val:.1f}", ha="center", va="bottom", **ANNOT_FONT)
ax.set_ylim(0, top * 1.3)  # the authors use 1.1; the extra room keeps the legend off the bars
ax.set_yticks(range(0, 101, 20))  # a share stops at 100
ax.set_xticks(x)
ax.set_xticklabels(BENCHES, **XTICK_FONT)
ax.set_ylabel("Share of the Budget (in %)", **YLABEL_FONT)
ax.set_title(f"Where GEPA's Optimization Budget Goes (mean of 3 seeds), {MODEL}", **TITLE_FONT)
bold_yticks(ax)
ax.legend(prop=LEGEND_FONT, loc="upper center", ncol=2)
ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
plt.tight_layout()
save(fig, "fig1_budget_tokens")

# Figure 2: test gain against optimization tokens, one dot per run (part C, C3); format of the paper's Figure 17
fig, axes = plt.subplots(2, 3, figsize=(27, 14))
for ax, b in zip(axes.flat, BENCHES):
    c3 = gc["C3"][b]
    top = max(max(c3[m]["tokens_M"]) for m in ["MIPROv2", "GEPA"])
    for m, col in [("MIPROv2", GREEN), ("GEPA", BLUE)]:
        ax.scatter(c3[m]["tokens_M"], c3[m]["gains"], s=135, color=col, edgecolor="white", linewidth=0.9, zorder=3)
    ax.axhline(0, color="k", lw=1, zorder=2)
    ax.set_xlim(0, top * 1.2)
    ax.set_ylim(-12, 27)
    ax.set_xlabel("Optimization Tokens per Run (Millions)", **XTICK_FONT)
    ax.set_ylabel("Test Gain over Baseline", **YLABEL_FONT)
    ax.set_title(f"{b}, {MODEL}", **TITLE_FONT)
    ax.tick_params(axis="x", labelsize=XTICK_FONT["fontsize"])
    ax.tick_params(axis="y", labelsize=YTICK_FONT["fontsize"])
    ax.grid(True)
legend_ax = axes.flat[len(BENCHES)]
legend_ax.axis("off")
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, markersize=13, label="MIPROv2 (one dot per seed)"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=13, label="GEPA (one dot per seed)")]
legend_ax.legend(handles=handles, prop=LEGEND_FONT, frameon=True, loc="center")
plt.tight_layout()
save(fig, "fig2_gain_vs_tokens")

# Figure 3: which step carries GEPA's gain (plan 2.16, module swap); format of the paper's Figure 16
NAMES = {"summarize1": "1st\nsummary", "create_query_hop2": "2nd search\nquery", "summarize2": "2nd\nsummary",
         "final_answer": "answer", "create_query_hop3": "3rd search\nquery"}
STEPS = {"hotpot": ["summarize1", "create_query_hop2", "summarize2", "final_answer"],
         "hover": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"]}
fig, axes = plt.subplots(1, 2, figsize=(26, 7))
width = 0.35
for ax, task, bench in zip(axes, ["hotpot", "hover"], ["HotpotQA", "HoVer"]):
    t = swap[task]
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
    ax.set_ylabel("Test Points (Mean of 3 Seeds)", **YLABEL_FONT)
    ax.set_title(f"GEPA's Instruction per Step on {bench} for {MODEL}", **TITLE_FONT)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m] for m in mods], rotation=0, **XTICK_FONT)
    ax.set_xlim(-0.72, len(mods) - 0.22)
    ax.set_ylim(-3, 26)
    bold_yticks(ax)
# one legend, in the panel with free space at the top (the paper's subfigures each have one)
handles = [Patch(facecolor=LEGEND_GREY, hatch="", label="GEPA's instruction put into the plain program"),
           Patch(facecolor=LEGEND_GREY, hatch="//", label="GEPA's instruction taken out of GEPA's program"),
           Patch(color=BLUE, label="GEPA"), interval]
axes[1].legend(handles=handles, labels=[h.get_label() for h in handles[:3]] + ["95% interval"], loc="upper right",
               prop=LEGEND_FONT)
plt.tight_layout()
save(fig, "fig3_module_swap")

# Figure 4: HotpotQA, right content against right form (B1, B2, C1); format of the paper's Figure 16
P = gc["C1"]["programs"]
rows = [("Plain program", "Plain program (baseline)", P["Baseline"], GREY),
        ("Plain + our\ninstruction", "Plain + our short-answer instruction", ctl["B+C"], ORANGE),
        ("Plain + GEPA's\nanswer step", "Plain + GEPA's answer instruction only", fmt["programs"]["B+final_answer"], MID_BLUE),
        ("MIPROv2", "MIPROv2's program", P["MIPROv2"], GREEN),
        ("GEPA", "GEPA's program", P["GEPA"], BLUE)]
fig, ax = plt.subplots(figsize=(15, 7))
ax.grid(alpha=0.15, axis="y")
x = np.arange(len(rows))
width = 0.35
cols = [c for _, _, _, c in rows]
em = [d["em"] for _, _, d, _ in rows]
contains = [d["contains"] for _, _, d, _ in rows]
ax.bar(x - width / 2, em, width, color=cols, edgecolor="k")
ax.bar(x + width / 2, contains, width, color=cols, edgecolor="k", hatch="//", alpha=0.9)
for xi, score, other in zip(x, em, contains):
    # as in the notebook: an interval mark between the two bar tops, and the difference written next to it
    diff = score - other
    bar_bottom, bar_top = min(score, other), max(score, other)
    pos = xi - 0.05 if score < other else xi + 0.05
    ax.errorbar(pos, (bar_bottom + bar_top) / 2, yerr=abs(diff / 2.05), color="k", alpha=0.7, capsize=5, elinewidth=1.5)
    text_pos = xi - 0.25 if score < other else xi + 0.25
    ax.text(text_pos, (bar_top + bar_bottom) / 2, f"{diff:.2f}%", ha="center", va="bottom", color="k", **ANNOT_FONT)
ax.set_ylabel("% of the 300 Test Questions\n(Mean of 3 Seeds)", **YLABEL_FONT)
ax.set_title(f"Right Content vs Right Form on HotpotQA for {MODEL}", **TITLE_FONT)
ax.set_xticks(x)
ax.set_xticklabels([f"{tick}\nmedian {d['median_words']:g} words" for tick, _, d, _ in rows], rotation=0, **XTICK_FONT)
ax.set_xlim(-0.55, len(rows) - 0.45)
ax.set_ylim(0, 100)
bold_yticks(ax)
handles = [Patch(facecolor=LEGEND_GREY, hatch="", label="Exact match (the score)"),
           Patch(facecolor=LEGEND_GREY, hatch="//", label="Gold answer somewhere in the answer")]
handles += [Patch(color=c, label=name) for _, name, _, c in rows]
ax.legend(handles=handles, loc="upper left", ncol=2, prop=LEGEND_FONT)
plt.tight_layout()
save(fig, "fig4_hotpotqa_form")

# Figure 5: what the gains are made of (part C, C2); format of the paper's Figure 10, two panels stacked
fig, (a1, a2) = plt.subplots(2, 1, figsize=(24, 16))
x = np.arange(len(BENCHES))
methods = [("MIPROv2", GREEN), ("GEPA", BLUE)]
bar_width = GROUP_WIDTH / len(methods)
for i, (m, col) in enumerate(methods):
    bar_pos = x - GROUP_WIDTH / 2 + i * bar_width + bar_width / 2
    won = [gc["C2"][b][m]["won"] for b in BENCHES]
    lost = [gc["C2"][b][m]["lost"] for b in BENCHES]
    net = [gc["C2"][b][m]["difference"] for b in BENCHES]
    a1.bar(bar_pos, won, width=bar_width, color=col, edgecolor="k", zorder=3)
    a1.bar(bar_pos, lost, width=bar_width, color=col, edgecolor="k", hatch="//", alpha=0.9, zorder=3)
    for xi, v, n in zip(bar_pos, won, net):
        a1.text(xi, max(v, 0) + 0.5, f"{n:+.1f}", ha="center", va="bottom", **ANNOT_FONT)
a1.axhline(0, color="k", lw=1, zorder=4)
a1.set_ylim(-12, 31)
a1.set_xticks(x)
a1.set_xticklabels(BENCHES, **XTICK_FONT)
a1.set_ylabel("Test Points (Mean of 3 Seeds)", **YLABEL_FONT)
a1.set_title(f"Points Won and Lost against the Baseline (Net Gain on Top), {MODEL}", **TITLE_FONT)
bold_yticks(a1)
handles = [Patch(color=GREEN, label="MIPROv2"), Patch(color=BLUE, label="GEPA"),
           Patch(facecolor=LEGEND_GREY, hatch="", label="Won (questions that got better)"),
           Patch(facecolor=LEGEND_GREY, hatch="//", label="Lost (questions that got worse)")]
a1.legend(handles=handles, loc="upper right", prop=LEGEND_FONT)
a1.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
methods = [("Baseline", GREY), ("MIPROv2", GREEN), ("GEPA", BLUE)]
bar_width = GROUP_WIDTH / len(methods)
top = 0
for i, (m, col) in enumerate(methods):
    vals = [gc["C2"][b][m]["not_usable"] for b in BENCHES]
    top = max(top, max(vals))
    bar_pos = x - GROUP_WIDTH / 2 + i * bar_width + bar_width / 2
    a2.bar(bar_pos, vals, width=bar_width, label=m, color=col, edgecolor="k", zorder=3)
    for xi, val in zip(bar_pos, vals):
        a2.text(xi, val + 0.5, f"{val:.1f}", ha="center", va="bottom", **ANNOT_FONT)
a2.set_ylim(0, top * 1.25)
a2.set_xticks(x)
a2.set_xticklabels(BENCHES, **XTICK_FONT)
a2.set_ylabel("% of Test Answers", **YLABEL_FONT)
a2.set_title(f"Answers That Could Not Be Read (AIME: Share of Tries), {MODEL}", **TITLE_FONT)
bold_yticks(a2)
a2.legend(prop=LEGEND_FONT, loc="upper left")
a2.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
plt.tight_layout()
save(fig, "fig5_gain_made_of")
print("written to", OUT)
