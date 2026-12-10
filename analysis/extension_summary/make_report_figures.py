"""
Figures of our extension for the report (plan 2.15 to 2.17), drawn in the style of the original paper's
figures: the colours, bold DejaVu Sans text, black bar edges, hatching and legends of the authors' notebook
scripts/generate_figures.ipynb in the artifact. Every number is read from analysis/outputs/:
token_accounting.json (part A), gain_and_cost.json (part C), module_swap_results.json (2.16),
answer_format.json (B1) and control_answer.json (B2). Nothing is computed here except means over seeds.

Which figure of the paper (arXiv 2507.19457v2) each one follows:
  fig1_budget_tokens   Figure 18: grouped bars per benchmark with the value on top of each bar
  fig2_gain_vs_tokens  Figure 17: score against a cost axis, one coloured dot per optimizer, full grid
  fig3_module_swap     Figure 16: pairs of solid and hatched bars of one colour, with interval marks
  fig4_hotpotqa_form   Figure 16: solid bar = one score, hatched bar = the other, the gap marked between them
  fig5_gain_made_of    Figure 10: grouped bars per benchmark, one colour per optimizer, values on top
Unlike the paper, every bar axis starts at 0.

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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 8.5,
                     "axes.labelsize": 7.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
                     "legend.fontsize": 6.8, "legend.framealpha": 1.0, "axes.linewidth": 0.8,
                     "hatch.linewidth": 0.6, "pdf.fonttype": 42})
BAR = dict(edgecolor="k", linewidth=0.6, zorder=3)
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]


def grid_y(ax):
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)


def mean_share(key, bench):
    xs = [x[key] for x in tok["T1"] if x["bench"] == bench]
    return 100 * sum(xs) / len(xs)


# Figure 1: where GEPA's optimization budget goes (part A, T1); style of the paper's Figure 18
fig, ax = plt.subplots(figsize=(6.5, 2.5))
series = [("val_share_metric_calls", BLUE, "//", "Scoring on the validation set (share of metric calls)"),
          ("val_share_tokens", BLUE, "", "Scoring on the validation set (share of tokens)"),
          ("train_share_tokens", MID_BLUE, "", "3-example check (share of tokens)"),
          ("writing_share_tokens", LIGHT_BLUE, "", "Writing new prompts (share of tokens)")]
x = np.arange(len(BENCHES))
gw = 0.84
bw = gw / len(series)
for i, (key, col, hatch, lab) in enumerate(series):
    vals = [mean_share(key, b) for b in BENCHES]
    pos = x - gw / 2 + i * bw + bw / 2
    ax.bar(pos, vals, bw, color=col, hatch=hatch, label=lab, **BAR)
    for p, v in zip(pos, vals):
        ax.text(p, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.3)
ax.set_xticks(x, BENCHES)
ax.set_ylim(0, 138)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("% of GEPA's Optimization\n(Mean of 3 Seeds)")
ax.set_title("Where GEPA's Optimization Budget Goes (Qwen3 8B)")
ax.legend(loc="upper center", ncol=2, fontsize=6.5, handlelength=1.8, columnspacing=1.5, borderpad=0.4)
grid_y(ax)
fig.tight_layout()
save(fig, "fig1_budget_tokens")

# Figure 2: test gain against optimization tokens, one dot per run (part C, C3); style of the paper's Figure 17
fig, axes = plt.subplots(1, 5, figsize=(6.5, 2.4), sharey=True)
for ax, b in zip(axes, BENCHES):
    c3 = gc["C3"][b]
    top = max(max(c3[m]["tokens_M"]) for m in ["MIPROv2", "GEPA"])
    for m, col in [("MIPROv2", GREEN), ("GEPA", BLUE)]:
        ax.scatter(c3[m]["tokens_M"], c3[m]["gains"], s=40, color=col, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(0, color="k", lw=0.8, zorder=2)
    ax.set_xlim(0, top * 1.2)
    ax.set_ylim(-12, 27)
    ax.set_title(b)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Test Gain over Baseline (Points)")
axes[2].set_xlabel("Optimization Tokens per Run (Millions)")
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, markersize=7, label="MIPROv2 (one dot per seed)"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=7, label="GEPA (one dot per seed)")]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.88))
save(fig, "fig2_gain_vs_tokens")

# Figure 3: which step carries GEPA's gain (plan 2.16, module swap); style of the paper's Figure 16
NAMES = {"summarize1": "1st\nsummary", "create_query_hop2": "2nd search\nquery", "summarize2": "2nd\nsummary",
         "final_answer": "answer", "create_query_hop3": "3rd search\nquery"}
STEPS = {"hotpot": ["summarize1", "create_query_hop2", "summarize2", "final_answer"],
         "hover": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"]}
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.65), sharey=True)
for ax, task, title in zip(axes, ["hotpot", "hover"], ["HotpotQA, Qwen3 8B", "HoVer, Qwen3 8B"]):
    t = swap[task]
    mods = STEPS[task]
    x = np.arange(len(mods))
    w = 0.36
    for k, (key, ci, hatch) in enumerate([("effect_plus", "ci_plus", ""), ("effect_minus", "ci_minus", "//")]):
        vals = [t["modules"][m][key] for m in mods]
        lo = [v - t["modules"][m][ci][0] for v, m in zip(vals, mods)]
        hi = [t["modules"][m][ci][1] - v for v, m in zip(vals, mods)]
        pos = x - w / 2 if k == 0 else x + w / 2
        ax.bar(pos, vals, w, color=BLUE, hatch=hatch, alpha=1.0 if k == 0 else 0.9, **BAR)
        ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor="k", alpha=0.7, elinewidth=0.9, capsize=2, zorder=4)
        # the value sits at the bar top, outside the pair (left of the solid bar, right of the hatched one)
        for p, v in zip(pos, vals):
            if abs(v) >= 2:
                ax.text(p - 0.05 if k == 0 else p + 0.05, v + 0.3, f"{v:+.1f}", ha="right" if k == 0 else "left",
                        va="bottom", fontsize=6.3, zorder=5)
    ax.axhline(t["gain"], color="k", lw=0.9, ls="--", zorder=2)
    ax.text(-0.45, t["gain"] + 0.6, f"GEPA's whole gain +{t['gain']:.1f}", ha="left", va="bottom", fontsize=6.3)
    ax.axhline(0, color="k", lw=0.8, zorder=2)
    ax.set_xticks(x, [NAMES[m] for m in mods])
    ax.set_xlim(-0.72, len(mods) - 0.22)
    ax.set_ylim(-3, 26)
    ax.set_title(title)
    grid_y(ax)
axes[0].set_ylabel("Test Points\n(Mean of 3 Seeds, 95% Interval)")
handles = [Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, label="GEPA's instruction put into the plain program"),
           Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, hatch="//", label="GEPA's instruction taken out of GEPA's program")]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.89))
save(fig, "fig3_module_swap")

# Figure 4: HotpotQA, right content against right form (B1, B2, C1); style of the paper's Figure 16
P = gc["C1"]["programs"]
rows = [("Plain program\n(baseline)", P["Baseline"], GREY),
        ("Plain + our own\nshort-answer instr.", ctl["B+C"], ORANGE),
        ("Plain + GEPA's answer\ninstruction only", fmt["programs"]["B+final_answer"], MID_BLUE),
        ("MIPROv2's\nprogram", P["MIPROv2"], GREEN),
        ("GEPA's\nprogram", P["GEPA"], BLUE)]
fig, ax = plt.subplots(figsize=(6.5, 2.75))
x = np.arange(len(rows))
w = 0.34
for xi, (name, d, col) in zip(x, rows):
    ax.bar(xi - w / 2, d["em"], w, color=col, **BAR)
    ax.bar(xi + w / 2, d["contains"], w, color=col, hatch="//", alpha=0.9, **BAR)
    # like the paper: an interval mark between the two bar tops shows the gap
    ax.errorbar(xi, (d["em"] + d["contains"]) / 2, yerr=abs(d["contains"] - d["em"]) / 2, color="k", alpha=0.7,
                elinewidth=0.9, capsize=2.5, zorder=4)
    ax.text(xi - w / 2, d["em"] + 1.2, f"{d['em']:.0f}", ha="center", va="bottom", fontsize=6.6)
    ax.text(xi + w / 2, d["contains"] + 1.2, f"{d['contains']:.0f}", ha="center", va="bottom", fontsize=6.6)
ax.set_xticks(x, [f"{name}\nmedian {d['median_words']:g} words" for name, d, _ in rows], fontsize=6.8)
ax.set_xlim(-0.55, len(rows) - 0.45)
ax.set_ylim(0, 92)
ax.set_yticks(range(0, 81, 20))
ax.set_ylabel("% of the 300 Test Questions\n(Mean of 3 Seeds)")
ax.set_title("Right Content vs Right Form on HotpotQA (Qwen3 8B)")
handles = [Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, label="Exact match (the score)"),
           Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, hatch="//", label="Gold answer somewhere in the answer")]
ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=6.8)
grid_y(ax)
fig.tight_layout()
save(fig, "fig4_hotpotqa_form")

# Figure 5: what the gains are made of (part C, C2); style of the paper's Figure 10
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.85), gridspec_kw={"width_ratios": [1.8, 1]})
x = np.arange(len(BENCHES))
w = 0.34
for k, (m, col) in enumerate([("MIPROv2", GREEN), ("GEPA", BLUE)]):
    pos = x - 0.19 if k == 0 else x + 0.19
    won = [gc["C2"][b][m]["won"] for b in BENCHES]
    lost = [gc["C2"][b][m]["lost"] for b in BENCHES]
    net = [gc["C2"][b][m]["difference"] for b in BENCHES]
    a1.bar(pos, won, w, color=col, **BAR)
    a1.bar(pos, lost, w, color=col, hatch="//", alpha=0.9, **BAR)
    for p, v, n in zip(pos, won, net):
        a1.text(p, max(v, 0) + 0.8, f"{n:+.1f}", ha="center", va="bottom", fontsize=5.6)
a1.axhline(0, color="k", lw=0.8, zorder=4)
a1.set_xticks(x, BENCHES, fontsize=6.8)
a1.set_ylim(-12, 31)
a1.set_ylabel("Test Points\n(Mean of 3 Seeds)")
a1.set_title("Points Won and Lost vs Baseline (Net Gain on Top)", fontsize=8)
handles = [Patch(facecolor=GREEN, edgecolor="k", linewidth=0.6, label="MIPROv2"),
           Patch(facecolor=BLUE, edgecolor="k", linewidth=0.6, label="GEPA"),
           Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, label="won (got better)"),
           Patch(facecolor=LEGEND_GREY, edgecolor="k", linewidth=0.6, hatch="//", label="lost (got worse)")]
a1.legend(handles=handles, loc="upper right", ncol=2, fontsize=6.1, handlelength=1.4, columnspacing=0.8)
grid_y(a1)
bw = 0.27
for k, (m, col) in enumerate([("Baseline", GREY), ("MIPROv2", GREEN), ("GEPA", BLUE)]):
    vals = [gc["C2"][b][m]["not_usable"] for b in BENCHES]
    pos = x + (k - 1) * bw
    a2.bar(pos, vals, bw, color=col, label=m, **BAR)
    for p, v in zip(pos, vals):
        a2.text(p, v + 0.6, f"{v:.0f}", ha="center", va="bottom", fontsize=5.6)
a2.set_xticks(x, BENCHES, fontsize=6.4, rotation=30, ha="right", rotation_mode="anchor")
a2.set_ylim(0, 40)
a2.set_ylabel("% of Test Answers\n(AIME: of Tries)")
a2.set_title("No Answer Could Be Read", fontsize=8)
a2.legend(loc="upper left", fontsize=6.1, handlelength=1.4)
grid_y(a2)
fig.tight_layout()
save(fig, "fig5_gain_made_of")
print("written to", OUT)
