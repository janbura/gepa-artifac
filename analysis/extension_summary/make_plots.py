"""
Plots for the one-page summary of our extensions (extensions_summary.html / .pdf).
All numbers are read from analysis/outputs/module_swap_results.json.

usage (repo root): python -I analysis/extension_summary/make_plots.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
res = json.load(open(os.path.join(ROOT, "analysis", "outputs", "module_swap_results.json"), encoding="utf-8"))

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})

# pipeline order, plain names
STEPS = {
    "hotpot": [("summarize1", "1st summary"), ("create_query_hop2", "2nd search query"),
               ("summarize2", "2nd summary"), ("final_answer", "answer")],
    "hover": [("summarize1", "1st summary"), ("create_query_hop2", "2nd search query"),
              ("summarize2", "2nd summary"), ("create_query_hop3", "3rd search query")],
}
TITLE = {"hotpot": "HotpotQA (GEPA gain +{:.1f})", "hover": "HoVer (GEPA gain +{:.1f})"}

# figure 1: effect of each step, both ways
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.05), sharex=True)
for ax, task in zip(axes, ["hotpot", "hover"]):
    t = res[task]
    names = [n for _, n in STEPS[task]][::-1]
    mods = [m for m, _ in STEPS[task]][::-1]
    y = range(len(mods))
    h = 0.36
    for k, (key, ci, col, lab) in enumerate([("effect_plus", "ci_plus", BLUE, "GEPA's step put into the plain program"),
                                              ("effect_minus", "ci_minus", ORANGE, "GEPA's step taken out of GEPA's program")]):
        vals = [t["modules"][m][key] for m in mods]
        lo = [t["modules"][m][key] - t["modules"][m][ci][0] for m in mods]
        hi = [t["modules"][m][ci][1] - t["modules"][m][key] for m in mods]
        pos = [i + (h / 2 + 0.02 if k == 0 else -h / 2 - 0.02) for i in y]
        ax.barh(pos, vals, height=h, color=col, label=lab, zorder=2)
        ax.errorbar(vals, pos, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        for p, v, top in zip(pos, vals, [t["modules"][m][ci][1] for m in mods]):
            if abs(v) >= 2:
                ax.text(top + 0.4, p, f"{v:+.1f}", va="center", ha="left", fontsize=7, color=INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.axvline(t["gain"], color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(t["gain"], len(mods) - 0.45, "whole gain", fontsize=6.5, color=INK2, ha="center")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(list(y), names)
    ax.set_title(TITLE[task].format(t["gain"]), fontsize=8.5, loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_xlim(-3, 24)
    ax.set_xlabel("test score points (mean of 3 seeds, bar = 95 % interval)")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(HERE, "fig_module_swap.png"), dpi=220)
plt.close(fig)

# figure 2: HotpotQA, retrieval vs answering
r = res["hotpot"]["recall"]
progs = [("B", "plain"), ("B+final_answer", "plain + GEPA's\nanswer step"),
         ("G-final_answer", "GEPA without its\nanswer step"), ("G", "GEPA")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.75))
for ax, (key, title) in zip(axes, [("hop2", "Share of gold passages found after hop 2 (recall)"),
                                    ("pc", "Answer correct, when both gold passages were found")]):
    vals = [r[p]["recall"][1] if key == "hop2" else r[p]["p_correct_all_found"] for p, _ in progs]
    cols = [BLUE if "final_answer" in p else "#9a9893" for p, _ in progs]
    ax.bar(range(4), [100 * v for v in vals], color=cols, width=0.62, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, 100 * v + 1.5, f"{100 * v:.0f} %", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), [n for _, n in progs], fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_retrieval_vs_answer.png"), dpi=220)
plt.close(fig)
print("written")
