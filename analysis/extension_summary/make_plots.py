"""
Plots for the one-page summary of our extensions (extensions_summary.html / .pdf).
All numbers are read from analysis/outputs/: module_swap_results.json (figures 1 and 2),
token_accounting.json, answer_format.json, control_answer.json and gain_and_cost.json (figure 3, plan 2.17).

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
fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.72), sharex=True)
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

# figure 3 (plan 2.17): where GEPA's optimization tokens go, and the HotpotQA answer format
tok = json.load(open(os.path.join(ROOT, "analysis", "outputs", "token_accounting.json"), encoding="utf-8"))
fmt = json.load(open(os.path.join(ROOT, "analysis", "outputs", "answer_format.json"), encoding="utf-8"))
ctl = json.load(open(os.path.join(ROOT, "analysis", "outputs", "control_answer.json"), encoding="utf-8"))
gc = json.load(open(os.path.join(ROOT, "analysis", "outputs", "gain_and_cost.json"), encoding="utf-8"))
AQUA, GREY = "#00b894", "#9a9893"
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]
fig = plt.figure(figsize=(7.2, 1.8))
# fixed axes positions, so the legends under the axes do not squeeze the bars
a1 = fig.add_axes((0.105, 0.355, 0.385, 0.545))
a2 = fig.add_axes((0.70, 0.355, 0.285, 0.545))

# left: share of each phase in GEPA's optimization tokens (mean over the 3 seeds of the per-job shares)
ys = list(range(len(BENCHES)))[::-1]
left = [0.0] * len(BENCHES)
for phase, col, lab in [("val", BLUE, "scoring on the validation set"), ("train", AQUA, "3-example check"),
                        ("writing", INK2, "writing new prompts")]:
    vals = []
    for b in BENCHES:
        xs = [x[f"{phase}_share_tokens"] for x in tok["T1"] if x["bench"] == b]
        vals.append(100 * sum(xs) / len(xs))
    a1.barh(ys, vals, left=left, color=col, height=0.56, edgecolor="white", linewidth=1.0, label=lab, zorder=2)
    if phase == "val":
        for y, v in zip(ys, vals):
            a1.text(v - 1.5, y, f"{v:.0f} %", va="center", ha="right", fontsize=7, color="white")
    left = [l + v for l, v in zip(left, vals)]
a1.set_yticks(ys, BENCHES)
a1.set_xlim(0, 100)
a1.set_xlabel("% of GEPA's optimization tokens (mean of 3 seeds)")
a1.set_title("Where GEPA's tokens go", fontsize=8.5, loc="left")
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.2975, -0.01), ncol=3, frameon=False, fontsize=6.8,
           handlelength=1.2, columnspacing=1.0)
a1.grid(axis="x", color=GRID, lw=0.6, zorder=0)

# right: exact match and "gold answer inside the answer", HotpotQA
# plain, MIPROv2 and GEPA: answers of the Table 1 test logs (plan 2.17 C1), the same source as report figure 4
P = gc["C1"]["programs"]
progs = [("plain program", P["Baseline"], GREY),
         ("+ our instruction", ctl["B+C"], INK),
         ("+ GEPA's answer step", fmt["programs"]["B+final_answer"], BLUE),
         ("MIPROv2's program", P["MIPROv2"], ORANGE),
         ("GEPA's program", P["GEPA"], BLUE)]
ys = list(range(len(progs)))[::-1]
for y, (name, x, col) in zip(ys, progs):
    a2.plot([x["em"], x["contains"]], [y, y], color=col, lw=1.0, alpha=0.6, zorder=1)
    a2.scatter([x["em"]], [y], s=28, color=col, zorder=3)
    a2.scatter([x["contains"]], [y], s=28, facecolor="white", edgecolor=col, linewidth=1.3, zorder=3)
    a2.text(x["em"] - 1.2, y, f"{x['em']:.0f}", ha="right", va="center", fontsize=6.6, color=INK)
    a2.text(x["contains"] + 1.2, y, f"{x['contains']:.0f}", ha="left", va="center", fontsize=6.6, color=INK)
a2.set_yticks(ys, [n for n, _, _ in progs], fontsize=6.8)
a2.set_xlim(30, 78)
a2.set_ylim(-0.6, len(progs) - 0.4)
a2.set_xlabel("% of the 300 test questions (mean of 3 seeds)")
a2.set_title("HotpotQA: right content vs right form", fontsize=8.5, loc="left")
from matplotlib.lines import Line2D
h = [Line2D([], [], ls="", marker="o", ms=5, color=INK2), Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK2, mew=1.3)]
fig.legend(h, ["exact match (the score)", "gold answer inside the answer"], loc="lower center", bbox_to_anchor=(0.77, -0.01),
           ncol=2, frameon=False, fontsize=6.8, handletextpad=0.3)
a2.grid(axis="x", color=GRID, lw=0.6, zorder=0)
for ax in (a1, a2):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.savefig(os.path.join(HERE, "fig_tokens_format.png"), dpi=220)
plt.close(fig)
print("written")
