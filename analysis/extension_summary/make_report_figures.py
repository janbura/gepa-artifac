"""
Figures of our extension for the report (plan 2.15 to 2.17). Every number is read from analysis/outputs/:
token_accounting.json (part A), gain_and_cost.json (part C), module_swap_results.json (2.16),
answer_format.json (B1) and control_answer.json (B2). Nothing is computed here except means over seeds.

usage (repo root): python -I analysis/extension_summary/make_report_figures.py
writes analysis/extension_summary/report_figures/fig{1..5}_*.pdf and .png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

# one colour per method in every figure: GEPA blue, MIPROv2 orange; the plain program grey
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#00b894"
GREY = "#9a9893"
INK, INK2, GRID = "#191919", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2",
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "pdf.fonttype": 42})
BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]


def clean(ax, grid_axis="x"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)


# Figure 1: where GEPA's optimization tokens go (part A, T1), with the share of metric calls
fig, ax = plt.subplots(figsize=(6.5, 2.05))
ys = list(range(len(BENCHES)))[::-1]
left = [0.0] * len(BENCHES)
calls = []
for phase, col, lab in [("val", BLUE, "scoring prompts on the validation set"),
                        ("train", AQUA, "3-example check"),
                        ("writing", INK2, "writing new prompts")]:
    vals = []
    for b in BENCHES:
        xs = [x[f"{phase}_share_tokens"] for x in tok["T1"] if x["bench"] == b]
        vals.append(100 * sum(xs) / len(xs))
    ax.barh(ys, vals, left=left, color=col, height=0.6, edgecolor="white", linewidth=1.2, label=lab, zorder=2)
    if phase == "val":
        for y, v in zip(ys, vals):
            ax.text(v - 1.5, y, f"{v:.0f} %", va="center", ha="right", fontsize=7.5, color="white", fontweight="bold")
    left = [l + v for l, v in zip(left, vals)]
for b in BENCHES:
    xs = [x["val_share_metric_calls"] for x in tok["T1"] if x["bench"] == b]
    calls.append(100 * sum(xs) / len(xs))
ax.scatter(calls, ys, marker="|", s=260, color=INK, linewidths=1.6, zorder=4)
ax.set_yticks(ys, BENCHES)
ax.set_xlim(0, 100)
ax.set_xlabel("% of GEPA's optimization tokens (mean of 3 seeds)")
clean(ax)
h_, l_ = ax.get_legend_handles_labels()
h_.append(Line2D([], [], ls="", marker="|", ms=9, mew=1.6, color=INK))
l_.append("validation share of GEPA's model calls")
ax.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=7, handlelength=1.3,
          columnspacing=1.1)
fig.tight_layout()
save(fig, "fig1_budget_tokens")

# Figure 2: test gain against optimization tokens, one dot per run (part C, C3)
fig, axes = plt.subplots(1, 5, figsize=(6.5, 2.15), sharey=True)
for ax, b in zip(axes, BENCHES):
    c3 = gc["C3"][b]
    top = max(max(c3[m]["tokens_M"]) for m in ["MIPROv2", "GEPA"])
    for m, col in [("MIPROv2", ORANGE), ("GEPA", BLUE)]:
        ax.scatter(c3[m]["tokens_M"], c3[m]["gains"], s=34, color=col, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.set_xlim(0, top * 1.2)
    ax.set_ylim(-12, 27)
    ax.set_title(b, loc="left")
    clean(ax, "y")
axes[0].set_ylabel("test gain over the baseline (points)")
axes[2].set_xlabel("optimization tokens per run (millions)")
handles = [Line2D([], [], ls="", marker="o", ms=5.5, color=ORANGE, label="MIPROv2 run (one per seed)"),
           Line2D([], [], ls="", marker="o", ms=5.5, color=BLUE, label="GEPA run (one per seed)")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, "fig2_gain_vs_tokens")

# Figure 3: which step carries GEPA's gain (plan 2.16, module swap)
STEPS = {"hotpot": [("summarize1", "1st summary"), ("create_query_hop2", "2nd search query"),
                    ("summarize2", "2nd summary"), ("final_answer", "answer")],
         "hover": [("summarize1", "1st summary"), ("create_query_hop2", "2nd search query"),
                   ("summarize2", "2nd summary"), ("create_query_hop3", "3rd search query")]}
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.1), sharex=True)
for ax, task, title in zip(axes, ["hotpot", "hover"], ["HotpotQA", "HoVer"]):
    t = swap[task]
    names = [n for _, n in STEPS[task]][::-1]
    mods = [m for m, _ in STEPS[task]][::-1]
    h = 0.36
    for k, (key, ci, col, lab) in enumerate([("effect_plus", "ci_plus", BLUE, "GEPA's instruction put into the plain program"),
                                              ("effect_minus", "ci_minus", AQUA, "GEPA's instruction taken out of GEPA's program")]):
        vals = [t["modules"][m][key] for m in mods]
        lo = [t["modules"][m][key] - t["modules"][m][ci][0] for m in mods]
        hi = [t["modules"][m][ci][1] - t["modules"][m][key] for m in mods]
        pos = [i + (h / 2 + 0.02 if k == 0 else -h / 2 - 0.02) for i in range(len(mods))]
        ax.barh(pos, vals, height=h, color=col, label=lab, zorder=2)
        ax.errorbar(vals, pos, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        for p, v, top in zip(pos, vals, [t["modules"][m][ci][1] for m in mods]):
            if abs(v) >= 2:
                ax.text(top + 0.7, p, f"{v:+.1f}", va="center", ha="left", fontsize=7, color=INK, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    ax.axvline(t["gain"], color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(t["gain"] - 0.4, -0.78, f"GEPA's whole gain +{t['gain']:.1f}", fontsize=6.8, color=INK2, ha="right",
            va="center")
    ax.set_ylim(-1.0, len(mods) - 0.45)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(len(mods)), names)
    ax.set_title(title, loc="left")
    ax.set_xlim(-3, 25)
    ax.set_xlabel("test points (mean of 3 seeds, 95 % interval)")
    clean(ax)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "fig3_module_swap")

# Figure 5: what the gains are made of (part C, C2): points won and lost, and answers that are not usable
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [1.65, 1]})
rows = []
for b in BENCHES:
    for m in ["MIPROv2", "GEPA"]:
        rows.append((b, m))
ys = []
y = 0.0
yt, yl = [], []
for i, b in enumerate(BENCHES):
    yt.append(-(y + 0.5))
    yl.append(b)
    for j, m in enumerate(["MIPROv2", "GEPA"]):
        ys.append(-(y + j))
    y += 2.7
for (b, m), yy in zip(rows, ys):
    r = gc["C2"][b][m]
    col = ORANGE if m == "MIPROv2" else BLUE
    a1.barh(yy, r["won"], height=0.82, color=col, zorder=2)
    a1.barh(yy, r["lost"], height=0.82, color=col, alpha=0.45, zorder=2)
    a1.scatter([r["difference"]], [yy], marker="D", s=16, color=INK, zorder=4)
    a1.text(max(r["won"], 0) + 0.6, yy, f"{r['difference']:+.1f}", va="center", ha="left", fontsize=6.8, color=INK)
a1.axvline(0, color=INK2, lw=0.7)
a1.set_yticks(yt, yl)
a1.tick_params(axis="y", length=0)
a1.set_xlim(-12, 29)
a1.set_xlabel("test points lost (left) and won (right)")
a1.set_title("Gain over the baseline, per test question", loc="left")
clean(a1)
handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE),
           Line2D([], [], ls="", marker="D", ms=4, color=INK)]
a1.legend(handles, ["MIPROv2", "GEPA", "net gain (Table 1)"], loc="lower right", frameon=False, fontsize=7)
# right: not usable
ys2 = list(range(len(BENCHES)))[::-1]
for m, col, mk in [("Baseline", GREY, "o"), ("MIPROv2", ORANGE, "o"), ("GEPA", BLUE, "o")]:
    xs = [gc["C2"][b][m]["not_usable"] for b in BENCHES]
    off = {"Baseline": 0.18, "MIPROv2": 0.0, "GEPA": -0.18}[m]
    a2.scatter(xs, [y_ + off for y_ in ys2], s=24, color=col, edgecolor="white", linewidth=0.6, zorder=3,
               label=("baseline" if m == "Baseline" else m))
a2.set_yticks(ys2, BENCHES)
a2.set_xlim(-1, 30)
a2.set_xlabel("% of answers with no usable output (AIME: tries)")
a2.set_title("No answer could be read", loc="left")
a2.legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.2)
clean(a2)
fig.tight_layout()
save(fig, "fig5_gain_made_of")

# Figure 4: HotpotQA, right content against right form (B1, B2, C1)
P = gc["C1"]["programs"]
rows = [("plain program (baseline)", P["Baseline"], GREY),
        ("plain + our one-sentence\nshort-answer instruction", ctl["B+C"], INK),
        ("plain + GEPA's answer\ninstruction only", fmt["programs"]["B+final_answer"], BLUE),
        ("MIPROv2's program", P["MIPROv2"], ORANGE),
        ("GEPA's program", P["GEPA"], BLUE)]
fig, ax = plt.subplots(figsize=(6.5, 2.35))
ys = list(range(len(rows)))[::-1]
for y_, (name, x, col) in zip(ys, rows):
    ax.plot([x["em"], x["contains"]], [y_, y_], color=col, lw=1.4, alpha=0.6, zorder=1)
    ax.scatter([x["em"]], [y_], s=42, color=col, zorder=3)
    ax.scatter([x["contains"]], [y_], s=42, facecolor="white", edgecolor=col, linewidth=1.5, zorder=3)
    ax.text(x["em"] - 0.9, y_ + 0.02, f"{x['em']:.0f}", ha="right", va="center", fontsize=7.2, color=INK)
    ax.text(x["contains"] + 0.9, y_ + 0.02, f"{x['contains']:.0f}", ha="left", va="center", fontsize=7.2, color=INK)
    ax.text(83.5, y_, f"{x['median_words']:g} words", ha="left", va="center", fontsize=7.2, color=INK2)
ax.text(83.5, len(rows) - 0.35, "median answer", ha="left", va="center", fontsize=7, color=INK2)
ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.4)
ax.set_xlim(30, 92)
ax.set_xticks(range(30, 81, 10))
ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xlabel("% of the 300 test questions (mean of 3 seeds)")
clean(ax)
handles = [Line2D([], [], ls="", marker="o", ms=6, color=INK2, label="exact match (the score)"),
           Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2, mew=1.4, label="gold answer somewhere in the answer")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout()
save(fig, "fig4_hotpotqa_form")
print("written to", OUT)
