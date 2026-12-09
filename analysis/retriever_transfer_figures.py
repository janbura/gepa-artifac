"""Figures of the retriever extension (stages 1-4) in the style of the GEPA paper's figures
(scripts/generate_figures.ipynb: its colours, black-edged bars, bold sans text, values on the bars,
hatching for the second condition of the same optimizer). 0 SBU.

  .venv/bin/python -I analysis/retriever_transfer_figures.py

R1  test scores of the Table 1 programs (optimized on BM25) with BM25 (solid) and E5 (hatched);
    whiskers = range over the 3 evaluations (Baseline: one program, 3 evaluations; MIPROv2 and GEPA: 3 seeds)
R2  gain over the Baseline on BM25 (solid) and on E5 (hatched), whiskers = 95 % bootstrap CI;
    label = change of the gain and the share of the BM25 gain kept on E5

Inputs are those of analysis/retriever_transfer.py, read with its own functions. The E5 gain CIs, the
change and the share kept come from the same bootstrap stream as that script (numpy seed 0, same order of
draws), so they equal the numbers in analysis/outputs/retriever_transfer/<bench>_report.md; the script checks
every number it plots against those reports and stops on a mismatch. The BM25 gain CIs are not in the
reports: they use a separate stream (seed 2).

Two deliberate departures from the paper's figures: the y-axis starts at 0 (the paper cuts it), and the
bars carry whiskers (the paper shows none).
Outputs: analysis/outputs/retriever_transfer/figures/fig_R{1,2}_*.pdf and .png
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import retriever_transfer as rt  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402

OUT = os.path.join(ROOT, "analysis/outputs/retriever_transfer/figures")
REPORTS = os.path.join(ROOT, "analysis/outputs/retriever_transfer")

# the paper's colours (scripts/generate_figures.ipynb, color_map)
COLOR = {"Baseline": "#888888", "MIPROv2": "#44b36d", "GEPA": "#1976d2"}
BENCHES = [("hover", "HoVer", "All gold documents retrieved (%)"), ("hotpot", "HotpotQA", "Exact match (%)")]
RETR = ["BM25", "E5"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 8,
    "legend.fontsize": 8, "hatch.linewidth": 0.7, "axes.linewidth": 0.8, "pdf.fonttype": 42,
})
EDGE = dict(edgecolor="k", linewidth=0.7)
WHISK = dict(fmt="none", ecolor="k", elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=4)


def evaluations(bench):
    """(program, retriever) -> array (3 evaluations x examples) of scores, read as retriever_transfer.main does."""
    cfg = rt.BENCH[bench]
    n = len(json.load(open(os.path.join(ROOT, f"analysis/outputs/replay_splits/{bench}_test.json"), encoding="utf-8")))
    s2 = os.path.join(ROOT, "results/retriever_transfer", bench)
    ev = {}
    for lab, opt in rt.PROGS:
        ev[(lab, "BM25")] = np.array([rt.read_table1(ROOT, cfg, opt, s, n)[0] for s in range(3)])
        names = [f"Baseline_r{r}_e5" for r in (1, 2, 3)] if lab == "Baseline" else [f"{lab}_s{s}_e5" for s in range(3)]
        ev[(lab, "E5")] = np.array([rt.read_stage2(os.path.join(s2, nm), cfg, n)[0] for nm in names])
    return ev, n


def statistics(ev, n):
    """Section 2 of the report, same bootstrap stream and order, plus the BM25 gain CIs (separate stream)."""
    mean_of = {k: v.mean(axis=0) for k, v in ev.items()}
    gain = {(lab, r): mean_of[(lab, r)] - mean_of[("Baseline", r)] for lab, _ in rt.PROGS[1:] for r in RETR}
    rng_b = np.random.default_rng(0)
    ci = {}
    for key, d in [("GEPA − Baseline on E5", gain[("GEPA", "E5")]),
                   ("MIPROv2 − Baseline on E5", gain[("MIPROv2", "E5")]),
                   ("GEPA − MIPROv2 on E5", mean_of[("GEPA", "E5")] - mean_of[("MIPROv2", "E5")]),
                   ("GEPA: gain on E5 − gain on BM25", gain[("GEPA", "E5")] - gain[("GEPA", "BM25")]),
                   ("MIPROv2: gain on E5 − gain on BM25", gain[("MIPROv2", "E5")] - gain[("MIPROv2", "BM25")])]:
        ci[key] = (d.mean(), *rt.boot_ci(d, rng_b))
    share = {}
    for lab, _ in rt.PROGS[1:]:
        gb, ge = gain[(lab, "BM25")], gain[(lab, "E5")]
        idx = rng_b.integers(0, n, size=(rt.B, n))
        ratio = np.sort(ge[idx].mean(axis=1) / gb[idx].mean(axis=1))
        share[lab] = (ge.mean() / gb.mean(), ratio[int(0.025 * rt.B) - 1], ratio[int(0.975 * rt.B) - 1])
    rng_2 = np.random.default_rng(2)
    for lab, _ in rt.PROGS[1:]:
        d = gain[(lab, "BM25")]
        ci[f"{lab} − Baseline on BM25"] = (d.mean(), *rt.boot_ci(d, rng_2))
    return ci, share


def check_against_report(bench, ev, ci, share):
    """Every plotted number must equal the report's, to its printed precision."""
    md = open(os.path.join(REPORTS, f"{bench}_report.md"), encoding="utf-8").read()
    bad = []
    for lab, _ in rt.PROGS:
        m = re.search(rf"^\| {lab} \| ([\d. /]+) \| ([\d.]+) \| ([\d. /]+) \| ([\d.]+) \|", md, re.M)
        want = [float(x) for x in m.group(1).split("/")] + [float(m.group(2))] + \
               [float(x) for x in m.group(3).split("/")] + [float(m.group(4))]
        b, e = 100 * ev[(lab, "BM25")].mean(axis=1), 100 * ev[(lab, "E5")].mean(axis=1)
        got = list(b) + [b.mean()] + list(e) + [e.mean()]
        bad += [(f"{lab} scores", w, g) for w, g in zip(want, got) if f"{g:.2f}" != f"{w:.2f}"]
    for key, (m, lo, hi) in ci.items():
        if "on BM25" in key and "gain on" not in key:
            continue
        r = re.search(rf"^\| {re.escape(key)} \| ([+-][\d.]+) \| ([+-][\d.]+) to ([+-][\d.]+) \|", md, re.M)
        for w, g in zip(r.groups(), (m, lo, hi)):
            if f"{100 * g:+.2f}" != w:
                bad.append((key, w, f"{100 * g:+.2f}"))
    for lab, (s, lo, hi) in share.items():
        r = re.search(rf"^\| {lab} \| [+-][\d.]+ \| [+-][\d.]+ \| (\d+) % \((\d+) % to (\d+) %\) \|", md, re.M)
        for w, g in zip(r.groups(), (s, lo, hi)):
            if f"{100 * g:.0f}" != w:
                bad.append((f"{lab} share kept", w, f"{100 * g:.0f}"))
    if bad:
        sys.exit(f"{bench}: plotted numbers differ from {bench}_report.md: {bad}")


def pair_bars(ax, x, vals, los, his, colors, width=0.36):
    """Solid (BM25) and hatched (E5) bar per optimizer, whiskers from lo to hi, value on top."""
    for j, (hatch, alpha) in enumerate([("", 1.0), ("////", 0.9)]):
        pos = x + (j - 0.5) * width
        ax.bar(pos, vals[j], width, color=colors, hatch=hatch, alpha=alpha, zorder=3, **EDGE)
        ax.errorbar(pos, vals[j], yerr=[vals[j] - los[j], his[j] - vals[j]], **WHISK)
        for p, v, h in zip(pos, vals[j], his[j]):
            ax.text(p, h + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, zorder=5)


def style(ax, labels, ylabel, top):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def legend_handles(first, second):
    return [mpatches.Patch(facecolor="#bbbbbb", edgecolor="k", linewidth=0.7, label=first),
            mpatches.Patch(facecolor="#bbbbbb", edgecolor="k", linewidth=0.7, hatch="////", label=second)]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".{pdf,png}"))


def main():
    data = {}
    for bench, _, _ in BENCHES:
        ev, n = evaluations(bench)
        ci, share = statistics(ev, n)
        check_against_report(bench, ev, ci, share)
        data[bench] = (ev, ci, share)
    print("all plotted numbers equal the reports")

    # R1: scores
    progs = [lab for lab, _ in rt.PROGS]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    for ax, (bench, name, ylabel) in zip(axes, BENCHES):
        ev = data[bench][0]
        per = {(p, r): 100 * ev[(p, r)].mean(axis=1) for p in progs for r in RETR}
        vals = [np.array([per[(p, r)].mean() for p in progs]) for r in RETR]
        los = [np.array([per[(p, r)].min() for p in progs]) for r in RETR]
        his = [np.array([per[(p, r)].max() for p in progs]) for r in RETR]
        pair_bars(ax, np.arange(len(progs)), vals, los, his, [COLOR[p] for p in progs])
        style(ax, progs, ylabel, 80)
        ax.set_title(name)
    axes[0].legend(handles=legend_handles("BM25", "E5"), loc="upper left", frameon=True)
    fig.suptitle("Test scores of the Table 1 programs (optimized on BM25), Qwen3 8B", fontsize=10.5, fontweight="bold")
    save(fig, "fig_R1_scores_bm25_e5")

    # R2: gain over the Baseline, and the share kept
    opts = progs[1:]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    for ax, (bench, name, _) in zip(axes, BENCHES):
        ci, share = data[bench][1], data[bench][2]
        keys = {"BM25": "{} − Baseline on BM25", "E5": "{} − Baseline on E5"}
        vals, los, his = [], [], []
        for r in RETR:
            trip = np.array([ci[keys[r].format(o)] for o in opts]) * 100
            vals.append(trip[:, 0]), los.append(trip[:, 1]), his.append(trip[:, 2])
        x = np.arange(len(opts))
        pair_bars(ax, x, vals, los, his, [COLOR[o] for o in opts])
        label_y = max(his[0].max(), his[1].max()) + 3.6  # one height per panel
        for i, o in enumerate(opts):
            change = f"{100 * ci[f'{o}: gain on E5 − gain on BM25'][0]:+.1f}".replace("-", "−")
            ax.text(x[i], label_y, f"{100 * share[o][0]:.0f} % kept\n({change} pts)",
                    ha="center", va="bottom", fontsize=8.5, linespacing=1.15)
        style(ax, opts, "Gain over Baseline (points)", 38)
        ax.set_xlim(-0.6, len(opts) - 0.4)
        ax.set_title(name)
    axes[0].legend(handles=legend_handles("gain on BM25", "gain on E5"), loc="upper left", frameon=True)
    fig.suptitle("How much of each optimizer's gain is kept when BM25 is replaced by E5", fontsize=10.5, fontweight="bold")
    save(fig, "fig_R2_gain_kept")


if __name__ == "__main__":
    main()
