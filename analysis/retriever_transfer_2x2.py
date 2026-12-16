"""Stage 5 of the retriever extension: GEPA and GEPA+Merge optimized on E5, the 2x2 (0 SBU, login node).

  .venv/bin/python -I analysis/retriever_transfer_2x2.py [--bench hover|hotpot] [--repo <root>] [--runs <dir>] [--out <dir>]

Question: does GEPA find prompts that suit E5 better when it optimizes against E5? Each program is tested on the
retriever it was optimized on ("home") and on the other one ("away"), on the same 300 test examples:

  program (3 seeds)                 tested on BM25                          tested on E5
  Baseline (3 repeats)              Table 1                                 stage 2 job: r1-r3; stage 5 jobs: r4-r6
  GEPA, MIPROv2, optimized on BM25  Table 1                                 stage 2 job (stage 4 for HotpotQA)
  GEPA+Merge, optimized on BM25     Table 1                                 stage 5 jobs (Table 1's program, seed s in job s)
  GEPA, GEPA+Merge, opt. on E5      stage 5 jobs (evaluation after the run) stage 5 runs' own test pass

Inputs: results/table1_h100/seed_<s>/<run>_<opt>_qwen3-8b/metric_logs/test.jsonl.gz; the evaluations
results/retriever_transfer/<bench>/<label>/{scores.jsonl,summary.json}; the stage 5 runs in --runs (default
results/retriever_transfer/stage5_runs, packed like results/table1_h100; ~/e5_runs/experiment_runs works too):
seed_<s>/<run>_{GEPA,GEPA-MERGE}_qwen3-8b/{metric_logs/test.jsonl[.gz],evaluation_results/evaluation_result.txt}.

Method (as analysis/retriever_transfer.py): unit = one test example; a cell = the per-example mean over its 3
evaluations; a failed example scores 0 (first logged line per example; an example without a line failed); 95 %
percentile bootstrap over examples (10,000 resamples, numpy seed 0) and two-sided paired sign-flip test (10,000 sign
vectors, seed 1), with new generators for every test. A gain is taken against the Baseline of the same job (E5:
stage 2 job r1-r3 or stage 5 jobs r4-r6; BM25: Table 1); all six E5 Baselines pooled are reported as a check.
Stage 5 ran no Baseline on BM25, so every comparison on BM25 that involves an E5-optimized program crosses jobs; the
output shows how far the largest BM25 job shift measured in stages 2 and 4 (Baseline_r1_bm25 against Table 1) would
move those shares. The
stage 3 quantities (GEPA and MIPROv2 optimized on BM25, tested on E5) stay in analysis/retriever_transfer.py;
here they appear only in the pooled check.

Pre-registered (plan section 1.2, commit 37c6d8e, written before any stage 5 result), Holm over these 4 tests per
benchmark: primary, for GEPA and GEPA+Merge: on E5, optimized on E5 - optimized on BM25 (with the 3-against-3
seed-level permutation test); reverse transfer, for both: the E5-optimized programs' gain on BM25 - their gain on
E5. Everything in section 5 of the output is a sensitivity check with raw p: the GEPA primary against each job's
Baseline (its two arms come from different jobs), seed 0 left out (it holds HotpotQA's two runs with many lost
requests: GEPA+Merge 19 test, GEPA 105 search requests), failed examples left out, upper bounds for home runs with 10
or more failed test examples, and the crossed "home advantage".

Outputs: <out>/<bench>_2x2.md and <bench>_2x2.json
"""
import argparse
import gzip
import itertools
import json
import os
import sys

import numpy as np

N, B = 300, 10000
RUN = {"hover": "hoverBench_HoverMultiHop", "hotpot": "HotpotQABench_HotpotMultiHop"}
NAME = {"hover": "HoVer", "hotpot": "HotpotQA"}
# label, optimizer in the run name, label of its evaluation folders
PROGS = (("GEPA", "GEPA", "GEPA"), ("GEPA+Merge", "GEPA-MERGE", "GEPAM"))


def metric_log(path):
    """Scores of a run's test pass: the first logged line per example; an example without a line failed (0)."""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    op = gzip.open if path.endswith(".gz") else open
    sc, seen = np.zeros(N), set()
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            i = d["idx_in_split"]
            if i not in seen:
                seen.add(i)
                sc[i] = float(d["metric_output"])
    return sc, sorted(set(range(N)) - seen)


def evaluation(folder, retriever, program):
    """Scores of one evaluation folder; stops if it is not the expected program on the expected retriever."""
    s = json.load(open(os.path.join(folder, "summary.json"), encoding="utf-8"))
    ok_prog = s["program"] == "baseline" if program == "baseline" else s["program"].endswith(program)
    if s["retriever"] != retriever or s.get("retrievers_in_log") != [retriever] or not ok_prog or s["n_examples"] != N:
        sys.exit(f"{folder}: expected {program} on {retriever}, summary says {s['program']} on {s['retriever']}")
    sc, failed = np.zeros(N), []
    with open(os.path.join(folder, "scores.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sc[d["idx"]] = d["score"]
            if d.get("failed"):
                failed.append(d["idx"])
    if abs(100 * sc.mean() - s["score"]) > 0.01:
        sys.exit(f"{folder}: scores.jsonl gives {100 * sc.mean():.2f}, summary.json {s['score']}")
    return sc, failed


def load(repo, runs, bench):
    """cells[(program, optimized on, tested on)] = list of 3 per-example score arrays; failed[...] = failed idx lists"""
    r, t1 = RUN[bench], os.path.join(repo, "results/table1_h100")
    ev = os.path.join(repo, "results/retriever_transfer", bench)
    cells, failed = {}, {}

    def put(key, items):
        cells[key], failed[key] = [x[0] for x in items], [x[1] for x in items]

    def t1log(opt, s):
        return metric_log(f"{t1}/seed_{s}/{r}_{opt}_qwen3-8b/metric_logs/test.jsonl.gz")

    put(("Baseline", "", "BM25"), [t1log("Baseline", s) for s in range(3)])
    put(("Baseline", "", "E5 r1-r3"), [evaluation(f"{ev}/Baseline_r{k}_e5", "e5", "baseline") for k in (1, 2, 3)])
    put(("Baseline", "", "E5 r4-r6"), [evaluation(f"{ev}/Baseline_r{k}_e5", "e5", "baseline") for k in (4, 5, 6)])
    for lab, opt, elab in PROGS + (("MIPROv2", "MIPROv2-Heavy", "MIPROv2"),):
        prog = lambda s: f"seed_{s}/{r}_{opt}_qwen3-8b/evaluation_results/optimized_program"
        put((lab, "BM25", "BM25"), [t1log(opt, s) for s in range(3)])
        put((lab, "BM25", "E5"), [evaluation(f"{ev}/{elab}_s{s}_e5", "e5", "table1_h100/" + prog(s)) for s in range(3)])
        if lab == "MIPROv2":
            continue
        home = []
        for s in range(3):
            run = f"{runs}/seed_{s}/{r}_{opt}_qwen3-8b"
            sc, miss = metric_log(f"{run}/metric_logs/test.jsonl")
            rep = float(open(f"{run}/evaluation_results/evaluation_result.txt").read().splitlines()[1].split(",")[0])
            if abs(100 * sc.mean() - rep) > 0.01:
                sys.exit(f"{run}: test log gives {100 * sc.mean():.2f}, the run reported {rep}")
            home.append((sc, miss))
        put((lab, "E5", "E5"), home)
        put((lab, "E5", "BM25"), [evaluation(f"{ev}/{elab}e5_s{s}_bm25", "bm25", "experiment_runs/" + prog(s)) for s in range(3)])
    return cells, failed


def mean_of(lst, seeds=(0, 1, 2)):
    return np.mean([lst[s] for s in seeds], axis=0)


def ci(x):
    m = np.sort(x[np.random.default_rng(0).integers(0, N, size=(B, N))].mean(axis=1))
    return m[int(0.025 * B) - 1], m[int(0.975 * B) - 1]


def signflip(x):
    t = np.abs((np.random.default_rng(1).choice([-1.0, 1.0], size=(B, N)) * x).mean(axis=1))
    return (int((t >= abs(x.mean()) - 1e-12).sum()) + 1) / (B + 1)


def ratio_ci(num, den):
    idx = np.random.default_rng(0).integers(0, N, size=(B, N))
    q = np.sort(num[idx].mean(axis=1) / den[idx].mean(axis=1))
    return q[int(0.025 * B) - 1], q[int(0.975 * B) - 1]


def holm(p):
    order, adj, top = sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - k) * p[i]))
        adj[i] = top
    return adj


def seed_perm(a, b):
    """Exact two-sided permutation p of the difference of seed means (3 against 3: 20 splits, smallest p 0.10)."""
    pool, obs = list(a) + list(b), abs(np.mean(a) - np.mean(b))
    ts = [abs(np.mean([pool[i] for i in g]) - np.mean([pool[i] for i in range(len(pool)) if i not in g]))
          for g in itertools.combinations(range(len(pool)), len(a))]
    return sum(t >= obs - 1e-9 for t in ts) / len(ts)


def test(x):
    lo, hi = ci(x)
    return {"mean": 100 * x.mean(), "lo": 100 * lo, "hi": 100 * hi, "p": signflip(x)}


def fmt(t, p=True):
    s = f"{t['mean']:+.2f} ({t['lo']:+.2f} to {t['hi']:+.2f})"
    return s + (f", p {t['p']:.4f}" if p else "")


def bm25_job_shift(repo):
    """Baseline rerun on BM25 in the stage 2/4 jobs minus Table 1's Baseline mean, per benchmark (points)."""
    out = {}
    for bench, r in RUN.items():
        t1 = np.mean([metric_log(f"{repo}/results/table1_h100/seed_{s}/{r}_Baseline_qwen3-8b/metric_logs/test.jsonl.gz")[0].mean()
                      for s in range(3)])
        cal = evaluation(f"{repo}/results/retriever_transfer/{bench}/Baseline_r1_bm25", "bm25", "baseline")[0].mean()
        out[bench] = 100 * (cal - t1)
    return out


def report(repo, runs, bench, bm25_shift):
    c, failed = load(repo, runs, bench)
    J = {"bench": bench}
    md = [f"# Retriever transfer, stage 5 (the 2×2) on {NAME[bench]}", "",
          "Unit = one test example (300); a cell = the per-example mean over its 3 evaluations; failed examples score 0. "
          "Gains are taken against the Baseline of the same job. Written by `analysis/retriever_transfer_2x2.py`.", "",
          "## 1. Scores (test set, %)", "",
          "| program | optimized on | tested on | seed 0 / 1 / 2 (Baseline: 3 repeats) | mean ± SD | failed examples |",
          "|---|---|---|---|---|---|"]
    where = {("Baseline", "", "BM25"): "BM25 (Table 1)", ("Baseline", "", "E5 r1-r3"): "E5, stage 2 job (r1–r3)",
             ("Baseline", "", "E5 r4-r6"): "E5, stage 5 jobs (r4–r6)"}
    J["cells"] = {}
    for k, v in c.items():
        sc = [100 * x.mean() for x in v]
        nf = [len(f) for f in failed[k]]
        tested = where.get(k, k[2] + (" (home)" if k[1] == k[2] else ""))
        md.append(f"| {k[0]} | {k[1] or '–'} | {tested} | {' / '.join(f'{x:.2f}' for x in sc)} | "
                  f"{np.mean(sc):.2f} ± {np.std(sc, ddof=1):.2f} | {' / '.join(map(str, nf))} |")
        J["cells"][" | ".join(k)] = {"scores": sc, "mean": float(np.mean(sc)), "sd": float(np.std(sc, ddof=1)), "failed": nf}

    bbm, b13, b46 = mean_of(c[("Baseline", "", "BM25")]), mean_of(c[("Baseline", "", "E5 r1-r3")]), mean_of(c[("Baseline", "", "E5 r4-r6")])
    b16 = (b13 + b46) / 2

    # 2. job effect
    je = test(b46 - b13)
    je["seed_p"] = seed_perm([x.mean() for x in c[("Baseline", "", "E5 r4-r6")]], [x.mean() for x in c[("Baseline", "", "E5 r1-r3")]])
    J["job_effect"] = je
    md += ["", "## 2. Job effect: the same Baseline on E5, stage 5 jobs (r4–r6) − stage 2 job (r1–r3)", "",
           f"{fmt(je)}; 3 against 3 repeats: p {je['seed_p']:.2f}. Per repeat, against the mean of r1–r3: " +
           "; ".join(f"r{4 + k} {fmt(test(c[('Baseline', '', 'E5 r4-r6')][k] - b13), p=False)}" for k in range(3)) + "."]

    # 3. pre-registered tests
    rows = []
    for lab, _, _ in PROGS:
        home, away_e5 = c[(lab, "E5", "E5")], c[(lab, "BM25", "E5")]
        t = test(mean_of(home) - mean_of(away_e5))
        t["seed_means"] = [[100 * x.mean() for x in home], [100 * x.mean() for x in away_e5]]
        t["seed_p"] = seed_perm(*t["seed_means"])
        rows.append((f"{lab}: on E5, optimized on E5 − optimized on BM25", t))
    for lab, _, _ in PROGS:
        gain_bm = mean_of(c[(lab, "E5", "BM25")]) - bbm
        gain_e5 = mean_of(c[(lab, "E5", "E5")]) - b46
        rows.append((f"{lab} optimized on E5: gain on BM25 − gain on E5", test(gain_bm - gain_e5)))
    for (name, t), a in zip(rows, holm([t["p"] for _, t in rows])):
        t["p_holm"] = a
    J["preregistered"] = {name: t for name, t in rows}
    md += ["", "## 3. Pre-registered tests (points; Holm over these 4)", "",
           "| test | mean (95 % CI) | p | p (Holm) | seed level: 3 against 3 |", "|---|---|---|---|---|"]
    for name, t in rows:
        seed = (f"{np.mean(t['seed_means'][0]):.2f} against {np.mean(t['seed_means'][1]):.2f}, p {t['seed_p']:.2f}"
                if "seed_p" in t else "–")
        md.append(f"| {name} | {fmt(t, p=False)} | {t['p']:.4f} | {t['p_holm']:.4f} | {seed} |")

    # 4. share of the gain kept on the other retriever
    md += ["", "## 4. Share of the gain kept on the other retriever (gain away / gain at home)", "",
           "| program | optimized on | gain at home | gain away | kept (95 % CI) | gain away − gain at home | kept, pooled E5 Baselines r1–r6 |",
           "|---|---|---|---|---|---|---|"]
    J["kept"] = {}
    share_rows = [("GEPA+Merge", "BM25", mean_of(c[("GEPA+Merge", "BM25", "BM25")]) - bbm, mean_of(c[("GEPA+Merge", "BM25", "E5")]) - b46,
                   mean_of(c[("GEPA+Merge", "BM25", "E5")]) - b16)]
    for lab, _, _ in PROGS:
        share_rows.append((lab, "E5", mean_of(c[(lab, "E5", "E5")]) - b46, mean_of(c[(lab, "E5", "BM25")]) - bbm, None))
    for lab, opt_on, home, away, away_pooled in share_rows:
        lo, hi = ratio_ci(away, home)
        d = test(away - home)
        if opt_on == "E5":  # the pooled check changes the home gain here
            home_pooled = mean_of(c[(lab, "E5", "E5")]) - b16
            pooled = away.mean() / home_pooled.mean()
        else:
            pooled = away_pooled.mean() / home.mean()
        J["kept"][f"{lab} optimized on {opt_on}"] = {"home": 100 * home.mean(), "away": 100 * away.mean(),
                                                      "kept": away.mean() / home.mean(), "lo": lo, "hi": hi,
                                                      "diff": d, "kept_pooled": pooled}
        md.append(f"| {lab} | {opt_on} | {100 * home.mean():+.2f} | {100 * away.mean():+.2f} | "
                  f"{100 * away.mean() / home.mean():.0f} % ({100 * lo:.0f}–{100 * hi:.0f} %) | {fmt(d)} | {100 * pooled:.0f} % |")
    # Stage 5 ran no Baseline on BM25, so the E5-optimized programs' gain on BM25 compares a stage 5 evaluation with
    # Table 1's Baseline (other jobs). Stages 2 and 4 measured how far a job moves the BM25 Baseline (Baseline_r1_bm25
    # against Table 1); move the gain on BM25 by the largest such shift, either way.
    J["bm25_job_shift"], shift = bm25_shift, max(abs(x) for x in bm25_shift.values())
    md.append(f"\nThe E5-optimized rows compare a stage 5 evaluation on BM25 with Table 1's Baseline (other jobs; stage 5 "
              f"ran no Baseline on BM25). The BM25 Baseline moved by {', '.join(f'{v:+.2f} ({NAME[k]})' for k, v in bm25_shift.items())} "
              f"between Table 1 and the stage 2/4 jobs. With the gain on BM25 moved by ±{shift:.2f}, they keep: " +
              "; ".join(f"{lab} {100 * (J['kept'][f'{lab} optimized on E5']['away'] - shift) / J['kept'][f'{lab} optimized on E5']['home']:.0f}–"
                        f"{100 * (J['kept'][f'{lab} optimized on E5']['away'] + shift) / J['kept'][f'{lab} optimized on E5']['home']:.0f} %"
                        for lab, _, _ in PROGS) + ".")
    for lab in ("GEPA", "MIPROv2"):  # stage 3 quantities, here only with the pooled Baselines
        g_bm = mean_of(c[(lab, "BM25", "BM25")]) - bbm
        J["kept"][f"{lab} optimized on BM25 (stage 3), pooled"] = (mean_of(c[(lab, "BM25", "E5")]) - b16).mean() / g_bm.mean()
    md.append("\nStage 3 rows (own job r1–r3) are in the stage 3 report; with the pooled E5 Baselines GEPA keeps "
              f"{100 * J['kept']['GEPA optimized on BM25 (stage 3), pooled']:.0f} % and MIPROv2 "
              f"{100 * J['kept']['MIPROv2 optimized on BM25 (stage 3), pooled']:.0f} %.")

    # 5. sensitivity checks (raw p)
    S = {}
    S["GEPA primary, each arm against its own job's Baseline"] = test(
        (mean_of(c[("GEPA", "E5", "E5")]) - b46) - (mean_of(c[("GEPA", "BM25", "E5")]) - b13))
    for lab, _, _ in PROGS:
        on_bm = mean_of(c[(lab, "E5", "BM25")]) - mean_of(c[(lab, "BM25", "BM25")])
        S[f"{lab}: on BM25, optimized on E5 − optimized on BM25"] = test(on_bm)
        S[f"{lab}: home advantage, (E5-opt − BM25-opt on E5) − (E5-opt − BM25-opt on BM25)"] = test(
            mean_of(c[(lab, "E5", "E5")]) - mean_of(c[(lab, "BM25", "E5")]) - on_bm)
        bad = set().union(*failed[(lab, "E5", "E5")], *failed[(lab, "BM25", "E5")])
        keep = np.array([i not in bad for i in range(N)])
        d = mean_of(c[(lab, "E5", "E5")]) - mean_of(c[(lab, "BM25", "E5")])
        S[f"{lab} primary without the {len(bad)} examples that failed in any of its 6 evaluations"] = {"mean": 100 * d[keep].mean()}
        S[f"{lab} primary without seed 0 in both arms"] = test(mean_of(c[(lab, "E5", "E5")], (1, 2)) - mean_of(c[(lab, "BM25", "E5")], (1, 2)))
    for lab, _, _ in PROGS:  # upper bound of a home run with failed test examples (lost requests among them)
        for s in range(3):
            f = failed[(lab, "E5", "E5")][s]
            if len(f) >= 10:
                hi = c[(lab, "E5", "E5")][s].copy()
                hi[f] = 1.0
                S[f"{lab} optimized on E5, seed {s} ({100 * c[(lab, 'E5', 'E5')][s].mean():.2f}): upper bound with its "
                  f"{len(f)} failed examples counted correct"] = {"mean": 100 * hi.mean()}
    J["sensitivity"] = S
    md += ["", "## 5. Sensitivity checks (not pre-registered; raw p)", "",
           "Comparisons on BM25 pair a stage 5 evaluation with a Table 1 run (different jobs, see the BM25 job shift above).", ""]
    for name, t in S.items():
        md.append(f"- {name}: " + (fmt(t) if "lo" in t else f"{t['mean']:.2f}" if "upper bound" in name else f"{t['mean']:+.2f}"))
    return "\n".join(md) + "\n", J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(RUN), action="append")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--runs", help="stage 5 run folders (default <repo>/results/retriever_transfer/stage5_runs)")
    ap.add_argument("--out", help="default <repo>/analysis/outputs/retriever_transfer")
    a = ap.parse_args()
    runs = a.runs or os.path.join(a.repo, "results/retriever_transfer/stage5_runs")
    out = a.out or os.path.join(a.repo, "analysis/outputs/retriever_transfer")
    if not os.path.isdir(runs):
        sys.exit(f"no stage 5 runs in {runs} (pass --runs ~/e5_runs/experiment_runs before they are packed)")
    os.makedirs(out, exist_ok=True)
    shift = bm25_job_shift(a.repo)
    for bench in a.bench or ("hover", "hotpot"):
        md, J = report(a.repo, runs, bench, shift)
        open(os.path.join(out, f"{bench}_2x2.md"), "w", encoding="utf-8").write(md)
        json.dump(J, open(os.path.join(out, f"{bench}_2x2.json"), "w", encoding="utf-8"), indent=1)
        print(md)


if __name__ == "__main__":
    main()
