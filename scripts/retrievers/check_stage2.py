"""After the stage 2 job (Retriever_Extension_Plan.md): checks C9-C11 and the first result.

  .venv/bin/python -m scripts.retrievers.check_stage2 [--bench hover|hotpot] [--dir results/retriever_transfer/<bench>]

Reads every <label>/summary.json under --dir and prints, as markdown:
  - one row per evaluation: score, failed examples, examples with too few search calls,
    retrievers seen in the search log, run time (C9 for the smoke test, completeness for C10);
  - C11: the Baseline on BM25 against Table 1's three Baseline scores;
  - the first result: GEPA's gain over the Baseline on BM25 (both from Table 1) next to the gain of
    the same BM25-optimized programs on dense (over the mean of the dense Baselines); the same for
    MIPROv2. Paired tests and recall per hop are stage 3 (analysis/retriever_transfer.py).
Exits 1 if an evaluation is incomplete (failed examples or missing search calls are reported, not fatal).
"""
import argparse
import glob
import json
import os
import statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T1 = os.path.join(REPO, "results/table1_h100/seed_{}/{}_{}_qwen3-8b/evaluation_results/evaluation_result.txt")
RUN = {"hover": "hoverBench_HoverMultiHop", "hotpot": "HotpotQABench_HotpotMultiHop"}
SE_300 = 2.8  # binomial standard error in points for p about 0.4 and n = 300


def table1(opt, seed, bench):
    with open(T1.format(seed, RUN[bench], opt)) as f:
        f.readline()
        return float(f.readline().split(",")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(RUN), default="hover")
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()
    args.dir = args.dir or os.path.join(REPO, "results/retriever_transfer", args.bench)
    rows = {}
    for p in sorted(glob.glob(os.path.join(args.dir, "*", "summary.json"))):
        rows[os.path.basename(os.path.dirname(p))] = json.load(open(p))
    if not rows:
        raise SystemExit(f"no summary.json under {args.dir}")
    incomplete = [os.path.basename(d) for d in glob.glob(os.path.join(args.dir, "*")) if os.path.isdir(d) and os.path.basename(d) not in rows]

    print("| evaluation | retriever | score | examples | failed | too few searches | retrievers in log | eval time |")
    print("|---|---|---|---|---|---|---|---|")
    for label, s in rows.items():
        print(f"| {label} | {s['retriever']} | {s['score']:.2f} | {s['n_examples']} | {s['n_failed']} | "
              f"{s['examples_with_too_few_searches']} | {','.join(s['retrievers_in_log'])} | {s['eval_s'] // 60} min |")
    if incomplete:
        print(f"\nfolders without summary.json (evaluation did not finish): {', '.join(incomplete)}")

    base_t1 = [table1("Baseline", s, args.bench) for s in range(3)]
    cal = rows.get("Baseline_r1_bm25")
    if cal:
        lo, hi = min(base_t1) - SE_300, max(base_t1) + SE_300
        ok = lo <= cal["score"] <= hi
        print(f"\nC11 calibration: Baseline on BM25 {cal['score']:.2f}; Table 1 {base_t1}; "
              f"inside {lo:.2f}-{hi:.2f}: {'pass' if ok else 'FAIL'}")

    dense_base = [rows[k]["score"] for k in ("Baseline_r1_e5", "Baseline_r2_e5", "Baseline_r3_e5") if k in rows]
    if dense_base:
        mb = st.mean(dense_base)
        print(f"\nBaseline on dense: {dense_base} (mean {mb:.2f}); on BM25 (Table 1): {base_t1} (mean {st.mean(base_t1):.2f})")
        print("\n| optimizer | seed | on BM25 (Table 1) | gain on BM25 | on dense | gain on dense | gain kept |")
        print("|---|---|---|---|---|---|---|")
        for opt, lab in (("GEPA", "GEPA"), ("MIPROv2-Heavy", "MIPROv2")):
            gb, gd = [], []
            for s in range(3):
                r = rows.get(f"{lab}_s{s}_e5")
                if not r:
                    continue
                t1 = table1(opt, s, args.bench)
                g_bm25, g_dense = t1 - base_t1[s], r["score"] - mb
                gb.append(g_bm25)
                gd.append(g_dense)
                kept = f"{100 * g_dense / g_bm25:.0f} %" if g_bm25 > 0 else "n/a"
                print(f"| {lab} | {s} | {t1:.2f} | {g_bm25:+.2f} | {r['score']:.2f} | {g_dense:+.2f} | {kept} |")
            if gb:
                print(f"| {lab} | mean | | {st.mean(gb):+.2f} | | {st.mean(gd):+.2f} | "
                      f"{100 * st.mean(gd) / st.mean(gb):.0f} % |" if st.mean(gb) > 0 else "")
    bad = [k for k, s in rows.items() if s["n_failed"] or s["examples_with_too_few_searches"]]
    if bad:
        print(f"\nwith failed examples or too few search calls (reported, not fatal): {', '.join(bad)}")
    if incomplete:
        print(f"\nincomplete evaluations: {', '.join(incomplete)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
