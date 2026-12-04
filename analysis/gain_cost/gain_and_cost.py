"""
Plan 2.17 part C, no model is run:
  C1  is MIPROv2's HotpotQA gain answer format? (B1's measures on the Table 1 answers)
  C2  what each gain is made of, on all five benchmarks: points won and lost per test unit,
      and the share of usable answers
  C3  gain against the optimization tokens of part A

usage (repo root):
  python -I analysis/gain_cost/gain_and_cost.py --runs results/table1_h100 \
      --tokens analysis/outputs/token_accounting.json \
      --gold analysis/outputs/replay_splits/hotpot_test.json \
      --out-md analysis/outputs/gain_and_cost.md --out-json analysis/outputs/gain_and_cost.json

--allow-missing, --methods and --seeds are only for trying the script on other runs (missing runs are skipped).
Reading the test logs follows plan 2.13 (analysis/table1_paired.py): the first line of an example in
step order counts, an example without a line scores 0, an AIME problem is the mean of its first 5 tries.
"""

import argparse
import collections
import gzip
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "module_swap"))
from answer_format import em_dspy, measures, contains  # noqa: E402  (the rules of B1)

BENCHES = ["HotpotQA", "HoVer", "IFBench", "AIME", "LiveBench"]
METHODS = ["Baseline", "MIPROv2-Heavy", "GEPA", "GEPA-MERGE"]
NAME = {"Baseline": "Baseline", "MIPROv2-Heavy": "MIPROv2", "GEPA": "GEPA", "GEPA-MERGE": "GEPA+Merge"}
FOLDER = {"HotpotQA": "HotpotQABench_HotpotMultiHop", "HoVer": "hoverBench_HoverMultiHop",
          "IFBench": "IFBench_IFBenchCoT2StageProgram", "AIME": "AIMEBench_CoT", "LiveBench": "LiveBenchMathBench_CoT"}
UNITS = {"HotpotQA": 300, "HoVer": 300, "IFBench": 294, "AIME": 30, "LiveBench": 126}
TRIES = 5  # AIME asks every problem 5 times, the 5 copies share one index
SEEDS = (0, 1, 2)
STAMP = re.compile(r"^\d{4}/\d\d/\d\d \d\d:\d\d:\d\d ")
EXC = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exceeded\w*))(?::\s*(.*))?$")


def open_text(path):
    if os.path.exists(path):
        return open(path, encoding="utf-8", errors="replace")
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", encoding="utf-8", errors="replace")
    return None


def read_run(run, bench):
    """per unit: score (0..1), usable tries, and the answer of the first line (HotpotQA)"""
    fh = open_text(os.path.join(run, "metric_logs", "test.jsonl"))
    if fh is None:
        sys.exit("no test log in " + run)
    rows = []
    for line in fh:
        if line.strip():
            r = json.loads(line)
            v = r["metric_output"]
            pred = r.get("prediction") or {}
            rows.append((r["step_counter"], r["idx_in_split"], 0.0 if v is None else float(v), pred.get("answer")))
    fh.close()
    rows.sort(key=lambda x: x[0])  # step order
    per = collections.defaultdict(list)
    for step, idx, v, ans in rows:
        if idx < 0 or idx >= UNITS[bench]:
            sys.exit(f"index {idx} out of range in {run}")
        per[idx].append((v, ans))
    n = UNITS[bench]
    if bench == "AIME":
        score = [sum(v for v, _ in per[u][:TRIES]) / TRIES for u in range(n)]
        usable = [min(len(per[u]), TRIES) for u in range(n)]
        answers = None
    else:
        score = [per[u][0][0] if per[u] else 0.0 for u in range(n)]
        usable = [1 if per[u] else 0 for u in range(n)]
        answers = [per[u][0][1] if per[u] else None for u in range(n)]
    reported = float(open(os.path.join(run, "evaluation_results", "evaluation_result.txt")).read().splitlines()[1].split(",")[0])
    return {"score": score, "usable": usable, "answers": answers, "lines": rows, "reported": reported}


MISSING = "an output field is missing (Expected ... but got ...)"


def error_kinds(run):
    """count the 'Error for Example' blocks of a run log by kind: a block that has DSPy's
    'Expected ... but got ...' anywhere counts as a missing output field, any other block by the
    class of its last exception line"""
    fh = open_text(os.path.join(run, "run_log_stderr.txt"))
    if fh is None:
        return None
    kinds = collections.Counter()
    block = None  # [missing field seen, last exception class]

    def close(bl):
        kinds[MISSING if bl[0] else (bl[1] or "no exception line found")] += 1

    for line in fh:
        line = line.rstrip("\n")
        if "Error for Example(" in line:
            if block is not None:
                close(block)
            block = [False, None]
            continue
        if block is None:
            continue
        if STAMP.match(line):
            close(block)
            block = None
            continue
        m = EXC.match(line)
        if m:
            msg = m.group(2) or ""
            if "Expected" in msg and "but got" in msg:
                block[0] = True
            block[1] = m.group(1).split(".")[-1]
    if block is not None:
        close(block)
    fh.close()
    return dict(kinds)


def mean_units(D, bench, method, seeds):
    return [statistics.mean(D[(bench, method, s)]["score"][u] for s in seeds) for u in range(UNITS[bench])]


def usable_share(d, bench):
    return sum(d["usable"]) / (UNITS[bench] * (TRIES if bench == "AIME" else 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    if args.methods[0] != "Baseline":
        sys.exit("--methods must start with Baseline")
    methods, seeds = args.methods, tuple(args.seeds)
    others = methods[1:]

    # load every run, check 1: it rebuilds to its reported score
    D = {}
    checks = []
    worst = 0.0
    for b in BENCHES:
        for m in methods:
            for s in seeds:
                run = os.path.join(args.runs, f"seed_{s}", f"{FOLDER[b]}_{m}_qwen3-8b")
                if not os.path.isdir(run):
                    if args.allow_missing:
                        continue
                    sys.exit("missing run " + run)
                d = read_run(run, b)
                gap = abs(100 * statistics.mean(d["score"]) - d["reported"])
                worst = max(worst, gap)
                if gap > 0.005 + 1e-9:
                    sys.exit(f"check 1 failed: {run} rebuilds to {100 * statistics.mean(d['score']):.4f}, reported {d['reported']:.2f}")
                d["run"] = run
                D[(b, m, s)] = d
    checks.append({"check": "1: every run rebuilds to its reported score (within 0.005 points)", "ok": True,
                   "runs": len(D), "largest_gap": worst})

    # check 2: HotpotQA exact match from every logged answer = logged score
    golds = [r["answer"] for r in json.load(open(args.gold, encoding="utf-8"))]
    if len(golds) != UNITS["HotpotQA"]:
        sys.exit("gold file does not have 300 answers")
    bad, n_lines = [], 0
    for (b, m, s), d in D.items():
        if b != "HotpotQA":
            continue
        for step, idx, v, ans in d["lines"]:
            n_lines += 1
            if ans is None or em_dspy(ans, golds[idx]) != v:
                bad.append([NAME[m], s, idx, (ans or "")[:60], v])
    checks.append({"check": "2: HotpotQA exact match recomputed from every logged answer equals the logged score",
                   "ok": not bad, "lines": n_lines, "mismatches": bad[:20], "n_mismatches": len(bad)})
    for c in checks:
        print(("OK  " if c["ok"] else "FAIL"), c["check"], c.get("n_mismatches", ""))
    if not all(c["ok"] for c in checks):
        sys.exit("a check failed: stop and find the cause (plan 2.17 part C)")

    res = {"checks": checks, "C1": {}, "C2": {}, "C3": {}, "usable_runs": {}, "baseline_errors": {}}
    md = ["# Gain and cost on all five benchmarks (plan 2.17 part C)", "",
          f"Checks: all {len(D)} runs rebuild to their reported score (largest gap {worst:.4f} points); "
          f"HotpotQA exact match recomputed = logged score for all {n_lines} logged answers.", ""]

    # C1: HotpotQA answer format for every method
    if all(("HotpotQA", m, s) in D for m in methods for s in seeds):
        C1 = res["C1"]
        C1["programs"], C1["transitions"], C1["format_share"], C1["reading"], C1["words"] = {}, {}, {}, {}, {}
        md += ["## C1: HotpotQA, right content or right form?", "",
               "| program | EM | F1 | gold answer inside the answer | words, mean (median) |", "|---|---|---|---|---|"]
        for m in methods:
            per = {s: measures(D[("HotpotQA", m, s)]["answers"], golds) for s in seeds}
            em = statistics.mean(statistics.mean(D[("HotpotQA", m, s)]["score"]) for s in seeds)
            f1 = statistics.mean(statistics.mean(x["f1"] for x in per[s]) for s in seeds)
            co = statistics.mean(statistics.mean(x["contains"] for x in per[s]) for s in seeds)
            words = [x["words"] for s in seeds for x in per[s] if x["words"] is not None]
            C1["programs"][NAME[m]] = {"em": 100 * em, "f1": 100 * f1, "contains": 100 * co,
                                       "mean_words": statistics.mean(words), "median_words": statistics.median(words),
                                       "answers": len(words)}
            C1["words"][NAME[m]] = dict(sorted(collections.Counter(min(w, 30) for w in words).items()))
            x = C1["programs"][NAME[m]]
            md.append(f"| {NAME[m]} | {x['em']:.2f} | {x['f1']:.2f} | {x['contains']:.2f} | {x['mean_words']:.1f} ({x['median_words']:g}) |")
        md += ["", "From the Baseline run to the method's run of the same seed (300 examples x 3 seeds):", "",
               "| method | wrong -> right | of which format fixes | content fixes | right -> wrong | format share | reading |",
               "|---|---|---|---|---|---|---|"]
        for m in others:
            t = collections.Counter()
            for s in seeds:
                base, new = D[("HotpotQA", "Baseline", s)], D[("HotpotQA", m, s)]
                for i in range(UNITS["HotpotQA"]):
                    before, after = base["score"][i], new["score"][i]
                    if before == 0 and after == 1:
                        had = base["answers"][i] is not None and contains(base["answers"][i], golds[i])
                        t["format fix" if had else "content fix"] += 1
                    elif before == 1 and after == 0:
                        t["right -> wrong"] += 1
                    elif before == 1:
                        t["right -> right"] += 1
                    else:
                        t["wrong -> wrong"] += 1
            wr = t["format fix"] + t["content fix"]
            share = t["format fix"] / wr if wr else None
            reading = None if share is None else ("mostly answer format" if share >= 0.5 else "mostly content")
            C1["transitions"][NAME[m]] = dict(t)
            C1["format_share"][NAME[m]] = share
            C1["reading"][NAME[m]] = reading
            md.append(f"| {NAME[m]} | {wr} | {t['format fix']} | {t['content fix']} | {t['right -> wrong']} | "
                      + ("-" if share is None else f"{share:.3f}") + f" | {reading} |")
        md += ["", "Format fix = the Baseline answer of that seed already contained the gold answer. "
               "Reading fixed in plan 2.17 (as B1): format share >= 0.5 means mostly answer format.", ""]

    # C2: points won and lost per unit, and usable answers
    md += ["## C2: what each gain is made of", "",
           "Units and seed means as in plan 2.13 (AIME: a problem, the mean of its 5 tries). Won = points from units that "
           "got better, lost = points from units that got worse; won + lost = the difference in Table 1.", "",
           "| benchmark | method | difference | won | lost | units better / worse (of n) |", "|---|---|---|---|---|---|"]
    for b in BENCHES:
        if not all((b, m, s) in D for m in methods for s in seeds):
            continue
        res["C2"][b] = {}
        base = mean_units(D, b, "Baseline", seeds)
        n = UNITS[b]
        for m in others:
            x = mean_units(D, b, m, seeds)
            d = [xi - bi for xi, bi in zip(x, base)]
            won = 100 * sum(v for v in d if v > 0) / n
            lost = 100 * sum(v for v in d if v < 0) / n
            diff = 100 * statistics.mean(d)
            if abs(won + lost - diff) > 1e-9:
                sys.exit("won + lost is not the difference")
            res["C2"][b][NAME[m]] = {"difference": diff, "won": won, "lost": lost, "n_units": n,
                                    "units_better": sum(1 for v in d if v > 0), "units_worse": sum(1 for v in d if v < 0)}
            r = res["C2"][b][NAME[m]]
            md.append(f"| {b} | {NAME[m]} | {diff:+.2f} | +{won:.2f} | {lost:.2f} | {r['units_better']} / {r['units_worse']} ({n}) |")

    md += ["", "Usable answers: an example (AIME: a try) with a line in the test log; without one the program raised and "
           "the example scores 0. u = usable share, a = mean score of the usable answers (means over 3 seeds), score = u x a. "
           "The difference to the Baseline = usable part (u1 - u0)(a0 + a1)/2 + answer part (a1 - a0)(u0 + u1)/2.", "",
           "| benchmark | method | not usable (%) | score of usable answers | difference | usable part | answer part |",
           "|---|---|---|---|---|---|---|"]
    for b in BENCHES:
        if b not in res["C2"]:
            continue
        ua = {}
        for m in methods:
            us = [usable_share(D[(b, m, s)], b) for s in seeds]
            sc = [statistics.mean(D[(b, m, s)]["score"]) for s in seeds]
            u, sm = statistics.mean(us), statistics.mean(sc)
            ua[m] = (u, sm / u, sm)
            for s, uu in zip(seeds, us):
                res["usable_runs"][f"{b} {NAME[m]} seed {s}"] = uu
        u0, a0, s0 = ua["Baseline"]
        md.append(f"| {b} | Baseline | {100 * (1 - u0):.1f} | {100 * a0:.2f} | | | |")
        res["C2"][b]["Baseline"] = {"not_usable": 100 * (1 - u0), "score_of_usable": 100 * a0}
        for m in others:
            u1, a1, s1 = ua[m]
            up = 100 * (u1 - u0) * (a0 + a1) / 2
            apart = 100 * (a1 - a0) * (u0 + u1) / 2
            if abs(up + apart - 100 * (s1 - s0)) > 1e-9:
                sys.exit("the split does not add up")
            res["C2"][b][NAME[m]].update({"not_usable": 100 * (1 - u1), "score_of_usable": 100 * a1,
                                         "usable_part": up, "answer_part": apart})
            md.append(f"| {b} | {NAME[m]} | {100 * (1 - u1):.1f} | {100 * a1:.2f} | {100 * (s1 - s0):+.2f} | {up:+.2f} | {apart:+.2f} |")

    md += ["", "Error messages in the Baseline run logs (only the test set runs there), by kind; failed = examples "
           "(AIME: tries) without a line in the test log:", "", "| benchmark | seed | failed | error blocks by kind |", "|---|---|---|---|"]
    for b in BENCHES:
        for s in seeds:
            d = D.get((b, "Baseline", s))
            if d is None:
                continue
            k = error_kinds(d["run"])
            failed = UNITS[b] * (TRIES if b == "AIME" else 1) - sum(d["usable"])
            res["baseline_errors"][f"{b} seed {s}"] = {"failed": failed, "kinds": k}
            md.append(f"| {b} | {s} | {failed} | " + ("no run log" if k is None else
                      "; ".join(f"{kk}: {vv}" for kk, vv in sorted(k.items(), key=lambda z: -z[1]))) + " |")

    # C3: gain against optimization tokens
    tok = json.load(open(args.tokens, encoding="utf-8"))
    T2 = {(r["bench"], r["seed"]): r for r in tok["T2"]}
    md += ["", "## C3: gain against the optimization tokens of part A", "",
           "Gain of a run = its test score - the mean of the 3 Baseline runs. Tokens: MIPROv2 run; a GEPA or GEPA+Merge run = "
           "its pair job / 2 (the two share one value).", "",
           "| benchmark | method | gain per seed | mean gain | tokens per run (M), mean | points per million tokens |",
           "|---|---|---|---|---|---|"]
    for b in BENCHES:
        if not all((b, m, s) in D for m in methods for s in seeds) or not all((b, s) in T2 for s in seeds):
            continue
        base = statistics.mean(D[(b, "Baseline", s)]["reported"] for s in seeds)
        res["C3"][b] = {"baseline_mean": base}
        for m in others:
            gains = [D[(b, m, s)]["reported"] - base for s in seeds]
            if m == "MIPROv2-Heavy":
                toks = [(T2[(b, s)]["mipro_input"] + T2[(b, s)]["mipro_output"]) / 1e6 for s in seeds]
            else:
                toks = [(T2[(b, s)]["gepa_run_input"] + T2[(b, s)]["gepa_run_output"]) / 1e6 for s in seeds]
            g, t = statistics.mean(gains), statistics.mean(toks)
            res["C3"][b][NAME[m]] = {"gains": gains, "tokens_M": toks, "mean_gain": g, "mean_tokens_M": t,
                                    "points_per_M": g / t}
            md.append(f"| {b} | {NAME[m]} | " + ", ".join(f"{x:+.2f}" for x in gains)
                      + f" | {g:+.2f} | {t:.1f} | {g / t:+.3f} |")

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
