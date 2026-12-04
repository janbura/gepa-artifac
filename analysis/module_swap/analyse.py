"""
Analysis of the module swap, plan section 2.16. Written before any swapped program was scored.

Input: the final score files of score_variants.py, one per task and seed (for every variant the
server-mode result if the variant was run with the server, else the cache-mode result; the
caller passes the files in that order of preference, see --final).

Per test example i, x_i(V) = mean over the 3 seeds of the score of program V (0/1). For a module
GEPA did not change in a seed, B+m and G-m of that seed are B and G (plan 2.16).
g_i = x_i(G) - x_i(B).

Confirmatory (HotpotQA, Holm over the two, alpha 0.05):
  H6a  mean_i [x_i(B+final_answer) - x_i(B) - 0.5 g_i] > 0
  H6b  mean_i [x_i(G) - x_i(G-final_answer) - 0.5 g_i] > 0
  one-sided sign-flip test (10,000 sign vectors, random.Random(1)), 95 % percentile bootstrap
  over the examples (10,000 resamples, random.Random(0)), as in analysis/table1_paired.py.
Descriptive: every module's B+m - B and G - (G-m) with the same interval and the share of the
gain; sums of the single-module effects; per-hop recall per program; HotpotQA P(correct | both
gold passages found).

usage: python -I analysis/module_swap/analyse.py --splits analysis/outputs/replay_splits \
          --out-md ... --out-json ... FILE [FILE ...]
"""

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from hop_recall import normalize_text, title_of  # noqa: E402

B = 10000
MODULES = {
    "hotpot": ["create_query_hop2", "summarize1", "summarize2", "final_answer"],
    "hover": ["create_query_hop2", "create_query_hop3", "summarize1", "summarize2"],
}
HOVER_HOPS = [7, 7, 10]


def boot(diffs):
    rng = random.Random(0)
    n = len(diffs)
    means = []
    for _ in range(B):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * B) - 1], means[int(0.975 * B) - 1]


def signflip_greater(diffs):
    # one-sided: how often a random sign pattern gives a mean at least as large as the observed one
    rng = random.Random(1)
    n = len(diffs)
    nz = [x for x in diffs if x != 0]
    obs = sum(diffs) / n
    hits = 0
    for _ in range(B):
        t = sum(x if rng.random() < 0.5 else -x for x in nz) / n
        if t >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (B + 1)


def holm_adjust(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    m = len(p)
    adj = [0.0] * m
    top = 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (m - k) * p[i]))
        adj[i] = top
    return adj


def variant_scores(run, mod):
    # per-example scores of B+m and G-m in one seed, with the substitution for unchanged modules
    v = run["variants"]
    plus = v[f"B+{mod}"]["per_example"] if f"B+{mod}" in v else v["B"]["per_example"]
    minus = v[f"G-{mod}"]["per_example"] if f"G-{mod}" in v else v["G"]["per_example"]
    return plus, minus


def seed_mean(lists):
    return [statistics.mean(xs) for xs in zip(*lists)]


def recall_rows(task, run, vname, split):
    preds = run["variants"][vname]["predictions"]
    per = run["variants"][vname]["per_example"]
    rec_sum, n, both, both_ok, notboth, notboth_ok = None, 0, 0, 0, 0, 0
    for i, p in enumerate(preds):
        if task == "hotpot":
            if "hop1_docs" not in p:
                continue
            docs = [p["hop1_docs"], p["hop2_docs"]]
        else:
            if "retrieved_docs" not in p:
                continue
            rd = p["retrieved_docs"]
            docs = [rd[:7], rd[7:14], rd[14:]]
        gold = set(normalize_text(t) for t in split[i]["gold_titles"])
        cum, rec = set(), []
        for h in docs:
            cum |= set(normalize_text(title_of(c)) for c in h)
            rec.append(len(gold & cum) / len(gold))
        rec_sum = rec if rec_sum is None else [a + b for a, b in zip(rec_sum, rec)]
        n += 1
        if rec[-1] >= 1 - 1e-9:
            both += 1
            both_ok += per[i] >= 0.5
        else:
            notboth += 1
            notboth_ok += per[i] >= 0.5
    return {"n": n, "recall": [r / n for r in rec_sum] if n else None,
            "p_correct_all_found": both_ok / both if both else None,
            "p_correct_not_all_found": notboth_ok / notboth if notboth else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-files", nargs="+", required=True, help="step 1 outputs (B and G are taken from these)")
    ap.add_argument("--server-files", nargs="*", default=[], help="step 2 outputs (swap programs)")
    ap.add_argument("--step1", required=True, help="output json of check_step1.py; must say all_ok")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if not json.load(open(args.step1, encoding="utf-8"))["all_ok"]:
        sys.exit("step 1 rebuild check did not pass")
    runs = {}
    for f in args.cache_files:
        r = json.load(open(f, encoding="utf-8"))
        r["variants"] = {k: v for k, v in r["variants"].items() if k in ("B", "G")}
        r["checks"] = []          # checked by check_step1.py
        r["lost"] = {}
        runs.setdefault(r["task"], {})[r["seed"]] = r
    for f in args.server_files:
        r = json.load(open(f, encoding="utf-8"))
        base = runs[r["task"]][r["seed"]]
        for k, v in r["variants"].items():
            if k in ("B", "G"):
                continue
            if k in base["variants"]:
                sys.exit(f"{r['task']} seed {r['seed']}: {k} given twice")
            base["variants"][k] = v
            # a request error in server mode is a lost request (counts as wrong, marked with a dagger)
            lost = sorted(int(i) for i, e in v["errors"].items() if e != "ValueError")
            if lost:
                base["lost"][k] = lost
    for task in runs:
        for s, r in runs[task].items():
            for mod in r["modules_changed"]:
                short = mod.replace(".predict", "")
                for k in (f"B+{short}", f"G-{short}"):
                    if k not in r["variants"]:
                        sys.exit(f"{task} seed {s}: {k} has no server result")
    splits = {
        "hotpot": json.load(open(os.path.join(args.splits, "hotpot_test.json"), encoding="utf-8")),
        "hover": json.load(open(os.path.join(args.splits, "hover_test.json"), encoding="utf-8")),
    }

    res = {}
    md = ["# Module swap (plan 2.16)", ""]
    for task in ["hotpot", "hover"]:
        if task not in runs:
            continue
        seeds = sorted(runs[task])
        if seeds != [0, 1, 2]:
            sys.exit(f"{task}: seeds {seeds}, expected 0, 1, 2")
        for s in seeds:
            failed = [c for c in runs[task][s]["checks"] if not c["ok"]]
            if failed:
                sys.exit(f"{task} seed {s}: failed checks {failed}")
        B_ = seed_mean([runs[task][s]["variants"]["B"]["per_example"] for s in seeds])
        G_ = seed_mean([runs[task][s]["variants"]["G"]["per_example"] for s in seeds])
        g = [a - b for a, b in zip(G_, B_)]
        gain = statistics.mean(g)
        t = {"seeds": seeds, "B": 100 * statistics.mean(B_), "G": 100 * statistics.mean(G_), "gain": 100 * gain,
             "per_seed": {s: {k: 100 * statistics.mean(v["per_example"]) for k, v in runs[task][s]["variants"].items()} for s in seeds},
             "modules": {}}
        md += [f"## {task}", "",
               f"B {t['B']:.2f}, G {t['G']:.2f}, gain {t['gain']:.2f} points (mean over seeds {seeds}, 300 test examples).", "",
               "| module | changed in seeds | B+m | B+m - B [95 %] | share of gain | G-m | G - (G-m) [95 %] | share of gain |",
               "|---|---|---|---|---|---|---|---|"]
        sum_plus = sum_minus = 0.0
        for mod in MODULES[task]:
            changed = [s for s in seeds if mod in runs[task][s]["modules_changed"] or f"{mod}.predict" in runs[task][s]["modules_changed"]]
            plus = seed_mean([variant_scores(runs[task][s], mod)[0] for s in seeds])
            minus = seed_mean([variant_scores(runs[task][s], mod)[1] for s in seeds])
            e_plus = [a - b for a, b in zip(plus, B_)]
            e_minus = [a - b for a, b in zip(G_, minus)]
            mp, mm = statistics.mean(e_plus), statistics.mean(e_minus)
            sum_plus += mp
            sum_minus += mm
            cp, cm = boot(e_plus), boot(e_minus)
            t["modules"][mod] = {"changed_in_seeds": changed, "B+m": 100 * statistics.mean(plus), "effect_plus": 100 * mp,
                                 "ci_plus": [100 * cp[0], 100 * cp[1]], "share_plus": mp / gain if gain else None,
                                 "G-m": 100 * statistics.mean(minus), "effect_minus": 100 * mm,
                                 "ci_minus": [100 * cm[0], 100 * cm[1]], "share_minus": mm / gain if gain else None}
            md.append(f"| {mod} | {', '.join(map(str, changed)) or 'none'} | {100 * statistics.mean(plus):.2f} | {100 * mp:+.2f} [{100 * cp[0]:+.2f}, {100 * cp[1]:+.2f}] | "
                      f"{mp / gain:.2f} | {100 * statistics.mean(minus):.2f} | {100 * mm:+.2f} [{100 * cm[0]:+.2f}, {100 * cm[1]:+.2f}] | {mm / gain:.2f} |")
        t["sum_effect_plus"], t["sum_effect_minus"] = 100 * sum_plus, 100 * sum_minus
        md += ["", f"Sum of the single-module effects: B+m {100 * sum_plus:+.2f}, G-m {100 * sum_minus:+.2f}, against the full gain {100 * gain:+.2f}.", ""]

        # per-seed scores
        md += ["Per seed (test score, %):", ""]
        names = sorted({k for s in seeds for k in runs[task][s]["variants"]})
        md += ["| program | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
        for k in names:
            md.append(f"| {k} | " + " | ".join(f"{t['per_seed'][s][k]:.2f}" if k in t["per_seed"][s] else "=" + ("B" if k.startswith("B") else "G") for s in seeds) + " |")
        md.append("")
        lost = {f"seed {s} {k}": len(v) for s in seeds for k, v in runs[task][s]["lost"].items()}
        t["lost_requests"] = lost
        md += ["Lost requests in step 2 (examples counted as wrong, †): " + (", ".join(f"{k}: {n}" for k, n in lost.items()) or "none"), ""]

        # per-hop recall
        md += ["Per-hop recall (mean over the examples with a prediction, then over seeds):", ""]
        rows = {}
        for k in names:
            per_seed = []
            for s in seeds:
                src = k if k in runs[task][s]["variants"] else ("B" if k.startswith("B") else "G")
                per_seed.append(recall_rows(task, runs[task][s], src, splits[task]))
            rows[k] = {"recall": [statistics.mean(r["recall"][h] for r in per_seed) for h in range(len(per_seed[0]["recall"]))],
                       "p_correct_all_found": statistics.mean(r["p_correct_all_found"] for r in per_seed) if all(r["p_correct_all_found"] is not None for r in per_seed) else None,
                       "p_correct_not_all_found": statistics.mean(r["p_correct_not_all_found"] for r in per_seed) if all(r["p_correct_not_all_found"] is not None for r in per_seed) else None,
                       "n": [r["n"] for r in per_seed]}
        t["recall"] = rows
        hops = 2 if task == "hotpot" else 3
        head = " | ".join(f"hop {h + 1}" for h in range(hops))
        md += [f"| program | {head} | P(correct given all gold found) | P(correct otherwise) |", "|---|" + "---|" * (hops + 2)]
        for k, r in rows.items():
            pc = "-" if r["p_correct_all_found"] is None else f"{r['p_correct_all_found']:.3f}"
            pn = "-" if r["p_correct_not_all_found"] is None else f"{r['p_correct_not_all_found']:.3f}"
            md.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in r["recall"]) + f" | {pc} | {pn} |")
        md.append("")

        if task == "hotpot":
            plus, minus = [seed_mean([variant_scores(runs[task][s], "final_answer")[j] for s in seeds]) for j in (0, 1)]
            d_a = [p - b - 0.5 * gi for p, b, gi in zip(plus, B_, g)]
            d_b = [gg - m - 0.5 * gi for gg, m, gi in zip(G_, minus, g)]
            pa, pb = signflip_greater(d_a), signflip_greater(d_b)
            adj = holm_adjust([pa, pb])
            ca, cb = boot(d_a), boot(d_b)
            t["H6a"] = {"mean": 100 * statistics.mean(d_a), "ci": [100 * ca[0], 100 * ca[1]], "p": pa, "p_holm": adj[0], "supported": adj[0] < 0.05}
            t["H6b"] = {"mean": 100 * statistics.mean(d_b), "ci": [100 * cb[0], 100 * cb[1]], "p": pb, "p_holm": adj[1], "supported": adj[1] < 0.05}
            md += ["Confirmatory tests (points; one-sided sign-flip, Holm over the two):", "",
                   "| hypothesis | mean | 95 % interval | p | p (Holm) | supported |", "|---|---|---|---|---|---|"]
            for h in ["H6a", "H6b"]:
                x = t[h]
                md.append(f"| {h} | {x['mean']:+.2f} | [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] | {x['p']:.4f} | {x['p_holm']:.4f} | {'yes' if x['supported'] else 'no'} |")
            md.append("")
        res[task] = t

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
