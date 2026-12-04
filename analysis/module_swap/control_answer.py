"""
Plan 2.17 part B2: does a plain, hand-written answer instruction (B + C) give the HotpotQA
answer-module gain of GEPA's answer instruction (B + final_answer)?

Inputs: the score_variants.py outputs of the control job (B and B+C, seeds 0-2, server mode on our
copies of the GEPA caches), the plan 2.16 per-example scores (module_swap_scores.json.gz) for B and
B+final_answer, the gold answers and the B1 output (answer_format.json) for F1 next to F1.

Checks (stop if one fails): the control files are HotpotQA seeds 0-2 with B and B+C; score_variants'
own check passed (B gives its Table 1 score and every logged per-example score); B of the control
job = B of plan 2.16 for every example; B+C has the control text in final_answer and B's text in
the other modules.

x_i(V) = mean over the 3 seeds of the EM of program V on test example i.
H7: mean_i [x_i(B+final_answer) - x_i(B+C)] > 0, one-sided sign-flip test (10,000, random.Random(1)),
95 % bootstrap (10,000, random.Random(0)), alpha 0.05, one test.
r = (x(B+C) - x(B)) / (x(B+final_answer) - x(B)), bootstrap interval over the same resamples
(not defined if a resample has a denominator <= 0). Reading (fixed in plan 2.17): r >= 0.75 "a plain
format instruction gives most of the answer-module gain", r <= 0.25 "GEPA's answer instruction does
much more than a format hint", otherwise "part of it".
Lost requests (request errors that are not parse errors) count as wrong and are listed (dagger).

usage: python -I analysis/module_swap/control_answer.py --control F F F \
          --scores analysis/outputs/module_swap_scores.json.gz --gold analysis/outputs/replay_splits/hotpot_test.json \
          --b1 analysis/outputs/answer_format.json --instruction analysis/module_swap/control_answer_instruction.txt \
          --out-md analysis/outputs/control_answer.md --out-json analysis/outputs/control_answer.json
"""

import argparse
import gzip
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse import B, boot, seed_mean, signflip_greater  # noqa: E402
from answer_format import measures  # noqa: E402

SEEDS = [0, 1, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", nargs=3, required=True, help="control_hotpot_s{0,1,2}.json")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--b1", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    golds = [r["answer"] for r in json.load(open(args.gold, encoding="utf-8"))]
    text_c = open(args.instruction, encoding="utf-8").read().strip()
    old = {(r["seed"], r["program"]): r for r in json.load(gzip.open(args.scores, "rt", encoding="utf-8")) if r["task"] == "hotpot"}
    b1 = json.load(open(args.b1, encoding="utf-8"))

    runs, checks = {}, []
    for path in args.control:
        r = json.load(open(path, encoding="utf-8"))
        if r["task"] != "hotpot" or r["seed"] in runs or r["n_test"] != len(golds) or sorted(r["variants"]) != ["B", "B+C"]:
            sys.exit(f"{path}: not a control file of a new seed with B and B+C")
        runs[r["seed"]] = r
    if sorted(runs) != SEEDS:
        sys.exit(f"seeds {sorted(runs)}")
    for s in SEEDS:
        r = runs[s]
        for c in r["checks"]:
            checks.append({"check": f"seed {s}: {c['check']}", "ok": c["ok"]})
        b, bc = r["variants"]["B"], r["variants"]["B+C"]
        checks.append({"check": f"seed {s}: B per-example = B of plan 2.16", "ok": b["per_example"] == old[(s, "B")]["per_example"]})
        base = b["instructions"]
        want = {k: (text_c if k == "final_answer.predict" else v) for k, v in base.items()}
        checks.append({"check": f"seed {s}: B+C has the control text in final_answer and B's text elsewhere", "ok": bc["instructions"] == want})
    for c in checks:
        print(("OK  " if c["ok"] else "FAIL"), c["check"])
    if not all(c["ok"] for c in checks):
        sys.exit("a check failed: stop and find the cause (plan 2.17 B2)")

    lost = {s: sorted(int(i) for i, e in runs[s]["variants"]["B+C"]["errors"].items() if e != "ValueError") for s in SEEDS}
    parse = {s: sum(1 for e in runs[s]["variants"]["B+C"]["errors"].values() if e == "ValueError") for s in SEEDS}

    xb = seed_mean([runs[s]["variants"]["B"]["per_example"] for s in SEEDS])
    xf = seed_mean([old[(s, "B+final_answer")]["per_example"] for s in SEEDS])
    xc = seed_mean([runs[s]["variants"]["B+C"]["per_example"] for s in SEEDS])
    n = len(xb)

    d = [f - c for f, c in zip(xf, xc)]
    p = signflip_greater(d)
    ci = boot(d)
    h7 = {"mean": 100 * statistics.mean(d), "ci": [100 * ci[0], 100 * ci[1]], "p": p, "supported": p < 0.05}

    num, den = sum(c - b for c, b in zip(xc, xb)), sum(f - b for f, b in zip(xf, xb))
    r_hat = num / den if den > 0 else None
    rng = random.Random(0)
    rs, bad = [], 0
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        nu = sum(xc[i] - xb[i] for i in idx)
        de = sum(xf[i] - xb[i] for i in idx)
        if de <= 0:
            bad += 1
        else:
            rs.append(nu / de)
    rs.sort()
    r_ci = None if bad else [rs[int(0.025 * B) - 1], rs[int(0.975 * B) - 1]]
    if r_hat is None:
        reading = "not defined (no gain of B+final_answer over B)"
    elif r_hat >= 0.75:
        reading = "a plain format instruction gives most of the answer-module gain"
    elif r_hat <= 0.25:
        reading = "GEPA's answer instruction does much more than a format hint"
    else:
        reading = "part of it"

    # F1, contains and length of B+C, as in B1
    per = {s: measures([p.get("answer") if str(i) not in runs[s]["variants"]["B+C"]["errors"] else None
                        for i, p in enumerate(runs[s]["variants"]["B+C"]["predictions"])], golds) for s in SEEDS}
    f1 = seed_mean([[x["f1"] for x in per[s]] for s in SEEDS])
    co = seed_mean([[x["contains"] for x in per[s]] for s in SEEDS])
    words = [x["words"] for s in SEEDS for x in per[s] if x["words"] is not None]
    bc = {"em": 100 * statistics.mean(xc), "f1": 100 * statistics.mean(f1), "contains": 100 * statistics.mean(co),
          "mean_words": statistics.mean(words), "median_words": statistics.median(words)}

    res = {"checks": checks, "em": {"B": 100 * statistics.mean(xb), "B+final_answer": 100 * statistics.mean(xf), "B+C": 100 * statistics.mean(xc)},
           "per_seed": {s: {"B": 100 * statistics.mean(runs[s]["variants"]["B"]["per_example"]),
                            "B+final_answer": 100 * statistics.mean(old[(s, "B+final_answer")]["per_example"]),
                            "B+C": 100 * statistics.mean(runs[s]["variants"]["B+C"]["per_example"])} for s in SEEDS},
           "H7": h7, "r": r_hat, "r_ci": r_ci, "r_resamples_without_gain": bad, "reading": reading,
           "B+C": bc, "lost_requests": lost, "parse_errors": parse}

    md = ["# A plain answer instruction against GEPA's (plan 2.17 B2)", "",
          f"B + C = B with the hand-written instruction in final_answer: \"{text_c}\"", "",
          "| program | EM | F1 | gold answer inside the answer | mean words (median) |", "|---|---|---|---|---|"]
    for name in ["B", "B+final_answer"]:
        x = b1["programs"][name]
        md.append(f"| {name} | {res['em'][name]:.2f} | {x['f1']:.2f} | {x['contains']:.2f} | {x['mean_words']:.1f} ({x['median_words']:g}) |")
    md.append(f"| B+C | {bc['em']:.2f} | {bc['f1']:.2f} | {bc['contains']:.2f} | {bc['mean_words']:.1f} ({bc['median_words']:g}) |")
    md += ["", "Per seed (EM, %): " + "; ".join(f"seed {s}: B {v['B']:.2f}, B+final_answer {v['B+final_answer']:.2f}, B+C {v['B+C']:.2f}"
                                          for s, v in res["per_seed"].items()), "",
           f"H7 (B+final_answer > B+C): mean {h7['mean']:+.2f} points [{h7['ci'][0]:+.2f}, {h7['ci'][1]:+.2f}], "
           f"one-sided p = {h7['p']:.4f} -> {'supported' if h7['supported'] else 'not supported'} (alpha 0.05).", "",
           "Share of the answer-module gain that the plain instruction gives: r = "
           + ("-" if r_hat is None else f"{r_hat:.2f}") + " "
           + ("[interval not defined: " + str(bad) + " resamples without gain]" if r_ci is None else f"[{r_ci[0]:.2f}, {r_ci[1]:.2f}]")
           + f" -> {reading}.", "",
           "Lost requests of B+C (counted as wrong, dagger): " + (", ".join(f"seed {s}: {len(v)}" for s, v in lost.items() if v) or "none")
           + "; parse errors (wrong, as in every score): " + ", ".join(f"seed {s}: {v}" for s, v in parse.items()) + ".", ""]
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
