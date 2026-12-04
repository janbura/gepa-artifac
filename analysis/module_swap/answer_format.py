"""
Plan 2.17 part B1: is the HotpotQA answer-module gain of plan 2.16 answer format?

No model is run. Inputs are the answers that score_variants.py saved in plan 2.16 (step 1 files for
B and G, step 2 files for the swap programs) and the gold answers of the test split.

- Exact match (EM) is recomputed with DSPy's own rule (dspy answer_exact_match: unicode NFD, lower
  case, punctuation and a/an/the removed, spaces collapsed) and must equal the saved score of every
  example that did not raise. Otherwise the script stops.
- F1 and "contains" use the normalisation of the official HotpotQA script (the same without NFD);
  F1 with its yes/no rule. "contains" = the normalised gold answer is a run of words of the
  normalised answer. Answer length = words of the answer as written.
- An example that raised has no answer: EM 0 and F1 0 (as in the score), not counted for the length.
- F1 effect of final_answer both ways (B+final_answer - B, G - (G-final_answer)), seed means per
  example, 95 % bootstrap as in analysis/module_swap/analyse.py.
- B -> B+final_answer per example and seed: wrong -> right split into format fixes (B's answer
  already contained the gold answer) and content fixes, and right -> wrong.
  Format share = format fixes / all wrong -> right; >= 0.5 "mostly answer format".

usage: python -I analysis/module_swap/answer_format.py --step1 F F F --step2 F F F \
          --scores analysis/outputs/module_swap_scores.json.gz \
          --gold analysis/outputs/replay_splits/hotpot_test.json \
          --out-md analysis/outputs/answer_format.md --out-json analysis/outputs/answer_format.json
"""

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import statistics
import string
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse import boot, seed_mean  # noqa: E402  (the 2.16 bootstrap)

PROGRAMS = ["B", "G", "B+final_answer", "G-final_answer"]


def load(path):
    raw = open(path, "rb").read()
    body = gzip.decompress(raw) if path.endswith(".gz") else raw
    return json.loads(body), hashlib.md5(body).hexdigest()


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def norm_official(s):
    return _norm(s)


def norm_dspy(s):
    return _norm(unicodedata.normalize("NFD", s))


def em_dspy(pred, gold):
    return float(norm_dspy(pred) == norm_dspy(gold))


def f1_official(pred, gold):
    p, g = norm_official(pred), norm_official(gold)
    if p in ["yes", "no", "noanswer"] and p != g:
        return 0.0
    if g in ["yes", "no", "noanswer"] and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def contains(pred, gold):
    p, g = norm_official(pred).split(), norm_official(gold).split()
    if not g:
        return False
    return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))


def measures(answers, golds):
    # per example: em, f1, contains, words (None if the example raised)
    out = []
    for a, gold in zip(answers, golds):
        if a is None:
            out.append({"f1": 0.0, "contains": 0.0, "words": None})
        else:
            out.append({"f1": f1_official(a, gold), "contains": float(contains(a, gold)), "words": len(a.split())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step1", nargs=3, required=True, help="step1_cache_hotpot_s{0,1,2}.json")
    ap.add_argument("--step2", nargs=3, required=True, help="step2_server_hotpot_s{0,1,2}.json[.gz]")
    ap.add_argument("--scores", required=True, help="module_swap_scores.json.gz of plan 2.16 (for the file check)")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    golds = [r["answer"] for r in json.load(open(args.gold, encoding="utf-8"))]
    used = {(r["task"], r["seed"], r["source"]): r["source_md5"]
            for r in json.load(gzip.open(args.scores, "rt", encoding="utf-8"))}

    # answers, saved scores and errors per seed and program
    data = {}
    checks = []
    for path in args.step1 + args.step2:
        run, md5 = load(path)
        s = run["seed"]
        src = os.path.basename(path).replace(".gz", "")
        checks.append({"check": f"{src} is the file plan 2.16 used", "ok": used.get(("hotpot", s, src)) == md5})
        if run["task"] != "hotpot" or run["n_test"] != len(golds):
            sys.exit(f"{path}: not a HotpotQA file of {len(golds)} test examples")
        # B and G from step 1 (cache mode), the swap programs from step 2 (server mode), as in plan 2.16
        wanted = ("B", "G") if path in args.step1 else ("B+final_answer", "G-final_answer")
        for name, v in run["variants"].items():
            if name not in wanted:
                continue
            if (s, name) in data:
                sys.exit(f"seed {s} {name} given twice")
            answers = [p.get("answer") if str(i) not in v["errors"] else None for i, p in enumerate(v["predictions"])]
            data[(s, name)] = {"answers": answers, "saved": v["per_example"], "errors": v["errors"]}
    seeds = [0, 1, 2]
    for s in seeds:
        for name in PROGRAMS:
            if (s, name) not in data:
                sys.exit(f"seed {s}: {name} missing")

    # check: EM from the saved answers = saved score for every example that did not raise
    bad = []
    for (s, name), d in data.items():
        for i, (a, sc) in enumerate(zip(d["answers"], d["saved"])):
            if a is None:
                if sc != 0.0:
                    bad.append((s, name, i, "raised but score", sc))
            elif em_dspy(a, golds[i]) != sc:
                bad.append((s, name, i, a[:80], sc))
    checks.append({"check": "EM recomputed from the saved answers equals the saved score (examples that did not raise)",
                   "ok": not bad, "mismatches": bad[:20], "n_mismatches": len(bad)})
    for c in checks:
        print(("OK  " if c["ok"] else "FAIL"), c["check"], c.get("n_mismatches", ""))
    if not all(c["ok"] for c in checks):
        sys.exit("a check failed: stop and find the cause (plan 2.17 B1)")

    per = {k: measures(d["answers"], golds) for k, d in data.items()}
    res = {"checks": checks, "programs": {}, "raised": {f"seed {s} {n}": len(data[(s, n)]["errors"]) for s, n in data}}
    for name in PROGRAMS:
        em = seed_mean([data[(s, name)]["saved"] for s in seeds])
        f1 = seed_mean([[x["f1"] for x in per[(s, name)]] for s in seeds])
        co = seed_mean([[x["contains"] for x in per[(s, name)]] for s in seeds])
        words = [x["words"] for s in seeds for x in per[(s, name)] if x["words"] is not None]
        res["programs"][name] = {"em": 100 * statistics.mean(em), "f1": 100 * statistics.mean(f1),
                                 "contains": 100 * statistics.mean(co), "mean_words": statistics.mean(words),
                                 "median_words": statistics.median(words), "answers": len(words),
                                 "_em": em, "_f1": f1}

    # effects of GEPA's answer instruction, EM and F1, both ways
    P = res["programs"]
    effects = {}
    for label, hi, lo in [("B+final_answer - B", "B+final_answer", "B"), ("G - (G-final_answer)", "G", "G-final_answer")]:
        for m in ["em", "f1"]:
            d = [a - b for a, b in zip(P[hi]["_" + m], P[lo]["_" + m])]
            ci = boot(d)
            effects[f"{label} {m}"] = {"mean": 100 * statistics.mean(d), "ci": [100 * ci[0], 100 * ci[1]]}

    # B -> B+final_answer per example and seed
    t = collections.Counter()
    for s in seeds:
        b, f = data[(s, "B")], data[(s, "B+final_answer")]
        for i in range(len(golds)):
            before, after = b["saved"][i], f["saved"][i]
            if before == 0 and after == 1:
                had = b["answers"][i] is not None and contains(b["answers"][i], golds[i])
                t["format fix" if had else "content fix"] += 1
            elif before == 1 and after == 0:
                t["right -> wrong"] += 1
            elif before == 1:
                t["right -> right"] += 1
            else:
                t["wrong -> wrong"] += 1
    wr = t["format fix"] + t["content fix"]
    share = t["format fix"] / wr if wr else None
    res["transitions_B_to_B+final_answer"] = dict(t)
    res["format_share"] = share
    res["reading"] = None if share is None else ("mostly answer format" if share >= 0.5 else "mostly content")
    res["effects"] = effects
    for name in PROGRAMS:
        P[name].pop("_em")
        P[name].pop("_f1")

    md = ["# Is the HotpotQA answer-module gain answer format? (plan 2.17 B1)", "",
          "Saved answers of plan 2.16 (300 test examples x 3 seeds); EM recomputed = saved score for every example.", "",
          "| program | EM | F1 | gold answer inside the answer | mean words (median) |", "|---|---|---|---|---|"]
    for name in PROGRAMS:
        x = P[name]
        md.append(f"| {name} | {x['em']:.2f} | {x['f1']:.2f} | {x['contains']:.2f} | {x['mean_words']:.1f} ({x['median_words']:g}) |")
    md += ["", "Effect of GEPA's answer instruction (points, mean over examples of the seed means, 95 % bootstrap):", "",
           "| comparison | EM | F1 |", "|---|---|---|"]
    for label in ["B+final_answer - B", "G - (G-final_answer)"]:
        e, f = effects[f"{label} em"], effects[f"{label} f1"]
        md.append(f"| {label} | {e['mean']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}] | {f['mean']:+.2f} [{f['ci'][0]:+.2f}, {f['ci'][1]:+.2f}] |")
    md += ["", f"B -> B+final_answer, per example and seed (900): wrong -> right {wr} "
           f"(format fixes {t['format fix']}, content fixes {t['content fix']}), right -> wrong {t['right -> wrong']}, "
           f"right -> right {t['right -> right']}, wrong -> wrong {t['wrong -> wrong']}.", "",
           f"Format share = {t['format fix']} / {wr} = " + ("-" if share is None else f"{share:.3f}") + f" -> {res['reading']} (rule fixed in plan 2.17: >= 0.5 mostly answer format).", ""]
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
