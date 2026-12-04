"""Q5 of REPRODUCTION_PLAN.md section 2.15: per-hop gold-document recall on the HotpotQA and HoVer
test sets, from the logged retrieved passages (metric_logs/test.jsonl) and the rebuilt test splits.

For every run of the two tasks (Baseline, MIPROv2, GEPA, GEPA+Merge, SelectBestCandidate, BeamSearch;
our three seeds and the authors' seed 0 with both models):
  1. verification: the logged metric_output of every test record must equal the metric recomputed
     from the logged prediction and the rebuilt gold data (HotpotQA: exact match of the answer as in
     the artifact; HoVer: gold titles subset of retrieved titles). A run with any disagreement is
     excluded and listed.
  2. recall after hop h = |gold titles among the passages of hops 1..h| / |gold titles| (HotpotQA
     hops 1, 2 with 7 passages each; HoVer hops 1, 2, 3 with 7 + 7 + 10 passages, in that order in
     retrieved_docs); "all found" = every gold title retrieved by the end.
  3. HotpotQA: the split of test questions into all-found x answer-correct, and P(correct | all found).
H5a / H5b: GEPA's final-hop cumulative recall above the Baseline's, paired over our three seeds
(one-sided); descriptive per-example bootstrap intervals for the mean paired difference.

Usage (repository root, python -I):
  python -I analysis/replay/hop_recall.py --ours <results dir> --authors <experiment_runs/seed_0> \
      --splits <dir with hotpot_test.json, hover_test.json> --out-md ... --out-json ... --out-csv ...
"""
import argparse
import csv
import glob
import gzip
import json
import os
import re
import string
import unicodedata

import numpy as np
from scipy import stats

OPTS = {"Baseline": "Baseline", "MIPROv2-Heavy": "MIPROv2", "GEPA": "GEPA", "GEPA-MERGE": "GEPA+Merge",
        "Abl-SelectBestCandidate": "SelectBest", "Abl-BeamSearch": "Beam"}
MODELS = {"qwen3-8b": "Qwen3-8B", "gpt-41-mini": "GPT-4.1 mini"}
HOPS = {"HotpotQA": [7, 7], "HoVer": [7, 7, 10]}
B_BOOT = 10000
SEED = 0


def normalize_text(s):
    s = unicodedata.normalize("NFD", s)
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(prediction, answers):
    return max(normalize_text(prediction) == normalize_text(a) for a in answers)


def title_of(doc):
    return doc.split(" | ")[0].strip()


def read_jsonl(path):
    if os.path.exists(path):
        fh = open(path, "rt", encoding="utf-8")
    elif os.path.exists(path + ".gz"):
        fh = gzip.open(path + ".gz", "rt", encoding="utf-8")
    else:
        return None
    with fh:
        return [json.loads(l) for l in fh if l.strip()]


def find_runs(ours, authors):
    runs = []
    if ours:
        for grp in ("table1_h100", "table3"):
            for d in sorted(glob.glob(os.path.join(ours, grp, "seed_*", "*"))):
                name = os.path.basename(d).split("_")
                if name[0] in ("HotpotQABench", "hoverBench") and name[2] in OPTS:
                    runs.append(("ours", grp, os.path.basename(os.path.dirname(d)), d))
    if authors:
        for d in sorted(glob.glob(os.path.join(authors, "*"))):
            name = os.path.basename(d).split("_")
            if name[0] in ("HotpotQABench", "hoverBench") and name[2] in OPTS:
                runs.append(("authors", "authors", "seed_0", d))
    return runs


def analyze(run, split):
    grp, sub, seed, d = run
    name = os.path.basename(d).split("_")
    task = "HotpotQA" if name[0] == "HotpotQABench" else "HoVer"
    opt, model = OPTS[name[2]], MODELS.get(name[3], name[3])
    recs = read_jsonl(os.path.join(d, "metric_logs", "test.jsonl"))
    info = {"run": f"{grp}/{sub}/{seed}/{os.path.basename(d)}", "group": grp, "task": task, "opt": opt, "model": model, "seed": seed,
            "n_records": 0 if recs is None else len(recs), "fail": []}
    if not recs:
        info["fail"].append("no test records"); return info, None
    if any("prediction" not in r for r in recs):
        # the authors' released metric logs hold the scores only, not the predictions
        info["fail"].append("no predictions in the test log"); return info, None
    gold = {r["idx"]: r for r in split}
    hops = HOPS[task]
    per_ex = {}
    bad = 0
    seen = {}
    for r in sorted(recs, key=lambda r: r["step_counter"]):
        i = r["idx_in_split"]
        if i in seen:
            continue                      # GEPA/dspy keep the first evaluation of an example
        seen[i] = r
        g = gold.get(i)
        if g is None:
            info["fail"].append(f"idx {i} not in the rebuilt split"); continue
        p = r["prediction"]
        if task == "HotpotQA":
            docs = [p.get("hop1_docs", []), p.get("hop2_docs", [])]
            recomputed = em(str(p.get("answer", "")), [g["answer"]])
        else:
            rd = p.get("retrieved_docs", [])
            docs = [rd[:hops[0]], rd[hops[0]:hops[0] + hops[1]], rd[hops[0] + hops[1]:]]
            found = set(normalize_text(title_of(c)) for c in rd)
            recomputed = set(normalize_text(t) for t in g["gold_titles"]).issubset(found)
        logged = bool(r["metric_output"]) if not isinstance(r["metric_output"], float) else r["metric_output"] >= 0.5
        if bool(recomputed) != logged:
            bad += 1
        gold_t = set(normalize_text(t) for t in g["gold_titles"])
        cum, rec = set(), []
        for h in docs:
            cum |= set(normalize_text(title_of(c)) for c in h)
            rec.append(len(gold_t & cum) / len(gold_t))
        per_ex[i] = {"recall": rec, "all_found": rec[-1] >= 1.0 - 1e-9, "correct": logged}
    info["n_unique"] = len(seen); info["n_verified_bad"] = bad
    if bad:
        info["fail"].append(f"{bad} records disagree with the recomputed metric")
    if len(seen) < len(split):
        info["warn"] = f"{len(split) - len(seen)} test examples without a record"
    return info, per_ex


def boot_mean(diffs, B=B_BOOT, seed=SEED):
    x = np.array(diffs, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours"); ap.add_argument("--authors"); ap.add_argument("--splits", required=True)
    ap.add_argument("--out-md", required=True); ap.add_argument("--out-json", required=True); ap.add_argument("--out-csv", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    splits = {"HotpotQA": json.load(open(os.path.join(a.splits, "hotpot_test.json"), encoding="utf-8")),
              "HoVer": json.load(open(os.path.join(a.splits, "hover_test.json"), encoding="utf-8"))}
    results, infos = {}, []
    for run in find_runs(a.ours, a.authors):
        if a.only and not any(o in run[3].replace(os.sep, "/") for o in a.only.split(",")):
            continue
        task = "HotpotQA" if os.path.basename(run[3]).startswith("HotpotQABench") else "HoVer"
        info, per_ex = analyze(run, splits[task])
        infos.append(info)
        if per_ex is not None and not info["fail"]:
            results[info["run"]] = (info, per_ex)
    md = ["# Per-hop recall on the test sets (plan section 2.15, Q5)", "",
          f"{len(infos)} runs found, {len(results)} verified (every logged metric value equals the recomputed one), "
          f"{sum(1 for i in infos if i['fail'])} excluded: " + "; ".join(f"{i['run']}: {', '.join(i['fail'])}" for i in infos if i["fail"]) + ".", "",
          "## Verification", "", "| run | records | unique examples | disagreements | note |", "|---|---|---|---|---|"]
    for i in infos:
        md.append(f"| {i['run']} | {i['n_records']} | {i.get('n_unique', '')} | {i.get('n_verified_bad', '')} | {i.get('warn', '')}{' FAIL: ' + '; '.join(i['fail']) if i['fail'] else ''} |")
    out = {"verification": infos}

    # per run means
    rows = []
    for rid, (info, per_ex) in results.items():
        n = len(per_ex)
        hops = HOPS[info["task"]]
        rec = [float(np.mean([e["recall"][h] for e in per_ex.values()])) for h in range(len(hops))]
        all_found = float(np.mean([e["all_found"] for e in per_ex.values()]))
        correct = float(np.mean([e["correct"] for e in per_ex.values()]))
        row = {**{k: info[k] for k in ("run", "group", "task", "opt", "model", "seed")}, "n": n, "recall": rec, "all_found": all_found, "score": correct}
        if info["task"] == "HotpotQA":
            af = [e for e in per_ex.values() if e["all_found"]]; nf = [e for e in per_ex.values() if not e["all_found"]]
            row["p_correct_given_found"] = float(np.mean([e["correct"] for e in af])) if af else None
            row["p_correct_given_not_found"] = float(np.mean([e["correct"] for e in nf])) if nf else None
            row["n_found_correct"] = sum(1 for e in af if e["correct"]); row["n_found_wrong"] = len(af) - row["n_found_correct"]
            row["n_notfound_correct"] = sum(1 for e in nf if e["correct"]); row["n_notfound_wrong"] = len(nf) - row["n_notfound_correct"]
        rows.append(row)
    md += ["", "## Recall after each hop, per optimizer (mean over the verified runs; our runs = 3 seeds of Qwen3-8B)", ""]
    for task in ("HotpotQA", "HoVer"):
        hops = HOPS[task]
        md += [f"### {task}", "", "| set | model | optimizer | runs | " + " | ".join(f"recall after hop {h + 1}" for h in range(len(hops))) + " | all gold found | test score" + (" | P(correct, all found) | P(correct, not all found) | found&correct / found&wrong / missing&correct / missing&wrong (sum over runs)" if task == "HotpotQA" else "") + " |",
               "|---|---|---|---|" + "---|" * len(hops) + "---|---|" + ("---|---|---|" if task == "HotpotQA" else "")]
        keys = sorted(set((r["group"], r["model"], r["opt"]) for r in rows if r["task"] == task), key=lambda k: (k[0], k[1], list(OPTS.values()).index(k[2])))
        for grp, model, opt in keys:
            sel = [r for r in rows if r["task"] == task and (r["group"], r["model"], r["opt"]) == (grp, model, opt)]
            rec = [np.mean([r["recall"][h] for r in sel]) for h in range(len(hops))]
            line = f"| {grp} | {model} | {opt} | {len(sel)} | " + " | ".join(f"{v:.3f}" for v in rec) + f" | {np.mean([r['all_found'] for r in sel]):.3f} | {100 * np.mean([r['score'] for r in sel]):.2f}"
            if task == "HotpotQA":
                pf = [r["p_correct_given_found"] for r in sel if r["p_correct_given_found"] is not None]
                pn = [r["p_correct_given_not_found"] for r in sel if r["p_correct_given_not_found"] is not None]
                line += f" | {np.mean(pf):.3f} | {np.mean(pn):.3f} | {sum(r['n_found_correct'] for r in sel)} / {sum(r['n_found_wrong'] for r in sel)} / {sum(r['n_notfound_correct'] for r in sel)} / {sum(r['n_notfound_wrong'] for r in sel)}"
            md.append(line + " |")
        md.append("")
    out["rows"] = rows

    # H5a / H5b: GEPA vs Baseline, final-hop cumulative recall, paired over our seeds
    md += ["## H5a / H5b: GEPA − Baseline in final-hop recall (our Qwen3-8B runs, paired by seed and example)", "",
           "| task | seeds | per-seed Δ recall (GEPA − Baseline) | mean Δ [95 % per-example bootstrap] | one-sided paired t over seeds (H1: Δ > 0) | Δ all-found | Δ test score |",
           "|---|---|---|---|---|---|---|"]
    tests = {}
    for task, hname in (("HotpotQA", "H5a"), ("HoVer", "H5b")):
        ds, dall, dscore, per_ex_diffs = [], [], [], []
        for seed in ("seed_0", "seed_1", "seed_2"):
            g = [v for k, v in results.items() if v[0]["group"] == "ours" and v[0]["task"] == task and v[0]["opt"] == "GEPA" and v[0]["seed"] == seed]
            b = [v for k, v in results.items() if v[0]["group"] == "ours" and v[0]["task"] == task and v[0]["opt"] == "Baseline" and v[0]["seed"] == seed]
            if not g or not b:
                continue
            ge, be = g[0][1], b[0][1]
            common = sorted(set(ge) & set(be))
            d = [ge[i]["recall"][-1] - be[i]["recall"][-1] for i in common]
            per_ex_diffs.extend(d)
            ds.append(float(np.mean(d)))
            dall.append(float(np.mean([ge[i]["all_found"] - be[i]["all_found"] for i in common])))
            dscore.append(float(np.mean([ge[i]["correct"] - be[i]["correct"] for i in common])))
        if not ds:
            md.append(f"| {task} | 0 | – | – | – | – | – |"); continue
        bm = boot_mean(per_ex_diffs)
        t = stats.ttest_1samp(ds, 0.0, alternative="greater") if len(ds) > 1 else None
        p = float(t.pvalue) if t is not None else None
        tests[hname] = {"task": task, "per_seed": ds, "mean": bm[0], "ci": (bm[1], bm[2]), "t": float(t.statistic) if t else None, "p_one_sided": p,
                        "delta_all_found": dall, "delta_score": dscore}
        md.append(f"| {task} | {len(ds)} | " + ", ".join(f"{v:+.3f}" for v in ds) + f" | {bm[0]:+.3f} [{bm[1]:+.3f}, {bm[2]:+.3f}] | t = {t.statistic:.2f}, p = {p:.4f} | "
                  + ", ".join(f"{v:+.3f}" for v in dall) + " | " + ", ".join(f"{100 * v:+.2f}" for v in dscore) + " |" if t else f"| {task} | {len(ds)} | {ds} | | | | |")
    # Holm over the three confirmatory tests needs H2's p; H2 is an interval test, so the plan text combines them.
    out["tests"] = tests
    md += ["", "The per-example bootstrap pools the three seeds' paired differences (900 pairs); the one-sided t uses the three per-seed means (df = 2). "
           "Holm over the three confirmatory tests (H2, H5a, H5b) is applied in the plan text.", ""]
    # other optimizers vs Baseline, descriptive
    md += ["## All optimizers − Baseline, final-hop recall and test score (our runs, mean of per-seed differences)", "", "| task | optimizer | Δ final-hop recall per seed | Δ all-found per seed | Δ test score per seed |", "|---|---|---|---|---|"]
    for task in ("HotpotQA", "HoVer"):
        for opt in ("MIPROv2", "GEPA", "GEPA+Merge", "SelectBest", "Beam"):
            dr, da, dsc = [], [], []
            for seed in ("seed_0", "seed_1", "seed_2"):
                g = [v for k, v in results.items() if v[0]["group"] == "ours" and v[0]["task"] == task and v[0]["opt"] == opt and v[0]["seed"] == seed]
                b = [v for k, v in results.items() if v[0]["group"] == "ours" and v[0]["task"] == task and v[0]["opt"] == "Baseline" and v[0]["seed"] == seed]
                if not g or not b:
                    continue
                ge, be = g[0][1], b[0][1]; common = sorted(set(ge) & set(be))
                dr.append(np.mean([ge[i]["recall"][-1] - be[i]["recall"][-1] for i in common]))
                da.append(np.mean([ge[i]["all_found"] - be[i]["all_found"] for i in common]))
                dsc.append(np.mean([ge[i]["correct"] - be[i]["correct"] for i in common]))
            if dr:
                md.append(f"| {task} | {opt} | " + ", ".join(f"{v:+.3f}" for v in dr) + " | " + ", ".join(f"{v:+.3f}" for v in da) + " | " + ", ".join(f"{100 * v:+.2f}" for v in dsc) + " |")
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "group", "task", "opt", "model", "seed", "n", "recall_hop1", "recall_hop2", "recall_hop3", "all_found", "score",
                    "p_correct_given_found", "p_correct_given_not_found", "found_correct", "found_wrong", "missing_correct", "missing_wrong"])
        for r in rows:
            rec = r["recall"] + [None] * (3 - len(r["recall"]))
            w.writerow([r["run"], r["group"], r["task"], r["opt"], r["model"], r["seed"], r["n"]] + [f"{v:.4f}" if v is not None else "" for v in rec]
                       + [f"{r['all_found']:.4f}", f"{100 * r['score']:.2f}"] + [r.get(k, "") if r.get(k) is not None else "" for k in
                          ("p_correct_given_found", "p_correct_given_not_found", "n_found_correct", "n_found_wrong", "n_notfound_correct", "n_notfound_wrong")])
    with open(a.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(a.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"{len(results)} of {len(infos)} runs verified; wrote {a.out_md}")


if __name__ == "__main__":
    main()
