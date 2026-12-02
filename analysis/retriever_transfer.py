"""Stage 3 of Retriever_Extension_Plan.md: does a program optimized on BM25 keep its gain on E5? (0 SBU)

  .venv/bin/python -I analysis/retriever_transfer.py --bench hover|hotpot [--repo <repository root>]

Inputs (all under the repository):
  BM25: Table 1 test logs, results/table1_h100/seed_{0,1,2}/<run>_{Baseline,MIPROv2-Heavy,GEPA}_qwen3-8b/
        metric_logs/test.jsonl.gz (score and retrieved passages per example)
  E5:   stage 2 (stage 4 for HotpotQA), results/retriever_transfer/<bench>/<label>/{scores,search_log}.jsonl
  1b:   results/retriever_transfer/replay/<bench>_queries.jsonl.gz (Table 1's own queries, retrieved with both)
  gold: analysis/outputs/replay_splits/<bench>_test.json

Method (conventions of analysis/table1_paired.py): one unit = one test example. A program's score on a
retriever is the mean over its 3 evaluations: Table 1 seeds 0-2 on BM25, the stage 2 evaluations of the same
3 programs on E5, and for the Baseline (one program) Table 1's 3 seeds on BM25 and the 3 E5 repeats.
A failed example scores 0. Percentile bootstrap over units (10,000 resamples, numpy seed 0), two-sided paired
sign-flip test (10,000 sign vectors, seed 1), Holm over the tests of section 2. The calibration evaluation
(the Baseline rerun on BM25) is reported but not pooled.

Sections of the report:
  1. scores by program and retriever
  2. paired tests: each gain on E5, and the change of the gain from BM25 to E5 (the transfer question)
  3. recall after each hop: BM25 (Table 1), E5 with the same queries (1b, open-loop), E5 (stage 2, closed loop)
  4. query style per program and retriever (length, question form, words copied from the input, named
     entities with spaCy en_core_web_sm), and the gold documents each generated query finds on its own
     with BM25 and with E5 (1b, same query on both), by program and by query length
Outputs: analysis/outputs/retriever_transfer/<bench>_report.md, <bench>_per_example.csv, <bench>_query_style.csv
"""
import argparse
import collections
import csv
import glob
import gzip
import json
import os
import re
import string
import sys
import unicodedata

import numpy as np

BENCH = {
    "hover": {"name": "HoVer", "run": "hoverBench_HoverMultiHop", "field": "claim", "ks": (7, 7, 10)},
    "hotpot": {"name": "HotpotQA", "run": "HotpotQABench_HotpotMultiHop", "field": "question", "ks": (7, 7)},
}
PROGS = [("Baseline", "Baseline"), ("MIPROv2", "MIPROv2-Heavy"), ("GEPA", "GEPA")]  # (stage 2 label, Table 1 name)
B = 10000
QWORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was", "were", "do",
          "does", "did", "can", "could", "has", "have", "had", "will", "would", "should"}


def normalize_text(s):
    """Title normalization of the HoVer and HotpotQA metrics (dspy normalize_text)."""
    s = unicodedata.normalize("NFD", s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def title(doc):
    return doc.split(" | ")[0].strip()


def split_hops(titles, ks):
    out, i = [], 0
    for k in ks:
        out.append(titles[i:i + k])
        i += k
    return out


def read_table1(repo, cfg, opt, seed, n):
    """Score and titles per hop of each test example, first logged line per example (Table 1 convention)."""
    p = os.path.join(repo, f"results/table1_h100/seed_{seed}/{cfg['run']}_{opt}_qwen3-8b/metric_logs/test.jsonl.gz")
    score, hops = [0.0] * n, [None] * n
    seen = set()
    for line in gzip.open(p, "rt", encoding="utf-8"):
        r = json.loads(line)
        i = r["idx_in_split"]
        if i in seen:
            continue
        seen.add(i)
        score[i] = float(r["metric_output"])
        pred = r["prediction"] or {}
        if "retrieved_docs" in pred:
            hops[i] = split_hops([title(d) for d in pred["retrieved_docs"]], cfg["ks"])
        elif "hop1_docs" in pred:
            hops[i] = [[title(d) for d in pred["hop1_docs"]], [title(d) for d in pred["hop2_docs"]]]
    return score, hops


def read_stage2(folder, cfg, n):
    score, hops = [0.0] * n, [None] * n
    for line in open(os.path.join(folder, "scores.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        i = d["idx"]
        score[i] = d["score"]
        if d.get("titles"):
            hops[i] = split_hops([t.strip() for t in d["titles"]], cfg["ks"])
        elif d.get("hop1_titles") and d.get("hop2_titles"):
            hops[i] = [[t.strip() for t in d["hop1_titles"]], [t.strip() for t in d["hop2_titles"]]]
    return score, hops


def queries_from_log(folder, cfg):
    """Generated queries per example from a stage 2 search log; examples with restarted copies (more lines
    than hops, see C10) are skipped because their lines interleave."""
    per = collections.defaultdict(list)
    for line in open(os.path.join(folder, "search_log.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        per[d["tag"]].append(d["query"])
    out = {i: q for i, q in per.items() if i is not None and len(q) == len(cfg["ks"])}
    return out, sum(1 for i, q in per.items() if i is not None and len(q) != len(cfg["ks"]))


def boot_ci(diffs, rng):
    n = len(diffs)
    idx = rng.integers(0, n, size=(B, n))
    means = np.sort(diffs[idx].mean(axis=1))
    return means[int(0.025 * B) - 1], means[int(0.975 * B) - 1]


def signflip_p(diffs, rng):
    n = len(diffs)
    obs = abs(diffs.mean())
    signs = rng.choice([-1.0, 1.0], size=(B, n))
    t = np.abs((signs * diffs).mean(axis=1))
    return (int((t >= obs - 1e-12).sum()) + 1) / (B + 1)


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, top = [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - k) * p[i]))
        adj[i] = top
    return adj


def recall_after_hops(gold, hops):
    g = {normalize_text(t) for t in gold}
    found, out = set(), []
    for h in hops:
        found |= {normalize_text(t) for t in h}
        out.append(len(g & found) / len(g))
    return out


def words(q):
    return re.findall(r"[a-z0-9]+", q.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCH), default="hover")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--out", default=None, help="default <repo>/analysis/outputs/retriever_transfer")
    args = ap.parse_args()
    cfg, repo = BENCH[args.bench], args.repo
    out_dir = args.out or os.path.join(repo, "analysis/outputs/retriever_transfer")
    split = json.load(open(os.path.join(repo, f"analysis/outputs/replay_splits/{args.bench}_test.json"), encoding="utf-8"))
    n, nh, field = len(split), len(cfg["ks"]), cfg["field"]
    s2 = os.path.join(repo, "results/retriever_transfer", args.bench)
    if not os.path.isdir(s2):
        sys.exit(f"no stage 2 results in {s2}")

    # evaluations: (program, retriever) -> list of (label, scores, hops, folder or None)
    ev = collections.defaultdict(list)
    for lab, opt in PROGS:
        for s in range(3):
            sc, hp = read_table1(repo, cfg, opt, s, n)
            ev[(lab, "BM25")].append((f"Table 1 seed {s}", sc, hp, None))
        names = [f"Baseline_r{r}_e5" for r in (1, 2, 3)] if lab == "Baseline" else [f"{lab}_s{s}_e5" for s in range(3)]
        for name in names:
            f = os.path.join(s2, name)
            if not os.path.exists(os.path.join(f, "summary.json")):
                sys.exit(f"missing stage 2 evaluation {f}")
            sc, hp = read_stage2(f, cfg, n)
            ev[(lab, "E5")].append((name, sc, hp, f))
    cal = os.path.join(s2, "Baseline_r1_bm25")
    cal_score = read_stage2(cal, cfg, n)[0] if os.path.exists(os.path.join(cal, "summary.json")) else None
    mean_of = {k: np.mean([np.array(e[1]) for e in v], axis=0) for k, v in ev.items()}  # per example

    md = [f"# Stage 3: retriever transfer on {cfg['name']} (BM25 → E5)", "",
          "Unit = one test example; a program's score = mean over its 3 evaluations; failed examples score 0. "
          "BM25 = Table 1; E5 = the same saved programs evaluated with E5 (stage 2 for HoVer, stage 4 for HotpotQA).", "",
          "## 1. Scores (test set, %)", "",
          "| program | BM25: 3 evaluations | mean | E5: 3 evaluations | mean | E5 − BM25 |", "|---|---|---|---|---|---|"]
    for lab, _ in PROGS:
        b = [100 * np.mean(e[1]) for e in ev[(lab, "BM25")]]
        e = [100 * np.mean(x[1]) for x in ev[(lab, "E5")]]
        md.append(f"| {lab} | {' / '.join(f'{x:.2f}' for x in b)} | {np.mean(b):.2f} | "
                  f"{' / '.join(f'{x:.2f}' for x in e)} | {np.mean(e):.2f} | {np.mean(e) - np.mean(b):+.2f} |")
    if cal_score is not None:
        md.append(f"\nCalibration: the Baseline rerun on BM25 in the E5 job scored {100 * np.mean(cal_score):.2f} (not pooled).")

    # 2. paired tests
    rng_b, rng_s = np.random.default_rng(0), np.random.default_rng(1)
    gain = {(lab, r): mean_of[(lab, r)] - mean_of[("Baseline", r)] for lab, _ in PROGS[1:] for r in ("BM25", "E5")}
    tests = [("GEPA − Baseline on E5", gain[("GEPA", "E5")]),
             ("MIPROv2 − Baseline on E5", gain[("MIPROv2", "E5")]),
             ("GEPA − MIPROv2 on E5", mean_of[("GEPA", "E5")] - mean_of[("MIPROv2", "E5")]),
             ("GEPA: gain on E5 − gain on BM25", gain[("GEPA", "E5")] - gain[("GEPA", "BM25")]),
             ("MIPROv2: gain on E5 − gain on BM25", gain[("MIPROv2", "E5")] - gain[("MIPROv2", "BM25")])]
    rows = []
    for name, d in tests:
        lo, hi = boot_ci(d, rng_b)
        rows.append((name, d.mean(), lo, hi, signflip_p(d, rng_s)))
    adj = holm([r[4] for r in rows])
    md += ["", "## 2. Paired tests over examples (points; Holm over the 5 tests)", "",
           "| comparison | mean | 95 % CI | p | p (Holm) |", "|---|---|---|---|---|"]
    for (name, m, lo, hi, p), pa in zip(rows, adj):
        md.append(f"| {name} | {100 * m:+.2f} | {100 * lo:+.2f} to {100 * hi:+.2f} | {p:.4f} | {pa:.4f} |")
    md += ["", "| program | gain on BM25 | gain on E5 | share of the BM25 gain kept on E5 (95 % CI) |", "|---|---|---|---|"]
    for lab, _ in PROGS[1:]:
        gb, ge = gain[(lab, "BM25")], gain[(lab, "E5")]
        idx = rng_b.integers(0, n, size=(B, n))
        ratio = np.sort(ge[idx].mean(axis=1) / gb[idx].mean(axis=1))
        md.append(f"| {lab} | {100 * gb.mean():+.2f} | {100 * ge.mean():+.2f} | {100 * ge.mean() / gb.mean():.0f} % "
                  f"({100 * ratio[int(0.025 * B) - 1]:.0f} % to {100 * ratio[int(0.975 * B) - 1]:.0f} %) |")

    # 3. recall after each hop
    q1b = {}
    p1b = os.path.join(repo, f"results/retriever_transfer/replay/{args.bench}_queries.jsonl.gz")
    if os.path.exists(p1b):
        for line in gzip.open(p1b, "rt", encoding="utf-8"):
            d = json.loads(line)
            q1b.setdefault(d["opt"], []).append(d)
    hdr = " | ".join(f"hop {h + 1}" for h in range(nh))
    md += ["", "## 3. Recall of gold documents after each hop (mean over examples and evaluations)", "",
           f"| program | retriever | {hdr} | all found |", "|---|---|" + "---|" * (nh + 1)]
    for lab, opt in PROGS:
        cases = [("BM25 (Table 1)", [e[2] for e in ev[(lab, "BM25")]]),
                 ("E5, same queries (1b, open-loop)", [[d["e5"] for d in q1b.get(opt, [])]] if q1b.get(opt) else None),
                 ("E5 (closed loop)", [e[2] for e in ev[(lab, "E5")]])]
        for rname, evals in cases:
            if not evals:
                continue
            rec, allf = [], []
            for hops_list in evals:
                for i, hops in enumerate(hops_list):
                    if hops is None:
                        continue
                    gold = split[i]["gold_titles"] if rname.startswith(("BM25", "E5 (")) else split[q1b[opt][i]["idx"]]["gold_titles"]
                    r = recall_after_hops(gold, hops)
                    rec.append(r)
                    allf.append(r[-1] == 1.0)
            rec = np.mean(rec, axis=0)
            md.append(f"| {lab} | {rname} | " + " | ".join(f"{x:.3f}" for x in rec) + f" | {100 * np.mean(allf):.1f} % |")

    # 4. query style and per-query hits
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    style_rows = []
    groups = []  # (program, retriever, hop, list of (query, input text))
    for lab, opt in PROGS:
        if q1b.get(opt):
            for h in range(1, nh):
                groups.append((lab, "BM25", h + 1, [(d["queries"][h], split[d["idx"]][field]) for d in q1b[opt]]))
        skipped = 0
        e5q = collections.defaultdict(list)
        for _, _, _, folder in ev[(lab, "E5")]:
            qs, sk = queries_from_log(folder, cfg)
            skipped += sk
            for i, q in qs.items():
                for h in range(1, nh):
                    e5q[h].append((q[h], split[i][field]))
        for h in range(1, nh):
            groups.append((lab, "E5", h + 1, e5q[h]))
    all_q = sorted({q for g in groups for q, _ in g[3]})
    ents = {q: len(doc.ents) for q, doc in zip(all_q, nlp.pipe(all_q, batch_size=256))}
    md += ["", "## 4. Query style (generated queries; BM25 = Table 1's queries from the 1b replay, E5 = stage 2 logs)", "",
           "| program | retriever | hop | queries | words | question form | words copied from the input | named entities |",
           "|---|---|---|---|---|---|---|---|"]
    for lab, ret, hop, qs in groups:
        if not qs:
            continue
        w = [len(q.split()) for q, _ in qs]
        qf = [bool(q.strip().endswith("?") or (words(q)[:1] and words(q)[0] in QWORDS)) for q, _ in qs]
        cp = [len(set(words(q)) & set(words(x))) / max(1, len(set(words(q)))) for q, x in qs]
        ne = [ents[q] for q, _ in qs]
        row = {"program": lab, "retriever": ret, "hop": hop, "n": len(qs), "words": np.mean(w),
               "question_form": np.mean(qf), "copied": np.mean(cp), "entities": np.mean(ne)}
        style_rows.append(row)
        md.append(f"| {lab} | {ret} | {hop} | {len(qs)} | {row['words']:.1f} | {100 * row['question_form']:.0f} % | "
                  f"{100 * row['copied']:.0f} % | {row['entities']:.2f} |")

    if q1b:
        md += ["", "### Gold documents found by each generated query on its own (1b: the same query on both retrievers)", "",
               "| program | hop | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |", "|---|---|---|---|---|---|"]
        pooled = []
        for lab, opt in PROGS:
            for h in range(1, nh):
                hb, he = [], []
                for d in q1b.get(opt, []):
                    g = {normalize_text(t) for t in split[d["idx"]]["gold_titles"]}
                    b = len(g & {normalize_text(t) for t in d["bm25"][h]})
                    e = len(g & {normalize_text(t) for t in d["e5"][h]})
                    hb.append(b)
                    he.append(e)
                    pooled.append((len(d["queries"][h].split()), b, e))
                if hb:
                    md.append(f"| {lab} | {h + 1} | {len(hb)} | {np.mean(hb):.3f} | {np.mean(he):.3f} | {np.mean(he) - np.mean(hb):+.3f} |")
        if pooled:
            lens = np.array([p[0] for p in pooled])
            cuts = np.quantile(lens, [1 / 3, 2 / 3])
            md += ["", "| query length (words, all programs pooled) | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |",
                   "|---|---|---|---|---|"]
            for name, sel in ((f"≤ {cuts[0]:.0f}", lens <= cuts[0]), (f"{cuts[0]:.0f}–{cuts[1]:.0f}", (lens > cuts[0]) & (lens <= cuts[1])),
                              (f"> {cuts[1]:.0f}", lens > cuts[1])):
                b = np.array([p[1] for p in pooled])[sel]
                e = np.array([p[2] for p in pooled])[sel]
                md.append(f"| {name} | {sel.sum()} | {b.mean():.3f} | {e.mean():.3f} | {e.mean() - b.mean():+.3f} |")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.bench}_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, f"{args.bench}_per_example.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = [(lab, r) for lab, _ in PROGS for r in ("BM25", "E5")]
        w.writerow(["idx"] + [f"{lab}_{r}" for lab, r in keys])
        for i in range(n):
            w.writerow([i] + [round(float(mean_of[k][i]), 4) for k in keys])
    with open(os.path.join(out_dir, f"{args.bench}_query_style.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(style_rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in style_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
