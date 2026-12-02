"""Stage 1b of Retriever_Extension_Plan.md: the queries that the Table 1 programs generated on the test
set, retrieved again with BM25 (as logged) and with E5. No LM call.

  .venv/bin/python -m scripts.retrievers.replay_queries --bench hover|hotpot \
      [--dir results/retriever_transfer/replay/<bench>] [--index_dir /scratch-shared/$USER/retrievers/e5-base-v2]

Input: one folder per Table 1 run under --dir, named <optimizer>_s<seed>, written by
`eval_program --retriever bm25 --replay_cache <that run's .dspy_cache>` (scripts/retrievers/replay_job.sh).
BM25 is deterministic, so the replay sends the logged LM requests again and the cache answers them.

C14: a replay must equal its Table 1 test evaluation: 300 examples, one search per hop (the first query =
the claim or question), and per example the same retrieved titles (HotpotQA: and the same answer) and the
same score as metric_logs/test.jsonl.gz. An example that raised in Table 1 has no metric line there and
must fail in the replay too (it scores 0 in both and is left out of the query analysis).
One exception: DSPy's ParallelExecutor starts an example a second time when it has run for over 120 s and
at most 3 examples remain (straggler_limit). Table 1 kept the result of the copy that finished first, but
the cache can hold the other copy's answers, so such an example cannot be replayed. An example that
differs and is among the last 3 to finish in Table 1 is therefore dropped from that run only (listed in
the md); a difference anywhere else leaves the whole run out.

For every run and test example: hop-1 query = the claim or question, later queries from the search log;
BM25 titles from the log; E5 titles from hover_program.search with GEPA_RETRIEVER=e5 and the program's k
(HoVer 7, 7, 10; HotpotQA 7, 7). Recall after hop h = share of gold titles among the titles of hops 1..h;
"all found" = every gold title retrieved after the last hop. For HoVer "all found" is the score; for
HotpotQA the score is the answer's exact match, which needs the LM, so only Table 1's (BM25) is shown.
The E5 numbers are open-loop: each query was written after BM25 results, so they show what the retriever
does with the same queries; how the program reacts to other passages is stage 2.

Outputs (--out, default results/retriever_transfer/replay):
  <bench>_queries.jsonl.gz   one line per run and example: queries and titles per hop for both retrievers
  <bench>_replay_recall.csv  one row per run: recall per hop, all found, query lengths; BM25 and E5
  <bench>_replay_recall.md   per optimizer (mean and SD over seeds), gains over the Baseline, and C14
"""
import argparse
import csv
import glob
import gzip
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T1 = os.path.join(REPO, "results/table1_h100/seed_{seed}/{run}_{opt}_qwen3-8b/metric_logs/test.jsonl.gz")
BENCH = {
    "hover": {"name": "HoVer", "run": "hoverBench_HoverMultiHop", "field": "claim", "ks": (7, 7, 10),
              "split": "analysis/outputs/replay_splits/hover_test.json", "score_is_all_found": True},
    "hotpot": {"name": "HotpotQA", "run": "HotpotQABench_HotpotMultiHop", "field": "question", "ks": (7, 7),
               "split": "analysis/outputs/replay_splits/hotpot_test.json", "score_is_all_found": False},
}
OPT_ORDER = ["Baseline", "MIPROv2-Heavy", "GEPA", "GEPA-MERGE"]
STRAGGLER_LIMIT = 3  # dspy.utils.parallelizer.ParallelExecutor default: resubmits only when this few remain


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCH), default="hover")
    ap.add_argument("--dir", default=None, help="replay folders (default results/retriever_transfer/replay/<bench>)")
    ap.add_argument("--index_dir", default=f"/scratch-shared/{os.environ.get('USER', 'user')}/retrievers/e5-base-v2")
    ap.add_argument("--out", default=os.path.join(REPO, "results/retriever_transfer/replay"))
    ap.add_argument("--retriever_cache", default=None,
                    help="disk cache of the dense search (default /scratch-shared/$USER/retriever_transfer/retriever_cache_replay)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", "8")))
    ap.add_argument("--allow_smoke", action="store_true", help="accept a smoke-test index (code tests only)")
    args = ap.parse_args()
    args.dir = args.dir or os.path.join(REPO, "results/retriever_transfer/replay", args.bench)
    return args


def titles_of(docs):
    return [d.split(" | ")[0].strip() for d in docs]


def logged_titles(bench, pred):
    """Titles per example in Table 1's metric log, in hop order."""
    if bench == "hover":
        return titles_of(pred["retrieved_docs"])
    return titles_of(pred["hop1_docs"]) + titles_of(pred["hop2_docs"])


def replay_titles(bench, rec):
    if bench == "hover":
        return [t.strip() for t in rec["titles"] or []]
    return [t.strip() for t in (rec["hop1_titles"] or []) + (rec["hop2_titles"] or [])]


def read_run(folder, split, bench):
    """Queries and BM25 titles per test example from one replay, and its C14 check against Table 1."""
    cfg = BENCH[bench]
    label = os.path.basename(folder)
    opt, seed = label.rsplit("_s", 1)
    seed = int(seed)
    problems = []
    summary = json.load(open(os.path.join(folder, "summary.json")))
    if summary["retriever"] != "bm25" or not summary.get("replay_cache") or summary["bench"] != bench:
        problems.append("not a BM25 replay of this benchmark")
    if summary["n_examples"] != len(split):
        problems.append(f"{summary['n_examples']} examples")
    calls = {}
    with open(os.path.join(folder, "search_log.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            calls.setdefault(d["tag"], []).append(d)
    scores = {d["idx"]: d for d in map(json.loads, open(os.path.join(folder, "scores.jsonl")))}
    t1_lines = list(map(json.loads, gzip.open(T1.format(seed=seed, run=cfg["run"], opt=opt), "rt")))
    t1 = {r["idx_in_split"]: r for r in t1_lines}
    # the examples that finished last in Table 1 (in the order of their first metric line): only these
    # can have been started twice by the ParallelExecutor
    last = set(list(dict.fromkeys(r["idx_in_split"] for r in t1_lines))[-STRAGGLER_LIMIT:])
    examples, dropped, failed_both = {}, [], 0
    for i, ex in enumerate(split):
        c = calls.get(i, [])
        # Table 1 writes no metric line for an example that raised (e.g. an LM answer that could not be
        # parsed); the replay reads the same answer from the cache, so it must fail there too
        if i not in t1:
            if scores[i]["failed"]:
                failed_both += 1
            else:
                problems.append(f"example {i}: failed only in Table 1")
            continue
        pred = t1[i]["prediction"]
        if scores[i]["failed"]:
            why = "failed only in the replay"
        elif [d["k"] for d in c] != list(cfg["ks"]) or c[0]["query"] != ex[cfg["field"]]:
            why = f"searches {[d['k'] for d in c]}"
        elif (replay_titles(bench, scores[i]) != logged_titles(bench, pred)
              or scores[i]["score"] != float(t1[i]["metric_output"])
              or (bench == "hotpot" and scores[i]["answer"] != pred.get("answer"))):
            why = "differs from Table 1"
        else:
            why = None
        if why:
            if i in last:
                dropped.append(i)
            else:
                problems.append(f"example {i}: {why}")
            continue
        examples[i] = {"queries": [d["query"] for d in c], "bm25": [d["titles"] for d in c],
                       "table1_score": float(t1[i]["metric_output"])}
    return {"label": label, "opt": opt, "seed": seed, "examples": examples, "problems": problems,
            "failed_both": failed_both, "dropped": dropped,
            "table1_score": round(100 * sum(float(r["metric_output"]) for r in t1.values()) / len(split), 2)}


def recall(gold, hops, norm):
    """Recall after each hop and all-found, for titles per hop."""
    g = {norm(t) for t in gold}
    found, out = set(), []
    for titles in hops:
        found |= {norm(t) for t in titles}
        out.append(len(g & found) / len(g))
    return out, g <= found


def fmt(xs, digits=2):
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{st.mean(xs):.{digits}f} ± {st.stdev(xs):.{digits}f}"


def main():
    args = parse_args()
    cfg = BENCH[args.bench]
    nh = len(cfg["ks"])
    os.environ["GEPA_RETRIEVER"] = "e5"
    os.environ["GEPA_DENSE_INDEX_DIR"] = os.path.abspath(args.index_dir)
    os.environ["GEPA_RETRIEVER_CACHE"] = args.retriever_cache or os.path.join(
        "/scratch-shared", os.environ.get("USER", "user"), "retriever_transfer", "retriever_cache_replay")
    if args.allow_smoke:
        os.environ["GEPA_DENSE_ALLOW_SMOKE"] = "1"
    sys.path.insert(0, REPO)
    from scripts.retrievers.build_dense_index import normalize_text as norm  # the metrics' title normalization
    split = json.load(open(os.path.join(REPO, cfg["split"])))

    folders = sorted(d for d in glob.glob(os.path.join(args.dir, "*_s[0-9]")) if os.path.isdir(d))
    if not folders:
        sys.exit(f"no replay folders under {args.dir}")
    runs = []
    for d in folders:
        if not os.path.exists(os.path.join(d, "summary.json")):
            print(f"{d}: no summary.json (replay did not finish), skipped")
            continue
        runs.append(read_run(d, split, args.bench))
    good = [r for r in runs if not r["problems"]]
    if not good:
        sys.exit("no run passed C14")

    # dense retrieval of every distinct (query, k)
    from gepa_artifact.benchmarks.hover.hover_program import search
    from gepa_artifact.benchmarks.hover.retrievers import read_manifest
    manifest = read_manifest(os.environ["GEPA_DENSE_INDEX_DIR"])
    todo = sorted({(q, k) for r in good for ex in r["examples"].values() for q, k in zip(ex["queries"], cfg["ks"])})
    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        res = pool.map(lambda qk: [p.split(" | ")[0] for p in search(qk[0], qk[1]).passages], todo)
        dense = dict(zip(todo, res))
    print(f"E5: {len(todo)} distinct queries in {time.time() - t0:.0f} s (nprobe {manifest['nprobe']})")

    os.makedirs(args.out, exist_ok=True)
    rows = []
    with gzip.open(os.path.join(args.out, f"{args.bench}_queries.jsonl.gz"), "wt") as fq:
        for r in good:
            acc = {name: [[] for _ in range(nh + 1)] for name in ("bm25", "e5")}
            qlen = [[] for _ in range(nh - 1)]
            for i, ex in sorted(r["examples"].items()):
                ex["e5"] = [dense[(q, k)] for q, k in zip(ex["queries"], cfg["ks"])]
                for name in ("bm25", "e5"):
                    rec, all_found = recall(split[i]["gold_titles"], ex[name], norm)
                    for h in range(nh):
                        acc[name][h].append(rec[h])
                    acc[name][nh].append(float(all_found))
                    ex[f"{name}_all_found"] = all_found
                for h in range(1, nh):
                    qlen[h - 1].append(len(ex["queries"][h].split()))
                fq.write(json.dumps({"bench": args.bench, "run": r["label"], "opt": r["opt"], "seed": r["seed"], "idx": i,
                                     "gold": split[i]["gold_titles"], **ex}, ensure_ascii=False) + "\n")
            row = {"run": r["label"], "opt": r["opt"], "seed": r["seed"], "n": len(r["examples"]),
                   "dropped": " ".join(map(str, r["dropped"])), "table1_score": r["table1_score"]}
            for name in ("bm25", "e5"):
                for h in range(nh):
                    row[f"{name}_recall_hop{h + 1}"] = round(st.mean(acc[name][h]), 4)
                row[f"{name}_all_found"] = round(100 * st.mean(acc[name][nh]), 2)
            for h in range(1, nh):
                row[f"words_hop{h + 1}_query"] = round(st.mean(qlen[h - 1]), 1)
            rows.append(row)
    with open(os.path.join(args.out, f"{args.bench}_replay_recall.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # markdown: per optimizer over seeds, and gains over the Baseline of the same seed
    by = {}
    for row in rows:
        by.setdefault(row["opt"], {})[row["seed"]] = row
    opts = [o for o in OPT_ORDER if o in by] + sorted(o for o in by if o not in OPT_ORDER)
    measure = "score (all gold found)" if cfg["score_is_all_found"] else "all gold found after hop 2"
    last = f"hop{nh}"
    first = "hop2" if nh > 2 else "hop1"  # HotpotQA has two hops: show both
    md = [f"# Stage 1b: {cfg['name']} test queries of the Table 1 programs, retrieved with BM25 and E5", "",
          f"E5 index: `{manifest['index_file']}`, nprobe {manifest['nprobe']}, index sha256 `{manifest['index_sha256'][:12]}`. "
          "E5 is open-loop: the later queries were written after BM25 results.", "",
          "## C14: replays equal to Table 1", "",
          f"Dropped = differs from Table 1 and was among the last {STRAGGLER_LIMIT} examples to finish there: "
          "DSPy's ParallelExecutor can have run it twice, and the cache may hold the copy Table 1 did not keep. "
          "A dropped example is left out of that run only.", ""]
    for r in runs:
        notes = f"{len(r['examples'])} equal"
        if r["failed_both"]:
            notes += f", {r['failed_both']} failed in both (scored 0, left out below)"
        if r["dropped"]:
            notes += f", dropped {', '.join(map(str, r['dropped']))}"
        md.append(f"- {r['label']}: " + (f"equal ({notes})" if not r["problems"] else
                                         f"DIFFERS ({len(r['problems'])} problems): " + "; ".join(r["problems"][:5])))
    head = f"| optimizer | seeds | {measure}, BM25 | same, E5 |"
    if not cfg["score_is_all_found"]:
        head += " exact match (Table 1, BM25) |"
    head += f" recall {first.replace('hop', 'hop ')} BM25 / E5 | recall {last.replace('hop', 'hop ')} BM25 / E5 | words of later queries |"
    md += ["", "## Mean ± SD over seeds", "", head, "|" + "---|" * (head.count("|") - 1)]
    for o in opts:
        rs = list(by[o].values())
        g = lambda k: [x[k] for x in rs]
        line = f"| {o} | {len(rs)} | {fmt(g('bm25_all_found'))} | {fmt(g('e5_all_found'))} |"
        if not cfg["score_is_all_found"]:
            line += f" {fmt(g('table1_score'))} |"
        line += (f" {fmt(g(f'bm25_recall_{first}'), 3)} / {fmt(g(f'e5_recall_{first}'), 3)} |"
                 f" {fmt(g(f'bm25_recall_{last}'), 3)} / {fmt(g(f'e5_recall_{last}'), 3)} |"
                 f" {' / '.join(fmt(g(f'words_hop{h + 1}_query'), 1) for h in range(1, nh))} |")
        md.append(line)
    if "Baseline" in by:
        md += ["", f"## Gain over the Baseline of the same seed ({measure}, points)", "",
               "| optimizer | gain on BM25 | gain on E5 (same queries) | share kept |", "|---|---|---|---|"]
        for o in opts:
            if o == "Baseline":
                continue
            seeds = sorted(set(by[o]) & set(by["Baseline"]))
            if not seeds:
                continue
            gb = [by[o][s]["bm25_all_found"] - by["Baseline"][s]["bm25_all_found"] for s in seeds]
            ge = [by[o][s]["e5_all_found"] - by["Baseline"][s]["e5_all_found"] for s in seeds]
            kept = f"{100 * st.mean(ge) / st.mean(gb):.0f} %" if st.mean(gb) > 0 else "n/a"
            md.append(f"| {o} | {fmt(gb)} | {fmt(ge)} | {kept} |")
    with open(os.path.join(args.out, f"{args.bench}_replay_recall.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    if len(good) < len(runs):
        sys.exit(1)


if __name__ == "__main__":
    main()
