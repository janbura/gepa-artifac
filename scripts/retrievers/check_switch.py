"""Checks of the retriever switch (Retriever_Extension_Plan.md, C1, C3, C8 in part). Needs no LM server.

  # C1, login node (about 2 min, 4 GB RAM): the default is still the artifact's BM25 search
  .venv/bin/python -m scripts.retrievers.check_switch --mode bm25
  # C3 and the dense path, after stage 1 (index_job.sh runs it at its end)
  .venv/bin/python -m scripts.retrievers.check_switch --mode e5 --index_dir /scratch-shared/$USER/retrievers/e5-base-v2

The script sets the retriever variables itself before anything of the benchmarks is imported,
and uses a fresh retriever cache in a temporary folder, so no cached result can hide a difference.

bm25 mode:
  - search is the memoized BM25 function, under the memoize name it had before the switch existed
    (so existing retriever caches stay valid);
  - hop 1 (query = claim / question, k = 7) is deterministic, so search() must return exactly the
    passages logged by the Table 1 Baselines (HoVer and HotpotQA, seed 0) for every test example;
  - a program pickles search by reference, and unpickles to the current search.
e5 mode:
  - the memoize name differs from BM25's (C3), results have the right form, every call is logged;
  - the hop-1 recall@7 through search() equals the one the index builder measured (index_report.json);
  - a saved GEPA program, unpickled, calls the dense search.
"""
import argparse
import gzip
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BM25_MEMOIZE_NAME = "gepa_artifact.benchmarks.hover.hover_program.search"
RUN = "results/table1_h100/seed_0/{}_Baseline_qwen3-8b/metric_logs/test.jsonl.gz"


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


def logged_hop1(bench):
    """idx_in_split -> the first 7 passages of the logged prediction."""
    out = {}
    with gzip.open(os.path.join(REPO, RUN.format(bench)), "rt") as f:
        for line in f:
            d = json.loads(line)
            p = d["prediction"]
            out[d["idx_in_split"]] = p["retrieved_docs"][:7] if "retrieved_docs" in p else p["hop1_docs"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bm25", "e5"], required=True)
    ap.add_argument("--index_dir", default=None)
    ap.add_argument("--n", type=int, default=300, help="test examples per benchmark")
    ap.add_argument("--report", default=os.path.join(REPO, "results/retriever_transfer/index_report.json"))
    ap.add_argument("--allow_smoke", action="store_true", help="accept a smoke-test index (tests of the code only)")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="check_switch_")
    os.environ["GEPA_RETRIEVER_CACHE"] = os.path.join(tmp, "retriever_cache")
    os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tmp, "dspy_cache"))
    os.environ.pop("GEPA_SEARCH_LOG", None)
    os.environ.pop("GEPA_RETRIEVER", None)
    log_path = os.path.join(tmp, "search_log.jsonl")
    if args.mode == "e5":
        if not args.index_dir:
            fail("--index_dir is needed in e5 mode")
        os.environ.update(GEPA_RETRIEVER="e5", GEPA_DENSE_INDEX_DIR=args.index_dir, GEPA_SEARCH_LOG=log_path)
        if args.allow_smoke:
            os.environ["GEPA_DENSE_ALLOW_SMOKE"] = "1"

    import cloudpickle
    from gepa_artifact.benchmarks.hover import hover_program as hp
    from gepa_artifact.benchmarks.hover.hover_program import HoverMultiHop
    from gepa_artifact.benchmarks.hotpotQA import hotpot_program
    results = {}

    with open(os.path.join(REPO, "analysis/outputs/replay_splits/hover_test.json")) as f:
        hover_test = json.load(f)
    with open(os.path.join(REPO, "analysis/outputs/replay_splits/hotpot_test.json")) as f:
        hotpot_test = json.load(f)

    # the same search object everywhere, also in HotpotQA's import and in a new program
    prog = HoverMultiHop()
    if not (hotpot_program.search is hp.search and prog.retrieve_k.func is hp.search):
        fail("HotpotQA or a new program does not use hover_program.search")
    blob = cloudpickle.dumps(prog)
    if b"retrievers" in blob or b"bm25s" in blob:
        fail("search was pickled by value, not by reference")
    if cloudpickle.loads(blob).retrieve_k.func is not hp.search:
        fail("an unpickled program does not call hover_program.search")
    results["pickle_by_reference"] = True

    if args.mode == "bm25":
        if hp.RETRIEVER != "bm25" or not hasattr(hp.search, "__cache_key__") or hasattr(hp.search, "dense"):
            fail("search is not the plain memoized BM25 function")
        name = hp.search.__cache_key__("x", 7)[0]
        if name != BM25_MEMOIZE_NAME:
            fail(f"BM25 memoize name changed: {name}")
        results["C1_memoize_name_unchanged"] = name
        for bench, test, field in [("hoverBench_HoverMultiHop", hover_test, "claim"),
                                   ("HotpotQABench_HotpotMultiHop", hotpot_test, "question")]:
            logged = logged_hop1(bench)
            same = diff = 0
            for ex in test[: args.n]:
                i = int(ex["idx"])
                if i not in logged:
                    continue
                got = hp.search(ex[field], 7).passages
                if got == logged[i]:
                    same += 1
                else:
                    diff += 1
                    if diff <= 3:
                        print(f"  {bench} idx {i}: search differs from the logged hop-1 passages")
            results[f"C1_hop1_equal_{bench}"] = f"{same}/{same + diff}"
            if diff or not same:
                fail(f"{bench}: {diff} of {same + diff} hop-1 results differ from Table 1")
    else:
        inner = hp.search.__wrapped__  # the search-log wrapper sits on top
        name = inner.__cache_key__("x", 7)[0]
        if name == BM25_MEMOIZE_NAME or not name.startswith("search[e5|"):
            fail(f"dense memoize name {name!r} is not separate from BM25's")
        results["C3_memoize_name"] = name
        import dspy
        sys.modules.setdefault("langProBe", sys.modules["gepa_artifact.benchmarks"])
        loaded = dspy.load(os.path.join(REPO, "results/table1_h100/seed_0/hoverBench_HoverMultiHop_GEPA_qwen3-8b/evaluation_results/optimized_program"))
        if loaded.retrieve_k.func is not hp.search or loaded.retrieve_10.func is not hp.search:
            fail("the unpickled GEPA program does not call the dense search")
        results["C8_saved_program_uses_dense"] = True
        sys.path.insert(0, os.path.join(REPO, "scripts", "retrievers"))
        from build_dense_index import normalize_text
        rec, calls, short = [], 0, 0
        for ex in hover_test[: args.n]:
            out = hp.search(ex["claim"], 7).passages
            calls += 1
            short += len(out) < 7  # a duplicate passage in the top 7 is dropped, as in the BM25 search
            if not out or not all(" | " in p for p in out):
                fail(f"bad result for idx {ex['idx']}: {out[:1]}")
            gold = {normalize_text(t) for t in ex["gold_titles"]}
            found = {normalize_text(p.split(" | ")[0].strip()) for p in out}
            rec.append(len(gold & found) / len(gold))
        lines = [json.loads(x) for x in open(log_path)]
        if len(lines) != calls or any(x["retriever"] != "e5" or not x["titles"] for x in lines):
            fail(f"search log has {len(lines)} lines for {calls} calls, or wrong fields")
        results["search_log_lines"] = len(lines)
        results["results_with_fewer_than_7_passages"] = short
        r = sum(rec) / len(rec)
        results["hop1_recall_at_7_via_search"] = round(r, 4)
        if os.path.exists(args.report) and args.n >= 300:
            built = json.load(open(args.report))["checks"]["C6_hop1_recall"]["dense_ivf_recall_at_7"]
            results["hop1_recall_at_7_in_index_report"] = built
            # the builder encodes its check queries on the GPU in fp16, search() on the CPU in fp32,
            # so a few near-ties may flip; a larger gap means the two paths differ
            if abs(built - r) > 0.01:
                fail(f"hop-1 recall through search() {r:.4f} differs from the index report's {built}")

    print(json.dumps(results, indent=1))
    print("PASS")


if __name__ == "__main__":
    main()
