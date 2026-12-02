"""Stage 2 of Retriever_Extension_Plan.md: evaluate one program on the test split with a chosen retriever.

  .venv/bin/python -m scripts.retrievers.eval_program --bench hover --retriever e5 \
      --index_dir /scratch-shared/$USER/retrievers/e5-base-v2 --port <arbor port> \
      --program results/table1_h100/seed_0/hoverBench_HoverMultiHop_GEPA_qwen3-8b/evaluation_results/optimized_program \
      --out results/retriever_transfer/hover/GEPA_s0_e5

--program is a saved optimized_program folder, or "baseline" for the unoptimized program.
The test evaluation is the one of scripts/run_experiments.py: same test split, metric, LM settings
(read from the Table 1 run's config.json), 32 threads, failed examples scored 0. Differences:
  - the retriever comes from GEPA_RETRIEVER, set here before anything is imported;
  - every evaluation gets a fresh DSPy cache (--cache_dir), so repeated evaluations of the same
    program are independent samples, as the Table 1 seeds were;
  - every search() call is logged with the test example it belongs to (search_log.jsonl);
  - per-example scores and retrieved titles go to scores.jsonl, everything else to summary.json.
--out must not exist yet. --strict (for the smoke test) exits 1 if any example failed or any
example has fewer search calls than the program makes.

Replay (stage 1b): --replay_cache <a Table 1 run's .dspy_cache> copies that cache into the fresh
--cache_dir and runs without a server (--port may be left out; the LM then points at a closed port).
With --retriever bm25 every LM request is the one of the logged test evaluation, so every answer
comes from the cache, the scores must equal Table 1's, and search_log.jsonl holds the queries that
run generated. An LM request missing from the cache fails, and the example is counted as failed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = {
    # name in experiment_configs, input field, searches per example, Table 1 run whose config.json holds the LM settings
    "hover": ("hoverBench", "claim", 3, "results/table1_h100/seed_0/hoverBench_HoverMultiHop_Baseline_qwen3-8b/config.json",
              "analysis/outputs/replay_splits/hover_test.json"),
    "hotpot": ("HotpotQABench", "question", 2, "results/table1_h100/seed_0/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b/config.json",
               "analysis/outputs/replay_splits/hotpot_test.json"),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCH), default="hover")
    ap.add_argument("--program", required=True, help='"baseline" or a saved optimized_program folder')
    ap.add_argument("--retriever", choices=["bm25", "e5"], required=True)
    ap.add_argument("--index_dir", default=None, help="dense index folder (e5)")
    ap.add_argument("--port", type=int, default=None, help="port of the Arbor server ({portnum} in qwen_job.sh)")
    ap.add_argument("--replay_cache", default=None, help="a Table 1 run's .dspy_cache to replay from (stage 1b)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir", default=None,
                    help="fresh DSPy cache (default /scratch-shared/$USER/retriever_transfer/dspy_cache/<bench>/<out name>)")
    ap.add_argument("--num_threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N test examples only (smoke test)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--allow_smoke", action="store_true", help="accept a smoke-test index (code tests only)")
    return ap.parse_args()


def git_commit():
    try:
        out = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD"]).returncode != 0
        return out + (" + uncommitted changes" if dirty else "")
    except Exception:
        return None


def main():
    args = parse_args()
    bench_name, field, n_searches, lm_config_file, split_file = BENCH[args.bench]
    out = os.path.abspath(args.out)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} exists and is not empty: every evaluation writes to a new folder")
    os.makedirs(out, exist_ok=True)
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(
        "/scratch-shared", os.environ.get("USER", "user"), "retriever_transfer", "dspy_cache", args.bench, os.path.basename(out)))
    if os.path.exists(cache_dir) and os.listdir(cache_dir):
        sys.exit(f"DSPy cache {cache_dir} is not empty: each evaluation needs a fresh cache")
    if args.port is None and not args.replay_cache:
        sys.exit("--port is needed unless --replay_cache is given")
    if args.replay_cache:
        import shutil
        if not os.path.isdir(args.replay_cache):
            sys.exit(f"--replay_cache {args.replay_cache} is not a readable folder")
        shutil.copytree(args.replay_cache, cache_dir, dirs_exist_ok=True)  # the source stays untouched

    # everything below must be set before dspy or the benchmarks are imported
    os.environ["GEPA_RETRIEVER"] = args.retriever
    if args.retriever != "bm25":
        if not args.index_dir:
            sys.exit("--index_dir is needed for a dense retriever")
        os.environ["GEPA_DENSE_INDEX_DIR"] = os.path.abspath(args.index_dir)
    if args.allow_smoke:
        os.environ["GEPA_DENSE_ALLOW_SMOKE"] = "1"
    log_path = os.path.join(out, "search_log.jsonl")
    os.environ["GEPA_SEARCH_LOG"] = log_path
    for var in ["DSPY_CACHEDIR", "DSP_CACHEDIR", "DSPY_NOTEBOOK_CACHEDIR", "DSP_NOTEBOOK_CACHEDIR"]:
        os.environ[var] = cache_dir
    os.environ.setdefault("GEPA_RETRIEVER_CACHE", os.path.join(cache_dir, "retriever_cache"))
    os.environ.setdefault("OPENAI_API_KEY", "dummy")

    t_start = time.time()
    import dspy
    from gepa_artifact.benchmarks.hover import hover_program
    from gepa_artifact.benchmarks.hover.retrievers import set_search_tag
    from scripts.experiment_configs import get_benchmarks
    from scripts.run_experiments import create_lm

    meta = next(m for m in get_benchmarks() if (m.name or m.benchmark.__name__) == bench_name)
    test_set = meta.benchmark().test_set
    with open(os.path.join(REPO, split_file)) as f:
        ref = json.load(f)
    if [ex[field] for ex in test_set] != [r[field] for r in ref]:
        sys.exit(f"the test split differs from {split_file}: example indices would not match Table 1")
    if args.limit:
        test_set = test_set[: args.limit]

    if args.program == "baseline":
        program, program_kind = meta.program[0], "baseline"
    else:
        program, program_kind = dspy.load(os.path.abspath(args.program)), "saved"
    lm_reset = 0
    predictors = []
    for name, pred in program.named_predictors():
        if getattr(pred, "lm", None) is not None:  # use the LM configured below, as the Table 1 evaluation did
            pred.lm = None
            lm_reset += 1
        ins = pred.signature.instructions
        predictors.append({"name": name, "instruction_sha256": hashlib.sha256(ins.encode()).hexdigest()[:16],
                           "instruction_chars": len(ins), "n_demos": len(pred.demos), "instruction_start": ins[:200]})
    # programs call hover_program.search by name; check that this is the retriever asked for
    for attr in ("retrieve_k", "retrieve_10"):
        f = getattr(program, attr, None)
        if f is not None and f.func is not hover_program.search:
            sys.exit(f"program.{attr} does not call hover_program.search")

    with open(os.path.join(REPO, lm_config_file)) as f:
        lm_config = json.load(f)["lm_config"]
    # replay without a server: port 9 (discard) is closed, so a request missing from the cache fails at once
    lm_config["api_base"] = f"http://localhost:{args.port if args.port is not None else 9}/v1/"
    lm = create_lm(lm_config)
    dspy.configure(lm=lm, adapter=dspy.settings.adapter)

    key_to_idx = {ex[field]: i for i, ex in enumerate(test_set)}

    class Tagged:
        """Labels the search-log lines of each example with its index in the test split."""
        def __call__(self, **kwargs):
            set_search_tag(key_to_idx.get(kwargs[field]))
            try:
                return program(**kwargs)
            finally:
                set_search_tag(None)

    evaluate = dspy.Evaluate(devset=test_set, metric=meta.metric, num_threads=args.num_threads,
                             display_progress=True, max_errors=len(test_set) * 10, provide_traceback=False,
                             return_all_scores=True, return_outputs=True)
    t_eval = time.time()
    score, results, scores = evaluate(Tagged())
    eval_s = time.time() - t_eval

    # per-example output, and the search calls of each example
    calls = {}
    retrievers_seen = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                d = json.loads(line)
                calls[d["tag"]] = calls.get(d["tag"], 0) + 1
                retrievers_seen.add(d["retriever"])
    n_failed = 0
    with open(os.path.join(out, "scores.jsonl"), "w") as f:
        for i, (ex, pred, s) in enumerate(results):
            rec = {"idx": i, "score": float(s), "search_calls": calls.get(i, 0)}
            if args.bench == "hover":
                docs = pred.get("retrieved_docs") if hasattr(pred, "get") else None
                rec["failed"] = docs is None
                rec["titles"] = [d.split(" | ")[0] for d in docs] if docs else None
            else:
                rec["failed"] = pred.get("answer") is None if hasattr(pred, "get") else True
                rec["answer"] = pred.get("answer") if hasattr(pred, "get") else None
                for h in ("hop1_docs", "hop2_docs"):
                    docs = pred.get(h) if hasattr(pred, "get") else None
                    rec[h.replace("docs", "titles")] = [d.split(" | ")[0] for d in docs] if docs else None
            n_failed += rec["failed"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {}
    if args.retriever != "bm25":
        from gepa_artifact.benchmarks.hover.retrievers import read_manifest
        m = read_manifest(os.environ["GEPA_DENSE_INDEX_DIR"])
        manifest = {k: m.get(k) for k in ("model", "revision", "index_type", "nprobe", "index_sha256", "n_passages", "smoke")}
        manifest["nprobe_used"] = int(os.environ.get("GEPA_DENSE_NPROBE") or m["nprobe"])
    too_few = sum(1 for i in range(len(test_set)) if calls.get(i, 0) < n_searches)
    summary = {
        "bench": args.bench, "program": args.program, "program_kind": program_kind, "retriever": args.retriever,
        "index": manifest, "score": score, "n_examples": len(test_set), "n_failed": n_failed,
        "n_correct": sum(scores), "examples_with_too_few_searches": too_few,
        "search_log_lines": sum(calls.values()), "untagged_search_lines": calls.get(None, 0),
        "retrievers_in_log": sorted(retrievers_seen), "predictors": predictors, "predictor_lm_reset": lm_reset,
        "lm_config": {k: v for k, v in lm_config.items() if k != "api_key"}, "num_threads": args.num_threads,
        "dspy_cache": cache_dir, "replay_cache": args.replay_cache, "retriever_cache": os.environ["GEPA_RETRIEVER_CACHE"],
        "eval_s": round(eval_s), "total_s": round(time.time() - t_start), "limit": args.limit,
        "job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename, "commit": git_commit(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{args.bench} {args.program} on {args.retriever}: score {score} ({summary['n_correct']}/{len(test_set)}), "
          f"failed {n_failed}, search lines {summary['search_log_lines']}, eval {summary['eval_s']} s")

    if args.strict:
        problems = []
        if n_failed:
            problems.append(f"{n_failed} failed examples")
        if too_few:
            problems.append(f"{too_few} examples with fewer than {n_searches} search calls")
        if retrievers_seen != {args.retriever}:
            problems.append(f"retrievers in the search log: {sorted(retrievers_seen)}")
        if problems:
            print("STRICT CHECK FAILED: " + "; ".join(problems))
            sys.exit(1)
        print("STRICT CHECK PASSED")


if __name__ == "__main__":
    main()
