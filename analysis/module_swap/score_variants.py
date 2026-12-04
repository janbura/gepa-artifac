"""
Score the module-swap programs of plan section 2.16 on the test set of one task and seed.

Programs: B (Baseline), G (GEPA's returned program, rebuilt from the logs by
rebuild_programs.py), B+m (B with G's instruction in module m) and G-m (G with B's
instruction back in module m), for every module m that G changed.

--mode cache:  no server. Requests that are not in the cache fail (closed port) and are
               counted per example. B and G must give the reported Table 1 score and every
               logged per-example score, with no request outside the cache.
--mode server: the Qwen3-8B server of qwen_job.sh answers the requests not in the cache;
               cached requests get the same answers as before.

The cache folder is our own copy of the run's GEPA cache (never the original).

usage (repo root, main environment):
  .venv/bin/python -m analysis.module_swap.score_variants --task hotpot --seed 0 \
      --programs analysis/outputs/module_swap_programs.json --results results/table1_h100 \
      --cache ~/slawek/work/cache/hotpot_s0 --mode cache --out ~/slawek/work/out/cache_hotpot_s0.json
"""

import argparse
import copy
import gzip
import json
import os
import sys
import threading
import time

TASKS = {
    "hotpot": ("HotpotQABench", "HotpotMultiHop", "HotpotQABench_HotpotMultiHop"),
    "hover": ("hoverBench", "HoverMultiHop", "hoverBench_HoverMultiHop"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--programs", required=True)
    p.add_argument("--results", required=True, help="folder with seed_<s>/<run>/ of the Table 1 runs")
    p.add_argument("--cache", required=True, help="our copy of the GEPA run's cache folder (has .dspy_cache)")
    p.add_argument("--mode", required=True, choices=["cache", "server"])
    p.add_argument("--port", type=int, default=None, help="server port (mode server); qwen_job.sh fills in {portnum}")
    p.add_argument("--variants", default="all", help="comma list, e.g. B,G,B+final_answer (default: all)")
    p.add_argument("--extra", action="append", default=[],
                   help="extra program NAME=MODULE:FILE = B with the instruction in FILE for MODULE "
                        "(plan 2.17 B2, e.g. B+C=final_answer.predict:analysis/module_swap/control_answer_instruction.txt)")
    p.add_argument("--require_ok", action="store_true", help="exit 1 if a check fails")
    p.add_argument("--num_threads", type=int, default=32)
    p.add_argument("--out", required=True)
    return p.parse_args()


def read_text(path):
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    return gzip.open(path + ".gz", "rt", encoding="utf-8").read()


def logged_test_scores(run_dir):
    # first record per test index, as GEPA/dspy logged it during the original run
    scores = {}
    for line in read_text(os.path.join(run_dir, "metric_logs", "test.jsonl")).splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        i = d.get("idx_in_split")
        if i is not None and i not in scores:
            scores[i] = float(d["metric_output"])
    return scores


def reported_score(run_dir):
    lines = read_text(os.path.join(run_dir, "evaluation_results", "evaluation_result.txt")).splitlines()
    return float(dict(zip(lines[0].split(","), lines[1].split(",")))["score"])


def main():
    args = parse_args()
    bench_name, prog_name, run_prefix = TASKS[args.task]
    seed_dir = os.path.join(args.results, f"seed_{args.seed}")
    gepa_dir = os.path.join(seed_dir, f"{run_prefix}_GEPA_qwen3-8b")
    base_dir = os.path.join(seed_dir, f"{run_prefix}_Baseline_qwen3-8b")

    cache_dir = os.path.join(os.path.abspath(os.path.expanduser(args.cache)), ".dspy_cache")
    if not os.path.isdir(cache_dir):
        sys.exit(f"no .dspy_cache in {args.cache}")
    # the original run caches live in experiment_cache_dirs/ (on scur0934 and in copies of it); never write there
    if "/experiment_cache_dirs/" in cache_dir:
        sys.exit("use our own copy of the cache, not the original folder")
    for var in ["DSPY_CACHEDIR", "DSP_CACHEDIR", "DSPY_NOTEBOOK_CACHEDIR", "DSP_NOTEBOOK_CACHEDIR"]:
        os.environ[var] = cache_dir
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    # our Table 1 runs had the timeout in the cache key, so it stays in (plan 2.16)
    os.environ.pop("GEPA_REPLAY_CACHE", None)

    import dspy
    from scripts.experiment_configs import get_benchmarks
    from scripts.run_experiments import create_lm

    rebuilt = [r for r in json.load(open(args.programs, encoding="utf-8"))
               if r["run_dir"] == f"{run_prefix}_GEPA_qwen3-8b" and r["seed"] == args.seed]
    if len(rebuilt) != 1 or rebuilt[0]["problems"]:
        sys.exit(f"no clean rebuilt program for {run_prefix} seed {args.seed}")
    gepa_instr = rebuilt[0]["gepa_instructions"]
    base_text_in_log = rebuilt[0]["baseline_text_in_log"]

    meta = [m for m in get_benchmarks() if (m.name or m.benchmark.__name__) == bench_name][0]
    base_prog = [p for p in meta.program if getattr(p, "_name", p.__class__.__name__) == prog_name][0]
    base_instr = {name: pred.signature.instructions for name, pred in base_prog.named_predictors()}

    # the Baseline text GEPA saw for an unchanged module must be the one in the program code
    checks = []
    for name, text in base_text_in_log.items():
        checks.append({"check": f"baseline text of {name} in the log equals the code", "ok": text == base_instr.get(name)})
    for name in gepa_instr:
        if name not in base_instr:
            sys.exit(f"module {name} of the rebuilt program is not in {prog_name}")

    changed = sorted(gepa_instr)
    variants = {"B": {}, "G": dict(gepa_instr)}
    for name in changed:
        short = name.replace(".predict", "")
        variants[f"B+{short}"] = {name: gepa_instr[name]}
        variants[f"G-{short}"] = {k: v for k, v in gepa_instr.items() if k != name}
    # plan 2.17 B2: B with a hand-written instruction in one module
    for spec in args.extra:
        vname, rest = spec.split("=", 1)
        module, path = rest.split(":", 1)
        if module not in base_instr or vname in variants:
            sys.exit(f"bad --extra {spec}")
        text = open(path, encoding="utf-8").read().strip()
        variants[vname] = {module: text}
    if args.variants != "all":
        wanted = args.variants.split(",")
        missing = [v for v in wanted if v not in variants]
        if missing:
            sys.exit(f"unknown variants {missing}; known: {list(variants)}")
        variants = {k: variants[k] for k in wanted}

    lm_config = json.load(open(os.path.join(gepa_dir, "config.json"), encoding="utf-8"))["lm_config"]
    lm_config = dict(lm_config)
    lm_config["api_key"] = "dummy"
    if args.mode == "cache":
        lm_config["api_base"] = "http://127.0.0.1:9/v1/"  # nothing listens there: a request outside the cache fails
    else:
        if args.port is None:
            sys.exit("--port is needed in mode server")
        lm_config["api_base"] = f"http://localhost:{args.port}/v1/"

    benchmark = meta.benchmark()
    test_set = benchmark.test_set
    print(f"{bench_name} seed {args.seed}: {len(test_set)} test examples, modules changed by GEPA: {changed}, mode {args.mode}")

    lm = create_lm(lm_config)
    dspy.configure(lm=lm, adapter=dspy.settings.adapter)

    errors = {}
    lock = threading.Lock()

    class Recorder(dspy.Module):
        # runs the program and keeps the error type of every example that raised
        def __init__(self, prog, key):
            super().__init__()
            self.prog = prog
            self.key = key

        def forward(self, **kwargs):
            try:
                return self.prog(**kwargs)
            except Exception as e:
                with lock:
                    errors.setdefault(self.key, {})[json.dumps(kwargs, sort_keys=True, default=str)] = type(e).__name__
                raise

    index_of = {json.dumps(dict(ex.inputs()), sort_keys=True, default=str): i for i, ex in enumerate(test_set)}

    out = {"task": args.task, "seed": args.seed, "mode": args.mode, "n_test": len(test_set),
           "modules_changed": changed, "checks": checks, "variants": {}}

    for vname, instr in variants.items():
        prog = copy.deepcopy(base_prog)
        for name, pred in prog.named_predictors():
            if name in instr:
                pred.signature = pred.signature.with_instructions(instr[name])
        used = {name: pred.signature.instructions for name, pred in prog.named_predictors()}
        evaluate = dspy.Evaluate(devset=test_set, metric=meta.metric, num_threads=args.num_threads,
                                 display_progress=False, max_errors=len(test_set) * 10,
                                 provide_traceback=False, return_all_scores=True, return_outputs=True)
        t0 = time.time()
        score, results, per_example = evaluate(Recorder(prog, vname))
        err = {}
        for k, etype in errors.get(vname, {}).items():
            err[index_of.get(k, -1)] = etype
        preds = []
        for ex, pred, sc in results:
            d = {}
            for f in ["answer", "hop1_docs", "hop2_docs", "retrieved_docs"]:
                if pred is not None and f in pred:
                    d[f] = pred[f]
            preds.append(d)
        out["variants"][vname] = {
            "score": float(score),
            "per_example": [float(s) for s in per_example],
            "errors": {str(k): v for k, v in sorted(err.items())},
            "n_errors": len(err),
            "instructions": used,
            "predictions": preds,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{vname}: score {float(score):.2f}, examples that raised {len(err)} "
              f"({', '.join(sorted(set(err.values()))) or '-'}), {time.time() - t0:.0f} s")

    # rebuild check: B and G against the original runs
    for vname, run_dir in [("B", base_dir), ("G", gepa_dir)]:
        if vname not in out["variants"]:
            continue
        v = out["variants"][vname]
        logged = logged_test_scores(run_dir)
        same = sum(1 for i, s in enumerate(v["per_example"]) if i in logged and logged[i] == s)
        not_logged = sorted(i for i in range(len(v["per_example"])) if i not in logged)
        raised = sorted(int(k) for k in v["errors"])
        # plan 2.16 (fixed 2026-12-01 17:10, see the deviation there): reported score, every logged
        # per-example score, and no request outside the cache. A parse error (ValueError) of a cached
        # answer is not a request outside the cache; such examples are listed.
        request_errors = sorted(int(k) for k, e in v["errors"].items() if e != "ValueError")
        out["checks"].append({
            "check": f"{vname} reproduces the reported score and the logged per-example scores",
            "reported": reported_score(run_dir), "rebuilt": v["score"],
            "logged_examples": len(logged), "same_as_logged": same,
            "examples_not_logged": not_logged, "examples_that_raised": raised,
            "request_errors": request_errors,
            "parse_errors_on_logged_examples": [i for i in raised if i in logged and i not in request_errors],
            "ok": abs(reported_score(run_dir) - v["score"]) < 1e-6 and same == len(logged)
                  and (args.mode == "server" or not request_errors),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for c in out["checks"]:
        print(("OK  " if c["ok"] else "FAIL"), c["check"], {k: v for k, v in c.items() if k not in ("check", "ok", "examples_not_logged")})
    if args.require_ok and not all(c["ok"] for c in out["checks"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
