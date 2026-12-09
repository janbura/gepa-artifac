"""
Score a set of programs on the test set of one task (plan sections 2.17 and 2.18).

A program is the task's Baseline program with, per module, an instruction and/or a list of
few-shot demos put in. The programs of one call are scored one after the other and share
one DSPy cache, so two programs that send the same request get the same answer.

--mode cache:  no server; a request that is not in the cache fails (closed port). Used to
               check that a rebuilt program reproduces a logged run: --check NAME=RUN_DIR
               compares the reported score and every logged per-example test score.
--mode server: the Qwen3-8B server of qwen_job.sh answers what is not in the cache.
--new-cache:   the cache folder must not exist yet and is created (a fresh, shared cache).
--continue-from FILE.partial: second job of a scoring that hit its time limit, on the first job's cache.
               The first job's finished programs keep their first-job record; they are scored again
               from the cache only to count how many examples come out the same.

PUPA (task "pupa") needs the external model of plan 2.10: run it inside scripts/snellius/pupa_job.sh
with PUPA_ANSWER_REASONING_EFFORT and PUPA_JUDGE_REASONING_EFFORT set as in the PUPA runs.

spec file: {"task": "hotpot"|"hover"|"aime"|"livebench"|"pupa", "seed": 0, "lm_config_from": RUN_DIR,
            "programs": {NAME: {"instructions": {module: text}, "demos": {module: [ {...}, ... ]}}}}

usage (repo root, main environment):
  .venv/bin/python -m analysis.stopping.score_programs --spec SPEC.json --cache DIR --mode server \
      --port {portnum} --out OUT.json [--programs A,B] [--new-cache] [--check NAME=RUN_DIR ...]
"""

import argparse
import copy
import json
import os
import sys
import threading
import time

from analysis.module_swap.score_variants import TASKS, logged_test_scores, reported_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--cache", required=True, help="folder that holds (or will hold) .dspy_cache")
    p.add_argument("--new-cache", action="store_true")
    p.add_argument("--continue-from", help="the .partial file of a job that hit its time limit; --cache must be that job's cache")
    p.add_argument("--mode", required=True, choices=["cache", "server"])
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--programs", default="all", help="comma list of program names (default: all, in spec order)")
    p.add_argument("--check", action="append", default=[], help="NAME=RUN_DIR: NAME must reproduce the test log of RUN_DIR")
    p.add_argument("--num_threads", type=int, default=32)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None, help="smoke test only: the first N test examples (the output is marked, it is no result)")
    return p.parse_args()


def main():
    args = parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))
    bench_name, prog_name, _ = TASKS[spec["task"]]

    cache_root = os.path.abspath(os.path.expanduser(args.cache))
    cache_dir = os.path.join(cache_root, ".dspy_cache")
    if args.new_cache:
        if os.path.exists(cache_dir):
            sys.exit(f"--new-cache: {cache_dir} already exists")
        os.makedirs(cache_dir)
    elif not os.path.isdir(cache_dir):
        sys.exit(f"no .dspy_cache in {args.cache}")
    if "/scur0934/" in cache_dir or "/slawek/" in cache_dir:
        sys.exit("use our own copy of a cache, not the original folder")
    for var in ["DSPY_CACHEDIR", "DSP_CACHEDIR", "DSPY_NOTEBOOK_CACHEDIR", "DSP_NOTEBOOK_CACHEDIR"]:
        os.environ[var] = cache_dir
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    os.environ.pop("GEPA_REPLAY_CACHE", None)   # as in plan 2.16: the timeout stays in the cache key

    import dspy
    from scripts.experiment_configs import get_benchmarks
    from scripts.run_experiments import create_lm

    meta = [m for m in get_benchmarks() if (m.name or m.benchmark.__name__) == bench_name][0]
    base_prog = [p for p in meta.program if getattr(p, "_name", p.__class__.__name__) == prog_name][0]
    modules = [name for name, _ in base_prog.named_predictors()]

    programs = spec["programs"]
    if args.programs != "all":
        wanted = args.programs.split(",")
        missing = [v for v in wanted if v not in programs]
        if missing:
            sys.exit(f"unknown programs {missing}; known: {list(programs)}")
        programs = {k: programs[k] for k in wanted}
    for name, prog in programs.items():
        for part in ("instructions", "demos"):
            for module in prog.get(part, {}):
                if module not in modules:
                    sys.exit(f"{name}: module {module} is not in {prog_name} ({modules})")

    lm_config = dict(json.load(open(os.path.join(spec["lm_config_from"], "config.json"), encoding="utf-8"))["lm_config"])
    lm_config["api_key"] = "dummy"
    if args.mode == "cache":
        lm_config["api_base"] = "http://127.0.0.1:9/v1/"
    else:
        if args.port is None:
            sys.exit("--port is needed in mode server")
        lm_config["api_base"] = f"http://localhost:{args.port}/v1/"

    benchmark = meta.benchmark()
    test_set = benchmark.test_set
    n_test_full = len(test_set)
    if args.limit is not None:
        test_set = test_set[:args.limit]
    print(f"{bench_name} seed {spec['seed']}: {len(test_set)} test examples, programs {list(programs)}, mode {args.mode}, cache {cache_dir}")

    lm = create_lm(lm_config)
    dspy.configure(lm=lm, adapter=dspy.settings.adapter)

    errors = {}
    lock = threading.Lock()

    class Recorder(dspy.Module):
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

    # test examples with the same inputs (the five copies of an AIME problem, PUPA's repeated rows) form one group:
    # groups[i] is the index of the first test example with the inputs of example i; an error is filed under it
    keys = [json.dumps(dict(ex.inputs()), sort_keys=True, default=str) for ex in test_set]
    index_of = {}
    for i, k in enumerate(keys):
        index_of.setdefault(k, i)
    groups = [index_of[k] for k in keys]

    out = {"task": spec["task"], "seed": spec["seed"], "mode": args.mode, "n_test": len(test_set),
           "new_cache": args.new_cache, "groups": groups, "checks": [], "programs": {}}
    if args.limit is not None:
        out["smoke_test_limit"], out["n_test_full"] = args.limit, n_test_full
    if spec["task"] == "pupa":
        if not os.environ.get("PUPA_EXTERNAL_API_BASE"):
            sys.exit("pupa needs the external model of plan 2.10 (PUPA_EXTERNAL_*; scripts/snellius/pupa_job.sh)")
        out["external"] = {k: v for k, v in os.environ.items()
                           if k.startswith("PUPA_") and "KEY" not in k}
    earlier = {}
    if args.continue_from:
        if args.new_cache:
            sys.exit("--continue-from needs the cache of the first job, not --new-cache")
        first = json.load(open(args.continue_from, encoding="utf-8"))
        if (first["task"], first["seed"], first["mode"], first["n_test"]) != (out["task"], out["seed"], out["mode"], out["n_test"]):
            sys.exit(f"{args.continue_from} is not the same scoring")
        earlier = first["programs"]
        with open(args.out + ".job1.json", "w", encoding="utf-8") as f:
            json.dump(first, f, ensure_ascii=False)
        out["continued"] = {"from": args.continue_from, "first_job_new_cache": first["new_cache"],
                            "programs_of_first_job": list(earlier), "replay": {}}

    for name, prog_spec in programs.items():
        prog = copy.deepcopy(base_prog)
        demo_counts, demo_in_test = {}, 0
        for mod, pred in prog.named_predictors():
            if mod in prog_spec.get("instructions", {}):
                pred.signature = pred.signature.with_instructions(prog_spec["instructions"][mod])
            if mod in prog_spec.get("demos", {}):
                pred.demos = [dspy.Example(**d) for d in prog_spec["demos"][mod]]
                for d in prog_spec["demos"][mod]:
                    for ex in test_set:
                        ins = dict(ex.inputs())
                        if ins and all(k in d and d[k] == v for k, v in ins.items()):
                            demo_in_test += 1
                            break
            demo_counts[mod] = len(pred.demos)
        used = {mod: pred.signature.instructions for mod, pred in prog.named_predictors()}
        metric_errors = []

        def metric(example, prediction, trace=None, _errors=metric_errors):
            # the task's metric unchanged; a metric that raises (PUPA: a failed judge call) is counted
            try:
                return meta.metric(example, prediction, trace)
            except Exception as e:
                with lock:
                    _errors.append(type(e).__name__)
                raise

        evaluate = dspy.Evaluate(devset=test_set, metric=metric, num_threads=args.num_threads,
                                 display_progress=False, max_errors=len(test_set) * 10,
                                 provide_traceback=False, return_all_scores=True, return_outputs=True)
        t0 = time.time()
        try:
            lm.history.clear()
        except Exception:
            pass
        score, results, per_example = evaluate(Recorder(prog, name))
        tokens = {}
        try:   # prompt and answer lengths of the calls that reached the server (a cache hit carries no usage)
            used_tokens = [h.get("usage") or {} for h in lm.history]
            pt = [u["prompt_tokens"] for u in used_tokens if u.get("prompt_tokens")]
            ct = [u["completion_tokens"] for u in used_tokens if u.get("completion_tokens")]
            if pt:
                tokens = {"calls_with_usage": len(pt), "prompt_tokens_mean": round(sum(pt) / len(pt), 1), "prompt_tokens_max": max(pt),
                          "completion_tokens_mean": round(sum(ct) / max(1, len(ct)), 1)}
        except Exception as e:
            tokens = {"error": type(e).__name__}
        err = {index_of.get(k, -1): etype for k, etype in errors.get(name, {}).items()}
        preds = []
        for ex, pred, sc in results:
            d = {}
            for f in ["answer", "hop1_docs", "hop2_docs", "retrieved_docs", "llm_request", "llm_response", "response"]:
                if pred is not None and f in pred:
                    d[f] = pred[f]
            preds.append(d)
        if name in earlier:   # keep the first job's record; the replay from the cache is only a check
            again = [float(s) for s in per_example]
            same = sum(1 for a, b in zip(again, earlier[name]["per_example"]) if a == b)
            out["continued"]["replay"][name] = {"score_first_job": earlier[name]["score"], "score_replay": float(score),
                                                "same_examples": same, "n": len(again), "seconds": round(time.time() - t0, 1)}
            out["programs"][name] = earlier[name]
            print(f"{name}: first job {earlier[name]['score']:.2f}, replay from the cache {float(score):.2f}, {same} of {len(again)} examples the same, {time.time() - t0:.0f} s", flush=True)
            with open(args.out + ".partial", "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False)
            continue
        out["programs"][name] = {
            "score": float(score), "per_example": [float(s) for s in per_example],
            "errors": {str(k): v for k, v in sorted(err.items())}, "n_errors": len(err),
            "metric_errors": len(metric_errors), "metric_error_types": sorted(set(metric_errors)),
            "instructions": used, "n_demos": demo_counts, "demos_that_are_test_examples": demo_in_test,
            "predictions": preds, "seconds": round(time.time() - t0, 1), "tokens": tokens,
            # PAPILLON turns a failed call into empty fields without an error, so empty fields are counted
            "empty_fields": {f: sum(1 for d in preds if f in d and not str(d[f]).strip())
                             for f in sorted({f for d in preds for f in d})},
        }
        print(f"{name}: score {float(score):.2f}, demos {demo_counts}, demos that are test examples {demo_in_test}, "
              f"examples that raised {len(err)} ({', '.join(sorted(set(err.values()))) or '-'}), "
              f"metric calls that raised {len(metric_errors)}, empty fields {out['programs'][name]['empty_fields']}, tokens {tokens}, {time.time() - t0:.0f} s", flush=True)
        with open(args.out + ".partial", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)

    for item in args.check:
        name, run_dir = item.split("=", 1)
        if name not in out["programs"]:
            continue
        v = out["programs"][name]
        logged = logged_test_scores(run_dir)
        same = sum(1 for i, s in enumerate(v["per_example"]) if i in logged and logged[i] == s)
        request_errors = sorted(int(k) for k, e in v["errors"].items() if e != "ValueError")
        out["checks"].append({
            "check": f"{name} reproduces the reported score and the logged per-example scores of {os.path.basename(run_dir)}",
            "reported": reported_score(run_dir), "rebuilt": v["score"],
            "logged_examples": len(logged), "same_as_logged": same,
            "examples_that_raised": sorted(int(k) for k in v["errors"]), "request_errors": request_errors,
            "ok": abs(reported_score(run_dir) - v["score"]) < 1e-6 and same == len(logged)
                  and (args.mode == "server" or not request_errors),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    if os.path.exists(args.out + ".partial"):
        os.remove(args.out + ".partial")
    for c in out["checks"]:
        print(("OK  " if c["ok"] else "FAIL"), c["check"], {k: v for k, v in c.items() if k not in ("check", "ok")})


if __name__ == "__main__":
    main()
