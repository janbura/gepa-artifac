"""Checks C15-C19 of Retriever_Extension_Plan.md after stage 5 jobs (GEPA and GEPA+Merge optimized on E5). Login node.

  .venv/bin/python -m scripts.retrievers.check_stage5 --bench hover            # seeds 0-2, whatever exists so far
  .venv/bin/python -m scripts.retrievers.check_stage5 --bench hotpot --seeds 1

Per run (~/e5_runs/experiment_runs/seed_<s>/<bench>_<prog>_{GEPA,GEPA-MERGE}_qwen3-8b):
  C15 config.json names e5 with the stage 1 index (sha 5d5d4a5f..., nprobe 512) and no metric-call cap; the run log has
      the eager-load line and never waited for a cache source
  C16 every line of the run's search log is e5
  C17 metric calls (train + val lines of metric_logs) reached the Table 1 budget; overshoot reported
  C18 test score, failed test examples (no metric line), proposals and failed proposals
Per evaluation of the job (results/retriever_transfer/<bench>/<label>/summary.json):
  C16 retrievers in its search log, C18 examples and failures, C19 the E5 Baseline against stage 2's r1-r3.
Prints one line per item and FAIL lines; exits 1 if any check fails. Items that do not exist yet are listed as missing.
"""
import argparse
import gzip
import json
import os
import re
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.expanduser(os.environ.get("E5_RUNS", "~/e5_runs"))  # E5_RUNS / E5_RESULTS: other folders, for tests
RESULTS = os.environ.get("E5_RESULTS", os.path.join(REPO, "results"))
INDEX_SHA = "5d5d4a5f76739bd2adf017f50693b1f219b7b67a8cdd6e552c5ff5d5120384ae"
BENCH = {"hover": ("hoverBench", "HoverMultiHop", 7051), "hotpot": ("HotpotQABench", "HotpotMultiHop", 6871)}
N_TEST = 300

fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL", msg)


def lines(path):
    if not os.path.exists(path):
        return []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def first(path_base):
    for p in (path_base, path_base + ".gz"):
        if os.path.exists(p):
            return p
    return path_base


def check_run(b, s, opt):
    B, P, budget = BENCH[b]
    name = f"{B}_{P}_{opt}_qwen3-8b"
    run = os.path.join(EXP, "experiment_runs", f"seed_{s}", name)
    if not os.path.isdir(run):
        print(f"missing  run {name} seed {s}")
        return
    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg.get("retriever") != "e5":
        fail(f"{name} s{s}: config.json retriever {cfg.get('retriever')!r}")
    if cfg.get("dense_index_sha256") != INDEX_SHA or cfg.get("dense_nprobe") != 512:
        fail(f"{name} s{s}: index {str(cfg.get('dense_index_sha256'))[:12]}, nprobe {cfg.get('dense_nprobe')}")
    if "metric_call_cap" in cfg:
        fail(f"{name} s{s}: capped run (metric_call_cap {cfg['metric_call_cap']})")
    log = open(first(os.path.join(run, "run_log.txt")), "rb").read().decode("utf-8", "replace")
    if "GEPA_RETRIEVER=e5: search[e5|" not in log:
        fail(f"{name} s{s}: no eager-load line in run_log.txt")
    if "Waiting for" in log:
        fail(f"{name} s{s}: waited for a cache source")
    base = re.search(r"Base program full valset score: ([0-9.]+)", log)
    proposals = len(re.findall(r"^Iteration \d+: Proposed new instruction", log, re.M))
    failed_props = log.count("Exception during instruction proposal")
    iters = re.findall(r"^Iteration (\d+):", log, re.M)
    calls = sum(len(lines(first(os.path.join(run, "metric_logs", f"{x}.jsonl")))) for x in ("train", "val"))
    if calls < budget:
        fail(f"{name} s{s}: {calls} metric calls, budget {budget}")
    test = lines(first(os.path.join(run, "metric_logs", "test.jsonl")))
    scored = {r["idx_in_split"] for r in test}
    done = os.path.isdir(os.path.join(run, "evaluation_results"))
    score = None
    if done:
        with open(os.path.join(run, "evaluation_results", "evaluation_result.txt")) as f:
            score = float(f.read().splitlines()[1].split(",")[0])
    else:
        fail(f"{name} s{s}: no evaluation_results (run incomplete)")
    sl = os.path.join(EXP, "search_logs", f"seed_{s}", f"{B}_{P}_{opt}.jsonl")
    n = e5 = 0
    if os.path.exists(sl):
        with open(sl) as f:
            for l in f:
                n += 1
                e5 += '"retriever": "e5"' in l
    if n == 0 or e5 != n:
        fail(f"{name} s{s}: search log {e5} of {n} lines e5")
    print(f"run      {opt:10s} s{s}: test {score}, base val {base.group(1) if base else '?'}, metric calls {calls} "
          f"({100 * (calls - budget) / budget:+.1f} % over {budget}), iterations {int(iters[-1]) if iters else 0}, "
          f"proposals {proposals}, failed proposals {failed_props}, failed test examples {N_TEST - len(scored) if done else '?'}, "
          f"searches {n} all e5: {e5 == n and n > 0}")


def check_eval(b, label, retriever):
    d = os.path.join(RESULTS, "retriever_transfer", b, label)
    f = os.path.join(d, "summary.json")
    if not os.path.exists(f):
        print(f"missing  evaluation {label}")
        return None
    sm = json.load(open(f))
    if sm.get("retrievers_in_log") != [retriever] or sm.get("untagged_search_lines"):
        fail(f"{label}: retrievers {sm.get('retrievers_in_log')}, untagged lines {sm.get('untagged_search_lines')}")
    if sm.get("n_examples") != N_TEST:
        fail(f"{label}: {sm.get('n_examples')} examples")
    if sm.get("examples_with_too_few_searches"):
        fail(f"{label}: {sm['examples_with_too_few_searches']} examples with too few searches")
    print(f"eval     {label:18s}: score {sm['score']}, failed {sm['n_failed']}, job {sm.get('job')}, commit {sm.get('commit')}")
    return sm["score"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCH), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    ref = [json.load(open(os.path.join(REPO, "results/retriever_transfer", a.bench, f"Baseline_r{r}_e5/summary.json")))["score"]
           for r in (1, 2, 3)]
    for s in a.seeds:
        for opt in ("GEPA", "GEPA-MERGE"):
            check_run(a.bench, s, opt)
        check_eval(a.bench, f"GEPAe5_s{s}_bm25", "bm25")
        check_eval(a.bench, f"GEPAMe5_s{s}_bm25", "bm25")
        check_eval(a.bench, f"GEPAM_s{s}_e5", "e5")
        cal = check_eval(a.bench, f"Baseline_r{s + 4}_e5", "e5")
        if cal is not None:  # C19: inside stage 2's range +- 2.8 (one evaluation's standard error)
            lo, hi = min(ref) - 2.8, max(ref) + 2.8
            print(f"C19      Baseline_r{s + 4}_e5 {cal} against stage 2's {ref} (mean {statistics.mean(ref):.2f}): "
                  f"{'inside' if lo <= cal <= hi else 'OUTSIDE'} {lo:.2f}-{hi:.2f}")
    print("PASS" if not fails else f"{len(fails)} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
