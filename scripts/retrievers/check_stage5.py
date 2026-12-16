"""Checks C15-C19 of Retriever_Extension_Plan.md after stage 5 jobs (GEPA and GEPA+Merge optimized on E5). Login node.

  .venv/bin/python -m scripts.retrievers.check_stage5 --bench hover            # seeds 0-2, whatever exists so far
  .venv/bin/python -m scripts.retrievers.check_stage5 --bench hotpot --seeds 1

Reads what the jobs wrote, wherever this script is run from (main checkout or the ~/gepa-dev worktree):
  --exp      ~/e5_runs                 run folders, their caches and search logs
  --results  ~/gepa-artifac/results    evaluation outputs (the stage 5 jobs ran in ~/gepa-artifac) and stage 2's Baselines
  --logs     ~/gepa-artifac/logs       job logs  logs/e5-<bench>-s<seed>-<job>.out (the newest job if there are several)

Per job (C15, C18): the job log's commit has no uncommitted changes (or the job is listed in --dirty_ok after a check
  by hand that only docs were dirty), the smoke test passed, no watchdog stop, no 'Waiting for' a cache source, and every
  line of the job's own commands file (the read-only copy named in its start line) has exactly one exit line, exit 0.
  Exit lines are found anywhere in a line: one printed after a tqdm bar is glued to it.
Per run (~/e5_runs/experiment_runs/seed_<s>/<bench>_<prog>_{GEPA,GEPA-MERGE}_qwen3-8b):
  C15 config.json: retriever e5, the stage 1 index (sha 5d5d4a5f..., nprobe 512), its own search log, no metric-call
      cap; the run log has the eager-load line; the cache was not copied from a source run (cache_from_source_run.txt)
  C16 every line of the run's search log is e5
  C17 GEPA's budget counter total_num_evals (gepa_state.bin) reached the Table 1 budget; overshoot reported (our Table 1
      GEPA runs: +0.4 to +4.1 %); metric-log lines shown for information (they differ from it by -65..+81 in Table 1)
  C18 the run finished (evaluation_results); test score, failed test examples (300 minus scored examples), base and best
      val score, iterations, candidates, proposals, failed proposals; F91 (>= 10 failed proposals and more than
      successful ones) fails
  lost requests: client connection errors (F104) in run_log_stderr.txt, split into search / test at the last write of
      the train and val metric logs; reported (the run is marked †), not failed (plan §1.2 item 4). The split needs the
      original run folders in ~/e5_runs: it uses the metric logs' modification times, which a copy without -p resets
      (packed copies have gzipped logs, so the split is shown as unknown)
Per evaluation of the job (results/retriever_transfer/<bench>/<label>/summary.json):
  C16 only its own retriever in its search log; the program it should have evaluated; C18 300 examples, failed examples
  and examples with too few searches listed (not a failure: plan C18 "or its failures listed"); C19 the E5 Baseline
  r4-r6 inside stage 2's r1-r3 range +- 2.8 (one evaluation's standard error), else it fails.
Exit 0 and PASS when everything exists and passed; 2 and INCOMPLETE when nothing failed but items are missing (jobs
not finished, or wrong folders: check the paths printed at the top); 1 and FAILED when any check failed.
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import re
import statistics
import sys

INDEX_SHA = "5d5d4a5f76739bd2adf017f50693b1f219b7b67a8cdd6e552c5ff5d5120384ae"
BENCH = {"hover": ("hoverBench", "HoverMultiHop", 7051), "hotpot": ("HotpotQABench", "HotpotMultiHop", 6871)}
N_TEST = 300
CAL_SE = 2.8  # one 300-example evaluation's standard error (plan §1.2, C19)
F91_MIN = 10  # failed proposals that, if more than the successful ones, void a run (monitor_gepa.sh MAX_ERR)

fails, missing = [], []


def fail(msg):
    fails.append(msg)
    print("FAIL    ", msg)


def miss(msg):
    missing.append(msg)
    print("missing ", msg)


def first(path_base):
    """The file, or its .gz if only that exists (runs archived into git are gzipped)."""
    for p in (path_base, path_base + ".gz"):
        if os.path.exists(p):
            return p
    return path_base


def read_text(path):
    if not os.path.exists(path):
        return ""
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", errors="replace") as f:
        return f.read()


def jsonl(path):
    if not os.path.exists(path):
        return []
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def count_retriever(path, retriever):
    n = k = 0
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                n += 1
                k += f'"retriever": "{retriever}"' in line
    return n, k


CMD_CUT = 120  # qwen_job.sh prints only ${cmd:0:120} in its exit lines


def expected_commands(path, port):
    """(kind, kind of command, first CMD_CUT characters) of every command line of a commands file, as qwen_job.sh runs
    and prints it: comments, blank lines and 'wait' skipped, {portnum} filled in, a trailing '&' makes it bg."""
    out = []
    for line in read_text(path).splitlines():
        if re.match(r"\s*(#|$)", line) or re.fullmatch(r"\s*wait\s*", line):
            continue
        cmd = line.replace("{portnum}", str(port))
        m = re.fullmatch(r"(.*[^\s&])\s*&\s*", cmd)
        kind, cmd = ("bg", m.group(1)) if m else ("fg", cmd)
        what = "run" if "scripts.run_experiments" in line else "evaluation" if "eval_program" in line else "other"
        out.append((kind, what, cmd[:CMD_CUT]))
    return out


def check_job(a, b, s):
    logs = sorted(glob.glob(os.path.join(a.logs, f"e5-{b}-s{s}-*.out")), key=lambda p: int(re.findall(r"-(\d+)\.out$", p)[0]))
    if not logs:
        miss(f"job log e5-{b}-s{s}-*.out")
        return
    log = read_text(logs[-1])
    job = re.findall(r"-(\d+)\.out$", logs[-1])[0]
    tag = f"job {job} ({b} s{s})"
    start = re.search(r"^start .*?, commit (\S+)( \+ uncommitted changes)?, commands: (\S+)", log, re.M)
    if not start:
        fail(f"{tag}: no start line in {logs[-1]}")
        return
    if start.group(2):
        if job in a.dirty_ok:
            print(f"accepted {tag}: started with uncommitted changes, checked by hand to be docs only (--dirty_ok, T6)")
        else:
            fail(f"{tag}: started with uncommitted changes in the checkout (T6)")
    if "STRICT CHECK PASSED" not in log:
        fail(f"{tag}: the smoke test did not pass")
    # Not anchored at the line start: a line printed after a tqdm bar (no newline) is glued to it.
    wd = re.search(r"=== (watchdog|stopped by the watchdog).*", log)
    if wd:
        fail(f"{tag}: stopped by the watchdog: {wd.group(0)[:150]}")
    if "Waiting for" in log:
        fail(f"{tag}: a run waited for a cache source (C15)")
    exits = re.findall(r"=== \[(bg|fg)\] took (\d+) s, exit (\d+): (.*)$", log, re.M)
    for kind, secs, rc, cmd in exits:
        if rc != "0":
            fail(f"{tag}: [{kind}] exit {rc} after {int(secs) // 60} min: {cmd[:110]}")
    # Every line of the job's own commands file (its read-only copy named in the start line) must have exactly one
    # exit line. The port is qwen_job.sh's PORT = 20000 + job id % 20000.
    want = expected_commands(start.group(3), 20000 + int(job) % 20000)
    if not want:
        fail(f"{tag}: commands file {start.group(3)} missing or empty")
        return
    left = [(k, c[:CMD_CUT]) for k, _, _, c in exits]
    ended = {"run": 0, "evaluation": 0, "other": 0}
    total = {"run": 0, "evaluation": 0, "other": 0}
    for kind, what, cmd in want:
        total[what] += 1
        if (kind, cmd) in left:
            left.remove((kind, cmd))
            ended[what] += 1
    for k, c in left:
        fail(f"{tag}: exit line of a command not in its commands file: [{k}] {c[:110]}")
    others = f", {len(logs) - 1} earlier job log(s) of this item" if len(logs) > 1 else ""
    print(f"job      {tag}: commit {start.group(1)}, smoke {'passed' if 'STRICT CHECK PASSED' in log else 'NOT passed'}, "
          f"{ended['run']}/{total['run']} runs, {ended['evaluation']}/{total['evaluation']} evaluations "
          f"(smoke included), {ended['other']}/{total['other']} other commands ended{others}")
    if ended != total:
        miss(f"{tag}: {sum(total.values()) - sum(ended.values())} of {sum(total.values())} commands never ended "
             f"(running, or stopped by its limit)")


TS = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) ERROR dspy\.utils\.parallelizer: Error for .*Connection error", re.M)


def lost_requests(run):
    """Requests lost to client connection errors (F104), split at the end of the search: (search, test), or test None
    if the split cannot be made (metric logs gzipped or missing, so no modification times). Each lost request leaves
    one example without an answer (scored 0); in the test evaluation that is one test example counted as wrong."""
    import datetime
    times = [datetime.datetime.strptime(t, "%Y/%m/%d %H:%M:%S")
             for t in TS.findall(read_text(first(os.path.join(run, "run_log_stderr.txt"))))]
    logs = [os.path.join(run, "metric_logs", f"{x}.jsonl") for x in ("train", "val")]
    if not all(os.path.exists(p) for p in logs):
        return len(times), None
    end = datetime.datetime.fromtimestamp(max(os.path.getmtime(p) for p in logs)).replace(microsecond=0)
    test = sum(t > end for t in times)
    return len(times) - test, test


def check_run(a, b, s, opt):
    B, P, budget = BENCH[b]
    name = f"{B}_{P}_{opt}_qwen3-8b"
    tag = f"{opt} s{s}"
    run = os.path.join(a.exp, "experiment_runs", f"seed_{s}", name)
    if not os.path.isdir(run):
        miss(f"run {name} seed {s}")
        return
    sl = os.path.join(a.exp, "search_logs", f"seed_{s}", f"{B}_{P}_{opt}.jsonl")
    # C15 provenance
    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg.get("retriever") != "e5":
        fail(f"{tag}: config.json retriever {cfg.get('retriever')!r}")
    if cfg.get("dense_index_sha256") != INDEX_SHA or cfg.get("dense_nprobe") != 512:
        fail(f"{tag}: index {str(cfg.get('dense_index_sha256'))[:12]}, nprobe {cfg.get('dense_nprobe')}")
    if os.path.realpath(str(cfg.get("search_log"))) != os.path.realpath(sl):
        fail(f"{tag}: config.json search log {cfg.get('search_log')}, expected {sl}")
    if "metric_call_cap" in cfg:
        fail(f"{tag}: capped run (metric_call_cap {cfg['metric_call_cap']})")
    log = read_text(first(os.path.join(run, "run_log.txt")))
    if "GEPA_RETRIEVER=e5: search[e5|" not in log:
        fail(f"{tag}: no eager-load line in run_log.txt")
    if os.path.exists(os.path.join(a.exp, "experiment_cache_dirs", f"seed_{s}", name, "cache_from_source_run.txt")):
        fail(f"{tag}: its DSPy cache was copied from a source run (C15)")
    # C17 budget, from GEPA's own counter
    state_file = os.path.join(run, "gepa_state.bin")
    st = pickle.load(open(state_file, "rb")) if os.path.exists(state_file) else None
    calls = st["total_num_evals"] if st else None
    lines = sum(len(jsonl(first(os.path.join(run, "metric_logs", f"{x}.jsonl")))) for x in ("train", "val"))
    if calls is None:
        fail(f"{tag}: no gepa_state.bin")
    elif calls < budget:
        fail(f"{tag}: total_num_evals {calls} < budget {budget}")
    # C18 completion, test, optimization
    score = None
    if os.path.isdir(os.path.join(run, "evaluation_results")):
        with open(os.path.join(run, "evaluation_results", "evaluation_result.txt")) as f:
            score = float(f.read().splitlines()[1].split(",")[0])
        n_failed_test = N_TEST - len({r["idx_in_split"] for r in jsonl(first(os.path.join(run, "metric_logs", "test.jsonl")))})
    else:
        fail(f"{tag}: no evaluation_results (run incomplete)")
        n_failed_test = "?"
    proposals = len(re.findall(r"^Iteration \d+: Proposed new instruction", log, re.M))
    failed_props = log.count("Exception during instruction proposal")
    other_exc = log.count("Exception during optimization")
    if failed_props >= F91_MIN and failed_props > proposals:
        fail(f"{tag}: {failed_props} failed proposals against {proposals} successful ones (F91)")
    # C16 search log
    n, e5 = count_retriever(sl, "e5")
    if n == 0 or e5 != n:
        fail(f"{tag}: search log {e5} of {n} lines e5")
    val = st["program_full_scores_val_set"] if st else []
    print(f"run      {tag:13s}: test {score}, failed test examples {n_failed_test}, val base {val[0] if val else '?'} "
          f"best {max(val) if val else '?'}, total_num_evals {calls} ({100 * (calls - budget) / budget:+.1f} % over {budget}; "
          f"metric-log lines {lines}), iterations {st['i'] if st else '?'}, candidates {st['num_full_ds_evals'] if st else '?'}, "
          f"proposals {proposals}, failed proposals {failed_props}, other exceptions {other_exc}, searches {n} all e5"
          if calls is not None else f"run      {tag:13s}: incomplete (no state)")
    # Lost requests (plan §1.2 item 4): reported, not failed. Any loss marks the run †; a test loss also bounds how
    # much its test score can be too low.
    srch, test = lost_requests(run)
    if srch or test:
        bound = f"; test score up to {100 * test / N_TEST:.2f} points too low" if test else ""
        print(f"lost     {tag:13s}: {srch} / {test if test is not None else '?'} requests (search / test) lost to client "
              f"connection errors (F104), mark †{bound}")


def check_eval(a, b, s, label, retriever, program):
    d = os.path.join(a.results, "retriever_transfer", b, label)
    f = os.path.join(d, "summary.json")
    if not os.path.exists(f):
        miss(f"evaluation {label}")
        return None
    sm = json.load(open(f))
    if sm.get("retrievers_in_log") != [retriever] or sm.get("untagged_search_lines"):
        fail(f"{label}: retrievers {sm.get('retrievers_in_log')}, untagged lines {sm.get('untagged_search_lines')}")
    if sm.get("retriever") != retriever:
        fail(f"{label}: retriever {sm.get('retriever')!r}, expected {retriever}")
    if not (sm.get("program") == program if program == "baseline" else program in str(sm.get("program"))):
        fail(f"{label}: program {sm.get('program')}, expected {program}")
    if sm.get("n_examples") != N_TEST:
        fail(f"{label}: {sm.get('n_examples')} examples")
    if "uncommitted" in str(sm.get("commit")) and str(sm.get("job")) not in a.dirty_ok:
        fail(f"{label}: ran with uncommitted changes ({sm.get('commit')})")
    listed = f", failed {sm['n_failed']}, too few searches {sm['examples_with_too_few_searches']}" \
        if sm.get("n_failed") or sm.get("examples_with_too_few_searches") else ", no failures"
    print(f"eval     {label:18s}: score {sm['score']}{listed}, job {sm.get('job')}, commit {sm.get('commit')}")
    return sm["score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", choices=sorted(BENCH), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exp", default=os.environ.get("E5_RUNS", "~/e5_runs"))
    ap.add_argument("--results", default=os.environ.get("E5_RESULTS", "~/gepa-artifac/results"))
    ap.add_argument("--logs", default=os.environ.get("E5_LOGS", "~/gepa-artifac/logs"))
    ap.add_argument("--dirty_ok", nargs="*", default=[], metavar="JOB",
                    help="jobs whose '+ uncommitted changes' was checked by hand to be docs only (record why in the "
                         "plan): their T6 failure, and their evaluations', becomes a note")
    a = ap.parse_args()
    a.dirty_ok = {str(j) for j in a.dirty_ok}
    a.exp, a.results, a.logs = (os.path.abspath(os.path.expanduser(p)) for p in (a.exp, a.results, a.logs))
    print(f"stage 5 checks, {a.bench}, seeds {a.seeds}: runs {a.exp}, evaluations {a.results}, job logs {a.logs}")
    B, P, _ = BENCH[a.bench]
    ref = [json.load(open(os.path.join(a.results, "retriever_transfer", a.bench, f"Baseline_r{r}_e5", "summary.json")))["score"]
           for r in (1, 2, 3)]
    lo, hi = min(ref) - CAL_SE, max(ref) + CAL_SE
    for s in a.seeds:
        check_job(a, a.bench, s)
        for opt in ("GEPA", "GEPA-MERGE"):
            check_run(a, a.bench, s, opt)
        own = f"e5_runs/experiment_runs/seed_{s}/{B}_{P}_%s_qwen3-8b/evaluation_results/optimized_program"
        check_eval(a, a.bench, s, f"GEPAe5_s{s}_bm25", "bm25", own % "GEPA")
        check_eval(a, a.bench, s, f"GEPAMe5_s{s}_bm25", "bm25", own % "GEPA-MERGE")
        check_eval(a, a.bench, s, f"GEPAM_s{s}_e5", "e5",
                   f"results/table1_h100/seed_{s}/{B}_{P}_GEPA-MERGE_qwen3-8b/evaluation_results/optimized_program")
        cal = check_eval(a, a.bench, s, f"Baseline_r{s + 4}_e5", "e5", "baseline")
        if cal is not None:
            inside = lo <= cal <= hi
            print(f"C19      Baseline_r{s + 4}_e5 {cal} against stage 2's {ref} (mean {statistics.mean(ref):.2f}): "
                  f"{'inside' if inside else 'OUTSIDE'} {lo:.2f}-{hi:.2f}")
            if not inside:
                fail(f"Baseline_r{s + 4}_e5 {cal} outside stage 2's range {lo:.2f}-{hi:.2f} (C19): compare this job's "
                     f"away cells with its own Baseline and report the job effect")
    if fails:
        print(f"{len(fails)} FAILED" + (f", {len(missing)} missing" if missing else ""))
        sys.exit(1)
    if missing:
        print(f"INCOMPLETE: {len(missing)} missing, nothing failed")
        sys.exit(2)
    print("PASS")


if __name__ == "__main__":
    main()
