"""
Plan 2.17 part A: checks (a)-(d) and questions T1-T5 (T5 added 17:31) from the per-job summaries of count_tokens.py.

Phases: writing (GEPA's reflection prompts, MIPROv2's proposer), train, val (validation), test,
unmatched (+ ambiguous = example text in two splits). The optimization = writing + train + val;
the test evaluation is not part of it. Tokens = input + output; the server check is left out.

Checks (a job that fails one is listed; its numbers are not used until the cause is written down):
(a) output tokens within 2 % of the server log's generated tokens;
(b) unmatched + ambiguous carry at most 1 % of the job's tokens;
(c) GEPA jobs: answered reflection requests = instruction_proposer_inpouts lines of the two runs;
(d) program requests on train and val <= (metric-log lines of train and val) x modules.

usage: python -I analysis/tokens/summarize_tokens.py --dir <folder with summary_*.json> \
          --jobs analysis/tokens/jobs.json --out-md analysis/outputs/token_accounting.md \
          --out-json analysis/outputs/token_accounting.json
"""

import argparse
import json
import os
import statistics

BENCH_NAMES = {"HotpotQABench": "HotpotQA", "hoverBench": "HoVer", "IFBench": "IFBench",
               "AIMEBench": "AIME", "LiveBenchMathBench": "LiveBench"}
OPT = ["writing", "train", "val"]


def tot(summary, phase, what):
    return summary["totals"].get(phase, {}).get(what, 0)


def tokens(summary, phase):
    return tot(summary, phase, "input_tokens") + tot(summary, phase, "output_tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    specs = json.load(open(args.jobs, encoding="utf-8"))
    S = {}
    for sp in specs:
        S[sp["job"]] = json.load(open(os.path.join(args.dir, f"summary_{sp['job']}.json"), encoding="utf-8"))

    rows = []
    for sp in specs:
        s = S[sp["job"]]
        phases = [k for k in s["totals"] if "|" not in k]
        out_all = sum(tot(s, p, "output_tokens") for p in phases if p != "server_check")
        tok_all = sum(tokens(s, p) for p in phases if p != "server_check")
        server = s["server_generated_tokens"]
        a_dev = None if not server else (out_all - server) / server
        unm = tokens(s, "unmatched") + tokens(s, "ambiguous")
        b_share = unm / tok_all if tok_all else None
        refl = s["totals"].get("writing|reflection", {}).get("requests", 0)
        props = [r["proposer_lines"] for r in s["runs"].values()]
        n_mod = len(s["modules"])
        metric_tv = sum((r["metric_lines"]["train"] or 0) + (r["metric_lines"]["val"] or 0) for r in s["runs"].values())
        metric_t = sum((r["metric_lines"]["train"] or 0) for r in s["runs"].values())
        metric_v = sum((r["metric_lines"]["val"] or 0) for r in s["runs"].values())
        no_resp = {}
        for x in s["no_response"]:
            no_resp[x["phase"]] = no_resp.get(x["phase"], 0) + 1
        prog_tv = tot(s, "train", "requests") + tot(s, "val", "requests") + no_resp.get("train", 0) + no_resp.get("val", 0)
        checks = {
            "a": a_dev is not None and abs(a_dev) <= 0.02,
            "b": b_share is not None and b_share <= 0.01,
            "c": None if sp["kind"] != "gepa" else (None not in props and refl == sum(props)),
            "d": prog_tv <= metric_tv * n_mod,
        }
        opt_tok = sum(tokens(s, p) for p in OPT)
        row = {"job": sp["job"], "bench": BENCH_NAMES[sp["bench"]], "seed": sp["seed"], "kind": sp["kind"],
               "modules": n_mod, "output_tokens": out_all, "server_generated": server, "a_deviation": a_dev,
               "unmatched_share": b_share, "reflection_answered": refl, "proposer_lines": props,
               "program_requests_train_val": prog_tv, "metric_calls_train_val": metric_tv,
               "metric_calls_train": metric_t, "metric_calls_val": metric_v,
               "no_response": no_resp, "rejected_prompt_lengths": s["server_rejected_prompt_lengths"],
               "checks": checks, "all_checks_ok": all(v in (True, None) for v in checks.values()),
               "opt_tokens": opt_tok,
               "opt_input": sum(tot(s, p, "input_tokens") for p in OPT),
               "opt_output": sum(tot(s, p, "output_tokens") for p in OPT),
               "test_tokens": tokens(s, "test")}
        for p in OPT + ["test", "unmatched", "ambiguous"]:
            row[f"{p}_requests"] = tot(s, p, "requests")
            row[f"{p}_input"] = tot(s, p, "input_tokens")
            row[f"{p}_output"] = tot(s, p, "output_tokens")
            row[f"{p}_thinking"] = tot(s, p, "thinking_tokens")
        rows.append(row)

    # T1: where GEPA's tokens go (per job shares of the optimization)
    t1 = []
    for r in rows:
        if r["kind"] != "gepa" or not r["opt_tokens"]:
            continue
        req = sum(r[f"{p}_requests"] for p in OPT)
        x = {"job": r["job"], "bench": r["bench"], "seed": r["seed"]}
        for p in OPT:
            x[f"{p}_share_tokens"] = (r[f"{p}_input"] + r[f"{p}_output"]) / r["opt_tokens"]
            x[f"{p}_share_input"] = r[f"{p}_input"] / r["opt_input"] if r["opt_input"] else None
            x[f"{p}_share_output"] = r[f"{p}_output"] / r["opt_output"] if r["opt_output"] else None
            x[f"{p}_share_requests"] = r[f"{p}_requests"] / req if req else None
        mc = r["metric_calls_train_val"]
        x["val_share_metric_calls"] = r["metric_calls_val"] / mc if mc else None
        x["train_share_metric_calls"] = r["metric_calls_train"] / mc if mc else None
        t1.append(x)
    vals = [x["val_share_tokens"] for x in t1]
    head = {"mean_val_share_tokens": statistics.mean(vals), "min": min(vals), "max": max(vals), "jobs": len(vals)} if vals else None

    # T2: GEPA-family run (pair job / 2) against the MIPROv2 run of the same benchmark and seed
    t2 = []
    by = {(r["bench"], r["seed"], r["kind"]): r for r in rows}
    for bench in BENCH_NAMES.values():
        for seed in [0, 1, 2]:
            g, m = by.get((bench, seed, "gepa")), by.get((bench, seed, "mipro"))
            if not g or not m:
                continue
            t2.append({"bench": bench, "seed": seed,
                       "gepa_run_input": g["opt_input"] / 2, "gepa_run_output": g["opt_output"] / 2,
                       "mipro_input": m["opt_input"], "mipro_output": m["opt_output"],
                       "ratio_all": (g["opt_tokens"] / 2) / m["opt_tokens"] if m["opt_tokens"] else None,
                       "gepa_run_metric_calls": g["metric_calls_train_val"] / 2, "mipro_metric_calls": m["metric_calls_train_val"]})
    t2_bench = {}
    for bench in BENCH_NAMES.values():
        xs = [x for x in t2 if x["bench"] == bench]
        if not xs:
            continue
        gi, go = statistics.mean(x["gepa_run_input"] for x in xs), statistics.mean(x["gepa_run_output"] for x in xs)
        mi, mo = statistics.mean(x["mipro_input"] for x in xs), statistics.mean(x["mipro_output"] for x in xs)
        t2_bench[bench] = {"seeds": len(xs), "gepa_run_input": gi, "gepa_run_output": go, "mipro_input": mi, "mipro_output": mo,
                           "ratio_all": (gi + go) / (mi + mo), "ratio_output": go / mo if mo else None}

    # T3: thinking share of output tokens, per phase, pooled over the jobs of each optimizer
    t3 = {}
    for kind in ["gepa", "mipro"]:
        for p in OPT + ["test"]:
            o = sum(r[f"{p}_output"] for r in rows if r["kind"] == kind)
            th = sum(r[f"{p}_thinking"] for r in rows if r["kind"] == kind)
            t3[f"{kind} {p}"] = {"output": o, "thinking": th, "share": th / o if o else None}

    # T4: share of the program's module calls that reached the server
    t4 = [{"job": r["job"], "bench": r["bench"], "seed": r["seed"], "kind": r["kind"],
           "share_reached_server": r["program_requests_train_val"] / (r["metric_calls_train_val"] * r["modules"])
           if r["metric_calls_train_val"] else None} for r in rows]

    # T5 (plan addendum 17:31): tokens of one test question with the optimized program
    t5 = []
    for r in rows:
        tm = sum((x["metric_lines"]["test"] or 0) for x in S[r["job"]]["runs"].values())
        treq = r["test_requests"] + r["no_response"].get("test", 0)
        share = treq / (tm * r["modules"]) if tm else None
        t5.append({"job": r["job"], "bench": r["bench"], "seed": r["seed"], "kind": r["kind"], "test_calls": tm,
                   "input_per_question": r["test_input"] / tm if tm else None,
                   "output_per_question": r["test_output"] / tm if tm else None,
                   "share_reached_server": share, "lower_bound": share is not None and share < 0.95})
    t5_bench = {}
    for bench in BENCH_NAMES.values():
        for kind in ["gepa", "mipro"]:
            xs = [x for x in t5 if x["bench"] == bench and x["kind"] == kind and x["input_per_question"] is not None]
            if xs:
                t5_bench[f"{bench} {kind}"] = {"seeds": len(xs), "input": statistics.mean(x["input_per_question"] for x in xs),
                                               "output": statistics.mean(x["output_per_question"] for x in xs),
                                               "lower_bound_seeds": sum(x["lower_bound"] for x in xs)}

    res = {"jobs": rows, "T1": t1, "T1_headline": head, "T2": t2, "T2_by_benchmark": t2_bench, "T3": t3, "T4": t4,
           "T5": t5, "T5_by_benchmark": t5_bench,
           "failed_checks": {r["job"]: [k for k, v in r["checks"].items() if v is False] for r in rows if not r["all_checks_ok"]}}

    M = 1e6
    md = ["# Cost in tokens (plan 2.17 part A)", "",
          "30 Table 1 optimizer jobs (H100), Qwen3-8B tokenizer; tokens = input + output; optimization = writing + train + validation.", "",
          "## Checks", "",
          "| job | bench | seed | optimizer | (a) output vs server log | (b) unmatched share | (c) reflection = proposer log | (d) requests <= calls x modules |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["checks"]
        a = "-" if r["a_deviation"] is None else f"{100 * r['a_deviation']:+.3f} %"
        a += " ok" if c["a"] else " FAIL"
        b = f"{100 * r['unmatched_share']:.2f} %" + (" ok" if c["b"] else " FAIL")
        if c["c"] is None:
            cc = "-"
        else:
            cc = f"{r['reflection_answered']} / {sum(x or 0 for x in r['proposer_lines'])}" + (" ok" if c["c"] else " FAIL")
        d = f"{r['program_requests_train_val']} / {r['metric_calls_train_val'] * r['modules']}" + (" ok" if c["d"] else " FAIL")
        md.append(f"| {r['job']} | {r['bench']} | {r['seed']} | {r['kind']} | {a} | {b} | {cc} | {d} |")
    md += ["", "## T1: where GEPA's optimization tokens go (share per job)", "",
           "| bench | seed | writing | train | validation | validation share of metric calls | validation share of requests |", "|---|---|---|---|---|---|---|"]
    for x in t1:
        md.append(f"| {x['bench']} | {x['seed']} | {100 * x['writing_share_tokens']:.1f} % | {100 * x['train_share_tokens']:.1f} % | "
                  f"{100 * x['val_share_tokens']:.1f} % | {100 * x['val_share_metric_calls']:.1f} % | {100 * x['val_share_requests']:.1f} % |")
    if head:
        md += ["", f"Validation share of all optimization tokens: mean {100 * head['mean_val_share_tokens']:.1f} % over {head['jobs']} jobs "
               f"(range {100 * head['min']:.1f} to {100 * head['max']:.1f} %); plan 2.15 Q1: 89 % of metric calls."]
    md += ["",
           "## T2: GEPA-family run (pair job / 2) against MIPROv2, optimization tokens (millions)", "",
           "| bench | GEPA run input | GEPA run output | MIPROv2 input | MIPROv2 output | GEPA / MIPROv2 (all) | GEPA / MIPROv2 (output) |", "|---|---|---|---|---|---|---|"]
    for bench, x in t2_bench.items():
        md.append(f"| {bench} | {x['gepa_run_input'] / M:.2f} | {x['gepa_run_output'] / M:.2f} | {x['mipro_input'] / M:.2f} | {x['mipro_output'] / M:.2f} | "
                  f"{x['ratio_all']:.2f} | {x['ratio_output']:.2f} |")
    md += ["", "Per seed: " + "; ".join(f"{x['bench']} s{x['seed']} {x['ratio_all']:.2f}" for x in t2), "",
           "## T3: thinking share of output tokens (pooled)", "", "| optimizer | phase | output tokens (M) | thinking share |", "|---|---|---|---|"]
    for k, x in t3.items():
        kind, p = k.split()
        share = "-" if x["share"] is None else f"{100 * x['share']:.1f} %"
        md.append(f"| {kind} | {p} | {x['output'] / M:.2f} | {share} |")
    md += ["", "## T4: share of the program's module calls that reached the server (the rest came from the DSPy cache)", "",
           "| job | bench | seed | optimizer | share |", "|---|---|---|---|---|"]
    for x in t4:
        share = "-" if x["share_reached_server"] is None else f"{100 * x['share_reached_server']:.1f} %"
        md.append(f"| {x['job']} | {x['bench']} | {x['seed']} | {x['kind']} | {share} |")
    md += ["", "## T5: tokens of one test question with the optimized program (mean over seeds)", "",
           "| bench | optimizer | input tokens | output tokens | seeds where < 95 % of test calls reached the server (lower bound) |",
           "|---|---|---|---|---|"]
    for k, x in t5_bench.items():
        bench, kind = k.rsplit(" ", 1)
        md.append(f"| {bench} | {kind} | {x['input']:.0f} | {x['output']:.0f} | {x['lower_bound_seeds']} of {x['seeds']} |")
    md += ["", "Failed checks: " + (json.dumps(res["failed_checks"]) if res["failed_checks"] else "none"), ""]
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
