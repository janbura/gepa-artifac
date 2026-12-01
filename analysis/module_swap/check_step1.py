"""
Plan 2.16, step 1 check, on the saved outputs of score_variants.py --mode cache.

Per task and seed: B and G must give the reported Table 1 score, every logged per-example score,
and no request outside the cache (an error other than a parse error, ValueError). Examples whose
cached answer no longer parses although the original run logged a prediction are listed.
Per swap program: the number of examples with a request outside the cache (these need the server).

usage: python -I analysis/module_swap/check_step1.py --results results/table1_h100 \
          --out-md ... --out-json ... step1_cache_*.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_variants import TASKS, logged_test_scores, reported_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rows, swaps, all_ok = [], [], True
    for f in sorted(args.files):
        r = json.load(open(f, encoding="utf-8"))
        prefix = TASKS[r["task"]][2]
        for vname, opt in [("B", "Baseline"), ("G", "GEPA")]:
            run_dir = os.path.join(args.results, f"seed_{r['seed']}", f"{prefix}_{opt}_qwen3-8b")
            v = r["variants"][vname]
            logged = logged_test_scores(run_dir)
            same = sum(1 for i, s in enumerate(v["per_example"]) if i in logged and logged[i] == s)
            req = sorted(int(k) for k, e in v["errors"].items() if e != "ValueError")
            parse_logged = sorted(int(k) for k, e in v["errors"].items() if e == "ValueError" and int(k) in logged)
            ok = abs(reported_score(run_dir) - v["score"]) < 1e-6 and same == len(logged) and not req
            all_ok &= ok
            rows.append({"task": r["task"], "seed": r["seed"], "program": vname, "reported": reported_score(run_dir),
                         "rebuilt": v["score"], "logged": len(logged), "same": same, "request_errors": req,
                         "parse_errors_on_logged": parse_logged,
                         "logged_scores_of_those": [logged[i] for i in parse_logged], "ok": ok})
        for vname, v in r["variants"].items():
            if vname in ("B", "G"):
                continue
            need = sum(1 for e in v["errors"].values() if e != "ValueError")
            swaps.append({"task": r["task"], "seed": r["seed"], "program": vname, "examples_needing_server": need})

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"all_ok": all_ok, "rebuild": rows, "swaps": swaps}, f, indent=1)
    md = ["# Module swap, step 1 (cache only, no GPU)", "",
          "| task | seed | program | reported | rebuilt | logged examples | same score | requests outside the cache | parse errors on logged examples (logged score) | ok |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        pe = ", ".join(f"{i} ({s})" for i, s in zip(x["parse_errors_on_logged"], x["logged_scores_of_those"])) or "-"
        md.append(f"| {x['task']} | {x['seed']} | {x['program']} | {x['reported']} | {x['rebuilt']} | {x['logged']} | {x['same']} | {len(x['request_errors'])} | {pe} | {'yes' if x['ok'] else 'NO'} |")
    md += ["", f"All rebuild checks pass: {'yes' if all_ok else 'NO'}", "",
           "| task | seed | swap program | examples with a request outside the cache |", "|---|---|---|---|"]
    for x in swaps:
        md.append(f"| {x['task']} | {x['seed']} | {x['program']} | {x['examples_needing_server']} |")
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
