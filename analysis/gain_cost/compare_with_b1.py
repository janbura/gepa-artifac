"""
Plan 2.17 part C: why do F1 and "contains" of Baseline and GEPA in C1 (answers of the Table 1 test logs)
differ a little from B and G in B1 (answers saved by the plan 2.16 rescoring), when exact match is the same?
Compares the two answer sources example by example.

usage: python -I analysis/gain_cost/compare_with_b1.py --runs <dir with seed_0..2> \
           --step1 step1_cache_hotpot_s0.json step1_cache_hotpot_s1.json step1_cache_hotpot_s2.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gain_and_cost import FOLDER, read_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--step1", nargs=3, required=True)
args = ap.parse_args()

for name, method in [("B", "Baseline"), ("G", "GEPA")]:
    for s, path in enumerate(args.step1):
        step1 = json.load(open(path, encoding="utf-8"))
        if step1["seed"] != s:
            sys.exit(f"{path} is not seed {s}")
        v = step1["variants"][name]
        b1 = [p.get("answer") if str(i) not in v["errors"] else None for i, p in enumerate(v["predictions"])]
        t1 = read_run(os.path.join(args.runs, f"seed_{s}", f"{FOLDER['HotpotQA']}_{method}_qwen3-8b"), "HotpotQA")
        both_other = sum(1 for a, b in zip(t1["answers"], b1) if a is not None and b is not None and a != b)
        only_t1 = [i for i, (a, b) in enumerate(zip(t1["answers"], b1)) if a is not None and b is None]
        only_b1 = [i for i, (a, b) in enumerate(zip(t1["answers"], b1)) if a is None and b is not None]
        scores_t1 = [t1["score"][i] for i in only_t1]
        print(f"{method} seed {s}: answers differ in text {both_other}; answer only in the Table 1 log {len(only_t1)} "
              f"(examples {only_t1}, their logged scores {scores_t1}); answer only in the 2.16 file {len(only_b1)} {only_b1}")
