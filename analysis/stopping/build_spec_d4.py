"""
Spec for the one program of rule D4 without a test score (plan section 2.17, addendum of 2026-12-14):
HotpotQA fresh seed 6, the candidate D4 returns ("stop") and the run's returned candidate ("full").

usage (repo root): python3 -I analysis/stopping/build_spec_d4.py --rules analysis/outputs/stopping_dynamic_rules.json \
           --replay analysis/outputs/stopping_replay.json --outdir analysis/outputs/stopping_specs_d4
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.stopping.build_specs import all_candidates, in_saved_candidate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    d4 = json.load(open(args.rules, encoding="utf-8"))["runs"]["fresh|HotpotQA|GEPA|6"]["D4 more than left"]
    run = [r for r in json.load(open(args.replay, encoding="utf-8"))["runs"]["fresh"]
           if (r["task"], r["opt"], r["seed"]) == ("HotpotQA", "GEPA", 6)][0]
    cands = all_candidates(run["run_dir"])
    assert len(cands) == run["n_candidates"] and not d4["same_program"]
    stop, full = d4["returned"], run["returned"]
    for idx in (stop, full):
        assert in_saved_candidate(run["run_dir"], idx, cands[idx]) is True, f"candidate {idx} is not in the saved candidates"
    spec = {"task": "hotpot", "seed": 6, "lm_config_from": run["run_dir"], "rule": "D4",
            "stop_before_iteration": d4["stop_before_iteration"], "stop_candidate": stop, "full_candidate": full,
            "programs": {"stop": {"instructions": cands[stop]}, "full": {"instructions": cands[full]}}}
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "hotpot_s6.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1, ensure_ascii=False)
    print(f"stop = candidate {stop} ({sorted(cands[stop])}), full = candidate {full} ({sorted(cands[full])}), "
          f"both found in the saved candidates -> {path}")


if __name__ == "__main__":
    main()
