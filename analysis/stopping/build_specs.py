"""
Write the score_programs spec files for plan section 2.17: for every held-out run whose
stop-point program differs from the returned one, the two programs ("stop" and "full"),
rebuilt from the run log.

usage (repo root): python -I analysis/stopping/build_specs.py --replay analysis/outputs/stopping_replay.json \
           --group calibration --outdir analysis/outputs/stopping_specs [--tasks AIME,LiveBench,PUPA,IFBench]
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from analysis.module_swap.rebuild_programs import read_log, read_records, rebuild  # noqa: E402

SHORT = {"HotpotQA": "hotpot", "HoVer": "hover", "AIME": "aime", "LiveBench": "livebench", "PUPA": "pupa", "IFBench": "ifbench"}


def in_saved_program(run_dir, instructions):
    """True if every instruction text occurs in the bytes of the run's saved program (the pickle is
    searched as bytes, never loaded). None if the run folder has no saved program."""
    path = os.path.join(run_dir, "evaluation_results", "optimized_program", "program.pkl")
    if not os.path.exists(path):
        return None
    blob = open(path, "rb").read()
    return all(text.encode("utf-8") in blob for text in instructions.values())


def in_saved_candidate(run_dir, idx, instructions):
    """The same byte search in the search's own saved candidate (prog_candidates.tgz, candidate idx), for a
    run whose final program was not saved (plan 2.17, addendum of 2026-12-10). None if there is no archive."""
    path = os.path.join(run_dir, "prog_candidates.tgz")
    if not os.path.exists(path):
        return None
    import tarfile
    with tarfile.open(path) as t:
        blob = t.extractfile(f"prog_candidates/{idx}/program.pkl").read()
    return all(text.encode("utf-8") in blob for text in instructions.values())


def all_candidates(run_dir):
    """Instructions of every candidate, base first, following the run log as rebuild_programs does."""
    recs = read_records(run_dir)
    programs = [{}]
    k = 0
    parent = module = proposal = None
    for it, kind, rest in read_log(run_dir):
        if kind == "proposal":
            rec = recs[k]
            k += 1
            proposal = (parent, module, rec["new_instruction"])
            continue
        m = re.match(r"Selected program candidate (\d+) with base score", rest)
        if m:
            parent, module, proposal = int(m.group(1)), None, None
            continue
        m = re.match(r"Updating predictor (\S+)", rest)
        if m:
            module = m.group(1)
            continue
        m = re.match(r"New program candidate index: (\d+)", rest)
        if m:
            assert int(m.group(1)) == len(programs) and proposal is not None, (run_dir, it)
            p, mod, new = proposal
            prog = dict(programs[p])
            prog[mod] = new
            programs.append(prog)
            proposal = None
    return programs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--group", required=True, choices=["calibration", "fresh"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tasks", default="HotpotQA,HoVer", help="comma list of task names of the replay file")
    args = ap.parse_args()
    tasks = args.tasks.split(",")
    replay = json.load(open(args.replay, encoding="utf-8"))
    runs = replay["runs"][args.group]
    unified = f"{replay['choice']['all_calibration']['p']:.2f}"   # one setting for all tasks (addendum to plan 2.17)
    os.makedirs(args.outdir, exist_ok=True)
    for r in runs:
        if r["task"] not in tasks or r["opt"] != "GEPA":
            continue
        s = r["held_out"]
        ref = rebuild(r["run_dir"])
        cands = all_candidates(r["run_dir"])
        assert not ref["problems"] and len(cands) == r["n_candidates"], r["run_dir"]
        assert cands[r["returned"]] == ref["gepa_instructions"], r["run_dir"]
        tag = f"{SHORT[r['task']]}_s{r['seed']}"
        u = r["by_p"][unified]
        saved = in_saved_program(r["run_dir"], cands[r["returned"]])
        assert saved is not False, f"{r['run_dir']}: a rebuilt instruction is not in the saved program"
        if saved is None and in_saved_candidate(r["run_dir"], r["returned"], cands[r["returned"]]) is not None:
            both = (in_saved_candidate(r["run_dir"], r["returned"], cands[r["returned"]])
                    and in_saved_candidate(r["run_dir"], s["returned"], cands[s["returned"]]))
            assert both, f"{r['run_dir']}: a rebuilt instruction is not in the saved candidate"
            saved = "no saved final program; instructions of stop and full found in the saved candidates"
        else:
            saved = {True: "instructions found in the saved program", None: "no saved program in the folder"}[saved]
        if s["same_program"] and u["same_program"]:
            print(f"{tag}: same program at the stop (candidate {r['returned']}; {saved}), nothing to score")
            continue
        spec = {"task": SHORT[r["task"]], "seed": r["seed"], "lm_config_from": r["run_dir"],
                "p": s["p"], "stop_candidate": s["returned"], "full_candidate": r["returned"],
                "programs": {"stop": {"instructions": cands[s["returned"]]},
                             "full": {"instructions": cands[r["returned"]]}}}
        if u["returned"] not in (s["returned"], r["returned"]):
            spec["unified_p"], spec["unified_candidate"] = float(unified), u["returned"]
            spec["programs"]["stop_unified"] = {"instructions": cands[u["returned"]]}
        path = os.path.join(args.outdir, f"{tag}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=1, ensure_ascii=False)
        print(f"{tag}: stop = candidate {s['returned']} ({sorted(cands[s['returned']])}), "
              f"full = candidate {r['returned']} ({sorted(cands[r['returned']])}; {saved}) -> {path}")


if __name__ == "__main__":
    main()
