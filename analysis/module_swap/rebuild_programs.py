"""
Rebuild the instructions of the program GEPA returned, module by module, from the
plain-text logs of a run (plan section 2.16). No pickle is opened.

For every run folder given, it reads run_log.txt(.gz) and instruction_proposer_inpouts.jsonl(.gz),
follows the returned candidate back to the base program and writes, per module, the
instruction GEPA's program uses (None = the module was never changed, so it keeps the
Baseline instruction from the program code).

Checks (a run fails if one does not hold):
- the number of "Proposed new instruction" lines equals the number of jsonl records,
  and the logged text of the k-th proposal starts with the k-th record's new_instruction
  (whitespace normalised)
- every accepted child gets the next candidate index
- the record's current_instruction_doc equals the parent's instruction of that module
  (for an unchanged module: the same Baseline text in every record of that module)
- the returned candidate (first best validation score) is the last "Best program as
  per aggregate score on valset" of the log

usage: python -I analysis/module_swap/rebuild_programs.py --out programs.json --checks checks.md RUN_DIR [RUN_DIR ...]
"""

import argparse
import gzip
import json
import os
import re
import sys


def open_text(path):
    if os.path.exists(path):
        return open(path, encoding="utf-8")
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", encoding="utf-8")
    raise FileNotFoundError(path)


def norm(s):
    return " ".join(s.split())


ITER = re.compile(r"^Iteration (\d+): (.*)$")


def read_log(run_dir):
    # list of (iteration, rest of line) for lines that start with "Iteration N:",
    # and the raw text that follows each "Proposed new instruction:" up to the next such line
    events = []
    with open_text(os.path.join(run_dir, "run_log.txt")) as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        m = ITER.match(lines[i])
        if not m:
            i += 1
            continue
        it, rest = int(m.group(1)), m.group(2)
        if rest.startswith("Proposed new instruction:"):
            text = [rest[len("Proposed new instruction:"):]]
            j = i + 1
            while j < len(lines) and not ITER.match(lines[j]):
                text.append(lines[j])
                j += 1
            events.append((it, "proposal", "\n".join(text)))
            i = j
            continue
        events.append((it, "line", rest))
        i += 1
    return events


def read_records(run_dir):
    recs = []
    with open_text(os.path.join(run_dir, "instruction_proposer_inpouts.jsonl")) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def rebuild(run_dir):
    problems = []
    events = read_log(run_dir)
    recs = read_records(run_dir)

    n_prop = sum(1 for e in events if e[1] == "proposal")
    if n_prop != len(recs):
        problems.append(f"{n_prop} proposals in the log but {len(recs)} jsonl records")

    programs = [{}]          # candidate index -> {module: instruction}; base = {}
    val_scores = []
    parents = [None]
    baseline_seen = {}       # module -> current_instruction_doc seen while the module was unchanged
    k = 0
    parent = module = proposal = None
    last_best = None

    for it, kind, rest in events:
        if kind == "proposal":
            if k >= len(recs):
                problems.append(f"iteration {it}: proposal without a jsonl record")
                proposal = None
                continue
            rec = recs[k]
            k += 1
            new = rec["new_instruction"]
            if not norm(rest).startswith(norm(new)):
                problems.append(f"iteration {it}: logged proposal does not match jsonl record {k - 1}")
            cur = rec["all_inputs"]["current_instruction_doc"]
            if parent is None or module is None:
                problems.append(f"iteration {it}: proposal without a selected parent or module")
            else:
                had = programs[parent].get(module)
                if had is None:
                    if module in baseline_seen and baseline_seen[module] != cur:
                        problems.append(f"iteration {it}: two different Baseline texts for {module}")
                    baseline_seen.setdefault(module, cur)
                elif had != cur:
                    problems.append(f"iteration {it}: current_instruction_doc is not the parent's text of {module}")
            proposal = (parent, module, new)
            continue

        m = re.match(r"Base program full valset score: (-?\d+(?:\.\d+)?)", rest)
        if m:
            val_scores.append(float(m.group(1)))
            continue
        m = re.match(r"Selected program candidate (\d+) with base score", rest)
        if m:
            parent, module, proposal = int(m.group(1)), None, None
            continue
        m = re.match(r"Updating predictor (\S+)", rest)
        if m:
            module = m.group(1)
            continue
        m = re.match(r"Full valset score for new program: (-?\d+(?:\.\d+)?)", rest)
        if m:
            pending_score = float(m.group(1))
            continue
        m = re.match(r"New program candidate index: (\d+)", rest)
        if m:
            idx = int(m.group(1))
            if proposal is None:
                problems.append(f"iteration {it}: accepted candidate {idx} without a proposal")
                continue
            if idx != len(programs):
                problems.append(f"iteration {it}: candidate index {idx}, expected {len(programs)}")
            p, mod, new = proposal
            prog = dict(programs[p])
            prog[mod] = new
            programs.append(prog)
            parents.append(p)
            val_scores.append(pending_score)
            proposal = None
            continue
        m = re.match(r"Best program as per aggregate score on valset: (\d+)", rest)
        if m:
            last_best = int(m.group(1))

    if k != len(recs):
        problems.append(f"{len(recs) - k} jsonl records not used")
    if len(val_scores) != len(programs):
        problems.append(f"{len(val_scores)} validation scores for {len(programs)} candidates")

    best = max(range(len(val_scores)), key=lambda i: (val_scores[i], -i)) if val_scores else None
    if last_best is not None and best != last_best:
        problems.append(f"returned candidate {best} differs from the log's last best {last_best}")

    lineage = []
    c = best
    while c is not None:
        lineage.append(c)
        c = parents[c]

    return {
        "run_dir": os.path.basename(os.path.normpath(run_dir)),
        "n_candidates": len(programs),
        "returned_candidate": best,
        "returned_val_score": val_scores[best] if best is not None else None,
        "lineage": lineage[::-1],
        "gepa_instructions": programs[best] if best is not None else None,
        "baseline_text_in_log": baseline_seen,
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", required=True)
    args = ap.parse_args()

    out = []
    for d in args.run_dirs:
        seed = re.search(r"seed_(\d+)", os.path.abspath(d))
        r = rebuild(d)
        r["seed"] = int(seed.group(1)) if seed else None
        out.append(r)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    with open(args.checks, "w", encoding="utf-8") as f:
        f.write("# Module swap: rebuild of GEPA's returned programs from the logs\n\n")
        f.write("| run | seed | candidates | returned | val score | lineage | modules changed | problems |\n|---|---|---|---|---|---|---|---|\n")
        for r in out:
            changed = sorted(r["gepa_instructions"]) if r["gepa_instructions"] is not None else []
            f.write(f"| {r['run_dir']} | {r['seed']} | {r['n_candidates']} | {r['returned_candidate']} | {r['returned_val_score']} | "
                    f"{' > '.join(map(str, r['lineage']))} | {', '.join(changed)} | {'; '.join(r['problems']) or 'none'} |\n")
    bad = [r for r in out if r["problems"]]
    print(f"{len(out)} runs, {len(bad)} with problems")
    for r in bad:
        print(r["run_dir"], r["seed"], r["problems"][:5])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
