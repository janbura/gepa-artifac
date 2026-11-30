"""Parse the GEPA-family run logs for the replay analysis (REPRODUCTION_PLAN.md section 2.15).

Reads, for every GEPA, GEPA-MERGE, Abl-SelectBestCandidate and Abl-BeamSearch run, the plain-text
run_log.txt(.gz) and the metric logs (metric_logs/{val,train,test}.jsonl(.gz)), and writes one
compact JSON with every candidate's parent(s), minibatch scores and per-example validation scores,
plus a markdown table of consistency checks. No pickle is opened.

Sources used, in order of trust:
  run_log.txt   "Iteration i: Selected program candidate p with base score: s"
                "Iteration i: New subsample score is better, going from a to b, ..."
                "Iteration i: Merged programs id1 and id2 via ancestor c"
                "Iteration i: New program subsample score x for merged program is better than min of
                 both parents a and b. ..."
                "Iteration i: Full valset score for new program: x"
                "Iteration i: Individual valset scores for new program: [...]"
                "Iteration i: New program candidate index: k"
                "Iteration 0: Base program full valset score: x"
  metric_logs   one record per metric call; the global step_counter orders val and train records,
                so a validation pass is a maximal run of val records between train records. The base
                program's per-example scores come from the first pass (records missing for an example
                mean the program raised and the example scored 0 without a metric call).

Usage (from the repository root, with python -I):
  python -I analysis/replay/parse_runs.py --ours <dir with table1_h100 pupa_gptoss table3> \
      --authors <experiment_runs/seed_0 of the artifact> --out analysis/outputs/replay_parsed.json.gz \
      --checks analysis/outputs/replay_checks.md [--only RUN_SUBSTRING]
"""
import argparse
import ast
import glob
import gzip
import json
import os
import re
import sys

GEPA_FAMILY = ("GEPA", "GEPA-MERGE", "Abl-SelectBestCandidate", "Abl-BeamSearch")

RE_SEL = re.compile(r"^Iteration (\d+): Selected program candidate (\d+) with base score: (-?\d+(?:\.\d+)?)")
RE_BETTER = re.compile(r"^Iteration (\d+): New subsample score is better, going from (-?\d+(?:\.\d+)?) to (-?\d+(?:\.\d+)?)")
RE_NOTBETTER = re.compile(r"^Iteration (\d+): New subsample score is not better")
RE_SUB = re.compile(r"^Iteration (\d+): New subsample score: (-?\d+(?:\.\d+)?)")
RE_MERGED = re.compile(r"^Iteration (\d+): Merged programs (\d+) and (\d+) via ancestor (\d+)")
RE_MERGE_OK = re.compile(r"^Iteration (\d+): New program subsample score (-?\d+(?:\.\d+)?) for merged program is better than min of both parents (-?\d+(?:\.\d+)?) and (-?\d+(?:\.\d+)?)")
RE_MERGE_BAD = re.compile(r"^Iteration (\d+): New program subsample score (-?\d+(?:\.\d+)?) is worse than both parent programs")
RE_FULL = re.compile(r"^Iteration (\d+): Full valset score for new program: (-?\d+(?:\.\d+)?)")
RE_IND = re.compile(r"^Iteration (\d+): Individual valset scores for new program: (\[.*\])\s*$")
RE_NEWIDX = re.compile(r"^Iteration (\d+): New program candidate index: (\d+)")
RE_BASE = re.compile(r"^Iteration 0: Base program full valset score: (-?\d+(?:\.\d+)?)")
RE_BEAM = re.compile(r"^Iteration (\d+): Beam (\[.*\])")
RE_NOFEED = re.compile(r"^Iteration (\d+): No feedback samples, skipping")
RE_PERFECT = re.compile(r"^Iteration (\d+): All scores are perfect")
RE_EXC = re.compile(r"^Iteration (\d+): Exception during")
RE_UPD = re.compile(r"^Iteration (\d+): Updating predictor (\S+)")
RE_NOMERGE = re.compile(r"^Iteration (\d+): No merge candidates found")
RE_FRONT_SCORES = re.compile(r"^Iteration (\d+): New valset pareto front scores: (\[.*\])\s*$")
RE_FRONT_PROGS = re.compile(r"^Iteration (\d+): Updated valset pareto front programs: (\[.*\])\s*$")


def open_text(path):
    if os.path.exists(path):
        return open(path, "rt", encoding="utf-8", errors="replace")
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", encoding="utf-8", errors="replace")
    return None


def to_num(x):
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    return float(x)


def parse_run_log(path):
    fh = open_text(path)
    if fh is None:
        return None
    base = None
    cands = {}            # k -> dict
    order = []            # candidate indices in order of acceptance
    n_iter_sel = 0
    sel = {}              # iteration -> (parent, parent_score)
    better = {}           # iteration -> (a, b)
    merged = {}           # iteration -> (id1, id2, ancestor, a, b, x)
    pending_full = {}     # iteration -> full score
    pending_ind = {}      # iteration -> list
    beam = {}             # iteration -> list
    counts = {"not_better": 0, "no_feedback": 0, "perfect": 0, "exception": 0, "merge_tested": 0,
              "merge_rejected": 0, "no_merge_candidates": 0, "subsample_evals": 0}
    updated = {}
    max_iter = 0
    front_scores = front_progs = None   # the lines printed after the first accepted candidate
    with fh:
        for line in fh:
            if not line.startswith("Iteration"):
                continue
            m = RE_BASE.match(line)
            if m:
                base = float(m.group(1)); continue
            if front_scores is None:
                m = RE_FRONT_SCORES.match(line)
                if m:
                    try:
                        front_scores = [to_num(x) for x in ast.literal_eval(m.group(2))]
                    except Exception:
                        front_scores = None
                    continue
            if front_progs is None:
                m = RE_FRONT_PROGS.match(line)
                if m:
                    try:
                        front_progs = [set(s) for s in ast.literal_eval(m.group(2))]
                    except Exception:
                        front_progs = None
                    continue
            m = RE_SEL.match(line)
            if m:
                i = int(m.group(1)); sel[i] = (int(m.group(2)), float(m.group(3))); n_iter_sel += 1
                max_iter = max(max_iter, i); continue
            m = RE_SUB.match(line)
            if m:
                counts["subsample_evals"] += 1; continue
            m = RE_BETTER.match(line)
            if m:
                better[int(m.group(1))] = (float(m.group(2)), float(m.group(3))); continue
            if RE_NOTBETTER.match(line):
                counts["not_better"] += 1; continue
            m = RE_MERGED.match(line)
            if m:
                i = int(m.group(1)); merged[i] = [int(m.group(2)), int(m.group(3)), int(m.group(4)), None, None, None]
                max_iter = max(max_iter, i); continue
            m = RE_MERGE_OK.match(line)
            if m:
                i = int(m.group(1)); counts["merge_tested"] += 1
                if i in merged:
                    merged[i][3] = float(m.group(3)); merged[i][4] = float(m.group(4)); merged[i][5] = float(m.group(2))
                continue
            if RE_MERGE_BAD.match(line):
                counts["merge_tested"] += 1; counts["merge_rejected"] += 1; continue
            if RE_NOMERGE.match(line):
                counts["no_merge_candidates"] += 1; continue
            m = RE_FULL.match(line)
            if m:
                pending_full[int(m.group(1))] = float(m.group(2)); continue
            m = RE_IND.match(line)
            if m:
                i = int(m.group(1))
                try:
                    lst = ast.literal_eval(m.group(2))
                except Exception:
                    lst = None
                pending_ind[i] = lst; continue
            m = RE_NEWIDX.match(line)
            if m:
                i = int(m.group(1)); k = int(m.group(2))
                lst = pending_ind.get(i)
                c = {"idx": k, "iteration": i, "val_score": pending_full.get(i),
                     "val_list": [to_num(x) for x in lst] if lst is not None else None,
                     "list_ok": lst is not None}
                if i in merged:
                    id1, id2, anc, a, b, x = merged[i]
                    c.update({"parents": [id1, id2], "merged": True, "ancestor": anc,
                              "mb_parent": max(a, b) if a is not None else None, "mb_child": x,
                              "mb_parents": [a, b]})
                else:
                    p = sel.get(i)
                    ab = better.get(i)
                    c.update({"parents": [p[0]] if p else None, "merged": False,
                              "parent_val_score": p[1] if p else None,
                              "mb_parent": ab[0] if ab else None, "mb_child": ab[1] if ab else None})
                cands[k] = c; order.append(k); continue
            m = RE_BEAM.match(line)
            if m:
                try:
                    beam[int(m.group(1))] = ast.literal_eval(m.group(2))
                except Exception:
                    beam[int(m.group(1))] = None
                continue
            if RE_NOFEED.match(line):
                counts["no_feedback"] += 1; continue
            if RE_PERFECT.match(line):
                counts["perfect"] += 1; continue
            if RE_EXC.match(line):
                counts["exception"] += 1; continue
            m = RE_UPD.match(line)
            if m:
                updated[m.group(2)] = updated.get(m.group(2), 0) + 1; continue
    return {"base_val_score": base, "candidates": cands, "order": order, "n_selected": n_iter_sel,
            "selected": sel, "n_full_lines": len(pending_full), "n_ind_lines": len(pending_ind),
            "counts": counts, "updated": updated, "max_iter": max_iter, "n_beam_lines": len(beam),
            "n_merged_lines": len(merged), "front_scores": front_scores, "front_progs": front_progs}


def read_jsonl(path):
    fh = open_text(path)
    if fh is None:
        return None
    out = []
    with fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def read_base_outputs(run_dir, n_val):
    """Score of program 0 on every validation example, from generated_best_outputs_valset."""
    import tarfile
    scores = {}
    tgz = os.path.join(run_dir, "generated_best_outputs_valset.tgz")
    d = os.path.join(run_dir, "generated_best_outputs_valset")
    rx = re.compile(r"task_(\d+)/iter_0_prog_0\.json$")
    if os.path.exists(tgz):
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf.getmembers():
                mm = rx.search(m.name)
                if mm and m.isfile():
                    obj = json.load(tf.extractfile(m))
                    scores[int(mm.group(1))] = to_num(obj[2])
    elif os.path.isdir(d):
        for p in glob.glob(os.path.join(d, "task_*", "iter_0_prog_0.json")):
            mm = rx.search(p.replace(os.sep, "/"))
            if mm:
                with open(p, encoding="utf-8") as fh:
                    obj = json.load(fh)
                scores[int(mm.group(1))] = to_num(obj[2])
    if len(scores) != n_val or sorted(scores) != list(range(n_val)):
        return None
    return [scores[i] for i in range(n_val)]


def metric_log_passes(run_dir, n_val=None):
    """Validation passes from the metric logs, ordered by the global step counter."""
    val = read_jsonl(os.path.join(run_dir, "metric_logs", "val.jsonl"))
    train = read_jsonl(os.path.join(run_dir, "metric_logs", "train.jsonl"))
    test = read_jsonl(os.path.join(run_dir, "metric_logs", "test.jsonl"))
    if val is None:
        return None
    recs = sorted([(r["step_counter"], "v", r) for r in val] + [(r["step_counter"], "t", r) for r in (train or [])],
                  key=lambda x: x[0])
    # Validation passes. A train block of 3 or more records is a minibatch and ends a pass (a lone
    # train record inside a pass is a val example that also sits in the train split and was logged
    # there). Inside a block, a repeated index with at least half a validation set still to come
    # starts a new pass (two passes of merged programs can follow each other without a minibatch);
    # a repeated index with less to come is a second evaluation of the same example, and GEPA kept
    # the first one. Chunks shorter than half a validation set (a merge candidate scored on a few val
    # examples, set_for_merge_minibatch = 'val') are folded into the pass that follows them.
    blocks, cur, tblock = [], [], 0
    for _, kind, r in recs:
        if kind == "v":
            if tblock >= 3 and cur:
                blocks.append(cur); cur = []
            tblock = 0
            cur.append(r)
        else:
            tblock += 1
    if cur:
        blocks.append(cur)
    half = 0.5 * n_val if n_val else 0
    chunks = []
    for b in blocks:
        cur, seen = [], set()
        for j, r in enumerate(b):
            i = r["idx_in_split"]
            if i in seen and (len(b) - j) >= half and half:
                chunks.append(cur); cur, seen = [], set()
            cur.append(r); seen.add(i)
        if cur:
            chunks.append(cur)
    passes, carry = [], []
    for c in chunks:
        if half and len(set(r["idx_in_split"] for r in c)) < half:
            carry.extend(c); continue
        passes.append(carry + c); carry = []
    short = len(carry)
    deduped = []
    for p in passes:
        first = {}
        for r in sorted(p, key=lambda r: r["step_counter"]):
            first.setdefault(r["idx_in_split"], r)
        deduped.append(sorted(first.values(), key=lambda r: r["step_counter"]))
    n_dups = sum(len(p) for p in passes) - sum(len(p) for p in deduped)
    passes = deduped
    steps = [s for s, _, _ in recs]
    return {"n_val": len(val), "n_train": len(train or []), "n_test": len(test or []),
            "passes": passes, "step_max": max(steps) if steps else 0, "n_steps": len(steps),
            "step_gaps": (max(steps) - len(set(steps))) if steps else 0,
            "dup_steps": len(steps) - len(set(steps)), "trailing_short": short, "n_dup_idx": n_dups}


def score_scale(lst, logged):
    """GEPA logs the mean of the list, times 100 for most tasks. Return the factor and the gap."""
    mean = sum(lst) / len(lst)
    best = None
    for f in (100.0, 1.0):
        gap = abs(f * mean - logged)
        if best is None or gap < best[1]:
            best = (f, gap)
    return best


def analyze_run(run_dir, run_id):
    rl = parse_run_log(os.path.join(run_dir, "run_log.txt"))
    chk = {"run": run_id, "fail": [], "warn": []}
    if rl is None:
        chk["fail"].append("no run_log"); return None, chk
    cands = rl["candidates"]
    n_val = None
    lens = [len(c["val_list"]) for c in cands.values() if c["val_list"] is not None]
    if lens:
        n_val = max(set(lens), key=lens.count)
    ml = metric_log_passes(run_dir, n_val)
    chk["n_val"] = n_val
    chk["n_candidates"] = len(cands)
    chk["n_full_lines"] = rl["n_full_lines"]
    chk["n_selected"] = rl["n_selected"]
    chk["base_val_score"] = rl["base_val_score"]
    # list checks
    factor = None
    for k, c in cands.items():
        if c["val_list"] is None:
            chk["fail"].append(f"cand {k}: list unparsable"); continue
        if len(c["val_list"]) != n_val:
            chk["fail"].append(f"cand {k}: list length {len(c['val_list'])} != {n_val}")
        f, gap = score_scale(c["val_list"], c["val_score"])
        if factor is None:
            factor = f
        if gap > 0.011:
            chk["fail"].append(f"cand {k}: list mean*{f} differs from logged {c['val_score']} by {gap:.3f}")
        if c["parents"] is None:
            chk["fail"].append(f"cand {k}: no parent")
        if c["mb_child"] is None:
            chk["warn"].append(f"cand {k}: no minibatch scores")
    chk["score_factor"] = factor
    if rl["n_full_lines"] != len(cands):
        chk["fail"].append(f"{rl['n_full_lines']} full-score lines vs {len(cands)} candidates")
    if rl["n_ind_lines"] != len(cands):
        chk["fail"].append(f"{rl['n_ind_lines']} list lines vs {len(cands)} candidates")
    if sorted(cands) != list(range(1, len(cands) + 1)):
        chk["fail"].append("candidate indices are not 1..n")
    # metric-log cross-check and the base program's per-example scores
    base_list = None
    ml_base, passes = {}, []
    if ml is None:
        chk["warn"].append("no metric_logs")
    else:
        chk["ml_val"] = ml["n_val"]; chk["ml_train"] = ml["n_train"]; chk["ml_test"] = ml["n_test"]
        chk["ml_passes"] = len(ml["passes"])
        chk["ml_step_gaps"] = ml["step_gaps"]; chk["ml_dup_steps"] = ml["dup_steps"]
        passes = ml["passes"]
        if len(passes) != len(cands) + 1:
            chk["warn"].append(f"metric log has {len(passes)} val passes, expected {len(cands) + 1}")
        ok = bad = 0
        bad_examples = []
        for k, c in zip(rl["order"], passes[1:]):
            lst = cands[k]["val_list"]
            if lst is None:
                continue
            for r in c:
                i = r["idx_in_split"]
                if i >= len(lst):
                    bad += 1; continue
                if abs(to_num(r["metric_output"]) - lst[i]) < 1e-9:
                    ok += 1
                else:
                    bad += 1
                    if len(bad_examples) < 5:
                        bad_examples.append((k, i, to_num(r["metric_output"]), lst[i]))
        chk["ml_match_ok"] = ok; chk["ml_match_bad"] = bad
        chk["ml_trailing_short"] = ml["trailing_short"]; chk["ml_dup_idx"] = ml["n_dup_idx"]
        if bad_examples:
            chk["warn"].append("mismatches (cand, idx, log, list): " + str(bad_examples))
        # The metric log is a cross-check only: its records can be mis-assigned to a split when an
        # example sits in two splits (F108, PUPA; one HoVer claim), which also breaks the pass
        # delimitation. Disagreement is reported, never a failure; the run-log lists are the data.
        chk["ml_agree_rate"] = round(ok / (ok + bad), 4) if (ok + bad) else None
        if bad:
            chk["warn"].append(f"{bad} of {ok + bad} metric-log records disagree with the run-log lists")
        if passes and n_val:
            p0 = passes[0]
            ml_base = {}
            for r in p0:
                i = r["idx_in_split"]
                if i < n_val:
                    ml_base[i] = to_num(r["metric_output"])
            chk["base_records"] = len(p0); chk["base_unique_idx"] = len(ml_base)
            pass_sizes = [len(p) for p in passes]
            chk["ml_pass_sizes_min_max"] = (min(pass_sizes), max(pass_sizes))
    # the base program's per-example scores: generated_best_outputs_valset/task_<i>/iter_0_prog_0.json
    # holds [example, prediction, score] of program 0 on validation example i. Cross-checks: the
    # Pareto-front lines printed after the first accepted candidate (exact where program 0 is on the
    # front) and the metric log's first pass.
    if n_val and rl["order"]:
        base_list = read_base_outputs(run_dir, n_val)
        if base_list is None:
            chk["fail"].append("base program outputs not found or incomplete")
        else:
            if rl["base_val_score"] is not None and factor:
                gap = abs(factor * sum(base_list) / n_val - rl["base_val_score"])
                chk["base_gap"] = round(gap, 4)
                if gap > 0.011:
                    chk["fail"].append(f"base list mean differs from logged base score by {gap:.3f}")
            fs, fp = rl["front_scores"], rl["front_progs"]
            if fs is not None and fp is not None and len(fs) == n_val and len(fp) == n_val:
                n_front = agree = 0
                for i in range(n_val):
                    if 0 in fp[i]:
                        n_front += 1
                        if abs(fs[i] - base_list[i]) < 1e-9:
                            agree += 1
                chk["base_front_agree"] = f"{agree}/{n_front}"
                if agree != n_front:
                    chk["fail"].append(f"base list disagrees with the Pareto-front lines on {n_front - agree} examples")
            if ml_base:
                agree = sum(1 for i, v in ml_base.items() if abs(v - base_list[i]) < 1e-9)
                chk["base_ml_agree"] = f"{agree}/{len(ml_base)}"
                if agree < len(ml_base) - max(2, 0.01 * len(ml_base)):
                    chk["warn"].append(f"base list disagrees with the metric log on {len(ml_base) - agree} examples")
    out = {"run": run_id, "n_val": n_val, "score_factor": factor, "base_val_score": rl["base_val_score"],
           "base_list": base_list, "candidates": [cands[k] for k in rl["order"]],
           "n_selected": rl["n_selected"], "selected": {str(i): v for i, v in rl["selected"].items()},
           "counts": rl["counts"], "updated": rl["updated"], "max_iter": rl["max_iter"],
           "n_beam_lines": rl["n_beam_lines"], "n_merged_lines": rl["n_merged_lines"],
           "metric_log": None if ml is None else {"n_val": ml["n_val"], "n_train": ml["n_train"], "n_test": ml["n_test"],
                                                  "pass_sizes": [len(p) for p in ml["passes"]], "step_max": ml["step_max"]}}
    return out, chk


def find_runs(ours, authors):
    runs = []
    if ours:
        for grp in ("table1_h100", "pupa_gptoss", "table3"):
            for d in sorted(glob.glob(os.path.join(ours, grp, "seed_*", "*"))):
                name = os.path.basename(d)
                opt = name.split("_")[2] if len(name.split("_")) >= 4 else ""
                if opt in GEPA_FAMILY and os.path.isdir(d):
                    seed = os.path.basename(os.path.dirname(d))
                    runs.append((f"ours/{grp}/{seed}/{name}", d))
    if authors:
        for d in sorted(glob.glob(os.path.join(authors, "*"))):
            name = os.path.basename(d)
            opt = name.split("_")[2] if len(name.split("_")) >= 4 else ""
            if opt in GEPA_FAMILY and os.path.isdir(d):
                runs.append((f"authors/seed_0/{name}", d))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours")
    ap.add_argument("--authors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    runs = find_runs(a.ours, a.authors)
    if a.only:
        runs = [r for r in runs if a.only in r[0]]
    parsed, checks = [], []
    for run_id, d in runs:
        out, chk = analyze_run(d, run_id)
        checks.append(chk)
        if out is not None and not chk["fail"]:
            parsed.append(out)
        print(f"{'FAIL' if chk['fail'] else 'ok  '} {run_id} cands={chk.get('n_candidates')} n_val={chk.get('n_val')} "
              f"ml_match={chk.get('ml_match_ok')}/{chk.get('ml_match_bad')} base_gap={chk.get('base_gap')} "
              f"{'; '.join(chk['fail'])}", file=sys.stderr)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        json.dump({"runs": parsed, "n_runs_found": len(runs), "n_runs_ok": len(parsed)}, fh)
    cols = ["run", "n_val", "n_candidates", "n_selected", "score_factor", "base_val_score", "ml_val", "ml_train",
            "ml_passes", "ml_pass_sizes_min_max", "ml_trailing_short", "ml_dup_idx", "ml_match_ok", "ml_match_bad", "ml_agree_rate",
            "base_gap", "base_front_agree", "base_ml_agree"]
    with open(a.checks, "w", encoding="utf-8") as fh:
        fh.write("# Replay parser: consistency checks (plan section 2.15)\n\n")
        fh.write(f"{len(runs)} GEPA-family runs found, {len(parsed)} pass every check, "
                 f"{sum(1 for c in checks if c['fail'])} fail.\n\n")
        fh.write("| " + " | ".join(cols) + " | fail | warn |\n|" + "---|" * (len(cols) + 2) + "\n")
        for c in checks:
            fh.write("| " + " | ".join(str(c.get(k, "")) for k in cols) + " | " + "; ".join(c["fail"]) + " | "
                     + "; ".join(c["warn"]) + " |\n")
    print(f"{len(parsed)} of {len(runs)} runs parsed without failure", file=sys.stderr)


if __name__ == "__main__":
    main()
