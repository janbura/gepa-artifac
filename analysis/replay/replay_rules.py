"""Replay analysis Q1 to Q4 of REPRODUCTION_PLAN.md section 2.15, on the output of parse_runs.py.

Q1  budget shares: validation passes vs minibatch, per run (GEPA's own accounting and the metric logs)
Q2  minibatch gate: among children that passed the 3-example gate, the fraction that improved on the
    parent's full validation score; H2: below 0.75 on the unseen runs (Table 3 + the authors' runs)
Q3  rule (b), early stopping on the first 50 validation examples (S50), replayed
Q4  rule (a), search on the first 100 validation examples (S100) with the five best re-scored on the
    rest, replayed

Usage (repository root, python -I):
  python -I analysis/replay/replay_rules.py --parsed analysis/outputs/replay_parsed.json.gz \
      --out-md analysis/outputs/replay_results.md --out-json analysis/outputs/replay_results.json \
      --out-csv analysis/outputs/replay_runs.csv
Fixed settings: S50 = indices 0..49, S100 = indices 0..99, strict stop (child sum < parent sum),
cluster bootstrap over runs with B = 10,000 and seed 0, 1,000 random subsets with seed 0.
"""
import argparse
import csv
import gzip
import json
import math

import numpy as np
from scipy import stats

B_BOOT = 10000
N_SUBSETS = 1000
SEED = 0
H2_THRESHOLD = 0.75

TASKS = {"HotpotQABench": "HotpotQA", "hoverBench": "HoVer", "IFBench": "IFBench", "Papillon": "PUPA",
         "AIMEBench": "AIME", "LiveBenchMathBench": "LiveBench"}
OPTS = {"GEPA": "GEPA", "GEPA-MERGE": "GEPA+Merge", "Abl-SelectBestCandidate": "SelectBest", "Abl-BeamSearch": "Beam"}
MODELS = {"qwen3-8b": "Qwen3-8B", "gpt-41-mini": "GPT-4.1 mini"}


def meta(run_id):
    parts = run_id.split("/")
    group = parts[0] if parts[0] == "authors" else parts[1]
    seed = parts[-2]
    name = parts[-1].split("_")
    task, opt, model = TASKS.get(name[0], name[0]), OPTS.get(name[2], name[2]), MODELS.get(name[3], name[3])
    # the deck's B11 numbers of 2026-11-19 came from our Table 1 runs; Table 3 and the authors' runs are unseen
    unseen = group in ("table3", "authors")
    return {"group": group, "seed": seed, "task": task, "opt": opt, "model": model, "unseen": unseen}


def final_program(run):
    """GEPA returns idxmax of the tracked (validation) scores: the first best, base included."""
    scores = [run["base_val_score"]] + [c["val_score"] for c in run["candidates"]]
    best = max(scores)
    return scores.index(best)


def lists(run):
    """Per-example validation scores of program 0 (base) and every candidate, by program index."""
    return [run["base_list"]] + [c["val_list"] for c in run["candidates"]]


def better_parent(run, c, L):
    """Parent used for comparisons: the better of two parents for a merged candidate."""
    ps = c["parents"]
    if len(ps) == 1:
        return ps[0]
    return max(ps, key=lambda p: (sum(L[p]), -p))


def ancestors(run, prog):
    out, todo = set(), [prog]
    while todo:
        p = todo.pop()
        if p == 0 or p in out:
            continue
        out.add(p)
        todo.extend(run["candidates"][p - 1]["parents"])
    return out


def boot_ci(values, weights=None, B=B_BOOT, seed=SEED):
    """Percentile bootstrap over clusters (runs) of a pooled ratio sum(num)/sum(den)."""
    num = np.array([v[0] for v in values], float)
    den = np.array([v[1] for v in values], float)
    if den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(B, n))
    r = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1e-12)
    return float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def q1(run, m):
    K = len(run["candidates"])
    n_val = run["n_val"]
    cnt = run["counts"]
    budget_val = (K + 1) * n_val
    budget_mb = 6 * cnt["subsample_evals"] + 5 * cnt["merge_tested"]
    ml = run["metric_log"] or {}
    out = {"K": K, "n_val": n_val, "n_selected": run["n_selected"], "n_proposals": cnt["subsample_evals"],
           "merges_tested": cnt["merge_tested"], "no_feedback": cnt["no_feedback"], "perfect": cnt["perfect"],
           "budget_val": budget_val, "budget_mb": budget_mb,
           "share_val_budget": budget_val / (budget_val + budget_mb),
           "ml_val": ml.get("n_val"), "ml_train": ml.get("n_train"),
           "share_val_ml": (ml["n_val"] / (ml["n_val"] + ml["n_train"])) if ml and ml.get("n_train") is not None and (ml["n_val"] + ml["n_train"]) else None,
           "ml_over_budget": ((ml["n_val"] + ml["n_train"]) / (budget_val + budget_mb)) if ml and ml.get("n_train") is not None else None}
    return out


def q2(run):
    """Children that passed the gate: full-validation change against the parent."""
    L = lists(run)
    rows = []
    for c in run["candidates"]:
        if c["mb_child"] is None or c["mb_parent"] is None:
            continue
        p = better_parent(run, c, L)
        child_val = sum(L[c["idx"]]) / run["n_val"]
        parent_val = sum(L[p]) / run["n_val"]
        rows.append({"idx": c["idx"], "merged": c["merged"], "mb_gain": c["mb_child"] - c["mb_parent"],
                     "val_gain": child_val - parent_val})
    return rows


def q3(run, m, rng):
    L = lists(run)
    n_val = run["n_val"]
    if n_val <= 50:
        return None
    S = list(range(50))
    fin = final_program(run)
    lineage = ancestors(run, fin)
    res = {"n_children": 0, "stopped": 0, "wrong_stop": 0, "improving": 0, "lineage_stop": 0,
           "saved": 0, "val_rollouts": len(run["candidates"]) * n_val}
    for c in run["candidates"]:
        p = better_parent(run, c, L)
        child, parent = L[c["idx"]], L[p]
        res["n_children"] += 1
        improving = sum(child) > sum(parent)
        res["improving"] += improving
        stop = sum(child[i] for i in S) < sum(parent[i] for i in S)
        if stop:
            res["stopped"] += 1
            res["saved"] += n_val - 50
            if improving:
                res["wrong_stop"] += 1
            if c["idx"] in lineage or c["idx"] == fin:
                res["lineage_stop"] += 1
    # secondary: random 50-subsets
    saved_shares, wrong_rates = [], []
    for _ in range(N_SUBSETS):
        S2 = rng.choice(n_val, 50, replace=False)
        st = wr = 0
        for c in run["candidates"]:
            p = better_parent(run, c, L)
            child, parent = np.array(L[c["idx"]]), np.array(L[p])
            if child[S2].sum() < parent[S2].sum():
                st += 1
                if child.sum() > parent.sum():
                    wr += 1
        saved_shares.append(st * (n_val - 50) / res["val_rollouts"])
        wrong_rates.append(wr / max(res["improving"], 1))
    res["rand_saved_share_mean"] = float(np.mean(saved_shares))
    res["rand_saved_share_p5_p95"] = (float(np.percentile(saved_shares, 5)), float(np.percentile(saved_shares, 95)))
    res["rand_wrong_rate_mean"] = float(np.mean(wrong_rates))
    res["rand_wrong_rate_p5_p95"] = (float(np.percentile(wrong_rates, 5)), float(np.percentile(wrong_rates, 95)))
    return res


def sign(x):
    return (x > 1e-12) - (x < -1e-12)


def q4(run, m):
    L = lists(run)
    n_val = run["n_val"]
    if n_val <= 100:
        return None
    S = list(range(100))
    R = list(range(100, n_val))
    res = {"n_children": 0, "flips": 0, "n_rest": len(R)}
    for c in run["candidates"]:
        p = better_parent(run, c, L)
        child, parent = L[c["idx"]], L[p]
        res["n_children"] += 1
        d_full = sign(sum(child) - sum(parent))
        d_sub = sign(sum(child[i] for i in S) - sum(parent[i] for i in S))
        if d_full != d_sub:
            res["flips"] += 1
    # final pick under the rule: five best on S100 (ties: older), re-scored on the rest, best on the rest (ties: older)
    progs = list(range(len(L)))
    sub = sorted(progs, key=lambda k: (-sum(L[k][i] for i in S), k))[:5]
    pick = min(sub, key=lambda k: (-sum(L[k][i] for i in R), k))
    actual = final_program(run)
    f = run["score_factor"]
    res["actual"] = actual; res["pick"] = pick; res["same"] = pick == actual
    res["delta_full"] = f * (sum(L[pick]) - sum(L[actual])) / n_val
    res["final_score"] = f * sum(L[actual]) / n_val
    return res


def fmt(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, tuple):
        return "[" + ", ".join(fmt(v, d) for v in x) + "]"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    a = ap.parse_args()
    with gzip.open(a.parsed, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    runs = data["runs"]
    rng = np.random.default_rng(SEED)
    per_run = []
    for run in runs:
        m = meta(run["run"])
        row = {"run": run["run"], **m}
        row["q1"] = q1(run, m)
        row["q2"] = q2(run)
        row["q3"] = q3(run, m, rng)
        row["q4"] = q4(run, m)
        per_run.append(row)

    md = ["# Replay results (plan section 2.15): Q1 to Q4", "",
          f"Input: {a.parsed}, {len(runs)} GEPA-family runs ({sum(1 for r in per_run if r['unseen'])} unseen = Table 3 + authors', "
          f"{sum(1 for r in per_run if not r['unseen'])} exploratory = our Table 1 and PUPA block). "
          f"Bootstrap over runs, B = {B_BOOT}, seed {SEED}; {N_SUBSETS} random subsets, seed {SEED}.", ""]
    out = {"n_runs": len(runs)}

    # ---------------- Q1
    md += ["## Q1. Share of the rollout budget spent on full validation passes", "",
           "GEPA's accounting: a validation pass costs n_val (base pass included), a proposal 6 (parent and child on the 3-example minibatch), a merge test 5. "
           "Metric-log column: logged metric calls on the validation and train splits (examples whose program raised are not logged).", "",
           "| set | task | model | optimizer | runs | share of budget in validation passes, mean (min–max) | metric-log share, mean | logged calls / budget, mean |",
           "|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in per_run:
        key = ("unseen" if r["unseen"] else "exploratory", r["task"], r["model"], r["opt"])
        groups.setdefault(key, []).append(r["q1"])
    q1_rows = []
    for key in sorted(groups):
        g = groups[key]
        sb = [x["share_val_budget"] for x in g]
        sm = [x["share_val_ml"] for x in g if x["share_val_ml"] is not None]
        ob = [x["ml_over_budget"] for x in g if x["ml_over_budget"] is not None]
        q1_rows.append({"key": key, "n": len(g), "share_budget_mean": float(np.mean(sb)), "share_budget_min": min(sb), "share_budget_max": max(sb),
                        "share_ml_mean": float(np.mean(sm)) if sm else None, "ml_over_budget_mean": float(np.mean(ob)) if ob else None})
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(g)} | {np.mean(sb):.3f} ({min(sb):.3f}–{max(sb):.3f}) | "
                  f"{fmt(float(np.mean(sm)) if sm else None)} | {fmt(float(np.mean(ob)) if ob else None)} |")
    allb = [r["q1"]["share_val_budget"] for r in per_run]
    md += ["", f"All {len(per_run)} runs: validation share of the budget {min(allb):.3f} to {max(allb):.3f}, mean {np.mean(allb):.3f}.", ""]
    out["q1"] = {"rows": q1_rows, "all_min": min(allb), "all_max": max(allb), "all_mean": float(np.mean(allb))}

    # ---------------- Q2
    md += ["## Q2. Does the 3-example gate predict the full-validation change?", "",
           "Children that passed the gate (merged candidates excluded, reported below). Positive = full validation score above the parent's.", ""]
    q2out = {}
    md += ["| set | runs | children | positive | zero | negative | positive rate [95 % CI] | Spearman(minibatch gain, val gain) |", "|---|---|---|---|---|---|---|---|"]

    def q2_block(name, rows_sel):
        vals = [(sum(1 for x in r["q2"] if not x["merged"] and x["val_gain"] > 1e-12), sum(1 for x in r["q2"] if not x["merged"])) for r in rows_sel]
        pos = sum(v[0] for v in vals); n = sum(v[1] for v in vals)
        zero = sum(1 for r in rows_sel for x in r["q2"] if not x["merged"] and abs(x["val_gain"]) <= 1e-12)
        neg = n - pos - zero
        ci = boot_ci(vals)
        mb = [x["mb_gain"] for r in rows_sel for x in r["q2"] if not x["merged"]]
        vg = [x["val_gain"] for r in rows_sel for x in r["q2"] if not x["merged"]]
        rho = stats.spearmanr(mb, vg).correlation if len(mb) > 2 else None
        md.append(f"| {name} | {len(rows_sel)} | {n} | {pos} | {zero} | {neg} | {fmt(ci[0]) if ci else '–'} [{fmt(ci[1]) if ci else '–'}, {fmt(ci[2]) if ci else '–'}] | {fmt(rho)} |")
        return {"runs": len(rows_sel), "n": n, "pos": pos, "zero": zero, "neg": neg, "rate": ci[0] if ci else None,
                "ci": (ci[1], ci[2]) if ci else None, "spearman": None if rho is None or (isinstance(rho, float) and math.isnan(rho)) else float(rho)}

    unseen = [r for r in per_run if r["unseen"]]
    expl = [r for r in per_run if not r["unseen"]]
    q2out["unseen_all"] = q2_block("unseen (confirmatory, H2)", unseen)
    for model in sorted(set(r["model"] for r in unseen)):
        q2out[f"unseen_{model}"] = q2_block(f"unseen, {model}", [r for r in unseen if r["model"] == model])
    for opt in sorted(set(r["opt"] for r in unseen)):
        q2out[f"unseen_{opt}"] = q2_block(f"unseen, {opt}", [r for r in unseen if r["opt"] == opt])
    for task in sorted(set(r["task"] for r in unseen)):
        q2out[f"unseen_{task}"] = q2_block(f"unseen, {task}", [r for r in unseen if r["task"] == task])
    q2out["exploratory_all"] = q2_block("exploratory (our Table 1, PUPA block)", expl)
    for task in sorted(set(r["task"] for r in expl)):
        q2out[f"exploratory_{task}"] = q2_block(f"exploratory, {task}", [r for r in expl if r["task"] == task])
    q2out["all"] = q2_block("all 87 runs (descriptive)", per_run)
    # merged candidates
    mv = [(sum(1 for x in r["q2"] if x["merged"] and x["val_gain"] > 1e-12), sum(1 for x in r["q2"] if x["merged"])) for r in per_run]
    mci = boot_ci([v for v in mv if v[1] > 0])
    md += ["", f"Merged candidates (GEPA+Merge, parent = the better of the two): {sum(v[0] for v in mv)} of {sum(v[1] for v in mv)} above the better parent"
           + (f", rate {mci[0]:.3f} [{mci[1]:.3f}, {mci[2]:.3f}]" if mci else "") + ".", ""]
    q2out["merged"] = {"pos": sum(v[0] for v in mv), "n": sum(v[1] for v in mv), "rate": mci[0] if mci else None, "ci": (mci[1], mci[2]) if mci else None}
    h2 = q2out["unseen_all"]
    h2_pass = h2["ci"] is not None and h2["ci"][1] < H2_THRESHOLD
    md += [f"**H2** (positive rate on the unseen runs below {H2_THRESHOLD}): rate {fmt(h2['rate'])}, 95 % interval [{fmt(h2['ci'][0]) if h2['ci'] else '–'}, {fmt(h2['ci'][1]) if h2['ci'] else '–'}]; "
           f"upper bound {'below' if h2_pass else 'not below'} {H2_THRESHOLD} → H2 {'supported' if h2_pass else 'not supported'} (Holm over 3 tests applied in the plan text).", ""]
    q2out["H2"] = {"threshold": H2_THRESHOLD, "supported": h2_pass}
    out["q2"] = q2out

    # ---------------- Q3
    md += ["## Q3. Rule (b): stop a child's validation pass after the first 50 examples if it trails its parent", "",
           "S50 = validation indices 0 to 49 (a seeded shuffle, so a random subset); strict rule. Saved = n_val − 50 rollouts per stopped child, "
           "as a share of the candidates' validation rollouts. Wrong stop = stopped child that beats its parent on the full set. "
           "Lineage stop = the returned program or one of its ancestors would have been stopped.", "",
           "| set | runs | children | stopped | saved share [95 % CI] | improving children | wrongly stopped (share of improving) [95 % CI] | runs with a lineage stop | random S50: saved share mean (p5–p95) | random S50: wrong share mean (p5–p95) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    q3out = {}

    def q3_block(name, sel):
        sel = [r for r in sel if r["q3"] is not None]
        if not sel:
            return None
        saved = boot_ci([(r["q3"]["saved"], r["q3"]["val_rollouts"]) for r in sel])
        wrong = boot_ci([(r["q3"]["wrong_stop"], r["q3"]["improving"]) for r in sel])
        nchild = sum(r["q3"]["n_children"] for r in sel); nstop = sum(r["q3"]["stopped"] for r in sel)
        nimp = sum(r["q3"]["improving"] for r in sel); nwrong = sum(r["q3"]["wrong_stop"] for r in sel)
        lin = sum(1 for r in sel if r["q3"]["lineage_stop"] > 0)
        rs = [r["q3"]["rand_saved_share_mean"] for r in sel]; rw = [r["q3"]["rand_wrong_rate_mean"] for r in sel]
        rs5 = [r["q3"]["rand_saved_share_p5_p95"][0] for r in sel]; rs95 = [r["q3"]["rand_saved_share_p5_p95"][1] for r in sel]
        rw5 = [r["q3"]["rand_wrong_rate_p5_p95"][0] for r in sel]; rw95 = [r["q3"]["rand_wrong_rate_p5_p95"][1] for r in sel]
        md.append(f"| {name} | {len(sel)} | {nchild} | {nstop} | {fmt(saved[0])} [{fmt(saved[1])}, {fmt(saved[2])}] | {nimp} | {nwrong} ({fmt(wrong[0]) if wrong else '–'}) "
                  f"[{fmt(wrong[1]) if wrong else '–'}, {fmt(wrong[2]) if wrong else '–'}] | {lin} of {len(sel)} | {np.mean(rs):.3f} ({np.mean(rs5):.3f}–{np.mean(rs95):.3f}) | "
                  f"{np.mean(rw):.3f} ({np.mean(rw5):.3f}–{np.mean(rw95):.3f}) |")
        return {"runs": len(sel), "children": nchild, "stopped": nstop, "saved_share": saved[0], "saved_ci": (saved[1], saved[2]),
                "improving": nimp, "wrong": nwrong, "wrong_share": wrong[0] if wrong else None, "wrong_ci": (wrong[1], wrong[2]) if wrong else None,
                "lineage_runs": lin, "rand_saved_mean": float(np.mean(rs)), "rand_wrong_mean": float(np.mean(rw))}

    q3out["all"] = q3_block("all runs with n_val > 50", per_run)
    q3out["ours_qwen"] = q3_block("our Qwen3-8B runs (decision rule)", [r for r in per_run if r["group"] != "authors"])
    for task in ["HotpotQA", "HoVer", "IFBench", "PUPA", "LiveBench"]:
        q3out[f"ours_{task}"] = q3_block(f"ours, {task}", [r for r in per_run if r["group"] != "authors" and r["task"] == task])
        q3out[f"authors_{task}"] = q3_block(f"authors, {task}", [r for r in per_run if r["group"] == "authors" and r["task"] == task])
    for opt in ["GEPA", "GEPA+Merge", "SelectBest", "Beam"]:
        q3out[f"all_{opt}"] = q3_block(f"all, {opt}", [r for r in per_run if r["opt"] == opt])
    md += ["", "Per task and seed (our runs), lineage stops: " + "; ".join(
        f"{r['task']} {r['opt']} {r['seed']}: {r['q3']['lineage_stop']}" for r in per_run if r["group"] != "authors" and r["q3"] is not None and r["q3"]["lineage_stop"] > 0) + ".", ""]
    # decision rule for the confirmation run
    dq = q3out["ours_qwen"]
    lineage_by_task = {}
    for r in per_run:
        if r["group"] != "authors" and r["q3"] is not None:
            lineage_by_task.setdefault((r["task"], r["opt"]), []).append(r["q3"]["lineage_stop"] > 0)
    worst = max((sum(v) for v in lineage_by_task.values()), default=0)
    rule_b = dq is not None and dq["saved_share"] >= 0.25 and (dq["wrong_share"] or 0) <= 0.10 and worst <= 1
    md += [f"**Decision rule (b)** on our runs: saved share {fmt(dq['saved_share']) if dq else '–'} (≥ 0.25 needed), wrongly stopped share of improving children "
           f"{fmt(dq['wrong_share']) if dq else '–'} (≤ 0.10 needed), most seeds with a lineage stop in one task and optimizer: {worst} (≤ 1 needed) → rule (b) "
           f"{'qualifies' if rule_b else 'does not qualify'} for the confirmation run.", ""]
    q3out["rule_b_qualifies"] = rule_b; q3out["lineage_worst_seeds"] = worst
    out["q3"] = q3out

    # ---------------- Q4
    md += ["## Q4. Rule (a): search on the first 100 validation examples, re-score the five best on the rest", "",
           "S100 = indices 0 to 99. Decision flip = the sign of child − parent differs between S100 and the full set. Final pick = the five programs best on S100 "
           "(base included; ties: older) re-scored on the remaining examples, the best of those (ties: older), compared with the program GEPA returned.", "",
           "| set | runs | children | flips [95 % CI] | runs where the pick changes | mean Δ full-set score of the pick vs the returned program (points, changed runs) |",
           "|---|---|---|---|---|---|"]
    q4out = {}

    def q4_block(name, sel):
        sel = [r for r in sel if r["q4"] is not None]
        if not sel:
            return None
        fl = boot_ci([(r["q4"]["flips"], r["q4"]["n_children"]) for r in sel])
        changed = [r for r in sel if not r["q4"]["same"]]
        dl = [r["q4"]["delta_full"] for r in changed]
        md.append(f"| {name} | {len(sel)} | {sum(r['q4']['n_children'] for r in sel)} | {fmt(fl[0])} [{fmt(fl[1])}, {fmt(fl[2])}] | {len(changed)} of {len(sel)} | "
                  f"{fmt(float(np.mean(dl)), 2) if dl else '–'} |")
        return {"runs": len(sel), "flip_share": fl[0], "flip_ci": (fl[1], fl[2]), "changed": len(changed),
                "delta_mean": float(np.mean(dl)) if dl else None, "deltas": dl}

    q4out["all"] = q4_block("all runs with n_val > 100", per_run)
    q4out["ours_qwen"] = q4_block("our Qwen3-8B runs (decision rule)", [r for r in per_run if r["group"] != "authors"])
    for task in ["HotpotQA", "HoVer", "IFBench", "PUPA", "LiveBench"]:
        q4out[f"ours_{task}"] = q4_block(f"ours, {task}", [r for r in per_run if r["group"] != "authors" and r["task"] == task])
        q4out[f"authors_{task}"] = q4_block(f"authors, {task}", [r for r in per_run if r["group"] == "authors" and r["task"] == task])
    md += ["", "PUPA (n_val 111) and LiveBench (121) leave only 11 and 21 examples for the re-scoring; their rows are shown but the rule was written for 300-example sets.", ""]
    same_by_task = {}
    for r in per_run:
        if r["group"] != "authors" and r["q4"] is not None:
            same_by_task.setdefault((r["task"], r["opt"]), []).append(r["q4"]["same"])
    fewest_same = min((sum(v) for v in same_by_task.values()), default=0)
    da = q4out["ours_qwen"]
    rule_a = da is not None and fewest_same >= 2 and da["flip_share"] <= 0.20
    md += [f"**Decision rule (a)** on our runs: fewest seeds with an unchanged pick in one task and optimizer: {fewest_same} (≥ 2 needed), decision flips "
           f"{fmt(da['flip_share']) if da else '–'} (≤ 0.20 needed) → rule (a) {'qualifies' if rule_a else 'does not qualify'}.", ""]
    q4out["rule_a_qualifies"] = rule_a; q4out["fewest_same_seeds"] = fewest_same
    out["q4"] = q4out

    # per-run csv
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "group", "task", "model", "opt", "seed", "unseen", "K", "n_val", "n_proposals", "merges_tested", "share_val_budget", "share_val_ml",
                    "q2_children", "q2_positive", "q3_stopped", "q3_saved_share", "q3_improving", "q3_wrong", "q3_lineage_stop",
                    "q4_flips", "q4_children", "q4_same", "q4_delta_full", "final_program", "final_score"])
        for r in per_run:
            q = r["q1"]; c2 = [x for x in r["q2"] if not x["merged"]]; t3 = r["q3"]; t4 = r["q4"]
            w.writerow([r["run"], r["group"], r["task"], r["model"], r["opt"], r["seed"], r["unseen"], q["K"], q["n_val"], q["n_proposals"], q["merges_tested"],
                        f"{q['share_val_budget']:.4f}", fmt(q["share_val_ml"], 4), len(c2), sum(1 for x in c2 if x["val_gain"] > 1e-12),
                        t3["stopped"] if t3 else "", f"{t3['saved'] / t3['val_rollouts']:.4f}" if t3 else "", t3["improving"] if t3 else "", t3["wrong_stop"] if t3 else "",
                        t3["lineage_stop"] if t3 else "", t4["flips"] if t4 else "", t4["n_children"] if t4 else "", t4["same"] if t4 else "",
                        f"{t4['delta_full']:.2f}" if t4 else "", t4["actual"] if t4 else "", f"{t4['final_score']:.2f}" if t4 else ""])
    with open(a.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(a.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {a.out_md}, {a.out_json}, {a.out_csv}")


if __name__ == "__main__":
    main()
