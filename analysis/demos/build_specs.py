"""
Write the score_programs spec files for plan section 2.18: per task and seed the six programs
B, G, M, G+D, B+D and M-D.

G's instructions: analysis/outputs/module_swap_programs.json (rebuilt from the logs, plan 2.16).
M's instructions and demos: the file written by analysis/demos/extract_programs.py.

usage (repo root): python -I analysis/demos/build_specs.py --mipro analysis/outputs/demos_mipro_programs.json \
           --outdir analysis/outputs/demos_specs
"""

import argparse
import json
import os

RUNS = {"hotpot": "HotpotQABench_HotpotMultiHop", "hover": "hoverBench_HoverMultiHop"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gepa", default="analysis/outputs/module_swap_programs.json")
    ap.add_argument("--mipro", required=True)
    ap.add_argument("--results", default="results/table1_h100")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    gepa = json.load(open(args.gepa, encoding="utf-8"))
    mipro = json.load(open(args.mipro, encoding="utf-8"))
    os.makedirs(args.outdir, exist_ok=True)
    rows = []
    for task, prefix in RUNS.items():
        for seed in (0, 1, 2):
            g = [r for r in gepa if r["run_dir"] == f"{prefix}_GEPA_qwen3-8b" and r["seed"] == seed]
            m = [r for r in mipro if r["run_dir"] == f"{prefix}_MIPROv2-Heavy_qwen3-8b" and r["seed"] == seed]
            assert len(g) == 1 and not g[0]["problems"] and len(m) == 1, (task, seed)
            assert m[0]["values_written_as_strings"] == 0, (task, seed, "a demo value was not JSON")
            g_instr = g[0]["gepa_instructions"]
            m_instr = {mod: v["instructions"] for mod, v in m[0]["modules"].items()}
            m_demos = {mod: v["demos"] for mod, v in m[0]["modules"].items()}
            spec = {"task": task, "seed": seed,
                    "lm_config_from": os.path.join(args.results, f"seed_{seed}", f"{prefix}_GEPA_qwen3-8b"),
                    "programs": {
                        "B": {},
                        "G": {"instructions": g_instr},
                        "M": {"instructions": m_instr, "demos": m_demos},
                        "G+D": {"instructions": g_instr, "demos": m_demos},
                        "B+D": {"demos": m_demos},
                        "M-D": {"instructions": m_instr},
                    }}
            path = os.path.join(args.outdir, f"{task}_s{seed}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(spec, f, indent=1, ensure_ascii=False)
            for mod, demos in m_demos.items():
                rows.append((task, seed, mod, len(demos), sum(len(json.dumps(d, ensure_ascii=False)) for d in demos),
                             len(m_instr[mod]), len(g_instr.get(mod, ""))))
    with open(os.path.join(args.outdir, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Programs of plan 2.18\n\n| task | seed | module | MIPROv2 demos | characters of the demos | MIPROv2 instruction chars | "
                "GEPA instruction chars (0 = Baseline text kept) |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(map(str, r)) + " |\n")
    print(f"{len(rows)} module rows, specs in {args.outdir}")


if __name__ == "__main__":
    main()
