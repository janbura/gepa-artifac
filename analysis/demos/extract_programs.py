"""
Read the instructions and few-shot demos of saved optimized programs (plan section 2.18).

Opens evaluation_results/optimized_program of our own runs with dspy.load (the main
environment is needed) and writes, per run and module, the instruction text and the demos
as plain JSON. A demo value that is not JSON is written as its string and counted.

usage (repo root): .venv/bin/python -m analysis.demos.extract_programs --out OUT.json RUN_DIR [RUN_DIR ...]
"""

import argparse
import json
import os
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    import dspy

    out = []
    for d in args.run_dirs:
        prog = dspy.load(os.path.abspath(os.path.join(d, "evaluation_results", "optimized_program")))
        coerced = [0]

        def plain(v):
            try:
                json.dumps(v)
                return v
            except TypeError:
                coerced[0] += 1
                return str(v)

        modules = {}
        for name, pred in prog.named_predictors():
            demos = []
            for demo in pred.demos:
                item = demo.toDict() if hasattr(demo, "toDict") else dict(demo)
                demos.append({k: plain(v) for k, v in item.items()})
            modules[name] = {"instructions": pred.signature.instructions, "demos": demos}
        seed = re.search(r"seed_(\d+)", os.path.abspath(d))
        out.append({"run_dir": os.path.basename(os.path.normpath(d)), "seed": int(seed.group(1)) if seed else None,
                    "modules": modules, "values_written_as_strings": coerced[0]})
        print(out[-1]["run_dir"], out[-1]["seed"], {m: len(v["demos"]) for m, v in modules.items()}, "coerced", coerced[0])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
