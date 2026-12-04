"""
Train, validation and test examples of the five Table 1 benchmarks for seeds 0, 1 and 2, built the
way scripts/run_experiments.py builds them (for seed 1 and 2 train + val are shuffled together with
random.Random(seed) and cut again). Every input field of every example is written as text with the
white space collapsed (plan 2.17, part A).

Run on Snellius with the code of the runs on the path, offline:
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$HOME/gepa-repro $HOME/gepa-repro/.venv/bin/python \
      analysis/tokens/build_splits.py --out $HOME/ext_final/tokens/splits.json
"""
import argparse
import json
import random

BENCHES = ["HotpotQABench", "hoverBench", "IFBench", "AIMEBench", "LiveBenchMathBench"]


def norm(s):
    return " ".join(str(s).split())


def rows(data):
    return [{k: norm(v) for k, v in ex.inputs().items() if isinstance(v, str)} for ex in data]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from scripts.experiment_configs import get_benchmarks

    metas = {(m.name or m.benchmark.__name__): m for m in get_benchmarks()}
    out = {}
    for name in BENCHES:
        b = metas[name].benchmark()
        train, val, test = list(b.train_set), list(b.val_set), list(b.test_set)
        out[name] = {}
        for seed in [0, 1, 2]:
            tr, va = train, val
            if seed != 0:
                # same lines as run_experiments.py
                combined = train + val
                random.Random(seed).shuffle(combined)
                tr, va = combined[:len(train)], combined[len(train):]
            out[name][str(seed)] = {"train": rows(tr), "val": rows(va), "test": rows(test)}
            print(name, "seed", seed, "train", len(tr), "val", len(va), "test", len(test), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
