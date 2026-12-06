"""Rebuild the HotpotQA and HoVer test splits with the artifact's own benchmark classes and write
them as JSON for hop_recall.py (plan section 2.15, Q5).

Run inside the WSL environment of the project (datasets, dspy installed), from the repository root:
  HF_HOME=<cache> python analysis/replay/build_test_splits.py --out <dir>
The artifact loads the datasets under their old hub names ("hotpot_qa", "hover"); recent versions of
`datasets` only resolve the namespaced names, so load_dataset is wrapped to map the names.
"""
import argparse
import json
import os
import sys

import datasets

_orig = datasets.load_dataset
NAME_MAP = {"hotpot_qa": "hotpotqa/hotpot_qa", "hover": "hover-nlp/hover"}


def _load(name, *args, **kwargs):
    return _orig(NAME_MAP.get(name, name), *args, **kwargs)


datasets.load_dataset = _load
sys.path.insert(0, os.getcwd())
from gepa_artifact.benchmarks.hotpotQA.hotpot_data import HotpotQABench  # noqa: E402
from gepa_artifact.benchmarks.hover.hover_data import hoverBench  # noqa: E402
import gepa_artifact.benchmarks.hotpotQA.hotpot_data as hd  # noqa: E402
import gepa_artifact.benchmarks.hover.hover_data as hvd  # noqa: E402

hd.load_dataset = _load
hvd.load_dataset = _load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = HotpotQABench()
    test = b.get_test_set()
    rows = [{"idx": i, "id": ex["id"], "question": ex["question"], "answer": ex["answer"],
             "gold_titles": sorted(set(ex["supporting_facts"]["title"]))} for i, ex in enumerate(test)]
    with open(os.path.join(a.out, "hotpot_test.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print("hotpot test", len(rows), "val", len(b.val_set), "train", len(b.train_set))
    b = hoverBench()
    test = b.get_test_set()
    rows = [{"idx": i, "claim": ex["claim"], "label": ex["label"],
             "gold_titles": sorted(set(f["key"] for f in ex["supporting_facts"]))} for i, ex in enumerate(test)]
    with open(os.path.join(a.out, "hover_test.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print("hover test", len(rows), "val", len(b.val_set), "train", len(b.train_set))


if __name__ == "__main__":
    main()
