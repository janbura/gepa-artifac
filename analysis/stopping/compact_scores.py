"""Copy score files of score_programs.py without the retrieved passages, for the repo.

The full files (12 to 21 MB each, mostly the passages of every prediction) stay on the cluster.
Everything the analyses read is kept: scores per example, errors, instructions, demo counts, the
answers, and the record of a continued scoring. Each copy carries the md5 of the full file.

usage: python analysis/stopping/compact_scores.py --out DIR FILE.json [FILE.json ...]
"""
import argparse
import hashlib
import json
import os

DROP = ["hop1_docs", "hop2_docs", "retrieved_docs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for path in args.files:
        raw = open(path, "rb").read()
        d = json.loads(raw)
        for v in d["programs"].values():
            for p in v["predictions"]:
                for k in DROP:
                    p.pop(k, None)
        d["compact_copy_of"] = {"file": os.path.basename(path), "md5": hashlib.md5(raw).hexdigest(), "dropped": DROP}
        dst = os.path.join(args.out, os.path.basename(path))
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        print(f"{dst}: {len(raw) / 1e6:.1f} MB -> {os.path.getsize(dst) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
