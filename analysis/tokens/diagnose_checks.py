"""
Plan 2.17 part A: causes of the failed checks (a) and (d) of summarize_tokens.py, written after they failed.

(d) More program requests than metric calls x modules: DSPy's chat adapter retries a call whose answer
    does not parse with its JSON adapter (a second request; the system message then says "Outputs will
    be a JSON object"). Counted per phase, with the finish reason of the answer.
(a) Output tokens below the server log's count: the server finished requests whose answer was never
    logged (failed batches, lost requests). Counted: requests the server finished (max_tokens > 64)
    against answered requests in the response log.

Same logs and the same phase rules as count_tokens.py (imported from it). No tokenizer.
usage (Snellius): python analysis/tokens/diagnose_checks.py --jobs analysis/tokens/jobs.json --only J1,J2 \
    --splits ~/ext_final/tokens/splits.json --archive ~/repro_archive/arbor_logs --results results/table1_h100
"""
import argparse
import collections
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_tokens as ct  # noqa: E402

JSON_MARK = "Outputs will be a JSON object with the following fields"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--only", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    specs = [s for s in json.load(open(args.jobs, encoding="utf-8")) if s["job"] in args.only.split(",")]
    all_splits = json.load(open(args.splits, encoding="utf-8"))
    for spec in specs:
        job, bench, seed, kind = spec["job"], spec["bench"], str(spec["seed"]), spec["kind"]
        adir = os.path.join(args.archive, job)
        where = collections.defaultdict(set)
        for split, rows in all_splits[bench][seed].items():
            for ex in rows:
                for v in ex.values():
                    where[v].add(split)
        mods = ct.module_signatures(os.path.join(args.results, f"seed_{seed}", spec["runs"][0], "config.json"))
        first_field = {name: ins[0] for (ins, outs), name in mods.items()}

        finish = {}
        for line in gzip.open(os.path.join(adir, "inference_responses.jsonl.gz"), "rt", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                ch = (r.get("response") or {}).get("choices") or []
                if ch:
                    finish[r["id"]] = ch[0].get("finish_reason")

        count = collections.Counter()
        for line in gzip.open(os.path.join(adir, "inference_requests.jsonl.gz"), "rt", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = (r.get("request") or {}).get("messages") or []
            sysmsg = next((m.get("content") or "" for m in msgs if m.get("role") == "system"), "")
            sf = ct.system_fields(sysmsg) if sysmsg else None
            module = mods.get(sf) if sf else None
            if module is None:
                continue
            users = [m.get("content") or "" for m in msgs if m.get("role") == "user"]
            fields = {}
            for k, v in ct.USER_FIELD.findall(users[-1] if users else ""):
                fields.setdefault(k, v)
            s = where.get(ct.norm(fields.get(first_field[module], "")), set())
            phase = next(iter(s)) if len(s) == 1 else ("ambiguous" if s else "unmatched")
            adapter = "json" if JSON_MARK in sysmsg else "chat"
            count[(phase, adapter, finish.get(r.get("id"), "no answer"))] += 1

        done, created = 0, set()
        for line in gzip.open(os.path.join(adir, f"arbor-{job}.log.gz"), "rt", encoding="utf-8", errors="replace"):
            m = ct.CREATED.search(line)
            if m:
                if int(m.group(2)) > 64:
                    created.add(m.group(1))
                continue
            m = ct.DONE.search(line)
            if m and m.group(1) in created:
                done += 1
        answered = len(finish)
        print(f"== {job} {bench} s{seed} {kind}: server finished {done} requests (max_tokens > 64), "
              f"response log has {answered} answers (incl. 1 server check)")
        for phase in ["train", "val", "test"]:
            items = {k: v for k, v in count.items() if k[0] == phase}
            chat = sum(v for k, v in items.items() if k[1] == "chat")
            js = sum(v for k, v in items.items() if k[1] == "json")
            cut = sum(v for k, v in items.items() if k[1] == "chat" and k[2] == "length")
            print(f"   {phase}: chat-adapter requests {chat} (cut at the token limit {cut}), JSON-adapter requests {js}")


if __name__ == "__main__":
    main()
