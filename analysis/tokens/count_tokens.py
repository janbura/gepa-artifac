"""
Token count of the 30 Table 1 optimizer jobs from Arbor's request and response logs (plan 2.17, part A).

For every request that reached the server: the phase (writing new prompts, runs on train, validation
or test examples, unmatched), the module, the input tokens (Qwen3 chat template with the generation
prompt), the output tokens (response text with its thinking block, + 1 end token for finish reason
"stop") and the thinking tokens (the text between <think> and </think>). Writes one CSV per job (one row per
request) and one summary JSON per job, with the job totals the checks need: vLLM's own count of
generated tokens from the server log, the length of every prompt the server rejected as too long,
metric-log lines and proposer-log lines of the job's runs.

The logs are read as data only. Run on Snellius (CPU job, offline):
  HF_HUB_OFFLINE=1 $HOME/gepa-repro/.venv/bin/python analysis/tokens/count_tokens.py \
      --jobs analysis/tokens/jobs.json --splits $HOME/ext_final/tokens/splits.json \
      --archive $HOME/repro_archive/arbor_logs --results results/table1_h100 --out $HOME/ext_final/tokens
"""
import argparse
import collections
import csv
import gzip
import json
import os
import re
from multiprocessing import Pool

TOKENIZER = "qwen/qwen3-8b"  # the model name the runs gave Arbor; read from the HF cache
REFLECTION_START = "I provided an assistant with the following instructions"
SIG = re.compile(r"(\S+) = (?:Predict|ChainOfThought)\(StringSignature\(([^)]*?) -> ([^\n]*)")
FIELD_LINE = re.compile(r"^\d+\. `(\w+)`", re.M)
# a field ends at the next field, at the output request of DSPy's chat or JSON adapter, or at the end
USER_FIELD = re.compile(r"\[\[ ## (\w+) ## \]\]\n(.*?)(?=\n\n\[\[ ## |\n\nRespond with the corresponding output fields"
                        r"|\n\nRespond with a JSON object in the following order of fields|\Z)", re.S)
CREATED = re.compile(r"\[LIFECYCLE\] Created chat request (\S+?): max_tokens=(\d+)")
DONE = re.compile(r"\[LIFECYCLE\] Request (\S+) is complete and will be finalized\. Generated (\d+) tokens")
TOO_LONG = re.compile(r"decoder prompt \(length (\d+)\) is longer than the maximum model length")

ARGS = None


def norm(s):
    return " ".join(str(s).split())


def read_lines(path):
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().splitlines()
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", encoding="utf-8").read().splitlines()
    return None


def module_signatures(config_path):
    prog = json.load(open(config_path, encoding="utf-8"))["program"]
    mods = {}
    for m in SIG.finditer(prog):
        ins = tuple(x.strip() for x in m.group(2).split(","))
        outs = tuple(x.strip() for x in m.group(3).split(","))
        mods[(ins, outs)] = m.group(1)
    return mods


def system_fields(text):
    i = text.find("Your input fields are:")
    o = text.find("Your output fields are:")
    if i < 0 or o < 0:
        return None
    e = text.find("All interactions will be structured", o)
    return tuple(FIELD_LINE.findall(text[i:o])), tuple(FIELD_LINE.findall(text[o:e if e > 0 else len(text)]))


def server_log_totals(path):
    created, generated, too_long = {}, 0, []
    if not os.path.exists(path):
        return None, []
    for line in gzip.open(path, "rt", encoding="utf-8", errors="replace"):
        m = CREATED.search(line)
        if m:
            if int(m.group(2)) > 64:  # leave out the server check, as check_job.sh does
                created[m.group(1)] = 1
            continue
        m = DONE.search(line)
        if m and m.group(1) in created:
            generated += int(m.group(2))
            continue
        m = TOO_LONG.search(line)
        if m:
            too_long.append(int(m.group(1)))
    return generated, too_long


def process(spec):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    job, bench, seed, kind = spec["job"], spec["bench"], str(spec["seed"]), spec["kind"]
    adir = os.path.join(ARGS.archive, job)
    results = spec.get("results", ARGS.results)  # the test jobs of dev_jobs.json name their own folder

    splits = json.load(open(ARGS.splits, encoding="utf-8"))[bench][seed]
    where = collections.defaultdict(set)
    for split, rows in splits.items():
        for ex in rows:
            for v in ex.values():
                where[v].add(split)
    mods = module_signatures(os.path.join(results, f"seed_{seed}", spec["runs"][0], "config.json"))
    first_field = {name: ins[0] for (ins, outs), name in mods.items()}

    def n_tokens(text):
        return len(tok.encode(text, add_special_tokens=False)) if text else 0

    # responses first, counted at once so that no response text is kept in memory
    resp = {}
    bad_resp = 0
    multi_choice = 0
    for line in gzip.open(os.path.join(adir, "inference_responses.jsonl.gz"), "rt", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        c = r.get("response") or {}
        choices = c.get("choices") or []
        if not choices:
            bad_resp += 1
            continue
        if len(choices) > 1:
            multi_choice += 1
        n_out = n_think = 0
        for ch in choices:  # every choice was generated, so all of them count
            content = (ch.get("message") or {}).get("content") or ""
            n_out += n_tokens(content) + (1 if ch.get("finish_reason") == "stop" else 0)
            a = content.find("<think>")
            if a >= 0 and not content[:a].strip():
                b = content.find("</think>", a)
                n_think += n_tokens(content[a + len("<think>"):b if b >= 0 else len(content)])
        resp[r["id"]] = (choices[0].get("finish_reason"), c.get("created"), n_out, n_think)

    out_rows = []
    unmatched_examples = []
    unknown = collections.Counter()
    no_response_inputs = []
    n_requests = 0
    for line in gzip.open(os.path.join(adir, "inference_requests.jsonl.gz"), "rt", encoding="utf-8"):
        if not line.strip():
            continue
        n_requests += 1
        r = json.loads(line)
        q = r.get("request") or {}
        msgs = q.get("messages") or []
        first = msgs[0] if msgs else {}
        if len(msgs) == 1 and first.get("role") == "user" and (first.get("content") or "").strip() == "Say ok.":
            phase, module = "server_check", "-"
        elif len(msgs) == 1 and first.get("role") == "user" and (first.get("content") or "").startswith(REFLECTION_START):
            phase, module = "writing", "reflection"
        else:
            sysmsg = next((m.get("content") or "" for m in msgs if m.get("role") == "system"), None)
            sf = system_fields(sysmsg) if sysmsg else None
            module = mods.get(sf) if sf else None
            if module is None:
                phase = "writing" if kind == "mipro" else "unmatched"
                module = "proposer" if kind == "mipro" else "unknown"
                unknown[str(sf) if sf else "no field list"] += 1
            else:
                users = [m.get("content") or "" for m in msgs if m.get("role") == "user"]
                fields = {}
                for k, v in USER_FIELD.findall(users[-1] if users else ""):
                    fields.setdefault(k, v)
                key = norm(fields.get(first_field[module], ""))
                s = where.get(key, set())
                phase = next(iter(s)) if len(s) == 1 else ("ambiguous" if s else "unmatched")
                if phase == "unmatched" and len(unmatched_examples) < 5:
                    unmatched_examples.append({"module": module, "fields": sorted(fields), "text": key[:200]})
        n_in = len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)) if msgs else 0
        if r.get("id") not in resp:
            no_response_inputs.append({"phase": phase, "module": module, "input_tokens": n_in})
            continue
        finish, created, n_out, n_think = resp[r["id"]]
        out_rows.append((phase, module, finish, n_in, n_out, n_think, created))

    os.makedirs(ARGS.out, exist_ok=True)
    with gzip.open(os.path.join(ARGS.out, f"requests_{job}.csv.gz"), "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "module", "finish", "input_tokens", "output_tokens", "thinking_tokens", "created"])
        w.writerows(out_rows)

    by = collections.defaultdict(lambda: [0, 0, 0, 0])
    for phase, module, finish, n_in, n_out, n_think, created in out_rows:
        for key in [phase, f"{phase}|{module}"]:
            by[key][0] += 1
            by[key][1] += n_in
            by[key][2] += n_out
            by[key][3] += n_think
    generated, too_long = server_log_totals(os.path.join(adir, f"arbor-{job}.log.gz"))

    runs = {}
    for run in spec["runs"]:
        rd = os.path.join(results, f"seed_{seed}", run)
        lines = {}
        for s in ["train", "val", "test"]:
            ls = read_lines(os.path.join(rd, "metric_logs", f"{s}.jsonl"))
            lines[s] = None if ls is None else sum(1 for x in ls if x.strip())
        props = read_lines(os.path.join(rd, "instruction_proposer_inpouts.jsonl"))
        runs[run] = {"metric_lines": lines, "proposer_lines": None if props is None else sum(1 for x in props if x.strip())}

    summary = {**spec, "modules": sorted(mods.values()), "requests_logged": n_requests,
               "responses_without_choices": bad_resp, "responses_with_several_choices": multi_choice,
               "answered": len(out_rows), "responses_logged": len(resp),
               "no_response": no_response_inputs, "server_generated_tokens": generated,
               "server_rejected_prompt_lengths": too_long,
               "unknown_field_lists": unknown.most_common(20),
               "unmatched_examples": unmatched_examples,
               "totals": {k: dict(zip(["requests", "input_tokens", "output_tokens", "thinking_tokens"], v)) for k, v in sorted(by.items())},
               "runs": runs}
    with open(os.path.join(ARGS.out, f"summary_{job}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return f"{job} {bench} s{seed} {kind}: {len(out_rows)} answered, {len(no_response_inputs)} without response, " \
           f"phases {[(k, v[0]) for k, v in sorted(by.items()) if '|' not in k]}"


def init(args):
    global ARGS
    ARGS = args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma list of job ids (test run)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    specs = json.load(open(args.jobs, encoding="utf-8"))
    if args.only:
        specs = [s for s in specs if s["job"] in args.only.split(",")]
    # the biggest jobs first, so the pool is not left waiting on one at the end
    specs.sort(key=lambda s: -os.path.getsize(os.path.join(args.archive, s["job"], "inference_requests.jsonl.gz")))
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool:
        for msg in pool.imap_unordered(process, specs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
