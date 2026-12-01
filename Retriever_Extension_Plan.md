# Retriever extension: are GEPA's retrieval gains BM25-specific?

Branch `feat/retriever-transfer`, created on 2026-12-01 from `feat/pilot-caps` at `6a97b21`.
**Budget: at most 1,000 SBU** for everything in this file. Jobs run on scur0907 (course account `gpuuva090`, which expires on 2026-12-18).
Each job's time limit bounds its cost, and `scripts/snellius/sbu_guard.sh` refuses any submission that could pass the cap.
After every job, fill in the SBU ledger (§4) and the checks (§3), then commit with `docs(retrievers): ...`.

## Question

HotpotQA and HoVer retrieve with a fixed BM25 `search()`: bm25s with k1 0.9 and b 0.4, over `wiki.abstracts.2017`, which has 5,233,330 passages.
GEPA rewrites only the prompts, so part of its gain may come from learning queries that suit BM25.
We test whether programs optimized on BM25 keep their gain when the retriever is swapped for a dense one, E5-base-v2, on the same corpus.

**First result, with no new optimization.** The BM25-optimized programs of Table 1 are saved (3 seeds, `results/table1_h100/`). We test them on dense and compare two gains:

- gain on BM25 = GEPA − Baseline, both on BM25 (Table 1 values, no rerun)
- gain on dense = the BM25-optimized GEPA program tested on dense − Baseline on dense

If the gain shrinks on dense, part of it is BM25-specific. MIPROv2's programs are the control: they tell us whether the effect is specific to GEPA or affects any optimizer tuned on BM25.
HoVer comes first, because its score is retrieval itself (were all gold documents retrieved?). HotpotQA's exact-match score also depends on answering.

Deferred, because together they cost far more than 1,000 SBU:
- SPLADE
- full GEPA runs on each new retriever, at about 1,300 SBU per seed (GEPA and GEPA+Merge pair job)
- the multi-retriever GEPA variant

The full extension would cost about 21–23k SBU (feasibility study of 2026-11-27).
The deferred parts can run later on the account `begyed`, which will have about 15k SBU. What to run there is decided after stage 2 (§6).

## 1. Stages and instructions

**Stage 0: setup, on the login node, 0 SBU**

```sh
cd ~/gepa-artifac && git switch feat/retriever-transfer && git pull --ff-only
bash scripts/snellius/apply_arbor_timeouts.sh                                     # F85, once per checkout
git -C gepa_artifact/utils/arbor apply scripts/snellius/arbor_startup_wait.patch  # F111
git -C gepa_artifact/utils/arbor apply scripts/snellius/arbor_worker_wait.patch   # F115
uv sync --locked --extra retrieval --inexact  # adds faiss-cpu only; --inexact keeps the spaCy model, which is not in uv.lock (C2)
.venv/bin/python -m scripts.retrievers.build_dense_index --download_only    # E5 at a pinned revision, plus an offline load test (jobs run offline)
.venv/bin/python -m scripts.retrievers.check_switch --mode bm25             # C1, about 4 min
mkdir -p /scratch-shared/$USER/retrievers
```

The login node allows 8 GB of memory per user. Anything that loads the dense index (16 GB) therefore runs inside a job.
Code tests without the real index: `build_dense_index --smoke 20000 --out_dir <tmp>` builds a test index over the first 20,000 passages. `check_switch --mode e5 --index_dir <tmp> --report <tmp>/report.json --allow_smoke` then tests the dense search path on it. Retrieval refuses such an index unless `GEPA_DENSE_ALLOW_SMOKE=1` is set.

**Stage 1: dense index, one job on `gpu_a100` with a 2 h limit (at most 256 SBU)**

```sh
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 256 && \
  sbatch -p gpu_a100 -t 02:00:00 scripts/retrievers/index_job.sh
```

- Encodes every passage as `"passage: Title | text"` (max 256 tokens, fp16, normalized embeddings).
- Writes `emb.f16.npy` (8.0 GB) to `/scratch-shared/$USER/retrievers/e5-base-v2/`, plus a FAISS IVF-Flat inner-product index `ivf8192_flat_ip.faiss` (16.1 GB, built on the CPU) and `manifest.json`.
- Then measures checks C4–C7 and writes the results to `results/retriever_transfer/index_report.json`.
- Last, it runs `check_switch --mode e5` (C3 and part of C8) and writes `results/retriever_transfer/check_switch_e5.txt`.
- A resubmitted job continues where the last one stopped. Expected run time is about 1 h (about 130 SBU).

**Stage 1b: replay of the logged queries, on CPU (login node, or `genoa` with at most 32 SBU); needs the access of C13**

- Extracts the hop-2 and hop-3 queries that the BM25-optimized programs and the Baseline generated on the HoVer test set, from B's DSPy caches or Arbor logs.
- Retrieves them with BM25 and with dense, and computes the recall per hop.
- This is the first answer at the query level, and it costs no LLM call.

**Stage 2: cross-evaluation, one job on `gpu_h100` with a 2 h limit (at most 384 SBU); only after C1–C9 pass**

```sh
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 384 && \
  sbatch -p gpu_h100 -t 02:00:00 scripts/snellius/qwen_job.sh scripts/retrievers/cmds_stage2_hover.txt $HOME/arbor-envs/vllm091
```

One Arbor server runs everything: first a smoke test on 5 examples, then full test evaluations (300 examples, 32 threads each), always 3 at a time.

| Order | Program | Retriever |
|---|---|---|
| 1 | GEPA seeds 0–2 | dense |
| 2 | Baseline ×3 | dense |
| 3 | Baseline ×1 (calibration against Table 1, C11) | BM25 |
| 4 | MIPROv2 seeds 0–2 (the control; the part to cut if needed) | dense |

- Each evaluation gets a fresh DSPy cache, so repeated runs are independent samples.
- Results go to `results/retriever_transfer/hover/<program>_<retriever>/`: scores per example, the search log and a summary.
- Expected cost is about 200 SBU.

**Stage 3: analysis, 0 SBU.** `analysis/retriever_transfer.py` produces:
- the table of programs by retriever
- each gain against the Baseline on the same retriever
- paired tests per example
- recall per hop
- query style: length, question vs. keywords, and named entities (spaCy)

**Stage 4: to be decided after stage 2, with about 400 SBU left.** Options:
- the same evaluations on HotpotQA (at most 384 SBU)
- one HoVer GEPA run on dense with a reduced budget (`GEPA_MAX_METRIC_CALLS`), compared with the BM25 run's candidate at the same number of metric calls (`prog_candidates.tgz` and `gepa_state.bin`)
- nothing

## 2. Code

Everything is opt-in. With `GEPA_RETRIEVER` unset, every script behaves as before.

| File | What | Status |
|---|---|---|
| `gepa_artifact/benchmarks/hover/hover_program.py` | `search` reads `GEPA_RETRIEVER` (default `bm25`). The dense search is cached under its own name. An opt-in `GEPA_SEARCH_LOG=<file>` writes one JSON line per call: retriever, tag, query, k, returned titles. The BM25 function itself is unchanged | written; C1 pass |
| `gepa_artifact/benchmarks/hover/retrievers.py` | Loads E5 and the FAISS index once per process, with the same lock pattern as BM25, and returns the same `"Title \| text"` strings in score order. Also holds the search log and the corpus reader | written |
| `pyproject.toml`, `uv.lock` | Extra `retrieval = ["faiss-cpu==1.11.0.post1"]` | written; C2 pass |
| `scripts/retrievers/build_dense_index.py`, `scripts/retrievers/index_job.sh` | Stage 1: model download, encoding, IVF index, checks C4–C7, manifest | written |
| `scripts/retrievers/check_switch.py` | C1 (`--mode bm25`); C3 and part of C8 (`--mode e5`, run at the end of the index job) | written; bm25 mode passes |
| `scripts/retrievers/eval_program.py` | Loads a saved program (or the Baseline) and evaluates the test split on a live server with the chosen retriever. Uses a fresh DSPy cache, writes scores per example and the search log, and refuses existing output folders | to write |
| `scripts/retrievers/cmds_stage2_hover.txt` | The stage 2 commands | to write |
| `scripts/retrievers/replay_queries.py` | Stage 1b | to write |
| `analysis/retriever_transfer.py` | Stage 3 | to write |

## 3. Assumptions and checks

Status is open, pass or fail. When an item is done, fill in Result, Date and Who.
"Desk" means it was checked by reading the code and logs during the feasibility study (2026-11-27).

| ID | Assumption or check | How to verify | Pass if | Status | Result / evidence | Date | Who |
|---|---|---|---|---|---|---|---|
| A1 | Swapping `search()` is enough: the metrics and feedback functions only split `"Title \| text"` | `hover_program.py:93-99` (definition), `:311-312`; `hotpot_program.py:5,14`; `hover_utils.py:18,33` | no other retrieval code | pass (desk) | the only retrieval code; nothing else depends on BM25 | 2026-11-27 | A |
| A2 | The LM cache cannot return a wrong answer when retrieval changes | DSPy cache key = sha256 of the whole request, passages included (`dspy/clients/cache.py:65-96`) | passages are in the key | pass (desk) | the timeout is in the key too (`run_experiments.py:78-87`) | 2026-11-27 | A |
| A3 | A loaded program uses the `search` the module has at load time | `pickletools` on `program.pkl`: `search` is pickled by reference | reference, not a copy | pass (desk) | runtime confirmation in C8 | 2026-11-27 | A |
| A4 | Retrieval time is negligible next to LLM time | BM25 timed on the login node; latency in the check reports | under 1 % | pass (desk) | 41–56 ms per query against about 30 s per LLM call, 4 calls per rollout | 2026-11-27 | A |
| A5 | The dense index fits in RAM | IVF-Flat 16.1 GB per process; Table 1 GEPA jobs peaked at 28–30 GB of 180 GB (sacct) | MaxRSS of the stage 2 job under 180 GB | open | | | |
| A6 | faiss-cpu installs without changing any pinned package | uv dry-run of 2026-11-27; runtime check in C2 | no pin changes | pass (desk) | `faiss-cpu==1.11.0.post1` only; faiss-gpu conflicts with numpy 2.3.1 | 2026-11-27 | A |
| A7 | The BM25 cells can come from Table 1 | same test split, H100, vLLM 0.9.1, scores per example in `metric_logs/test.jsonl.gz` | no BM25 rerun needed | pass (desk) | the calibration eval in C11 checks the effect of server load | 2026-11-27 | A |
| A8 | A test evaluation costs about 32–45 SBU on an H100 | sacct of the stage 2 job divided by its number of evaluations | as assumed | open | | | |
| C1 | With `GEPA_RETRIEVER` unset, results are unchanged | `check_switch --mode bm25`: hop 1 (query = claim or question, k = 7) is deterministic, so `search` must return the passages logged by the Table 1 Baselines (seed 0); the memoize name must be unchanged | all test examples identical | pass | HoVer 300/300, HotpotQA 300/300; memoize name `...hover_program.search` unchanged; programs pickle `search` by reference | 2026-12-01 | A |
| C2 | The default install is unchanged | `uv lock` diff; `uv sync --dry-run` | only faiss-cpu added | pass | lock adds only `faiss-cpu 1.11.0.post1` (plus one marker line moved by the newer uv); the install added only faiss-cpu; `uv sync --locked --inexact` without the extra makes no changes. A plain `uv sync` (exact) would remove faiss and the spaCy model `en_core_web_sm`, which was never in the lock | 2026-12-01 | A |
| C3 | The disk caches of the retrievers are kept apart | `check_switch --mode e5`: the dense memoize name differs from BM25's and contains model, revision, index hash and nprobe | as stated | pass on a 300-passage test index; repeat in the stage 1 job | `search[e5\|intfloat/e5-base-v2@f52bf8ec\|<index hash>\|nprobe=8]` against `...hover_program.search`; a saved GEPA program, once loaded, calls the dense search; every call logged; the test index is refused without `GEPA_DENSE_ALLOW_SMOKE=1` | 2026-12-01 | A |
| C4 | The dense index rows line up with the corpus | `manifest.json`: N = 5,233,330, sha256 of the passage list equal to the corpus `init_retriever` builds | equal | open | | | |
| C5 | Approximate search loses little recall | IVF recall@10 against exact GPU search, 1,000 queries, nprobe in {32, 64, 128, 256} | ≥ 0.95 at the chosen nprobe, ≤ 50 ms per query on CPU | open | | | |
| C6 | Dense retrieval is sensible on HoVer | hop-1 recall@7 (query = claim) on the HoVer test set, against BM25's in `analysis/outputs/replay_hop_recall.*` | reported, no threshold; above 0 | open | | | |
| C7 | E5's conventions are followed | `"query: "` and `"passage: "` prefixes, normalized embeddings, inner product (in the code and `manifest.json`) | as stated | open | | | |
| C8 | The loaded programs are the right ones and use the chosen retriever | the loaded instructions equal the final instructions in the logs; with `GEPA_RETRIEVER=e5` the search log shows only e5 | as stated | open | | | |
| C9 | The smoke test inside the stage 2 job works | 5 examples per program; 3 search-log lines per example, all e5 | as stated | open | | | |
| C10 | The stage 2 server lost nothing | `scripts/snellius/check_job.sh <job>`: requests = responses, 0 timeouts or 5xx; every evaluation scored 300/300, or its failures listed | as stated | open | | | |
| C11 | Server load does not distort the calibration | Baseline on BM25 in the stage 2 job, against Table 1's 38.33 / 35.33 / 37.67 | inside 35.33–38.33 ± 2.8 | open | | | |
| C12 | The SBU cap holds | sacct after every job, ledger in §4 | total ≤ 1,000 | open | | | |
| C13 | Read access to B's DSPy caches and Arbor logs (HotpotQA and HoVer, H100) for scur0907 and begyed | `ls` of the paths in §5 from both accounts | readable | open (requested) | | | |

## 4. SBU ledger

| Job | Stage | Partition, limit | Max SBU | Actual SBU | Running total |
|---|---|---|---|---|---|
| – | – | – | – | – | 0 |

## 5. Data and access

| What | Where | Needed for | Status |
|---|---|---|---|
| Saved programs: GEPA, GEPA+Merge and MIPROv2, 3 seeds each; the Baseline comes from the code | `results/table1_h100/seed_*/hoverBench_HoverMultiHop_*/evaluation_results/optimized_program/program.pkl` | stage 2 | available |
| BM25 scores per example and retrieved titles per hop | `results/table1_h100/.../metric_logs/test.jsonl.gz`, `analysis/outputs/replay_hop_recall.*` | stage 3, C6 | available |
| Test splits with gold titles | `analysis/outputs/replay_splits/{hover,hotpot}_test.json` | C6, stage 1b | available |
| Corpus and BM25 index | `gepa_artifact/benchmarks/hover/{wiki.abstracts.2017.jsonl, bm25s_retriever/}` | all | available on scur0907 |
| Dense index | `/scratch-shared/scur0907/retrievers/e5-base-v2/` | stage 2 | built in stage 1 |
| Qwen3-8B and the vLLM 0.9.1 environment | `~/.cache/huggingface/hub/models--qwen--qwen3-8b`, `~/arbor-envs/vllm091` | stage 2 | available on scur0907 |
| Generated queries of B's H100 runs (DSPy caches, Arbor logs) | scur0934: `~/repro_h100/experiment_cache_dirs/seed_*/...`, `~/repro_archive/arbor_logs/<job>/` | stage 1b, query style | requested (C13) |

## 6. Decisions

| Date | Decision |
|---|---|
| 2026-12-01 | Separate branch; at most 1,000 SBU; runs on scur0907; HoVer first. SPLADE, full GEPA runs per retriever and the multi-retriever GEPA are deferred. |
| 2026-12-01 | Dense encoder: **E5-base-v2** (`intfloat/e5-base-v2`, revision `f52bf8ec`, MIT, 768 dimensions), chosen over BGE-base-en-v1.5 for its documented training data. E5 is fine-tuned on "a combination of 3 datasets: NLI, MS-MARCO passage ranking dataset, and NQ" (E5 paper, arXiv 2212.03533, §4.2). Its pre-training pairs come from Reddit, StackExchange, Wikipedia, scientific papers and Common Crawl (§3); none of these is HotpotQA, FEVER or HoVer. BGE's model card, C-Pack paper (arXiv 2309.07597) and repository do not list its English fine-tuning data, so training on HotpotQA or FEVER cannot be ruled out. The model card gives no separate recipe for v2. Caveat from the E5 paper's BEIR tables (nDCG@10; fine-tuned E5-base from Table 2, BM25 from Table 1): HotpotQA 62.2 for E5-base against 60.3 for BM25, but FEVER only 58.2 against BM25's 75.3. Dense retrieval may therefore start lower than BM25 on HoVer, so every gain is measured against the Baseline on the same retriever. |
| 2026-12-01 | The account `begyed` (about 15k SBU) is for the stages after stage 2. The 1,000 SBU cap still applies to the first stages on scur0907. Before any job runs there, `begyed` needs its own setup: environments, Qwen3-8B, corpus, BM25 index, and the dense index (copied or rebuilt). |
