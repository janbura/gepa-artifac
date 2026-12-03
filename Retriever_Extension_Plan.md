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
The deferred parts can run later on the account `begyed`, which will have about 15k SBU. Optimizing on E5 goes there; HotpotQA (stage 4) stays on this account (§6, 2026-12-02).

**Results (2026-12-03): GEPA's gains are not BM25-specific on either benchmark.** The BM25-optimized programs of Table 1, tested with E5 in place of BM25 (stage 3):

| Benchmark | GEPA's gain over the Baseline, BM25 → E5 | Share kept (95 % CI) | Gain on E5 − gain on BM25 (95 % CI, p Holm) | MIPROv2 (control): share kept |
|---|---|---|---|---|
| HoVer | +13.89 → +13.00 | 94 % (67–127 %) | −0.89 (−5.11 to +3.33, 0.77) | 122 % (80–193 %) |
| HotpotQA | +21.67 → +19.11 | 88 % (71–108 %) | −2.56 (−6.67 to +1.67, 0.74) | 91 % (70–116 %) |

- Both gains stay large and significant on E5 (Holm p 0.0005), and neither changes measurably with the retriever. MIPROv2's programs behave the same, so nothing here is specific to GEPA. GEPA − MIPROv2 on E5 is not significant on either benchmark, as in Table 1.
- The CIs still allow up to about a third of the gain to be BM25-specific (HoVer down to 67 %, HotpotQA to 71 %), so the safe wording is "most of the gain transfers".
- The same queries replayed on E5 keep the gain on HoVer (stage 1b). On HotpotQA, where E5 retrieves much better than BM25, the replayed queries keep only 43 % of GEPA's retrieval advantage, but the program running on E5 keeps about 77 % of it, and 88 % of its score gain (stage 4).
- All stages on this account are done: 915.3 of the 1,000 SBU used (§4).

## 1. Stages and instructions

**Stage 0: setup, on the login node, 0 SBU**

```sh
cd ~/gepa-artifac && git switch feat/retriever-transfer && git pull --ff-only
bash scripts/snellius/apply_arbor_timeouts.sh                                     # F85, once per checkout
git -C gepa_artifact/utils/arbor apply ../../../scripts/snellius/arbor_startup_wait.patch  # F111 (-C: path relative to the fork)
git -C gepa_artifact/utils/arbor apply ../../../scripts/snellius/arbor_worker_wait.patch   # F115
uv sync --locked --extra retrieval --inexact  # adds faiss-cpu only; --inexact keeps the spaCy model, which is not in uv.lock (C2)
.venv/bin/python -m scripts.retrievers.build_dense_index --download_only    # E5 at a pinned revision, plus an offline load test (jobs run offline)
.venv/bin/python -m scripts.retrievers.check_switch --mode bm25             # C1, about 4 min
mkdir -p /scratch-shared/$USER/retrievers
```

The login node allows 8 GB of memory per user. Anything that loads the dense index (16 GB) therefore runs inside a job.
Code tests without the real index: `build_dense_index --smoke 20000 --out_dir <tmp>` builds a test index over the first 20,000 passages. `check_switch --mode e5 --index_dir <tmp> --report <tmp>/report.json --allow_smoke` then tests the dense search path on it. Retrieval refuses such an index unless `GEPA_DENSE_ALLOW_SMOKE=1` is set.

**Stage 1: dense index. Done on 2026-12-01, 169 SBU: encoding on `gpu_a100` (job 29955516), the index and checks on `genoa` (jobs 29965352 and 29970539). C3–C7 pass, nprobe 512**

```sh
# encoding (done): needs a GPU
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 256 && \
  sbatch -p gpu_a100 --gpus=1 -t 02:00:00 scripts/retrievers/index_job.sh
# index and checks: CPU only, once every chunk is encoded
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 24 && \
  sbatch -p genoa --cpus-per-task=24 -t 01:00:00 scripts/retrievers/index_job.sh
```

- Encodes every passage as `"passage: Title | text"` (max 256 tokens, fp16, normalized embeddings) into `emb.f16.npy` (8.0 GB) in `/scratch-shared/$USER/retrievers/e5-base-v2/`. This took 41 min on an A100 at about 2,100 passages/s.
- Builds a FAISS IVF-Flat inner-product index `ivf8192_flat_ip.faiss` (16.1 GB) and `manifest.json`. This step is CPU-bound because FAISS's bundled BLAS is single-threaded, so it runs on `genoa` (§6). Expected time: about 6 min of k-means and 10 min of adding.
- Then measures checks C4–C7 and writes the results to `results/retriever_transfer/index_report.json`.
- Last, it runs `check_switch --mode e5` (C3 and part of C8) and writes `results/retriever_transfer/check_switch_e5.txt`.
- A resubmitted job continues where the last one stopped. The builder exits without a GPU only if chunks are still unencoded.

**Stage 1b: replay of the logged queries, one job per benchmark on `genoa` (at most 24 SBU each); needs the access of C13. Done for HoVer (jobs 30000245 and 30031839) and HotpotQA (jobs 30029973 and 30031828)**

```sh
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 24 && \
  sbatch -p genoa --cpus-per-task=24 -t 01:00:00 scripts/retrievers/replay_job.sh hover   # or hotpot
```

- **Replay.** For each of the benchmark's 12 Table 1 runs (seeds 0–2 × Baseline, MIPROv2-Heavy, GEPA, GEPA-MERGE), `eval_program --retriever bm25 --replay_cache <B's .dspy_cache>` evaluates the saved program again, without a server. BM25 is deterministic (C1), so each LM request equals the logged one and the copied cache answers it. The search log then holds the later queries the program generated on each test example (HoVer hops 2–3, HotpotQA hop 2). A request missing from the cache fails on a closed port and counts as a failed example. Outputs: `results/retriever_transfer/replay/<bench>/<opt>_s<seed>/`.
- **C14.** Each replay must equal its Table 1 test evaluation: per example the same titles and score (HotpotQA: and answer). An example that DSPy may have run twice in Table 1 is dropped from that run (C14, §6).
- **E5.** `replay_queries --bench <bench>` retrieves every logged query with E5 (k as in the program: HoVer 7, 7, 10; HotpotQA 7, 7), and computes recall after each hop and "all gold found" for both retrievers. For HoVer that is the score; HotpotQA's score is the answer's exact match, which needs the LM, so only Table 1's is shown. It also reports each optimizer's gain over the Baseline on BM25 and on E5, and the query lengths. Outputs: `results/retriever_transfer/replay/<bench>_replay_recall.{md,csv}` and `<bench>_queries.jsonl.gz` (the queries and titles per example, for stage 3).
- **Open-loop.** The queries were written after BM25 results, so the E5 numbers show the retriever's effect alone. Stage 2 adds the program's reaction to other passages. No LLM call. Took 29 min for HoVer, 20 min for HotpotQA.
- A resubmitted job skips the replays that have a `summary.json` and only reruns `replay_queries` (4–9 min).

**Result of stage 1b on HoVer (jobs 30000245 and 30031839, 2026-12-02; `results/retriever_transfer/replay/hover_replay_recall.md`).** The queries each program wrote on the 300 HoVer test claims (with BM25 results), retrieved again with E5. Mean ± SD over seeds:

| Program | score BM25 | score E5 (same queries) | gain on BM25 | gain on E5 | recall after hop 3, BM25 / E5 | words of hop-2 / hop-3 query |
|---|---|---|---|---|---|---|
| Baseline | 37.11 ± 1.58 | 37.89 ± 0.96 | – | – | 0.703 / 0.725 | 23 / 25 |
| MIPROv2 | 45.78 ± 3.21 | 46.89 ± 2.83 | +8.67 | +9.00 (104 %) | 0.747 / 0.777 | 29 / 37 |
| GEPA | 51.00 ± 2.33 | 52.67 ± 3.93 | +13.89 | +14.78 (106 %) | 0.767 / 0.795 | 34 / 50 |
| GEPA+Merge | 50.39 ± 1.51 | 49.72 ± 2.86 | +13.28 | +11.84 (89 %) | 0.771 / 0.790 | 34 / 51 |

GEPA+Merge seed 2 is included since job 30031839, without claim 294 (C14); with seeds 0–1 only (job 30000245) the row read 49.84 / 49.50, +13.01 / +12.17 (94 %).
The same queries find slightly more gold documents with E5 than with BM25 at every hop, for every program. GEPA's queries are about twice as long as the Baseline's, yet they lose nothing on E5. So at the query level, too, GEPA's gain is not BM25-specific. This agrees with stage 2, where the program also reacts to E5's passages.
Speed: E5 retrieved 6,873 distinct queries in 18 min (about 6 per second with 24 threads), although one search takes 46 ms; HotpotQA's 3,417 took 8.5 min. The likely limit is the search-result disk cache, an SQLite file on GPFS that serializes writes. This did not affect any result, but long dense GEPA runs should keep that cache on node-local disk.

**Stage 2: cross-evaluation, one job on `gpu_h100` with a 2 h limit (at most 384 SBU); after stage 1 has passed C4–C7 and C3**

Before the first stage 2 job, apply the three Arbor patches of stage 0 in this checkout (`qwen_job.sh` refuses to start without the timeout edits). Then submit:

```sh
SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 384 && \
  sbatch -p gpu_h100 -t 02:00:00 --job-name=ret-eval-hover scripts/snellius/qwen_job.sh \
    scripts/retrievers/cmds_stage2_hover.txt $HOME/arbor-envs/vllm091
```

One Arbor server runs everything (`scripts/retrievers/cmds_stage2_hover.txt`).
First comes a strict smoke test of 5 examples (C9), which stops the job if any example fails or any search is not e5.
Then 10 full test evaluations run (300 examples, 32 threads each), always **2 at a time**. That is the load of a Table 1 GEPA pair, whose test evaluation ran next to its running partner, and it is the same for every cell.

| Pair | Programs | Retriever |
|---|---|---|
| 1 | GEPA seeds 0 and 1 | dense |
| 2 | GEPA seed 2; Baseline repeat 1 | dense |
| 3 | Baseline repeats 2 and 3 | dense |
| 4 | Baseline repeat 1 (calibration against Table 1, C11); MIPROv2 seed 0 | BM25; dense |
| 5 | MIPROv2 seeds 1 and 2 (the control; the part to cut if needed) | dense |

- `scripts/retrievers/eval_program.py` mirrors the Table 1 test evaluation: same test split (checked against B's split files, so example indices match Table 1), metric, LM settings (read from the Table 1 `config.json`) and threads; failed examples count as wrong.
- Each evaluation gets a fresh DSPy cache on scratch, so repeated evaluations are independent samples.
- Results go to `results/retriever_transfer/hover/<label>/`: `summary.json`, `scores.jsonl` (score and retrieved titles per example) and `search_log.jsonl` (every search, tagged with its test example).
- Expected cost was about 1 h 15 (240 SBU); job 29972186 took 1 h 53 (361 SBU), so a rerun or HotpotQA needs a longer limit or 3 evaluations at a time.
- After the job, run `.venv/bin/python -m scripts.retrievers.check_stage2`. It covers C9–C11 and prints the first result: GEPA's gain over the Baseline on BM25 (Table 1) next to the gain of the same programs on dense. Also run `bash scripts/snellius/check_job.sh <job>` for the server side of C10 (its table of runs stays empty for these evaluations).

**Result of stage 2 (job 29972186, 2026-12-02; `check_stage2`).** HoVer test score (300 claims). Each gain is over the Baseline on the same retriever: on BM25 the Baseline of the same seed in Table 1, on E5 the mean of the 3 E5 Baselines (38.67; on BM25 the mean is 37.11).

| Program (optimized on BM25) | seeds 0 / 1 / 2 on BM25 (Table 1) | seeds 0 / 1 / 2 on E5 | gain on BM25 | gain on E5 |
|---|---|---|---|---|
| Baseline | 38.33 / 35.33 / 37.67 | 37.67 / 40.00 / 38.33 (3 repeats) | – | – |
| GEPA | 48.67 / 51.00 / 53.33 | 48.00 / 53.67 / 53.33 | +13.89 | +13.00 (94 % kept) |
| MIPROv2 | 42.33 / 48.67 / 46.33 | 47.67 / 51.33 / 48.67 | +8.67 | +10.56 (122 %) |

GEPA's programs keep almost all of their gain when BM25 is swapped for E5, and MIPROv2's even grow a little. One test evaluation has a standard error of about 2.8 points, so a 0.9-point difference between the gains is far inside the noise. The paired tests per claim are in stage 3. On HoVer, GEPA's gain is not BM25-specific, and stage 1b confirms this at the query level.

**Stage 3: analysis, 0 SBU, on the login node (under 1 min). Done for HoVer on 2026-12-02 and HotpotQA on 2026-12-03**

```sh
.venv/bin/python -I analysis/retriever_transfer.py --bench hover   # or hotpot
```

- Inputs: Table 1's test logs (BM25), the stage 2 evaluations (E5) and the stage 1b queries.
- Method, with the conventions of `analysis/table1_paired.py`:
  - One unit is one test example. A program's score on a retriever is the mean over its 3 evaluations: Table 1's seeds 0–2 on BM25 and the stage 2 evaluations of the same programs on E5. For the Baseline, the 3 Table 1 seeds and the 3 E5 repeats. A failed example scores 0. The calibration evaluation (C11) is reported, not pooled.
  - 95 % CIs from a percentile bootstrap over examples (10,000 resamples, numpy seed 0); p from a two-sided paired sign-flip test (10,000 sign vectors, seed 1); Holm over the 5 tests.
  - The transfer question is tested directly: gain on E5 − gain on BM25, per example.
  - The share of the BM25 gain kept on E5, with a bootstrap CI.
- Also: recall after each hop (BM25, E5 with the same queries, E5 closed loop) and query style with spaCy `en_core_web_sm` (words, question form, words copied from the input, named entities), plus the gold documents each generated query finds on its own with each retriever, by program and by query length.
- Outputs: `analysis/outputs/retriever_transfer/<bench>_report.md`, `<bench>_per_example.csv`, `<bench>_query_style.csv`.

**Result of stage 3 on HoVer (`analysis/outputs/retriever_transfer/hover_report.md`).** Points on the 300 test claims:

| Comparison | Mean | 95 % CI | p (Holm) |
|---|---|---|---|
| GEPA − Baseline on E5 | +13.00 | +9.33 to +16.67 | 0.0005 |
| MIPROv2 − Baseline on E5 | +10.56 | +7.22 to +13.89 | 0.0005 |
| GEPA − MIPROv2 on E5 | +2.44 | −0.44 to +5.33 | 0.32 |
| GEPA: gain on E5 − gain on BM25 | −0.89 | −5.11 to +3.33 | 0.77 |
| MIPROv2: gain on E5 − gain on BM25 | +1.89 | −2.00 to +5.89 | 0.77 |

- Share of the BM25 gain kept on E5: GEPA 94 % (67 % to 127 %), MIPROv2 122 % (80 % to 193 %).
- Both optimizers keep a large, significant gain on E5, and neither gain changes measurably with the retriever. The CI on GEPA's change still allows a loss of up to about 5 points of its 13.9.
- Query style: GEPA's queries are longer and carry more named entities (hop 3: 50 words and 6.0 entities against the Baseline's 25 and 2.9), and they look the same whether the program runs on BM25 or E5. Per query, E5 finds more gold documents than BM25 for short queries (+0.13 per query up to 25 words) and about as many for long ones (−0.03 above 35 words; GEPA's hop 3: 1.81 BM25, 1.79 E5). That is a small edge for BM25 on GEPA's longest queries, not a loss of the gain.

**Stage 4: HotpotQA on this account (decided 2026-12-02, §6). Done on 2026-12-03**

Stages 1b, 2 and 3 for HotpotQA, in the same design as HoVer. A small overrun of the 1,000 SBU is acceptable here; optimizing on E5 goes to `begyed`.
The other option, one HoVer GEPA run on dense with a reduced budget (`GEPA_MAX_METRIC_CALLS`, compared with the BM25 run's candidate at the same number of metric calls), also moves to `begyed`.

1. **Stage 1b on HotpotQA: done** (`replay_job.sh hotpot`, jobs 30029973 and 30031828; result below).
2. **Stage 2 on HotpotQA: done** (job 30029961, 1 h 54 after 7 h in the queue, 364 SBU). 10 evaluations as in the HoVer table of stage 2; the calibration Baseline on BM25 is compared with Table 1's 39.33 / 38.00 / 39.00. HoVer's job took 1 h 53, so this one had a 2 h 15 limit (at most 432 SBU):

   ```sh
   SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 432 && \
     sbatch -p gpu_h100 -t 02:15:00 --job-name=ret-eval-hotpot scripts/snellius/qwen_job.sh \
       scripts/retrievers/cmds_stage2_hotpot.txt $HOME/arbor-envs/vllm091
   ```

3. **Checks and stage 3: done.** `.venv/bin/python -m scripts.retrievers.check_stage2 --bench hotpot` (C9–C11 pass), `bash scripts/snellius/check_job.sh 30029961` (C10 pass), then stage 3 with `--bench hotpot`.

**Result of stage 1b on HotpotQA (jobs 30029973 and 30031828, 2026-12-02; `results/retriever_transfer/replay/hotpot_replay_recall.md`).** The queries each program wrote on the 300 HotpotQA test questions (with BM25 results), retrieved again with E5. "All found" = both gold documents retrieved after hop 2. Mean ± SD over seeds; 12 dropped examples (C14):

| Program | all found, BM25 | all found, E5 (same queries) | gain on BM25 | gain on E5 | exact match (Table 1) | recall after hop 1, BM25 / E5 | recall after hop 2, BM25 / E5 | words of hop-2 query |
|---|---|---|---|---|---|---|---|---|
| Baseline | 55.25 ± 0.95 | 68.53 ± 1.85 | – | – | 38.78 ± 0.69 | 0.626 / 0.730 | 0.733 / 0.832 | 17 |
| MIPROv2 | 59.02 ± 1.36 | 68.93 ± 0.93 | +3.77 | +0.40 (11 %) | 58.33 ± 2.00 | 0.625 / 0.729 | 0.753 / 0.836 | 15 |
| GEPA | 67.66 ± 2.32 | 73.83 ± 2.89 | +12.41 | +5.30 (43 %) | 60.44 ± 2.72 | 0.628 / 0.732 | 0.798 / 0.860 | 17 |
| GEPA+Merge | 62.64 ± 3.55 | 75.29 ± 0.82 | +7.39 | +6.75 (91 %) | 57.56 ± 2.88 | 0.626 / 0.731 | 0.771 / 0.869 | 21 |

- **E5 retrieves much better than BM25 on HotpotQA,** unlike HoVer. Hop 1 searches the question itself, the same for every program, and there E5 finds 73 % of the gold documents against BM25's 63 %. This is in line with the E5 paper's BEIR scores, where E5 beats BM25 on HotpotQA but not on FEVER, the source of HoVer's claims (§6).
- **The optimized queries' retrieval advantage shrinks on E5:** GEPA keeps 43 % and MIPROv2 11 %, GEPA+Merge 91 %. The likely reason is a ceiling: with E5 the Baseline already finds both documents for 68.5 % of questions, so a better hop-2 query adds less. With 3 seeds the shares are rough (GEPA+Merge's BM25 SD is 3.6).
- **This need not shrink the score gain.** Most of HotpotQA's exact-match gain comes from the answer step: MIPROv2 gains +19.5 points of exact match with only +3.8 points of retrieval. Stage 2 measures the exact match of the programs running on E5. Outcome: GEPA keeps 88 % of its score gain, and in closed loop about 77 % of its retrieval advantage (stage 3 on HotpotQA, below).

**Result of stage 2 on HotpotQA (job 30029961, 2026-12-03; `check_stage2 --bench hotpot`).** Exact match on the 300 test questions. As for HoVer, each gain is over the Baseline on the same retriever: on BM25 the Baseline of the same seed in Table 1, on E5 the mean of the 3 E5 Baselines (44.33; on BM25 the mean is 38.78).

| Program (optimized on BM25) | seeds 0 / 1 / 2 on BM25 (Table 1) | seeds 0 / 1 / 2 on E5 | gain on BM25 | gain on E5 |
|---|---|---|---|---|
| Baseline | 39.33 / 38.00 / 39.00 | 46.00 / 43.33 / 43.67 (3 repeats) | – | – |
| GEPA | 62.33 / 57.33 / 61.67 | 64.67 / 59.33 / 66.33 | +21.67 | +19.11 (88 % kept) |
| MIPROv2 | 56.33 / 60.33 / 58.33 | 61.67 / 62.33 / 62.33 | +19.56 | +17.78 (91 %) |

Every program scores higher on E5 than in Table 1 (Baseline +5.6, MIPROv2 +3.8, GEPA +3.0 points). Part of that can come from the job rather than the retriever: the calibration Baseline on BM25 scored 41.33 in this job, 2.6 points above Table 1's mean (inside C11's band; HoVer's calibration was 1.8 points below its mean). The gains compare programs within the same job and are not affected. 15 of the 3,000 examples failed, all on answers cut off at the token limit (C10).

**Result of stage 3 on HotpotQA (`analysis/outputs/retriever_transfer/hotpot_report.md`).** Points of exact match on the 300 test questions:

| Comparison | Mean | 95 % CI | p (Holm) |
|---|---|---|---|
| GEPA − Baseline on E5 | +19.11 | +14.67 to +23.67 | 0.0005 |
| MIPROv2 − Baseline on E5 | +17.78 | +13.22 to +22.44 | 0.0005 |
| GEPA − MIPROv2 on E5 | +1.33 | −1.44 to +4.22 | 0.81 |
| GEPA: gain on E5 − gain on BM25 | −2.56 | −6.67 to +1.67 | 0.74 |
| MIPROv2: gain on E5 − gain on BM25 | −1.78 | −6.22 to +2.78 | 0.81 |

- Share of the BM25 gain kept on E5: GEPA 88 % (71 % to 108 %), MIPROv2 91 % (70 % to 116 %).
- As on HoVer, both optimizers keep a large, significant gain on E5, and neither gain changes measurably. The CI on GEPA's change allows a loss of up to about 6.7 points of its 21.7.
- Retrieval, all gold found after hop 2 (BM25 Table 1 / E5 same queries / E5 closed loop): Baseline 55.2 / 68.5 / 67.2 %, MIPROv2 59.0 / 68.9 / 69.9 %, GEPA 67.5 / 73.8 / 76.7 %. Running on E5, GEPA's program finds both gold documents 9.5 points more often than the Baseline, against 12.3 on BM25 (about 77 % kept); with Table 1's queries replayed on E5 (open loop, stage 1b) it was 5.3 points. So the program does better when it writes its hop-2 query after E5's own hop-1 passages, and the open-loop shrinkage of stage 1b overstated the loss.
- Query style: GEPA's hop-2 queries on HotpotQA are short (17 words, like the Baseline's) and only about half are phrased as questions (Baseline 73 %, MIPROv2 93 %); they look the same on BM25 and E5. Per query, E5 adds fewer gold documents to GEPA's queries than to the Baseline's (+0.08 against +0.14), a small effect. Longer queries gain more from E5 here (+0.16 above 19 words, +0.06 up to 12), the opposite of HoVer, where BM25 had a small edge on GEPA's longest queries.

## 2. Code

Everything is opt-in. With `GEPA_RETRIEVER` unset, every script behaves as before.

| File | What | Status |
|---|---|---|
| `gepa_artifact/benchmarks/hover/hover_program.py` | `search` reads `GEPA_RETRIEVER` (default `bm25`). The dense search is cached under its own name. An opt-in `GEPA_SEARCH_LOG=<file>` writes one JSON line per call: retriever, tag, query, k, returned titles. The BM25 function itself is unchanged | written; C1 pass |
| `gepa_artifact/benchmarks/hover/retrievers.py` | Loads E5 and the FAISS index once per process, with the same lock pattern as BM25, and returns the same `"Title \| text"` strings in score order. Also holds the search log and the corpus reader | written |
| `pyproject.toml`, `uv.lock` | Extra `retrieval = ["faiss-cpu==1.11.0.post1"]` | written; C2 pass |
| `scripts/retrievers/build_dense_index.py`, `scripts/retrievers/index_job.sh` | Stage 1: model download, encoding, IVF index, checks C4–C7, manifest. Sets `OPENBLAS_CORETYPE` from the CPU flags and builds the index without a GPU once every chunk is encoded (§6); the job script runs on `gpu_a100` or `genoa` | written; ran in stage 1 |
| `scripts/retrievers/check_switch.py` | C1 (`--mode bm25`); C3 and part of C8 (`--mode e5`, run at the end of the index job) | written; bm25 mode passes |
| `scripts/retrievers/eval_program.py` | Loads a saved program (or the Baseline) and evaluates the test split on a live server with the chosen retriever. Uses a fresh DSPy cache, writes scores per example and the search log, and refuses existing output folders | written; tested without a server (bm25, e5 test index, HoVer and HotpotQA, GEPA and MIPROv2 programs) |
| `scripts/retrievers/cmds_stage2_hover.txt`, `scripts/retrievers/cmds_stage2_hotpot.txt` | The stage 2 commands for HoVer, and for HotpotQA in stage 4 (same design, `--bench hotpot`, calibration against Table 1's 39.33 / 38.00 / 39.00) | written; HoVer ran in job 29972186, HotpotQA in job 30029961 |
| `scripts/retrievers/check_stage2.py` | After stage 2: C9–C11 and the first result; `--bench hover\|hotpot` | written; ran on both benchmarks |
| `scripts/snellius/qwen_job.sh` | The watchdog also stops `eval_program` processes when the server dies or stalls; it used to match only `run_experiments` | changed |
| `scripts/retrievers/eval_program.py --replay_cache`, `scripts/retrievers/replay_queries.py`, `scripts/retrievers/replay_job.sh` | Stage 1b: replay from a copied DSPy cache without a server (`--port` is then optional and the LM points at closed port 9), C14, E5 retrieval of the logged queries. `replay_queries --bench hover\|hotpot`; `replay_job.sh` takes the benchmark as its argument. C14 accepts an example that failed in both Table 1 and the replay, and drops a differing example that was among the last 3 to finish in Table 1 (§6) | written; on the login node, 5 claims each of Baseline, MIPROv2, GEPA and GEPA+Merge seed 0, and all 300 of Baseline seed 0 (38.33, as in Table 1), equal Table 1; `replay_queries` tested with the test index; ran on both benchmarks |
| `analysis/retriever_transfer.py` | Stage 3: scores, paired tests, share kept, recall per hop, query style; `--bench hover\|hotpot` | written; ran on both benchmarks |

## 3. Assumptions and checks

Status is open, pass or fail. When an item is done, fill in Result, Date and Who.
"Desk" means it was checked by reading the code and logs during the feasibility study (2026-11-27).

| ID | Assumption or check | How to verify | Pass if | Status | Result / evidence | Date | Who |
|---|---|---|---|---|---|---|---|
| A1 | Swapping `search()` is enough: the metrics and feedback functions only split `"Title \| text"` | `hover_program.py:93-99` (definition), `:311-312`; `hotpot_program.py:5,14`; `hover_utils.py:18,33` | no other retrieval code | pass (desk) | the only retrieval code; nothing else depends on BM25 | 2026-11-27 | A |
| A2 | The LM cache cannot return a wrong answer when retrieval changes | DSPy cache key = sha256 of the whole request, passages included (`dspy/clients/cache.py:65-96`) | passages are in the key | pass (desk) | the timeout is in the key too (`run_experiments.py:78-87`) | 2026-11-27 | A |
| A3 | A loaded program uses the `search` the module has at load time | `pickletools` on `program.pkl`: `search` is pickled by reference | reference, not a copy | pass (desk) | runtime confirmation in C8 | 2026-11-27 | A |
| A4 | Retrieval time is negligible next to LLM time | BM25 timed on the login node; latency in the check reports | under 1 % | pass (desk) | 41–56 ms per query against about 30 s per LLM call, 4 calls per rollout | 2026-11-27 | A |
| A5 | The dense index fits in RAM | IVF-Flat 16.1 GB per process; Table 1 GEPA jobs peaked at 28–30 GB of 180 GB (sacct) | MaxRSS of the stage 2 job under 180 GB | pass | MaxRSS of job 29972186: 43.4 GB of 180 GB, with two evaluations (each holding the 16.1 GB index) and Arbor running; HotpotQA's job 30029961: 43.0 GB | 2026-12-03 | A |
| A6 | faiss-cpu installs without changing any pinned package | uv dry-run of 2026-11-27; runtime check in C2 | no pin changes | pass (desk) | `faiss-cpu==1.11.0.post1` only; faiss-gpu conflicts with numpy 2.3.1 | 2026-11-27 | A |
| A7 | The BM25 cells can come from Table 1 | same test split, H100, vLLM 0.9.1, scores per example in `metric_logs/test.jsonl.gz` | no BM25 rerun needed | pass (desk) | the calibration eval in C11 checks the effect of server load | 2026-11-27 | A |
| A8 | A test evaluation costs about 32–45 SBU on an H100 | sacct of the stage 2 job divided by its number of evaluations | as assumed | pass | 361 SBU for 10 full evaluations, the smoke test and the 164 s server start: about 36 SBU per evaluation. Evaluations took 16–25 min each, 2 at a time, so the job used 1 h 53 of its 2 h (the estimate was 1 h 15). HotpotQA (job 30029961): 364 SBU for the same set, evaluations 15–22 min, 1 h 54 in all | 2026-12-03 | A |
| C1 | With `GEPA_RETRIEVER` unset, results are unchanged | `check_switch --mode bm25`: hop 1 (query = claim or question, k = 7) is deterministic, so `search` must return the passages logged by the Table 1 Baselines (seed 0); the memoize name must be unchanged | all test examples identical | pass | HoVer 300/300, HotpotQA 300/300; memoize name `...hover_program.search` unchanged; programs pickle `search` by reference | 2026-12-01 | A |
| C2 | The default install is unchanged | `uv lock` diff; `uv sync --dry-run` | only faiss-cpu added | pass | lock adds only `faiss-cpu 1.11.0.post1` (plus one marker line moved by the newer uv); the install added only faiss-cpu; `uv sync --locked --inexact` without the extra makes no changes. A plain `uv sync` (exact) would remove faiss and the spaCy model `en_core_web_sm`, which was never in the lock | 2026-12-01 | A |
| C3 | The disk caches of the retrievers are kept apart | `check_switch --mode e5`: the dense memoize name differs from BM25's and contains model, revision, index hash and nprobe | as stated | pass | 300-passage test index: `search[e5\|intfloat/e5-base-v2@f52bf8ec\|<index hash>\|nprobe=8]` against `...hover_program.search`; the test index is refused without `GEPA_DENSE_ALLOW_SMOKE=1`. Real index: `search[e5\|intfloat/e5-base-v2@f52bf8ec\|5d5d4a5f7673\|nprobe=512]`, `PASS` in `check_switch_e5.txt` (job 29970539; at nprobe 256 also `PASS`, job 29965352, `check_switch_e5_29965352.txt`) | 2026-12-01 | A |
| C4 | The dense index rows line up with the corpus | `manifest.json`: N = 5,233,330, sha256 of the passage list equal to the corpus `init_retriever` builds | equal | pass | 5,233,330 passages = index `ntotal` = rows of `emb.f16.npy`; corpus sha256 `d191d0ab…`, index sha256 `5d5d4a5f…` (job 29965352) | 2026-12-01 | A |
| C5 | Approximate search loses little recall | IVF recall@10 against exact search (fp32), 1,000 queries (300 HoVer test claims, 700 queries generated by GEPA), nprobe from 16 to 1024 (512 and 1024 added after the first run, §6), one thread on `genoa` | ≥ 0.95 at the chosen nprobe, ≤ 50 ms per query on CPU | pass at nprobe 512 (after a fail up to 256) | job 29970539, recall@10 / p50 latency: 16: 0.630 / 2.5 ms, 32: 0.728 / 3.9, 64: 0.811 / 6.9, 128: 0.886 / 12.4, 256: 0.943 / 23.8, **512: 0.970 / 46.0**, 1024: 0.988 / 90.0. nprobe 512 is in the manifest. Job 29965352 (other node) had the same recalls up to 256 at 15–20 % lower latency (`index_report_29965352.json`) | 2026-12-01 | A |
| C6 | Dense retrieval is sensible on HoVer | hop-1 recall@7 (query = claim) on the HoVer test set, against BM25's in `analysis/outputs/replay_hop_recall.*` | reported, no threshold; above 0 | pass | dense (IVF, nprobe 512) **0.566** (0.558 at nprobe 256), exact 0.572; BM25 0.556. All gold documents found in hop 1 for 34 of 300 claims. Dense and BM25 start level on hop 1, despite E5's weak FEVER score (§6) | 2026-12-01 | A |
| C7 | E5's conventions are followed | `"query: "` and `"passage: "` prefixes, normalized embeddings, inner product (in the code and `manifest.json`) | as stated | pass | prefixes and inner product in the manifest; norms of 1,000 rows 0.9998–1.0005 | 2026-12-01 | A |
| C8 | The loaded programs are the right ones and use the chosen retriever | `eval_program` refuses a program whose `retrieve_k` or `retrieve_10` does not call `hover_program.search`; `summary.json` records each predictor's instruction hash and demo count; the search log shows only the chosen retriever | as stated | pass | `check_switch` on the real index: the saved GEPA seed-0 program calls the dense search; 300 search-log lines; hop-1 recall through `search` 0.5656 = the index report (nprobe 512). Stage 2 (job 29972186): every evaluation loaded its program from the Table 1 folder (instruction hash and demo count per predictor in `summary.json`), and each search log holds only the chosen retriever (e5 for the smoke test and the 9 dense evaluations, bm25 for the calibration). The same holds for HotpotQA (job 30029961) | 2026-12-03 | A |
| C9 | The smoke test inside the stage 2 job works | `--limit 5 --strict` on GEPA seed 0 with e5: no failed example, one search call per hop (HoVer 3, HotpotQA 2), only e5 in the log | `STRICT CHECK PASSED` in the job log | pass | HoVer: `STRICT CHECK PASSED`, 5/5 examples, 15 searches, all e5 (job 29972186). HotpotQA: `STRICT CHECK PASSED`, 5/5 examples, 10 searches, all e5 (job 30029961) | 2026-12-03 | A |
| C10 | The stage 2 server lost nothing | `scripts/snellius/check_job.sh <job>`: requests = responses, 0 timeouts or 5xx; every evaluation scored 300/300, or its failures listed | as stated | pass; HoVer 2 claims of 3,000 lost, HotpotQA 15 questions of 3,000 failed (listed) | `check_job.sh 29972186`: 12,022 requests, 12,022 responses, 0 timeouts, 0 HTTP 500/504, 0 connection errors. Lost: GEPA seed 1 claim 275 and MIPROv2 seed 2 claim 55, scored 0 like any failed example in Table 1. Cause: DSPy's evaluator (fork, `parallelizer.py`: timeout 120 s, straggler limit 3) restarts slow examples when at most 3 are left. A copy still running when the evaluation ends fails with `cannot schedule new futures after shutdown`, and for these two claims the failed copy was recorded instead of the slow original. Three more such errors hit duplicates whose original was already recorded (extra search-log lines, no loss). Table 1's evaluations used the same evaluator. HotpotQA, `check_job.sh 30029961`: 12,001 requests, 12,001 responses, 0 timeouts, 0 HTTP 500/504, 0 connection errors. Failed (scored 0): Baseline on BM25 69; Baseline E5 repeat 1: 24, repeat 2: 10 and 109, repeat 3: 10 and 33; GEPA seed 0: 105, seed 1: 16 and 128, seed 2: 85, 121, 124 and 175; MIPROv2 seed 1: 175, seed 2: 138. All 23 errors in the job log are parse failures, and the server log counts 23 responses that stopped at the 16,384-token limit (finish reason `length`): answers cut off while thinking, not lost requests. No `cannot schedule new futures` error this time. Table 1 lost 10 examples the same way across the same 9 programs | 2026-12-03 | A |
| C11 | Server load does not distort the calibration | Baseline on BM25 in the stage 2 job, against Table 1's 38.33 / 35.33 / 37.67 (HotpotQA: 39.33 / 38.00 / 39.00) | inside Table 1's range ± 2.8 | pass | HoVer: Baseline on BM25 35.33, inside 32.53–41.13 (Table 1: 38.33 / 35.33 / 37.67). HotpotQA: 41.33, inside 35.20–42.13 (Table 1: 39.33 / 38.00 / 39.00), near the top of the band; the two calibrations lie on opposite sides of Table 1's mean | 2026-12-03 | A |
| C12 | The SBU cap holds | sacct after every job, ledger in §4 | total ≤ 1,000 (a small overrun allowed for stage 4, §6) | pass so far | 915.3 SBU used after job 30029961, the last planned job on this account; 84.7 left | 2026-12-03 | A |
| C13 | Read access to B's DSPy caches and Arbor logs (HotpotQA and HoVer, H100) for scur0907 and begyed | `ls` of the paths in §5 from both accounts | readable | pass for scur0907 (DSPy caches) | B's ACLs give scur0907 and begyed traverse-only (`--x`) on the parent folders and `r-x` on each run folder. Parents cannot be listed, so paths must be named in full. Readable: the `.dspy_cache` of all 24 HoVer and HotpotQA H100 runs (seeds 0–2 × Baseline, MIPROv2-Heavy, GEPA, GEPA-MERGE; 6–226 MB each). `arbor_logs/` cannot be listed, so it needs the job IDs. begyed is in the same ACLs, not yet tested from that account | 2026-12-01 | A |
| C14 | The stage 1b replays equal the Table 1 test evaluations | `replay_queries`: for each of the 12 runs per benchmark, 300 examples, one search per hop (the first = the claim or question), and per example the same retrieved titles, the same score (HotpotQA: and the same answer) as `metric_logs/test.jsonl.gz`. An example that raised in Table 1 (no metric line) must fail in the replay too. Since 2026-12-02 (§6), an example that differs and was among the last 3 to finish in Table 1 is dropped from that run; a difference anywhere else leaves the run out | all runs equal, apart from dropped examples | pass, 24 of 24 runs | HoVer (job 30031839): 12 runs equal; GEPA+Merge seed 2 without claim 294. Under the first rule (job 30000245) that run was left out: claim 294 failed in the replay on a missing hop-3 LM request, while Table 1 has all its titles. HotpotQA (job 30031828): 12 runs equal, 292–300 examples each. 18 examples failed in both and score 0 (Baseline seed 2: 1; MIPROv2 seeds 0 and 2: 1 each; GEPA seed 0: 1, seed 2: 6; GEPA+Merge seeds 0 and 1: 1 each, seed 2: 6). Dropped, all failed only in the replay: Baseline s1 140, s2 138 and 279; GEPA s0 225 and 238, s2 172; GEPA+Merge s0 68 and 100, s1 38 and 70, s2 290 and 298. Each dropped example finished last or second-to-last (once third-to-last) in its Table 1 evaluation, out of index order (for example 140 after 299). Their errors are parse failures of the cached answer or requests missing from the cache. HoVer's GEPA+Merge seed 2 log shows the double runs directly: 302 lines, claims 290 and 295 twice, claim 294 last | 2026-12-02 | A |

## 4. SBU ledger

| Job | Stage | Partition, limit | Max SBU | Actual SBU | Running total |
|---|---|---|---|---|---|
| 29955516 (`ret-index`) | 1, encoding | `gpu_a100`, 2 h | 256 | 151 (1 h 10 min 46 s; started 19:44 after 2 h 07 in the queue; encoding finished 20:25; cancelled in the IVF step, §6) | 151 |
| 29965352 (`ret-index`) | 1, index and checks | `genoa`, 24 cores, 1 h | 24 | 14 (36 min 03 s: k-means 10.6 min, adding 16.6 min, checks 2 min, `check_switch` 6 min; MaxRSS 37.1 GB) | 165 |
| 29970539 (`ret-index`) | 1, C5 recheck (nprobe 512, 1024) | `genoa`, 24 cores, 30 min | 12 | 4 (9 min 21 s; MaxRSS 27.4 GB) | 169 |
| 29972186 (`ret-eval-hover`) | 2 | `gpu_h100`, 2 h | 384 | 361 (1 h 52 min 49 s, after 8 h 33 in the queue; MaxRSS 43.4 GB) | 530 |
| 30000245 (`ret-replay`) | 1b | `genoa`, 24 cores, 1 h | 24 | 12 (28 min 51 s: 12 replays 12 min, E5 retrieval 18 min; MaxRSS 19.8 GB; state FAILED only because `replay_queries` exits 1 when a run fails C14) | 542 |
| 30029973 (`ret-replay hotpot`) | 4, stage 1b on HotpotQA | `genoa`, 24 cores, 1 h | 24 | 4.5 (11 min 18 s; MaxRSS 14.9 GB; the 12 replays finished, then `replay_queries` crashed on examples without a Table 1 metric line, fixed) | 546.5 |
| 30031828 (`ret-replay hotpot`) | 4, stage 1b on HotpotQA, `replay_queries` only | `genoa`, 24 cores, 30 min | 12 | 3.6 (9 min 02 s: E5 retrieval 8.5 min; MaxRSS 19.6 GB) | 550.1 |
| 30031839 (`ret-replay hover`) | 1b, `replay_queries` again under the new C14 rule | `genoa`, 24 cores, 20 min | 8 | 1.4 (3 min 37 s; MaxRSS 19.4 GB) | 551.6 |
| 30029961 (`ret-eval-hotpot`) | 4, stage 2 on HotpotQA | `gpu_h100`, 2 h 15 | 432 | 363.7 (1 h 53 min 39 s, after 6 h 58 in the queue; MaxRSS 43.0 GB) | 915.3 |

## 5. Data and access

| What | Where | Needed for | Status |
|---|---|---|---|
| Saved programs: GEPA, GEPA+Merge and MIPROv2, 3 seeds each; the Baseline comes from the code | `results/table1_h100/seed_*/{hoverBench_HoverMultiHop,HotpotQABench_HotpotMultiHop}_*/evaluation_results/optimized_program/program.pkl` | stages 1b, 2 and 4 | available |
| BM25 scores per example and retrieved titles per hop | `results/table1_h100/.../metric_logs/test.jsonl.gz`, `analysis/outputs/replay_hop_recall.*` | stage 3, C6 | available |
| Test splits with gold titles | `analysis/outputs/replay_splits/{hover,hotpot}_test.json` | C6, stage 1b | available |
| Corpus and BM25 index | `gepa_artifact/benchmarks/hover/{wiki.abstracts.2017.jsonl, bm25s_retriever/}` | all | available on scur0907 |
| Dense index | `/scratch-shared/scur0907/retrievers/e5-base-v2/` | stage 2 | built in stage 1 |
| Qwen3-8B and the vLLM 0.9.1 environment | `~/.cache/huggingface/hub/models--qwen--qwen3-8b`, `~/arbor-envs/vllm091` | stage 2 | available on scur0907 |
| Generated queries of B's H100 runs (DSPy caches, Arbor logs) | scur0934: `~/repro_h100/experiment_cache_dirs/seed_*/...`, `~/repro_archive/arbor_logs/<job>/` | stage 1b, query style | readable from scur0907 by full path (C13) |

## 6. Decisions

| Date | Decision |
|---|---|
| 2026-12-01 | Separate branch; at most 1,000 SBU; runs on scur0907; HoVer first. SPLADE, full GEPA runs per retriever and the multi-retriever GEPA are deferred. |
| 2026-12-01 | Dense encoder: **E5-base-v2** (`intfloat/e5-base-v2`, revision `f52bf8ec`, MIT, 768 dimensions), chosen over BGE-base-en-v1.5 for its documented training data. E5 is fine-tuned on "a combination of 3 datasets: NLI, MS-MARCO passage ranking dataset, and NQ" (E5 paper, arXiv 2212.03533, §4.2). Its pre-training pairs come from Reddit, StackExchange, Wikipedia, scientific papers and Common Crawl (§3); none of these is HotpotQA, FEVER or HoVer. BGE's model card, C-Pack paper (arXiv 2309.07597) and repository do not list its English fine-tuning data, so training on HotpotQA or FEVER cannot be ruled out. The model card gives no separate recipe for v2. Caveat from the E5 paper's BEIR tables (nDCG@10; fine-tuned E5-base from Table 2, BM25 from Table 1): HotpotQA 62.2 for E5-base against 60.3 for BM25, but FEVER only 58.2 against BM25's 75.3. Dense retrieval may therefore start lower than BM25 on HoVer, so every gain is measured against the Baseline on the same retriever. |
| 2026-12-01 | Stage 1 split: encoding on the GPU, the IVF index and checks on `genoa`. Job 29955516 encoded the corpus in 41 min. Then the IVF step ran on one core at 100% CPU, and `gdb` showed it in OpenBLAS's `sgemm_kernel_PRESCOTT`. The OpenBLAS inside the faiss-cpu wheel does not recognise the Ice Lake CPU of the `gpu_a100` nodes (Xeon 8360Y) and falls back to its generic kernel. That kernel ran at 17 GFLOP/s on that node, which meant about 41 min of k-means and 66 min of adding, past the 2 h limit. Forcing `OPENBLAS_CORETYPE=SkylakeX` gave 111 GFLOP/s. Its BLAS stays single-threaded (8 threads are no faster), and the GPU sits idle in this step. `build_dense_index` now sets the core type from the CPU flags (SkylakeX with AVX-512, else Haswell; a value set by hand wins) and runs without a GPU once every chunk is encoded. The job was cancelled so that the index is built on `genoa`. The search in stage 2 is not affected: FAISS uses BLAS only for batches of 20 queries or more, and the evaluations send one query at a time. |
| 2026-12-01 | C5 failed at nprobe 256: recall@10 0.943 against the 0.95 target, at 19.9 ms. The criterion stays as it was. Instead the nprobe grid gains 512 and 1024, and the checks run again on the existing index (one short `genoa` job). 512 should take about 40 ms per query, still within BM25's 41–56 ms, so retrieval time stays negligible (A4). If 512 also misses 0.95, the fallback is the largest nprobe within 50 ms, recorded as a deviation. All dense cells use the same index and nprobe either way, so the comparisons between them are unaffected. Outcome (job 29970539): 512 passes with 0.970 at 46 ms. |
| 2026-12-01 | The account `begyed` (about 15k SBU) is for the stages after stage 2. The 1,000 SBU cap still applies to the first stages on scur0907. Before any job runs there, `begyed` needs its own setup: environments, Qwen3-8B, corpus, BM25 index, and the dense index (copied or rebuilt). |
| 2026-12-02 | Stage 4 = HotpotQA (stages 1b, 2 and 3) on scur0907, with about 450 SBU left after HoVer. A small overrun of the 1,000 SBU is acceptable for it. Optimizing on E5 (full GEPA runs, and the reduced-budget HoVer GEPA run on dense) goes to `begyed`. HotpotQA's stage 2 gets a 2 h 15 limit, because HoVer's took 1 h 53 of 2 h. |
| 2026-12-02 | C14 changed from "a run that differs is left out" to dropping single examples. The HotpotQA replays differed from Table 1 only on 12 examples, 1–2 in 7 of the 12 runs, all of which failed only in the replay. Every one of them was among the last 3 examples to finish in its Table 1 evaluation. DSPy's ParallelExecutor (fork, `parallelizer.py`: timeout 120 s, straggler limit 3) starts such an example a second time and keeps whichever copy finishes first, while the cache may hold the other copy's answers, so the example cannot be replayed. HoVer's GEPA+Merge seed 2 log shows such double runs directly (claims 290 and 295 logged twice, 302 lines). The strict rule would have left 5 HotpotQA runs and no GEPA+Merge. The new rule drops a differing example from its run only if it was among the last 3 to finish in Table 1; any other difference still leaves the run out. It was applied to HoVer too, which brings back GEPA+Merge seed 2 without claim 294. Within a run, BM25 and E5 are compared on the same examples, so dropping one does not bias the comparison. |
