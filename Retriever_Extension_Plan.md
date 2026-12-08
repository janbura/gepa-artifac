# Retriever extension: are GEPA's retrieval gains BM25-specific?

Branch `feat/retriever-transfer` (from `feat/pilot-caps` at `6a97b21`). Jobs run on scur0907, account `gpuuva090`: shared course budget, 233k SBU left on 2026-12-08, **expires 2026-12-18**.
Stages 0–4 are done and used 915.3 SBU (§9). **Budget for everything from 2026-12-08 on: 13,000 SBU ideal, 15,000 hard cap**, counted from the job ledger `~/e5_runs/ledger.txt` (the 915 are not in it).
After every job: fill in the ledger (§9) and the checks (§8), then commit with `docs(retrievers): ...`.

Contents: 0 Question and results so far · 1 Plan to finish · 2 Stage 5 (submit 2026-12-08) · 3 Gate G1 · 4 Stages 6–7 · 5 RRF · 6 Pitfalls and guards · 7 Code · 8 Checks · 9 SBU ledger · 10 Data · 11 Decisions · A Stages 1–4 in detail · B begyed (fallback)

## 0. Question and results so far

HotpotQA and HoVer retrieve with a fixed BM25 `search()` (bm25s, k1 0.9, b 0.4, `wiki.abstracts.2017`, 5,233,330 passages). GEPA rewrites only prompts, so part of its gain may be queries that suit BM25. We swap in a dense retriever, **E5-base-v2** (same corpus, FAISS IVF8192,Flat, nprobe 512, recall@10 0.970), and compare GEPA's gain over the Baseline on each retriever. MIPROv2 is the control.

**Result of stages 1–4 (2026-12-03): GEPA's gains are not BM25-specific on either benchmark.** Table 1's BM25-optimized programs, tested with E5:

| Benchmark | GEPA's gain over the Baseline, BM25 → E5 | Share kept (95 % CI) | Gain on E5 − gain on BM25 (95 % CI, p Holm) | MIPROv2: share kept |
|---|---|---|---|---|
| HoVer | +13.89 → +13.00 | 94 % (67–127 %) | −0.89 (−5.11 to +3.33, 0.77) | 122 % (80–193 %) |
| HotpotQA | +21.67 → +19.11 | 88 % (71–108 %) | −2.56 (−6.67 to +1.67, 0.74) | 91 % (70–116 %) |

- Both gains stay large and significant on E5 (Holm p 0.0005); neither changes measurably. Per seed GEPA keeps 90/96/94 % (HoVer) and 88/78/97 % (HotpotQA).
- The CIs still allow up to about a third of the gain to be BM25-specific, so the safe wording is "most of the gain transfers".
- Open loop (Table 1's queries replayed on E5) HoVer keeps 106 %; HotpotQA keeps 43 % of GEPA's retrieval advantage, but closed loop about 77 % (E5 retrieves much better on HotpotQA, a ceiling effect).
- Details: Appendix A, `Retriever_Extension_Report.md`, `analysis/outputs/retriever_transfer/{hover,hotpot}_report.md`.

**What is still missing** (a reproducibility-track reviewer will ask):
1. GEPA was never *optimized* on E5, so we cannot say whether it would adapt its prompts to E5 (the 2×2: optimized on BM25 or E5 × tested on BM25 or E5).
2. "Not significant" is not "no effect": an equivalence test needs more test examples.
3. GEPA+Merge was never tested on E5.

## 1. Plan to finish

| Stage | What | When | Partition | Expected SBU | Worst case (limits) |
|---|---|---|---|---|---|
| 5 | GEPA + GEPA+Merge optimized on E5, 3 seeds × 2 benchmarks (6 jobs). Each job then tests its two E5-optimized programs on BM25, Table 1's GEPA+Merge program of that seed on E5, and an E5 Baseline | submit 2026-12-08 | `gpu_h100`, HoVer 12 h, HotpotQA 11 h | ~8,800 (range 8.3–11k) | 13,248 |
| 5m | GEPA monitors and job checks | with stage 5 | `rome` | ~20 | 60 |
| 6 | CPU: exact-search check, open-loop RRF, rank metrics (§4) | 2026-12-09 | `genoa` / login | ~10 | 24 |
| G1 | **Gate**: MIPROv2 on E5, or the larger test set (§3) | when stage 5 is done | – | – | – |
| 7X | Larger held-out test set (HoVer +700, HotpotQA +300), optional RRF closed loop and the authors' programs | after G1 | `gpu_h100` | ~2,200 (+920 optional) | 2,976 (+1,300) |
| 7M | or: MIPROv2-Heavy optimized on E5, HoVer, 2 seeds (3 only if stage 5 is cheap) | after G1 | `gpu_h100`, 12 h each | ~3,900 | 4,608 |
| | **Total with 7X** | | | **~12,000** (reserve ~1,000) | |
| | **Total with 7M** | | | **~12,700** (reserve ~300) | |

**Calendar.**

| Date | What |
|---|---|
| Tue 12-08 | Code and 0-SBU checks (done), copy the index to home, commit and push, submit stage 5. Pre-registration (§1.2) committed before any stage 5 result exists |
| Wed 12-09 | Canary check of the first stage 5 job to start (§2.4). Stage 6 on `genoa`. Write the gate code in the worktree `~/gepa-dev` (§4), and `check_stage5.py` before the first job ends |
| Thu 12-10 – Fri 12-11 | Stage 5 jobs end (queue permitting); checks (§2.5); **gate G1**; submit stage 7 |
| Sat 12-12 12:00 | Last submission of a 12 h job (MIPROv2), so it ends by 12-15 even after a 2-day queue |
| Tue 12-15 12:00 | Last submission of any GPU job (≤ 4 h limits) |
| Wed 12-16 – Thu 12-17 | Analysis, report; copy everything needed off scratch (Arbor logs) into home or git |
| Fri 12-18 | Account expires: pending jobs never start, files stay |

**Queue.** H100 waits on this account were 7–8.5 h for 2 h jobs (12-01/02) and about 27 h for 28 h jobs (11-09 to 11-13). Jobs held by a dependency do not age (`PriorityFlags=MAX_TRES`, no `ACCRUE_ALWAYS`), so stage 5 has **no** dependencies: every job carries its own smoke test.

### 1.1 The 2×2 and where each cell comes from (300 test examples)

| Program | tested on BM25 | tested on E5 |
|---|---|---|
| Baseline | Table 1 Baselines job (3) | stage 2 (3, r1–r3) + stage 5 (3, r4–r6) |
| GEPA optimized on BM25 | Table 1, in-job test pass (3) | stage 2 evaluation job (3) |
| GEPA optimized on E5 | stage 5 evaluation after the pair (3) | stage 5 in-job test pass (3) |
| GEPA+Merge optimized on BM25 | Table 1, in-job test pass (3) | stage 5 evaluation after the pair (3) |
| GEPA+Merge optimized on E5 | stage 5 evaluation after the pair (3) | stage 5 in-job test pass (3) |
| MIPROv2 optimized on BM25 | Table 1 (3) | stage 2 (3) |

Each "home" cell (optimized and tested on the same retriever) is the optimization job's own test pass, as in Table 1. Each "away" cell is an evaluation job with 2 evaluations at a time. Cells from different jobs can differ by up to about 2.6 points for reasons of the job (C11), so every job has a calibration Baseline, and stage 7X puts all cells of the larger test set into the same jobs.

### 1.2 Pre-registration (written 2026-12-08, before any stage 5 result)

1. **2×2, primary:** on E5, the E5-optimized GEPA program against the BM25-optimized one (both 3 seeds), per test example (mean over seeds), 95 % percentile-bootstrap CI (10,000 resamples, seed 0), two-sided sign-flip p (seed 1), Holm over the 2×2 tests. Also a seed-level comparison (3 against 3). With 3 seeds per arm the power for a 3-point difference is about 17–35 % at any test size, so this is reported as an estimate, not as a decisive test.
2. **Reverse transfer:** the E5-optimized programs' gain on BM25 against their gain on E5, as in stage 3 (share kept, difference of gains).
3. **Equivalence (only with stage 7X):** margin m = 25 % of the BM25 gain measured on the 300 test examples: **HoVer ±3.47, HotpotQA ±5.42 points**; secondary 20 % (±2.78 / ±4.33). d = (GEPA − Baseline on E5) − (GEPA − Baseline on BM25) per example, GEPA = the BM25-optimized programs (seeds 0–2), Baseline = 3 repeats. Equivalent if the 90 % bootstrap CI of mean d lies inside ±m (TOST, α 0.05 per side, p from two one-sided sign-flip tests). Primary: the 300 test examples pooled with the new ones; secondary: the new ones alone.
4. **Runs with lost requests (F104, single connection errors)** count, marked †, as in Table 1. A run with any worker timeout (F72) is void.
5. **Deviations from Table 1, recorded:** D1, there is no MIPROv2 run on E5, so GEPA and GEPA+Merge start without its cache. Each does its own base val pass, and the two runs of a pair start from different base samples (in Table 1 both read MIPROv2's cached answers, F79). D2, the dense index is approximate (nprobe 512, recall@10 0.970); stage 6 measures the effect of exact search.

## 2. Stage 5: GEPA and GEPA+Merge optimized on E5 (submit 2026-12-08)

Six jobs, one per benchmark and seed: `scripts/retrievers/cmds_stage5_<bench>_s<seed>.txt`, written by `make_cmds_stage5.sh`. Each job:

1. Preflight: corpus, BM25 index, E5 index and the E5 folder's marker exist, or the job stops (`|| exit 1`).
2. **In-job smoke test** (C9 pattern, about 3 min): 5 test examples of the Baseline on E5 with `--strict`. Stops the job before the GEPA runs if the index, the encoder, the server or the retriever switch fails.
3. GEPA and GEPA+Merge in parallel, as in Table 1: same metric-call budget (`known_max_calls`: HoVer 7,051, HotpotQA 6,871), same LM settings and seeds (same splits), **without `--use_cache_from_opt`**. Each process loads the index at its start and stops at once if that fails. Each writes the retriever, memoize name and index sha into `config.json`, and its own search log to `~/e5_runs/search_logs/`.
4. After both runs: 4 test evaluations, 2 at a time with 32 threads (stage 2 design): the two E5-optimized programs on BM25, then Table 1's GEPA+Merge program of the same seed on E5 together with an E5 Baseline (r4–r6). Outputs in `results/retriever_transfer/<bench>/{GEPAe5,GEPAMe5}_s<seed>_bm25`, `GEPAM_s<seed>_e5`, `Baseline_r<4+seed>_e5`.

**Time limits.** Each GEPA run writes its results when it ends, before the evaluations. A limit that cuts into the evaluations costs only those evaluations, which can be rerun in a small job.

| | Table 1 pair | Table 3 pair (other search rule) | Added on E5 | Expected job | Limit | Max SBU |
|---|---|---|---|---|---|---|
| HoVer | 6 h 27 – 7 h 09 | up to 9 h 16 (93 % of 10 h) | base val pass ~20 min, smoke and start ~6 min, evaluations ~45 min | 7 h 40 – 8 h 20 (up to ~10 h 30) | **12 h** | 2,304 |
| HotpotQA | 5 h 23 – 7 h 12 | up to 7 h 58 | same | 6 h 35 – 8 h 20 (up to ~9 h 10) | **11 h** | 2,112 |

### 2.1 Setup on the login node (0 SBU, once)

```sh
cd ~/gepa-artifac
# the index to home: /scratch-shared deletes files after ~14-16 days (nothing older than 11-22 is left), and this one is from 12-01
mkdir -p ~/retrievers/e5-base-v2
cp /scratch-shared/$USER/retrievers/e5-base-v2/{manifest.json,ivf8192_flat_ip.faiss} ~/retrievers/e5-base-v2/
sha256sum ~/retrievers/e5-base-v2/ivf8192_flat_ip.faiss   # must be 5d5d4a5f76739bd2adf017f50693b1f219b7b67a8cdd6e552c5ff5d5120384ae (manifest)
# the E5 experiment folder: its RETRIEVER file makes run_experiments refuse any run there that is not e5
mkdir -p ~/e5_runs && echo e5 > ~/e5_runs/RETRIEVER && touch ~/e5_runs/ledger.txt
cp scripts/snellius/monitor_gepa.sh ~/repro_checks/     # its later passes run from there
# Arbor edits F85, F111, F115 are in this checkout (checked 2026-12-08): both greps print 1
grep -c 'connection_timeout=1800' gepa_artifact/utils/arbor/arbor/server/services/inference_manager.py
grep -c 'timeout_seconds = 1800' gepa_artifact/utils/arbor/arbor/server/services/inference/vllm_serve.py
```

### 2.2 Checks before submitting (0 SBU; done on 2026-12-08 unless marked)

| ID | Check | Catches | Status |
|---|---|---|---|
| T1 | `rehearse_cmds.sh lint scripts/retrievers/cmds_stage5_*.txt`: every run line is e5 in `$HOME/e5_runs` with its own search log, in the background, with the file's seed; no `--use_cache_from_opt`, `GEPA_MAX_METRIC_CALLS` or `--dry_run`; only `$HOME`, `$USER`, `$SLURM_JOB_ID` (jobs start with `--export=NONE` under `set -u`); no target folder exists yet | silent BM25 run, endless cache wait (F88), pilot in the real folder (F18/F21), unbound variables, reruns over old folders | pass (also tested on a broken copy: all 4 planted errors found) |
| T2 | `rehearse_cmds.sh run <file> <smoke index>`: runs the file like `qwen_job.sh`, in a clean environment with a fake `$HOME`, the 300-passage smoke index, a closed LM port, `--dry_run` and `GEPA_MAX_METRIC_CALLS=1` | variables not reaching the processes, the switch, marker, provenance, search-log placement, state and program saving, evaluation lines not finding the programs | pass, `hover_s0` and `hotpot_s0` (the first attempt found a bug in the rehearsal's own check, fixed; the check also caught 7 of 7 planted errors). Seeds 1–2 differ only in the seed and the Table 1 program path, which T1 checks |
| T3 | `run_experiments` refusals: e5 into the default folder; e5 without the marker; BM25 (prefix lost) into the E5 folder | silent BM25 run, mixing retrievers in one folder | pass |
| T4 | Full capped E5 GEPA run on the login node (smoke index, closed port, `GEPA_MAX_METRIC_CALLS=1`): rc 0, `config.json` provenance, eager-load line, state, program, test pass; 602 search-log lines, all e5; 0 `Already borrowed`. Eager load and provenance also checked without a search log, for both benchmarks | lazy-load failures that score 0 and loop (F57) | pass |
| T5 | `sbu_guard.sh`: refuses when sacct fails (the 7-day window); ledger mode counts 361 + 363.7 for jobs 29972186 and 30029961 | a guard that lets everything through | pass |
| T6 | every tracked file committed and pushed before `sbatch` (`submit_stage5.sh` refuses otherwise); the job log must not say "+ uncommitted changes" | unrecorded code (A13) | at submission |
| T7 | `submit_stage5.sh` with stub `sbatch`/`squeue`/`sacct` in a throwaway repo: `DRY=1` submits nothing; 6 jobs, 18 ledger ids, guard total 13,249; a 7th job refused (15,554 > 15,000); a second job for a queued one refused; a dirty tree refused | a guard or submit script that lets too much through | pass |
| T8 | `check_switch --mode bm25` and `--mode e5` on the real index (login node, 2026-12-08): BM25 memoize name unchanged, hop 1 equal to Table 1's logged passages 300/300 on both benchmarks; E5 memoize name `search[e5|intfloat/e5-base-v2@f52bf8ec|5d5d4a5f7673|nprobe=512]`, hop-1 recall@7 0.5656 = the index report, a saved program reloads onto the dense search. Loading took 34 min on the busy login node; in the stage 2 job the whole smoke line took 139 s, far below the 20 min watchdog | the real index (the rehearsal used the smoke index), the BM25 path the reverse-transfer evaluations use | pass |

### 2.3 Submit

```sh
cd ~/gepa-artifac
DRY=1 bash scripts/retrievers/submit_stage5.sh hover:0 hover:1 hover:2 hotpot:0 hotpot:1 hotpot:2   # prints, submits nothing
bash scripts/retrievers/submit_stage5.sh hover:0 hover:1 hover:2 hotpot:0 hotpot:1 hotpot:2
squeue -u $USER --start
```

The script refuses if any tracked file is uncommitted. For each job it lints the file, refuses if a job of the same name (`e5-<bench>-s<seed>`) is already queued or running (so rerunning the command after a partial pass cannot queue a second job on the same folders), calls `sbu_guard.sh` (ledger, cap 15,000, the job's limit × 192), copies the commands file to a read-only `~/e5_runs/cmds/<file>_<time>.txt` (the job reads its file line by line for 8–12 h, so the tracked file can be regenerated safely), and submits three jobs: the `gpu_h100` job, its GEPA monitor (`rome`, starts with the job, one pass every 30 min, cancels the job after 40 iterations in a row without a proposed instruction or ≥ 10 failed proposals, F91), and its check (`rome`, after the job ends, `NO_GATE=1`). All ids go to the ledger. The six gpu jobs together count 13,248 SBU at their limits, under the cap.

### 2.4 While the jobs run

- **Canary, about 45 min after the first job starts** (`squeue -u $USER`): in `logs/e5-<bench>-s<seed>-<job>.out`, `server ready`, `STRICT CHECK PASSED`, no `watchdog`. In each run's `run_log.txt` (`~/e5_runs/experiment_runs/seed_<s>/<run>/`), the line `GEPA_RETRIEVER=e5: search[e5|intfloat/e5-base-v2@f52bf8ec|5d5d4a5f7673|nprobe=512]` and a plausible `Base program full valset score` (Table 1 on BM25: HoVer 35–41, HotpotQA 44–47; E5 may be higher on HotpotQA). Then `grep -c '"retriever": "e5"'` equal to `wc -l` for each search log, and progress with `wc -l metric_logs/{train,val}.jsonl` (budget 7,051 / 6,871 in about 6–9 h). If anything is wrong, `scancel` every queued stage 5 job before it starts.
- Monitors write to `~/repro_checks/mon-<job>.log`. The job's watchdog stops it if Arbor dies or is silent for 20 min (F57).
- A projection past about 80 % of the limit cannot be fixed by raising the limit (users can only lower it). Let the job run: GEPA results are written before the evaluations.

### 2.5 After each job

1. `~/repro_checks/<job>.md` from the check job: requests = responses, 0 worker or forwarder timeouts, 0 HTTP 500/504, the runs' scores, proposals and failed proposals. CHECK from single connection errors (F104) is expected in about half of the runs and does not void them (†).
2. E5-specific checks, C15–C19 in §8 (`check_stage5.py`; its fixes from the 12-08 review are due on 12-09, before the first job ends, see §8): provenance in `config.json`, search logs all e5, `total_num_evals` ≥ the budget (from `gepa_state.bin`), failed test examples, the 4 evaluations' `summary.json` (300 examples, search log retrievers).
3. Ledger (§9), §8, commit `docs(retrievers): stage 5 <bench> seed <s> (job <id>)`.
4. Copy the job's Arbor logs off scratch within a week (`/scratch-shared/$USER/arbor_<job>/storage/logs`, over 1 GB, left there by `qwen_job.sh`), e.g. `tar czf ~/e5_runs/arbor_logs_<job>.tgz -C /scratch-shared/$USER/arbor_<job> storage/logs`.

### 2.6 Failures and reruns

| What | Then |
|---|---|
| Server never ready, node failure (no requeue since 11-27), Slurm cancel at start | resubmit unchanged, once |
| Preflight or smoke test failed | find the cause (job log), fix, lint again, resubmit |
| A GEPA run crashed, or the limit hit before both runs ended | void. Move `~/e5_runs/experiment_runs/seed_s/<run>`, `~/e5_runs/experiment_cache_dirs/seed_s/<run>` and its search log to `~/e5_runs/void/<job>/` (otherwise the rerun replays the old cache and restarts the budget at 0, F80), then resubmit once. After a second failure, stop and decide |
| Limit hit during the evaluations | GEPA results stand; move the partial evaluation folders **and their DSPy caches** (`/scratch-shared/$USER/retriever_transfer/dspy_cache/<bench>/<label>`, `eval_program` refuses a non-empty one) aside and rerun the missing evaluations in one small job |
| Monitor cancelled the job (F91) | void as above; read `~/repro_checks/monitor-<job>.md` before any rerun |
| Any worker timeout in the Arbor log (F72) | void |
| Any rerun | also move the evaluation caches of the voided job aside (row above); regenerate commands files only with `make_cmds_stage5.sh`, then lint; a queued or running job is unaffected (it has its own copy) |

## 3. Gate G1: MIPROv2 on E5, or the larger test set

Decided when all six stage 5 jobs have ended and passed §2.5. Let S5 = stage 5's SBU (ledger, reruns included). An option is allowed if S5 + its expected cost ≤ 13,000 (ideal) and S5 + its worst case ≤ 15,000 (the guard counts limits). The two options do not both fit.

| Option | Pays for | Cost | Allowed if |
|---|---|---|---|
| **7X (recommended)** | the equivalence test of §1.2 (HoVer 1,000 examples: power 0.80 at ±25 %; HotpotQA 600: 0.95 at ±25 %, 0.79 at ±20 %), and the 2×2 with all its cells in the same jobs | ~2,200 (worst 2,976); + RRF closed loop ~340 and the authors' programs ~580 if wanted (worst +1,300) | core: S5 ≤ 10,800; with both options: S5 ≤ 9,900 |
| 7M | the 2×2 for MIPROv2 on HoVer: MIPROv2-Heavy optimized on E5, seeds 0–1, each alone on a server (F82), 12 h limit, then its program on BM25 in the same job | ~3,900 (worst 4,608) | S5 ≤ 9,100, submitted by 12-12 12:00 |
| 7M with 3 seeds | as 7M, 3 seeds | ~5,800 (worst 6,912) | S5 ≤ 7,200 (not expected) |

- **Why 7X:** it answers the main question (is part of GEPA's gain BM25-specific?) with enough power to *show* transfer, not just fail to find a loss. MIPROv2 is the control. With 2 seeds of one benchmark, 7M gives an estimate, not a test.
- **HoVer for 7M:** its score is retrieval itself, so a retriever-specific MIPROv2 program would show there first.
- 7M runs MIPROv2 without `--use_cache_from_opt` (no Baseline run on E5; Baseline's cache gives MIPROv2 almost nothing, F79). The marker folder `~/e5_runs` applies; budgets are MIPROv2's own (66 trials).
- Check for MIPROv2 (F77): `Default program score` against `Returning best identified program`, and `optimizer_logs/evaluated_programs` with 81 entries.

## 4. Stages 6–7: the remaining work

Code for stages 6 and 7 is written in a worktree, so the checkout the queued stage 5 jobs run from stays frozen. Each process in a job imports the code on disk when it starts, and the stage 5 evaluations start hours after the job:

```sh
git -C ~/gepa-artifac worktree add ~/gepa-dev -b feat/retriever-gate
cd ~/gepa-dev && ln -s ~/gepa-artifac/.venv .venv && ln -s ~/gepa-artifac/logs logs
for p in utils/dspy utils/arbor benchmarks/hover/wiki.abstracts.2017.jsonl benchmarks/hover/bm25s_retriever; do ln -s ~/gepa-artifac/gepa_artifact/$p gepa_artifact/$p; done
```

Stage 7 jobs are then submitted from `~/gepa-dev`; `qwen_job.sh` runs the checkout it was submitted from. Merge into `feat/retriever-transfer` when nothing runs.

**Stage 6 (12-09, one `genoa` job, 24 cores, 1 h, ≤ 24 SBU; rank metrics on the login node, 0 SBU)**
- **Exact search (D2):** `GEPA_DENSE_NPROBE=8192 replay_queries --bench <b> --index_dir ~/retrievers/e5-base-v2 --out results/retriever_transfer/replay_exact --retriever_cache $TMPDIR/rc`. nprobe = nlist scans every list, i.e. exact search; its own memoize name (C3). First fix `replay_queries.py` printing the manifest's nprobe instead of the one used, and make `--out` required (the default overwrites stage 1b). Report "all found" per program with exact vs IVF, and the gain difference.
- **Open-loop RRF** (§5): new `rrf_replay.py`. The logged queries (`results/retriever_transfer/replay/<b>_queries.jsonl.gz`), BM25 and E5 ranks at depth 100, fused with k = 60 (fixed in advance; sensitivity k ∈ {20, 60} × depth ∈ {k, 100, 1000}). Set `OPENBLAS_CORETYPE` (batched search, §11 2026-12-01).
- **Rank metrics** in `analysis/retriever_transfer.py`: recall@{1,3,5,k}, MRR@k and nDCG@k per hop for every cell, from the search logs.

**Stage 7X (after G1)**
- `make_extra_split.py` (login node): new test examples from the test partition (pool positions 0–40 %), not in any seed's train/val/test, texts unique in the pool. Shuffle with a fixed seed and take a prefix. Write `analysis/outputs/replay_splits/<b>_extra.json` with the pool's digests; commit it before any evaluation. Free examples: HoVer 2,109, HotpotQA 35,877.
- `eval_program.py`: `--split_file`, `--range A:B` (chunks keep their global example index), `--skip_done`, the alias of the authors' module paths (tested on all 8 of their programs). The analysis then gets `--split test|extra|test+extra`, the equivalence section of §1.2 and the 2×2 rows.
- Jobs: every cell of a chunk in the same job, 2 evaluations at a time, 18 evaluations per example: Baseline ×3, GEPA optimized on BM25 s0–2, GEPA optimized on E5 s0–2, each on BM25 and E5. HoVer 3 jobs of ~233 examples (~500 SBU, limit 3 h 30), HotpotQA 2 jobs of 150 (~320 SBU, limit 2 h 30). Smoke line and preflight as in stage 5.
- Optional: RRF closed loop on HoVer (§5, ~340 SBU, 2 h 15). The authors' seed-0 GEPA, GEPA+Merge and MIPROv2 programs on both retrievers, one job per benchmark with a Baseline on each retriever (~290 SBU each, 2 h 15).
- Before submitting: `rehearse_cmds.sh`-style lint and rehearsal for the new files, `eval_program --limit 2` on the login node for every program × split, the guard.

## 5. Reciprocal Rank Fusion: assessment

- **RRF is not a metric.** It merges ranked lists into one: score(d) = Σ 1/(k + rank(d)), with k = 60 (Cormack, Clarke & Büttcher, SIGIR 2009). It is the default hybrid in Elastic, Azure AI Search and Vespa. In this study it can only enter as a **third retriever, BM25 + E5 fused**. It is not a way to score results. The rank-based *metrics* (reciprocal rank / MRR, recall@k, nDCG) cost nothing and go into stage 6.
- **What it would add.** On HoVer, BM25 and E5 are equally strong (hop-1 recall 0.556 / 0.566), so "BM25-specific" and "retriever strength" were never separated there. A rough fusion of the logged lists (depth = k, not 100) lifts HoVer hop-1 recall to 0.650 and the open-loop Baseline from 37 to 49. GEPA's open-loop gain stays the same (+13.7, 99 %). So RRF tests whether GEPA's gain survives a clearly stronger retriever, and it is neutral ground for the 2×2 (neither program was optimized on it). On HotpotQA it is close to E5 and adds little.
- **What it would not add:** power (one evaluation still has an SE of about 2.8 points), or a dose-response. Results depend on k and depth; Bruch et al. (TOIS 2023) found RRF sensitive to them and below BM25 on HotpotQA nDCG@1000. So k = 60 and depth 100 are fixed now, not tuned on test.
- **Decision:** open-loop RRF in stage 6 (≤ 24 SBU); closed-loop RRF on HoVer only, as an option at G1 (~340 SBU: Baseline ×3, GEPA optimized on BM25 ×3, GEPA optimized on E5 ×3, one job). No optimization on RRF (~7,800 SBU).
- Implementation if run: `GEPA_RETRIEVER=rrf` (needs the E5 index), BM25 ids from the bm25s index directly (not the memoized string search), E5 ids from `DenseIndex.search_ids`. A deterministic tie-break (−score, best single rank, sum of ranks, row id). A memoize name holding every parameter (`search[rrf|k=60|N=100|tie=v1|bm25s:k1=0.9,b=0.4|e5:…|5d5d4a5f7673|nprobe=512]`, C3). `--retriever rrf` in `eval_program` and `check_switch`, unit tests on synthetic lists.

## 6. Pitfalls from the reproduction and how this plan guards against them

| Pitfall (what it cost) | Guard |
|---|---|
| `sbu_guard.sh` let everything through: sacct refuses `-S` older than ~7 days, the guard counted 0 (found 2026-12-08) | fixed: refuses on any sacct error; ledger of job ids (T5) |
| A line without `GEPA_RETRIEVER` runs BM25 silently, under the E5 name | `~/e5_runs/RETRIEVER` marker (run refused), lint (T1), provenance in `config.json`, search-log check (C15–C16) |
| Index or encoder fails lazily → every example 0 → GEPA loops without spending budget (F57) | in-job smoke `|| exit 1`; eager load at run start (T4); watchdog |
| `--use_cache_from_opt` waits forever for a missing source (F88: 104 SBU) | flag not used; lint refuses it |
| Reflection keeps failing, run goes to its limit (F91) | `monitor_gepa.sh` every 30 min |
| Arbor or worker start-up waits too short (F111/F115: 41–357 SBU per job) | all three Arbor edits checked in this checkout |
| Wrong vLLM via a variable in front of `sbatch` (F63) | Arbor env as `qwen_job.sh`'s 2nd argument; job log shows `vllm 0.9.1` |
| Limits too tight (Table 3 at 90–93 %, stage 2 at 94 %) | 12 h / 11 h; GEPA results are written before the evaluations |
| `--dry_run` GEPA loops on perfect minibatches (F88: 171 SBU) | dry runs only in the login-node rehearsal, capped at 1 metric call |
| A rerun replays the old cache and restarts the budget at 0 (F55, F80) | rerun rule §2.6: move run and cache folders aside |
| Smoke or pilot output in the real folders (F18, F21) | rehearsal under a fake `$HOME`; lint checks no target exists |
| A fixed smoke output folder makes a resubmitted job fail its smoke test | smoke folder includes `$SLURM_JOB_ID` |
| `check_job.sh` applies the paper's BM25 gate → CHECK | `NO_GATE=1` |
| CHECK from single connection errors (F104) cancels afterok dependents | nothing depends on a check verdict |
| Dependencies cannot be edited; held jobs do not age | stage 5 has no dependencies |
| Scratch purge after ~14–16 days (F8, now confirmed) | index in home; Arbor logs archived within a week; results in git |
| Code changing under queued jobs (A13) | stage 5 checkout frozen; stage 6–7 code in `~/gepa-dev` |
| Tokenizer race at 64 threads (`Already borrowed`) | warm-up encode under the load lock (T4: 0 errors) |
| Server load changes scores (F94) | one pair per server; evaluations 2 at a time; MIPROv2 alone |
| Job effect between jobs (C11, up to 2.6 points) | a calibration Baseline in every job; cell sources fixed in §1.1 |

## 7. Code

Everything is opt-in. With `GEPA_RETRIEVER` unset and no `RETRIEVER` file in the experiment folder, every script behaves as before.

| File | What | Status |
|---|---|---|
| `gepa_artifact/benchmarks/hover/hover_program.py` | `search` reads `GEPA_RETRIEVER` (default `bm25`); dense search under its own memoize name; opt-in `GEPA_SEARCH_LOG` | C1 pass |
| `gepa_artifact/benchmarks/hover/retrievers.py` | E5 + FAISS, loaded once per process under a lock; search log; corpus reader. **New:** warm-up encode under the lock | T4 pass |
| `scripts/run_experiments.py` | **New (stage 5):** refuses a non-BM25 run into the default folder, a run whose retriever differs from the folder's `RETRIEVER` file (required for non-BM25 runs) or from an existing run's `config.json`. Writes the retriever, memoize name, index folder and sha, nprobe and search log into `config.json` (non-BM25 only). Loads the index and checks the program's search at run start | T3, T4 pass |
| `scripts/snellius/sbu_guard.sh` | **New:** `SBU_LEDGER=<file>` (job ids, any age); refuses on any sacct error | T5 pass |
| `scripts/retrievers/make_cmds_stage5.sh`, `cmds_stage5_*.txt` | stage 5 commands files | T1 pass |
| `scripts/retrievers/rehearse_cmds.sh` | lint (T1) and login-node rehearsal (T2) of stage 5 commands files | written |
| `scripts/retrievers/submit_stage5.sh` | lint, guard, submit job + monitor + check, ledger; `DRY=1` | written |
| `scripts/retrievers/check_stage5.py` | C15–C18 after each stage 5 job | to write 12-09 |
| `scripts/retrievers/{build_dense_index,check_switch,eval_program,check_stage2,replay_queries}.py`, `index_job.sh`, `replay_job.sh`, `cmds_stage2_*.txt` | stages 1–4 | done |
| `analysis/retriever_transfer.py` | stage 3 analysis. To add: 2×2, equivalence, extra split, rank metrics | to extend 12-09/10 |
| `pyproject.toml`, `uv.lock` | extra `retrieval = ["faiss-cpu==1.11.0.post1"]` | C2 pass |

## 8. Checks

Stages 1–4 (details in Appendix A):

| ID | Check | Status |
|---|---|---|
| A1–A4 | Swapping `search()` suffices; LM cache keys contain the passages; programs pickle `search` by reference; retrieval time negligible (41–56 ms against ~30 s per LLM call) | pass (desk) |
| A5 | Index fits in RAM | pass: 43.4 / 43.0 GB MaxRSS of 180 GB with two evaluations |
| A6–A7 | faiss-cpu changes no pin; BM25 cells from Table 1 | pass |
| A8 | ~36 SBU per 300-example evaluation, 2 at a time | pass: 361 / 364 SBU per 10 evaluations |
| C1 | BM25 unchanged with `GEPA_RETRIEVER` unset | pass: 300/300 hop-1 passages on both benchmarks |
| C2 | Default install unchanged (`uv sync --locked --extra retrieval --inexact`) | pass |
| C3 | Retriever caches kept apart (memoize name with model, revision, index sha, nprobe) | pass |
| C4–C7 | Index rows = corpus (sha `d191d0ab…`, index `5d5d4a5f…`); recall@10 0.970 at nprobe 512, 46 ms; hop-1 recall E5 0.566 vs BM25 0.556 on HoVer; E5 conventions | pass |
| C8 | Loaded programs use the chosen retriever | pass |
| C9 | In-job strict smoke test | pass (both benchmarks) |
| C10 | Server lost nothing | pass; HoVer 2 of 3,000 examples lost to straggler copies, HotpotQA 15 of 3,000 answers cut at the token limit |
| C11 | Calibration Baseline within Table 1 ± 2.8 | pass: HoVer 35.33 (−1.8 from the mean), HotpotQA 41.33 (+2.6) |
| C12 | 1,000 SBU cap of stages 1–4 | pass: 915.3 |
| C13 | Access to B's caches | pass for scur0907 |
| C14 | Replays equal Table 1, with straggler examples dropped | pass, 24 of 24 runs |

Stage 5 onward (Date, Result filled in as they pass):

| ID | Check | Pass if | Status |
|---|---|---|---|
| T1–T8 | §2.2 | as stated | T1–T5, T7, T8 pass 2026-12-08; T6 at submission |
| C15 | Provenance: each stage 5 run's `config.json` | `retriever` e5, `dense_index_sha256` 5d5d4a5f…, `dense_nprobe` 512, no `metric_call_cap`; run log has the `GEPA_RETRIEVER=e5:` line and no `Waiting for` | open |
| C16 | Search logs | every line `"retriever": "e5"`; the smoke and E5 evaluations' `search_log.jsonl` too; BM25 evaluations only bm25 | open (rehearsal T2: pass) |
| C17 | Budget spent as in Table 1 | `total_num_evals` ≥ 7,051 (HoVer) / 6,871 (HotpotQA); overshoot reported (Table 1: 2–23 %) | open |
| C18 | Server and evaluations | `check_job`: requests = responses, 0 timeouts, 0 HTTP 500/504; failed test examples listed; each evaluation 300/300 or its failures listed | open |
| C19 | Calibration | E5 Baselines r4–r6 inside stage 2's r1–r3 range ± 2.8 | open |

**Pre-submission review, 2026-12-08** (4 independent reviewers; nothing found that stops a job or corrupts a result). Fixed before submission: a second job for a queued one, a commands file regenerated under a running job, a doc-only change passing the clean-tree check (`submit_stage5.sh`); evaluation caches in the rerun rules (§2.6). **Due 12-09, before the first job ends** (`check_stage5.py`, post-hoc only): C17 from `gepa_state.bin`'s `total_num_evals`, not metric-log lines (they differ by −65…+81 in Table 1); C19 outside the range must fail; missing items print INCOMPLETE, not PASS; read `run_log.txt.gz` through gzip; C15 "Waiting for" from `cache_from_source_run.txt` or the job log (the run log never has it); C18 lists failed examples and too-few-search examples without failing on them. Known, accepted: `monitor_gepa.sh` stops for good after one `squeue` error (the job then runs unmonitored to its limit; check `~/repro_checks/mon-<job>.log` at the canary); its later passes are not in the ledger (rome, billed by elapsed time: a few SBU per job; count them with `sacct -u $USER --name=mon-<job>`).

## 9. SBU ledger

Stages 1–4 (scur0907, cap 1,000): **915.3 SBU**. Jobs 29955516 (encoding, `gpu_a100`, 151), 29965352 and 29970539 (index and C5, `genoa`, 14 + 4), 29972186 (stage 2 HoVer, 361), 30000245, 30029973, 30031828, 30031839 (replays, `genoa`, 12 + 4.5 + 3.6 + 1.4), 30029961 (stage 2 HotpotQA, 363.7). Details in Appendix A.

From 2026-12-08: ids in `~/e5_runs/ledger.txt`. Check the actual total with `SBU_LEDGER=~/e5_runs/ledger.txt SBU_CAP=15000 bash scripts/snellius/sbu_guard.sh 0`.

Submitted 2026-12-08 20:15–20:17 from commit `37c6d8e`; commands copies in `~/e5_runs/cmds/`. Guard total at submission: 13,280 (13,248 GPU + 32 for monitors and checks at their limits).

| Job | Stage | Partition, limit | Max SBU | Actual SBU (elapsed, queue wait, MaxRSS) | Running total |
|---|---|---|---|---|---|
| 30401689 | 5, HoVer s0 (monitor 30401690, check 30401691) | `gpu_h100`, 12 h | 2,304 | | |
| 30401695 | 5, HoVer s1 (monitor 30401696, check 30401697) | `gpu_h100`, 12 h | 2,304 | | |
| 30401702 | 5, HoVer s2 (monitor 30401703, check 30401704) | `gpu_h100`, 12 h | 2,304 | | |
| 30401713 | 5, HotpotQA s0 (monitor 30401714, check 30401715) | `gpu_h100`, 11 h | 2,112 | | |
| 30401719 | 5, HotpotQA s1 (monitor 30401720, check 30401721) | `gpu_h100`, 11 h | 2,112 | | |
| 30401733 | 5, HotpotQA s2 (monitor 30401734, check 30401735) | `gpu_h100`, 11 h | 2,112 | | |

## 10. Data and access

| What | Where |
|---|---|
| Table 1 programs and per-example logs | `results/table1_h100/seed_*/…/{evaluation_results/optimized_program, metric_logs/test.jsonl.gz}` |
| Test splits with gold titles | `analysis/outputs/replay_splits/{hover,hotpot}_test.json`; train/val/test per seed in `analysis/lost_request_splits.json` |
| Corpus and BM25 index | `gepa_artifact/benchmarks/hover/{wiki.abstracts.2017.jsonl, bm25s_retriever/}` (gitignored, in this checkout) |
| Dense index | `~/retrievers/e5-base-v2/` (copy, 2026-12-08); the original `/scratch-shared/scur0907/retrievers/e5-base-v2/` will be purged in the second half of December |
| Smoke index (300 passages, tests only) | build with `build_dense_index --smoke 300 --out_dir <dir>` |
| Qwen3-8B, vLLM 0.9.1 environment | `~/.cache/huggingface/hub/models--qwen--qwen3-8b`, `~/arbor-envs/vllm091` |
| Stage 5 runs and search logs | `~/e5_runs/{experiment_runs,experiment_cache_dirs,search_logs,smoke}` |
| Authors' seed-0 programs | `reference_runs_data/experiment_runs/seed_0/…/evaluation_results/optimized_program` (gitignored, on scur0907) |
| B's DSPy caches (stage 1b) | scur0934 `~/repro_h100/experiment_cache_dirs/…`, readable by full path (C13) |

## 11. Decisions

| Date | Decision |
|---|---|
| 2026-12-01 | Separate branch; at most 1,000 SBU for stages 1–4 on scur0907; HoVer first. |
| 2026-12-01 | Dense encoder E5-base-v2 (`intfloat/e5-base-v2`, revision `f52bf8ec`, MIT, 768 dimensions), chosen over BGE for its documented training data (NLI, MS-MARCO, NQ; no HotpotQA, FEVER or HoVer). Caveat: on BEIR E5-base trails BM25 on FEVER (58.2 vs 75.3), so every gain is measured against the Baseline on the same retriever. |
| 2026-12-01 | Index on `genoa`: the faiss-cpu wheel's OpenBLAS does not recognize Ice Lake (17 GFLOP/s generic kernel); `build_dense_index` sets `OPENBLAS_CORETYPE`. Single-query search is unaffected. |
| 2026-12-01 | nprobe 512 after C5 failed at 256 (0.943 < 0.95): 0.970 at 46 ms. |
| 2026-12-02 | Stage 4 = HotpotQA on scur0907. C14 drops single straggler examples instead of whole runs. |
| 2026-12-08 | Finish the extension on scur0907 (`gpuuva090`): 13,000 SBU ideal, 15,000 hard cap, from a job ledger. Path: optimize GEPA on E5 first, then decide between MIPROv2 on E5 and the larger test set (G1). The begyed setup stays as a fallback (Appendix B). |
| 2026-12-08 | Stage 5 design: GEPA + GEPA+Merge per job as in Table 1, without the MIPROv2 cache (D1); in-job smoke test instead of a separate gate job (held jobs do not age); the reverse-transfer and GEPA+Merge-on-E5 evaluations inside the same job after the pair; limits HoVer 12 h, HotpotQA 11 h. |
| 2026-12-08 | Guards added to `run_experiments` (folder marker, provenance, eager index load) and `sbu_guard.sh` (ledger, fail closed), all opt-in or behaviour-neutral for BM25. |
| 2026-12-08 | The index is copied to home: scratch deletes files after ~14–16 days (no file older than 11-22 is left on `/scratch-shared/scur0907`). |
| 2026-12-08 | RRF enters as a fused retriever (open loop in stage 6, closed loop on HoVer as a G1 option), not as a metric; k = 60 and depth 100 fixed in advance. Rank metrics (MRR, recall@k, nDCG) are added to the analysis. |
| 2026-12-08 | Pre-registration §1.2 (margins HoVer ±3.47, HotpotQA ±5.42 points). |

## Appendix A: stages 1–4 in detail

**Stage 1, dense index (2026-12-01, 169 SBU).** Encoding on `gpu_a100` (job 29955516, 41 min at ~2,100 passages/s, `"passage: Title | text"`, max 256 tokens, fp16, normalized → `emb.f16.npy`, 8.0 GB). IVF-Flat inner-product index (`ivf8192_flat_ip.faiss`, 16.1 GB) and checks on `genoa` (jobs 29965352, 29970539).

**Stage 1b, open-loop replay (`genoa`, jobs 30000245, 30031839 for HoVer; 30029973, 30031828 for HotpotQA).** Each Table 1 run's saved program replayed from B's DSPy cache with BM25 (C14), then every logged query retrieved again with E5.

| HoVer (score = all gold found) | BM25 | E5, same queries | gain BM25 → E5 | recall after hop 3, BM25 / E5 |
|---|---|---|---|---|
| Baseline | 37.11 ± 1.58 | 37.89 ± 0.96 | – | 0.703 / 0.725 |
| MIPROv2 | 45.78 ± 3.21 | 46.89 ± 2.83 | +8.67 → +9.00 (104 %) | 0.747 / 0.777 |
| GEPA | 51.00 ± 2.33 | 52.67 ± 3.93 | +13.89 → +14.78 (106 %) | 0.767 / 0.795 |
| GEPA+Merge | 50.39 ± 1.51 | 49.72 ± 2.86 | +13.28 → +11.84 (89 %) | 0.771 / 0.790 |

| HotpotQA (both gold found after hop 2) | BM25 | E5, same queries | gain BM25 → E5 | exact match (Table 1) |
|---|---|---|---|---|
| Baseline | 55.25 ± 0.95 | 68.53 ± 1.85 | – | 38.78 ± 0.69 |
| MIPROv2 | 59.02 ± 1.36 | 68.93 ± 0.93 | +3.77 → +0.40 (11 %) | 58.33 ± 2.00 |
| GEPA | 67.66 ± 2.32 | 73.83 ± 2.89 | +12.41 → +5.30 (43 %) | 60.44 ± 2.72 |
| GEPA+Merge | 62.64 ± 3.55 | 75.29 ± 0.82 | +7.39 → +6.75 (91 %) | 57.56 ± 2.88 |

E5 retrieves much better than BM25 on HotpotQA (hop-1 recall 0.73 vs 0.63), unlike HoVer. GEPA's queries are about twice as long as the Baseline's on HoVer and lose nothing on E5.

**Stage 2, cross-evaluation (`gpu_h100`; HoVer job 29972186, 1 h 53, 361 SBU, 8 h 33 queue; HotpotQA job 30029961, 1 h 54, 363.7 SBU, 6 h 58 queue).** Strict smoke test, then 10 evaluations 2 at a time: GEPA s0–2, MIPROv2 s0–2 and Baseline ×3 on E5, Baseline ×1 on BM25 (calibration).

| Program (optimized on BM25) | HoVer s0 / s1 / s2, BM25 (Table 1) | HoVer on E5 | HotpotQA BM25 (Table 1) | HotpotQA on E5 |
|---|---|---|---|---|
| Baseline | 38.33 / 35.33 / 37.67 | 37.67 / 40.00 / 38.33 | 39.33 / 38.00 / 39.00 | 46.00 / 43.33 / 43.67 |
| GEPA | 48.67 / 51.00 / 53.33 | 48.00 / 53.67 / 53.33 | 62.33 / 57.33 / 61.67 | 64.67 / 59.33 / 66.33 |
| MIPROv2 | 42.33 / 48.67 / 46.33 | 47.67 / 51.33 / 48.67 | 56.33 / 60.33 / 58.33 | 61.67 / 62.33 / 62.33 |

**Stage 3, analysis (`analysis/retriever_transfer.py --bench hover|hotpot`).** One unit is one test example; a program's score on a retriever is the mean over its 3 evaluations. Percentile bootstrap over examples, paired sign-flip test, Holm over 5 tests.

| Comparison | HoVer mean (95 % CI) | HotpotQA mean (95 % CI) |
|---|---|---|
| GEPA − Baseline on E5 | +13.00 (+9.33 to +16.67) | +19.11 (+14.67 to +23.67) |
| MIPROv2 − Baseline on E5 | +10.56 (+7.22 to +13.89) | +17.78 (+13.22 to +22.44) |
| GEPA − MIPROv2 on E5 | +2.44 (−0.44 to +5.33), p 0.32 | +1.33 (−1.44 to +4.22), p 0.81 |
| GEPA: gain on E5 − gain on BM25 | −0.89 (−5.11 to +3.33), p 0.77 | −2.56 (−6.67 to +1.67), p 0.74 |
| MIPROv2: gain on E5 − gain on BM25 | +1.89 (−2.00 to +5.89), p 0.77 | −1.78 (−6.22 to +2.78), p 0.81 |

Query style: GEPA's queries carry more named entities and look the same whether the program runs on BM25 or E5. Closed loop on HotpotQA, GEPA finds both gold documents 9.5 points more often than the Baseline on E5 (12.3 on BM25, about 77 % kept).

## Appendix B: begyed, only if scur0907 cannot be used

Checked read-only on 2026-12-08. `begyed` is B's shared login (account `gisr110862`), and it had already used about 4,800 SBU since 2026-12-01. Confirm what remains with `accinfo` and `budget-overview` before relying on "15k".

1. **Own folders and job prefix** (`~/retr/`, jobs `rt-…`). Do not touch B's `~/gepa-artifac`, `~/repro_checks`, `~/arbor-envs` or `~/.local/bin/uv`. Then `check_job.sh` needs `CHECK_OUT` and a repo-path option (`:41` looks only in `~/gepa-artifac` and `~/gepa-repro`), and `monitor_gepa.sh` its own script path (`:64`).
2. **Clone and environments:** `setup_gepa_repo.sh` (forks at DSPy `62dc3b63`, Arbor `113fc35`, the current tips), the three Arbor edits (`apply_arbor_timeouts.sh`, `arbor_startup_wait.patch`, `arbor_worker_wait.patch`), `uv sync --locked --extra retrieval --inexact` plus the spaCy model, and the vLLM 0.9.1 environment (`uv venv --no-config --python 3.12.9` + `uv pip sync --no-config envs/arbor-vllm091-requirements.txt`).
3. **Offline caches:** Qwen3-8B as `qwen/qwen3-8b` (revision `b968826`), E5 (`build_dense_index --download_only`), datasets `hover` (`c0e43052`) and `hotpot_qa` fullwiki (`1908d6af`). Verify the splits against `analysis/lost_request_splits.json` for seeds 0–2.
4. **Corpus and BM25 index:** build in a short `genoa` job (peaks at 7.9 GB, too close to the login node's 8 GB), then `check_switch --mode bm25` (C1).
5. **Dense index:** `setfacl` from scur0907 (x on `/scratch-shared/scur0907` and `…/retrievers`, rx on `e5-base-v2`, r on `manifest.json` and `ivf8192_flat_ip.faiss`), or copy from `~/retrievers/e5-base-v2`. Then `cp` without `-p` and `sha256sum` = `5d5d4a5f…`.
6. **Everything in this plan applies unchanged:** marker folder, ledger guard (its default `SBU_SINCE` would also count B's jobs), lint, rehearsal, in-job smoke tests, limits.
7. **Results back:** scur0907 cannot read begyed's home. Push from begyed, or `setfacl` a hand-over folder for scur0907.
8. The authors' programs need the module alias (§4); `reference_runs_data` is gitignored, so copy the `optimized_program` folders.
