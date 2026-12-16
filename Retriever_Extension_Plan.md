# Retriever extension: are GEPA's retrieval gains BM25-specific?

**Closed 2026-12-16. This plan is removed in the next commit; `Retriever_Extension_Report.md` is the record.** Stage 5 is analysed with `analysis/retriever_transfer_2x2.py` (outputs `analysis/outputs/retriever_transfer/<bench>_2x2.md`; the pre-registered tests of §1.2 are their section 3). Stage 7M was chosen at G1 (§3) but never coded or submitted, and stages 6 and 7R did not run: the last GPU submission date (12-15) passed and the account expires 12-18. SBU: 915.3 (stages 1–4) + 9,372.3 (stage 5: 9,368.7 GPU, 3.6 CPU) = 10,287.6 of the 15,000 cap. Decided 2026-12-16 (user): all runs count, † runs also shown without seed 0; every gain is taken against its own job's Baseline, the pooled Baselines as a check.

Branch `feat/retriever-transfer` (from `feat/pilot-caps` at `6a97b21`). Jobs run on scur0907, account `gpuuva090`: shared course budget, 233k SBU left on 2026-12-08, **expires 2026-12-18**.
Stages 0–4 are done and used 915.3 SBU (§9). **Budget for everything from 2026-12-08 on: 14,000 SBU ideal (proposed 2026-12-10 for MIPROv2 on E5, was 13,000; to be confirmed, §3), 15,000 hard cap**, counted from the job ledger `~/e5_runs/ledger.txt` (the 915 are not in it). Stage 5 used 9,372.
After every job: fill in the ledger (§9) and the checks (§8), then commit with `docs(retrievers): ...`.

Contents: 0 Question and results so far · 1 Plan to finish · 2 Stage 5 (done 2026-12-10) · 3 Gate G1 and stage 7M (MIPROv2 on E5) · 4 Stages 6–7 · 5 RRF · 6 Pitfalls and guards · 7 Code · 8 Checks · 9 SBU ledger · 10 Data · 11 Decisions · A Stages 1–4 in detail · B begyed (fallback)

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
1. ~~GEPA was never *optimized* on E5~~: done in stage 5 (below). The same 2×2 for MIPROv2 (the control) is stage 7M (§3).
2. "Not significant" is not "no effect": an equivalence test needs more test examples. Stage 7X, which would have paid for it, is dropped for MIPROv2 (G1, 2026-12-10), so the wording stays "most of the gain transfers".
3. ~~GEPA+Merge was never tested on E5~~: done in stage 5.

**Stage 5 (2026-12-10), first look: GEPA optimized on E5 does no better on E5 than GEPA optimized on BM25.** Test score (%), mean ± SD over seeds 0–2, 300 test examples. Descriptive only: the tests of §1.2 are still to run (`analysis/retriever_transfer.py`).

| Program | HoVer on BM25 | HoVer on E5 | HotpotQA on BM25 | HotpotQA on E5 |
|---|---|---|---|---|
| Baseline | 37.11 ± 1.58 | 38.67 ± 1.20 (r1–r3), 40.78 ± 2.27 (r4–r6) | 38.78 ± 0.69 | 44.33 ± 1.45 (r1–r3), 42.11 ± 1.17 (r4–r6) |
| GEPA optimized on BM25 | 51.00 ± 2.33 | 51.67 ± 3.18 | 60.44 ± 2.71 | 63.44 ± 3.66 |
| GEPA optimized on E5 | 48.11 ± 2.14 | 52.22 ± 1.07 | 59.67 ± 1.20 | 60.22 ± 1.02 |
| GEPA+Merge optimized on BM25 | 50.33 ± 1.45 | 52.67 ± 2.33 | 57.56 ± 2.87 | 64.89 ± 1.71 |
| GEPA+Merge optimized on E5 | 49.33 ± 3.51 | 51.56 ± 2.04 | 59.22 ± 2.80 | 62.22 ± 6.35 (s0 †, see below) |
| MIPROv2 optimized on BM25 | 45.78 ± 3.20 | 49.22 ± 1.90 | 58.33 ± 2.00 | 62.11 ± 0.38 |

- On E5, optimized on E5 minus optimized on BM25: HoVer GEPA +0.56, GEPA+Merge −1.11; HotpotQA GEPA −3.22, GEPA+Merge −2.67. No sign that GEPA adapts its prompts to the retriever it is optimized on. On HotpotQA the E5-optimized programs are even a little lower.
- Every run lost requests to client connection errors (§2.7), all 12 marked †. HotpotQA GEPA+Merge s0 lost 19 test examples (they count as wrong), so its 55.67 can be up to 6.33 points too low. Without it, HotpotQA GEPA+Merge optimized on E5 is 65.50 (seeds 1–2): +0.61 against all three BM25-optimized seeds, +1.33 against their seeds 1–2 (the paired check in the report), so the sign of that cell depends on the † run.
- The calibration Baselines moved by about 2 points between jobs (HoVer +2.11, HotpotQA −2.22 from stage 2 to stage 5; HoVer r5 outside the C19 range). Job effects are as large as the differences above, so only the paired per-example analysis of §1.2 can say more; with 3 seeds per arm it gives an estimate, not a decisive test.
- E5-optimized programs tested on BM25 keep their gain: HoVer +11.00, HotpotQA +20.89 over the BM25 Baseline.

## 1. Plan to finish

| Stage | What | When | Partition | Expected SBU | Worst case (limits) |
|---|---|---|---|---|---|
| 5 | GEPA + GEPA+Merge optimized on E5, 3 seeds × 2 benchmarks (6 jobs). Each job then tests its two E5-optimized programs on BM25, Table 1's GEPA+Merge program of that seed on E5, and an E5 Baseline | **done 2026-12-10** (§2.7) | `gpu_h100`, HoVer 12 h, HotpotQA 11 h | ~8,800 (range 8.3–11k); **actual 9,368** | 13,248 |
| 5m | GEPA monitors and job checks | with stage 5 | `rome` | ~20; **actual ~4** | 60 |
| 6 | CPU: exact-search check, open-loop RRF, rank metrics (§4) | 2026-12-11 (was 12-09) | `genoa` / login | ~10 | 24 |
| G1 | **Gate: decided 2026-12-10 for MIPROv2 on E5 (7M)**, ideal budget raised to 14,000 (§3) | done | – | – | – |
| 7M | MIPROv2-Heavy optimized on E5, HoVer, seeds 0–1, each alone on a server, then its program on BM25 and an E5 Baseline in the same job (§3.1) | submit Fri 12-11 (last: Sat 12-12 12:00) | `gpu_h100`, 14 h each | ~4,300 | 5,376 (+ ~6 for checks) |
| 7R | Optional (§2.7, user decides): re-score the 28 test examples lost in 4 stage 5 runs, inside the 7M jobs after their evaluations | with 7M | – | ~30 | in 7M's limit |
| 7X | ~~Larger held-out test set~~: dropped at G1, does not fit next to 7M under the 15,000 cap | – | – | – | – |
| | **Total (stage 5 + 6 + 7M)** | | | **~13,700** (reserve ~300 to the ideal) | **14,778** (cap 15,000) |

**Calendar.**

| Date | What |
|---|---|
| Tue 12-08 | Code and 0-SBU checks (done), copy the index to home, commit and push, submit stage 5. Pre-registration (§1.2) committed before any stage 5 result exists |
| Wed 12-09 | `check_stage5.py` fixed in the worktree `~/gepa-dev` (§8). The canary and stage 6 did not happen: the jobs started on 12-10 at 04:38, earlier than expected |
| Thu 12-10 | Stage 5 jobs ended 12:14–13:44 (§2.7); checks; `check_stage5.py` fixed again (job-log parsing, lost requests); **gate G1: MIPROv2 (7M)**, ideal budget 14,000; 7M pre-registered (§3.2) |
| Fri 12-11 | 7M code and its 0-SBU checks (§3.3–3.6) in `~/gepa-dev`; commit, push, **submit 7M** (target 18:00); stage 6 on `genoa`; §1.2 analysis of stage 5 |
| Sat 12-12 12:00 | Last submission of a 7M job (14 h), so it ends by 12-15 even after a 2-day queue (stage 5 waited 32.5 h) |
| Mon 12-14 12:00 | Last resubmission of a failed 7M job |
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
| MIPROv2 optimized on E5 (HoVer only) | stage 7M evaluation after the run (2) | stage 7M in-job test pass (2) |
| Baseline, calibration | – | stage 7M (2, r7–r8) |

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
2. E5-specific checks, C15–C19 in §8: `cd ~/gepa-dev && .venv/bin/python -m scripts.retrievers.check_stage5 --bench <hover|hotpot>` (PASS, INCOMPLETE or FAILED): provenance in `config.json`, search logs all e5, `total_num_evals` ≥ the budget (from `gepa_state.bin`), failed test examples, the 4 evaluations' `summary.json` (300 examples, search log retrievers).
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

### 2.7 Outcome (2026-12-10)

**All six jobs completed; nothing is voided, nothing is rerun.** Queued 32.4–32.6 h (submitted 12-08 20:15, started 12-10 04:38–04:51), ran 7 h 25 – 9 h 06 (63–76 % of their limits), 9,368 SBU. All 48 command lines (preflight, smoke, 2 runs, 4 evaluations per job) exited 0; smoke passed in all six; no watchdog line; server ready after 188–292 s; MaxRSS 44–46 GB.

| Job | Pair (GEPA / GEPA+Merge) | Evaluations | Elapsed | SBU |
|---|---|---|---|---|
| HoVer s0 30401689 | 8.12 / 6.02 h | 20–28 min | 9 h 06 | 1,748 |
| HoVer s1 30401695 | 6.99 / 6.01 h | 20–24 min | 7 h 56 | 1,523 |
| HoVer s2 30401702 | 7.80 / 5.48 h | 21–24 min | 8 h 43 | 1,673 |
| HotpotQA s0 30401713 | 6.58 / 4.19 h | 18–29 min | 7 h 35 | 1,456 |
| HotpotQA s1 30401719 | 6.41 / 5.74 h | 21–28 min | 7 h 25 | 1,423 |
| HotpotQA s2 30401733 | 7.02 / 6.36 h | 23–30 min | 8 h 03 | 1,545 |

The pairs took HoVer 7.0–8.1 h (Table 1: 6 h 27 – 7 h 09) and HotpotQA 6.4–7.0 h (Table 1: 5 h 23 – 7 h 12), the own base val passes (D1) included: E5 adds about 10 % on HoVer.

**Check results.** `~/repro_checks/<job>.md`: requests = responses in all six (37,179–45,717), 0 worker, forwarder or chunk-call timeouts, 0 HTTP 500/504, 0 failed proposals, 0 requests rejected for length. All six are CHECK (not OK) because of client connection errors (below). `check_stage5.py` (fixed 12-10, §8) with `--dirty_ok` for the six jobs: HotpotQA PASS; HoVer FAILED on C19 only (Baseline r5 43.33 outside 34.87–42.80). Budget counters (C17): HoVer 7,054–7,356 (+0.0 to +4.3 % over 7,051), HotpotQA 6,875–7,175 (+0.1 to +4.4 % over 6,871). Every search-log line of the 12 runs is e5 (14,395–23,349 per run); every BM25 evaluation only bm25.

**T6 ("+ uncommitted changes" in every job log) is docs only.** The checkout's only uncommitted change was `Retriever_Extension_Plan.md` (edited 12-09 12:02, before the jobs started); `git diff` shows nothing else and no code file is newer than `385adb5`. Cause: plan edits in the checkout the queued jobs ran from. For stage 7M the jobs run from `~/gepa-dev`, and plan edits stay in the main checkout.

**Lost requests (F104 type): every run lost some, far more than in Table 1** (10 in 6 of 12 runs, none in a test evaluation). Search / test, counted by `check_stage5.py` from `run_log_stderr.txt`, split at the last write of the train and val metric logs:

| | GEPA s0 | GEPA s1 | GEPA s2 | GEPA+Merge s0 | GEPA+Merge s1 | GEPA+Merge s2 |
|---|---|---|---|---|---|---|
| HoVer | 3 / 2 | 4 / 0 | 1 / 3 | 1 / 0 | 6 / 0 | 3 / 0 |
| HotpotQA | **105** / 0 | 5 / 0 | 7 / 0 | 5 / **19** | 3 / 4 | 4 / 0 |

- 147 search and 28 test requests in all. The error is `openai.APIConnectionError` caused by `Connection reset by peer`; Arbor logged every request it received as answered, so the connection was reset before the server read the request. The cause is still not verified (F104's hypothesis: an HTTP keep-alive race under 2 × 32 parallel requests; why it is about 17 times as frequent with E5 (175 against 10 losses in 12 runs) is open). The losses cluster in time (HotpotQA s0: 08:40–10:20).
- A lost test request leaves one test example unanswered and counted as wrong: the test score can be too low by up to n/300 (HotpotQA GEPA+Merge s0 6.33 points, s1 1.33; HoVer GEPA s0 0.67, s2 1.00).
- A lost search request leaves one minibatch or val example of a candidate unscored (F105 kind). HotpotQA GEPA s0 lost 105, 1.5 % of its budget.
- **Proposed (user decides):** all 12 count, marked † (§1.2 item 4 says *single* errors; 105 is not single, so HotpotQA GEPA s0 and GEPA+Merge s0 are reported with and without, as Table 1's † runs). Optionally re-score the 28 lost test examples inside the 7M jobs (7R, ~30 SBU): `eval_program --replay_cache` with the run's own DSPy cache answers the other examples from the cache and sends only the lost ones to the server. The re-scored value is reported next to the original, as for IFBench (§2.12 of the reproduction plan); the table keeps the original with †.

**C19 failed on HoVer.** Stage 5's E5 Baselines (r4–r6) are HoVer 40.00 / 43.33 / 39.00 (mean 40.78, stage 2: 38.67) and HotpotQA 42.00 / 41.00 / 43.33 (42.11, stage 2: 44.33). The shifts are equal and opposite (+2.11, −2.22), within one evaluation's standard error (2.8). Report the job effect: each away cell against its own job's Baseline as well as against the pooled r1–r6.

**Failed test examples other than lost requests** are mostly format failures by the check job's error counts (scored 0, as in Table 1), seeds 0 / 1 / 2: HotpotQA GEPA 3 / 17 / 6, GEPA+Merge 2 / 3 / 4; HoVer GEPA 0 / 0 / 1, GEPA+Merge 0. With the lost ones, the E5-optimized HotpotQA programs miss 26 (GEPA) and 32 (GEPA+Merge) of 900 test answers, against 7 and 8 for the BM25-optimized programs on E5. The evaluations have 0–10 failed examples per 300.

## 3. Gate G1: MIPROv2 on E5, or the larger test set

**Decided 2026-12-10 (user): 7M, MIPROv2-Heavy optimized on E5, and the budget may rise slightly. Proposed figure, to be confirmed: ideal 14,000 (from 13,000), cap 15,000 unchanged.** S5 = 9,372 (ledger 9,369 + 3 for the monitors' later passes). By the rule below, 7M would have needed S5 ≤ 9,100 for the old ideal. With 14 h limits (§3.1) it costs ~4,300 expected and 5,376 at its limits: 13,700 expected and 14,778 worst with stage 6, under the cap. 7X no longer fits beside it and is dropped, so the equivalence test of §1.2 item 3 is not run, and stage 5's cells stay in different jobs (job effect about ±2 points, §2.7). The table and bullets below are the reasoning of 12-08, kept as written.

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

### 3.1 Stage 7M: MIPROv2-Heavy optimized on E5 (HoVer, seeds 0–1)

**Jobs.** Two `gpu_h100` jobs, `e5m-hover-s0` and `e5m-hover-s1`, one GPU each, **14 h limit** (2,688 SBU each), Arbor environment `~/arbor-envs/vllm091`, submitted from `~/gepa-dev` (frozen while they are queued; plan edits stay in the main checkout, §2.7 T6). No dependencies, as in stage 5. Commands file `scripts/retrievers/cmds_stage7m_hover_s<s>.txt`, written by `make_cmds_stage7m.sh hover <s>`:

1. Preflight, as stage 5 (corpus, BM25 index, E5 index, the marker of `~/e5_runs`).
2. In-job smoke test, as stage 5: 5 test examples of the Baseline on E5 with `--strict`, output folder with `$SLURM_JOB_ID`, `|| exit 1`.
3. **MIPROv2-Heavy on E5, alone on the server (F82), in the foreground**: `--bm_idx 0 --opt_idx 1 --optim_name MIPROv2-Heavy`, Table 1's LM config, `--num_threads 32` and seed (same splits), `GEPA_EXPERIMENT_DIR=$HOME/e5_runs GEPA_RETRIEVER=e5 GEPA_DENSE_INDEX_DIR=$HOME/retrievers/e5-base-v2`, own search log `$HOME/e5_runs/search_logs/seed_<s>/hoverBench_HoverMultiHop_MIPROv2-Heavy.jsonl`, **no `--use_cache_from_opt`** (D1-M, §3.2).
4. Two test evaluations at a time: its program on BM25 (`MIPROv2e5_s<s>_bm25`, the reverse transfer) and an E5 Baseline (`Baseline_r<7+s>_e5`, calibration).
5. Only if 7R is approved (§2.7): the re-scores, one at a time, after step 4. Job s0: HotpotQA GEPA+Merge s0 and s1; job s1: HoVer GEPA s0 and s2. Each is `eval_program --bench <b> --retriever e5 --index_dir … --program <run>/evaluation_results/optimized_program --replay_cache ~/e5_runs/experiment_cache_dirs/seed_<s>/<run>/.dspy_cache --port {portnum} --out results/retriever_transfer/<b>/rescore_<label>_e5`, ~5–10 min (only the lost examples reach the server).

**Time and limit.** Table 1's HoVer MIPROv2 jobs took 9 h 32 – 9 h 56 on H100 (seed 0: bootstrapping and proposals 31 min, default program 23 min, 81 trials until 9 h 38 after the start, then the test pass). E5 added about 10 % to the HoVer pairs (§2.7), so the run should take ~10.5–11 h and the job 11.3–11.9 h with smoke, evaluations and re-scores. A 12 h limit would be 94–99 % (the pitfall of §6), and a MIPROv2 run that hits its limit loses everything, because it writes its result only at the end. At 14 h the job uses 81–85 %, and a limit hit during steps 4–5 costs only those steps. 15 h would break the cap.

**Budget.** 2 × 2,688 = 5,376 at the limits, + ~6 for the two check jobs; expected ~2 × 2,200. Guard total at submission ≈ 9,369 + 5,382 = 14,751 ≤ 15,000. A third seed (+2,688) does not fit.

**While it runs.** Canary about 1.5 h after the start (Table 1 seed 0 reached its first trial after 31 min and its default score after 54 min):
- job log: `server ready`, `STRICT CHECK PASSED`, no `watchdog`;
- `run_log.txt`: `GEPA_RETRIEVER=e5: search[e5|intfloat/e5-base-v2@f52bf8ec|5d5d4a5f7673|nprobe=512]`;
- `run_log_stderr.txt`: `Default program score` plausible. It is the 300-example val set of the seed, the same as stage 5's base val passes on E5: seed 0 37.00 / 38.33, seed 1 44.00 / 45.67; Table 1 on BM25: 36.0 / 40.67;
- the search log all e5; pace from `grep '== Trial' run_log_stderr.txt` (Table 1 seed 0: the other 80 trials took 8 h 44 after the default program, ~6.5 min each).

There is no GEPA monitor: MIPROv2 has no reflection loop, so F91 does not apply. `qwen_job.sh`'s watchdog stops the job if Arbor dies or is silent for 20 min. A failed proposal call aborts MIPROv2 with exit 1 (F77); the job then runs its evaluations, and the BM25 evaluation fails for the missing program.

### 3.2 Pre-registration of 7M (written 2026-12-10, before any 7M job is submitted)

1. **Primary, MIPROv2's 2×2 on HoVer:** on E5, MIPROv2 optimized on E5 (7M, seeds 0–1) against MIPROv2 optimized on BM25 (Table 1's seeds 0–1, tested on E5 in stage 2), per test example (mean over the 2 seeds), 95 % percentile-bootstrap CI (10,000 resamples, seed 0), two-sided sign-flip p (seed 1). Secondary: against all 3 BM25-optimized seeds. With 2 seeds this is an estimate, not a test (as §1.2 item 1).
2. **Reverse transfer:** the E5-optimized programs' gain on BM25 (against Table 1's BM25 Baseline) against their gain on E5 (against the E5 Baselines r1–r8), share kept, as in stage 3.
3. **MIPROv2 against GEPA (secondary, descriptive):** (MIPROv2 optimized on E5 − optimized on BM25, on E5) minus the same for GEPA, seeds 0–1. MIPROv2 also picks few-shot demos, which carry retrieved passages, so it may be more retriever-specific than GEPA, which changes only instructions.
4. **F77:** if the returned program is the default (no full evaluation beat it), the run still counts and is reported as such.
5. **Lost requests:** as §1.2 item 4 (counted, marked †, test losses bound the score). Any worker timeout (F72) voids the run.
6. **Deviations from Table 1, recorded:** D1-M, no `--use_cache_from_opt`. Table 1's MIPROv2 copied the Baseline's cache, which holds only test prompts and gives MIPROv2 almost nothing (F79), so the runs are comparable. D2 as in §1.2.

### 3.3 Checks before submitting 7M (0 SBU, login node)

| ID | Check | Catches |
|---|---|---|
| T1m | lint of `cmds_stage7m_*.txt`: exactly one run line, MIPROv2-Heavy at opt index 1, in the foreground, e5 in `$HOME/e5_runs` with its own search log and the file's seed; no `--use_cache_from_opt`, `GEPA_MAX_METRIC_CALLS` or `--dry_run`; each evaluation reads a program that exists or that the run line makes; no target folder exists; only `$HOME`, `$USER`, `$SLURM_JOB_ID` | silent BM25 run, endless cache wait, wrong optimizer index, reruns over old folders |
| T2m | rehearsal under a fake `$HOME` (smoke index, closed port, `--dry_run`): the run line loads the index eagerly, writes the provenance into `config.json` and an all-e5 search log (hop 1 searches before any LM call), then aborts at the first instruction proposal with exit 1 (F77, expected with a closed port); the Baseline evaluation runs; the BM25 evaluation fails for the missing program (expected). The rehearsal accepts exactly these failures | variables not reaching the process, marker, provenance, search-log placement |
| T3 | `run_experiments` refusals (done 12-08 for any optimizer) | – |
| T5 | guard with the ledger: 2 jobs at 2,688 + checks ≤ 15,000 | budget |
| T6 | `~/gepa-dev` clean and pushed at submission; the job logs must not say "+ uncommitted changes" | unrecorded code |
| T7 | `submit_stage7m.sh` with `DRY=1`, and with stub `sbatch`/`squeue`/`sacct` as T7: 2 jobs, a third refused by the guard, a second job for a queued one refused | a submit script that lets too much through |
| T9 | (only with 7R) each re-score line without a server on the login node (`--replay_cache`, no `--port`): every example except the lost ones must come from the cache with the run's own per-example score (`metric_logs/test.jsonl`); the lost ones fail. Proves that the cache keys of `eval_program` match the in-run test pass on E5 (as C14 did for BM25) | a re-score that re-answers everything instead of only the lost examples |

### 3.4 After each 7M job

1. `~/repro_checks/<job>.md` (`check_job.sh`, `NO_GATE=1`): requests = responses, 0 timeouts, 0 HTTP 500/504.
2. `check_stage5.py --stage 7m` (to write, §3.6): C15–C16 for the run; C20: `Default program score` and `Returning best identified program with score`, best > default or reported as F77; C21: 81 trials, the full evaluations, `optimizer_logs/evaluated_programs`; the run's test score and failed test examples; lost requests (search / test); the two evaluations (C16, C18); C22: r7–r8 inside r1–r6's range ± 2.8; with 7R, C23: every re-score's replayed examples equal to the run's (T9 again, on the job's output).
3. Ledger (§9), §8, commit `docs(retrievers): stage 7M hover seed <s> (job <id>)`; Arbor logs off scratch within a week.

### 3.5 Failures and reruns of 7M

| What | Then |
|---|---|
| Server never ready, node failure, Slurm cancel at start, smoke test failed | find the cause, resubmit once, by Mon 12-14 12:00 |
| MIPROv2 crashed (F77) or hit the limit | resubmit once by Mon 12-14 12:00. `run_experiments` moves the incomplete run folder aside itself; **keep the DSPy cache**: MIPROv2's work is a fixed number of trials, not a budget counter, so the replay only makes the rerun faster (unlike GEPA, F80). The search log is appended: move it aside with the run folder |
| Worker timeout (F72) | void; rerun as above, with the cache moved aside too |
| Limit hit during the evaluations or re-scores | the MIPROv2 result stands; rerun the missing evaluations in a small job (≤ 1 h) if the budget allows |

### 3.6 Code for 7M (in `~/gepa-dev`, branch `feat/retriever-gate`)

| File | What |
|---|---|
| `scripts/retrievers/make_cmds_stage7m.sh`, `cmds_stage7m_hover_s{0,1}.txt` | the commands of §3.1; 7R lines behind a flag (`RESCORE=1`) |
| `scripts/retrievers/rehearse_cmds.sh` | 7M mode for lint (T1m) and run (T2m), chosen by the file name |
| `scripts/retrievers/submit_stage7m.sh` | as `submit_stage5.sh`: lint, guard, 14 h, job + check (no GEPA monitor), ledger, `DRY=1` |
| `scripts/retrievers/check_stage5.py` | `--stage 7m`: MIPROv2 run checks (C20, C21), r7–r8 calibration, re-score fidelity |
| `analysis/retriever_transfer.py` | the 2×2 of §1.2 (GEPA, GEPA+Merge) and §3.2 (MIPROv2), with the † runs with and without |

## 4. Stages 6–7: the remaining work

Code for stages 6 and 7 is written in a worktree, so the checkout the queued stage 5 jobs run from stays frozen. Each process in a job imports the code on disk when it starts, and the stage 5 evaluations start hours after the job:

```sh
git -C ~/gepa-artifac worktree add ~/gepa-dev -b feat/retriever-gate
cd ~/gepa-dev && ln -s ~/gepa-artifac/.venv .venv && ln -s ~/gepa-artifac/logs logs
for p in utils/dspy utils/arbor benchmarks/hover/wiki.abstracts.2017.jsonl benchmarks/hover/bm25s_retriever; do ln -s ~/gepa-artifac/gepa_artifact/$p gepa_artifact/$p; done
```

Stage 7 jobs are then submitted from `~/gepa-dev`; `qwen_job.sh` runs the checkout it was submitted from. Merge into `feat/retriever-transfer` when nothing runs. Created 2026-12-09 from `385adb5`; `.git/info/exclude` lists the symlinked `gepa_artifact/utils/{dspy,arbor}` and `logs` (the `.gitignore` patterns match only directories). **Plan and ledger edits stay on `feat/retriever-transfer` (main checkout, docs only), code on `feat/retriever-gate`**, so the merge has no conflicts.

**Stage 6 (12-09, one `genoa` job, 24 cores, 1 h, ≤ 24 SBU; rank metrics on the login node, 0 SBU)**
- **Exact search (D2):** `GEPA_DENSE_NPROBE=8192 replay_queries --bench <b> --index_dir ~/retrievers/e5-base-v2 --out results/retriever_transfer/replay_exact --retriever_cache $TMPDIR/rc`. nprobe = nlist scans every list, i.e. exact search; its own memoize name (C3). First fix `replay_queries.py` printing the manifest's nprobe instead of the one used, and make `--out` required (the default overwrites stage 1b). Report "all found" per program with exact vs IVF, and the gain difference.
- **Open-loop RRF** (§5): new `rrf_replay.py`. The logged queries (`results/retriever_transfer/replay/<b>_queries.jsonl.gz`), BM25 and E5 ranks at depth 100, fused with k = 60 (fixed in advance; sensitivity k ∈ {20, 60} × depth ∈ {k, 100, 1000}). Set `OPENBLAS_CORETYPE` (batched search, §11 2026-12-01).
- **Rank metrics** in `analysis/retriever_transfer.py`: recall@{1,3,5,k}, MRR@k and nDCG@k per hop for every cell, from the search logs.

**Stage 7X: dropped at G1 (2026-12-10) for MIPROv2 (§3); kept for the record**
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
| A check that parses job logs by line start: `qwen_job.sh` cuts commands to 120 characters in its exit lines, and a line printed after a tqdm bar is glued to it. `check_stage5.py` reported "0/2 runs ended" for six complete jobs (found 2026-12-10) | exit lines matched anywhere in a line, against the job's own commands file (§8) |
| Plan edits in the checkout queued jobs run from: every stage 5 job log says "+ uncommitted changes", and T6 cannot tell docs from code (2026-12-10) | 7M runs from `~/gepa-dev`; plan edits only in the main checkout; `--dirty_ok` only after a check by hand, recorded here |
| Client connection resets lose requests in every E5 run (§2.7: 175 in 12 runs, 28 in test evaluations) | counted per run (search / test) by `check_stage5.py`; † rule; re-score with the run's own cache (7R) |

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
| `scripts/retrievers/check_stage5.py` | C15–C19 after each stage 5 job; 12-10: job-log parsing against the commands file, lost requests, `--dirty_ok` | written 12-09, fixed 12-10 (`feat/retriever-gate`) |
| `scripts/retrievers/{make_cmds_stage7m.sh, submit_stage7m.sh}`, `cmds_stage7m_hover_s{0,1}.txt`, 7M modes of `rehearse_cmds.sh` and `check_stage5.py` | stage 7M (§3.6) | to write 12-11 |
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
| T1–T8 | §2.2 | as stated | T1–T5, T7, T8 pass 2026-12-08; T6 clean at submission, but the job logs say "+ uncommitted changes": docs only, checked by hand 2026-12-10 (§2.7) |
| C15 | Provenance: each stage 5 run's `config.json` | `retriever` e5, `dense_index_sha256` 5d5d4a5f…, `dense_nprobe` 512, no `metric_call_cap`; run log has the `GEPA_RETRIEVER=e5:` line and no `Waiting for` | pass 2026-12-10, 12 of 12 runs |
| C16 | Search logs | every line `"retriever": "e5"`; the smoke and E5 evaluations' `search_log.jsonl` too; BM25 evaluations only bm25 | pass 2026-12-10 |
| C17 | Budget spent as in Table 1 | `total_num_evals` ≥ 7,051 (HoVer) / 6,871 (HotpotQA); overshoot reported (Table 1: 2–23 %) | pass 2026-12-10: +0.0 to +4.4 % |
| C18 | Server and evaluations | `check_job`: requests = responses, 0 timeouts, 0 HTTP 500/504; failed test examples listed; each evaluation 300/300 or its failures listed | pass 2026-12-10, with 175 lost requests listed (§2.7; all 12 runs †) |
| C19 | Calibration | E5 Baselines r4–r6 inside stage 2's r1–r3 range ± 2.8 | HotpotQA pass; **HoVer fail** (r5 43.33 > 42.80): job effect reported (§2.7) |
| C20 | 7M: MIPROv2 found something | `Returning best identified program with score` > `Default program score`, else reported as F77 | open |
| C21 | 7M: MIPROv2 ran in full | 81 trials, `optimizer_logs/evaluated_programs`; test pass 300 or failures listed | open |
| C22 | 7M: calibration | E5 Baselines r7–r8 inside r1–r6's range ± 2.8 | open |
| C23 | 7R: re-score fidelity | every replayed example equals the run's own score; only the lost examples reach the server | open (T9 before submission) |

**Fix of 2026-12-10** (`check_stage5.py` on `feat/retriever-gate`, after the 12-09 version reported "0/2 runs, 3–5/5 evaluations ended" for all six complete jobs). Two causes: `qwen_job.sh` prints only the first 120 characters of a command in its exit line, so the run lines (which start with the `GEPA_*` variables) never showed `run_experiments`; and a line printed after a tqdm bar without a newline is glued to it, so `^===` missed it. Now every exit line is found anywhere in a line and matched against the job's own commands file (its read-only copy named in the start line, port 20000 + job id % 20000); a command without an exit line is missing, and an exit line without a command fails. Watchdog lines are found the same way. Added: lost requests per run (search / test), and `--dirty_ok JOB…` for jobs whose dirty tree was checked by hand to be docs only. Tested 2026-12-10 on the six real job logs (2/2 runs and 5/5 evaluations each; 48 of 48 commands) and on copies with planted errors: a missing glued exit line (INCOMPLETE), a glued exit 1, a glued watchdog line, an unknown command (FAILED each); without `--dirty_ok` the T6 failures come back (5 per job). `ruff check` clean.

**Pre-submission review, 2026-12-08** (4 independent reviewers; nothing found that stops a job or corrupts a result). Fixed before submission: a second job for a queued one, a commands file regenerated under a running job, a doc-only change passing the clean-tree check (`submit_stage5.sh`); evaluation caches in the rerun rules (§2.6). **Done 12-09 on `feat/retriever-gate` (worktree `~/gepa-dev`)**: `check_stage5.py` now reads C17 from `gepa_state.bin`'s `total_num_evals` (metric-log lines differ by −65…+81 in Table 1; our Table 1 GEPA runs overshot by +0.4 to +4.1 %), fails C19 outside the range, prints INCOMPLETE (exit 2) when items are missing, reads gzipped logs, checks C15 through `cache_from_source_run.txt` and the job log, lists C18 failures without failing on them, and adds per-job checks (clean commit, smoke passed, no watchdog stop, every commands line exit 0) and the program each evaluation used. It reads `~/e5_runs`, `~/gepa-artifac/results` and `~/gepa-artifac/logs` from either checkout. Tested on a stage-5-shaped copy of Table 1's HoVer seed 0 runs: PASS clean, 11 of 11 planted errors found, INCOMPLETE when an output is missing. `rehearse_cmds.sh` got the same C15 fix. Known, accepted: `monitor_gepa.sh` stops for good after one `squeue` error (the job then runs unmonitored to its limit; check `~/repro_checks/mon-<job>.log` at the canary); its later passes are not in the ledger (rome, billed by elapsed time: a few SBU per job; count them with `sacct -u $USER --name=mon-<job>`).

## 9. SBU ledger

Stages 1–4 (scur0907, cap 1,000): **915.3 SBU**. Jobs 29955516 (encoding, `gpu_a100`, 151), 29965352 and 29970539 (index and C5, `genoa`, 14 + 4), 29972186 (stage 2 HoVer, 361), 30000245, 30029973, 30031828, 30031839 (replays, `genoa`, 12 + 4.5 + 3.6 + 1.4), 30029961 (stage 2 HotpotQA, 363.7). Details in Appendix A.

From 2026-12-08: ids in `~/e5_runs/ledger.txt`. Check the actual total with `SBU_LEDGER=~/e5_runs/ledger.txt SBU_CAP=15000 bash scripts/snellius/sbu_guard.sh 0`.

Submitted 2026-12-08 20:15–20:17 from commit `37c6d8e`; the jobs started at `385adb5` (a docs-only commit on top); commands copies in `~/e5_runs/cmds/`. Guard total at submission: 13,280 (13,248 GPU + 32 for monitors and checks at their limits).

| Job | Stage | Partition, limit | Max SBU | Actual SBU (elapsed, queue wait, MaxRSS) | Running total |
|---|---|---|---|---|---|
| 30401689 | 5, HoVer s0 (monitor 30401690, check 30401691) | `gpu_h100`, 12 h | 2,304 | 1,748 (9 h 06, queued 32.4 h, 44.4 GiB) | 1,748 |
| 30401695 | 5, HoVer s1 (monitor 30401696, check 30401697) | `gpu_h100`, 12 h | 2,304 | 1,523 (7 h 56, 32.5 h, 44.4 GiB) | 3,271 |
| 30401702 | 5, HoVer s2 (monitor 30401703, check 30401704) | `gpu_h100`, 12 h | 2,304 | 1,673 (8 h 43, 32.5 h, 44.2 GiB) | 4,944 |
| 30401713 | 5, HotpotQA s0 (monitor 30401714, check 30401715) | `gpu_h100`, 11 h | 2,112 | 1,456 (7 h 35, 32.5 h, 45.6 GiB) | 6,400 |
| 30401719 | 5, HotpotQA s1 (monitor 30401720, check 30401721) | `gpu_h100`, 11 h | 2,112 | 1,423 (7 h 25, 32.6 h, 46.0 GiB) | 7,823 |
| 30401733 | 5, HotpotQA s2 (monitor 30401734, check 30401735) | `gpu_h100`, 11 h | 2,112 | 1,545 (8 h 03, 32.6 h, 45.8 GiB) | 9,368 |
| monitors and checks | 5m: 12 ledger jobs (`rome`) + 104 later monitor passes (not in the ledger, `sacct --name=mon-<job>`, 745 s) | `rome` | 32 | ~1 + 3.3 | **9,372** |

Guard after stage 5 (2026-12-10): `used 9369, running/pending max 0` (ledger, 18 jobs).

| Job | Stage | Partition, limit | Max SBU | Actual SBU | Running total |
|---|---|---|---|---|---|
| (to submit) | 7M, HoVer s0 (+ check) | `gpu_h100`, 14 h | 2,688 (+3) | | |
| (to submit) | 7M, HoVer s1 (+ check) | `gpu_h100`, 14 h | 2,688 (+3) | | |
| (to submit) | 6, CPU (`genoa`, 24 cores, 1 h) | `genoa` | 24 | | |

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
| 2026-12-10 | Stage 5 complete (§2.7): 9,368 SBU, nothing voided or rerun. T6's "+ uncommitted changes" accepted as docs only after a check by hand (`--dirty_ok`). |
| 2026-12-10 | **G1 (user): MIPROv2 on E5 (7M), budget may rise slightly; proposed ideal 14,000, cap 15,000 unchanged (figure to be confirmed).** 7X dropped. 7M: HoVer, seeds 0–1, 14 h limits (12 h would be 94–99 % of the expected time), submitted from `~/gepa-dev`; pre-registration §3.2. |
| 2026-12-10 | Open (user): the † rule for stage 5's lost requests, and whether to re-score the 28 lost test examples inside the 7M jobs (7R, ~30 SBU). Proposed in §2.7. |
| 2026-12-16 | **Closed (user): no more runs.** 7M was never coded or submitted; stage 6 and 7R not run (7R stays in the report as an idea). † rule as proposed in §2.7: all runs count, also shown without seed 0. Gains against each job's own Baseline, the pooled Baselines as a check. The plan is removed after this version; the report is the record. |

## Appendix A: stages 1–4 in detail

**Stage 1, dense index (2026-12-01, 169 SBU).** Encoding on `gpu_a100` (job 29955516, 41 min at ~2,100 passages/s, `"passage: Title | text"`, max 256 tokens, fp16, normalized → `emb.f16.npy`, 8.0 GB). IVF-Flat inner-product index (`ivf8192_flat_ip.faiss`, 16.1 GB) and checks on `genoa` (jobs 29965352, 29970539).

**Stage 1b, open-loop replay (`genoa`, jobs 30000245, 30031839 for HoVer; 30029973, 30031828 for HotpotQA).** Each Table 1 run's saved program replayed from B's DSPy cache with BM25 (C14), then every logged query retrieved again with E5.

| HoVer (score = all gold found) | BM25 | E5, same queries | gain BM25 → E5 | recall after hop 3, BM25 / E5 |
|---|---|---|---|---|
| Baseline | 37.11 ± 1.58 | 37.89 ± 0.96 | – | 0.703 / 0.725 |
| MIPROv2 | 45.78 ± 3.20 | 46.89 ± 2.83 | +8.67 → +9.00 (104 %) | 0.747 / 0.777 |
| GEPA | 51.00 ± 2.33 | 52.67 ± 3.93 | +13.89 → +14.78 (106 %) | 0.767 / 0.795 |
| GEPA+Merge | 50.39 ± 1.51 | 49.72 ± 2.86 | +13.28 → +11.84 (89 %) | 0.771 / 0.790 |

| HotpotQA (both gold found after hop 2) | BM25 | E5, same queries | gain BM25 → E5 | exact match (Table 1) |
|---|---|---|---|---|
| Baseline | 55.25 ± 0.95 | 68.53 ± 1.85 | – | 38.78 ± 0.69 |
| MIPROv2 | 59.02 ± 1.36 | 68.93 ± 0.93 | +3.77 → +0.40 (11 %) | 58.33 ± 2.00 |
| GEPA | 67.66 ± 2.32 | 73.83 ± 2.89 | +12.41 → +5.30 (43 %) | 60.44 ± 2.71 |
| GEPA+Merge | 62.64 ± 3.55 | 75.29 ± 0.82 | +7.39 → +6.75 (91 %) | 57.56 ± 2.87 |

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
