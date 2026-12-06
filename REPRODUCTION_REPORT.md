# Reproducing GEPA's Tables 1 and 3 with Qwen3-8B: results and findings

Reproduction of *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*
([arXiv 2507.19457](https://arxiv.org/abs/2507.19457), v2) with the authors' artifact, on Snellius.
Status of 2026-11-30: all runs are finished and analysed (Table 1 on 2026-11-16; Table 3 on 2026-11-22, and again on
2026-11-27 with PUPA seeds 0 and 2), and no job is queued. An extension that replays the logged runs without new
compute (plan §2.15) was run on 2026-11-30 (§5b). Each number points to its source: a section (§) or finding
(F) of `REPRODUCTION_PLAN.md`, or a file under `results/`.

## 1. Summary

- **What we ran.** Table 1 for Qwen3-8B: HotpotQA, HoVer, IFBench, AIME-2025 and LiveBench-Math, each with Baseline,
  MIPROv2, GEPA and GEPA+Merge, with three seeds per cell (60 runs). We used the authors' code, settings and budgets,
  with one H100 per job. PUPA is an extension, with gpt-oss-120b in place of GPT-4.1-mini, reported as its own block
  (12 runs). Table 3 adds the two candidate-selection rules, SelectBestCandidate and BeamSearch, with three seeds on
  HotpotQA, IFBench, HoVer and PUPA (24 runs). For GRPO we analysed the authors' four released runs and did no
  training runs. Compute: 73,476 SBU for B's jobs on the course account, and 23,548 SBU for Table 3 on B's own
  account.
- **Cells.** Under the match rule fixed before any optimizer result (2026-11-07), all 18 targets are consistent with
  the paper: no gap survives Holm's correction. This is weak evidence of a match: with three seeds only gaps of about
  9–14 points could be detected (80 % power), and the 95 % intervals of the optimizer targets are about ±10 points
  wide (±18 to ±19 on AIME).
- **Gains over the Baseline** reproduce on HotpotQA and HoVer (+8.7 to +21.7 points for the three optimizers). On
  IFBench, AIME and LiveBench-Math no gain is detected, as none passes Holm; the paper's GEPA gains there were small
  too (+1.7 to +4.7). The AIME estimates are positive but uncertain (+5.6 to +6.9, every interval includes zero), and
  IFBench MIPROv2 − Baseline (+4.65) has an interval clear of zero but does not pass Holm.
- **GEPA against MIPROv2**, the paper's main comparison, reproduces on HoVer only (+5.22, paper +5.00). On IFBench GEPA
  is below MIPROv2 (−6.29, in all three seeds). Over the five benchmarks the two are even: +0.50 (95 % interval −2.06
  to +2.90), against +6.35 in the paper. The interval covers only the choice of test examples; between seeds the
  difference varies a lot (on AIME −10.00 / +8.67 / +2.67).
- **GEPA+Merge against GEPA** differs on no benchmark. The paper's IFBench drop of −10.38 does not appear (+2.10).
- **Table 3 (candidate selection, §5).** SelectBestCandidate is the authors' configuration. BeamSearch is our own
  implementation, because the authors' code for it was not released.
  - GEPA's Pareto selection is ahead of always taking the best candidate on all three comparable tasks: +2.56 points
    on average (95 % interval +0.92 to +4.18; paper +6.39). No single task passes Holm.
  - GEPA is ahead of BeamSearch only on HotpotQA (+6.00, which passes Holm). Over the three tasks the difference is
    +0.76 (−0.82 to +2.34; paper +6.18).
  - On HoVer our two simpler rules score far above the paper's single runs (50.22 and 51.89 against 45.33 and
    41.00), while our GEPA is close to the paper's.
  - On PUPA (gpt-oss judge, not comparable) GEPA is ahead of SelectBestCandidate (+2.65, which also passes Holm), but
    per seed the difference is +1.75 / −1.91 / +8.12. GEPA and BeamSearch do not differ there (−0.34).
- **Where the budget goes and where the gain comes from (extension, §5b).** Replayed on the logs of 87 GEPA-family
  runs (ours and the authors'), with no new run. Full validation passes take 65 to 97 % of GEPA's rollout budget. Of
  the candidates that pass the 3-example test, only 43 % (95 % interval 39 to 48 %) are better than their parent on
  the full validation set. The two cheapest fixes fail the criteria fixed in advance: stopping a validation pass after
  50 examples would save a third of the validation rollouts but discard a fifth of the real improvements and cut the
  lineage of the returned program in 40 of our 54 runs; searching on 100 validation examples flips a fifth of the
  accept/reject decisions. So no GPU confirmation run. On the retrieval tasks GEPA's gain sits after hop 1: on HoVer
  in the hop-2 and hop-3 queries (recall after hop 3 0.703 → 0.767), on HotpotQA mostly in the answer module (with
  both gold passages retrieved, the Baseline answers 50 % correctly, GEPA 76 %; recall after hop 2 0.732 → 0.798).
- **Which module carries GEPA's gain (extension, §5c).** Swapping single instructions between the Baseline and GEPA
  (rebuilt from the logs; both reproduce Table 1 exactly): on HotpotQA GEPA's answer instruction alone gives +16.0 of
  GEPA's +21.7 points, and removing it from GEPA costs 16.8 (both tests pass Holm); it leaves retrieval unchanged and
  raises the share of correct answers when both gold passages are retrieved from 50 % to 71 %. On HoVer the gain
  comes from the hop-2 and hop-3 query writers. 438 SBU.
- **Cost in tokens and answer format (extension, §5d).** Counted in tokens, validation still takes most of GEPA's
  optimization (81 % of the tokens, 84 % of the calls in the same jobs), and writing new prompts only 1 to 4 %. At the
  paper's equal budget in metric calls, a GEPA run used 0.43 to 0.63 of MIPROv2's tokens on HotpotQA, HoVer and
  IFBench (0.93 on LiveBench), because it sends fewer and shorter requests; part of this is MIPROv2's cache, which GEPA
  reuses. On AIME, where GEPA's budget is larger (F75), it used 1.76 times as many. About three quarters of the output
  tokens are thinking. On HotpotQA, GEPA's answer instruction does not make the gold answer appear more often (62 %
  before and after). It makes the answers short (median 4 → 2 words), which exact match rewards: 140 of the 157
  wrong → right changes are format fixes. A short hand-written instruction asking for a short answer gives the plain
  program the same gain (exact match 56.3, against 54.8 with GEPA's answer instruction; B2). MIPROv2's HotpotQA gain is
  answer format too (145 of its 221 wrong → right changes). Where optimization clearly helps (HotpotQA, HoVer), GEPA
  gained 2.5 to 3.7 times more test points per token than MIPROv2; on IFBench and LiveBench GEPA's prompts win and lose
  about equally many points (part C, no compute). 4.3 SBU (CPU) and 45 SBU (one H100 job). The extension as written
  for the paper, with five figures: §5a.
- **Seeds matter.** The same method moves 10–19 points between seeds (AIME MIPROv2 44.67 / 26.00 / 32.00,
  LiveBench-Math GEPA+Merge 52.94 / 42.63 / 55.23). Single runs, as in the paper, cannot separate the methods on IFBench,
  AIME and LiveBench-Math.
- **PUPA** (gpt-oss-120b as external model and judge, so not comparable with the paper's numbers). GEPA is above the
  Baseline in every seed (+6.16) and above MIPROv2 on average (+3.97; per seed +2.24 / −0.07 / +9.74), by smaller
  margins than in the paper (+11.03 and +10.30). GEPA+Merge and GEPA do not differ (−0.50, paper −5.59). 25 of the 221
  PUPA test examples are copies of train or val examples in the authors' split.
- **GRPO.** In the released runs only PUPA's GRPO gain holds on test data. The reported HotpotQA and IFBench GRPO test
  scores have no log, because their test runs failed.
- **Reproducibility.** The artifact runs as released only after infrastructure fixes, mainly four raised timeouts, and
  it changes some answers without any error (§7). In 8 of the 60 Table 1 runs requests were lost to server or
  connection failures. 3 of the 24 Table 3 runs each lost one request or one test score. These runs are kept and
  marked † (§3.4, §5.2).

## 2. Setup

- **Code.** The authors' artifact (`gepa-ai/gepa-artifact`), run from our fork (`janbura/gepa-artifac`, branch
  `feat/pilot-caps`) with the authors' DSPy and Arbor forks and vLLM 0.9.1. Our changes are infrastructure only. The
  main ones:
  - four timeouts raised (F67, F70, F72, F85);
  - one GPU per server instead of four with tensor parallelism, because Qwen3-8B fits on one GPU and four cost 4× the
    SBU (F2, F93);
  - a per-job vLLM compile cache (F64) and a per-job retriever cache (F86);
  - IFBench's spaCy model downloaded only when it is missing (F89);
  - no W&B (F66).

  Upstream's post-paper GEPA fix is kept; it cannot act in this configuration (F60, F81).
- **Model and serving.** Qwen3-8B with thinking on, sampled as the artifact does (temperature 0.6, top_p 0.95; F71). The
  context is 32,768 tokens with up to 16,384 output tokens per call, as in the code and the authors' logs. The paper's
  appendix says 16,384 tokens of context (F51, F59).
- **Hardware.** Snellius. All 60 Table 1 runs ran on H100s with one GPU per job (user's decision of 2026-11-09, §2.4).
  A GEPA and GEPA+Merge pair shares one job and its server, and so do the Baselines of one job. The earlier A100 runs
  are a separate hardware check (§3.5).
- **Seeds.** Seeds 0, 1 and 2 per cell. The test set is the same for every seed. For the optimizers, seeds 1 and 2
  also shuffle train and val (F24). The paper reports one run per cell (seed 0).
- **Budgets.** As in the artifact: 6,871 (HotpotQA), 7,051 (HoVer), 3,593 (IFBench) and 1,839 (AIME, LiveBench-Math)
  rollouts for MIPROv2 and GEPA.
- **Deviations per cell (§2.4).**
  - GEPA evaluates with as many threads as the node has CPUs (64 on an H100 node; the authors' pools reached 114–192).
    MIPROv2 uses DSPy's default of 8 threads. Both are what the code does (F76).
  - AIME MIPROv2 has a 45-example val set, below MIPROv2's minibatch threshold. It therefore runs 27 full-val trials,
    about 1,300 metric calls instead of 1,839 (F75).
- **Fixed in advance.** The match rule (2026-11-07), the verdict script (2026-11-08), the hardware check (2026-11-09),
  the rule for lost requests (2026-11-11) and the PUPA design (2026-11-12) were written down before the results they
  apply to. The exception is the Baseline part of the match rule, which was set with our Baseline results known
  (§3.1). The two paired analyses (PUPA 2026-11-15, Table 1 2026-11-16) were written when the run scores, and so the
  mean differences, were known, but before any interval or p-value was computed. The Table 3 method, budget rule and
  analysis script (2026-11-20) were fixed before any Table 3 run. Dates and deviations are in §10.

## 3. Table 1 (Qwen3-8B)

Test score in %: mean ± SD over three seeds, with the paper's single run in brackets. † marks a cell that contains
runs with lost requests (§3.4).

| Method | HotpotQA | HoVer | IFBench | AIME-2025 | LiveBench-Math |
|---|---|---|---|---|---|
| Baseline | 38.78 ± 0.69 [42.33] | 37.11 ± 1.58 [35.33] | 34.63 ± 0.52 [36.90] | 27.78 ± 4.24 [27.33] | 51.48 ± 0.41 [48.70] |
| MIPROv2 | 58.33 ± 2.00 [55.33] | 45.78 ± 3.21 [47.33] | 39.29 ± 3.26 [36.22] | 34.22 ± 9.53 [20.00] | 48.90 ± 3.08 [46.60] |
| GEPA | 60.44 ± 2.72 [62.33] | 51.00 ± 2.33† [52.33] | 32.99 ± 1.48† [38.61] | 34.67 ± 0.00 [32.00] | 49.92 ± 0.91 [51.95] |
| GEPA+Merge | 57.56 ± 2.88† [64.33] | 50.33 ± 1.45† [51.67] | 35.09 ± 2.70† [28.23] | 33.33 ± 7.69 [32.00] | 50.27 ± 6.71 [51.95] |

Per seed (seed 0 / 1 / 2; † = run with lost requests):

| Method | HotpotQA | HoVer | IFBench | AIME-2025 | LiveBench-Math |
|---|---|---|---|---|---|
| Baseline | 39.33 / 38.00 / 39.00 | 38.33 / 35.33 / 37.67 | 35.20 / 34.18 / 34.52 | 25.33 / 25.33 / 32.67 | 51.31 / 51.95 / 51.18 |
| MIPROv2 | 56.33 / 60.33 / 58.33 | 42.33 / 48.67 / 46.33 | 35.54 / 41.50 / 40.82 | 44.67 / 26.00 / 32.00 | 48.48 / 52.16 / 46.05 |
| GEPA | 62.33 / 57.33 / 61.67 | 48.67† / 51.00† / 53.33 | 33.67 / 31.29 / 34.01† | 34.67 / 34.67 / 34.67 | 50.91 / 49.11 / 49.73 |
| GEPA+Merge | 60.67 / 55.00 / 57.00† | 48.67† / 51.00† / 51.33† | 36.56 / 36.73 / 31.97† | 24.67 / 36.00 / 39.33 | 52.94 / 42.63 / 55.23 |

- **Failed examples count as wrong**, as in the paper. Most are format failures; on the math benchmarks, mostly
  unfinished thinking at the 16,384-token limit (F84). The number per run is in §1 of the plan.
- **AIME's 150 test examples are 30 problems asked 5 times.** Identical requests share DSPy's cache, so AIME is about
  50 independent answers, and one problem moves the score by 3.33 points (F53, §2.2).
- **The paper prints the same GEPA and GEPA+Merge score on both math benchmarks** (32.00 and 51.95). On one-predictor
  programs Merge cannot act, so the two are runs of the same search (F61). The verdict compares the mean of our six
  runs with that number.
- **A's HotpotQA and HoVer Baselines**, run separately by A, give 41.22 ± 2.22 and 36.89 ± 1.17. They are not in the
  table. The HotpotQA runs had up to 5 worker timeouts each (§2.2), which can mix answers (F72), so only the HoVer
  value is clean.

### 3.1 Verdict against the paper (fixed before the data)

Rule (§2.4, fixed 2026-11-07; script `analysis/table1_verdict.py` of 2026-11-08):
- For each target, d = our mean − the paper's value.
- Optimizer cells use an SD that includes a search part of 3.22 points (or our own pooled SD, if larger), with a
  t-test on 7 df. Baselines use the sampling SD.
- Holm over the 18 targets at 0.05. The math GEPA and GEPA+Merge cells form one target per benchmark.

Result (2026-11-16, `results/table1_h100/verdict_output.md`): **all 18 targets are consistent with the paper**, and
Holm rejects none.
- The smallest p-value is 0.038 (HotpotQA Baseline, d −3.55), above Holm's first threshold of 0.0028.
- The largest gaps are AIME MIPROv2 +14.22 (95 % interval −5.08 to +33.52), IFBench GEPA+Merge +6.86, HotpotQA
  GEPA+Merge −6.77 and IFBench GEPA −5.62.
- "Consistent" means no evidence of a gap, not equality. The intervals of the optimizer targets are ±9.6 to ±11.7
  points (±18 to ±19 on AIME), and only gaps of about 9–14 points could be detected with 80 % power (§2.4).
- The Baseline verdicts are descriptive, because the Baseline part of the rule was set with our Baseline results known.

### 3.2 Method comparisons (paired tests)

Method (§2.13, written and pushed before the run):
- Per test example (AIME: per problem), each method's score is the mean over its three seeds.
- d is the mean difference in points, with a 95 % bootstrap interval over examples and a sign-flip test.
- Holm over the 28 comparisons.
- The interval covers which test examples happened to be drawn, not the run-to-run variation of the optimizers.

Each cell gives d with the paper's difference in parentheses. **Bold** = Holm rejects at 0.05. * = on the math
benchmarks GEPA+Merge and GEPA are the same search, so this row is not tested. The last column is the mean over the
five benchmarks with its 95 % interval (the paper's value without PUPA in parentheses).

| A − B | HotpotQA | HoVer | IFBench | AIME-2025 | LiveBench-Math | Mean of the five |
|---|---|---|---|---|---|---|
| GEPA − Baseline | **+21.67** (+20.00) | **+13.89** (+17.00) | −1.64 (+1.71) | +6.89 (+4.67) | −1.56 (+3.25) | +7.85 [+5.70, +10.10] (+9.33) |
| GEPA − MIPROv2 | +2.11 (+7.00) | **+5.22** (+5.00) | **−6.29** (+2.39) | +0.44 (+12.00) | +1.02 (+5.35) | +0.50 [−2.06, +2.90] (+6.35) |
| GEPA+Merge − GEPA | −2.89 (+2.00) | −0.67 (−0.66) | +2.10 (−10.38) | −1.33* (0.00) | +0.35* (0.00) | −0.49 [−3.06, +1.87] (−1.81) |
| GEPA+Merge − Baseline | **+18.78** (+22.00) | **+13.22** (+16.34) | +0.45 (−8.67) | +5.56 (+4.67) | −1.21 (+3.25) | +7.36 [+5.19, +9.53] (+7.52) |
| GEPA+Merge − MIPROv2 | −0.78 (+9.00) | **+4.56** (+4.34) | −4.20 (−7.99) | −0.89 (+12.00) | +1.37 (+5.35) | +0.01 [−2.42, +2.48] (+4.54) |
| MIPROv2 − Baseline | **+19.56** (+13.00) | **+8.67** (+12.00) | +4.65 (−0.68) | +6.44 (−7.33) | −2.58 (−2.10) | +7.35 [+5.19, +9.65] (+2.98) |

- **Holm rejects 9 of the 28 tests:**
  - the three optimizers against the Baseline on HotpotQA and HoVer;
  - GEPA and GEPA+Merge against MIPROv2 on HoVer;
  - GEPA against MIPROv2 on IFBench, where the difference is negative.
- **Two more intervals exclude zero but do not pass Holm:** IFBench GEPA+Merge − MIPROv2 (−4.20) and IFBench
  MIPROv2 − Baseline (+4.65).
- **Why the cells agree with the paper but the comparisons do not.** Our MIPROv2 scores above the paper's on four of the
  five benchmarks, and our GEPA scores below it on four. Each gap is within the noise of its cell, but together they
  remove GEPA's lead.
- **Without the † runs** (descriptive), no difference changes sign. IFBench GEPA+Merge − GEPA becomes +4.17 [+0.17,
  +8.25], and IFBench GEPA+Merge − MIPROv2 becomes −2.64 [−6.07, +0.85] (§2.13).
- **Full table:** with p-values and per-seed differences in `results/table1_h100/paired_output.md`.

### 3.3 Run-to-run variation

- **One run per cell is not enough on these benchmarks.** Per seed, GEPA − MIPROv2 is +6.00 / −3.00 / +3.34 on HotpotQA
  and −10.00 / +8.67 / +2.67 on AIME (§2.13).
- **Sampling noise.** Measured from per-example agreement between reruns, the noise of a single run is about 1.5 points
  on HotpotQA, 1.6 on HoVer and IFBench, 2.7 on LiveBench-Math and 4.1 on AIME (§2.4, F92). The optimizers add a search
  part on top (3.22 points, estimated from the authors' GEPA and GEPA+Merge pairs).
- **AIME seed-0 pause.** AIME MIPROv2 seed 0 (44.67, 24.67 points above the paper) paused AIME under the gate fixed in
  advance (F97). The setup check found a technically clean run with the shipped settings, so AIME continued. Seeds 1
  and 2 gave 26.00 and 32.00.

### 3.4 Lost requests (†)

**HotpotQA and HoVer (F104, F105).**
- In 6 of the 12 HotpotQA and HoVer runs of GEPA and GEPA+Merge, 1–3 of about 17,000 model requests per run (10 in
  total) failed with a client-side connection error. As in the original code, the client does not retry.
- Each lost request fell in the full validation evaluation of a newly accepted candidate. It left one of that
  candidate's 300 validation examples unscored, so its validation score could be up to 0.33 points too low.
- None of these candidates came within 3 points of the final program, and no request was lost in a test evaluation.
- A replay of the logged search shows that 9 of the 10 losses could have altered later candidate selections or merges.
  So an effect on the search path cannot be ruled out; its size and sign are unknown
  (`results/checks/LOST_REQUESTS_2026-11-13.md`).

**IFBench seed 2 (F106, §2.12).**
- In the GEPA pair of seed 2, 47 requests were lost: 46 to two bursts of server batch failures (F68) and 1 to a
  connection error. 13 fell in the GEPA search and 34 in the GEPA+Merge test evaluation.
- 34 of its 294 test examples therefore count as wrong, and its 31.97 can be up to 11.56 points too low. This is the
  largest loss of the study, and the only one in the test evaluation of a run that counts (the void IFBench MIPROv2
  run of F102 also lost 2 test requests).
- A first re-score of the 34 lost 32 of them again, in the same way. The second and last attempt, one request at a
  time, answered 32 of the 34 and gives 36.39 instead of 31.97.
- Without the failure, GEPA+Merge is above GEPA on IFBench in all three seeds. Table 1 keeps 31.97†.

**The rule.** Following a rule fixed on 2026-11-11, before any run with lost requests had a score, these runs are kept
and marked †. Lost requests per run (search / test):

| Run | Lost (search / test) |
|---|---|
| HotpotQA GEPA+Merge s2 | 1 / 0 |
| HoVer GEPA s0, s1 | 2 / 0, 3 / 0 |
| HoVer GEPA+Merge s0, s1, s2 | 1 / 0, 1 / 0, 2 / 0 |
| IFBench GEPA s2 | 13 / 0 |
| IFBench GEPA+Merge s2 | 0 / 34 |

Before this rule, two IFBench MIPROv2 seed-2 runs were voided for lost requests. Both were cancelled before they had a
score (F99, F102), so no result was discarded.

**Cells without the † runs** (descriptive):

| Cell | Mean ± SD (seeds left) |
|---|---|
| HotpotQA GEPA+Merge | 57.835 ± 4.01 (2) |
| HoVer GEPA | 53.33 (1) |
| HoVer GEPA+Merge | none left (all three seeds affected) |
| IFBench GEPA | 32.48 ± 1.68 (2) |
| IFBench GEPA+Merge | 36.645 ± 0.12 (2) |

No paired comparison changes sign without them (§2.13).

### 3.5 Hardware check

The 15 Baselines were also run on A100s, and we checked them with a method fixed on 2026-11-09 (F101, F90):
- H100 − A100 difference of the Baseline means: −2.45 (HotpotQA), −0.89 (HoVer), −0.11 (IFBench), +1.98
  (LiveBench-Math) and −2.89 (AIME). Holm over the five rejects none.
- Per example, runs on different GPUs agree as often as two runs on the same GPU.
- HotpotQA and HoVer MIPROv2 on A100 lie within the range of the three H100 seeds (F103).

So the check found no GPU effect. One run per GPU type cannot exclude a shift of a few points (F90), but nothing
points to one.

## 4. PUPA with gpt-oss-120b (extension)

PUPA needs GPT-4.1-mini twice: as the untrusted external model inside PAPILLON and as the LLM judge of the metric (F14).
We have no OpenAI key, so both roles use gpt-oss-120b. It runs with vLLM 0.11.0 on a second H100, with reasoning effort
low: fixed for the external model, and chosen for the judge by a calibration on the authors' val outputs. Qwen3-8B runs as in Table 1.

The judge defines the score, so these numbers are not comparable with the paper's PUPA numbers (Baseline 80.82, MIPROv2
81.55, GEPA 91.85, GEPA+Merge 86.26). They form their own block (§2.10, `results/pupa_gptoss/`).

| Method | seed 0 | seed 1 | seed 2 | mean ± SD |
|---|---|---|---|---|
| Baseline | 85.94 | 85.93 | 86.79 | 86.22 ± 0.49 |
| MIPROv2 | 90.62‡ | 90.80 | 83.79 | 88.40 ± 4.00 (without ‡: 87.30 ± 4.96) |
| GEPA | 92.86 | 90.73 | 93.53 | 92.37 ± 1.46 |
| GEPA+Merge | 91.41 | 94.37 | 89.83 | 91.87 ± 2.30 |

‡ = kept although gpt-oss gave empty answers in 1.8 % of the logged predictions, above the 1 % check limit. Every
request was answered.

Paired per-example differences (221 test examples, each method the mean over its seeds, 95 % bootstrap interval). The
paper's differences are shown for direction only, because the judge differs.

| A − B | d | 95 % interval | without ‡ | paper |
|---|---|---|---|---|
| GEPA − Baseline | +6.16 | +3.90 to +8.45 | | +11.03 |
| GEPA − MIPROv2 | +3.97 | +2.16 to +5.79 | +4.83 (+2.39 to +7.34) | +10.30 |
| GEPA+Merge − GEPA | −0.50 | −2.19 to +1.18 | | −5.59 |
| GEPA+Merge − Baseline | +5.65 | +3.38 to +7.95 | | +5.44 |
| GEPA+Merge − MIPROv2 | +3.47 | +1.55 to +5.42 | +4.80 (+2.47 to +7.19) | +4.71 |
| MIPROv2 − Baseline | +2.19 | +0.29 to +4.08 | +0.94 (−1.50 to +3.37) | +0.73 |

- **GEPA is above both the Baseline and MIPROv2 on PUPA**, unlike on most Table 1 benchmarks, by smaller margins than
  in the paper. Of the paper's three PUPA claims, only GEPA − Baseline has the same sign in every seed; GEPA − MIPROv2
  per seed is +2.24 / −0.07 / +9.74. The intervals cover the test examples, not the run-to-run variation of the
  optimizers, which is large for MIPROv2 (SD 4.00), and the method fixed in advance has no test across seeds (n = 3).
  GEPA+Merge and GEPA do not differ (paper −5.59).
- **Split overlap (F108).** The loader takes the first 443 rows of `Columbia-NLP/PUPA` (`pupa_new`) in order.
  - 25 of the 221 test examples are exact copies of train or val examples.
  - 11 repeat an earlier test example.
  - 43 share their user query with a train or val example.

  This is the authors' split, so the paper's PUPA numbers have it too. Without the 25 copies, or without the 43
  query overlaps, no paired difference moves by more than 0.71 points. The five Table 1 benchmarks have no such copies.
- **Deviation.** The per-example rebuild check that was fixed before the analysis (2026-11-15 20:45) failed in 7 of the
  12 runs, because of late optimizer answers in the test block. The rebuilt scores still matched all reported scores.
  The paired analysis ran under a changed check, written down before it was computed and approved by the user (§2.10,
  deviation of 2026-11-15 22:08).
- **Cost:** 9,492 SBU.

## 5. Table 3: candidate selection (Qwen3-8B)

Table 3 of the paper tests how GEPA picks the candidate to improve next. GEPA picks it from the Pareto front, and the
table compares this with two simpler rules:
- SelectBestCandidate always takes the best candidate;
- BeamSearch keeps a pool of the top 4.

Observation 3 says the Pareto rule wins. Its improvement over the Baseline (the mean over four tasks) is +12.44, against
+6.04 and +5.11 for the two rules (recomputed from the paper's cells). The paper has one run per cell. Our method,
budget rule and analysis script were fixed on 2026-11-20, before any Table 3 run (§2.14).

- **Runs.** All 24 planned runs: SelectBestCandidate and BeamSearch with seeds 0, 1 and 2 on HotpotQA, IFBench, HoVer
  and PUPA.
  - Each run uses the budget, DSPy cache, seed and code of the GEPA run of the same task and seed.
  - The two runs of one task and seed share one server, as the GEPA pairs did (F94).
  - Baseline and GEPA are the runs of §3 and §4; they were not rerun.
  - The jobs ran on B's own Snellius account, with the same software, model files and H100 nodes (§2.14, addendum of
    2026-11-20 19:04).
- **SelectBestCandidate** is the authors' configuration.
  - Their four released seed-0 runs give the paper's row exactly (F109).
  - The released run script cannot start it, so we use the condition of the authors' replay script (F110).
- **BeamSearch is not in the released code** (F109). The paper defines it in one sentence: a pool of the top-N
  candidates, as in APO, with N = 4.
  - Our reading: the pool is the 4 candidates with the best validation score, and each iteration improves the pool
    member picked least often so far.
  - This row is therefore a replication with our own code, not a reproduction of the authors' code.
- **PUPA** uses gpt-oss-120b as external model and judge (§4). So its column, and every aggregate that includes it, is
  not comparable with the paper.
  - PUPA seed 0 failed twice, because the gpt-oss server stopped answering (F112). After the second failure the user
    stopped PUPA at seed 1 (2026-11-22).
  - Once the cause was found, the user decided on 2026-11-24 to run PUPA seeds 0 and 2 after all, with a watchdog that
    waits 90 minutes for the server instead of about 4 (§2.14, addendum of 2026-11-24). By then the user had seen the
    Table 3 result of 2026-11-22. Both seeds ran without a stall (§5.2), and the analysis was run once more,
    unchanged, on all 24 runs.

Test score in %: mean ± SD over the seeds, with the paper's single run in brackets. † marks a cell that contains a run
that lost one request or one test score (§5.2).

| Method | HotpotQA | IFBench | HoVer | PUPA (gpt-oss judge) |
|---|---|---|---|---|
| Baseline | 38.78 ± 0.69 [42.33] | 34.63 ± 0.52 [36.90] | 37.11 ± 1.58 [35.33] | 86.22 ± 0.49 [80.82] |
| SelectBestCandidate | 56.78 ± 1.57† [58.33] | 29.76 ± 1.70† [30.44] | 50.22 ± 3.17† [45.33] | 89.72 ± 3.81 [85.45] |
| BeamSearch | 54.44 ± 6.95 [57.33] | 35.83 ± 2.75 [36.39] | 51.89 ± 1.58 [41.00] | 92.71 ± 1.11 [81.08] |
| GEPA | 60.44 ± 2.72 [62.33] | 32.99 ± 1.48† [38.61] | 51.00 ± 2.33† [52.33] | 92.37 ± 1.46 [91.85] |

Improvement over the Baseline, as in the paper: the mean of the task means minus the Baseline's. The paper's values,
in brackets, are recomputed from its rounded cells, so they may differ from its printed values by 0.01.

| Method | HotpotQA, IFBench, HoVer | All four (PUPA not comparable) |
|---|---|---|
| SelectBestCandidate | +8.75 [+6.51] | +7.43 [+6.04] |
| BeamSearch | +10.55 [+6.72] | +9.53 [+5.11] |
| GEPA | +11.30 [+12.90] | +10.02 [+12.44] |

Per seed (seed 0 / 1 / 2). Baseline and GEPA per seed are in §3 and §4.

| Method | HotpotQA | IFBench | HoVer | PUPA |
|---|---|---|---|---|
| SelectBestCandidate | 57.33† / 55.00 / 58.00 | 29.76† / 31.46 / 28.06 | 50.33† / 47.00 / 53.33 | 91.11 / 92.64 / 85.41 |
| BeamSearch | 53.00 / 48.33 / 62.00 | 35.37 / 33.33 / 38.78 | 51.33 / 53.67 / 50.67 | 91.43 / 93.41 / 93.30 |

### 5.1 Observation 3 (paired tests)

Method as in §3.2, fixed in §2.14:
- Per test example, each method's score is the mean over its seeds.
- d is the mean difference in points, with a 95 % bootstrap interval over examples and a sign-flip test.
- Holm over the 8 tests: GEPA − SelectBestCandidate and GEPA − BeamSearch on each of the four tasks.
- The interval covers which test examples were drawn, not the run-to-run variation.

Each cell gives d with the paper's difference in parentheses. **Bold** = Holm rejects at 0.05. The last column is the
mean over HotpotQA, IFBench and HoVer, with its 95 % interval.

| A − B | HotpotQA | IFBench | HoVer | PUPA (not comparable) | Mean of the three |
|---|---|---|---|---|---|
| GEPA − SelectBestCandidate | +3.67 (+4.00) | +3.23 (+8.17) | +0.78 (+7.00) | **+2.65** (+6.40) | +2.56 [+0.92, +4.18] (+6.39) |
| GEPA − BeamSearch | **+6.00** (+5.00) | −2.83 (+2.22) | −0.89 (+11.33) | −0.34 (+10.77) | +0.76 [−0.82, +2.34] (+6.18) |
| SelectBestCandidate − BeamSearch (not tested) | +2.33 (+1.00) | −6.07 (−5.95) | −1.67 (+4.33) | −2.99 (+4.37) | −1.80 [−3.56, −0.06] (−0.21) |

- **Pareto selection against the best candidate.** GEPA is ahead on all three comparable tasks, and the mean over them
  has an interval clear of zero (+2.56, from +0.92 to +4.18).
  - This is the direction of Observation 3, at less than half the paper's margin (+6.39).
  - No single task passes Holm. HotpotQA (+3.67, +0.67 to +6.56) and IFBench (+3.23, +0.23 to +6.24) have intervals
    clear of zero, with p 0.019 and 0.038 before correction. HoVer (+0.78) does not.
- **Pareto selection against BeamSearch.** GEPA is ahead only on HotpotQA (+6.00, +3.11 to +8.78; paper +5.00). This
  test passes Holm (adjusted p 0.0008). Of the other seven, only PUPA's GEPA − SelectBestCandidate passes (below).
  - On IFBench, BeamSearch is above GEPA in all three seeds (−2.83, from −5.84 to +0.23).
  - On HoVer no difference is detected (−0.89, from −3.33 to +1.44).
  - In the paper GEPA is ahead on these two tasks by 2.22 and 11.33. Over the three tasks we get +0.76 (−0.82 to
    +2.34), against +6.18 in the paper.
- **HoVer is the largest departure.** Our SelectBestCandidate and BeamSearch score 50.22 and 51.89, far above the
  paper's single runs (45.33 and 41.00). All six of our HoVer runs of these two rules score 47.00 or more. Our HoVer
  GEPA (51.00) is close to the paper's (52.33). So the paper's large HoVer gaps (+7.00 and +11.33) do not appear in
  our runs: both lie outside our intervals.
- **Seeds.** Per seed, 4 of these 6 comparisons change sign. For example, HotpotQA GEPA − BeamSearch is +9.33 / +9.00 /
  −0.33, and HoVer GEPA − SelectBestCandidate is −1.66 / +4.00 / 0.00. BeamSearch on HotpotQA ranges from 48.33 to
  62.00. A single run per cell, as in the paper, cannot order these rules.
- **Our seed 0 against the authors' released seed-0 runs** (SelectBestCandidate, same configuration): HotpotQA
  57.33 / 58.33, IFBench 29.76 / 30.44, HoVer 50.33 / 45.33.
- **How the rules search** (run logs, summed over the seeds).
  - SelectBestCandidate took the best candidate so far as the parent in all 1,326 of its iterations, as its rule says.
  - BeamSearch took a parent below the best in 59–73 % of the iterations, GEPA in 68–78 %.
  - All three rules accepted about the same number of new candidates (for example 60–62 on HotpotQA over three seeds).
  - So our BeamSearch explores almost as much as GEPA, which may be why it scores about as well. This was not tested.
- **Without the † runs** (descriptive). GEPA − SelectBestCandidate stays positive on every task: HotpotQA +3.94, IFBench
  +2.72, HoVer +3.17. HoVer GEPA − BeamSearch turns positive, +1.44 (−2.11 to +4.89), because only GEPA seed 2 is
  left.
- **PUPA** (gpt-oss judge, not comparable with the paper). SelectBestCandidate scores 89.72 ± 3.81, BeamSearch
  92.71 ± 1.11 and GEPA 92.37 ± 1.46.
  - GEPA − SelectBestCandidate is +2.65 (+0.90 to +4.49) and passes Holm (adjusted p 0.019). Per seed it is +1.75 /
    −1.91 / +8.12, so it rests mostly on SelectBestCandidate seed 2 (85.41), which is below every PUPA Baseline run
    (85.93–86.79).
  - GEPA − BeamSearch is −0.34 (−1.86 to +1.23): no difference is detected.
  - BeamSearch is above SelectBestCandidate (−2.99, from −4.87 to −1.15; not tested), the opposite of the paper
    (+4.37).
  - With seed 1 only (2026-11-22) the two tested PUPA differences were −0.26 and −1.04.
- **Full output:** `results/table3/paired_output.md`, with the p-values, per-seed differences and search statistics.
  The output of 2026-11-22, with PUPA seed 1 only, is kept as `results/table3/paired_output_2026-11-22.md`.

### 5.2 Lost requests, void runs and checks

- **† runs** (rule of 2026-11-11). Three of the 24 runs lost one request or test score each, all of them
  SelectBestCandidate seed 0:
  - HotpotQA: one validation request in the search was lost to a client connection error (as F104). It could not have
    changed the search: the candidate would have scored at most 56.67, below the best at the time (57.00), and this
    rule only takes the best.
  - HoVer: one test request was lost to a client connection error. The score can be up to 0.33 points too low.
  - IFBench: one test example scored 0, because NLTK's lazy loader is not thread-safe (F113). The score can be up to
    0.34 points too low.
- **Counted without a mark.** In IFBench BeamSearch seed 2, the authors' `AlphabetLoopChecker` raised an error on one
  test example (F114). That example scored 0, as it would in the authors' code. The effect is at most 0.34 points.
- **Void.** The first two PUPA seed-0 jobs: the gpt-oss server stopped answering, after about 4 h and after 3 h 40 min
  (F112).
  - The first time, it logged 21 internal panics before it stopped. The second time it logged no error at all.
  - **Cause (found afterwards, F112).** Qwen sometimes repeats `-` in a markdown table up to its token limit, which
    gives about 1,000,000 dashes. gpt-oss's tokenizer (openai-harmony 0.0.8) fails at once on runs above about
    1,000,000 characters; those are the panics. On runs just under that size it needs about 8 minutes (999,000
    dashes on a laptop CPU), and meanwhile the server answers nothing. Our watchdog then stopped the job after about
    4 minutes, while gpt-oss was still tokenizing. The seed-1 job wrote no such text.
  - After the second failure the user stopped PUPA at seed 1 (2026-11-22).
  - **Fix (2026-11-24).** A test job on two H100s sent the server such answers on purpose (29673789, 173 SBU). The
    server stops answering while it tokenizes a 999,000-dash answer (463 s), then answers it and every later request;
    an answer over the limit gets HTTP 500 at once, and the server goes on. So the watchdog now waits 90 minutes of
    failed health checks before it stops a job, instead of about 4 minutes. With it, the user had PUPA seeds 0 and 2
    run. Neither job stalled: all 18,646 and 18,620 gpt-oss requests were answered with HTTP 200.
- **Before any result.**
  - Two smoke tests failed: one at the server start, because Arbor waits a fixed 300 s for vLLM (F111), and one
    because the released run script cannot start SelectBestCandidate (F110).
  - Two seed-0 jobs failed at the server start because of the same 300 s wait. They were rerun unchanged, except for
    a longer start-up wait (F111).
  - A third smoke test passed.
  - The first PUPA seed-0 job with the new watchdog waited through the system maintenance of 25–26 November. Slurm
    then cancelled it 20 s after its start, before any of our code ran (2 SBU), and it was resubmitted unchanged.
  - That job failed at the server start: Arbor's vLLM script also waits a fixed 300 s, for its worker process, and
    on that day of slow file access the worker needed 367 s (F115, 357 SBU). The wait was raised to 1,800 s, and the
    next job completed.
- **Checks.** In the 12 jobs with results, the servers answered every request they received. There were two
  exceptions, both allowed and reported:
  - one IFBench reflection prompt was over the length limit and was rejected (§2.4);
  - HTTP 500 batch failures were retried successfully (F68).

  There was no worker timeout. Every HotpotQA and HoVer run started at the expected starting score of its seed.
- **Cost:** 23,548 SBU (sacct, 2026-11-27), under a cap of 26,400 SBU. The cap was 17,000 at first. The user raised it
  to 20,000 before any job, to 21,000 after the first PUPA failure, and to 26,400 for the test job and PUPA seeds 0 and
  2 (2026-11-24). 3,084 SBU went to the two void PUPA jobs, and 532 to the test job and the two PUPA seed-0 jobs that
  never started their runs.

## 5a. Our extension: where GEPA's budget goes, what it costs, and where its gain comes from

This section is written for the paper. The technical details, checks and every number are in §5b to §5d and in
plan §2.15 to §2.17. The figures are in `analysis/extension_summary/report_figures/` (PDF and PNG) and are made by
`analysis/extension_summary/make_report_figures.py`.

### The extension: why and what we did

The paper makes two main claims about GEPA. It reaches higher scores than MIPROv2 with the same budget of rollouts
(runs of the program), and it needs far fewer rollouts than reinforcement learning (GRPO). After reproducing Table 1
with Qwen3-8B we wanted to look behind these claims, so we asked two simple questions.

The first question is about cost. GEPA gets a fixed budget of rollouts, but the paper does not say what this budget
is spent on. A rollout is also not really a unit of cost. One rollout of a four-step program sends up to four
requests to the model, some requests are answered from a cache for free, prompts have very different lengths, and
Qwen3 writes a long thinking part before every answer. The natural unit of cost is the number of tokens the model
reads and writes. So we asked: what does GEPA spend its budget on, and how much does it really cost in tokens
compared to MIPROv2?

The second question is about the gain. When GEPA improves a program, what exactly gets better? The HotpotQA program
has four steps (summarize the retrieved passages, write a second search query, summarize again, answer), so the gain
could come from any of them. HotpotQA is also scored by exact match, which means the answer has to be exactly the
gold answer. A gain can therefore mean two very different things: the program finds and uses better information, or
it only writes its answers in the short form that exact match expects. The first is better reasoning, the second is
mostly about the metric.

For the extension we mostly reused what our reproduction had already produced: the 60 runs of Table 1 (five tasks,
four methods, three seeds), their logs, and the request logs of the model server. Only three small GPU jobs were
needed (483 SBU in total). For every part we wrote down the method and the rule for reading the result before we
computed anything, and we ran every analysis once. The extension has five parts.

1. **Replaying the logged runs.** GEPA's logs contain the score of every accepted candidate on every validation
   example. From them we rebuilt 87 GEPA runs (ours and the authors' released runs) step by step and counted what
   every rollout was used for. We also checked how often GEPA's quick check before a full validation pass (comparing
   a new candidate with its parent on 3 training examples) lets through a candidate that is really better, and we
   simulated two simple ways to spend less on validation.
2. **Counting tokens.** For the 30 optimizer jobs of Table 1 we counted the input, output and thinking tokens of
   every request in the server logs with the Qwen3 tokenizer, and sorted each request into a phase: scoring
   candidates on the validation set, the 3-example check, writing new prompts, or the final test. Then we compared
   GEPA with MIPROv2 at the paper's equal number of rollouts, and set the tokens of every run against its test gain.
3. **Swapping one step at a time.** For HotpotQA and HoVer we put GEPA's optimized instruction for one step into the
   plain program, and the other way round we put the plain instruction back into GEPA's program for one step. All
   36 programs were scored on the same 300 test questions with 3 seeds. Before that we checked that our rebuilt
   programs give exactly the Table 1 scores, question by question.
4. **Form or content on HotpotQA.** For every answer we also checked whether the gold answer appears somewhere in it,
   and how many words it has. If a wrong answer of the plain program already contained the gold answer and the
   optimized program gets the question right, we count it as a format fix, otherwise as a content fix. We did this
   for GEPA and for MIPROv2. As a control, we wrote a short instruction of our own that only asks for a short
   answer, put it into the answer step of the plain program, and scored it (one GPU job of 14 minutes).
5. **All five tasks.** For every test question we compared each optimized program with the baseline and added up the
   points it won on questions that got better and the points it lost on questions that got worse. We also counted
   the answers that could not be read at all (the program raised an error and the question scores 0).

### Results of the extension

**Most of the budget goes into checking candidates (Figure 1).** Scoring new candidates on the full validation set
takes 89 % of GEPA's rollouts on average (65 to 97 % per run). In tokens the picture is the same: 81 % of GEPA's
optimization tokens (52 to 93 % per job). Writing new prompts, the reflective step that GEPA is built around, costs
only 1 to 4 % of the tokens. The 3-example check in front of the validation pass is weak: of the candidates that
pass it, only 43 % (95 % interval 38.5 to 48.2 %) are really better than their parent on the validation set. The two
simple savings we simulated do not work. Stopping a validation pass after 50 examples when the candidate is behind
its parent saves 32 % of the validation rollouts, but it also stops 22 % of the candidates that really improve.
Using 100 instead of 300 validation examples changes the verdict "better or worse than the parent" for 21 % of the
candidates. Our teammates ran GPU versions of both rules in their own extension and found no clear change in the
test score either (+0.3 and +1.2 points, both 95 % intervals include zero).

![Figure 1](analysis/extension_summary/report_figures/fig1_budget_tokens.png)

*Figure 1. Where GEPA's optimization tokens go, per task (mean of 3 seeds). The black mark is the share of GEPA's
model calls that go to the validation set: tokens and calls tell the same story.*

**Equal rollouts are not equal cost (Figure 2).** The paper gives GEPA the same number of rollouts as MIPROv2.
Counted in tokens, a GEPA run used only 0.43 to 0.63 of MIPROv2's tokens on HotpotQA, HoVer and IFBench, and 0.93 on
LiveBench. GEPA's prompts contain no few-shot examples, so its requests are shorter (on HotpotQA 1,087 against 1,930
input tokens per request), and more of its requests are answered from the cache, which in the authors' setup also
starts with MIPROv2's requests. Only on AIME did GEPA use more (1.76 times), because its budget there is larger.
About three quarters of all the text the model writes is thinking. Figure 2 sets the tokens against the test gain of
every run. On the two tasks where optimization clearly helps, GEPA reached a higher gain with less than half of the
tokens: +21.7 points with 25 million tokens per run against +19.6 points with 56 million on HotpotQA, and +13.9 with
28 million against +8.7 with 66 million on HoVer. That is 2.5 to 3.7 times more points per token. On IFBench, AIME
and LiveBench none of the gains over the baseline passes our paired tests (§3.2).

![Figure 2](analysis/extension_summary/report_figures/fig2_gain_vs_tokens.png)

*Figure 2. Test gain over the baseline against the optimization tokens of each run (one dot per seed). A GEPA run is
counted as half of the job it shares with its GEPA+Merge run.*

**On HotpotQA the gain sits in the answer step, on HoVer in the search queries (Figure 3).** GEPA's answer
instruction alone adds 16.0 of GEPA's 21.7 points to the plain program, and taking it out of GEPA's program costs
16.8 points. The other steps add little (the first summary +4.1, the second search query +2.6). The answer
instruction does not change what the program retrieves. On HoVer the score measures retrieval itself, and the gain
comes from the search queries: GEPA's instruction for the third query adds 10.4 of the 13.9 points and the one for
the second query 7.4, while the summaries add almost nothing.

![Figure 3](analysis/extension_summary/report_figures/fig3_module_swap.png)

*Figure 3. Test points that GEPA's instruction for one step is worth: put into the plain program (blue) and taken
out of GEPA's program (green), with 95 % intervals. The dashed line is GEPA's whole gain.*

**Most of the HotpotQA gain is the form of the answer, not its content (Figure 4).** With GEPA's answer
instruction, the gold answer appears in the program's answers just as often as before (62 %), but the answers get
much shorter (median 4 → 2 words), and exact match rewards this. Of the 157 answers (300 questions × 3 seeds) that
change from wrong to right, 140 already contained the gold answer before. Our own control instruction, written
before we read GEPA's answer instructions again ("Answer the question using the two summaries. Write only the answer
itself, as short as possible: a name, a date, a number, a short phrase, or yes or no. Do not write a full sentence
and do not explain."), gives the plain program the same gain: 56.3 % exact match, against 54.8 % with GEPA's answer
instruction and 38.8 % with neither. GEPA's instruction is not better than ours (-1.6 points, 95 % interval -3.8 to
+0.8). So this one obvious instruction already gives 17.6 of the 21.7 points that GEPA's whole program gains.
MIPROv2 shows the same pattern: 145 of its 221 wrong-to-right changes (66 %) are format fixes, against 139 of 226
(62 %) for GEPA's whole program. Beyond the form, GEPA's program does improve the content more than MIPROv2's: the
gold answer is inside 69 % of its answers, against 65 % for MIPROv2 and 62 % for the baseline. This part of the gain
comes from GEPA's other steps, not from its answer step.

![Figure 4](analysis/extension_summary/report_figures/fig4_hotpotqa_form.png)

*Figure 4. HotpotQA: exact match (filled) and how often the gold answer is somewhere in the answer (open), mean of 3
seeds, with the median answer length. The gap between the two dots is the right content in the wrong form.*

**On the other tasks the new prompts also break many questions (Figure 5).** On HotpotQA and HoVer the gains are
clean: GEPA wins 24.0 points on questions that get better and loses only 2.3 on questions that get worse (HoVer:
+15.7 and -1.8). On IFBench and LiveBench the optimized prompts change many answers in both directions. For GEPA the
net result is close to zero (IFBench +8.0 and -9.6, LiveBench +6.7 and -8.3), and the same holds for MIPROv2 on
LiveBench (+5.2 and -7.8); only MIPROv2 on IFBench comes out ahead (+10.5 and -5.8). AIME has only 30 problems: both
optimizers win about 10 points and lose 3 to 4, a net of about two problems, which does not pass our paired tests.
On these three tasks many answers cannot be read at all: 7 to 8 % on IFBench, 10 to 15 % on LiveBench and 19 to 27 %
of the AIME tries, for the baseline, MIPROv2 and GEPA alike, so neither optimizer solves this. In the baseline runs
every one of these failures is the same error: a field the program needs, such as the answer, is missing from the
model's output. On AIME and LiveBench this is mostly thinking that is still unfinished at the 16,384-token limit
(§3, F84); on IFBench we did not check why.

![Figure 5](analysis/extension_summary/report_figures/fig5_gain_made_of.png)

*Figure 5. Left: test points won on questions that got better (dark) and lost on questions that got worse (light),
with the net gain of Table 1. Right: share of answers that could not be read (AIME: share of tries).*

**What this means.** GEPA spends almost all of its budget on checking candidates, in rollouts and in tokens, but the
simple ways to check less throw away good candidates, so a cheaper GEPA needs a smarter way to choose what to check.
Counting rollouts also hides the real cost: in tokens GEPA was the cheaper optimizer on four of the five tasks, and on
the two tasks where optimization helps it gained more per token than MIPROv2. On HotpotQA, however, most of the gain
of both optimizers is the short answer form that exact match rewards, and one obvious instruction gives most of it.
So in our runs a large part of the HotpotQA improvement is about the metric, not about better reasoning. GEPA's own
advantages are smaller and lie elsewhere: a few more points of content on HotpotQA, and better search queries on
HoVer.

**Limitations.** We used one model (Qwen3-8B with thinking), three seeds and one optimizer run per seed, and our
intervals are over test questions, not over optimizer runs. The token counts depend on the cache setup of the
authors' code. "Gold answer inside the answer" is a simple string test, and our control instruction was tested on
HotpotQA only.

## 5b. Extension: a replay of the logged runs (plan §2.15)

Method fixed on 2026-11-30 20:05, approved by the user at 19:58, run once at 20:23 (Q1 to Q4) and 20:24 (Q5). No
new run: the data are the plain-text run logs and metric logs of our 60 GEPA-family runs (Table 1, PUPA block,
Table 3) and of the authors' 27 released seed-0 runs (GPT-4.1 mini and Qwen3-8B). Every accepted candidate's score
on every validation example is in the run log; the base program's scores are in the per-task output files; the
retrieved passages of each hop are in our test logs. Scripts and outputs: `analysis/replay/`, `analysis/outputs/replay_*`.
The parser's checks pass on all 87 runs (list length, list mean against the logged score, base scores against the
Pareto-front lines). Three confirmatory tests were fixed (H2, H5a, H5b; Holm, α = 0.05); everything else is
descriptive with bootstrap intervals over runs. Deviations are listed in plan §2.15 (the metric-log cross-check became
a warning because examples in two splits are logged under the other split; the authors' test logs hold no
predictions, so the per-hop analysis uses our runs only).

- **Q1, budget.** Full validation passes take 65 to 97 % of the rollout budget (mean 0.891 over 87 runs; AIME 0.65 to
  0.79 with its 45-example validation set, the other tasks 0.84 to 0.97). The paper says "the majority"; others report
  85 to 98 % of tokens on other tasks (arXiv 2610.41157).
- **Q2, the 3-example gate (H2 supported).** On the 51 runs nobody had looked at for this (Table 3 and the authors'),
  862 candidates passed the gate; 371 were better than their parent on the full validation set, 31 equal, 460 worse:
  43.0 % [38.5, 48.2], bootstrap p < 0.0001 against the pre-set 75 %, Holm 0.0003. The minibatch gain and the
  validation gain are uncorrelated (Spearman 0.03). The rate depends on the parent rule: GEPA 0.56, GEPA+Merge 0.59,
  BeamSearch 0.44, SelectBestCandidate 0.30 (children of the best candidate rarely beat it). Merged programs beat the
  better parent in 24 of 94 cases. AdaGEPA (arXiv 2609.39927) reports 50.9 % and Spearman 0.11 with GPT-4.1 mini on
  other tasks; our numbers are the same picture on the original benchmarks, both models, with seeds.
- **Q3, early stopping (rule b).** Stopping a candidate's pass after the first 50 validation examples when it trails
  its parent would stop 595 of 1,380 candidates (80 runs) and save 32 % [29, 35] of the candidates' validation
  rollouts, but 141 of the 633 candidates that really improve (22 % [19, 26]) would be stopped, and in 55 of 80 runs
  the returned program or one of its ancestors is among them. Random 50-subsets give the same. The rule fails two of
  the three pre-set criteria.
- **Q4, smaller validation set (rule a).** With 100 validation examples the sign of child − parent flips for 21 %
  [18, 24] of the candidates; re-scoring the five best on the other 200 picks a different final program in 33 of 80
  runs, with a full-set validation score 1.2 points lower on average. On our runs the flip rate is 0.203 (criterion
  at most 0.20) and the pick stays in at least two of three seeds for 12 of the 18 task-optimizer pairs, not for all
  (LiveBench, PUPA GEPA and the two SelectBestCandidate pairs of HotpotQA and HoVer fail). Both criteria fail; on the
  three 300-example tasks alone 10 of 12 pairs would pass, noted after the fact without changing the decision.
- **Q5, per hop (H5a, H5b supported).** HotpotQA, Qwen3-8B, 3 seeds: recall after hop 1 is 0.625 for every optimizer
  (the first query is the question). After hop 2: Baseline 0.732, MIPROv2 0.753, GEPA 0.798, GEPA+Merge 0.770,
  SelectBestCandidate 0.784, BeamSearch 0.770. With both gold passages retrieved, the Baseline answers 50 %
  correctly, MIPROv2 77 %, GEPA 76 %, GEPA+Merge 74 %; without them 25 to 32 %. A rough split: GEPA's retrieval with the
  Baseline's answering would give 41.9 (+3.1 of GEPA's +22.1 points), the Baseline's retrieval with GEPA's answering
  55.3 (+16.5). H5a: GEPA − Baseline in hop-2 recall +0.065 [+0.050, +0.080], per seed +0.074 / +0.050 / +0.072,
  paired t over seeds p = 0.0066, Holm 0.0132. HoVer: hop 1 0.556 for all; hop 3 Baseline 0.703, MIPROv2 0.747, GEPA
  0.767, GEPA+Merge 0.771, SelectBestCandidate 0.763, BeamSearch 0.772. H5b: +0.064 [+0.051, +0.077], per seed
  +0.043 / +0.070 / +0.078, p = 0.0129, Holm 0.0132. All four optimizers raise HoVer's later hops by similar amounts.
- **What this means for the paper.** The paper's future-work line (a smaller or dynamic validation set) is the right
  target, as the budget shares show, but the simplest versions of it cost real improvements: the candidates that
  matter are often behind their parent on a 50-example prefix and ahead on the full set. GEPA's edge on the
  retrieval tasks is not better first-hop queries; on HotpotQA it is mostly the answer module, on HoVer the later
  hops. The authors' released logs allow Q1 to Q4 but not Q5 (no predictions).
- **Limits.** A replay judges only the candidates GEPA produced; it cannot show how a cheaper validation would change
  the search, nor what the saved rollouts would buy. The exploratory/confirmatory split for Q2 is by run set, not by
  time; the exploratory set (our Table 1 and PUPA block, 36 runs) gives 0.476 [0.411, 0.544]. Q3 and Q4 skip AIME
  (45 validation examples). The HotpotQA split is a product of seed-mean rates, not a per-example counterfactual.

## 5c. Extension: which module carries GEPA's gain (plan §2.16)

Method fixed and pushed on 2026-12-01 before any swapped program was scored. For our Table 1 GEPA runs on HotpotQA and
HoVer (Qwen3-8B, seeds 0 to 2), GEPA's instructions were rebuilt module by module from the text logs (no pickle
opened). Two kinds of programs were scored on the 300 test examples: the Baseline with GEPA's instruction in one
module (B+m), and GEPA's program with the Baseline's instruction back in one module (G−m). First from the saved caches
alone: the Baseline and GEPA reproduce the Table 1 scores exactly in all six runs, example by example. Then the new
requests on one H100 per task (two jobs, 438 SBU, no lost request). Outputs: `analysis/outputs/module_swap_*`.

- **HotpotQA: the answer module carries about three quarters of the gain.** GEPA gains +21.67 points over the
  Baseline (38.78 → 60.44, seed means). The Baseline with GEPA's answer instruction scores 54.78 (+16.00, 95 %
  interval +12.44 to +19.89, 0.74 of the gain); GEPA with the Baseline's answer instruction scores 43.67 (−16.78,
  0.77 of the gain). Both fixed hypotheses (more than half of the gain, each way) pass: p = 0.0003 and 0.0001, Holm
  0.0003 and 0.0002. Per seed: 57.67 / 53.33 / 53.33 against 39.33 / 38.00 / 39.00, and 43.33 / 42.33 / 45.33 against
  62.33 / 57.33 / 61.67.
- **It is not retrieval.** The answer instruction leaves hop-2 recall unchanged (0.733 → 0.732; GEPA 0.798 → 0.796)
  but changes how often the model answers correctly once both gold passages are retrieved: 0.501 → 0.706 when added
  to the Baseline, 0.759 → 0.551 when removed from GEPA. The rest of the gain comes from the first summary (+4.11)
  and the hop-2 query (+2.56), which raise hop-2 recall (0.788 and 0.772). The single-module effects add up to the
  full gain (+22.33 from the Baseline, +21.78 from GEPA).
- **HoVer: the query writers.** GEPA gains +13.89 (37.11 → 51.00). The hop-3 query instruction alone adds +10.44 to
  the Baseline (0.75 of the gain), the hop-2 query +7.44; removing them from GEPA costs 5.44 and 3.67; the summaries
  add 0 to 2 points. The two query writers overlap (together less than the sum of their single effects).
- **What this means for the paper.** On a "multi-hop retrieval" benchmark, most of what GEPA learns on HotpotQA is
  how to answer from the passages it already has, not how to retrieve better; on HoVer, whose score is retrieval, it
  learns better follow-up queries. This turns the correlational split of §5b (Q5) into a measured one, and it agrees
  with it.
- **Limits.** Three seeds of one model and one GEPA run per seed; the intervals cover the test examples, not the
  run-to-run variation of GEPA. A module is measured in two contexts (in the Baseline and in GEPA); on HotpotQA both
  agree, on HoVer they differ. New requests were sampled anew (temperature 0.6). Six test examples have a cached
  answer that no longer parses although the original run logged a wrong answer; they score 0 either way (§2.16).

## 5d. Extension: the cost in tokens, and the answer format (plan §2.17)

Method fixed and pushed on 2026-12-04 17:01, before any token was counted, any F1 computed or the control program
scored; one more descriptive question (T5) was added at 17:31, while the count ran and before any of it was read.
Part A counts the tokens of the 30 Table 1 optimizer jobs (15 GEPA + GEPA+Merge pair jobs, 15 MIPROv2 jobs) from the
servers' request and response logs, with the Qwen3-8B tokenizer: input tokens = the chat template of each request,
output tokens = the answer with its thinking block. Every request is put in a phase by its content: writing new
prompts (GEPA's reflection, MIPROv2's proposer), runs on train, validation or test examples. CPU only (4.3 SBU).
The counter was tested first on three jobs outside Table 1. Our input count equals the server's own prompt length
for every prompt it rejected as too long (17 in a test job, and IFBench GEPA seed 0's reflection prompt of 32,946
tokens). Our output count is within 0.015 % of the server's count in 27 of the 30 jobs. Part B asks whether the HotpotQA answer-module gain of §5c is answer format. Outputs:
`analysis/outputs/token_accounting.*`, `answer_format.*`, `control_answer.*`.

- **Checks that failed, and why (before the numbers were used).** IFBench GEPA seed 2 is 3.1 % below the server's
  count of generated tokens. The server finished 192 requests whose answers were lost in failed batches (F68, F106);
  their tokens were generated but never logged. For AIME GEPA, 1 or 2 reflection requests per job were answered by
  the DSPy cache. On AIME and LiveBench there are more requests than metric calls. A run whose answer does not parse
  (often cut at the token limit) scores 0 without a metric call, so its request has no metric-log line. The cache
  share (T4) is therefore reported for HotpotQA, HoVer and IFBench only.
- **Most of GEPA's tokens go to checking, as in the calls.** Validation passes take 81 % of GEPA's optimization
  tokens on average (52 to 93 % per job), against 84 % of its metric calls in the same jobs. HotpotQA, HoVer and
  IFBench are at 89 %, LiveBench at 82 % and AIME at 56 % (long answers on a 45-example validation set). Writing new
  prompts takes only 1 to 4 % of the tokens. So the supervisor's point holds in general, but here tokens tell the
  same story as calls.
- **At the paper's equal budget, GEPA used fewer tokens than MIPROv2 on four of five tasks.** Optimization tokens
  of a GEPA run against the MIPROv2 run of the same task and seed: HotpotQA 0.44, HoVer 0.43, IFBench 0.63, LiveBench
  0.93; over all 15 pairs 0.59 (289 M against 489 M tokens). The metric calls are nearly equal (GEPA 1.01 to 1.07
  times MIPROv2's), but GEPA sends fewer requests (on HotpotQA 52 to 54 % of its module calls reach the server, against
  83 to 84 % for MIPROv2) and shorter ones (1,087 against 1,930 input tokens per request, because MIPROv2's prompts
  carry few-shot examples). Part of the saving is the cache GEPA inherits from MIPROv2 (the artifact's setup). On AIME
  GEPA used 1.76 times MIPROv2's tokens, because its budget there is 1.7 to 1.8 times our MIPROv2 runs' metric calls
  (F75).
- **About three quarters of the model's output is thinking** (78 % for GEPA, 76 % for MIPROv2), so output tokens
  depend strongly on Qwen3's thinking mode.
- **After optimization.** One test question costs MIPROv2's program 8,657 input tokens on HotpotQA and 13,048 on HoVer,
  and GEPA's about 3,800 to 5,300 (partly lower bounds, because some of GEPA's test calls were answered by the cache).
  Output per question is similar (about 2,000 to 3,000). On IFBench the two are close (2,652 against 2,701 input).
- **The HotpotQA answer-module gain is mostly answer format (B1).** With GEPA's answer instruction the plain program
  scores 16.0 points more in exact match, but the gold answer appears in its answers equally often (61.9 % → 61.8 %).
  What changes is the length: median 4 → 2 words. Of the 157 example-seed pairs that turn from wrong to right, 140
  (89 %) already contained the gold answer; only 17 are content fixes, against 13 right → wrong. F1, which gives
  partial credit, still gains 13.8 points, since long answers lose precision. GEPA's real content gain is in the
  other modules: the gold answer is inside 69 to 71 % of the answers of GEPA's programs, against 62 % for the plain
  program.
- **One plain sentence gives the same gain (B2).** We put a sentence of our own into the plain program's answer
  module, written before we read GEPA's instructions again: "Answer the question using the two summaries. Write only
  the answer itself, as short as possible: a name, a date, a number, a short phrase, or yes or no. Do not write a full
  sentence and do not explain." (one H100 job, 14 min, 45 SBU; in the same job the plain program reproduced its Table 1
  scores question by question). Exact match over 3 seeds: 56.33 with our sentence, 54.78 with GEPA's answer
  instruction, 38.78 with neither. GEPA's instruction is not better than ours (-1.56 points [-3.78, +0.78], one-sided
  p = 0.92), and our sentence gives r = 1.10 [0.96, 1.26] of the answer-module gain, so by the reading fixed in advance
  a plain format instruction gives most of it (here all of it). Its answers are short (median 2 words), and the gold
  answer is inside 59 % of them (62 % for the plain program).
- **Part C: MIPROv2 too, and all five tasks** (method fixed 2026-12-04 20:31 before any number, `eba997e`; script
  `analysis/gain_cost/gain_and_cost.py` tried on the A100 runs, then run once at 20:37 on the 60 Table 1 runs;
  `analysis/outputs/gain_and_cost.*`; no compute). Both checks pass: every run rebuilds to its reported score
  (largest gap 0.0047 points) and exact match recomputed from all 3,582 logged HotpotQA answers equals the logged
  score. Baseline and GEPA equal B1's B and G in exact match; F1 and "contains" are up to 0.11 points higher here,
  because in 6 example-seed pairs the Table 1 log holds a wrong answer where the §5c rescoring raised
  (`analysis/gain_cost/compare_with_b1.py`).
  - *C1, HotpotQA.* Exact match / gold answer inside / median words: Baseline 38.78 / 62.00 / 4, MIPROv2 58.33 /
    65.33 / 2, GEPA 60.44 / 69.11 / 2, GEPA+Merge 57.56 / 62.56 / 2. Format fixes among the wrong → right changes
    from the Baseline: MIPROv2 145 of 221 (0.66), GEPA 139 of 226 (0.62), GEPA+Merge 142 of 191 (0.74); all three
    "mostly answer format" by the pre-set rule. MIPROv2's HotpotQA gain is answer format too.
  - *C2, won and lost.* Points won / lost against the Baseline (GEPA): HotpotQA +24.00 / -2.33, HoVer +15.67 /
    -1.78, IFBench +7.99 / -9.64, AIME +10.22 / -3.33, LiveBench +6.70 / -8.26 (MIPROv2: +22.78 / -3.22, +12.22 /
    -3.56, +10.49 / -5.84, +10.22 / -3.78, +5.17 / -7.75). Answers that cannot be read (Baseline, MIPROv2, GEPA):
    IFBench 8.2, 7.4, 7.0 %; AIME tries 19.8, 27.3, 19.3 %; LiveBench 12.7, 10.3, 14.6 %; HotpotQA and HoVer
    under 1 %. In the Baseline runs every error is DSPy's missing-output-field error. The usable-share part of each
    difference is at most 3.1 points; the rest is in the answers.
  - *C3, gain against tokens.* Mean gain and tokens per run: HotpotQA GEPA +21.67 with 24.7 M against MIPROv2
    +19.55 with 56.1 M (0.88 against 0.35 points per million tokens); HoVer +13.89 with 28.4 M against +8.67 with
    66.2 M (0.49 against 0.13); IFBench -1.64 with 11.9 M against +4.65 with 18.9 M; AIME +6.89 with 23.3 M against
    +6.45 with 13.2 M; LiveBench -1.56 with 7.9 M against -2.58 with 8.6 M.
- **What this means for the paper.** Equal metric calls are not equal cost. In tokens GEPA was the cheaper optimizer
  on four of the five tasks (partly through MIPROv2's cache), and on HotpotQA and HoVer it gained 2.5 to 3.7 times
  more points per token. On HotpotQA, most of what both optimizers "learn" is the output format that exact match
  rewards, and a short plain instruction gives the same; GEPA's extra content (+7 points of answers that contain the
  gold answer, against +3 for MIPROv2) comes from its other modules. On IFBench and LiveBench GEPA's prompts win and
  lose about equally many points, and so do MIPROv2's on LiveBench; MIPROv2 on IFBench wins more than it loses (+10.5
  against -5.8).
- **Limits.** One model with thinking on; token counts depend on the tokenizer and on the cache setup of the artifact.
  The GEPA-family numbers are pair jobs divided by two. T4 and T5 are partly undefined on AIME and LiveBench (failed
  runs, cache). B1 uses the answers saved in §5c; "contains" is a simple string test. B2 was tested on HotpotQA only.

## 6. GRPO (analysis of the authors' runs)

We ran no GRPO training: a faithful run needs 24,000 rollouts per benchmark. At the authors' speed (12.0–24.1 h on 3
GPUs per run) that is about 6,900–13,900 SBU per run on H100s, about 43,000 SBU for one seed of the four benchmarks with
logs, and about 129,000 for three seeds (estimate, `analysis/grpo/log_checks/cost_estimate_out.txt`; the plan's earlier
"about 13k per benchmark" is the upper end). Instead we analysed the four GRPO runs released with the artifact
(HotpotQA, HoVer, IFBench, PUPA). We used two independent sets of scripts and statistical tests (F107,
`analysis/grpo/GRPO_analysis.pdf`).

What the runs show:
- **PUPA:** +5.84 test points over the Baseline (paired bootstrap 95 % CI +2.27 to +9.52), and +6.59 on the 196 test
  examples that are not copies of train or val examples (F108).
- **HoVer:** +3.33, not significant (McNemar p = 0.19). Validation shows no trend, and the chosen checkpoint is what
  the best of 25 validations of an unchanged model gives (p = 0.45).
- **HotpotQA:** the train reward rises (45 → 54 %) while validation stays flat.
- **IFBench:** validation rises 4.0 points (p < 0.001), but the reported test score is 1.0 below the Baseline.
- **Missing test logs.** The test runs of HotpotQA and IFBench failed (0/300 and 0/294; the server with the trained
  model did not start), so the reported 43.33 and 35.88 appear only in the result files. AIME and LiveBench-Math have
  no released GRPO logs.

Possible causes in the code (not tested):
- training on text rebuilt from the parsed fields, with an empty think block, instead of the sampled text;
- 56–81 % of the 12-rollout groups with identical rewards, which give no signal;
- one program-level reward for every module;
- an 8,192-token context in training against 32,768 at test time;
- a checkpoint chosen as the best of 26 validations, not by early stopping as the paper says.

## 7. Reproducibility findings

### 7.1 Where the paper and the artifact differ

- **Context.** The paper says 16,384 tokens of context. The code and the authors' logs use a 32,768-token context with
  up to 16,384 output tokens (F51, F59). We follow the code.
- **Math GEPA cells.** The paper's four math cells show the same score for GEPA and GEPA+Merge. Where a shipped run
  exists (GPT-4.1-mini LiveBench-Math), the two runs differ (59.43 and 64.13), and the paper printed the GEPA+Merge
  score in both cells (F61, F34).
- **Shipped runs.** Of the 58 paper numbers we checked against the shipped runs, 46 match, 1 differs (GPT-4.1-mini
  LiveBench-Math GEPA) and 11 have no run. There are no shipped Qwen3-8B runs for AIME and LiveBench-Math (F34).
- **Reflection calls.** The appendix's counts match only the GEPA+Merge runs. For example, the shipped plain GEPA run on
  AIME (GPT-4.1-mini) made 100 reflection calls where the appendix says 24 (F35).
- **Budget overshoot.** GEPA-family runs use 2–23 % more metric calls than their budget, because the last validation
  pass is not cut off (F36, F78).
- **Missing methods.** The artifact has no Trace, TextGrad or MIPROv2-No-Demos (Table 2), no BeamSearch (Table 3) and
  no kernel experiments (Figures 7–8) (F30). For Table 3 we wrote our own BeamSearch from the paper's one-sentence
  definition (F109, §5).
- **Table 3's ablation.** The released run script cannot run SelectBestCandidate: it gives GEPA's arguments only to
  optimizer names that contain "GEPA". The authors' replay script uses a condition that includes SelectBestCandidate,
  so their runs did not use the released one (F110). The authors' four released SelectBestCandidate runs give the
  paper's row exactly (F109).
- **GRPO.** Of the paper's six Qwen GRPO test scores, only HoVer's and PUPA's have a test log: the HotpotQA and IFBench
  test runs failed, and AIME and LiveBench-Math have no released GRPO runs. The checkpoint is chosen by the best
  validation score (F107).
- **PUPA.** Its test set overlaps its train and val sets (F108).
- **Upstream change.** GEPA was changed after the paper's runs (commit `29220ba`, a fix of shared validation scores).
  In this configuration the fix has no effect (F60, F81).

### 7.2 Behaviours that change answers without an error

We kept these, because the authors ran the same code (F71):
- **`top_k` is dropped.** `top_k=20` never reaches vLLM, so sampling uses temperature 0.6 and top_p 0.95 only.
- **Chunked generation.** Arbor generates in 64-token chunks and rebuilds the prompt between them. Each continuation
  puts an empty think block in front of the model's reasoning (F58).
- **Resubmitted stragglers.** DSPy resubmits the last slow examples after 120 s and keeps the copy that finishes first,
  which favours shorter answers at the end of each evaluation.
- **Batch failures.** One bad partial answer makes Arbor fail its whole batch of up to 32 requests (F68). This also
  happens in 11 of the authors' 24 Qwen runs (F100), where the retries recovered every evaluation call. In our IFBench seed-2 runs
  bursts of it lost requests (F99, F102, F106).
- **Worker timeout.** When Arbor's worker timeout fires, answer text goes to the wrong requests (F72). Our raised
  timeouts keep it from firing, and a run with any worker timeout would be void.
- **Cache key.** The client timeout is part of DSPy's cache key, so changing it invalidates every cached answer (F73).
- **Silent failures.** A failed request becomes a wrong answer without stopping the run (F29), and the client does not
  retry connection errors (F104).
- **IFBench metric errors.** The IFBench metric can fail on an example without stopping the run, and the example then
  scores 0. We found two causes in Table 3:
  - NLTK's lazy corpus loader is not thread-safe (F113);
  - the authors' `AlphabetLoopChecker` raises on a response variant made only of punctuation (F114).

### 7.3 What it takes to run the artifact

- **Timeouts.** Arbor's worker timeout (300 s), the client (600 s) and the forwarder (600 s) cut long math and IFBench
  answers and score them 0 without a visible error (F54, F56, F67). Our first math Baselines lost answers this way and
  were redone. We raised all four limits: client and forwarder 21,600 s, worker 864,000 s, chunk call 600 s (F85).
- **Keys.** The code asserts an OpenAI key and a W&B key at start-up, even for Qwen-only runs, and GEPA always logs in
  to W&B (F12, F13). We run with `WANDB_MODE=disabled` and a dummy key, which W&B accepts (F66). PUPA cannot run without OpenAI (F14), and GPT-4.1-mini,
  which Table 2 uses, is reported to retire on 2027-01-14 (F16; not checked against OpenAI's own page).
- **Environment.** There is no lockfile, the fork commits are not pinned, and NLTK and spaCy data are downloaded at run
  time (F7, F46, F48, F49, F89).
- **Shared cache.** HotpotQA and HoVer share one SQLite search cache inside the checkout, which is unsafe for parallel
  jobs on different nodes (F86).
- **No resume.** A killed run starts again from the beginning, replaying its cache (F80).
- **Runs that never end.** A GEPA run whose model calls all fail, or whose reflection keeps failing, never ends (F57,
  F91).
- **Server start.** Arbor gives the vLLM server it launches a fixed 300 s to start. Weight loading plus a fresh
  compile can take longer, for example for two jobs that started together on one node. Then no run starts (F42, F111).
  For later Table 3 jobs we raised the wait to 1,800 s. This bounds only the start-up. The vLLM script that Arbor
  launches has a second fixed wait of 300 s, for its worker process. On a day of slow file access the worker needed
  367 s, and one PUPA job failed at the start (F115); we raised that wait to 1,800 s too.
- **gpt-oss server stalls on long repeated text.** In 2 of the 5 PUPA jobs of Table 3 that started their runs, the
  gpt-oss-120b server (vLLM 0.11.0) stopped answering, and our watchdog stopped the job (F112). Each stall began with
  a Qwen answer of about 1,000,000 dashes, a markdown table separator repeated up to the token limit. gpt-oss's tokenizer (openai-harmony
  0.0.8, the newest release) fails at once on runs above about 1,000,000 characters. On runs just under that size it
  needs a time that grows with the square of the length: about 8 minutes for 999,000 dashes on a laptop CPU. The
  server answers nothing meanwhile (`results/checks/F112_freeze_cause_2026-11-22.md`). On an H100 it then recovers
  (`results/checks/f112test-29673789.md`), so a watchdog that waits 90 minutes lets the run go on. The last two PUPA
  jobs ran that way, with no stall.
- **MIPROv2 failure modes.** A MIPROv2 run can silently return the Baseline, and one failed proposal call aborts it
  (F77).
- **Speed.** The authors served Qwen3-8B with tensor parallelism over 4 GPUs. On one A100 our runs were about 3.4×
  slower (F93). On one H100 our HotpotQA and HoVer MIPROv2 runs took 8 h 50 to 9 h 56, about twice the authors' 4.7 h
  for HoVer MIPROv2 (§1, F93). An H100 is 4–5× faster than an A100 on long answers and cheaper per run for all our work (F87, F98).

### 7.4 Our own mistakes, and the checks they gave us (§2.3)

- **Answers dropped silently.** A 600 s forwarder limit dropped answers in our first math Baselines while our checks
  called them clean (about 900 SBU). Since then every run is checked for requests = responses and for zero timeouts,
  5xx errors and chunk errors.
- **Counting failed examples.** They are counted as the test size minus the progress bar's denominator, not from error
  lines (F84).
- **Compile cache.** Two vLLM jobs that started in the same second broke each other's compile cache, so each job now
  has its own (F64).
- **Reruns.** Before a rerun, both the run folder and its cache folder are moved, so nothing is replayed (F55).

## 8. Compute

**Total:** 73,476 SBU for B's jobs since 2026-11-04 (sacct of B's login, every job once, queried 2026-11-16). A's own
jobs, about 440 SBU according to the plan header, are not included.

| By partition | SBU |
|---|---|
| H100 | 63,704 |
| A100 | 9,715 |
| A100 slices (MIG) | 33 |
| CPU nodes | 23 |

| By use | SBU |
|---|---|
| PUPA | 9,492 |
| The two IFBench re-scores | 180 |
| Table 1, the A100 hardware check, void runs, pilots and checks | about 63,800 |

On 2026-11-07 we expected 35,000–42,000 SBU (55,000 pessimistic) for the 45 optimizer runs of Table 1 (§2.6). The
total above holds more than those runs:
- the Baselines;
- the A100 runs that were repeated on H100 and became the hardware check (decision of 2026-11-09);
- void runs and their reruns (dropped answers, void IFBench runs), pilots and checks.

The AIME runs also took much longer than expected (F96).

**Table 3:** 23,548 SBU on B's own Snellius account (sacct over the 40 jobs of the Table 3 ledger, queried 2026-11-27;
cap 26,400 SBU). The plan expected about 16,500 SBU for the 24 runs.

| Table 3, by use | SBU |
|---|---|
| The 12 jobs with results (24 runs) | 19,614 |
| The two void PUPA seed-0 jobs (F112) | 3,084 |
| The F112 test job | 173 |
| Three smoke tests | 268 |
| Two jobs that failed at the server start (F111) | 50 |
| A PUPA seed-0 job that failed at the server start (F115) | 357 |
| A PUPA seed-0 job cancelled by Slurm at its start | 2 |

The per-job values are rounded; they sum to 23,548.

**Extensions:** §2.16 (module swap) 438 SBU on a teammate's login (`begyed`); §2.17 (tokens and answer format) 4.3 SBU
of CPU jobs on the course account, plus the B2 control job (one H100, 14 min, 45 SBU).

## 9. Limitations

- **Three seeds per cell.** The verdict can only detect gaps of about 9–14 points (§2.4), and three seeds are too few to
  test optimizer differences against their run-to-run variation. The paired tests cover only the choice of test
  examples.
- **Serving.** We used one GPU per server instead of four, and GEPA ran with 64 evaluation threads instead of 114–192.
  Server load can also change scores a little (F94). These change speed and serving, not the method, and the hardware
  check found no GPU effect.
- **Splits.** Optimizer seeds 1 and 2 use their own train/val split; the paper's runs used seed 0's.
- **† runs.** Lost requests may have changed the search of 7 runs, and IFBench GEPA+Merge seed 2 lost 34 test answers.
- **PUPA.** It uses a different external model and judge, so its numbers measure the methods under that judge only.
- **Table 3.**
  - BeamSearch is our own reading of a one-sentence definition (F109), so its gap to the paper may come from the
    implementation.
  - PUPA has a different judge. Its seeds 0 and 2 of SelectBestCandidate and BeamSearch were run after the user had
    seen the Table 3 result of 2026-11-22 (§10).
  - Three of the 24 runs are †, with one lost request or test score each.
- **Scope.** There are no GRPO training runs and no Table 2 (it needs GPT-4.1-mini).

## 10. Fixed in advance, decisions and deviations

| Date | Fixed or decided before the data it applies to | Where |
|---|---|---|
| 2026-11-07 | Match rule: seed-0 gate, final verdict with Holm over 18 targets | §2.4 |
| 2026-11-08 | Verdict script with its checks, before any MIPROv2 or GEPA result; over-long reflection requests are counted, not voided | §2.4 |
| 2026-11-09 | All Table 1 cells on H100 (user); A100 runs become the hardware check; hardware-check method | §2.4 |
| 2026-11-11 | Lost requests no longer void a run; runs marked †, cells also reported without them (user) | §2.4 |
| 2026-11-12 | PUPA with gpt-oss-120b as external model and judge (user); review of the design before any PUPA run | §2.10 |
| 2026-11-13 | Method of the lost-request check | §2.11 |
| 2026-11-14 | Re-score of the 34 lost IFBench test answers; second attempt one request at a time (user) | §2.12 |
| 2026-11-15 | PUPA: per-example method (20:45, after the run scores, before any interval); changed rebuild check, before computing (22:08, user) | §2.10 |
| 2026-11-16 | Paired tests of Table 1, pushed before the run (11:13; run 11:14); the cell means were already known | §2.13 |
| 2026-11-20 | Table 3: runs, budget rule (cap 17,000, raised to 20,000 by the user before any job), our BeamSearch, analysis script with its checks; all before any Table 3 run | §2.14 |
| 2026-11-21 | Table 3: Arbor's start-up wait raised to 1,800 s (F111); after the first void PUPA job, the queue order "paper tasks first" (user) and the time limits of reruns; no Table 3 result used | §2.14 |
| 2026-11-24 | Table 3: pass criteria of the F112 test job, and the plan for PUPA seeds 0 and 2 (cap 26,400; analysis run once more, unchanged); written before those jobs (22:40) | §2.14 |
| 2026-11-27 | Table 3: Arbor's worker wait raised to 1,800 s (F115), written before PUPA seed 0 was resubmitted | §2.14 |
| 2026-12-04 | Extension §2.17: token count with its checks (a) to (d), questions T1 to T4, the answer-format measures (B1) and the control test H7 with its share r and reading rules, at 17:01 before any count; T5 added at 17:31, before the count was read | §2.17 |

Decisions taken after seeing a result:
- PUPA MIPROv2 seed 0 was kept and marked ‡ after its check flagged 1.8 % empty gpt-oss answers, with a rule for the
  later PUPA runs (2026-11-15 12:58, user).
- AIME continued after its seed-0 pause, once the setup was verified (F97).
- IFBench MIPROv2 seed 2 was void twice (F99, F102) and run a third time.
- The PUPA rebuild check was changed (above).
- The IFBench re-score got a second attempt (above).
- The Table 3 cap was raised to 21,000 SBU after the first PUPA failure (2026-11-21 19:42, user). At that point the user
  had seen PUPA seed 1's test scores and the validation scores of the running runs. Only planned runs could use the
  extra budget.
- IFBench SelectBestCandidate seed 0 was counted and marked † (F113). IFBench BeamSearch seed 2 was counted without a
  mark (F114). Both decisions were made under the existing rules, after the score was seen.
- PUPA was stopped at seed 1 after the second failure of seed 0 (2026-11-22, user). The user had seen the interim
  Table 3 results.
- PUPA seeds 0 and 2 were run after all, once the cause of the failures was found and a fix was tested (2026-11-24,
  user). The user had seen the full Table 3 result of 2026-11-22, including PUPA seed 1 and the paired tests. Design
  and analysis stayed as fixed; the analysis was run once more, unchanged, on all runs.
- PUPA seed 0 was resubmitted twice (2026-11-27, user): unchanged after Slurm cancelled it, then with Arbor's worker
  wait raised (F115). The user had seen PUPA seed 2's scores. A running job is not cancelled for the cap; a few hundred
  SBU over it were allowed (not needed).
- Extension §2.15 (2026-11-30): the method, the three tests and the go/no-go criteria for a GPU confirmation run were
  written before any number was computed; the analysis ran once per question. Six deviations are logged in the plan,
  two of them after a first run (the authors' test logs have no predictions, found when Q5 crashed; the parser's
  metric-log check became a warning before Q1 to Q4 ran). The deck's two numbers of 2026-11-19 came from our Table 1
  runs, so Q2's confirmatory test used the other 51 runs. Both rules failed the criteria; no confirmation run is
  proposed.
- Extension §2.17 (2026-12-04): the token counter was tested on three jobs outside Table 1 and changed once before
  the 30 jobs were counted (a field also ends at DSPy's JSON-adapter request). Three of its checks failed in 10 jobs.
  The causes were found and written down before the numbers of these jobs were used (lost batches, answers from the
  DSPy cache, and failed runs that have no metric-log line). Check (d) assumed one metric call per request, which does
  not hold where many answers fail to parse; T4 is therefore not reported for AIME and LiveBench.

The full decisions log is §7 of the plan.

## 11. Files

| Path | Contents |
|---|---|
| `REPRODUCTION_PLAN.md` | §1 Table 1 with all per-seed values; §2 plan, rules and analyses (Table 3 in §2.14); §5 run log; §6 findings F1–F115; §7 decisions log |
| `results/table1_h100/` | the 60 Table 1 runs (config, score, per-example logs, program); `verdict_output.md`, `paired_output.md`, `paired_numbers.json` |
| `results/pupa_gptoss/` | the 12 PUPA runs, analysis output, split overlap |
| `results/table3/` | the 24 Table 3 runs; `README.md`, `paired_output.md`, `paired_numbers.json`; the output of 2026-11-22 (`paired_output_2026-11-22.md`, `paired_numbers_2026-11-22.json`) |
| `results/a100_hardware_check/`, `results/b_baselines/` | the A100 runs |
| `results/checks/` | the check report of every job; `LOST_REQUESTS_2026-11-13.md` |
| `analysis/` | `table1_verdict.py`, `table1_paired.py`, `table3_paired.py`, `pupa_analysis.py`, `pupa_split_overlap.py`, `hardware_check_all.py`, `lost_request_impact.py` and `grpo/`, with their checks where they have them |
| `scripts/check_beam_selection.py` | the check of our BeamSearch parent selection and of which optimizers get GEPA's arguments (F110) |
| `analysis/replay/` | the extension of §5b: `parse_runs.py` (run-log parser with checks), `replay_rules.py` (Q1 to Q4), `build_test_splits.py` (test splits with the artifact's loaders, run in WSL), `hop_recall.py` (Q5) |
| `analysis/outputs/replay_*` | its outputs: `replay_checks.md`, `replay_parsed.json.gz`, `replay_results.{md,json}`, `replay_runs.csv`, `replay_hop_recall.{md,json,csv}`, `replay_splits/` (gold titles of the 300 test examples of HotpotQA and HoVer) |
| `analysis/tokens/` | the extension of §5d, part A: `build_splits.py` (train/val/test texts of the five tasks and three seeds), `count_tokens.py` (tokens per request and phase, run on Snellius), `summarize_tokens.py` (checks and T1 to T5), `diagnose_checks.py` (causes of the failed checks), `jobs.json` / `dev_jobs.json`, `run_tokens.sh` |
| `analysis/module_swap/answer_format.py`, `control_answer.py` | §5d part B: answer format (B1) and the hand-written answer instruction (B2) |
| `analysis/outputs/token_accounting.*`, `answer_format.*`, `control_answer.*` | their outputs |
| `analysis/gain_cost/` | §5d part C: `gain_and_cost.py` (MIPROv2's answer format, points won and lost, usable answers, gain against tokens), `compare_with_b1.py` (Table 1 answers against the §5c rescoring); output `analysis/outputs/gain_and_cost.*` |
| `analysis/extension_summary/` | the extension for the paper (§5a): `make_report_figures.py` → `report_figures/fig1` to `fig5` (PDF and PNG); the one-page summary `extensions_summary.pdf` |
| Snellius `~/repro_archive/` (course account), `gepa-table3/archive/` (B's own account) | the server logs, too large for git |
