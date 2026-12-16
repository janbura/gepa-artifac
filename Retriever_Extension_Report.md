# Retriever extension: are GEPA's gains BM25-specific?


## Question

HoVer and HotpotQA retrieve with BM25 over a fixed Wikipedia corpus (5.2 M abstracts).
GEPA only rewrites prompts, including the prompts that write the search queries, so part of its gain could come from queries fitted to BM25's keyword matching.
We replaced BM25 with a dense retriever, E5-base-v2, which matches by meaning, and asked two questions:

1. Do the programs GEPA optimized on BM25 keep their gain when they search with E5? (stages 1–4)
2. Does GEPA find better prompts for E5 when it optimizes against E5, and do those prompts still work on BM25? (stage 5)

## Bottom line

- **GEPA's gains are not BM25-specific, in either direction.** Optimized on BM25, GEPA keeps 94 % (HoVer) and 88 % (HotpotQA) of its gain on E5. Optimized on E5, it keeps 96 % and 115 % of its gain on BM25.
- **Optimizing on E5 does not give better E5 prompts.** On E5, the E5-optimized programs score like the BM25-optimized ones on HoVer (GEPA +0.6, GEPA+Merge −1.1 points) and about 3 points lower on HotpotQA (−3.2 and −2.7, neither significant after correction). The HotpotQA gap is no larger than the job-to-job differences, failed answers and lost requests in these runs.
- **GEPA+Merge behaves like GEPA, and MIPROv2, the control, also keeps its gain** (122 % and 91 % on E5).
- **The benchmarks differ in the retriever, not in the conclusion.** On HoVer, E5 and BM25 retrieve equally well. On HotpotQA, E5 is clearly better, which narrows GEPA's retrieval advantage but hardly its score gain.

## What we did

| Stage | What | SBU |
|---|---|---|
| 1, 1b | E5-base-v2 index of the same corpus (approximate search, 97 % of exact search's top 10). Table 1's generated queries replayed on E5 without an LLM | 190 |
| 2, 4 | Table 1's saved programs (Baseline, MIPROv2, GEPA; seeds 0–2; all optimized on BM25) evaluated with E5 on the same 300 test examples; the Baseline 3 times | 725 |
| 5 | GEPA and GEPA+Merge optimized on E5 with Table 1's budgets, LM settings, seeds and splits: 6 jobs, one per benchmark and seed. Each job then tested its two E5-optimized programs on BM25, and Table 1's GEPA+Merge program of the same seed and the Baseline on E5 | 9,372 |
| | **Total** (cap 15,000) | **10,288** |

- **Score:** Table 1's metric on the same 300 test examples (HoVer: all gold documents retrieved; HotpotQA: exact match of the answer). A failed answer counts as wrong.
- **Gain** = optimized program − Baseline on the same retriever, taken against the Baseline run in the same job (jobs differ by about 2 points, see "How far to trust it").
- **Statistics:** one unit = one test example; a program's score is the mean over its 3 seeds. 95 % bootstrap CIs and paired sign-flip tests, Holm-corrected. The stage 5 tests were fixed before any stage 5 result existed (commit `37c6d8e`).

## Results

### Test scores (%, mean of 3 seeds; Baseline: of 3 repeats)

| Program | HoVer, BM25 | HoVer, E5 | HotpotQA, BM25 | HotpotQA, E5 |
|---|---|---|---|---|
| Baseline | 37.1 | 38.7 (stage 2 job) / 40.8 (stage 5 jobs) | 38.8 | 44.3 (stage 4 job) / 42.1 (stage 5 jobs) |
| GEPA, optimized on BM25 | *51.0* | 51.7 | *60.4* | 63.4 |
| GEPA, optimized on E5 | 48.1 | *52.2* | 59.7 | *60.2* |
| GEPA+Merge, optimized on BM25 | *50.3* | 52.7 | *57.6* | 64.9 |
| GEPA+Merge, optimized on E5 | 49.3 | *51.6* | 59.2 | *62.2* † |
| MIPROv2, optimized on BM25 | *45.8* | 49.2 | *58.3* | 62.1 |

*Italic*: tested on the retriever the program was optimized on (the BM25 column of the BM25-optimized programs is Table 1). † includes a run that lost 19 test answers (see "How far to trust it").

### 1. Does the gain survive the other retriever?

Share kept = gain on the other retriever / gain on the retriever the program was optimized on.

| Program: optimized on → tested on | HoVer: gain | kept (95 % CI) | HotpotQA: gain | kept (95 % CI) |
|---|---|---|---|---|
| GEPA: BM25 → E5 | +13.9 → +13.0 | 94 % (67–127 %) | +21.7 → +19.1 | 88 % (71–108 %) |
| GEPA+Merge: BM25 → E5 | +13.2 → +11.9 | 90 % (61–129 %) | +18.8 → +22.8 | 121 % (102–146 %) |
| MIPROv2: BM25 → E5 | +8.7 → +10.6 | 122 % (80–193 %) | +19.6 → +17.8 | 91 % (70–116 %) |
| GEPA: E5 → BM25 | +11.4 → +11.0 | 96 % (64–143 %) | +18.1 → +20.9 | 115 % (95–143 %) |
| GEPA+Merge: E5 → BM25 | +10.8 → +12.2 | 113 % (76–172 %) | +20.1 → +20.4 | 102 % (84–124 %) |

- No change of gain is significant: Holm p ≥ 0.74 for GEPA and MIPROv2 from BM25 to E5, and ≥ 0.35 for the E5-optimized programs on BM25. The only raw p below 0.05 (GEPA+Merge on HotpotQA, +4.0 points, not a planned test) is a gain that grows on E5.
- The E5 → BM25 rows are the least direct: stage 5 ran no Baseline on BM25, so their gain on BM25 is taken against Table 1's Baseline from other jobs. If the BM25 side were off by as much as a job moved it in stages 2 and 4 (up to 2.6 points), the shares kept would lie between 74 % and 137 % on HoVer and between 89 % and 129 % on HotpotQA.
- Every gain stays large on the other retriever (+10.6 to +22.8 points). GEPA and MIPROv2 stay level with each other on E5, as in Table 1 (GEPA − MIPROv2: +2.4 on HoVer, +1.3 on HotpotQA; Holm p 0.32 and 0.81).

### 2. Does optimizing on E5 give better E5 prompts?

Tested on E5: optimized on E5 − optimized on BM25, in points (95 % CI). The first two rows are the planned tests.

| | HoVer | HotpotQA |
|---|---|---|
| GEPA | +0.6 (−2.2 to +3.3), Holm p 1.00 | −3.2 (−5.8 to −0.8), Holm p 0.052 |
| GEPA+Merge | −1.1 (−3.9 to +1.7), Holm p 1.00 | −2.7 (−5.3 to −0.1), Holm p 0.19 |
| 3 seeds against 3 seeds, p (GEPA / GEPA+Merge) | 1.00 / 0.70 | 0.40 / 0.60 |
| GEPA, each program against its own job's Baseline | −1.6 (−5.4 to +2.3) | −1.0 (−4.3 to +2.2) |
| Without seed 0 (GEPA / GEPA+Merge) | −1.7 / −2.8 | −3.2 / +1.3 |
| Without the examples that failed in any of the 6 runs (GEPA / GEPA+Merge) | +0.5 / −1.1 | −2.5 / −0.8 |

- **HoVer:** no difference.
- **HotpotQA:** the E5-optimized programs are lower, the opposite of what prompts fitted to the retriever would give. Each gap shrinks or flips once its main confound is removed. GEPA's two programs were tested in different jobs: against each job's own Baseline the gap is −1.0. GEPA+Merge seed 0 lost 19 test answers: without seed 0 the gap is +1.3. The E5-optimized programs also failed more answers (26 and 32 of 900, against 7 and 8); without those examples the gaps are −2.5 and −0.8.
- The 95 % CIs only cover the choice of test examples. The spread between seeds is larger (GEPA+Merge optimized on E5 scores 55.7 to 68.3 on HotpotQA), and no 3-against-3 seed comparison comes near significance.
- **No consistent home advantage** (not a planned test). If prompts were fitted to their retriever, each program would do relatively better on the retriever it was optimized on. That crossed difference is +3.4 for HoVer GEPA (p 0.06), −0.1 for HoVer GEPA+Merge, −2.4 for HotpotQA GEPA and −4.3 for HotpotQA GEPA+Merge (−3.5 without seed 0). A negative value means the program does relatively better on the other retriever. The only hint of fitting: on BM25, HoVer's E5-optimized GEPA scores 2.9 points below the BM25-optimized one (p 0.03 before correction). But those two were tested in different jobs, a job shift of that size has been seen on BM25, and HotpotQA (−0.8) and GEPA+Merge (−1.0, +1.7) show nothing similar.

<!-- ### Retrieval: where the two benchmarks differ

| | HoVer (3 hops) | HotpotQA (2 hops) |
|---|---|---|
| Gold documents found by hop 1 (query = the claim or question, the same for every program), BM25 / E5 | 55.6 % / 56.6 % | 62.5 % / 73.0 % |
| All gold found, Baseline: BM25 / E5 same queries / E5 | 37.1 / 37.9 / 38.7 % | 55.2 / 68.5 / 67.2 % |
| All gold found, GEPA: BM25 / E5 same queries / E5 | 51.0 / 52.7 / 51.7 % | 67.5 / 73.8 / 76.7 % |
| GEPA's retrieval advantage over the Baseline: BM25 → same queries → E5 | +13.9 → +14.8 → +13.0 | +12.3 → +5.3 → +9.5 |
| Share of it kept: same queries / E5 | 106 % / 94 % | 43 % / 77 % |

- **HoVer:** E5 and BM25 start level, and GEPA's queries work as well on E5 as on BM25, whether replayed or generated live.
- **HotpotQA:** E5 is the stronger retriever (+10 points at hop 1). The Baseline profits most, which leaves less room for better queries. Replayed, GEPA's queries keep only 43 % of their retrieval advantage. Running on E5, where the program writes its hop-2 query after seeing E5's hop-1 passages, it keeps 77 %. HotpotQA's score gain also comes mostly from the answering step: MIPROv2 gains +19.6 points of exact match with +3.8 points of retrieval. That is why 88 % of GEPA's score gain is kept.
- **Query style differs by benchmark:**
  - HoVer: GEPA's queries are long (hop 3: 50 words and 6 named entities, against the Baseline's 25 and 3). On queries over 35 words BM25 has a slight edge (E5 finds 0.03 fewer gold documents per query).
  - HotpotQA: GEPA's queries are short (17 words, like the Baseline's), and E5 helps them slightly less than the Baseline's (+0.08 against +0.14 gold documents per query).

  Both effects are small next to the gains. -->

## How far to trust it

- **Stages 1–4.** The replays match Table 1 exactly (24 of 24 runs; we dropped 13 of 7,200 examples that DSPy had run twice). The server answered every request in both evaluation jobs. Failed answers: 2 of 3,000 on HoVer and 15 of 3,000 on HotpotQA (cut off at the token limit). The Baseline rerun on BM25 landed inside Table 1's range ± 2.8 points.
- **Stage 5 ran like Table 1, with two recorded differences.** There was no MIPROv2 run on E5 whose cache the GEPA runs could start from, so each run made its own first validation pass; and E5 search is approximate. Every run used its full budget (HoVer 7,054–7,356 metric calls for 7,051, HotpotQA 6,875–7,175 for 6,871; Table 1 went over by 0.4–4.1 %). Every one of their 14,000–23,000 searches per run went to E5, and every BM25 evaluation searched only BM25.
- **Lost requests (†).** In stage 5 the client lost 175 requests to connection resets (147 during optimization, 28 in test passes), against 10 in Table 1's 12 GEPA and GEPA+Merge runs on these benchmarks. The server answered every request it received and had no timeouts; the cause is not established. A lost test request counts as a wrong answer, as in Table 1: HotpotQA GEPA+Merge seed 0 lost 19 (its 55.7 could be up to 6.3 points too low), three other runs lost 2–4. All runs count, marked †, as planned.
- **Job effect.** The same Baseline on E5 scored 2.1 points higher (HoVer) and 2.2 points lower (HotpotQA) in the stage 5 jobs than in the stage 2 and 4 jobs. That is within sampling noise (p 0.17 and 0.07) but as large as the differences tested, and HoVer's seed 1 job (+4.7) fell outside the range fixed in advance. Each gain is therefore taken against its own job's Baseline. Pooling all six E5 Baselines moves the shares kept by up to 12 percentage points without changing any conclusion (e.g. GEPA from BM25 to E5: 86 % on HoVer, 93 % on HotpotQA).
- **Failed answers in stage 5:** 0–4 per run on HoVer. On HotpotQA the E5-optimized GEPA programs fail more often on both retrievers (26 of 900 on E5 and 21 on BM25, against 7 for the BM25-optimized programs on E5), mostly format failures. They count as wrong, as in Table 1.
- The stage 5 job logs flag "uncommitted changes": the only uncommitted file was this extension's plan; the code was commit `385adb5`.

## Limits

- One dense retriever (E5-base-v2), one LLM (Qwen3-8B), 3 seeds per program. Differences below about 3 points cannot be resolved (the power for a 3-point difference was 17–35 %, worked out before stage 5).
- "Not significant" is not "no effect". An equivalence test would need a larger test set (see below).
- MIPROv2, the control, was only optimized on BM25.
- The cells come from different jobs. The job effect is measured on E5 (a Baseline in every job), not removed, and on BM25 stage 5 has no Baseline of its own.

## Ideas not run

The compute budget (account `gpuuva090`) ends on 2026-12-18. Nothing below was run.

| Idea | What it adds | Cost |
|---|---|---|
| Re-score the 28 lost test answers | Removes the † from 4 stage 5 runs. Each run's own DSPy cache answers every other example, so only the lost ones reach the server | ~30 SBU (one short GPU job); needs the runs' DSPy caches (1.1 GB, kept outside git) |
| Larger held-out test set | An equivalence test (±25 % of the gain), with every cell in the same jobs | ~2,200 SBU |
| MIPROv2 optimized on E5 (HoVer, 2 seeds) | The same 2×2 for the control. MIPROv2 also picks few-shot examples that carry retrieved passages, so it may be more retriever-specific than GEPA | ~4,300 SBU |
| Exact search, BM25 + E5 fusion (Reciprocal Rank Fusion), rank metrics | The effect of approximate search; a third, stronger retriever on HoVer | ~10–24 SBU on CPUs; fusion with the LLM in the loop ~340 SBU |
| SPLADE | Learned sparse retrieval as a third retriever | an index + ~365 SBU per benchmark |

## Files

- Analysis: `analysis/retriever_transfer.py` (stages 1–4) and `analysis/retriever_transfer_2x2.py` (stage 5), with outputs `analysis/outputs/retriever_transfer/<bench>_report.md` and `<bench>_2x2.md`; figures R1 and R2 in `analysis/outputs/retriever_transfer/figures/`.
- Data: evaluations in `results/retriever_transfer/<bench>/`, the stage 5 runs in `results/retriever_transfer/stage5_runs/` with their job checks in `results/checks/<job>.md`. Server request logs and the DSPy caches stay on Snellius.
- The plan (pre-registration, the checks C1–C19 that the scripts cite, the SBU ledger) was removed when the work ended. It is in git history: `git log -- Retriever_Extension_Plan.md`.
