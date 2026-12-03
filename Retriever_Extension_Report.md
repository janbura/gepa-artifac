# Retriever extension: are GEPA's gains BM25-specific?


## Question

HoVer and HotpotQA retrieve with BM25 over a fixed Wikipedia corpus (5.2 M abstracts).
GEPA only rewrites prompts, including the prompts that write the search queries, so part of its gain could come from queries fitted to BM25's keyword matching.
If so, the gain should shrink when BM25 is replaced by a dense retriever, which matches by meaning rather than by words.

## Bottom line

- **Most of GEPA's gain transfers to a dense retriever on both benchmarks.** With E5-base-v2 in place of BM25, the programs GEPA optimized on BM25 keep 94 % of their gain on HoVer and 88 % on HotpotQA. Neither drop is statistically significant.
- **Nothing here is specific to GEPA.** MIPROv2's programs, the control, keep 122 % and 91 %.
<!-- - **A moderate BM25-specific part cannot be ruled out.** The 95 % CIs reach down to 67 % kept on HoVer and 71 % on HotpotQA. -->
- **The benchmarks differ in the retriever, not in the conclusion.** On HoVer, E5 and BM25 retrieve equally well. On HotpotQA, E5 is clearly better, which narrows GEPA's retrieval advantage but hardly its score gain.

## What we did

- We took the saved Table 1 programs (Baseline, MIPROv2, GEPA; 3 seeds each, all optimized with BM25) and evaluated them with E5-base-v2 over the same corpus, on the same 300 test examples. There was no new optimization.
- **Gain** = **optimized program** − **Baseline**, both on the same retriever. The BM25 numbers are Table 1's. For the E5 numbers we evaluated each of the 6 optimized programs once and the Baseline 3 times.
- The main test is, per test example, the gain on E5 minus the gain on BM25: a bootstrap 95 % CI and a paired sign-flip test, Holm-corrected over the 5 tests per benchmark. "Share kept" = gain on E5 / gain on BM25.
- A second view isolates the retriever: Table 1's own generated queries, replayed from the LLM cache without an LLM and searched again with E5 ("same queries" below). Here the program cannot react to E5's passages; in the main evaluation it can.

## Results:

Scores in % on the 300 test examples, mean over the 3 seeds (Baseline: over 3 evaluations).

| | HoVer | HotpotQA |
|---|---|---|
| Score | all gold documents retrieved | exact match of the answer |
| Baseline, BM25 → E5 | 37.1 → 38.7 | 38.8 → 44.3 |
| MIPROv2, BM25 → E5 | 45.8 → 49.2 | 58.3 → 62.1 |
| GEPA, BM25 → E5 | 51.0 → 51.7 | 60.4 → 63.4 |
| **GEPA's gain, BM25 → E5** | **+13.9 → +13.0** | **+21.7 → +19.1** |
| GEPA's share kept (95 % CI) | 94 % (67–127 %) | 88 % (71–108 %) |
| Change of GEPA's gain (95 % CI; p, Holm) | −0.9 (−5.1 to +3.3; 0.77) | −2.6 (−6.7 to +1.7; 0.74) |
| MIPROv2's gain, BM25 → E5 | +8.7 → +10.6 | +19.6 → +17.8 |
| MIPROv2's share kept (95 % CI) | 122 % (80–193 %) | 91 % (70–116 %) |
| GEPA − MIPROv2 on E5 (p, Holm) | +2.4 (0.32) | +1.3 (0.81) |

- Both gains stay large on E5 (Holm p 0.0005 on both benchmarks), and GEPA and MIPROv2 stay level with each other, as in Table 1.
- On HotpotQA every program scores higher on E5. Part of this comes from the evaluation job, not the retriever: the Baseline rerun on BM25 in the same job scored 2.6 points above Table 1 (on HoVer, 1.8 below). The gains compare programs within one job and are not affected.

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

- **The replays match Table 1 exactly:** 24 of 24 runs. We dropped 13 of 7,200 examples that DSPy had run twice in Table 1 and that therefore cannot be replayed.
- **The E5 index is accurate:** the approximate search returns 97 % of exact search's top 10.
- **No requests were lost:** in both evaluation jobs the server answered every request.
- **Failed examples score 0, as in Table 1:** 2 of 3,000 on HoVer, and 15 of 3,000 on HotpotQA (answers cut off at the token limit).
- **The calibration passed on both benchmarks:** the Baseline rerun on BM25 landed inside Table 1's range ± 2.8 points.

**Limits.**
- One dense retriever (E5-base-v2), one LLM (Qwen3-8B), 3 seeds.
- We only tested programs optimized on BM25. Whether GEPA finds different or better prompts when it optimizes against E5 is not tested.
- GEPA+Merge appears only in the query replay, not in the E5 evaluations.


## Options for further spending

The question as posed is answered; more SBU would answer new questions.

| Option | Question it answers | Cost |
|---|---|---|
| GEPA optimized on E5, 3 seeds per benchmark | Does GEPA find different or better prompts when it optimizes against E5? | about **1,300 SBU per seed** and benchmark (GEPA and GEPA+Merge in one job), so about 7,800 for both benchmarks |
| One HoVer GEPA run on E5 with a reduced budget | A first look at the same question, compared with the BM25 run at the same number of metric calls | a fraction of one full run, set by the metric-call cap |
| SPLADE as a second retriever | Does the result hold for learned sparse retrieval? | **a SPLADE index, plus about 365 SBU per benchmark** for the evaluations (as for E5) |
| Multi-retriever GEPA variant | Prompts optimized against several retrievers at once | part of the full extension, about **21–23k SBU** in all |
