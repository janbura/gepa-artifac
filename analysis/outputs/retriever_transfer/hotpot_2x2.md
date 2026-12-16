# Retriever transfer, stage 5 (the 2×2) on HotpotQA

Unit = one test example (300); a cell = the per-example mean over its 3 evaluations; failed examples score 0. Gains are taken against the Baseline of the same job. Written by `analysis/retriever_transfer_2x2.py`.

## 1. Scores (test set, %)

| program | optimized on | tested on | seed 0 / 1 / 2 (Baseline: 3 repeats) | mean ± SD | failed examples |
|---|---|---|---|---|---|
| Baseline | – | BM25 (Table 1) | 39.33 / 38.00 / 39.00 | 38.78 ± 0.69 | 0 / 0 / 1 |
| Baseline | – | E5, stage 2 job (r1–r3) | 46.00 / 43.33 / 43.67 | 44.33 ± 1.45 | 1 / 2 / 2 |
| Baseline | – | E5, stage 5 jobs (r4–r6) | 42.00 / 41.00 / 43.33 | 42.11 ± 1.17 | 1 / 4 / 3 |
| GEPA | BM25 | BM25 (home) | 62.33 / 57.33 / 61.67 | 60.44 ± 2.71 | 1 / 0 / 6 |
| GEPA | BM25 | E5 | 64.67 / 59.33 / 66.33 | 63.44 ± 3.66 | 1 / 2 / 4 |
| GEPA | E5 | E5 (home) | 61.33 / 59.33 / 60.00 | 60.22 ± 1.02 | 3 / 17 / 6 |
| GEPA | E5 | BM25 | 61.00 / 58.67 / 59.33 | 59.67 ± 1.20 | 6 / 5 / 10 |
| GEPA+Merge | BM25 | BM25 (home) | 60.67 / 55.00 / 57.00 | 57.56 ± 2.87 | 1 / 1 / 6 |
| GEPA+Merge | BM25 | E5 | 66.33 / 63.00 / 65.33 | 64.89 ± 1.71 | 4 / 0 / 4 |
| GEPA+Merge | E5 | E5 (home) | 55.67 / 62.67 / 68.33 | 62.22 ± 6.35 | 21 / 7 / 4 |
| GEPA+Merge | E5 | BM25 | 56.00 / 61.00 / 60.67 | 59.22 ± 2.80 | 3 / 2 / 3 |
| MIPROv2 | BM25 | BM25 (home) | 56.33 / 60.33 / 58.33 | 58.33 ± 2.00 | 1 / 0 / 1 |
| MIPROv2 | BM25 | E5 | 61.67 / 62.33 / 62.33 | 62.11 ± 0.38 | 0 / 1 / 1 |

## 2. Job effect: the same Baseline on E5, stage 5 jobs (r4–r6) − stage 2 job (r1–r3)

-2.22 (-4.56 to -0.00), p 0.0720; 3 against 3 repeats: p 0.20. Per repeat, against the mean of r1–r3: r4 -2.33 (-5.89 to +1.00); r5 -3.33 (-6.78 to +0.22); r6 -1.00 (-4.11 to +2.11).

## 3. Pre-registered tests (points; Holm over these 4)

| test | mean (95 % CI) | p | p (Holm) | seed level: 3 against 3 |
|---|---|---|---|---|
| GEPA: on E5, optimized on E5 − optimized on BM25 | -3.22 (-5.78 to -0.78) | 0.0130 | 0.0520 | 60.22 against 63.44, p 0.40 |
| GEPA+Merge: on E5, optimized on E5 − optimized on BM25 | -2.67 (-5.33 to -0.11) | 0.0619 | 0.1857 | 62.22 against 64.89, p 0.60 |
| GEPA optimized on E5: gain on BM25 − gain on E5 | +2.78 (-1.00 to +6.67) | 0.1735 | 0.3470 | – |
| GEPA+Merge optimized on E5: gain on BM25 − gain on E5 | +0.33 (-3.44 to +4.22) | 0.9092 | 0.9092 | – |

## 4. Share of the gain kept on the other retriever (gain away / gain at home)

| program | optimized on | gain at home | gain away | kept (95 % CI) | gain away − gain at home | kept, pooled E5 Baselines r1–r6 |
|---|---|---|---|---|---|---|
| GEPA+Merge | BM25 | +18.78 | +22.78 | 121 % (102–146 %) | +4.00 (+0.33 to +7.67), p 0.0399 | 115 % |
| GEPA | E5 | +18.11 | +20.89 | 115 % (95–143 %) | +2.78 (-1.00 to +6.67), p 0.1735 | 123 % |
| GEPA+Merge | E5 | +20.11 | +20.44 | 102 % (84–124 %) | +0.33 (-3.44 to +4.22), p 0.9092 | 108 % |

The E5-optimized rows compare a stage 5 evaluation on BM25 with Table 1's Baseline (other jobs; stage 5 ran no Baseline on BM25). The BM25 Baseline moved by -1.78 (HoVer), +2.56 (HotpotQA) between Table 1 and the stage 2/4 jobs. With the gain on BM25 moved by ±2.56, they keep: GEPA 101–129 %; GEPA+Merge 89–114 %.

Stage 3 rows (own job r1–r3) are in the stage 3 report; with the pooled E5 Baselines GEPA keeps 93 % and MIPROv2 97 %.

## 5. Sensitivity checks (not pre-registered; raw p)

Comparisons on BM25 pair a stage 5 evaluation with a Table 1 run (different jobs, see the BM25 job shift above).

- GEPA primary, each arm against its own job's Baseline: -1.00 (-4.33 to +2.22), p 0.6059
- GEPA: on BM25, optimized on E5 − optimized on BM25: -0.78 (-3.56 to +2.00), p 0.6349
- GEPA: home advantage, (E5-opt − BM25-opt on E5) − (E5-opt − BM25-opt on BM25): -2.44 (-5.78 to +0.89), p 0.1712
- GEPA primary without the 29 examples that failed in any of its 6 evaluations: -2.46
- GEPA primary without seed 0 in both arms: -3.17 (-6.33 to +0.00), p 0.0643
- GEPA+Merge: on BM25, optimized on E5 − optimized on BM25: +1.67 (-1.00 to +4.33), p 0.2612
- GEPA+Merge: home advantage, (E5-opt − BM25-opt on E5) − (E5-opt − BM25-opt on BM25): -4.33 (-7.78 to -1.11), p 0.0118
- GEPA+Merge primary without the 37 examples that failed in any of its 6 evaluations: -0.76
- GEPA+Merge primary without seed 0 in both arms: +1.33 (-2.00 to +4.50), p 0.4957
- GEPA optimized on E5, seed 1 (59.33): upper bound with its 17 failed examples counted correct: 65.00
- GEPA+Merge optimized on E5, seed 0 (55.67): upper bound with its 21 failed examples counted correct: 62.67
