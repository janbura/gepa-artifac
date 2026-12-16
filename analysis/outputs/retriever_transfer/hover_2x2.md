# Retriever transfer, stage 5 (the 2×2) on HoVer

Unit = one test example (300); a cell = the per-example mean over its 3 evaluations; failed examples score 0. Gains are taken against the Baseline of the same job. Written by `analysis/retriever_transfer_2x2.py`.

## 1. Scores (test set, %)

| program | optimized on | tested on | seed 0 / 1 / 2 (Baseline: 3 repeats) | mean ± SD | failed examples |
|---|---|---|---|---|---|
| Baseline | – | BM25 (Table 1) | 38.33 / 35.33 / 37.67 | 37.11 ± 1.58 | 0 / 0 / 0 |
| Baseline | – | E5, stage 2 job (r1–r3) | 37.67 / 40.00 / 38.33 | 38.67 ± 1.20 | 0 / 0 / 0 |
| Baseline | – | E5, stage 5 jobs (r4–r6) | 40.00 / 43.33 / 39.00 | 40.78 ± 2.27 | 1 / 0 / 0 |
| GEPA | BM25 | BM25 (home) | 48.67 / 51.00 / 53.33 | 51.00 ± 2.33 | 0 / 0 / 0 |
| GEPA | BM25 | E5 | 48.00 / 53.67 / 53.33 | 51.67 ± 3.18 | 0 / 1 / 0 |
| GEPA | E5 | E5 (home) | 53.00 / 52.67 / 51.00 | 52.22 ± 1.07 | 2 / 0 / 4 |
| GEPA | E5 | BM25 | 49.00 / 45.67 / 49.67 | 48.11 ± 2.14 | 0 / 2 / 0 |
| GEPA+Merge | BM25 | BM25 (home) | 48.67 / 51.00 / 51.33 | 50.33 ± 1.45 | 0 / 0 / 0 |
| GEPA+Merge | BM25 | E5 | 51.00 / 55.33 / 51.67 | 52.67 ± 2.33 | 0 / 0 / 0 |
| GEPA+Merge | E5 | E5 (home) | 53.33 / 49.33 / 52.00 | 51.56 ± 2.04 | 0 / 0 / 0 |
| GEPA+Merge | E5 | BM25 | 53.00 / 46.00 / 49.00 | 49.33 ± 3.51 | 0 / 1 / 0 |
| MIPROv2 | BM25 | BM25 (home) | 42.33 / 48.67 / 46.33 | 45.78 ± 3.20 | 0 / 0 / 0 |
| MIPROv2 | BM25 | E5 | 47.67 / 51.33 / 48.67 | 49.22 ± 1.90 | 0 / 0 / 1 |

## 2. Job effect: the same Baseline on E5, stage 5 jobs (r4–r6) − stage 2 job (r1–r3)

+2.11 (-0.78 to +5.00), p 0.1685; 3 against 3 repeats: p 0.30. Per repeat, against the mean of r1–r3: r4 +1.33 (-2.44 to +5.22); r5 +4.67 (+0.67 to +8.78); r6 +0.33 (-3.89 to +4.78).

## 3. Pre-registered tests (points; Holm over these 4)

| test | mean (95 % CI) | p | p (Holm) | seed level: 3 against 3 |
|---|---|---|---|---|
| GEPA: on E5, optimized on E5 − optimized on BM25 | +0.56 (-2.22 to +3.33) | 0.7489 | 1.0000 | 52.22 against 51.67, p 1.00 |
| GEPA+Merge: on E5, optimized on E5 − optimized on BM25 | -1.11 (-3.89 to +1.67) | 0.4725 | 1.0000 | 51.56 against 52.67, p 0.70 |
| GEPA optimized on E5: gain on BM25 − gain on E5 | -0.44 (-4.89 to +3.89) | 0.8841 | 1.0000 | – |
| GEPA+Merge optimized on E5: gain on BM25 − gain on E5 | +1.44 (-3.11 to +6.00) | 0.5672 | 1.0000 | – |

## 4. Share of the gain kept on the other retriever (gain away / gain at home)

| program | optimized on | gain at home | gain away | kept (95 % CI) | gain away − gain at home | kept, pooled E5 Baselines r1–r6 |
|---|---|---|---|---|---|---|
| GEPA+Merge | BM25 | +13.22 | +11.89 | 90 % (61–129 %) | -1.33 (-5.89 to +3.11), p 0.6029 | 98 % |
| GEPA | E5 | +11.44 | +11.00 | 96 % (64–143 %) | -0.44 (-4.89 to +3.89), p 0.8841 | 88 % |
| GEPA+Merge | E5 | +10.78 | +12.22 | 113 % (76–172 %) | +1.44 (-3.11 to +6.00), p 0.5672 | 103 % |

The E5-optimized rows compare a stage 5 evaluation on BM25 with Table 1's Baseline (other jobs; stage 5 ran no Baseline on BM25). The BM25 Baseline moved by -1.78 (HoVer), +2.56 (HotpotQA) between Table 1 and the stage 2/4 jobs. With the gain on BM25 moved by ±2.56, they keep: GEPA 74–118 %; GEPA+Merge 90–137 %.

Stage 3 rows (own job r1–r3) are in the stage 3 report; with the pooled E5 Baselines GEPA keeps 86 % and MIPROv2 110 %.

## 5. Sensitivity checks (not pre-registered; raw p)

Comparisons on BM25 pair a stage 5 evaluation with a Table 1 run (different jobs, see the BM25 job shift above).

- GEPA primary, each arm against its own job's Baseline: -1.56 (-5.44 to +2.33), p 0.4625
- GEPA: on BM25, optimized on E5 − optimized on BM25: -2.89 (-5.33 to -0.44), p 0.0250
- GEPA: home advantage, (E5-opt − BM25-opt on E5) − (E5-opt − BM25-opt on BM25): +3.44 (-0.00 to +6.89), p 0.0608
- GEPA primary without the 7 examples that failed in any of its 6 evaluations: +0.46
- GEPA primary without seed 0 in both arms: -1.67 (-5.00 to +1.67), p 0.3859
- GEPA+Merge: on BM25, optimized on E5 − optimized on BM25: -1.00 (-3.56 to +1.56), p 0.4931
- GEPA+Merge: home advantage, (E5-opt − BM25-opt on E5) − (E5-opt − BM25-opt on BM25): -0.11 (-3.89 to +3.67), p 1.0000
- GEPA+Merge primary without the 0 examples that failed in any of its 6 evaluations: -1.11
- GEPA+Merge primary without seed 0 in both arms: -2.83 (-6.17 to +0.50), p 0.1153
