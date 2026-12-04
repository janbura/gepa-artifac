# Gain and cost on all five benchmarks (plan 2.17 part C)

Checks: all 60 runs rebuild to their reported score (largest gap 0.0047 points); HotpotQA exact match recomputed = logged score for all 3582 logged answers.

## C1: HotpotQA, right content or right form?

| program | EM | F1 | gold answer inside the answer | words, mean (median) |
|---|---|---|---|---|
| Baseline | 38.78 | 49.61 | 62.00 | 8.5 (4) |
| MIPROv2 | 58.33 | 66.05 | 65.33 | 4.2 (2) |
| GEPA | 60.44 | 69.12 | 69.11 | 3.1 (2) |
| GEPA+Merge | 57.56 | 64.89 | 62.56 | 2.7 (2) |

From the Baseline run to the method's run of the same seed (300 examples x 3 seeds):

| method | wrong -> right | of which format fixes | content fixes | right -> wrong | format share | reading |
|---|---|---|---|---|---|---|
| MIPROv2 | 221 | 145 | 76 | 45 | 0.656 | mostly answer format |
| GEPA | 226 | 139 | 87 | 31 | 0.615 | mostly answer format |
| GEPA+Merge | 191 | 142 | 49 | 22 | 0.743 | mostly answer format |

Format fix = the Baseline answer of that seed already contained the gold answer. Reading fixed in plan 2.17 (as B1): format share >= 0.5 means mostly answer format.

## C2: what each gain is made of

Units and seed means as in plan 2.13 (AIME: a problem, the mean of its 5 tries). Won = points from units that got better, lost = points from units that got worse; won + lost = the difference in Table 1.

| benchmark | method | difference | won | lost | units better / worse (of n) |
|---|---|---|---|---|---|
| HotpotQA | MIPROv2 | +19.56 | +22.78 | -3.22 | 107 / 22 (300) |
| HotpotQA | GEPA | +21.67 | +24.00 | -2.33 | 112 / 16 (300) |
| HotpotQA | GEPA+Merge | +18.78 | +20.44 | -1.67 | 102 / 11 (300) |
| HoVer | MIPROv2 | +8.67 | +12.22 | -3.56 | 79 / 29 (300) |
| HoVer | GEPA | +13.89 | +15.67 | -1.78 | 99 / 13 (300) |
| HoVer | GEPA+Merge | +13.22 | +15.78 | -2.56 | 95 / 19 (300) |
| IFBench | MIPROv2 | +4.65 | +10.49 | -5.84 | 71 / 43 (294) |
| IFBench | GEPA | -1.64 | +7.99 | -9.64 | 60 / 61 (294) |
| IFBench | GEPA+Merge | +0.45 | +9.47 | -9.01 | 63 / 66 (294) |
| AIME | MIPROv2 | +6.44 | +10.22 | -3.78 | 11 / 6 (30) |
| AIME | GEPA | +6.89 | +10.22 | -3.33 | 12 / 6 (30) |
| AIME | GEPA+Merge | +5.56 | +8.89 | -3.33 | 9 / 6 (30) |
| LiveBench | MIPROv2 | -2.58 | +5.17 | -7.75 | 25 / 30 (126) |
| LiveBench | GEPA | -1.56 | +6.70 | -8.26 | 24 / 33 (126) |
| LiveBench | GEPA+Merge | -1.21 | +7.60 | -8.81 | 35 / 31 (126) |

Usable answers: an example (AIME: a try) with a line in the test log; without one the program raised and the example scores 0. u = usable share, a = mean score of the usable answers (means over 3 seeds), score = u x a. The difference to the Baseline = usable part (u1 - u0)(a0 + a1)/2 + answer part (a1 - a0)(u0 + u1)/2.

| benchmark | method | not usable (%) | score of usable answers | difference | usable part | answer part |
|---|---|---|---|---|---|---|
| HotpotQA | Baseline | 0.1 | 38.82 | | | |
| HotpotQA | MIPROv2 | 0.2 | 58.46 | +19.56 | -0.05 | +19.61 |
| HotpotQA | GEPA | 0.8 | 60.92 | +21.67 | -0.33 | +22.00 |
| HotpotQA | GEPA+Merge | 0.9 | 58.07 | +18.78 | -0.38 | +19.15 |
| HoVer | Baseline | 0.0 | 37.11 | | | |
| HoVer | MIPROv2 | 0.0 | 45.78 | +8.67 | +0.00 | +8.67 |
| HoVer | GEPA | 0.0 | 51.00 | +13.89 | +0.00 | +13.89 |
| HoVer | GEPA+Merge | 0.0 | 50.33 | +13.22 | +0.00 | +13.22 |
| IFBench | Baseline | 8.2 | 37.72 | | | |
| IFBench | MIPROv2 | 7.4 | 42.41 | +4.65 | +0.32 | +4.33 |
| IFBench | GEPA | 7.0 | 35.49 | -1.64 | +0.41 | -2.06 |
| IFBench | GEPA+Merge | 9.3 | 38.69 | +0.45 | -0.43 | +0.89 |
| AIME | Baseline | 19.8 | 34.63 | | | |
| AIME | MIPROv2 | 27.3 | 47.09 | +6.44 | -3.09 | +9.53 |
| AIME | GEPA | 19.3 | 42.98 | +6.89 | +0.17 | +6.72 |
| AIME | GEPA+Merge | 16.7 | 40.00 | +5.56 | +1.16 | +4.39 |
| LiveBench | Baseline | 12.7 | 58.97 | | | |
| LiveBench | MIPROv2 | 10.3 | 54.52 | -2.58 | +1.35 | -3.93 |
| LiveBench | GEPA | 14.6 | 58.42 | -1.56 | -1.09 | -0.47 |
| LiveBench | GEPA+Merge | 9.5 | 55.56 | -1.21 | +1.82 | -3.03 |

Error messages in the Baseline run logs (only the test set runs there), by kind; failed = examples (AIME: tries) without a line in the test log:

| benchmark | seed | failed | error blocks by kind |
|---|---|---|---|
| HotpotQA | 0 | 0 |  |
| HotpotQA | 1 | 0 | an output field is missing (Expected ... but got ...): 1 |
| HotpotQA | 2 | 1 | an output field is missing (Expected ... but got ...): 3 |
| HoVer | 0 | 0 |  |
| HoVer | 1 | 0 |  |
| HoVer | 2 | 0 |  |
| IFBench | 0 | 23 | an output field is missing (Expected ... but got ...): 23 |
| IFBench | 1 | 23 | an output field is missing (Expected ... but got ...): 24 |
| IFBench | 2 | 26 | an output field is missing (Expected ... but got ...): 26 |
| AIME | 0 | 40 | an output field is missing (Expected ... but got ...): 43 |
| AIME | 1 | 21 | an output field is missing (Expected ... but got ...): 24 |
| AIME | 2 | 28 | an output field is missing (Expected ... but got ...): 31 |
| LiveBench | 0 | 14 | an output field is missing (Expected ... but got ...): 17 |
| LiveBench | 1 | 15 | an output field is missing (Expected ... but got ...): 18 |
| LiveBench | 2 | 19 | an output field is missing (Expected ... but got ...): 24 |

## C3: gain against the optimization tokens of part A

Gain of a run = its test score - the mean of the 3 Baseline runs. Tokens: MIPROv2 run; a GEPA or GEPA+Merge run = its pair job / 2 (the two share one value).

| benchmark | method | gain per seed | mean gain | tokens per run (M), mean | points per million tokens |
|---|---|---|---|---|---|
| HotpotQA | MIPROv2 | +17.55, +21.55, +19.55 | +19.55 | 56.1 | +0.349 |
| HotpotQA | GEPA | +23.55, +18.55, +22.89 | +21.67 | 24.7 | +0.878 |
| HotpotQA | GEPA+Merge | +21.89, +16.22, +18.22 | +18.78 | 24.7 | +0.761 |
| HoVer | MIPROv2 | +5.22, +11.56, +9.22 | +8.67 | 66.2 | +0.131 |
| HoVer | GEPA | +11.56, +13.89, +16.22 | +13.89 | 28.4 | +0.489 |
| HoVer | GEPA+Merge | +11.56, +13.89, +14.22 | +13.22 | 28.4 | +0.465 |
| IFBench | MIPROv2 | +0.91, +6.87, +6.19 | +4.65 | 18.9 | +0.246 |
| IFBench | GEPA | -0.96, -3.34, -0.62 | -1.64 | 11.9 | -0.138 |
| IFBench | GEPA+Merge | +1.93, +2.10, -2.66 | +0.45 | 11.9 | +0.038 |
| AIME | MIPROv2 | +16.89, -1.78, +4.22 | +6.45 | 13.2 | +0.489 |
| AIME | GEPA | +6.89, +6.89, +6.89 | +6.89 | 23.3 | +0.296 |
| AIME | GEPA+Merge | -3.11, +8.22, +11.55 | +5.56 | 23.3 | +0.239 |
| LiveBench | MIPROv2 | -3.00, +0.68, -5.43 | -2.58 | 8.6 | -0.302 |
| LiveBench | GEPA | -0.57, -2.37, -1.75 | -1.56 | 7.9 | -0.197 |
| LiveBench | GEPA+Merge | +1.46, -8.85, +3.75 | -1.21 | 7.9 | -0.153 |
