# Cost in tokens (plan 2.17 part A)

30 Table 1 optimizer jobs (H100), Qwen3-8B tokenizer; tokens = input + output; optimization = writing + train + validation.

## Checks

| job | bench | seed | optimizer | (a) output vs server log | (b) unmatched share | (c) reflection = proposer log | (d) requests <= calls x modules |
|---|---|---|---|---|---|---|---|
| 29014355 | AIME | 0 | gepa | -0.223 % ok | 0.00 % ok | 167 / 169 FAIL | 4330 / 3198 FAIL |
| 29030593 | AIME | 1 | gepa | -0.011 % ok | 0.00 % ok | 216 / 217 FAIL | 4392 / 3267 FAIL |
| 29030597 | AIME | 2 | gepa | -0.011 % ok | 0.00 % ok | 212 / 213 FAIL | 4254 / 3143 FAIL |
| 29015016 | HotpotQA | 0 | gepa | -0.003 % ok | 0.00 % ok | 131 / 131 ok | 29056 / 55928 ok |
| 29030578 | HotpotQA | 1 | gepa | -0.003 % ok | 0.00 % ok | 147 / 147 ok | 30423 / 56592 ok |
| 29030583 | HotpotQA | 2 | gepa | -0.003 % ok | 0.00 % ok | 206 / 206 ok | 30688 / 57140 ok |
| 28994883 | IFBench | 0 | gepa | -0.002 % ok | 0.00 % ok | 74 / 74 ok | 10809 / 14594 ok |
| 29014525 | IFBench | 1 | gepa | -0.004 % ok | 0.00 % ok | 64 / 64 ok | 9976 / 14548 ok |
| 29114238 | IFBench | 2 | gepa | -3.116 % FAIL | 0.00 % ok | 73 / 73 ok | 9848 / 15280 ok |
| 29003749 | LiveBench | 0 | gepa | -0.006 % ok | 0.00 % ok | 73 / 73 ok | 3798 / 3538 FAIL |
| 29014519 | LiveBench | 1 | gepa | -0.004 % ok | 0.00 % ok | 57 / 57 ok | 3678 / 3351 FAIL |
| 29014522 | LiveBench | 2 | gepa | -0.005 % ok | 0.00 % ok | 64 / 64 ok | 3723 / 3360 FAIL |
| 29015028 | HoVer | 0 | gepa | -0.003 % ok | 0.30 % ok | 207 / 207 ok | 33836 / 58460 ok |
| 29030587 | HoVer | 1 | gepa | -0.003 % ok | 0.00 % ok | 173 / 173 ok | 32990 / 57560 ok |
| 29030590 | HoVer | 2 | gepa | -0.003 % ok | 0.28 % ok | 205 / 205 ok | 32369 / 58352 ok |
| 28994833 | AIME | 0 | mipro | -0.011 % ok | 0.00 % ok | - | 1253 / 870 FAIL |
| 29014358 | AIME | 1 | mipro | -0.014 % ok | 0.00 % ok | - | 1164 / 969 FAIL |
| 29014360 | AIME | 2 | mipro | -0.010 % ok | 0.00 % ok | - | 1231 / 903 FAIL |
| 29015003 | HotpotQA | 0 | mipro | -0.003 % ok | 0.00 % ok | - | 22590 / 27128 ok |
| 29015005 | HotpotQA | 1 | mipro | -0.003 % ok | 0.00 % ok | - | 22761 / 27324 ok |
| 29015007 | HotpotQA | 2 | mipro | -0.004 % ok | 0.00 % ok | - | 23032 / 27476 ok |
| 28994839 | IFBench | 0 | mipro | -0.002 % ok | 0.00 % ok | - | 5675 / 7082 ok |
| 28995008 | IFBench | 1 | mipro | -0.003 % ok | 0.00 % ok | - | 6586 / 7156 ok |
| 29114232 | IFBench | 2 | mipro | -0.004 % ok | 0.00 % ok | - | 5991 / 7178 ok |
| 28994837 | LiveBench | 0 | mipro | -0.005 % ok | 0.00 % ok | - | 1545 / 1653 ok |
| 28995006 | LiveBench | 1 | mipro | -0.517 % ok | 0.00 % ok | - | 1566 / 1656 ok |
| 28995016 | LiveBench | 2 | mipro | -0.006 % ok | 0.00 % ok | - | 1562 / 1592 ok |
| 29015009 | HoVer | 0 | mipro | -0.003 % ok | 0.34 % ok | - | 23995 / 27520 ok |
| 29015012 | HoVer | 1 | mipro | -0.003 % ok | 0.00 % ok | - | 23256 / 27696 ok |
| 29015014 | HoVer | 2 | mipro | -0.003 % ok | 0.34 % ok | - | 22019 / 27724 ok |

## T1: where GEPA's optimization tokens go (share per job)

| bench | seed | writing | train | validation | validation share of metric calls | validation share of requests |
|---|---|---|---|---|---|---|
| AIME | 0 | 2.9 % | 34.6 % | 62.5 % | 63.8 % | 62.9 % |
| AIME | 1 | 3.9 % | 43.2 % | 52.8 % | 53.9 % | 54.0 % |
| AIME | 2 | 3.9 % | 44.0 % | 52.1 % | 57.2 % | 54.7 % |
| HotpotQA | 0 | 1.2 % | 8.6 % | 90.2 % | 93.6 % | 90.6 % |
| HotpotQA | 1 | 1.3 % | 8.4 % | 90.4 % | 93.0 % | 90.6 % |
| HotpotQA | 2 | 1.9 % | 11.6 % | 86.6 % | 90.4 % | 87.4 % |
| IFBench | 0 | 0.9 % | 12.6 % | 86.5 % | 91.4 % | 89.7 % |
| IFBench | 1 | 1.0 % | 6.2 % | 92.8 % | 93.8 % | 92.2 % |
| IFBench | 2 | 1.1 % | 10.3 % | 88.7 % | 92.5 % | 89.6 % |
| LiveBench | 0 | 1.9 % | 18.1 % | 79.9 % | 86.3 % | 83.2 % |
| LiveBench | 1 | 1.5 % | 15.2 % | 83.3 % | 89.0 % | 86.2 % |
| LiveBench | 2 | 1.6 % | 15.0 % | 83.4 % | 87.5 % | 85.0 % |
| HoVer | 0 | 1.4 % | 10.4 % | 88.2 % | 90.6 % | 88.7 % |
| HoVer | 1 | 1.1 % | 7.8 % | 91.2 % | 92.0 % | 91.1 % |
| HoVer | 2 | 1.4 % | 10.4 % | 88.2 % | 90.5 % | 88.6 % |

Validation share of all optimization tokens: mean 81.1 % over 15 jobs (range 52.1 to 92.8 %); plan 2.15 Q1: 89 % of metric calls.

## T2: GEPA-family run (pair job / 2) against MIPROv2, optimization tokens (millions)

| bench | GEPA run input | GEPA run output | MIPROv2 input | MIPROv2 output | GEPA / MIPROv2 (all) | GEPA / MIPROv2 (output) |
|---|---|---|---|---|---|---|
| HotpotQA | 16.60 | 8.09 | 44.56 | 11.53 | 0.44 | 0.70 |
| HoVer | 17.62 | 10.81 | 52.90 | 13.25 | 0.43 | 0.82 |
| IFBench | 5.09 | 6.78 | 12.07 | 6.86 | 0.63 | 0.99 |
| AIME | 2.97 | 20.32 | 2.02 | 11.18 | 1.76 | 1.82 |
| LiveBench | 2.25 | 5.70 | 3.67 | 4.89 | 0.93 | 1.17 |

Per seed: HotpotQA s0 0.46; HotpotQA s1 0.51; HotpotQA s2 0.37; HoVer s0 0.44; HoVer s1 0.51; HoVer s2 0.36; IFBench s0 0.81; IFBench s1 0.76; IFBench s2 0.43; AIME s0 1.69; AIME s1 1.94; AIME s2 1.67; LiveBench s0 0.91; LiveBench s1 0.88; LiveBench s2 0.99

## T3: thinking share of output tokens (pooled)

| optimizer | phase | output tokens (M) | thinking share |
|---|---|---|---|
| gepa | writing | 2.32 | 44.7 % |
| gepa | train | 73.19 | 89.3 % |
| gepa | val | 234.67 | 74.6 % |
| gepa | test | 21.85 | 67.6 % |
| mipro | writing | 0.58 | 76.4 % |
| mipro | train | 5.46 | 91.4 % |
| mipro | val | 137.07 | 75.8 % |
| mipro | test | 10.25 | 78.1 % |

## T4: share of the program's module calls that reached the server (the rest came from the DSPy cache)

| job | bench | seed | optimizer | share |
|---|---|---|---|---|
| 29014355 | AIME | 0 | gepa | 135.4 % |
| 29030593 | AIME | 1 | gepa | 134.4 % |
| 29030597 | AIME | 2 | gepa | 135.3 % |
| 29015016 | HotpotQA | 0 | gepa | 52.0 % |
| 29030578 | HotpotQA | 1 | gepa | 53.8 % |
| 29030583 | HotpotQA | 2 | gepa | 53.7 % |
| 28994883 | IFBench | 0 | gepa | 74.1 % |
| 29014525 | IFBench | 1 | gepa | 68.6 % |
| 29114238 | IFBench | 2 | gepa | 64.5 % |
| 29003749 | LiveBench | 0 | gepa | 107.3 % |
| 29014519 | LiveBench | 1 | gepa | 109.8 % |
| 29014522 | LiveBench | 2 | gepa | 110.8 % |
| 29015028 | HoVer | 0 | gepa | 57.9 % |
| 29030587 | HoVer | 1 | gepa | 57.3 % |
| 29030590 | HoVer | 2 | gepa | 55.5 % |
| 28994833 | AIME | 0 | mipro | 144.0 % |
| 29014358 | AIME | 1 | mipro | 120.1 % |
| 29014360 | AIME | 2 | mipro | 136.3 % |
| 29015003 | HotpotQA | 0 | mipro | 83.3 % |
| 29015005 | HotpotQA | 1 | mipro | 83.3 % |
| 29015007 | HotpotQA | 2 | mipro | 83.8 % |
| 28994839 | IFBench | 0 | mipro | 80.1 % |
| 28995008 | IFBench | 1 | mipro | 92.0 % |
| 29114232 | IFBench | 2 | mipro | 83.5 % |
| 28994837 | LiveBench | 0 | mipro | 93.5 % |
| 28995006 | LiveBench | 1 | mipro | 94.6 % |
| 28995016 | LiveBench | 2 | mipro | 98.1 % |
| 29015009 | HoVer | 0 | mipro | 87.2 % |
| 29015012 | HoVer | 1 | mipro | 84.0 % |
| 29015014 | HoVer | 2 | mipro | 79.4 % |

## T5: tokens of one test question with the optimized program (mean over seeds)

| bench | optimizer | input tokens | output tokens | seeds where < 95 % of test calls reached the server (lower bound) |
|---|---|---|---|---|
| HotpotQA | gepa | 3783 | 1976 | 3 of 3 |
| HotpotQA | mipro | 8657 | 1957 | 0 of 3 |
| HoVer | gepa | 4516 | 2641 | 2 of 3 |
| HoVer | mipro | 13048 | 2346 | 0 of 3 |
| IFBench | gepa | 2652 | 4309 | 0 of 3 |
| IFBench | mipro | 2701 | 3526 | 0 of 3 |
| AIME | gepa | 645 | 5709 | 3 of 3 |
| AIME | mipro | 931 | 6418 | 3 of 3 |
| LiveBench | gepa | 1240 | 3383 | 1 of 3 |
| LiveBench | mipro | 2233 | 4032 | 0 of 3 |

Failed checks: {"29014355": ["c", "d"], "29030593": ["c", "d"], "29030597": ["c", "d"], "29114238": ["a"], "29003749": ["d"], "29014519": ["d"], "29014522": ["d"], "28994833": ["d"], "29014358": ["d"], "29014360": ["d"]}

