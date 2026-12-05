# MIPROv2's demos on GEPA's instructions (plan 2.18)

All six programs of a seed were scored on the 300 test examples with one shared, initially empty cache (in one job, or in two where the last section says so). Per example: mean over seeds 0 to 2, in points. Intervals: 95 % bootstrap over examples (10,000 resamples); p: paired sign-flip test (10,000 flips).

## Test scores (fresh; seeds 0 / 1 / 2, mean; Table 1 score of the same program in brackets)

| Task | B | G | M | G+D | B+D | M-D |
|---|---|---|---|---|---|---|
| HotpotQA | 40.0 / 39.0 / 38.7, **39.22** [38.78] | 62.3 / 57.0 / 60.0, **59.78** [60.44] | 54.7 / 57.3 / 59.3, **57.11** [58.33] | 66.3 / 58.7 / 62.3, **62.44** | 51.0 / 51.7 / 57.7, **53.45** | 43.7 / 44.0 / 16.7, **34.78** |
| HoVer | 37.0 / 36.0 / 33.7, **35.56** [37.11] | 48.3 / 47.3 / 50.7, **48.78** [51.00] | 45.7 / 46.7 / 47.0, **46.45** [45.78] | 45.0 / 50.0 / 51.3, **48.78** | 37.7 / 49.0 / 41.0, **42.56** | 47.7 / 47.3 / 48.7, **47.89** |

## Primary: (G+D) - G

| | mean | 95 % interval | p | Holm p |
|---|---|---|---|---|
| HotpotQA | +2.67 | +0.11 to +5.22 | 0.0466 | 0.1398 |
| HoVer | +0.00 | -2.56 to +2.56 | 1.0000 | 1.0000 |
| pooled (600 example-units) | +1.33 | -0.44 to +3.17 | 0.1716 | 0.3432 |

Gate for a GEPA-then-demo-search run: **not passed** (needs pooled >= +2.0 with an interval above zero, or >= +3.0 on one task with Holm p < 0.05).

## Descriptive contrasts (no correction)

| Contrast | HotpotQA | HoVer |
|---|---|---|
| (B+D) - B: the demos alone | +14.22 (+10.00 to +18.44) | +7.00 (+3.78 to +10.22) |
| M - (M-D): the demos inside MIPROv2 | +22.33 (+17.89 to +26.89) | -1.44 (-4.22 to +1.33) |
| (M-D) - B: MIPROv2's instructions alone | -4.44 (-7.33 to -1.44) | +12.33 (+9.00 to +15.78) |
| G - B: GEPA's instructions alone | +20.56 (+16.33 to +24.89) | +13.22 (+9.89 to +16.67) |
| (G+D) - M: hybrid against MIPROv2 | +5.33 (+2.78 to +7.89) | +2.33 (-0.33 to +5.00) |

## Test examples that raised (per seed 0 / 1 / 2)

| Task | B | G | M | G+D | B+D | M-D |
|---|---|---|---|---|---|---|
| HotpotQA | 0 / 2 / 4 | 3 / 2 / 4 | 0 / 3 / 0 | 4 / 0 / 1 | 1 / 2 / 0 | 2 / 10 / 4 |
| HoVer | 1 / 3 / 0 | 0 / 1 / 1 | 1 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 2 / 6 |

## Scorings that took two jobs on one cache (addendum of 2026-12-04 23:19)

Programs finished in the first job keep that record. Scored again from the cache in the second job, the same examples came out the same in: HotpotQA seed 0 B: 300 of 300; HotpotQA seed 0 G: 300 of 300; HotpotQA seed 0 M: 300 of 300; HotpotQA seed 0 G+D: 299 of 300; HotpotQA seed 0 B+D: 300 of 300; HotpotQA seed 1 B: 299 of 300; HotpotQA seed 1 G: 300 of 300; HotpotQA seed 1 M: 300 of 300; HotpotQA seed 1 G+D: 300 of 300; HotpotQA seed 2 B: 300 of 300; HotpotQA seed 2 G: 300 of 300; HotpotQA seed 2 M: 300 of 300; HotpotQA seed 2 G+D: 300 of 300; HoVer seed 0 B: 299 of 300; HoVer seed 0 G: 300 of 300; HoVer seed 0 M: 300 of 300; HoVer seed 0 G+D: 300 of 300; HoVer seed 0 B+D: 300 of 300; HoVer seed 1 B: 299 of 300; HoVer seed 1 G: 300 of 300; HoVer seed 1 M: 300 of 300; HoVer seed 1 G+D: 300 of 300; HoVer seed 1 B+D: 300 of 300; HoVer seed 2 B: 300 of 300; HoVer seed 2 G: 300 of 300; HoVer seed 2 M: 300 of 300; HoVer seed 2 G+D: 300 of 300; HoVer seed 2 B+D: 300 of 300.
