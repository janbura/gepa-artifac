# Stopping rule D4 (stop when the rollouts since the last new best are at least the rollouts left): test result (plan 2.17, addendum of 2026-12-14)

Exploratory: D4 was picked from four rules after all trajectories had been seen. A lost request counts as wrong; † marks a run with lost requests.

Verdict (given for the eight fresh-seed runs): **safe but small**.

| Runs | D4: stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program | P = 0.30 on the same runs |
|---|---|---|---|---|---|---|
| the eight fresh-seed runs (verdict) | +0.33 | -0.71 to +1.38 | 21.8 % | 25.2 % | 4 of 8 | +0.00 (-1.00 to +1.00), 25.5 % saved |
| the six Table 1 runs | -0.39 | -0.89 to +0.11 | 27.5 % | 28.7 % | 5 of 6 | -0.72 (-1.39 to -0.06), 28.6 % saved |
| all 14 runs | +0.02 | -0.60 to +0.64 | 24.2 % | 26.7 % | 9 of 14 | -0.31 (-0.90 to +0.29), 26.9 % saved |

Bounds for the lost requests in the score files D4 uses:

| Runs | lost examples of the returned program right, of the stop-point program wrong | the reverse |
|---|---|---|
| the eight fresh-seed runs (verdict) | +0.08 (-0.96 to +1.12) | +0.42 (-0.62 to +1.46) |
| the six Table 1 runs | -0.39 (-0.89 to +0.11) | -0.39 (-0.89 to +0.11) |
| all 14 runs | -0.12 (-0.74 to +0.50) | +0.07 (-0.55 to +0.69) |

Verdict at the two bounds: safe but small / safe but small.

| Task | seed | D4 stops before iteration (of) | rollouts saved | D4 returns | test: stop | test: full (same job) | stop - full |
|---|---|---|---|---|---|---|---|
| HoVer | 0 | 77 (101) | 18.6 % | the run's program | same program | same program | +0.00 |
| HoVer | 1 | 66 (114) | 36.9 % | the run's program | same program | same program | +0.00 |
| HoVer | 2 | 89 (120) | 35.3 % | the stop-point program of P = 0.30 | 49.00 | 51.33 | -2.33 |
| HoVer | 3 | 77 (88) | 17.9 % | the run's program | same program | same program | +0.00 |
| HoVer | 4 | 65 (124) | 41.5 % | the run's program | same program | same program | +0.00 |
| HoVer | 5 | 92 (145) | 33.9 % | the stop-point program of P = 0.30 | 48.33† | 49.67† | -1.33 |
| HoVer | 6 | 95 (108) | 5.1 % | the run's program | same program | same program | +0.00 |
| HotpotQA | 0 | 59 (93) | 23.4 % | the run's program | same program | same program | +0.00 |
| HotpotQA | 1 | 80 (109) | 35.7 % | the run's program | same program | same program | +0.00 |
| HotpotQA | 2 | 137 (167) | 14.9 % | the run's program | same program | same program | +0.00 |
| HotpotQA | 3 | 94 (133) | 28.6 % | the stop-point program of P = 0.30 | 57.67 | 58.00 | -0.33 |
| HotpotQA | 4 | 71 (84) | 13.9 % | the run's program | same program | same program | +0.00 |
| HotpotQA | 5 | 68 (80) | 22.5 % | the stop-point program of P = 0.30 | 60.33† | 57.33† | +3.00 |
| HotpotQA | 6 | 81 (118) | 11.0 % | candidate 15 (new scoring) | 57.67 | 56.33 | +1.33 |

New scoring of HotpotQA seed 6: lost requests stop 0, full 0; examples with any error stop 9, full 11. Candidate 20 scored 56.33 in the new job and 56.67 in the scoring under --scores.
