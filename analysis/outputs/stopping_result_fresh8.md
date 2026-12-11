# Early stopping of GEPA (plan 2.17): test result

## One setting for all tasks: P = 0.3 (chosen on all 18 calibration runs; addendum of 2026-12-04)

Verdict (given for the fresh-seed runs): **positive**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: +0.00 points (95 % interval -1.00 to +1.00; non-inferiority margin -2.0), with 25.5 % of the rollouts and 28.8 % of the reflection calls saved (mean of 8 runs; 4 of them return the same program at the stop).

| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |
|---|---|---|---|---|---|
| all runs (14) | -0.31 | -0.90 to +0.29 | 26.9 % | 28.2 % | 8 of 14 |
| Table 1 runs (6) | -0.72 | -1.39 to -0.06 | 28.6 % | 27.4 % | 4 of 6 |
| fresh-seed runs (8) | +0.00 | -1.00 to +1.00 | 25.5 % | 28.8 % | 4 of 8 |
| fresh-seed runs of seeds 5 and 6 alone (4) | +0.08 | -1.75 to +2.00 | 27.7 % | 32.3 % | 1 of 4 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | wall-clock saved | live stop = replay |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | - | - |
| HoVer | 3 | 0.3 | 83 (88) | 8.9 % | 0.00 | same program | same program | 48.67 | +0.00 | 8.7 % | yes |
| HoVer | 4 | 0.3 | 45 (124) | 51.3 % | 0.00 | same program | same program | 49.33 | +0.00 | 53.2 % | yes |
| HoVer | 5 | 0.3 | 81 (145) | 38.9 % | 0.33 | 48.33 | 49.67 | 50.00 | -1.33 | 40.6 % | yes |
| HoVer | 6 | 0.3 | None (108) | 0.0 % | 0.00 | same program | same program | 50.67 | +0.00 | 0.0 % | yes |
| HotpotQA | 0 | 0.3 | 36 (93) | 50.6 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | - | - |
| HotpotQA | 1 | 0.3 | 80 (109) | 35.7 % | 0.00 | same program | same program | 57.33 | +0.00 | - | - |
| HotpotQA | 2 | 0.3 | None (167) | 0.0 % | 0.00 | same program | same program | 61.67 | +0.00 | - | - |
| HotpotQA | 3 | 0.3 | 91 (133) | 33.1 % | 2.00 | 57.67 | 58.00 | 59.00 | -0.33 | - | - |
| HotpotQA | 4 | 0.3 | None (84) | 0.0 % | 0.00 | same program | same program | 55.67 | +0.00 | - | - |
| HotpotQA | 5 | 0.3 | 74 (80) | 13.4 % | 1.00 | 60.33 | 57.33 | 55.33 | +3.00 | 14.1 % | yes |
| HotpotQA | 6 | 0.3 | 32 (118) | 58.6 % | 5.00 | 55.33 | 56.67 | not logged | -1.33 | 70.8 % | yes |

Fresh seeds with a live record of this P (6 runs): mean wall-clock saving of the optimization loop 31.2 %; the live stop point equals the replay in 6 of 6 runs.

## Leave one task out: each task with the P chosen on the other tasks (as registered)

Verdict (given for the fresh-seed runs): **positive**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: +0.00 points (95 % interval -1.00 to +1.00; non-inferiority margin -2.0), with 26.7 % of the rollouts and 30.3 % of the reflection calls saved (mean of 8 runs; 4 of them return the same program at the stop).

| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |
|---|---|---|---|---|---|
| all runs (14) | -0.76 | -1.45 to -0.07 | 30.6 % | 32.2 % | 7 of 14 |
| Table 1 runs (6) | -1.78 | -2.78 to -0.78 | 35.7 % | 34.8 % | 3 of 6 |
| fresh-seed runs (8) | +0.00 | -1.00 to +1.00 | 26.7 % | 30.3 % | 4 of 8 |
| fresh-seed runs of seeds 5 and 6 alone (4) | +0.08 | -1.75 to +2.00 | 30.0 % | 33.6 % | 1 of 4 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | wall-clock saved | live stop = replay |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | - | - |
| HoVer | 3 | 0.3 | 83 (88) | 8.9 % | 0.00 | same program | same program | 48.67 | +0.00 | 8.7 % | yes |
| HoVer | 4 | 0.3 | 45 (124) | 51.3 % | 0.00 | same program | same program | 49.33 | +0.00 | 53.2 % | yes |
| HoVer | 5 | 0.3 | 81 (145) | 38.9 % | 0.33 | 48.33 | 49.67 | 50.00 | -1.33 | 40.6 % | yes |
| HoVer | 6 | 0.3 | None (108) | 0.0 % | 0.00 | same program | same program | 50.67 | +0.00 | 0.0 % | yes |
| HotpotQA | 0 | 0.25 | 34 (93) | 55.0 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | - | - |
| HotpotQA | 1 | 0.25 | 62 (109) | 41.0 % | 0.00 | same program | same program | 57.33 | +0.00 | - | - |
| HotpotQA | 2 | 0.25 | 120 (167) | 32.7 % | 1.67 | 60.67 | 67.00 | 61.67 | -6.33 | - | - |
| HotpotQA | 3 | 0.25 | 82 (133) | 33.8 % | 2.00 | 57.67 | 58.00 | 59.00 | -0.33 | 39.2 % | yes |
| HotpotQA | 4 | 0.25 | None (84) | 0.0 % | 0.00 | same program | same program | 55.67 | +0.00 | 0.0 % | yes |
| HotpotQA | 5 | 0.25 | 72 (80) | 17.8 % | 1.00 | 60.33 | 57.33 | 55.33 | +3.00 | - | - |
| HotpotQA | 6 | 0.25 | 30 (118) | 63.1 % | 5.00 | 55.33 | 56.67 | not logged | -1.33 | - | - |

Fresh seeds with a live record of this P (6 runs): mean wall-clock saving of the optimization loop 23.6 %; the live stop point equals the replay in 6 of 6 runs.

