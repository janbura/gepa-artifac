# Early stopping of GEPA (plan 2.17): test result

## One setting for all tasks: P = 0.3 (chosen on all 18 calibration runs; addendum of 2026-12-04)

Verdict: **positive**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: -0.47 points (95 % interval -0.97 to +0.03; non-inferiority margin -2.0), with 26.5 % of the rollouts and 26.5 % of the reflection calls saved (mean of 10 runs; 7 of them return the same program at the stop).

| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |
|---|---|---|---|---|---|
| all ten runs | -0.47 | -0.97 to +0.03 | 26.5 % | 26.5 % | 7 of 10 |
| six Table 1 runs | -0.72 | -1.39 to -0.06 | 28.6 % | 27.4 % | 4 of 6 |
| four fresh-seed runs | -0.08 | -0.83 to +0.67 | 23.3 % | 25.2 % | 3 of 4 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | wall-clock saved | live stop = replay |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | - | - |
| HoVer | 3 | 0.3 | 83 (88) | 8.9 % | 0.00 | same program | same program | 48.67 | +0.00 | 8.7 % | yes |
| HoVer | 4 | 0.3 | 45 (124) | 51.3 % | 0.00 | same program | same program | 49.33 | +0.00 | 53.2 % | yes |
| HotpotQA | 0 | 0.3 | 36 (93) | 50.6 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | - | - |
| HotpotQA | 1 | 0.3 | 80 (109) | 35.7 % | 0.00 | same program | same program | 57.33 | +0.00 | - | - |
| HotpotQA | 2 | 0.3 | None (167) | 0.0 % | 0.00 | same program | same program | 61.67 | +0.00 | - | - |
| HotpotQA | 3 | 0.3 | 91 (133) | 33.1 % | 2.00 | 57.67 | 58.00 | 59.00 | -0.33 | - | - |
| HotpotQA | 4 | 0.3 | None (84) | 0.0 % | 0.00 | same program | same program | 55.67 | +0.00 | - | - |

Fresh seeds with a live record of this P (2 runs): mean wall-clock saving of the optimization loop 31.0 %; the live stop point equals the replay in 2 of 2 runs.

## Leave one task out: each task with the P chosen on the other tasks (as registered)

Verdict: **positive**. Stopped minus full over the 600 example-units of HotpotQA and HoVer: -1.10 points (95 % interval -1.77 to -0.43; non-inferiority margin -2.0), with 30.8 % of the rollouts and 31.7 % of the reflection calls saved (mean of 10 runs; 6 of them return the same program at the stop).

| Runs | stopped - full (points) | 95 % interval | rollouts saved | reflection calls saved | same program |
|---|---|---|---|---|---|
| all ten runs | -1.10 | -1.77 to -0.43 | 30.8 % | 31.7 % | 6 of 10 |
| six Table 1 runs | -1.78 | -2.78 to -0.78 | 35.7 % | 34.8 % | 3 of 6 |
| four fresh-seed runs | -0.08 | -0.83 to +0.67 | 23.5 % | 27.0 % | 3 of 4 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | wall-clock saved | live stop = replay |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | - | - |
| HoVer | 3 | 0.3 | 83 (88) | 8.9 % | 0.00 | same program | same program | 48.67 | +0.00 | 8.7 % | yes |
| HoVer | 4 | 0.3 | 45 (124) | 51.3 % | 0.00 | same program | same program | 49.33 | +0.00 | 53.2 % | yes |
| HotpotQA | 0 | 0.25 | 34 (93) | 55.0 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | - | - |
| HotpotQA | 1 | 0.25 | 62 (109) | 41.0 % | 0.00 | same program | same program | 57.33 | +0.00 | - | - |
| HotpotQA | 2 | 0.25 | 120 (167) | 32.7 % | 1.67 | 60.67 | 67.00 | 61.67 | -6.33 | - | - |
| HotpotQA | 3 | 0.25 | 82 (133) | 33.8 % | 2.00 | 57.67 | 58.00 | 59.00 | -0.33 | 39.2 % | yes |
| HotpotQA | 4 | 0.25 | None (84) | 0.0 % | 0.00 | same program | same program | 55.67 | +0.00 | 0.0 % | yes |

Fresh seeds with a live record of this P (4 runs): mean wall-clock saving of the optimization loop 25.3 %; the live stop point equals the replay in 4 of 4 runs.

