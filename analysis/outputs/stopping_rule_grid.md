# Further stopping rules, replayed on the logs (plan 2.17, addendum of 2026-12-09 15:51)

Exploratory and validation-level. Runs: 18 calibration (plain GEPA, six tasks), 4 fresh seeds, 24 Table 3. Checks against `replay_stop.py` that failed: 0.


## Leave one task out: each task with the setting chosen on the other five tasks (18 runs)

Chosen: the largest mean rollout saving among the settings with a mean validation loss of at most 1.0 point on the other tasks.

| Rule | settings in the grid | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | settings chosen |
|---|---|---|---|---|---|---|---|
| R0 best | 7 | 35.6 % | 1.06 | 4.44 | 10 of 18 | 2 | P=0.35 (3 tasks); P=0.25 (2 tasks); P=0.3 (1 tasks) |
| R1 passes | 7 | 28.0 % | 0.95 | 4.44 | 12 of 18 | 6 | K=6 (3 tasks); K=8 (3 tasks) |
| R2 min_gain | 35 | 38.8 % | 1.09 | 4.44 | 9 of 18 | 2 | P=0.25, d=0.5 (2 tasks); P=0.35, d=2.0 (2 tasks); P=0.3, d=2.0 (1 tasks); P=0.4, d=3.0 (1 tasks) |
| R3a front | 7 | 25.0 % | 0.59 | 4.44 | 13 of 18 | 9 | P=0.1 (6 tasks) |
| R3b front_gain | 35 | 27.7 % | 0.89 | 5.84 | 12 of 18 | 4 | P=0.2, d=3.0 (3 tasks); P=0.15, d=1.0 (2 tasks); P=0.1, d=0.5 (1 tasks) |
| R3c front_window | 35 | 32.6 % | 0.97 | 5.84 | 11 of 18 | 2 | P=0.25, d=3.0 (3 tasks); P=0.2, d=3.0 (2 tasks); P=0.15, d=1.5 (1 tasks) |
| R3d front_parent | 21 | 42.4 % | 1.00 | 4.44 | 11 of 18 | 1 | P=0.1, k=3 (3 tasks); P=0.15, k=3 (3 tasks) |
| R4 accept | 45 | 28.9 % | 1.18 | 5.84 | 12 of 18 | 8 | F=0.4, K=20, x=0.25 (2 tasks); F=0.4, K=40, x=0.25 (2 tasks); F=0.2, K=40, x=0.25 (1 tasks); F=0.3, K=20, x=0.2 (1 tasks) |
| R5 gain_noise | 16 | 36.2 % | 1.24 | 4.87 | 10 of 18 | 0 | W=0.4, c=1.0 (2 tasks); W=0.3, c=0.1 (2 tasks); W=0.4, c=0.25 (1 tasks); W=0.4, c=0.5 (1 tasks) |

## The setting chosen on all 18 runs, applied to the other runs

| Rule | setting | 18 calibration runs: saved, loss, same | 4 fresh seeds: saved, loss, same | 24 Table 3 runs: saved, loss, same | stop-point program has a test score (of 18) |
|---|---|---|---|---|---|
| R0 best | P=0.3 | 34.2 %, 0.97, 11 of 18 | 23.3 %, 0.50, 3 of 4 | 20.6 %, 0.74, 14 of 24 | 18 |
| R1 passes | K=6 | 33.9 %, 0.97, 11 of 18 | 25.7 %, 0.50, 3 of 4 | 22.3 %, 0.74, 14 of 24 | 18 |
| R2 min_gain | P=0.4, d=3.0 | 33.5 %, 0.75, 11 of 18 | 27.6 %, 1.25, 2 of 4 | 24.1 %, 0.91, 12 of 24 | 17 |
| R3a front | P=0.1 | 25.0 %, 0.59, 13 of 18 | 11.5 %, 0.50, 3 of 4 | 16.8 %, 0.62, 16 of 24 | 18 |
| R3b front_gain | P=0.2, d=3.0 | 35.4 %, 0.89, 12 of 18 | 17.6 %, 0.50, 3 of 4 | 34.9 %, 1.01, 10 of 24 | 17 |
| R3c front_window | P=0.15, d=1.5 | 37.2 %, 0.97, 11 of 18 | 22.4 %, 0.50, 3 of 4 | 38.9 %, 1.39, 7 of 24 | 16 |
| R3d front_parent | P=0.3, k=1 | 34.5 %, 0.97, 11 of 18 | 23.3 %, 0.50, 3 of 4 | 17.0 %, 0.59, 17 of 24 | 18 |
| R4 accept | F=0.2, K=40, x=0.25 | 30.1 %, 0.94, 13 of 18 | 48.7 %, 1.58, 2 of 4 | 34.3 %, 1.59, 11 of 24 | 16 |
| R5 gain_noise | W=0.4, c=0.5 | 34.2 %, 0.92, 11 of 18 | 23.1 %, 0.50, 3 of 4 | 25.7 %, 0.82, 10 of 24 | 16 |

## Per run: the setting chosen on all 18 runs (rollouts saved; validation loss where the program differs)

| task | seed | R0 | R1 | R2 | R3a | R3b | R3c | R3d | R4 | R5 |
|---|---|---|---|---|---|---|---|---|---|---|
| AIME | 0 | 58 % (2.23) | 67 % (2.23) | 47 % (2.23) | 67 % (2.23) | 58 % (2.23) | 37 % (2.23) | 58 % (2.23) | 66 % (2.23) | 47 % (2.23) |
| AIME | 1 | 68 % | 71 % | 57 % | 76 % | 30 % | 53 % | 68 % | 70 % | 57 % |
| AIME | 2 | 64 % (4.44) | 67 % (4.44) | 57 % (4.44) | 64 % (4.44) | 29 % (4.44) | 35 % (4.44) | 64 % (4.44) | 67 % (4.44) | 57 % (4.44) |
| HoVer | 0 | 5 % | 9 % | 14 % | 0 % | 9 % | 14 % | 5 % | 55 % (2.33) | 14 % |
| HoVer | 1 | 41 % | 46 % | 33 % | 0 % | 46 % | 51 % | 41 % | 55 % | 33 % |
| HoVer | 2 | 40 % (3.66) | 44 % (3.66) | 30 % (1.66) | 0 % | 9 % | 13 % | 40 % (3.66) | 72 % (3.66) | 30 % (1.66) |
| HotpotQA | 0 | 51 % (3.66) | 55 % (3.66) | 4 % | 23 % | 19 % | 28 % | 51 % (3.66) | 13 % | 14 % |
| HotpotQA | 1 | 36 % | 41 % | 27 % | 0 % | 45 % | 22 % | 36 % | 63 % | 27 % |
| HotpotQA | 2 | 0 % | 0 % | 38 % (1.67) | 33 % (1.67) | 24 % | 11 % | 0 % | 71 % (4.33) | 19 % |
| IFBench | 0 | 42 % | 26 % | 34 % | 0 % | 26 % | 34 % | 42 % | 0 % | 34 % |
| IFBench | 1 | 0 % | 0 % | 0 % | 9 % | 34 % | 34 % | 0 % | 0 % | 17 % |
| IFBench | 2 | 0 % | 0 % | 0 % | 0 % | 41 % (5.84) | 42 % (5.84) | 0 % | 9 % | 25 % (4.87) |
| LiveBench | 0 | 56 % (1.09) | 42 % (1.09) | 42 % (1.09) | 0 % | 49 % (1.09) | 49 % (1.09) | 56 % (1.09) | 0 % | 42 % (1.09) |
| LiveBench | 1 | 15 % | 8 % | 50 % | 0 % | 36 % | 29 % | 15 % | 0 % | 50 % |
| LiveBench | 2 | 14 % | 8 % | 36 % | 0 % | 29 % | 29 % | 14 % | 0 % | 36 % |
| PUPA | 0 | 24 % | 24 % | 24 % | 50 % | 40 % | 61 % (1.57) | 30 % | 0 % | 24 % |
| PUPA | 1 | 41 % (0.34) | 41 % (0.34) | 56 % (0.34) | 61 % (0.34) | 56 % (0.34) | 61 % (0.34) | 41 % (0.34) | 0 % | 36 % (0.34) |
| PUPA | 2 | 61 % (1.99) | 61 % (1.99) | 52 % (1.99) | 66 % (1.99) | 57 % (1.99) | 66 % (1.99) | 61 % (1.99) | 0 % | 52 % (1.99) |

## How often each signal moves (18 calibration runs)

- Accepted candidates (each had a full validation pass): 333. A new best validation score: 57 (17 %). A higher front score: 202 (61 %).
- Size of a front rise, in validation examples (score gained x number of examples): median 2.0, 75th percentile 5.3, 90th 12.0; rises of at most one example: 72, of at most three: 127.
- Size of a new best, in points: median 1.67, 75th percentile 4.44.
- Parent rank of the candidates that raised the front: lower 25, top 1 55, top 3 85, top 5 37.
