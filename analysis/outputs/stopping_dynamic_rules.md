# Stopping rules without a chosen setting, replayed on the logs (plan 2.17, addendum of 2026-12-11 16:32)

Exploratory and validation-level. Checks against `replay_stop.py` that failed: 0.


## 18 calibration runs

| Rule | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | earliest stop (share of budget) |
|---|---|---|---|---|---|---|
| D1 as long again | 54.0 % | 3.03 | 15.00 | 6 of 18 | 3 | 12 % |
| D2 longest wait | 66.8 % | 3.90 | 15.00 | 3 of 18 | 1 | 8 % |
| D3 pace test | 38.3 % | 1.74 | 9.33 | 10 of 18 | 7 | 14 % |
| D4 more than left | 31.3 % | 0.76 | 4.44 | 12 of 18 | 0 | 53 % |
| R0 P=0.10 | 72.4 % | 3.12 | 9.33 | 3 of 18 | 0 | 14 % |
| R0 P=0.15 | 65.2 % | 2.67 | 9.33 | 4 of 18 | 0 | 17 % |
| R0 P=0.20 | 54.4 % | 1.85 | 5.84 | 6 of 18 | 0 | 23 % |
| R0 P=0.25 | 40.6 % | 1.06 | 4.44 | 10 of 18 | 1 | 29 % |
| R0 P=0.30 (the method) | 34.2 % | 0.97 | 4.44 | 11 of 18 | 3 | 33 % |
| R0 P=0.35 | 28.4 % | 0.76 | 4.44 | 12 of 18 | 4 | 38 % |
| R0 P=0.40 | 21.2 % | 0.54 | 4.44 | 14 of 18 | 6 | 43 % |

## 8 fresh-seed runs

| Rule | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | earliest stop (share of budget) |
|---|---|---|---|---|---|---|
| D1 as long again | 49.6 % | 3.00 | 7.00 | 2 of 8 | 1 | 18 % |
| D2 longest wait | 79.5 % | 5.33 | 8.00 | 1 of 8 | 0 | 14 % |
| D3 pace test | 47.5 % | 2.25 | 5.34 | 2 of 8 | 0 | 23 % |
| D4 more than left | 21.8 % | 0.62 | 2.00 | 4 of 8 | 0 | 61 % |
| R0 P=0.10 | 68.0 % | 4.46 | 8.00 | 1 of 8 | 0 | 23 % |
| R0 P=0.15 | 51.2 % | 2.25 | 5.34 | 2 of 8 | 0 | 28 % |
| R0 P=0.20 | 46.5 % | 2.25 | 5.34 | 2 of 8 | 0 | 32 % |
| R0 P=0.25 | 33.8 % | 1.58 | 5.00 | 3 of 8 | 1 | 37 % |
| R0 P=0.30 (the method) | 25.5 % | 1.04 | 5.00 | 4 of 8 | 2 | 41 % |
| R0 P=0.35 | 14.1 % | 0.29 | 2.00 | 6 of 8 | 4 | 55 % |
| R0 P=0.40 | 5.2 % | 0.00 | 0.00 | 8 of 8 | 7 | 61 % |

## 24 Table 3 runs

| Rule | rollouts saved | validation loss (mean) | largest loss in a run | same program | runs with no saving | earliest stop (share of budget) |
|---|---|---|---|---|---|---|
| D1 as long again | 35.9 % | 2.50 | 15.00 | 10 of 24 | 9 | 18 % |
| D2 longest wait | 70.6 % | 4.80 | 15.00 | 0 of 24 | 0 | 14 % |
| D3 pace test | 32.5 % | 2.09 | 15.00 | 13 of 24 | 9 | 24 % |
| D4 more than left | 22.7 % | 0.84 | 4.09 | 12 of 24 | 2 | 61 % |
| R0 P=0.10 | 66.8 % | 4.40 | 15.00 | 1 of 24 | 0 | 15 % |
| R0 P=0.15 | 55.3 % | 3.24 | 15.00 | 5 of 24 | 1 | 22 % |
| R0 P=0.20 | 38.1 % | 1.77 | 12.34 | 9 of 24 | 3 | 31 % |
| R0 P=0.25 | 33.1 % | 1.31 | 5.11 | 9 of 24 | 3 | 37 % |
| R0 P=0.30 (the method) | 20.6 % | 0.74 | 4.09 | 14 of 24 | 9 | 42 % |
| R0 P=0.35 | 11.0 % | 0.39 | 4.09 | 19 of 24 | 14 | 56 % |
| R0 P=0.40 | 9.0 % | 0.39 | 4.09 | 19 of 24 | 14 | 61 % |

## Candidate to replace P = 0.30 (18 calibration runs: loss at most 1.0 point and at least 25 % saved)

- D1 as long again: no (54.0 % saved, loss 3.03)
- D2 longest wait: no (66.8 % saved, loss 3.90)
- D3 pace test: no (38.3 % saved, loss 1.74)
- D4 more than left: yes (31.3 % saved, loss 0.76)

## Test scores at hand for the 14 HotpotQA and HoVer runs

- D1 as long again: 7 of 14 covered; to score: HoVer seed 0 (program 2), HoVer seed 2 (program 1), HoVer seed 3 (program 2), HoVer seed 6 (program 5), HotpotQA seed 1 (program 1), HotpotQA seed 2 (program 1), HotpotQA seed 4 (program 2)
- D2 longest wait: 3 of 14 covered; to score: HoVer seed 0 (program 2), HoVer seed 1 (program 2), HoVer seed 2 (program 1), HoVer seed 3 (program 2), HoVer seed 5 (program 2), HoVer seed 6 (program 2), HotpotQA seed 1 (program 1), HotpotQA seed 2 (program 1), HotpotQA seed 3 (program 1), HotpotQA seed 4 (program 2), HotpotQA seed 5 (program 5)
- D3 pace test: 9 of 14 covered; to score: HoVer seed 0 (program 2), HoVer seed 2 (program 1), HoVer seed 6 (program 5), HotpotQA seed 1 (program 1), HotpotQA seed 4 (program 2)
- D4 more than left: 13 of 14 covered; to score: HotpotQA seed 6 (program 15)

## Per run (rollouts saved; validation loss where the program differs; - = never stops)

| set | task | optimizer | seed | new bests | best found at | D1 | D2 | D3 | D4 | R0 0.30 |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration | AIME | GEPA | 0 | 2 | 92 % | 77 % (2.23) | 77 % (2.23) | 61 % (2.23) | 46 % (2.23) | 58 % (2.23) |
| calibration | AIME | GEPA | 1 | 0 | 2 % | - | - | - | 47 % | 68 % |
| calibration | AIME | GEPA | 2 | 2 | 75 % | 88 % (4.44) | 92 % (4.44) | 86 % (4.44) | 47 % (4.44) | 64 % (4.44) |
| calibration | HoVer | GEPA | 0 | 6 | 65 % | 73 % (5.66) | 82 % (5.66) | 73 % (5.66) | 19 % | 5 % |
| calibration | HoVer | GEPA | 1 | 2 | 28 % | 46 % | 77 % (6.33) | 37 % | 37 % | 41 % |
| calibration | HoVer | GEPA | 2 | 4 | 81 % | 82 % (9.33) | 87 % (9.33) | 77 % (9.33) | 35 % (3.66) | 40 % (3.66) |
| calibration | HotpotQA | GEPA | 0 | 4 | 55 % | 59 % (3.66) | 73 % (3.66) | 64 % (3.66) | 23 % | 51 % (3.66) |
| calibration | HotpotQA | GEPA | 1 | 2 | 33 % | 82 % (3.00) | 87 % (3.00) | 78 % (3.00) | 36 % | 36 % |
| calibration | HotpotQA | GEPA | 2 | 4 | 75 % | 81 % (15.00) | 81 % (15.00) | - | 15 % | - |
| calibration | IFBench | GEPA | 0 | 2 | 26 % | 51 % | 59 % | 42 % | 34 % | 42 % |
| calibration | IFBench | GEPA | 1 | 5 | 69 % | - | 58 % (3.42) | - | 17 % | - |
| calibration | IFBench | GEPA | 2 | 6 | 90 % | - | 51 % (5.84) | - | 9 % | - |
| calibration | LiveBench | GEPA | 0 | 2 | 81 % | 72 % (1.09) | 80 % (1.09) | 65 % (1.09) | 42 % (1.09) | 56 % (1.09) |
| calibration | LiveBench | GEPA | 1 | 2 | 50 % | 0 % | 15 % | - | 22 % | 15 % |
| calibration | LiveBench | GEPA | 2 | 2 | 50 % | 57 % (2.14) | 65 % (2.14) | - | 22 % | 14 % |
| calibration | PUPA | GEPA | 0 | 6 | 46 % | 81 % (5.74) | 85 % (5.74) | 30 % | 29 % | 24 % |
| calibration | PUPA | GEPA | 1 | 4 | 98 % | 41 % (0.34) | 51 % (0.34) | - | 36 % (0.34) | 41 % (0.34) |
| calibration | PUPA | GEPA | 2 | 2 | 62 % | 82 % (1.99) | 82 % (1.99) | 76 % (1.99) | 46 % (1.99) | 61 % (1.99) |
| fresh | HoVer | GEPA | 3 | 5 | 58 % | 73 % (7.00) | 78 % (7.00) | 9 % | 18 % | 9 % |
| fresh | HoVer | GEPA | 4 | 3 | 18 % | 65 % | 78 % | 70 % | 42 % | 51 % |
| fresh | HoVer | GEPA | 5 | 5 | 71 % | 34 % (0.33) | 83 % (4.33) | 45 % (0.33) | 34 % (0.33) | 39 % (0.33) |
| fresh | HoVer | GEPA | 6 | 6 | 92 % | 46 % (4.33) | 78 % (7.00) | 51 % (4.33) | 5 % | - |
| fresh | HotpotQA | GEPA | 3 | 6 | 101 % | 24 % (2.00) | 86 % (6.00) | 34 % (2.00) | 29 % (2.00) | 33 % (2.00) |
| fresh | HotpotQA | GEPA | 4 | 6 | 75 % | 73 % (5.34) | 82 % (5.34) | 73 % (5.34) | 14 % | - |
| fresh | HotpotQA | GEPA | 5 | 8 | 93 % | - | 64 % (8.00) | 22 % (1.00) | 22 % (1.00) | 13 % (1.00) |
| fresh | HotpotQA | GEPA | 6 | 4 | 100 % | 82 % (5.00) | 86 % (5.00) | 77 % (5.00) | 11 % (1.67) | 59 % (5.00) |
| table3 | HoVer | Abl-BeamSearch | 0 | 5 | 51 % | - | 77 % (5.33) | 20 % | 25 % | 15 % |
| table3 | HoVer | Abl-BeamSearch | 1 | 6 | 101 % | 50 % (3.34) | 68 % (3.34) | 55 % (3.34) | 37 % (3.34) | 46 % (3.34) |
| table3 | HoVer | Abl-BeamSearch | 2 | 7 | 71 % | - | 72 % (4.67) | 64 % (4.67) | 18 % | - |
| table3 | HoVer | Abl-SelectBestCandidate | 0 | 8 | 97 % | - | 55 % (4.00) | 46 % (4.00) | 19 % (2.66) | 10 % (2.66) |
| table3 | HoVer | Abl-SelectBestCandidate | 1 | 5 | 93 % | 54 % (0.67) | 73 % (0.67) | 63 % (0.67) | 37 % (0.67) | 46 % (0.67) |
| table3 | HoVer | Abl-SelectBestCandidate | 2 | 7 | 57 % | - | 77 % (7.00) | 18 % | 22 % | 13 % |
| table3 | HotpotQA | Abl-BeamSearch | 0 | 5 | 87 % | 82 % (9.33) | 87 % (9.33) | - | 28 % (1.66) | 28 % (1.66) |
| table3 | HotpotQA | Abl-BeamSearch | 1 | 3 | 54 % | 53 % (2.66) | 67 % (2.66) | - | 25 % | 16 % |
| table3 | HotpotQA | Abl-BeamSearch | 2 | 5 | 42 % | 15 % | 86 % (12.66) | 33 % | 29 % | 28 % |
| table3 | HotpotQA | Abl-SelectBestCandidate | 0 | 7 | 85 % | 82 % (15.00) | 86 % (15.00) | 76 % (15.00) | 21 % (3.67) | - |
| table3 | HotpotQA | Abl-SelectBestCandidate | 1 | 5 | 99 % | 82 % (12.34) | 86 % (12.34) | 77 % (12.34) | 32 % (1.34) | 27 % (1.34) |
| table3 | HotpotQA | Abl-SelectBestCandidate | 2 | 6 | 87 % | - | 77 % (6.33) | - | 20 % (0.33) | - |
| table3 | IFBench | Abl-BeamSearch | 0 | 5 | 97 % | - | 67 % (4.69) | - | - | - |
| table3 | IFBench | Abl-BeamSearch | 1 | 3 | 97 % | 51 % (0.28) | 59 % (0.28) | - | 17 % (0.17) | - |
| table3 | IFBench | Abl-BeamSearch | 2 | 6 | 108 % | - | 60 % (3.02) | 42 % (3.02) | 16 % (1.00) | - |
| table3 | IFBench | Abl-SelectBestCandidate | 0 | 3 | 71 % | 66 % (5.11) | 67 % (5.11) | - | 17 % | - |
| table3 | IFBench | Abl-SelectBestCandidate | 1 | 4 | 64 % | - | 63 % (3.48) | - | 18 % | - |
| table3 | IFBench | Abl-SelectBestCandidate | 2 | 6 | 95 % | - | 65 % (4.05) | - | - | - |
| table3 | PUPA | Abl-BeamSearch | 0 | 2 | 26 % | 81 % (3.13) | 86 % (3.13) | 42 % | 36 % | 42 % |
| table3 | PUPA | Abl-BeamSearch | 1 | 3 | 104 % | 7 % (0.81) | 29 % (0.81) | - | 29 % (0.81) | 24 % (0.81) |
| table3 | PUPA | Abl-BeamSearch | 2 | 6 | 92 % | 61 % (4.09) | 76 % (4.09) | 65 % (4.09) | 41 % (4.09) | 51 % (4.09) |
| table3 | PUPA | Abl-SelectBestCandidate | 0 | 5 | 80 % | 79 % (2.11) | 84 % (2.11) | 69 % (2.11) | 9 % | 59 % (2.11) |
| table3 | PUPA | Abl-SelectBestCandidate | 1 | 4 | 95 % | 38 % (0.45) | 52 % (0.45) | 43 % (0.45) | 38 % (0.45) | 38 % (0.45) |
| table3 | PUPA | Abl-SelectBestCandidate | 2 | 5 | 78 % | 62 % (0.57) | 77 % (0.57) | 66 % (0.57) | 13 % | 51 % (0.57) |
