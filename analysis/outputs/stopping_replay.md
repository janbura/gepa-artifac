# Stopping rule of plan 2.17: replay on the run logs

Runs: 18 calibration (plain GEPA), 24 Table 3, 8 fresh seeds. Runs with a failed check: 0.


## P chosen leave-one-task-out (smallest P with mean validation loss <= 1.0 on the other tasks)

| held-out task | P | criterion met | loss at 0.10 | loss at 0.15 | loss at 0.20 | loss at 0.25 | loss at 0.30 | loss at 0.35 | loss at 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| AIME | 0.25 | yes | 3.30 | 2.76 | 1.78 | 0.83 | 0.72 | 0.47 | 0.20 |
| HoVer | 0.30 | yes | 2.75 | 2.21 | 1.60 | 1.03 | 0.92 | 0.67 | 0.65 |
| HotpotQA | 0.25 | yes | 3.01 | 2.48 | 1.87 | 0.92 | 0.92 | 0.92 | 0.65 |
| IFBench | 0.35 | yes | 3.13 | 2.59 | 1.83 | 1.27 | 1.16 | 0.92 | 0.65 |
| LiveBench | 0.35 | yes | 3.49 | 2.95 | 1.97 | 1.20 | 1.09 | 0.84 | 0.58 |
| PUPA | 0.35 | yes | 3.05 | 3.05 | 2.07 | 1.12 | 1.00 | 0.76 | 0.52 |

Seed-0 runs only: P = 0.35. All 18 calibration runs: P = 0.30.


## Held-out application (each task with the P chosen on the other tasks)

| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | program at stop | same program | val loss | rollouts saved | reflections saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AIME | GEPA | 0 | 0.25 | 28 | 2 | 0.90 | 64 of 139 | 2 (full run: 24) | no | 2.23 | 64 % | 57 % |
| HotpotQA | GEPA | 0 | 0.25 | 22 | 4 | 0.54 | 34 of 93 | 3 (full run: 11) | no | 3.66 | 55 % | 61 % |
| IFBench | GEPA | 0 | 0.35 | 12 | 2 | 0.25 | 15 of 37 | 2 (full run: 2) | yes | 0.00 | 34 % | 58 % |
| LiveBench | GEPA | 0 | 0.35 | 14 | 2 | 0.79 | 24 of 40 | 1 (full run: 10) | no | 1.09 | 49 % | 40 % |
| HoVer | GEPA | 0 | 0.30 | 22 | 6 | 0.63 | 95 of 101 | 13 (full run: 13) | yes | 0.00 | 5 % | 5 % |
| AIME | GEPA | 1 | 0.25 | 27 | 0 | 0.02 | 48 of 130 | 0 (full run: 0) | yes | 0.00 | 71 % | 66 % |
| HotpotQA | GEPA | 1 | 0.25 | 22 | 2 | 0.31 | 62 of 109 | 6 (full run: 6) | yes | 0.00 | 41 % | 42 % |
| IFBench | GEPA | 1 | 0.35 | 12 | 5 | 0.66 | never of 40 | 7 (full run: 7) | yes | 0.00 | 0 % | 0 % |
| LiveBench | GEPA | 1 | 0.35 | 14 | 2 | 0.50 | 30 of 35 | 6 (full run: 6) | yes | 0.00 | 15 % | 24 % |
| HoVer | GEPA | 1 | 0.30 | 22 | 2 | 0.27 | 63 of 114 | 5 (full run: 5) | yes | 0.00 | 41 % | 46 % |
| AIME | GEPA | 2 | 0.25 | 27 | 2 | 0.75 | 47 of 128 | 1 (full run: 19) | no | 4.44 | 67 % | 62 % |
| HotpotQA | GEPA | 2 | 0.25 | 21 | 4 | 0.72 | 120 of 167 | 8 (full run: 14) | no | 1.67 | 33 % | 28 % |
| IFBench | GEPA | 2 | 0.35 | 12 | 6 | 0.83 | never of 78 | 9 (full run: 9) | yes | 0.00 | 0 % | 0 % |
| LiveBench | GEPA | 2 | 0.35 | 14 | 2 | 0.50 | 28 of 32 | 6 (full run: 6) | yes | 0.00 | 14 % | 16 % |
| HoVer | GEPA | 2 | 0.30 | 22 | 4 | 0.79 | 87 of 120 | 5 (full run: 16) | no | 3.66 | 40 % | 26 % |
| PUPA | GEPA | 0 | 0.35 | 20 | 6 | 0.45 | 63 of 71 | 8 (full run: 8) | yes | 0.00 | 19 % | 11 % |
| PUPA | GEPA | 1 | 0.35 | 20 | 4 | 0.94 | 52 of 101 | 5 (full run: 18) | no | 0.34 | 36 % | 46 % |
| PUPA | GEPA | 2 | 0.35 | 20 | 2 | 0.59 | 28 of 104 | 1 (full run: 11) | no | 1.99 | 57 % | 67 % |

Mean over 18 runs: rollouts saved 35.6 %, reflections saved 36.4 %, validation loss 1.06, same program in 10 of 18.

## HotpotQA and HoVer only (the runs whose stop-point programs are scored on test)

| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | program at stop | same program | val loss | rollouts saved | reflections saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | GEPA | 0 | 0.25 | 22 | 4 | 0.54 | 34 of 93 | 3 (full run: 11) | no | 3.66 | 55 % | 61 % |
| HoVer | GEPA | 0 | 0.30 | 22 | 6 | 0.63 | 95 of 101 | 13 (full run: 13) | yes | 0.00 | 5 % | 5 % |
| HotpotQA | GEPA | 1 | 0.25 | 22 | 2 | 0.31 | 62 of 109 | 6 (full run: 6) | yes | 0.00 | 41 % | 42 % |
| HoVer | GEPA | 1 | 0.30 | 22 | 2 | 0.27 | 63 of 114 | 5 (full run: 5) | yes | 0.00 | 41 % | 46 % |
| HotpotQA | GEPA | 2 | 0.25 | 21 | 4 | 0.72 | 120 of 167 | 8 (full run: 14) | no | 1.67 | 33 % | 28 % |
| HoVer | GEPA | 2 | 0.30 | 22 | 4 | 0.79 | 87 of 120 | 5 (full run: 16) | no | 3.66 | 40 % | 26 % |

Mean over 6 runs: rollouts saved 35.7 %, reflections saved 34.8 %, validation loss 1.50, same program in 3 of 6.

## Seed 0 chooses P, applied to seeds 1 and 2 (descriptive)

| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | program at stop | same program | val loss | rollouts saved | reflections saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AIME | GEPA | 1 | 0.35 | 27 | 0 | 0.02 | 64 of 130 | 0 (full run: 0) | yes | 0.00 | 63 % | 56 % |
| HotpotQA | GEPA | 1 | 0.35 | 22 | 2 | 0.31 | 82 of 109 | 6 (full run: 6) | yes | 0.00 | 31 % | 25 % |
| IFBench | GEPA | 1 | 0.35 | 12 | 5 | 0.66 | never of 40 | 7 (full run: 7) | yes | 0.00 | 0 % | 0 % |
| LiveBench | GEPA | 1 | 0.35 | 14 | 2 | 0.50 | 30 of 35 | 6 (full run: 6) | yes | 0.00 | 15 % | 24 % |
| HoVer | GEPA | 1 | 0.35 | 22 | 2 | 0.27 | 66 of 114 | 5 (full run: 5) | yes | 0.00 | 37 % | 43 % |
| AIME | GEPA | 2 | 0.35 | 27 | 2 | 0.75 | 58 of 128 | 1 (full run: 19) | no | 4.44 | 57 % | 53 % |
| HotpotQA | GEPA | 2 | 0.35 | 21 | 4 | 0.72 | never of 167 | 14 (full run: 14) | yes | 0.00 | 0 % | 0 % |
| IFBench | GEPA | 2 | 0.35 | 12 | 6 | 0.83 | never of 78 | 9 (full run: 9) | yes | 0.00 | 0 % | 0 % |
| LiveBench | GEPA | 2 | 0.35 | 14 | 2 | 0.50 | 28 of 32 | 6 (full run: 6) | yes | 0.00 | 14 % | 16 % |
| HoVer | GEPA | 2 | 0.35 | 22 | 4 | 0.79 | 89 of 120 | 5 (full run: 16) | no | 3.66 | 35 % | 24 % |
| PUPA | GEPA | 1 | 0.35 | 20 | 4 | 0.94 | 52 of 101 | 5 (full run: 18) | no | 0.34 | 36 % | 46 % |
| PUPA | GEPA | 2 | 0.35 | 20 | 2 | 0.59 | 28 of 104 | 1 (full run: 11) | no | 1.99 | 57 % | 67 % |

Mean over 12 runs: rollouts saved 28.8 %, reflections saved 29.5 %, validation loss 0.87, same program in 8 of 12.

## Table 3 runs with the P of all calibration runs (descriptive)

| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | program at stop | same program | val loss | rollouts saved | reflections saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | Abl-BeamSearch | 0 | 0.30 | 21 | 5 | 0.85 | 116 of 155 | 8 (full run: 17) | no | 1.66 | 28 % | 24 % |
| HotpotQA | Abl-SelectBestCandidate | 0 | 0.30 | 21 | 7 | 0.83 | never of 140 | 17 (full run: 17) | yes | 0.00 | 0 % | 0 % |
| IFBench | Abl-BeamSearch | 0 | 0.30 | 12 | 5 | 0.92 | never of 45 | 10 (full run: 10) | yes | 0.00 | 0 % | 0 % |
| IFBench | Abl-SelectBestCandidate | 0 | 0.30 | 12 | 3 | 0.66 | never of 79 | 7 (full run: 7) | yes | 0.00 | 0 % | 0 % |
| PUPA | Abl-BeamSearch | 0 | 0.30 | 19 | 2 | 0.26 | 70 of 132 | 4 (full run: 4) | yes | 0.00 | 42 % | 42 % |
| PUPA | Abl-SelectBestCandidate | 0 | 0.30 | 18 | 5 | 0.80 | 28 of 116 | 1 (full run: 14) | no | 2.11 | 59 % | 72 % |
| HoVer | Abl-BeamSearch | 0 | 0.30 | 21 | 5 | 0.51 | 116 of 150 | 10 (full run: 10) | yes | 0.00 | 15 % | 23 % |
| HoVer | Abl-SelectBestCandidate | 0 | 0.30 | 22 | 8 | 0.94 | 96 of 123 | 12 (full run: 20) | no | 2.66 | 10 % | 24 % |
| HotpotQA | Abl-BeamSearch | 1 | 0.30 | 21 | 3 | 0.52 | 97 of 133 | 10 (full run: 10) | yes | 0.00 | 16 % | 27 % |
| HotpotQA | Abl-SelectBestCandidate | 1 | 0.30 | 22 | 5 | 0.96 | 75 of 107 | 8 (full run: 20) | no | 1.34 | 27 % | 28 % |
| IFBench | Abl-BeamSearch | 1 | 0.30 | 12 | 3 | 0.92 | never of 50 | 10 (full run: 10) | yes | 0.00 | 0 % | 0 % |
| IFBench | Abl-SelectBestCandidate | 1 | 0.30 | 11 | 4 | 0.64 | never of 95 | 6 (full run: 6) | yes | 0.00 | 0 % | 0 % |
| PUPA | Abl-BeamSearch | 1 | 0.30 | 19 | 3 | 1.00 | 72 of 136 | 8 (full run: 18) | no | 0.81 | 24 % | 42 % |
| PUPA | Abl-SelectBestCandidate | 1 | 0.30 | 21 | 4 | 0.91 | 46 of 79 | 5 (full run: 18) | no | 0.45 | 38 % | 40 % |
| HoVer | Abl-BeamSearch | 1 | 0.30 | 22 | 6 | 1.00 | 50 of 99 | 4 (full run: 21) | no | 3.34 | 46 % | 49 % |
| HoVer | Abl-SelectBestCandidate | 1 | 0.30 | 22 | 5 | 0.90 | 74 of 139 | 4 (full run: 19) | no | 0.67 | 46 % | 47 % |
| HotpotQA | Abl-BeamSearch | 2 | 0.30 | 21 | 5 | 0.42 | 90 of 126 | 8 (full run: 8) | yes | 0.00 | 28 % | 26 % |
| HotpotQA | Abl-SelectBestCandidate | 2 | 0.30 | 22 | 6 | 0.85 | never of 84 | 18 (full run: 18) | yes | 0.00 | 0 % | 0 % |
| IFBench | Abl-BeamSearch | 2 | 0.30 | 12 | 6 | 1.00 | never of 79 | 11 (full run: 11) | yes | 0.00 | 0 % | 0 % |
| IFBench | Abl-SelectBestCandidate | 2 | 0.30 | 11 | 6 | 0.92 | never of 132 | 9 (full run: 9) | yes | 0.00 | 0 % | 0 % |
| PUPA | Abl-BeamSearch | 2 | 0.30 | 20 | 6 | 0.89 | 40 of 101 | 3 (full run: 17) | no | 4.09 | 51 % | 62 % |
| PUPA | Abl-SelectBestCandidate | 2 | 0.30 | 19 | 5 | 0.75 | 36 of 111 | 3 (full run: 14) | no | 0.57 | 51 % | 68 % |
| HoVer | Abl-BeamSearch | 2 | 0.30 | 22 | 7 | 0.68 | never of 144 | 14 (full run: 14) | yes | 0.00 | 0 % | 0 % |
| HoVer | Abl-SelectBestCandidate | 2 | 0.30 | 22 | 7 | 0.56 | 113 of 121 | 11 (full run: 11) | yes | 0.00 | 13 % | 7 % |

Mean over 24 runs: rollouts saved 20.6 %, reflections saved 24.2 %, validation loss 0.74, same program in 14 of 24.

## Fresh seeds

| task | optimizer | seed | P | candidates | new bests | returned found at | stops before iteration | program at stop | same program | val loss | rollouts saved | reflections saved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | GEPA | 3 | 0.25 | 21 | 6 | 1.00 | 82 of 133 | 7 (full run: 20) | no | 2.00 | 34 % | 39 % |
| HotpotQA | GEPA | 4 | 0.25 | 22 | 6 | 0.73 | never of 84 | 15 (full run: 15) | yes | 0.00 | 0 % | 0 % |
| HoVer | GEPA | 3 | 0.30 | 22 | 5 | 0.58 | 83 of 88 | 12 (full run: 12) | yes | 0.00 | 9 % | 6 % |
| HoVer | GEPA | 4 | 0.30 | 22 | 3 | 0.17 | 45 of 124 | 3 (full run: 3) | yes | 0.00 | 51 % | 63 % |
| HotpotQA | GEPA | 5 | 0.25 | 22 | 8 | 0.91 | 72 of 80 | 11 (full run: 19) | no | 1.00 | 18 % | 13 % |
| HotpotQA | GEPA | 6 | 0.25 | 21 | 4 | 1.00 | 30 of 118 | 1 (full run: 20) | no | 5.00 | 63 % | 76 % |
| HoVer | GEPA | 5 | 0.30 | 21 | 5 | 0.71 | 81 of 145 | 6 (full run: 14) | no | 0.33 | 39 % | 46 % |
| HoVer | GEPA | 6 | 0.30 | 22 | 6 | 0.91 | never of 108 | 19 (full run: 19) | yes | 0.00 | 0 % | 0 % |

Mean over 8 runs: rollouts saved 26.7 %, reflections saved 30.3 %, validation loss 1.04, same program in 4 of 8.
