# Early stopping of GEPA on all six tasks (plan 2.17, addendum of 2026-12-09)

The 18 runs are the ones P was chosen on (validation trajectories only), so these figures are descriptive; the fresh-seed runs of `stopping_result.md` are the test on unseen runs.

## One setting for all tasks: P = 0.3

Verdict (descriptive, see the plan): **positive**. Stopped minus full, unweighted mean of the 6 task means: +0.55 points (95 % interval -0.49 to +1.75; margin -2.0), with 34.2 % of the rollouts and 34.4 % of the reflection calls saved (mean of 18 runs; 11 of them return the same program at the stop).

| Task | test examples (groups) | stopped - full (points) | 95 % interval | rollouts saved | validation loss | same program |
|---|---|---|---|---|---|---|
| HotpotQA | 300 (300) | -0.67 | -1.56 to +0.22 | 28.8 % | 1.22 | 2 of 3 |
| HoVer | 300 (300) | -0.78 | -1.78 to +0.22 | 28.5 % | 1.22 | 2 of 3 |
| IFBench | 294 (294) | +0.00 | +0.00 to +0.00 | 14.2 % | 0.00 | 3 of 3 |
| LiveBench | 126 (126) | +0.01 | -2.38 to +2.44 | 28.6 % | 0.36 | 2 of 3 |
| AIME | 150 (30) | +5.56 | +0.22 to +12.00 | 63.2 % | 2.22 | 1 of 3 |
| PUPA | 221 (198) | -0.84 | -2.32 to +0.59 | 42.0 % | 0.78 | 1 of 3 |
| mean of the task means | | +0.55 | -0.49 to +1.75 | 34.2 % | 0.97 | 11 of 18 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | errors, metric errors, empty fields (stop; full) |
|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | 0 | 0.3 | 36 (93) | 50.6 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | {"n_errors": 3}; {"n_errors": 2} |
| HotpotQA | 1 | 0.3 | 80 (109) | 35.7 % | 0.00 | same program | same program | 57.33 | +0.00 | - |
| HotpotQA | 2 | 0.3 | None (167) | 0.0 % | 0.00 | same program | same program | 61.67 | +0.00 | - |
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | {"n_errors": 0}; {"n_errors": 1} |
| IFBench | 0 | 0.3 | 13 (37) | 42.5 % | 0.00 | same program | same program | 33.67 | +0.00 | - |
| IFBench | 1 | 0.3 | None (40) | 0.0 % | 0.00 | same program | same program | 31.29 | +0.00 | - |
| IFBench | 2 | 0.3 | None (78) | 0.0 % | 0.00 | same program | same program | 34.01 | +0.00 | - |
| LiveBench | 0 | 0.3 | 23 (40) | 55.8 % | 1.09 | 52.22 | 52.18 | 50.91 | +0.04 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 19}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 24} |
| LiveBench | 1 | 0.3 | 29 (35) | 15.4 % | 0.00 | same program | same program | 49.11 | +0.00 | - |
| LiveBench | 2 | 0.3 | 28 (32) | 14.4 % | 0.00 | same program | same program | 49.73 | +0.00 | - |
| AIME | 0 | 0.3 | 72 (139) | 57.8 % | 2.23 | 31.33 | 21.33 | 34.67 | +10.00 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 11}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 15} |
| AIME | 1 | 0.3 | 54 (130) | 67.6 % | 0.00 | same program | same program | 34.67 | +0.00 | - |
| AIME | 2 | 0.3 | 49 (128) | 64.3 % | 4.44 | 34.00 | 27.33 | 34.67 | +6.67 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 10}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 16} |
| PUPA | 0 | 0.3 | 61 (71) | 23.9 % | 0.00 | same program | same program | 92.86 | +0.00 | - |
| PUPA | 1 | 0.3 | 50 (101) | 40.9 % | 0.34 | 90.49 | 89.41 | 90.73 | +1.08 | {"empty_fields": {"llm_request": 1, "llm_response": 1, "response": 1}, "metric_errors": 0, "n_errors": 0}; {"empty_fields": {"llm_request": 0, "llm_response": 0, "response": 0}, "metric_errors": 0, "n_errors": 0} |
| PUPA | 2 | 0.3 | 26 (104) | 61.1 % | 1.99 | 90.51 | 94.12 | 93.53 | -3.61 | {"empty_fields": {"llm_request": 1, "llm_response": 1, "response": 1}, "metric_errors": 0, "n_errors": 0}; {"empty_fields": {"llm_request": 0, "llm_response": 0, "response": 0}, "metric_errors": 0, "n_errors": 0} |

## Leave one task out: each task with the P chosen on the other tasks

Verdict (descriptive, see the plan): **positive**. Stopped minus full, unweighted mean of the 6 task means: +0.19 points (95 % interval -0.87 to +1.43; margin -2.0), with 35.6 % of the rollouts and 36.4 % of the reflection calls saved (mean of 18 runs; 10 of them return the same program at the stop).

| Task | test examples (groups) | stopped - full (points) | 95 % interval | rollouts saved | validation loss | same program |
|---|---|---|---|---|---|---|
| HotpotQA | 300 (300) | -2.78 | -4.44 to -1.11 | 42.9 % | 1.78 | 1 of 3 |
| HoVer | 300 (300) | -0.78 | -1.78 to +0.22 | 28.5 % | 1.22 | 2 of 3 |
| IFBench | 294 (294) | +0.00 | +0.00 to +0.00 | 11.5 % | 0.00 | 3 of 3 |
| LiveBench | 126 (126) | +0.01 | -2.38 to +2.44 | 26.2 % | 0.36 | 2 of 3 |
| AIME | 150 (30) | +5.56 | +0.22 to +12.00 | 67.6 % | 2.22 | 1 of 3 |
| PUPA | 221 (198) | -0.84 | -2.32 to +0.59 | 37.2 % | 0.78 | 1 of 3 |
| mean of the task means | | +0.19 | -0.87 to +1.43 | 35.6 % | 1.06 | 10 of 18 |

| Task | seed | P | stop before iteration (of) | rollouts saved | validation loss | test: stop | test: full (same job) | full, logged by the run | stop - full | errors, metric errors, empty fields (stop; full) |
|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | 0 | 0.25 | 34 (93) | 55.0 % | 3.66 | 61.00 | 63.00 | 62.33 | -2.00 | {"n_errors": 3}; {"n_errors": 2} |
| HotpotQA | 1 | 0.25 | 62 (109) | 41.0 % | 0.00 | same program | same program | 57.33 | +0.00 | - |
| HotpotQA | 2 | 0.25 | 120 (167) | 32.7 % | 1.67 | 60.67 | 67.00 | 61.67 | -6.33 | {"n_errors": 3}; {"n_errors": 4} |
| HoVer | 0 | 0.3 | 95 (101) | 4.6 % | 0.00 | same program | same program | 48.67 | +0.00 | - |
| HoVer | 1 | 0.3 | 63 (114) | 41.3 % | 0.00 | same program | same program | 51.00 | +0.00 | - |
| HoVer | 2 | 0.3 | 87 (120) | 39.6 % | 3.66 | 49.00 | 51.33 | 53.33 | -2.33 | {"n_errors": 0}; {"n_errors": 1} |
| IFBench | 0 | 0.35 | 15 (37) | 34.4 % | 0.00 | same program | same program | 33.67 | +0.00 | - |
| IFBench | 1 | 0.35 | None (40) | 0.0 % | 0.00 | same program | same program | 31.29 | +0.00 | - |
| IFBench | 2 | 0.35 | None (78) | 0.0 % | 0.00 | same program | same program | 34.01 | +0.00 | - |
| LiveBench | 0 | 0.35 | 24 (40) | 49.0 % | 1.09 | 52.22 | 52.18 | 50.91 | +0.04 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 19}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 24} |
| LiveBench | 1 | 0.35 | 30 (35) | 15.1 % | 0.00 | same program | same program | 49.11 | +0.00 | - |
| LiveBench | 2 | 0.35 | 28 (32) | 14.4 % | 0.00 | same program | same program | 49.73 | +0.00 | - |
| AIME | 0 | 0.25 | 64 (139) | 64.2 % | 2.23 | 31.33 | 21.33 | 34.67 | +10.00 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 11}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 15} |
| AIME | 1 | 0.25 | 48 (130) | 71.3 % | 0.00 | same program | same program | 34.67 | +0.00 | - |
| AIME | 2 | 0.25 | 47 (128) | 67.4 % | 4.44 | 34.00 | 27.33 | 34.67 | +6.67 | {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 10}; {"empty_fields": {"answer": 0}, "metric_errors": 0, "n_errors": 16} |
| PUPA | 0 | 0.35 | 63 (71) | 19.0 % | 0.00 | same program | same program | 92.86 | +0.00 | - |
| PUPA | 1 | 0.35 | 52 (101) | 36.2 % | 0.34 | 90.49 | 89.41 | 90.73 | +1.08 | {"empty_fields": {"llm_request": 1, "llm_response": 1, "response": 1}, "metric_errors": 0, "n_errors": 0}; {"empty_fields": {"llm_request": 0, "llm_response": 0, "response": 0}, "metric_errors": 0, "n_errors": 0} |
| PUPA | 2 | 0.35 | 28 (104) | 56.5 % | 1.99 | 90.51 | 94.12 | 93.53 | -3.61 | {"empty_fields": {"llm_request": 1, "llm_response": 1, "response": 1}, "metric_errors": 0, "n_errors": 0}; {"empty_fields": {"llm_request": 0, "llm_response": 0, "response": 0}, "metric_errors": 0, "n_errors": 0} |

