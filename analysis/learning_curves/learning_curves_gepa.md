# Validation learning curves of GEPA (Table 1 runs, Qwen3-8B)

Made by `plot_learning_curves.py`. Rollouts = GEPA's own counter, rebuilt from the run log; a candidate counts at the end of its own validation pass. Scores are validation scores (%), the set GEPA selects on, so the best-so-far curve never goes down; the test set is scored only for the final program.

| task | seed | n_val | budget | base | final best | gain | candidates | new bests | 90% of gain at | final best at | gain after 50% of budget | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | 0 | 300 | 6,871 | 46.33 | 65.33 | +19.00 | 21 | 4 | 3,798 (55%) | 3,798 (55%) | +3.66 |  |
| HotpotQA | 1 | 300 | 6,871 | 44.67 | 57.67 | +13.00 | 21 | 2 | 2,238 (33%) | 2,238 (33%) | +0.00 |  |
| HotpotQA | 2 | 300 | 6,871 | 46.67 | 64.00 | +17.33 | 20 | 4 | 2,994 (44%) | 5,148 (75%) | +1.67 |  |
| IFBench | 0 | 300 | 3,593 | 57.42 | 76.00 | +18.58 | 11 | 2 | 924 (26%) | 924 (26%) | +0.00 |  |
| IFBench | 1 | 300 | 3,593 | 63.69 | 78.17 | +14.48 | 11 | 5 | 2,190 (61%) | 2,496 (69%) | +3.42 |  |
| IFBench | 2 | 300 | 3,593 | 62.53 | 80.81 | +18.28 | 11 | 6 | 3,216 (90%) | 3,216 (90%) | +5.84 | † lost requests in search |
| HoVer | 0 | 300 | 7,051 | 36.00 | 49.33 | +13.33 | 21 | 6 | 3,894 (55%) | 4,560 (65%) | +2.33 | † lost requests in search |
| HoVer | 1 | 300 | 7,051 | 40.67 | 50.33 | +9.66 | 21 | 2 | 1,944 (28%) | 1,944 (28%) | +0.00 | † lost requests in search |
| HoVer | 2 | 300 | 7,051 | 35.33 | 52.33 | +17.00 | 21 | 4 | 5,052 (72%) | 5,706 (81%) | +3.66 |  |
| PUPA | 0 | 111 | 2,426 | 86.19 | 92.39 | +6.20 | 19 | 6 | 1,125 (46%) | 1,125 (46%) | +0.00 |  |
| PUPA | 1 | 111 | 2,426 | 90.25 | 92.91 | +2.66 | 19 | 4 | 1,734 (71%) | 2,367 (98%) | +0.34 |  |
| PUPA | 2 | 111 | 2,426 | 85.90 | 95.72 | +9.82 | 19 | 2 | 1,506 (62%) | 1,506 (62%) | +1.99 |  |
| AIME-2025 | 0 | 45 | 1,839 | 37.78 | 46.67 | +8.89 | 27 | 2 | 1,689 (92%) | 1,689 (92%) | +2.23 |  |
| AIME-2025 | 1 | 45 | 1,839 | 48.89 | 48.89 | +0.00 | 26 | 0 | no gain | 45 (2%) | +0.00 |  |
| AIME-2025 | 2 | 45 | 1,839 | 44.44 | 51.11 | +6.67 | 26 | 2 | 1,386 (75%) | 1,386 (75%) | +4.44 |  |
| LiveBench-Math | 0 | 121 | 1,839 | 58.16 | 62.82 | +4.66 | 13 | 2 | 1,487 (81%) | 1,487 (81%) | +1.09 |  |
| LiveBench-Math | 1 | 121 | 1,839 | 64.54 | 65.19 | +0.65 | 13 | 2 | 919 (50%) | 919 (50%) | +0.00 |  |
| LiveBench-Math | 2 | 121 | 1,839 | 51.77 | 57.14 | +5.37 | 13 | 2 | 919 (50%) | 919 (50%) | +0.00 |  |

Of the 18 runs, 11 still found a better program after half of the budget, 6 found their final best only after 75% of the budget, and 1 never beat the starting program (GEPA then returns the starting program).

## Checks

| task | seed | proposals on minibatch | merges tested | skipped iterations (no feedback / failed proposal) | rebuilt counter at the end | problems |
|---|---|---|---|---|---|---|
| HotpotQA | 0 | 77 | 0 | 16 / 0 | 7,062 | none |
| HotpotQA | 1 | 88 | 0 | 21 / 0 | 7,128 | none |
| HotpotQA | 2 | 142 | 0 | 25 / 0 | 7,152 | none |
| IFBench | 0 | 26 | 0 | 10 / 1 | 3,756 | none |
| IFBench | 1 | 31 | 0 | 9 / 0 | 3,786 | none |
| IFBench | 2 | 46 | 0 | 32 / 0 | 3,876 | none |
| HoVer | 0 | 97 | 0 | 4 / 0 | 7,182 | none |
| HoVer | 1 | 102 | 0 | 12 / 0 | 7,212 | none |
| HoVer | 2 | 111 | 0 | 9 / 0 | 7,266 | none |
| PUPA | 0 | 46 | 0 | 25 / 0 | 2,496 | none |
| PUPA | 1 | 48 | 0 | 52 / 1 | 2,508 | none |
| PUPA | 2 | 52 | 0 | 52 / 0 | 2,532 | none |
| AIME-2025 | 0 | 104 | 0 | 35 / 0 | 1,884 | none |
| AIME-2025 | 1 | 109 | 0 | 21 / 0 | 1,869 | none |
| AIME-2025 | 2 | 104 | 0 | 24 / 0 | 1,839 | none |
| LiveBench-Math | 0 | 30 | 0 | 10 / 0 | 1,874 | none |
| LiveBench-Math | 1 | 25 | 0 | 10 / 0 | 1,844 | none |
| LiveBench-Math | 2 | 25 | 0 | 7 / 0 | 1,844 | none |

Skipped iterations (no feedback, or the proposal failed) scored the parent on 3 examples, but GEPA does not count those calls against its budget, so they are not on the x axis either.
