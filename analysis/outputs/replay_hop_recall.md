# Per-hop recall on the test sets (plan section 2.15, Q5)

56 runs found, 36 verified (every logged metric value equals the recomputed one), 20 excluded: authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_qwen3-8b: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Baseline_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA-MERGE_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA-MERGE_qwen3-8b: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_qwen3-8b: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_qwen3-8b: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_Baseline_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_Baseline_qwen3-8b: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA-MERGE_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA-MERGE_qwen3-8b: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA_qwen3-8b: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_MIPROv2-Heavy_gpt-41-mini: no predictions in the test log; authors/authors/seed_0/hoverBench_HoverMultiHop_MIPROv2-Heavy_qwen3-8b: no predictions in the test log.

## Verification

| run | records | unique examples | disagreements | note |
|---|---|---|---|---|
| ours/table1_h100/seed_0/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_0/HotpotQABench_HotpotMultiHop_GEPA-MERGE_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_0/HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_0/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_0/hoverBench_HoverMultiHop_Baseline_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_0/hoverBench_HoverMultiHop_GEPA-MERGE_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_0/hoverBench_HoverMultiHop_GEPA_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_0/hoverBench_HoverMultiHop_MIPROv2-Heavy_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/HotpotQABench_HotpotMultiHop_GEPA-MERGE_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_1/HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/hoverBench_HoverMultiHop_Baseline_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/hoverBench_HoverMultiHop_GEPA-MERGE_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/hoverBench_HoverMultiHop_GEPA_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_1/hoverBench_HoverMultiHop_MIPROv2-Heavy_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_2/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_2/HotpotQABench_HotpotMultiHop_GEPA-MERGE_qwen3-8b | 294 | 294 | 0 | 6 test examples without a record |
| ours/table1_h100/seed_2/HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 294 | 294 | 0 | 6 test examples without a record |
| ours/table1_h100/seed_2/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table1_h100/seed_2/hoverBench_HoverMultiHop_Baseline_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_2/hoverBench_HoverMultiHop_GEPA-MERGE_qwen3-8b | 302 | 300 | 0 |  |
| ours/table1_h100/seed_2/hoverBench_HoverMultiHop_GEPA_qwen3-8b | 300 | 300 | 0 |  |
| ours/table1_h100/seed_2/hoverBench_HoverMultiHop_MIPROv2-Heavy_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_0/HotpotQABench_HotpotMultiHop_Abl-BeamSearch_qwen3-8b | 300 | 299 | 0 | 1 test examples without a record |
| ours/table3/seed_0/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_qwen3-8b | 298 | 298 | 0 | 2 test examples without a record |
| ours/table3/seed_0/hoverBench_HoverMultiHop_Abl-BeamSearch_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_0/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table3/seed_1/HotpotQABench_HotpotMultiHop_Abl-BeamSearch_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_1/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_qwen3-8b | 299 | 299 | 0 | 1 test examples without a record |
| ours/table3/seed_1/hoverBench_HoverMultiHop_Abl-BeamSearch_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_1/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_2/HotpotQABench_HotpotMultiHop_Abl-BeamSearch_qwen3-8b | 298 | 298 | 0 | 2 test examples without a record |
| ours/table3/seed_2/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_qwen3-8b | 298 | 298 | 0 | 2 test examples without a record |
| ours/table3/seed_2/hoverBench_HoverMultiHop_Abl-BeamSearch_qwen3-8b | 300 | 300 | 0 |  |
| ours/table3/seed_2/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_qwen3-8b | 302 | 300 | 0 |  |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Abl-SelectBestCandidate_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Baseline_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_Baseline_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA-MERGE_gpt-41-mini | 299 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA-MERGE_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 294 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/HotpotQABench_HotpotMultiHop_MIPROv2-Heavy_qwen3-8b | 299 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_gpt-41-mini | 299 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_Abl-SelectBestCandidate_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_Baseline_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_Baseline_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA-MERGE_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA-MERGE_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_GEPA_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_MIPROv2-Heavy_gpt-41-mini | 300 |  |  |  FAIL: no predictions in the test log |
| authors/authors/seed_0/hoverBench_HoverMultiHop_MIPROv2-Heavy_qwen3-8b | 300 |  |  |  FAIL: no predictions in the test log |

## Recall after each hop, per optimizer (mean over the verified runs; our runs = 3 seeds of Qwen3-8B)

### HotpotQA

| set | model | optimizer | runs | recall after hop 1 | recall after hop 2 | all gold found | test score | P(correct, all found) | P(correct, not all found) | found&correct / found&wrong / missing&correct / missing&wrong (sum over runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | Qwen3-8B | Baseline | 3 | 0.625 | 0.732 | 0.552 | 38.82 | 0.500 | 0.251 | 248 / 248 / 101 / 302 |
| ours | Qwen3-8B | MIPROv2 | 3 | 0.625 | 0.753 | 0.590 | 58.46 | 0.772 | 0.315 | 409 / 121 / 116 / 252 |
| ours | Qwen3-8B | GEPA | 3 | 0.627 | 0.798 | 0.675 | 60.93 | 0.757 | 0.301 | 457 / 146 / 87 / 203 |
| ours | Qwen3-8B | GEPA+Merge | 3 | 0.626 | 0.770 | 0.624 | 58.07 | 0.740 | 0.311 | 413 / 144 / 105 / 230 |
| ours | Qwen3-8B | SelectBest | 3 | 0.626 | 0.784 | 0.651 | 57.10 | 0.734 | 0.262 | 428 / 155 / 83 / 229 |
| ours | Qwen3-8B | Beam | 3 | 0.625 | 0.770 | 0.627 | 54.64 | 0.714 | 0.262 | 401 / 161 / 89 / 246 |

### HoVer

| set | model | optimizer | runs | recall after hop 1 | recall after hop 2 | recall after hop 3 | all gold found | test score |
|---|---|---|---|---|---|---|---|---|
| ours | Qwen3-8B | Baseline | 3 | 0.556 | 0.654 | 0.703 | 0.371 | 37.11 |
| ours | Qwen3-8B | MIPROv2 | 3 | 0.556 | 0.684 | 0.747 | 0.458 | 45.78 |
| ours | Qwen3-8B | GEPA | 3 | 0.556 | 0.698 | 0.767 | 0.510 | 51.00 |
| ours | Qwen3-8B | GEPA+Merge | 3 | 0.556 | 0.709 | 0.771 | 0.503 | 50.33 |
| ours | Qwen3-8B | SelectBest | 3 | 0.555 | 0.700 | 0.763 | 0.503 | 50.28 |
| ours | Qwen3-8B | Beam | 3 | 0.556 | 0.691 | 0.772 | 0.519 | 51.89 |

## H5a / H5b: GEPA − Baseline in final-hop recall (our Qwen3-8B runs, paired by seed and example)

| task | seeds | per-seed Δ recall (GEPA − Baseline) | mean Δ [95 % per-example bootstrap] | one-sided paired t over seeds (H1: Δ > 0) | Δ all-found | Δ test score |
|---|---|---|---|---|---|---|
| HotpotQA | 3 | +0.074, +0.050, +0.072 | +0.065 [+0.050, +0.080] | t = 8.61, p = 0.0066 | +0.140, +0.100, +0.130 | +23.41, +19.33, +23.21 |
| HoVer | 3 | +0.043, +0.070, +0.078 | +0.064 [+0.051, +0.077] | t = 6.11, p = 0.0129 | +0.103, +0.157, +0.157 | +10.33, +15.67, +15.67 |

The per-example bootstrap pools the three seeds' paired differences (900 pairs); the one-sided t uses the three per-seed means (df = 2). Holm over the three confirmatory tests (H2, H5a, H5b) is applied in the plan text.

## All optimizers − Baseline, final-hop recall and test score (our runs, mean of per-seed differences)

| task | optimizer | Δ final-hop recall per seed | Δ all-found per seed | Δ test score per seed |
|---|---|---|---|---|
| HotpotQA | MIPROv2 | +0.018, +0.020, +0.025 | +0.033, +0.043, +0.040 | +17.06, +22.33, +19.46 |
| HotpotQA | GEPA | +0.074, +0.050, +0.072 | +0.140, +0.100, +0.130 | +23.41, +19.33, +23.21 |
| HotpotQA | GEPA+Merge | +0.057, +0.020, +0.037 | +0.120, +0.040, +0.061 | +21.40, +17.06, +18.37 |
| HotpotQA | SelectBest | +0.077, +0.042, +0.037 | +0.151, +0.090, +0.057 | +18.12, +17.06, +19.13 |
| HotpotQA | Beam | +0.050, +0.030, +0.034 | +0.110, +0.067, +0.051 | +14.05, +10.33, +23.57 |
| HoVer | MIPROv2 | +0.018, +0.060, +0.054 | +0.040, +0.133, +0.087 | +4.00, +13.33, +8.67 |
| HoVer | GEPA | +0.043, +0.070, +0.078 | +0.103, +0.157, +0.157 | +10.33, +15.67, +15.67 |
| HoVer | GEPA+Merge | +0.057, +0.077, +0.070 | +0.103, +0.157, +0.137 | +10.33, +15.67, +13.67 |
| HoVer | SelectBest | +0.056, +0.047, +0.078 | +0.124, +0.117, +0.157 | +12.37, +11.67, +15.67 |
| HoVer | Beam | +0.060, +0.081, +0.067 | +0.130, +0.183, +0.130 | +13.00, +18.33, +13.00 |
