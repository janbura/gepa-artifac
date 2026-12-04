# Replay results (plan section 2.15): Q1 to Q4

Input: analysis/outputs/replay_parsed.json.gz, 87 GEPA-family runs (51 unseen = Table 3 + authors', 36 exploratory = our Table 1 and PUPA block). Bootstrap over runs, B = 10000, seed 0; 1000 random subsets, seed 0.

## Q1. Share of the rollout budget spent on full validation passes

GEPA's accounting: a validation pass costs n_val (base pass included), a proposal 6 (parent and child on the 3-example minibatch), a merge test 5. Metric-log column: logged metric calls on the validation and train splits (examples whose program raised are not logged).

| set | task | model | optimizer | runs | share of budget in validation passes, mean (min–max) | metric-log share, mean | logged calls / budget, mean |
|---|---|---|---|---|---|---|---|
| exploratory | AIME | Qwen3-8B | GEPA | 3 | 0.660 (0.650–0.669) | 0.565 | 0.849 |
| exploratory | AIME | Qwen3-8B | GEPA+Merge | 3 | 0.698 (0.650–0.792) | 0.600 | 0.867 |
| exploratory | HoVer | Qwen3-8B | GEPA | 3 | 0.914 (0.908–0.919) | 0.905 | 1.007 |
| exploratory | HoVer | Qwen3-8B | GEPA+Merge | 3 | 0.917 (0.902–0.933) | 0.915 | 1.008 |
| exploratory | HotpotQA | Qwen3-8B | GEPA | 3 | 0.914 (0.881–0.935) | 0.903 | 1.005 |
| exploratory | HotpotQA | Qwen3-8B | GEPA+Merge | 3 | 0.943 (0.939–0.948) | 0.944 | 0.998 |
| exploratory | IFBench | Qwen3-8B | GEPA | 3 | 0.946 (0.929–0.958) | 0.930 | 0.983 |
| exploratory | IFBench | Qwen3-8B | GEPA+Merge | 3 | 0.937 (0.918–0.949) | 0.922 | 0.982 |
| exploratory | LiveBench | Qwen3-8B | GEPA | 3 | 0.914 (0.904–0.919) | 0.897 | 0.906 |
| exploratory | LiveBench | Qwen3-8B | GEPA+Merge | 3 | 0.882 (0.868–0.898) | 0.856 | 0.904 |
| exploratory | PUPA | Qwen3-8B | GEPA | 3 | 0.884 (0.877–0.889) | 0.752 | 1.089 |
| exploratory | PUPA | Qwen3-8B | GEPA+Merge | 3 | 0.892 (0.884–0.901) | 0.772 | 1.079 |
| unseen | AIME | GPT-4.1 mini | GEPA | 1 | 0.677 (0.677–0.677) | 0.629 | 1.147 |
| unseen | HoVer | GPT-4.1 mini | GEPA | 1 | 0.902 (0.902–0.902) | 0.894 | 1.006 |
| unseen | HoVer | GPT-4.1 mini | GEPA+Merge | 1 | 0.916 (0.916–0.916) | 0.917 | 1.003 |
| unseen | HoVer | GPT-4.1 mini | SelectBest | 1 | 0.929 (0.929–0.929) | 0.919 | 1.007 |
| unseen | HoVer | Qwen3-8B | Beam | 3 | 0.905 (0.893–0.924) | 0.888 | 1.020 |
| unseen | HoVer | Qwen3-8B | GEPA | 1 | 0.922 (0.922–0.922) | 0.915 | 1.011 |
| unseen | HoVer | Qwen3-8B | GEPA+Merge | 1 | 0.954 (0.954–0.954) | 0.953 | 1.004 |
| unseen | HoVer | Qwen3-8B | SelectBest | 4 | 0.903 (0.893–0.910) | 0.890 | 1.015 |
| unseen | HotpotQA | GPT-4.1 mini | GEPA | 1 | 0.910 (0.910–0.910) | 0.895 | 1.017 |
| unseen | HotpotQA | GPT-4.1 mini | GEPA+Merge | 1 | 0.936 (0.936–0.936) | 0.926 | 1.016 |
| unseen | HotpotQA | GPT-4.1 mini | SelectBest | 1 | 0.873 (0.873–0.873) | 0.846 | 1.031 |
| unseen | HotpotQA | Qwen3-8B | Beam | 3 | 0.900 (0.893–0.910) | 0.888 | 1.006 |
| unseen | HotpotQA | Qwen3-8B | GEPA | 1 | 0.888 (0.888–0.888) | 0.874 | 1.003 |
| unseen | HotpotQA | Qwen3-8B | GEPA+Merge | 1 | 0.940 (0.940–0.940) | 0.941 | 0.997 |
| unseen | HotpotQA | Qwen3-8B | SelectBest | 4 | 0.925 (0.896–0.941) | 0.917 | 1.003 |
| unseen | IFBench | GPT-4.1 mini | GEPA | 1 | 0.952 (0.952–0.952) | 0.932 | 1.023 |
| unseen | IFBench | GPT-4.1 mini | GEPA+Merge | 1 | 0.962 (0.962–0.962) | 0.950 | 1.018 |
| unseen | IFBench | GPT-4.1 mini | SelectBest | 1 | 0.945 (0.945–0.945) | 0.919 | 1.029 |
| unseen | IFBench | Qwen3-8B | Beam | 3 | 0.942 (0.926–0.951) | 0.925 | 0.998 |
| unseen | IFBench | Qwen3-8B | GEPA | 1 | 0.936 (0.936–0.936) | 0.907 | 0.982 |
| unseen | IFBench | Qwen3-8B | GEPA+Merge | 1 | 0.966 (0.966–0.966) | 0.969 | 0.986 |
| unseen | IFBench | Qwen3-8B | SelectBest | 4 | 0.919 (0.887–0.940) | 0.886 | 1.014 |
| unseen | LiveBench | GPT-4.1 mini | GEPA | 1 | 0.895 (0.895–0.895) | 0.876 | 1.026 |
| unseen | LiveBench | GPT-4.1 mini | GEPA+Merge | 1 | 0.893 (0.893–0.893) | 0.879 | 1.020 |
| unseen | PUPA | GPT-4.1 mini | GEPA | 1 | 0.869 (0.869–0.869) | 0.733 | 1.098 |
| unseen | PUPA | GPT-4.1 mini | GEPA+Merge | 1 | 0.889 (0.889–0.889) | 0.741 | 1.108 |
| unseen | PUPA | GPT-4.1 mini | SelectBest | 1 | 0.852 (0.852–0.852) | 0.690 | 1.143 |
| unseen | PUPA | Qwen3-8B | Beam | 3 | 0.863 (0.840–0.881) | 0.715 | 1.118 |
| unseen | PUPA | Qwen3-8B | GEPA | 1 | 0.883 (0.883–0.883) | 0.782 | 1.041 |
| unseen | PUPA | Qwen3-8B | GEPA+Merge | 1 | 0.890 (0.890–0.890) | 0.799 | 1.048 |
| unseen | PUPA | Qwen3-8B | SelectBest | 4 | 0.856 (0.822–0.917) | 0.731 | 1.085 |

All 87 runs: validation share of the budget 0.650 to 0.966, mean 0.891.

## Q2. Does the 3-example gate predict the full-validation change?

Children that passed the gate (merged candidates excluded, reported below). Positive = full validation score above the parent's.

| set | runs | children | positive | zero | negative | positive rate [95 % CI] | Spearman(minibatch gain, val gain) |
|---|---|---|---|---|---|---|---|
| unseen (confirmatory, H2) | 51 | 862 | 371 | 31 | 460 | 0.430 [0.385, 0.482] | 0.031 |
| unseen, GPT-4.1 mini | 15 | 250 | 120 | 7 | 123 | 0.480 [0.377, 0.587] | -0.038 |
| unseen, Qwen3-8B | 36 | 612 | 251 | 24 | 337 | 0.410 [0.360, 0.463] | 0.064 |
| unseen, Beam | 12 | 210 | 93 | 8 | 109 | 0.443 [0.372, 0.521] | -0.055 |
| unseen, GEPA | 10 | 181 | 101 | 6 | 74 | 0.558 [0.436, 0.672] | 0.063 |
| unseen, GEPA+Merge | 9 | 121 | 71 | 6 | 44 | 0.587 [0.500, 0.681] | -0.117 |
| unseen, SelectBest | 20 | 350 | 106 | 11 | 233 | 0.303 [0.265, 0.342] | 0.126 |
| unseen, AIME | 1 | 27 | 8 | 3 | 16 | 0.296 [0.296, 0.296] | 0.148 |
| unseen, HoVer | 12 | 238 | 109 | 8 | 121 | 0.458 [0.361, 0.566] | -0.041 |
| unseen, HotpotQA | 12 | 232 | 90 | 18 | 124 | 0.388 [0.321, 0.467] | 0.051 |
| unseen, IFBench | 12 | 123 | 63 | 1 | 59 | 0.512 [0.419, 0.608] | 0.219 |
| unseen, LiveBench | 2 | 26 | 18 | 0 | 8 | 0.692 [0.615, 0.769] | -0.142 |
| unseen, PUPA | 12 | 216 | 83 | 1 | 132 | 0.384 [0.288, 0.484] | -0.075 |
| exploratory (our Table 1, PUPA block) | 36 | 614 | 292 | 30 | 292 | 0.476 [0.411, 0.544] | 0.042 |
| exploratory, AIME | 6 | 163 | 46 | 14 | 103 | 0.282 [0.185, 0.400] | 0.060 |
| exploratory, HoVer | 6 | 105 | 66 | 6 | 33 | 0.629 [0.571, 0.686] | 0.111 |
| exploratory, HotpotQA | 6 | 102 | 56 | 9 | 37 | 0.549 [0.486, 0.600] | -0.013 |
| exploratory, IFBench | 6 | 59 | 42 | 0 | 17 | 0.712 [0.600, 0.833] | 0.106 |
| exploratory, LiveBench | 6 | 78 | 36 | 0 | 42 | 0.462 [0.410, 0.513] | -0.015 |
| exploratory, PUPA | 6 | 107 | 46 | 1 | 60 | 0.430 [0.279, 0.611] | 0.121 |
| all 87 runs (descriptive) | 87 | 1476 | 663 | 61 | 752 | 0.449 [0.409, 0.489] | 0.037 |

Merged candidates (GEPA+Merge, parent = the better of the two): 24 of 94 above the better parent, rate 0.255 [0.183, 0.327].

**H2** (positive rate on the unseen runs below 0.75): rate 0.430, 95 % interval [0.385, 0.482]; upper bound below 0.75 → H2 supported (Holm over 3 tests applied in the plan text).

## Q3. Rule (b): stop a child's validation pass after the first 50 examples if it trails its parent

S50 = validation indices 0 to 49 (a seeded shuffle, so a random subset); strict rule. Saved = n_val − 50 rollouts per stopped child, as a share of the candidates' validation rollouts. Wrong stop = stopped child that beats its parent on the full set. Lineage stop = the returned program or one of its ancestors would have been stopped.

| set | runs | children | stopped | saved share [95 % CI] | improving children | wrongly stopped (share of improving) [95 % CI] | runs with a lineage stop | random S50: saved share mean (p5–p95) | random S50: wrong share mean (p5–p95) |
|---|---|---|---|---|---|---|---|---|---|
| all runs with n_val > 50 | 80 | 1380 | 595 | 0.322 [0.293, 0.351] | 633 | 141 (0.223) [0.190, 0.255] | 55 of 80 | 0.311 (0.179–0.437) | 0.204 (0.021–0.432) |
| our Qwen3-8B runs (decision rule) | 54 | 929 | 421 | 0.332 [0.295, 0.370] | 418 | 89 (0.213) [0.173, 0.256] | 40 of 54 | 0.311 (0.181–0.437) | 0.209 (0.024–0.437) |
| ours, HotpotQA | 12 | 247 | 114 | 0.385 [0.312, 0.452] | 102 | 16 (0.157) [0.083, 0.244] | 8 of 12 | 0.331 (0.186–0.469) | 0.170 (0.007–0.360) |
| authors, HotpotQA | 6 | 122 | 45 | 0.307 [0.239, 0.382] | 53 | 12 (0.226) [0.111, 0.318] | 5 of 6 | 0.303 (0.151–0.438) | 0.163 (0.000–0.354) |
| ours, HoVer | 12 | 251 | 87 | 0.289 [0.231, 0.360] | 120 | 23 (0.192) [0.147, 0.238] | 10 of 12 | 0.313 (0.163–0.462) | 0.215 (0.032–0.432) |
| authors, HoVer | 6 | 126 | 53 | 0.351 [0.291, 0.407] | 66 | 20 (0.303) [0.229, 0.377] | 6 of 6 | 0.313 (0.166–0.451) | 0.232 (0.045–0.439) |
| ours, IFBench | 12 | 129 | 52 | 0.336 [0.263, 0.410] | 77 | 18 (0.234) [0.148, 0.324] | 9 of 12 | 0.309 (0.162–0.454) | 0.202 (0.019–0.432) |
| authors, IFBench | 6 | 66 | 20 | 0.253 [0.114, 0.417] | 30 | 7 (0.233) [0.069, 0.409] | 2 of 6 | 0.393 (0.227–0.543) | 0.228 (0.000–0.512) |
| ours, PUPA | 12 | 224 | 128 | 0.314 [0.266, 0.360] | 83 | 22 (0.265) [0.138, 0.382] | 8 of 12 | 0.297 (0.212–0.378) | 0.225 (0.039–0.464) |
| authors, PUPA | 6 | 111 | 49 | 0.243 [0.191, 0.300] | 48 | 11 (0.229) [0.132, 0.324] | 1 of 6 | 0.280 (0.179–0.368) | 0.167 (0.013–0.368) |
| ours, LiveBench | 6 | 78 | 40 | 0.301 [0.241, 0.354] | 36 | 10 (0.278) [0.184, 0.389] | 5 of 6 | 0.301 (0.188–0.406) | 0.255 (0.028–0.561) |
| authors, LiveBench | 2 | 26 | 7 | 0.158 [0.135, 0.181] | 18 | 2 (0.111) [0.100, 0.125] | 1 of 2 | 0.188 (0.090–0.293) | 0.150 (0.000–0.450) |
| all, GEPA | 24 | 408 | 156 | 0.265 [0.224, 0.307] | 231 | 52 (0.225) [0.167, 0.280] | 16 of 24 | 0.275 (0.158–0.389) | 0.184 (0.019–0.409) |
| all, GEPA+Merge | 24 | 412 | 169 | 0.306 [0.260, 0.347] | 203 | 47 (0.232) [0.178, 0.291] | 16 of 24 | 0.273 (0.149–0.395) | 0.198 (0.010–0.424) |
| all, SelectBest | 20 | 350 | 180 | 0.390 [0.314, 0.460] | 106 | 24 (0.226) [0.139, 0.322] | 13 of 20 | 0.392 (0.219–0.541) | 0.224 (0.033–0.458) |
| all, Beam | 12 | 210 | 90 | 0.341 [0.288, 0.398] | 93 | 18 (0.194) [0.137, 0.250] | 10 of 12 | 0.327 (0.213–0.444) | 0.223 (0.025–0.451) |

Per task and seed (our runs), lineage stops: HotpotQA GEPA+Merge seed_0: 2; HotpotQA GEPA seed_0: 1; IFBench GEPA+Merge seed_0: 1; LiveBench GEPA+Merge seed_0: 1; LiveBench GEPA seed_0: 1; HoVer GEPA+Merge seed_0: 1; HoVer GEPA seed_0: 1; IFBench GEPA+Merge seed_1: 2; IFBench GEPA seed_1: 1; LiveBench GEPA seed_1: 2; HoVer GEPA+Merge seed_1: 2; HoVer GEPA seed_1: 1; HotpotQA GEPA+Merge seed_2: 1; HotpotQA GEPA seed_2: 2; LiveBench GEPA+Merge seed_2: 1; LiveBench GEPA seed_2: 1; HoVer GEPA+Merge seed_2: 1; HoVer GEPA seed_2: 2; PUPA GEPA+Merge seed_0: 1; PUPA GEPA seed_0: 1; PUPA GEPA+Merge seed_1: 1; PUPA GEPA seed_1: 2; HotpotQA Beam seed_0: 3; HotpotQA SelectBest seed_0: 2; IFBench Beam seed_0: 2; IFBench SelectBest seed_0: 1; PUPA SelectBest seed_0: 3; HoVer Beam seed_0: 2; HoVer SelectBest seed_0: 2; HotpotQA Beam seed_1: 1; IFBench Beam seed_1: 3; IFBench SelectBest seed_1: 1; PUPA Beam seed_1: 1; HoVer Beam seed_1: 2; HotpotQA Beam seed_2: 2; IFBench Beam seed_2: 3; IFBench SelectBest seed_2: 3; PUPA Beam seed_2: 1; PUPA SelectBest seed_2: 3; HoVer SelectBest seed_2: 1.

**Decision rule (b)** on our runs: saved share 0.332 (≥ 0.25 needed), wrongly stopped share of improving children 0.213 (≤ 0.10 needed), most seeds with a lineage stop in one task and optimizer: 3 (≤ 1 needed) → rule (b) does not qualify for the confirmation run.

## Q4. Rule (a): search on the first 100 validation examples, re-score the five best on the rest

S100 = indices 0 to 99. Decision flip = the sign of child − parent differs between S100 and the full set. Final pick = the five programs best on S100 (base included; ties: older) re-scored on the remaining examples, the best of those (ties: older), compared with the program GEPA returned.

| set | runs | children | flips [95 % CI] | runs where the pick changes | mean Δ full-set score of the pick vs the returned program (points, changed runs) |
|---|---|---|---|---|---|
| all runs with n_val > 100 | 80 | 1380 | 0.210 [0.180, 0.241] | 33 of 80 | -1.19 |
| our Qwen3-8B runs (decision rule) | 54 | 929 | 0.203 [0.167, 0.242] | 22 of 54 | -1.06 |
| ours, HotpotQA | 12 | 247 | 0.231 [0.161, 0.301] | 4 of 12 | -0.33 |
| authors, HotpotQA | 6 | 122 | 0.287 [0.240, 0.341] | 2 of 6 | -1.00 |
| ours, HoVer | 12 | 251 | 0.275 [0.202, 0.344] | 2 of 12 | -1.50 |
| authors, HoVer | 6 | 126 | 0.262 [0.181, 0.350] | 1 of 6 | -0.33 |
| ours, IFBench | 12 | 129 | 0.279 [0.227, 0.339] | 3 of 12 | -0.44 |
| authors, IFBench | 6 | 66 | 0.318 [0.152, 0.500] | 1 of 6 | -2.36 |
| ours, PUPA | 12 | 224 | 0.076 [0.048, 0.107] | 7 of 12 | -0.52 |
| authors, PUPA | 6 | 111 | 0.081 [0.037, 0.123] | 5 of 6 | -1.30 |
| ours, LiveBench | 6 | 78 | 0.128 [0.026, 0.231] | 6 of 6 | -2.35 |
| authors, LiveBench | 2 | 26 | 0.115 [0.077, 0.154] | 2 of 2 | -2.33 |

PUPA (n_val 111) and LiveBench (121) leave only 11 and 21 examples for the re-scoring; their rows are shown but the rule was written for 300-example sets.

**Decision rule (a)** on our runs: fewest seeds with an unchanged pick in one task and optimizer: 0 (≥ 2 needed), decision flips 0.203 (≤ 0.20 needed) → rule (a) does not qualify.

