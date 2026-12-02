# Stage 3: retriever transfer on HoVer (BM25 → E5)

Unit = one test example; a program's score = mean over its 3 evaluations; failed examples score 0. BM25 = Table 1; E5 = the same saved programs evaluated with E5 (stage 2 for HoVer, stage 4 for HotpotQA).

## 1. Scores (test set, %)

| program | BM25: 3 evaluations | mean | E5: 3 evaluations | mean | E5 − BM25 |
|---|---|---|---|---|---|
| Baseline | 38.33 / 35.33 / 37.67 | 37.11 | 37.67 / 40.00 / 38.33 | 38.67 | +1.56 |
| MIPROv2 | 42.33 / 48.67 / 46.33 | 45.78 | 47.67 / 51.33 / 48.67 | 49.22 | +3.44 |
| GEPA | 48.67 / 51.00 / 53.33 | 51.00 | 48.00 / 53.67 / 53.33 | 51.67 | +0.67 |

Calibration: the Baseline rerun on BM25 in the E5 job scored 35.33 (not pooled).

## 2. Paired tests over examples (points; Holm over the 5 tests)

| comparison | mean | 95 % CI | p | p (Holm) |
|---|---|---|---|---|
| GEPA − Baseline on E5 | +13.00 | +9.33 to +16.67 | 0.0001 | 0.0005 |
| MIPROv2 − Baseline on E5 | +10.56 | +7.22 to +13.89 | 0.0001 | 0.0005 |
| GEPA − MIPROv2 on E5 | +2.44 | -0.44 to +5.33 | 0.1065 | 0.3195 |
| GEPA: gain on E5 − gain on BM25 | -0.89 | -5.11 to +3.33 | 0.7190 | 0.7695 |
| MIPROv2: gain on E5 − gain on BM25 | +1.89 | -2.00 to +5.89 | 0.3848 | 0.7695 |

| program | gain on BM25 | gain on E5 | share of the BM25 gain kept on E5 (95 % CI) |
|---|---|---|---|
| MIPROv2 | +8.67 | +10.56 | 122 % (80 % to 193 %) |
| GEPA | +13.89 | +13.00 | 94 % (67 % to 127 %) |

## 3. Recall of gold documents after each hop (mean over examples and evaluations)

| program | retriever | hop 1 | hop 2 | hop 3 | all found |
|---|---|---|---|---|---|
| Baseline | BM25 (Table 1) | 0.556 | 0.654 | 0.703 | 37.1 % |
| Baseline | E5, same queries (1b, open-loop) | 0.566 | 0.677 | 0.725 | 37.9 % |
| Baseline | E5 (closed loop) | 0.566 | 0.680 | 0.725 | 38.7 % |
| MIPROv2 | BM25 (Table 1) | 0.556 | 0.684 | 0.747 | 45.8 % |
| MIPROv2 | E5, same queries (1b, open-loop) | 0.566 | 0.713 | 0.777 | 46.9 % |
| MIPROv2 | E5 (closed loop) | 0.565 | 0.708 | 0.766 | 49.3 % |
| GEPA | BM25 (Table 1) | 0.556 | 0.698 | 0.767 | 51.0 % |
| GEPA | E5, same queries (1b, open-loop) | 0.566 | 0.741 | 0.795 | 52.7 % |
| GEPA | E5 (closed loop) | 0.565 | 0.729 | 0.782 | 51.7 % |

## 4. Query style (generated queries; BM25 = Table 1's queries from the 1b replay, E5 = stage 2 logs)

| program | retriever | hop | queries | words | question form | words copied from the input | named entities |
|---|---|---|---|---|---|---|---|
| Baseline | BM25 | 2 | 900 | 23.3 | 99 % | 49 % | 2.64 |
| Baseline | BM25 | 3 | 900 | 25.3 | 98 % | 51 % | 2.92 |
| Baseline | E5 | 2 | 897 | 23.2 | 99 % | 50 % | 2.67 |
| Baseline | E5 | 3 | 897 | 24.8 | 99 % | 53 % | 2.96 |
| MIPROv2 | BM25 | 2 | 900 | 28.5 | 100 % | 41 % | 3.03 |
| MIPROv2 | BM25 | 3 | 900 | 36.7 | 69 % | 41 % | 4.07 |
| MIPROv2 | E5 | 2 | 897 | 28.5 | 100 % | 41 % | 3.07 |
| MIPROv2 | E5 | 3 | 897 | 37.2 | 70 % | 40 % | 4.14 |
| GEPA | BM25 | 2 | 900 | 33.5 | 100 % | 49 % | 4.24 |
| GEPA | BM25 | 3 | 900 | 49.8 | 100 % | 42 % | 6.01 |
| GEPA | E5 | 2 | 899 | 33.7 | 100 % | 50 % | 4.40 |
| GEPA | E5 | 3 | 899 | 49.5 | 100 % | 42 % | 6.05 |

### Gold documents found by each generated query on its own (1b: the same query on both retrievers)

| program | hop | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |
|---|---|---|---|---|---|
| Baseline | 2 | 900 | 1.323 | 1.441 | +0.118 |
| Baseline | 3 | 900 | 1.506 | 1.590 | +0.084 |
| MIPROv2 | 2 | 900 | 1.381 | 1.437 | +0.056 |
| MIPROv2 | 3 | 900 | 1.766 | 1.803 | +0.038 |
| GEPA | 2 | 900 | 1.687 | 1.789 | +0.102 |
| GEPA | 3 | 900 | 1.814 | 1.786 | -0.029 |

| query length (words, all programs pooled) | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |
|---|---|---|---|---|
| ≤ 25 | 1976 | 1.370 | 1.495 | +0.125 |
| 25–35 | 1626 | 1.578 | 1.664 | +0.085 |
| > 35 | 1798 | 1.810 | 1.780 | -0.030 |
