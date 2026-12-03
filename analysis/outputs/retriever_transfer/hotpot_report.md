# Stage 3: retriever transfer on HotpotQA (BM25 → E5)

Unit = one test example; a program's score = mean over its 3 evaluations; failed examples score 0. BM25 = Table 1; E5 = the same saved programs evaluated with E5 (stage 2 for HoVer, stage 4 for HotpotQA).

## 1. Scores (test set, %)

| program | BM25: 3 evaluations | mean | E5: 3 evaluations | mean | E5 − BM25 |
|---|---|---|---|---|---|
| Baseline | 39.33 / 38.00 / 39.00 | 38.78 | 46.00 / 43.33 / 43.67 | 44.33 | +5.56 |
| MIPROv2 | 56.33 / 60.33 / 58.33 | 58.33 | 61.67 / 62.33 / 62.33 | 62.11 | +3.78 |
| GEPA | 62.33 / 57.33 / 61.67 | 60.44 | 64.67 / 59.33 / 66.33 | 63.44 | +3.00 |

Calibration: the Baseline rerun on BM25 in the E5 job scored 41.33 (not pooled).

## 2. Paired tests over examples (points; Holm over the 5 tests)

| comparison | mean | 95 % CI | p | p (Holm) |
|---|---|---|---|---|
| GEPA − Baseline on E5 | +19.11 | +14.67 to +23.67 | 0.0001 | 0.0005 |
| MIPROv2 − Baseline on E5 | +17.78 | +13.22 to +22.44 | 0.0001 | 0.0005 |
| GEPA − MIPROv2 on E5 | +1.33 | -1.44 to +4.22 | 0.4032 | 0.8063 |
| GEPA: gain on E5 − gain on BM25 | -2.56 | -6.67 to +1.67 | 0.2476 | 0.7427 |
| MIPROv2: gain on E5 − gain on BM25 | -1.78 | -6.22 to +2.78 | 0.4714 | 0.8063 |

| program | gain on BM25 | gain on E5 | share of the BM25 gain kept on E5 (95 % CI) |
|---|---|---|---|
| MIPROv2 | +19.56 | +17.78 | 91 % (70 % to 116 %) |
| GEPA | +21.67 | +19.11 | 88 % (71 % to 108 %) |

## 3. Recall of gold documents after each hop (mean over examples and evaluations)

| program | retriever | hop 1 | hop 2 | all found |
|---|---|---|---|---|
| Baseline | BM25 (Table 1) | 0.625 | 0.732 | 55.2 % |
| Baseline | E5, same queries (1b, open-loop) | 0.730 | 0.831 | 68.5 % |
| Baseline | E5 (closed loop) | 0.731 | 0.817 | 67.2 % |
| MIPROv2 | BM25 (Table 1) | 0.625 | 0.753 | 59.0 % |
| MIPROv2 | E5, same queries (1b, open-loop) | 0.729 | 0.836 | 68.9 % |
| MIPROv2 | E5 (closed loop) | 0.731 | 0.830 | 69.9 % |
| GEPA | BM25 (Table 1) | 0.627 | 0.798 | 67.5 % |
| GEPA | E5, same queries (1b, open-loop) | 0.732 | 0.860 | 73.8 % |
| GEPA | E5 (closed loop) | 0.731 | 0.865 | 76.7 % |

## 4. Query style (generated queries; BM25 = Table 1's queries from the 1b replay, E5 = stage 2 logs)

| program | retriever | hop | queries | words | question form | words copied from the input | named entities |
|---|---|---|---|---|---|---|---|
| Baseline | BM25 | 2 | 896 | 17.1 | 73 % | 60 % | 2.46 |
| Baseline | E5 | 2 | 894 | 17.1 | 72 % | 62 % | 2.50 |
| MIPROv2 | BM25 | 2 | 898 | 15.1 | 93 % | 64 % | 2.24 |
| MIPROv2 | E5 | 2 | 896 | 15.5 | 92 % | 64 % | 2.27 |
| GEPA | BM25 | 2 | 890 | 16.6 | 49 % | 49 % | 2.59 |
| GEPA | E5 | 2 | 891 | 17.2 | 47 % | 48 % | 2.78 |

### Gold documents found by each generated query on its own (1b: the same query on both retrievers)

| program | hop | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |
|---|---|---|---|---|---|
| Baseline | 2 | 896 | 1.205 | 1.349 | +0.144 |
| MIPROv2 | 2 | 898 | 1.246 | 1.395 | +0.149 |
| GEPA | 2 | 890 | 1.253 | 1.334 | +0.081 |

| query length (words, all programs pooled) | queries | gold found, BM25 | gold found, E5 | E5 − BM25 |
|---|---|---|---|---|
| ≤ 12 | 933 | 1.071 | 1.134 | +0.063 |
| 12–19 | 946 | 1.329 | 1.481 | +0.152 |
| > 19 | 805 | 1.314 | 1.478 | +0.164 |
