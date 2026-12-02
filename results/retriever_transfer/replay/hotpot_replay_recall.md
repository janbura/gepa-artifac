# Stage 1b: HotpotQA test queries of the Table 1 programs, retrieved with BM25 and E5

E5 index: `ivf8192_flat_ip.faiss`, nprobe 512, index sha256 `5d5d4a5f7673`. E5 is open-loop: the later queries were written after BM25 results.

## C14: replays equal to Table 1

Dropped = differs from Table 1 and was among the last 3 examples to finish there: DSPy's ParallelExecutor can have run it twice, and the cache may hold the copy Table 1 did not keep. A dropped example is left out of that run only.

- Baseline_s0: equal (300 equal)
- Baseline_s1: equal (299 equal, dropped 140)
- Baseline_s2: equal (297 equal, 1 failed in both (scored 0, left out below), dropped 138, 279)
- GEPA-MERGE_s0: equal (297 equal, 1 failed in both (scored 0, left out below), dropped 68, 100)
- GEPA-MERGE_s1: equal (297 equal, 1 failed in both (scored 0, left out below), dropped 38, 70)
- GEPA-MERGE_s2: equal (292 equal, 6 failed in both (scored 0, left out below), dropped 290, 298)
- GEPA_s0: equal (297 equal, 1 failed in both (scored 0, left out below), dropped 225, 238)
- GEPA_s1: equal (300 equal)
- GEPA_s2: equal (293 equal, 6 failed in both (scored 0, left out below), dropped 172)
- MIPROv2-Heavy_s0: equal (299 equal, 1 failed in both (scored 0, left out below))
- MIPROv2-Heavy_s1: equal (300 equal)
- MIPROv2-Heavy_s2: equal (299 equal, 1 failed in both (scored 0, left out below))

## Mean ± SD over seeds

| optimizer | seeds | all gold found after hop 2, BM25 | same, E5 | exact match (Table 1, BM25) | recall hop 1 BM25 / E5 | recall hop 2 BM25 / E5 | words of later queries |
|---|---|---|---|---|---|---|---|
| Baseline | 3 | 55.25 ± 0.95 | 68.53 ± 1.85 | 38.78 ± 0.69 | 0.626 ± 0.001 / 0.730 ± 0.002 | 0.733 ± 0.003 / 0.832 ± 0.010 | 17.1 ± 0.3 |
| MIPROv2-Heavy | 3 | 59.02 ± 1.36 | 68.93 ± 0.93 | 58.33 ± 2.00 | 0.625 ± 0.001 / 0.729 ± 0.001 | 0.753 ± 0.005 / 0.836 ± 0.004 | 15.1 ± 1.7 |
| GEPA | 3 | 67.66 ± 2.32 | 73.83 ± 2.89 | 60.44 ± 2.72 | 0.628 ± 0.003 / 0.732 ± 0.002 | 0.798 ± 0.012 / 0.860 ± 0.018 | 16.6 ± 1.4 |
| GEPA-MERGE | 3 | 62.64 ± 3.55 | 75.29 ± 0.82 | 57.56 ± 2.88 | 0.626 ± 0.000 / 0.731 ± 0.002 | 0.771 ± 0.015 / 0.869 ± 0.004 | 20.8 ± 1.8 |

## Gain over the Baseline of the same seed (all gold found after hop 2, points)

| optimizer | gain on BM25 | gain on E5 (same queries) | share kept |
|---|---|---|---|
| MIPROv2-Heavy | 3.77 ± 0.50 | 0.40 ± 2.59 | 11 % |
| GEPA | 12.41 ± 2.34 | 5.30 ± 4.18 | 43 % |
| GEPA-MERGE | 7.39 ± 4.12 | 6.75 ± 1.04 | 91 % |
