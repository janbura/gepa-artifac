# Stage 1b: HoVer test queries of the Table 1 programs, retrieved with BM25 and E5

E5 index: `ivf8192_flat_ip.faiss`, nprobe 512, index sha256 `5d5d4a5f7673`. E5 is open-loop: the later queries were written after BM25 results.

## C14: replays equal to Table 1

Dropped = differs from Table 1 and was among the last 3 examples to finish there: DSPy's ParallelExecutor can have run it twice, and the cache may hold the copy Table 1 did not keep. A dropped example is left out of that run only.

- Baseline_s0: equal (300 equal)
- Baseline_s1: equal (300 equal)
- Baseline_s2: equal (300 equal)
- GEPA-MERGE_s0: equal (300 equal)
- GEPA-MERGE_s1: equal (300 equal)
- GEPA-MERGE_s2: equal (299 equal, dropped 294)
- GEPA_s0: equal (300 equal)
- GEPA_s1: equal (300 equal)
- GEPA_s2: equal (300 equal)
- MIPROv2-Heavy_s0: equal (300 equal)
- MIPROv2-Heavy_s1: equal (300 equal)
- MIPROv2-Heavy_s2: equal (300 equal)

## Mean ± SD over seeds

| optimizer | seeds | score (all gold found), BM25 | same, E5 | recall hop 2 BM25 / E5 | recall hop 3 BM25 / E5 | words of later queries |
|---|---|---|---|---|---|---|
| Baseline | 3 | 37.11 ± 1.58 | 37.89 ± 0.96 | 0.654 ± 0.004 / 0.677 ± 0.009 | 0.703 ± 0.005 / 0.725 ± 0.004 | 23.3 ± 0.2 / 25.3 ± 0.4 |
| MIPROv2-Heavy | 3 | 45.78 ± 3.21 | 46.89 ± 2.83 | 0.684 ± 0.010 / 0.713 ± 0.011 | 0.747 ± 0.018 / 0.777 ± 0.013 | 28.5 ± 7.4 / 36.7 ± 5.4 |
| GEPA | 3 | 51.00 ± 2.33 | 52.67 ± 3.93 | 0.698 ± 0.006 / 0.741 ± 0.023 | 0.767 ± 0.013 / 0.795 ± 0.019 | 33.5 ± 12.6 / 49.8 ± 21.6 |
| GEPA-MERGE | 3 | 50.39 ± 1.51 | 49.72 ± 2.86 | 0.709 ± 0.013 / 0.727 ± 0.021 | 0.771 ± 0.006 / 0.790 ± 0.013 | 34.1 ± 14.7 / 51.1 ± 7.5 |

## Gain over the Baseline of the same seed (score (all gold found), points)

| optimizer | gain on BM25 | gain on E5 (same queries) | share kept |
|---|---|---|---|
| MIPROv2-Heavy | 8.67 ± 4.67 | 9.00 ± 2.67 | 104 % |
| GEPA | 13.89 ± 3.07 | 14.78 ± 3.29 | 106 % |
| GEPA-MERGE | 13.28 ± 2.71 | 11.84 ± 2.89 | 89 % |
