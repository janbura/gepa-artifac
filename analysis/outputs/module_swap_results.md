# Module swap (plan 2.16)

## hotpot

B 38.78, G 60.44, gain 21.67 points (mean over seeds [0, 1, 2], 300 test examples).

| module | changed in seeds | B+m | B+m - B [95 %] | share of gain | G-m | G - (G-m) [95 %] | share of gain |
|---|---|---|---|---|---|---|---|
| create_query_hop2 | 0, 2 | 41.33 | +2.56 [+0.78, +4.33] | 0.12 | 60.33 | +0.11 [-1.56, +1.89] | 0.01 |
| summarize1 | 0, 1, 2 | 42.89 | +4.11 [+1.00, +7.33] | 0.19 | 55.44 | +5.00 [+1.78, +8.22] | 0.23 |
| summarize2 | 2 | 38.44 | -0.33 [-1.22, +0.56] | -0.02 | 60.56 | -0.11 [-1.11, +0.78] | -0.01 |
| final_answer | 0, 1, 2 | 54.78 | +16.00 [+12.44, +19.89] | 0.74 | 43.67 | +16.78 [+13.11, +20.78] | 0.77 |

Sum of the single-module effects: B+m +22.33, G-m +21.78, against the full gain +21.67.

Per seed (test score, %):

| program | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| B | 39.33 | 38.00 | 39.00 |
| B+create_query_hop2 | 43.67 | =B | 42.33 |
| B+final_answer | 57.67 | 53.33 | 53.33 |
| B+summarize1 | 43.33 | 42.33 | 43.00 |
| B+summarize2 | =B | =B | 38.00 |
| G | 62.33 | 57.33 | 61.67 |
| G-create_query_hop2 | 61.33 | =G | 62.33 |
| G-final_answer | 43.33 | 42.33 | 45.33 |
| G-summarize1 | 60.00 | 53.33 | 53.00 |
| G-summarize2 | =G | =G | 62.00 |

Lost requests in step 2 (examples counted as wrong, †): none

Per-hop recall (mean over the examples with a prediction, then over seeds):

| program | hop 1 | hop 2 | P(correct given all gold found) | P(correct otherwise) |
|---|---|---|---|---|
| B | 0.626 | 0.733 | 0.501 | 0.252 |
| B+create_query_hop2 | 0.625 | 0.772 | 0.531 | 0.220 |
| B+final_answer | 0.626 | 0.732 | 0.706 | 0.362 |
| B+summarize1 | 0.625 | 0.788 | 0.546 | 0.211 |
| B+summarize2 | 0.625 | 0.732 | 0.501 | 0.244 |
| G | 0.628 | 0.798 | 0.759 | 0.304 |
| G-create_query_hop2 | 0.628 | 0.791 | 0.757 | 0.323 |
| G-final_answer | 0.626 | 0.796 | 0.551 | 0.204 |
| G-summarize1 | 0.625 | 0.772 | 0.699 | 0.318 |
| G-summarize2 | 0.626 | 0.797 | 0.759 | 0.299 |

Confirmatory tests (points; one-sided sign-flip, Holm over the two):

| hypothesis | mean | 95 % interval | p | p (Holm) | supported |
|---|---|---|---|---|---|
| H6a | +5.17 | [+2.44, +7.94] | 0.0003 | 0.0003 | yes |
| H6b | +5.94 | [+3.28, +8.67] | 0.0001 | 0.0002 | yes |

## hover

B 37.11, G 51.00, gain 13.89 points (mean over seeds [0, 1, 2], 300 test examples).

| module | changed in seeds | B+m | B+m - B [95 %] | share of gain | G-m | G - (G-m) [95 %] | share of gain |
|---|---|---|---|---|---|---|---|
| create_query_hop2 | 0, 1, 2 | 44.56 | +7.44 [+4.44, +10.56] | 0.54 | 47.33 | +3.67 [+1.11, +6.22] | 0.26 |
| create_query_hop3 | 0, 1, 2 | 47.56 | +10.44 [+7.89, +13.00] | 0.75 | 45.56 | +5.44 [+3.22, +7.78] | 0.39 |
| summarize1 | 2 | 37.11 | +0.00 [-1.33, +1.33] | 0.00 | 49.22 | +1.78 [+0.33, +3.22] | 0.13 |
| summarize2 | 1, 2 | 37.67 | +0.56 [-1.11, +2.22] | 0.04 | 49.78 | +1.22 [-0.33, +2.78] | 0.09 |

Sum of the single-module effects: B+m +18.44, G-m +12.11, against the full gain +13.89.

Per seed (test score, %):

| program | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| B | 38.33 | 35.33 | 37.67 |
| B+create_query_hop2 | 43.33 | 44.67 | 45.67 |
| B+create_query_hop3 | 47.33 | 45.33 | 50.00 |
| B+summarize1 | =B | =B | 37.67 |
| B+summarize2 | =B | 37.33 | 37.33 |
| G | 48.67 | 51.00 | 53.33 |
| G-create_query_hop2 | 47.33 | 46.33 | 48.33 |
| G-create_query_hop3 | 43.33 | 46.67 | 46.67 |
| G-summarize1 | =G | =G | 48.00 |
| G-summarize2 | =G | 48.67 | 52.00 |

Lost requests in step 2 (examples counted as wrong, †): none

Per-hop recall (mean over the examples with a prediction, then over seeds):

| program | hop 1 | hop 2 | hop 3 | P(correct given all gold found) | P(correct otherwise) |
|---|---|---|---|---|---|
| B | 0.556 | 0.654 | 0.703 | 1.000 | 0.000 |
| B+create_query_hop2 | 0.556 | 0.700 | 0.740 | 1.000 | 0.000 |
| B+create_query_hop3 | 0.556 | 0.654 | 0.746 | 1.000 | 0.000 |
| B+summarize1 | 0.556 | 0.658 | 0.705 | 1.000 | 0.000 |
| B+summarize2 | 0.556 | 0.654 | 0.706 | 1.000 | 0.000 |
| G | 0.556 | 0.698 | 0.767 | 1.000 | 0.000 |
| G-create_query_hop2 | 0.556 | 0.658 | 0.747 | 1.000 | 0.000 |
| G-create_query_hop3 | 0.556 | 0.698 | 0.740 | 1.000 | 0.000 |
| G-summarize1 | 0.555 | 0.700 | 0.762 | 1.000 | 0.000 |
| G-summarize2 | 0.556 | 0.698 | 0.757 | 1.000 | 0.000 |

