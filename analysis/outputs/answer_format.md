# Is the HotpotQA answer-module gain answer format? (plan 2.17 B1)

Saved answers of plan 2.16 (300 test examples x 3 seeds); EM recomputed = saved score for every example.

| program | EM | F1 | gold answer inside the answer | mean words (median) |
|---|---|---|---|---|
| B | 38.78 | 49.56 | 61.89 | 8.5 (4) |
| G | 60.44 | 69.08 | 69.00 | 3.1 (2) |
| B+final_answer | 54.78 | 63.41 | 61.78 | 3.1 (2) |
| G-final_answer | 43.67 | 55.23 | 70.89 | 9.9 (4) |

Effect of GEPA's answer instruction (points, mean over examples of the seed means, 95 % bootstrap):

| comparison | EM | F1 |
|---|---|---|
| B+final_answer - B | +16.00 [+12.44, +19.89] | +13.84 [+10.82, +16.98] |
| G - (G-final_answer) | +16.78 [+13.11, +20.78] | +13.85 [+10.90, +16.96] |

B -> B+final_answer, per example and seed (900): wrong -> right 157 (format fixes 140, content fixes 17), right -> wrong 13, right -> right 336, wrong -> wrong 394.

Format share = 140 / 157 = 0.892 -> mostly answer format (rule fixed in plan 2.17: >= 0.5 mostly answer format).

