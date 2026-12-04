# A plain answer instruction against GEPA's (plan 2.17 B2)

B + C = B with the hand-written instruction in final_answer: "Answer the question using the two summaries. Write only the answer itself, as short as possible: a name, a date, a number, a short phrase, or yes or no. Do not write a full sentence and do not explain."

| program | EM | F1 | gold answer inside the answer | mean words (median) |
|---|---|---|---|---|
| B | 38.78 | 49.56 | 61.89 | 8.5 (4) |
| B+final_answer | 54.78 | 63.41 | 61.78 | 3.1 (2) |
| B+C | 56.33 | 62.89 | 59.22 | 2.2 (2) |

Per seed (EM, %): seed 0: B 39.33, B+final_answer 57.67, B+C 57.00; seed 1: B 38.00, B+final_answer 53.33, B+C 57.00; seed 2: B 39.00, B+final_answer 53.33, B+C 55.00

H7 (B+final_answer > B+C): mean -1.56 points [-3.78, +0.78], one-sided p = 0.9200 -> not supported (alpha 0.05).

Share of the answer-module gain that the plain instruction gives: r = 1.10 [0.96, 1.26] -> a plain format instruction gives most of the answer-module gain.

Lost requests of B+C (counted as wrong, dagger): none; parse errors (wrong, as in every score): seed 0: 0, seed 1: 2, seed 2: 5.

