# Module swap, step 1 (cache only, no GPU)

| task | seed | program | reported | rebuilt | logged examples | same score | requests outside the cache | parse errors on logged examples (logged score) | ok |
|---|---|---|---|---|---|---|---|---|---|
| hotpot | 0 | B | 39.33 | 39.33 | 300 | 300 | 0 | - | yes |
| hotpot | 0 | G | 62.33 | 62.33 | 299 | 299 | 0 | 225 (0.0), 238 (0.0) | yes |
| hotpot | 1 | B | 38.0 | 38.0 | 300 | 300 | 0 | 140 (0.0) | yes |
| hotpot | 1 | G | 57.33 | 57.33 | 300 | 300 | 0 | - | yes |
| hotpot | 2 | B | 39.0 | 39.0 | 299 | 299 | 0 | 138 (0.0), 279 (0.0) | yes |
| hotpot | 2 | G | 61.67 | 61.67 | 294 | 294 | 0 | 172 (0.0) | yes |
| hover | 0 | B | 38.33 | 38.33 | 300 | 300 | 0 | - | yes |
| hover | 0 | G | 48.67 | 48.67 | 300 | 300 | 0 | - | yes |
| hover | 1 | B | 35.33 | 35.33 | 300 | 300 | 0 | - | yes |
| hover | 1 | G | 51.0 | 51.0 | 300 | 300 | 0 | - | yes |
| hover | 2 | B | 37.67 | 37.67 | 300 | 300 | 0 | - | yes |
| hover | 2 | G | 53.33 | 53.33 | 300 | 300 | 0 | - | yes |

All rebuild checks pass: yes

| task | seed | swap program | examples with a request outside the cache |
|---|---|---|---|
| hotpot | 0 | B+create_query_hop2 | 300 |
| hotpot | 0 | G-create_query_hop2 | 300 |
| hotpot | 0 | B+final_answer | 300 |
| hotpot | 0 | G-final_answer | 299 |
| hotpot | 0 | B+summarize1 | 300 |
| hotpot | 0 | G-summarize1 | 300 |
| hotpot | 1 | B+final_answer | 299 |
| hotpot | 1 | G-final_answer | 300 |
| hotpot | 1 | B+summarize1 | 300 |
| hotpot | 1 | G-summarize1 | 299 |
| hotpot | 2 | B+create_query_hop2 | 298 |
| hotpot | 2 | G-create_query_hop2 | 299 |
| hotpot | 2 | B+final_answer | 298 |
| hotpot | 2 | G-final_answer | 299 |
| hotpot | 2 | B+summarize1 | 299 |
| hotpot | 2 | G-summarize1 | 298 |
| hotpot | 2 | B+summarize2 | 298 |
| hotpot | 2 | G-summarize2 | 299 |
| hover | 0 | B+create_query_hop2 | 295 |
| hover | 0 | G-create_query_hop2 | 295 |
| hover | 0 | B+create_query_hop3 | 295 |
| hover | 0 | G-create_query_hop3 | 295 |
| hover | 1 | B+create_query_hop2 | 293 |
| hover | 1 | G-create_query_hop2 | 293 |
| hover | 1 | B+create_query_hop3 | 300 |
| hover | 1 | G-create_query_hop3 | 300 |
| hover | 1 | B+summarize2 | 300 |
| hover | 1 | G-summarize2 | 300 |
| hover | 2 | B+create_query_hop2 | 300 |
| hover | 2 | G-create_query_hop2 | 300 |
| hover | 2 | B+create_query_hop3 | 300 |
| hover | 2 | G-create_query_hop3 | 300 |
| hover | 2 | B+summarize1 | 300 |
| hover | 2 | G-summarize1 | 300 |
| hover | 2 | B+summarize2 | 300 |
| hover | 2 | G-summarize2 | 300 |
