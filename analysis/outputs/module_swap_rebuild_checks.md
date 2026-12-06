# Module swap: rebuild of GEPA's returned programs from the logs

| run | seed | candidates | returned | val score | lineage | modules changed | problems |
|---|---|---|---|---|---|---|---|
| HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 0 | 22 | 11 | 65.33 | 0 > 1 > 2 > 3 > 11 | create_query_hop2.predict, final_answer.predict, summarize1.predict | none |
| HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 1 | 22 | 6 | 57.67 | 0 > 1 > 5 > 6 | final_answer.predict, summarize1.predict | none |
| HotpotQABench_HotpotMultiHop_GEPA_qwen3-8b | 2 | 21 | 14 | 64.0 | 0 > 1 > 3 > 4 > 8 > 10 > 11 > 14 | create_query_hop2.predict, final_answer.predict, summarize1.predict, summarize2.predict | none |
| hoverBench_HoverMultiHop_GEPA_qwen3-8b | 0 | 22 | 13 | 49.33 | 0 > 1 > 2 > 9 > 13 | create_query_hop2.predict, create_query_hop3.predict | none |
| hoverBench_HoverMultiHop_GEPA_qwen3-8b | 1 | 22 | 5 | 50.33 | 0 > 1 > 2 > 5 | create_query_hop2.predict, create_query_hop3.predict, summarize2.predict | none |
| hoverBench_HoverMultiHop_GEPA_qwen3-8b | 2 | 22 | 16 | 52.33 | 0 > 1 > 2 > 5 > 14 > 16 | create_query_hop2.predict, create_query_hop3.predict, summarize1.predict, summarize2.predict | none |
