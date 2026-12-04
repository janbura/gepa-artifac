# E1/E2 at a reduced budget: gate of plan 2.17 (logs only)

Frozen rule: P = 0.3 of the budget (chosen on all 18 calibration runs). E1/E2 rollouts at the stop = search calls at the stop + 1000 for the final race. Cost = rollouts x GPU-time factor per rollout (HotpotQA 1.82, HoVer 1.58).

| Task | Method | rollouts at the stop, seeds 0 / 1 / 2 | mean | x factor | stopped GEPA, seeds 0 / 1 / 2 | mean | cost against stopped GEPA | search score lost at the stop (points, mean) |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | E1 | 5973 / 5351 / 5247 | 5524 | 10054 | 3486 / 4584 / 7152 | 5074 | 1.98 | 1.33 |
| HotpotQA | E2 | 6067 / 4617 / 5185 | 5290 | 9628 | 3486 / 4584 / 7152 | 5074 | 1.90 | 1.67 |
| HoVer | E1 | 3977 / 7051 / 7051 | 6026 | 9522 | 6852 / 4230 / 4392 | 5158 | 1.85 | 1.33 |
| HoVer | E2 | 7051 / 6501 / 4505 | 6019 | 9510 | 6852 / 4230 / 4392 | 5158 | 1.84 | 0.00 |

- E1: fails the gate (needs a cost of at most 0.80 of stopped GEPA on both tasks).
- E2: fails the gate (needs a cost of at most 0.80 of stopped GEPA on both tasks).
