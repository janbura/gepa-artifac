Score files of `analysis/stopping/score_programs.py` (plan §2.17 and §2.18), as compact copies made by
`analysis/stopping/compact_scores.py`: the retrieved passages of every prediction are dropped, everything the
analyses read is kept. Each file names the md5 of its full version, which is on Snellius (`begyed`, `~/be_runs/out`).

The files of AIME, LiveBench-Math and PUPA (2026-12-09) have no passages, so nothing is dropped from them; the PUPA
files keep the redacted request and the external model's answer of every prediction.

`stop_hotpot_s5.json`, `stop_hotpot_s6.json` and `stop_hover_s5.json` (fresh seeds 5 and 6, job 30492779 of 2026-12-11)
hold 13 examples whose request was lost to a client connection error (`errors`: `InternalServerError`); they count as
wrong. `pass2/` holds the second pass of these three scorings on the same caches (job 30502644): every other example
has the same score there, and the 13 lost ones are answered. The second pass is a sensitivity check and replaces nothing
(plan §2.17, notes of 2026-12-11 and 2026-12-14).

`d4/` holds the scoring for the stopping rule D4 (plan §2.17, addendum of 2026-12-14): HotpotQA fresh seed 6,
candidate 15 (`stop`) and the returned candidate 20 (`full`) in one job on a new cache.
