#!/usr/bin/env bash
# Writes the commands file of one stage 5 job (Retriever_Extension_Plan.md): GEPA and GEPA+Merge optimized on E5
# for one benchmark and seed, on one Arbor server, then four test evaluations, 2 at a time.
#   bash scripts/retrievers/make_cmds_stage5.sh hover 0    # -> scripts/retrievers/cmds_stage5_hover_s0.txt
# Paths use $HOME, which every job expands to the submitting user's home (check_job.sh reads the literal
# GEPA_EXPERIMENT_DIR=$HOME/... prefix). Check a file with rehearse_cmds.sh before submitting it.
set -euo pipefail
b=$1; s=$2
case $b in
  hover)  BI=0 B=hoverBench    P=HoverMultiHop ;;
  hotpot) BI=1 B=HotpotQABench P=HotpotMultiHop ;;
  *) echo "usage: $0 hover|hotpot <seed>" >&2; exit 2 ;;
esac
case $s in 0|1|2) ;; *) echo "seed must be 0, 1 or 2 (the Table 1 splits)" >&2; exit 2 ;; esac
cd "$(dirname "$0")/../.."
OUT=scripts/retrievers/cmds_stage5_${b}_s${s}.txt
LM='{"name": "qwen3-8b", "model": "openai/arbor:qwen/qwen3-8b", "api_key": "API_KEY", "api_base": "http://localhost:{portnum}/v1/", "temperature": 0.6, "top_p": 0.95, "top_k": 20, "launch_kwargs": {"max_context_length": 8192}}'
IDX='$HOME/retrievers/e5-base-v2'
EXP='$HOME/e5_runs'
RUN="$EXP/experiment_runs/seed_$s/${B}_${P}"
EVAL=".venv/bin/python -m scripts.retrievers.eval_program --bench $b --port {portnum}"
R="results/retriever_transfer/$b"
line() {  # one GEPA-family run on E5; $1 = opt index, $2 = optimizer name
  echo "GEPA_EXPERIMENT_DIR=$EXP GEPA_RETRIEVER=e5 GEPA_DENSE_INDEX_DIR=$IDX GEPA_SEARCH_LOG=$EXP/search_logs/seed_$s/${B}_${P}_$2.jsonl .venv/bin/python -m scripts.run_experiments --bm_idx $BI --benchmark_name $B --num_threads 32 --program_idx 0 --prog_name $P --opt_idx $1 --optim_name $2 --lm_config '$LM' --seed $s &"
}
{
cat <<EOF
# Stage 5 of Retriever_Extension_Plan.md: GEPA and GEPA+Merge optimized on E5, $b seed $s, one Arbor server.
# Written by scripts/retrievers/make_cmds_stage5.sh; submitted by scripts/retrievers/submit_stage5.sh.
# Preflight: corpus and BM25 index (else every BM25 evaluation would build its own), E5 index, the E5 directory marker.
test -f gepa_artifact/benchmarks/hover/wiki.abstracts.2017.jsonl && test -d gepa_artifact/benchmarks/hover/bm25s_retriever && test -f $IDX/manifest.json && test -f $IDX/ivf8192_flat_ip.faiss && grep -qx e5 $EXP/RETRIEVER || exit 1
# Smoke test (C9): 5 test examples of the unoptimized program on E5. Stops the job before the GEPA runs if the index,
# the encoder or the server fails, or if any search is not e5.
$EVAL --retriever e5 --index_dir $IDX --program baseline --limit 5 --strict --out $EXP/smoke/${b}_s${s}_\$SLURM_JOB_ID || exit 1
# The pair, as in Table 1 but on E5: the same metric-call budget (known_max_calls), no --use_cache_from_opt (there is
# no MIPROv2 run on E5, and the flag would wait for one forever), one search log per run outside the run folders.
$(line 3 GEPA)
$(line 2 GEPA-MERGE)
wait
# Test evaluations, 2 at a time with 32 threads (the stage 2 design), outputs in $R/<label>/:
# the E5-optimized programs on BM25 (the reverse transfer)
$EVAL --retriever bm25 --program ${RUN}_GEPA_qwen3-8b/evaluation_results/optimized_program --out $R/GEPAe5_s${s}_bm25 &
$EVAL --retriever bm25 --program ${RUN}_GEPA-MERGE_qwen3-8b/evaluation_results/optimized_program --out $R/GEPAMe5_s${s}_bm25 &
wait
# Table 1's GEPA+Merge program (optimized on BM25) on E5, and an E5 Baseline of this job (calibration against stage 2's)
$EVAL --retriever e5 --index_dir $IDX --program results/table1_h100/seed_$s/${B}_${P}_GEPA-MERGE_qwen3-8b/evaluation_results/optimized_program --out $R/GEPAM_s${s}_e5 &
$EVAL --retriever e5 --index_dir $IDX --program baseline --out $R/Baseline_r$((s + 4))_e5 &
wait
EOF
} > "$OUT"
echo "$OUT"
