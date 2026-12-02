#!/usr/bin/env bash
#SBATCH --job-name=ret-replay
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
# Stage 1b of Retriever_Extension_Plan.md: replay the Table 1 test evaluations of one benchmark from B's DSPy caches
# (BM25, no LM server: every answer comes from the cache), then retrieve the logged queries with E5.
# CPU only. Submit from the repo root, after stage 1:
#   SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 24 && \
#     sbatch -p genoa --cpus-per-task=24 -t 01:00:00 scripts/retrievers/replay_job.sh [hover|hotpot]   (default hover)
# A replay with a summary.json is skipped, so a resubmitted job continues. A replay folder without one
# (an interrupted replay) stops the job: delete that folder and its cache under $CACHE, then resubmit.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BENCH=${1:-hover}
case $BENCH in
  hover) RUNP=hoverBench_HoverMultiHop ;;
  hotpot) RUNP=HotpotQABench_HotpotMultiHop ;;
  *) echo "unknown benchmark $BENCH"; exit 1 ;;
esac
IDX=/scratch-shared/$USER/retrievers/e5-base-v2
BCACHE=/home/scur0934/repro_h100/experiment_cache_dirs  # B's Table 1 H100 runs (read access: C13)
CACHE=/scratch-shared/$USER/retriever_transfer/dspy_cache/${BENCH}_replay
O=results/retriever_transfer/replay/$BENCH
P=results/table1_h100
echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
echo "benchmark $BENCH"
echo "cpu $(lscpu | sed -n 's/^Model name: *//p'), cpus ${SLURM_CPUS_ON_NODE:-?}"

replay() {  # optimizer seed
  local opt=$1 s=$2 run=${RUNP}_$1_qwen3-8b label=$1_s$2 prog
  if [ -f "$O/$label/summary.json" ]; then echo "$label: done before"; return 0; fi
  prog=$P/seed_$s/$run/evaluation_results/optimized_program
  [ "$opt" = Baseline ] && prog=baseline
  .venv/bin/python -m scripts.retrievers.eval_program --bench $BENCH --retriever bm25 --program "$prog" \
    --replay_cache "$BCACHE/seed_$s/$run/.dspy_cache" --cache_dir "$CACHE/$label" --num_threads 8 \
    --out "$O/$label" > "logs/ret-replay-${SLURM_JOB_ID:-none}-$BENCH-$label.log" 2>&1
  tail -1 "logs/ret-replay-${SLURM_JOB_ID:-none}-$BENCH-$label.log"
}

# the three seeds of one optimizer at a time (about 6 GB of RAM each)
for opt in Baseline MIPROv2-Heavy GEPA GEPA-MERGE; do
  pids=()
  for s in 0 1 2; do replay "$opt" "$s" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
done

# C14 and the E5 retrieval of every logged query
.venv/bin/python -m scripts.retrievers.replay_queries --bench "$BENCH" --dir "$O" --index_dir "$IDX" \
  --out results/retriever_transfer/replay --threads "${SLURM_CPUS_ON_NODE:-16}"
echo "finished $(date)"
