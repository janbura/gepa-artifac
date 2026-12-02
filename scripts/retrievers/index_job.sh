#!/usr/bin/env bash
#SBATCH --job-name=ret-index
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
# Stage 1 of Retriever_Extension_Plan.md: E5-base-v2 index of wiki.abstracts.2017 plus checks C4-C7.
# Submit from the repo root, after the setup of stage 0 (faiss extra, model download).
# Encoding needs a GPU (~41 min on an A100):
#   SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 256 && \
#     sbatch -p gpu_a100 --gpus=1 -t 02:00:00 scripts/retrievers/index_job.sh [out_dir]
# Once every chunk is encoded, the IVF index and the checks are CPU-bound (FAISS's BLAS is single-threaded),
# so they run on a CPU node at 1 SBU per core-hour (24 cores for the 42 GB of RAM they need):
#   SBU_SINCE=2026-12-01 SBU_CAP=1000 bash scripts/snellius/sbu_guard.sh 24 && \
#     sbatch -p genoa --cpus-per-task=24 -t 01:00:00 scripts/retrievers/index_job.sh [out_dir]
# Resubmitting continues where the last job stopped (finished chunks are kept).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=${1:-/scratch-shared/$USER/retrievers/e5-base-v2}
echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
if nvidia-smi -L >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; else echo "no GPU"; fi
echo "cpu $(lscpu | sed -n 's/^Model name: *//p')"
echo "cpus ${SLURM_CPUS_ON_NODE:-?}, out_dir $OUT"
.venv/bin/python -c "import faiss" || { echo "faiss missing: uv sync --locked --extra retrieval --inexact"; exit 1; }
.venv/bin/python -m scripts.retrievers.build_dense_index --out_dir "$OUT" \
  --report results/retriever_transfer/index_report.json --threads "${SLURM_CPUS_ON_NODE:-16}"
# C3 and C8 (in part) on the finished index; needs the job's RAM (the index alone is 16 GB)
.venv/bin/python -m scripts.retrievers.check_switch --mode e5 --index_dir "$OUT" \
  --report results/retriever_transfer/index_report.json | tee results/retriever_transfer/check_switch_e5.txt
echo "finished $(date)"
