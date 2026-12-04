#!/bin/bash
#SBATCH -p genoa
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J sm-tokens
#SBATCH -o /home/scur0934/ext_final/logs/%x-%j.out
# Plan 2.17 part A on scur0934, CPU only: build the splits (once) and count the tokens of the jobs in JOBS.
# Test run on jobs outside Table 1 first:
#   sbatch -J sm-tokdev -t 00:40:00 analysis/tokens/run_tokens.sh analysis/tokens/dev_jobs.json ~/ext_final/tokens_dev
# Then the 30 Table 1 jobs, once:
#   sbatch analysis/tokens/run_tokens.sh analysis/tokens/jobs.json ~/ext_final/tokens
set -euo pipefail
cd /home/scur0934/ext_final/gepa-artifac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=/home/scur0934/gepa-repro/.venv/bin/python
JOBS=$1
OUT=$2
SPLITS=/home/scur0934/ext_final/tokens/splits.json
mkdir -p "$OUT" "$(dirname "$SPLITS")"
echo "$(date '+%F %T') commit $(git rev-parse --short HEAD), jobs $JOBS, out $OUT"
if [ ! -s "$SPLITS" ]; then
  PYTHONPATH=/home/scur0934/gepa-repro $PY analysis/tokens/build_splits.py --out "$SPLITS"
fi
sha256sum "$SPLITS"
$PY analysis/tokens/count_tokens.py --jobs "$JOBS" --splits "$SPLITS" --archive /home/scur0934/repro_archive/arbor_logs \
  --results results/table1_h100 --out "$OUT" --workers 15
echo "$(date '+%F %T') done"
