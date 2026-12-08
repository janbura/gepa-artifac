#!/usr/bin/env bash
# Submits stage 5 of Retriever_Extension_Plan.md: one gpu_h100 job per benchmark and seed (GEPA and GEPA+Merge on E5,
# then four test evaluations), each with its GEPA monitor (rome, every 30 min while the job runs, F91) and its check
# (rome, after the job ends, NO_GATE=1 because the paper's BM25 scores do not apply to E5 runs).
#   bash scripts/retrievers/submit_stage5.sh hover:0 hover:1 hover:2 hotpot:0 hotpot:1 hotpot:2
#   DRY=1 bash scripts/retrievers/submit_stage5.sh ...   prints the commands and the guard's totals, submits nothing
# Nothing depends on anything: every job carries its own smoke test, and a pair's check verdict is not a gate
# (single lost requests, F104, make it CHECK without voiding the run). Every job id goes to the ledger, and
# sbu_guard.sh refuses a job whose limit could take the ledger past SBU_CAP (default 15000).
set -euo pipefail
cd "$(dirname "$0")/../.."
LEDGER=${SBU_LEDGER:-$HOME/e5_runs/ledger.txt}
CAP=${SBU_CAP:-15000}
ARBOR=${ARBOR_VENV:-$HOME/arbor-envs/vllm091}
# every tracked file committed (the job log flags any change as '+ uncommitted changes', T6), no untracked code
git diff --quiet HEAD && [ -z "$(git status --porcelain -- scripts gepa_artifact)" ] || { git status --short; echo "uncommitted changes or untracked code: commit first, jobs record the commit"; exit 1; }
grep -qx e5 "$HOME/e5_runs/RETRIEVER" || { echo "$HOME/e5_runs/RETRIEVER must contain e5 (plan, stage 5 setup)"; exit 1; }
[ -x "$HOME/repro_checks/monitor_gepa.sh" ] || [ -f "$HOME/repro_checks/monitor_gepa.sh" ] || { echo "copy scripts/snellius/monitor_gepa.sh to ~/repro_checks/ (its later passes run from there)"; exit 1; }
mkdir -p logs
for item in "$@"; do
  b=${item%%:*}; s=${item##*:}
  case $b in
    hover)  B=hoverBench    P=HoverMultiHop  H=12 ;;
    hotpot) B=HotpotQABench P=HotpotMultiHop H=11 ;;
    *) echo "unknown benchmark in $item"; exit 1 ;;
  esac
  C=scripts/retrievers/cmds_stage5_${b}_s${s}.txt
  bash scripts/retrievers/rehearse_cmds.sh lint "$C" > /dev/null || { bash scripts/retrievers/rehearse_cmds.sh lint "$C"; exit 1; }
  # a rerun of this script after a partial pass must not queue a second job on the same run folders
  Q=$(squeue -u "$USER" -h -n "e5-$b-s$s" -o %i)
  [ -z "$Q" ] || { echo "e5-$b-s$s is already queued or running (job $Q): not submitted again"; exit 1; }
  MAX=$((H * 192))
  SBU_LEDGER=$LEDGER SBU_CAP=$CAP bash scripts/snellius/sbu_guard.sh "$MAX"
  R=$HOME/e5_runs/experiment_runs/seed_$s/${B}_${P}
  # the job reads its commands file line by line for 8-12 h: it gets a read-only copy, so regenerating the tracked
  # file (make_cmds_stage5.sh) while it is queued or running cannot shift its remaining lines
  S=$HOME/e5_runs/cmds/$(basename "$C" .txt)_$(date +%Y%m%d_%H%M%S).txt
  SUB=(sbatch --parsable -p gpu_h100 -t "$H:00:00" -J "e5-$b-s$s" scripts/snellius/qwen_job.sh "$S" "$ARBOR")
  if [ "${DRY:-0}" = 1 ]; then echo "DRY: ${SUB[*]}  ($S = copy of $C)"; continue; fi
  mkdir -p "$HOME/e5_runs/cmds" && cp "$C" "$S" && chmod a-w "$S"
  J=$("${SUB[@]}" | cut -d';' -f1)
  echo "$J" >> "$LEDGER"
  M=$(sbatch --parsable -p rome -n 1 -c 1 -t 00:05:00 -J "mon-$J" -o "$HOME/repro_checks/mon-$J.log" --open-mode=append \
      --dependency="after:$J" --wrap "bash $HOME/repro_checks/monitor_gepa.sh $J ${R}_GEPA_qwen3-8b ${R}_GEPA-MERGE_qwen3-8b" | cut -d';' -f1)
  K=$(sbatch --parsable -p rome -n 1 -c 1 -t 00:15:00 -J "check-$J" -o "$HOME/repro_checks/slurm-check-%j.out" \
      --dependency="afterany:$J" --wrap "cd $PWD && NO_GATE=1 bash scripts/snellius/check_job.sh $J" | cut -d';' -f1)
  printf '%s\n%s\n' "$M" "$K" >> "$LEDGER"
  echo "$b seed $s: job $J (gpu_h100, $H h, at most $MAX SBU), monitor $M, check $K"
  sleep 15  # sacct lags behind sbatch; the next guard call must see this job
done
