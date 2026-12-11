#!/usr/bin/env bash
# Refuses a submission when used + running (worst case) + new (worst case) SBU would pass the cap.
# usage: sbu_guard.sh <new_job_max_sbu>   (cap from SBU_CAP, default 1000; counted from SBU_SINCE)
# SBU_NAME=<prefix> counts only jobs whose name starts with the prefix (a cap that belongs to one piece of work on
# an account that also runs other jobs).
# sacct refuses a query over more than about a week ("Too wide of a date range"), so the period is read in
# windows of five days and a job seen in two windows is counted once. A failed query refuses the submission.
CAP=${SBU_CAP:-1000}
SINCE=${SBU_SINCE:-2026-11-04}
NEW=${1:-0}
ROWS=$(
  d=$SINCE
  end=$(date -d tomorrow +%F)
  while [[ "$d" < "$end" ]]; do
    n=$(date -d "$d + 5 days" +%F)
    sacct -u "$USER" -S "$d" -E "$n" -X -n -P -o JobID,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES,JobName || exit 1
    d=$n
  done
) || { echo "sbu guard: sacct failed, nothing is counted, so nothing is allowed"; exit 1; }
read USED RUNNING < <(printf '%s\n' "$ROWS" | awk -F'|' -v name="${SBU_NAME:-}" '
  $1 == "" || seen[$1]++ { next }
  name != "" && index($7, name) != 1 { next }
  { b = 0; tres = ($5 != "") ? $5 : $6; n = split(tres, t, ","); for (i = 1; i <= n; i++) if (t[i] ~ /^billing=/) { sub("billing=", "", t[i]); b = t[i] } }
  $2 ~ /RUNNING|PENDING/ { run += b * $4 / 60; next }
  { used += b * $3 / 3600 }
  END { printf "%d %d\n", used, run }')
TOTAL=$((USED + RUNNING + NEW))
echo "sbu guard: used $USED, running/pending max $RUNNING, new max $NEW, total $TOTAL, cap $CAP"
[ "$TOTAL" -le "$CAP" ]
