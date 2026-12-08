#!/usr/bin/env bash
# Refuses a submission when used + running (worst case) + new (worst case) SBU would pass the cap.
# usage: sbu_guard.sh <new_job_max_sbu>   (cap from SBU_CAP, default 1000)
# Which jobs count:
#   SBU_LEDGER=<file>  the job ids in that file (one per line, e.g. appended from sbatch --parsable),
#                      of any age; an empty or missing file counts 0
#   otherwise          every job of this user since SBU_SINCE (default 2026-11-04)
# Running and pending jobs count at their full time limit, finished ones at their elapsed time.
# Snellius's sacct refuses -S ranges wider than about 7 days ("Too wide of a date range in query").
# The guard then refuses too; it used to count 0 and let every submission through.
CAP=${SBU_CAP:-1000}
NEW=${1:-0}
FIELDS="State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES"
if [ -n "${SBU_LEDGER:-}" ]; then
  IDS=$( { grep -oE '^[0-9]+' "$SBU_LEDGER" 2>/dev/null || true; } | paste -sd, -)
  WHAT="ledger $SBU_LEDGER"
  if [ -z "$IDS" ]; then ROWS=""; else ROWS=$(sacct -j "$IDS" -X -n -P -o $FIELDS 2>&1) || { echo "sbu guard: sacct failed, refusing: $ROWS" >&2; exit 1; }; fi
else
  SINCE=${SBU_SINCE:-2026-11-04}
  WHAT="jobs of $USER since $SINCE"
  ROWS=$(sacct -u "$USER" -S "$SINCE" -X -n -P -o $FIELDS 2>&1) || { echo "sbu guard: sacct failed, refusing: $ROWS" >&2; exit 1; }
fi
if printf '%s\n' "$ROWS" | grep -q 'error'; then echo "sbu guard: sacct reported an error, refusing: $ROWS" >&2; exit 1; fi
read USED RUNNING NJOBS < <(printf '%s\n' "$ROWS" | awk -F'|' '
  NF < 5 { next }
  { n++; b = 0; tres = ($4 != "") ? $4 : $5; k = split(tres, t, ","); for (i = 1; i <= k; i++) if (t[i] ~ /^billing=/) { sub("billing=", "", t[i]); b = t[i] } }
  $1 ~ /RUNNING|PENDING|REQUEUED|SUSPENDED/ { run += b * $3 / 60; next }
  { used += b * $2 / 3600 }
  END { printf "%d %d %d\n", used, run, n }')
TOTAL=$((USED + RUNNING + NEW))
echo "sbu guard ($WHAT, $NJOBS jobs): used $USED, running/pending max $RUNNING, new max $NEW, total $TOTAL, cap $CAP"
[ "$TOTAL" -le "$CAP" ]
