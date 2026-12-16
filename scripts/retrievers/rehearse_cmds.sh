#!/usr/bin/env bash
# Checks stage 5 commands files before they are submitted (Retriever_Extension_Plan.md, checks T1-T2). 0 SBU, login node.
#   bash scripts/retrievers/rehearse_cmds.sh lint <cmds file>...                static checks of every file (seconds)
#   bash scripts/retrievers/rehearse_cmds.sh run <cmds file> <smoke index dir>  lint, rehearsal, then check (15-25 min)
#   bash scripts/retrievers/rehearse_cmds.sh check <cmds file> <rehearsal dir>  the checks of 'run' on an earlier rehearsal
# lint: every run_experiments line runs on E5 in $HOME/e5_runs with its own search log, in the background, with the seed
#   of the file name, and without --use_cache_from_opt, GEPA_MAX_METRIC_CALLS or --dry_run; only $HOME, $USER and
#   $SLURM_JOB_ID are used (jobs start with --export=NONE and qwen_job.sh runs under set -u); every eval_program line has
#   --port {portnum}, an index for e5, a program that exists or that a run line of the file makes, and an output label
#   with the file's seed; no run, cache or evaluation folder the file would write exists yet.
# run: executes the file the way qwen_job.sh does (foreground lines in this shell, '&' lines in the background, 'wait'),
#   in a clean environment with HOME pointing at a scratch folder, so nothing real is touched: the E5 index is the
#   smoke index (build_dense_index --smoke), the LM port is closed (every LM call fails at once), run_experiments gets
#   --dry_run (2 examples per split) and GEPA_MAX_METRIC_CALLS=1, eval_program gets --limit 2 and its own cache and
#   output folders. It shows that the variables reach the processes, the E5 switch, marker and provenance work,
#   GEPA saves its state and program, and the evaluation lines find the programs. The dry runs alone take about
#   10 min on a busy login node (get_benchmarks loads every benchmark).
# check: every run folder the file names has its config provenance, state, program, eager-load line and no cache wait;
#   every search log is all e5; every evaluation the file names has its summary and a search log of its own retriever
#   only; no background line failed or timed out; the log has no exception other than the closed port's connection
#   errors and no 'Already borrowed'.
set -uo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-}; shift || true
fail=0
bad() { echo "FAIL $*"; fail=1; }

# seed s, short benchmark b, benchmark B and program P of a commands file, from its name cmds_stage5_<b>_s<s>.txt
fileinfo() {
  s=$(basename "$1" .txt); s=${s##*_s}; b=$(basename "$1" .txt); b=${b#cmds_stage5_}; b=${b%_s*}
  case $b in hover) B=hoverBench P=HoverMultiHop ;; hotpot) B=HotpotQABench P=HotpotMultiHop ;; *) B= P= ;; esac
}
arg() { grep -oE -- "$1 [^ ]+" <<< "$2" | head -1 | cut -d' ' -f2; }

lint() {
  local f=$1 s b B P l o d out prog nrun=0 runs=()
  fileinfo "$f"
  [ -n "$B" ] || { bad "$f: unknown benchmark $b"; return; }
  [[ $s =~ ^[0-9]+$ ]] || { bad "$f: no seed in the file name"; return; }
  for v in $(grep -v '^#' "$f" | grep -oE '\$\{?[A-Za-z_][A-Za-z_0-9]*' | tr -d '${' | sort -u); do
    case $v in HOME|USER|SLURM_JOB_ID) ;; *) bad "$f: uses \$$v, which a job started with --export=NONE does not have (set -u stops the job)" ;; esac
  done
  while IFS= read -r l; do
    case $l in \#*|'') continue ;; esac
    if [[ $l == *scripts.run_experiments* ]]; then
      nrun=$((nrun + 1))
      for need in 'GEPA_EXPERIMENT_DIR=$HOME/e5_runs ' 'GEPA_RETRIEVER=e5 ' 'GEPA_DENSE_INDEX_DIR=$HOME/retrievers/e5-base-v2 ' 'GEPA_SEARCH_LOG=$HOME/e5_runs/search_logs/' "--seed $s &"; do
        [[ $l == *"$need"* ]] || bad "$f: a run_experiments line lacks '$need'"
      done
      for never in --use_cache_from_opt GEPA_MAX_METRIC_CALLS --dry_run; do
        [[ $l == *"$never"* ]] && bad "$f: a run_experiments line contains $never"
      done
      o=$(arg --optim_name "$l")
      runs+=("\$HOME/e5_runs/experiment_runs/seed_$s/${B}_${P}_${o}_qwen3-8b")
      for d in "$HOME/e5_runs/experiment_runs/seed_$s/${B}_${P}_${o}_qwen3-8b" "$HOME/e5_runs/experiment_cache_dirs/seed_$s/${B}_${P}_${o}_qwen3-8b"; do
        [ -e "$d" ] && bad "$f: $d exists already (move it and its cache aside before a rerun, G4)"
      done
    fi
    if [[ $l == *scripts.retrievers.eval_program* ]]; then
      [[ $l == *'--port {portnum}'* ]] || bad "$f: an eval_program line lacks --port {portnum}"
      [[ $l == *"--bench $b "* ]] || bad "$f: an eval_program line is not --bench $b"
      [[ $(arg --retriever "$l") == e5 && $l != *'--index_dir $HOME/retrievers/e5-base-v2'* ]] && bad "$f: an e5 eval_program line lacks --index_dir \$HOME/retrievers/e5-base-v2"
      prog=$(arg --program "$l")
      case $prog in
        baseline) ;;
        '$HOME/e5_runs/'*) printf '%s\n' "${runs[@]}" | grep -qxF "${prog%/evaluation_results/optimized_program}" \
            || bad "$f: $prog is not the program of a run line above it" ;;
        *) [ -e "$prog" ] || bad "$f: program $prog does not exist" ;;
      esac
      out=$(arg --out "$l")
      [[ $(basename "$out") =~ (_s${s}_|_r$((4 + s))_) ]] || bad "$f: output label $(basename "$out") does not carry seed $s"
      [[ $out == *'$SLURM_JOB_ID'* ]] || { [ -e "$out" ] && bad "$f: output folder $out exists already"; }
    fi
  done < "$f"
  [ $nrun -eq 2 ] || bad "$f: $nrun run_experiments lines, expected 2"
  grep -qx wait "$f" || bad "$f: no 'wait' line"
  [ -f "$HOME/e5_runs/RETRIEVER" ] && ! grep -qx e5 "$HOME/e5_runs/RETRIEVER" && bad "$HOME/e5_runs/RETRIEVER does not say e5"
  echo "lint $f: $nrun runs, seed $s, $b"
}

# what the file writes, with HOME=<rehearsal dir> and SLURM_JOB_ID=rehearsal: "run <run folder> <search log>" and
# "eval <retriever> <output folder>" lines, in file order
targets() {
  local f=$1 fake=$2 l s b B P o
  fileinfo "$f"
  while IFS= read -r l; do
    case $l in \#*|'') continue ;; esac
    if [[ $l == *scripts.run_experiments* ]]; then
      o=$(grep -oE 'GEPA_SEARCH_LOG=[^ ]+' <<< "$l" | cut -d= -f2)
      echo "run $fake/e5_runs/experiment_runs/seed_$s/${B}_${P}_$(arg --optim_name "$l")_qwen3-8b ${o//\$HOME/$fake}"
    elif [[ $l == *scripts.retrievers.eval_program* ]]; then
      o=$(arg --out "$l"); o=${o/#results\//$fake/results/}; o=${o//\$HOME/$fake}; o=${o//\$SLURM_JOB_ID/rehearsal}
      echo "eval $(arg --retriever "$l") $o"
    fi
  done < "$f"
}

check() {
  local f=$1 fake=$2 kind a c t k nrun=0 neval=0
  echo "--- checks of $fake (log: $fake/log.txt)"
  [ -f "$fake/log.txt" ] || { bad "$fake is not a rehearsal folder"; return; }
  [ -f "$fake/background_failures" ] && sed 's/^/FAIL /' "$fake/background_failures" && fail=1
  while read -r kind a c; do
    if [ "$kind" = run ]; then
      nrun=$((nrun + 1))
      for x in config.json evaluation_results/optimized_program gepa_state.bin run_log.txt; do [ -e "$a/$x" ] || bad "$a has no $x"; done
      grep -q '"retriever": "e5"' "$a/config.json" 2>/dev/null || bad "$a/config.json lacks the retriever provenance"
      grep -qF "\"search_log\": \"$c\"" "$a/config.json" 2>/dev/null || bad "$a/config.json does not name the search log $c"
      grep -q 'GEPA_RETRIEVER=e5: search\[e5|' "$a/run_log.txt" 2>/dev/null || bad "$a/run_log.txt lacks the eager-load line"
      # run_experiments prints 'Waiting for' to stdout (the job log), and writes cache_from_source_run.txt when it copies a cache
      grep -q 'Waiting for' "$fake/log.txt" 2>/dev/null && bad "a run waited for a cache source (log.txt)"
      [ -e "${a/\/experiment_runs\//\/experiment_cache_dirs\/}/cache_from_source_run.txt" ] && bad "$a: its cache was copied from a source run"
      t=$(wc -l < "$c" 2>/dev/null || echo 0); k=$(grep -c '"retriever": "e5"' "$c" 2>/dev/null)
      [ "$t" -gt 0 ] && [ "$t" -eq "${k:-0}" ] || bad "$c: ${k:-0} of $t searches are e5"
      echo "ok   run $(basename "$a"): provenance, eager load, state, program; $t searches, all e5"
    else
      neval=$((neval + 1))
      [ -f "$c/summary.json" ] || { bad "$c has no summary.json"; continue; }
      t=$(wc -l < "$c/search_log.jsonl" 2>/dev/null || echo 0)
      k=$(grep -c "\"retriever\": \"$a\"" "$c/search_log.jsonl" 2>/dev/null)
      [ "$t" -gt 0 ] && [ "$t" -eq "${k:-0}" ] || bad "$c/search_log.jsonl: ${k:-0} of $t searches are $a"
      echo "ok   evaluation $(basename "$c"): summary; $t searches, all $a"
    fi
  done < <(targets "$f" "$fake")
  [ $nrun -eq 2 ] || bad "$nrun run lines checked, expected 2"
  [ $neval -ge 1 ] || bad "no eval_program lines checked"
  # the closed port makes every LM call fail with a connection error; any other exception type is a finding
  grep -q 'Already borrowed' "$fake/log.txt" && bad "'Already borrowed' in $fake/log.txt (tokenizer race)"
  grep -oE '^[A-Za-z_.]+(Error|Exception)\b' "$fake/log.txt" | sort | uniq -c \
    | grep -vE ' (httpcore\.ConnectError|httpx\.ConnectError|openai\.APIConnectionError|litellm\.llms\.openai\.common_utils\.OpenAIError|litellm\.exceptions\.InternalServerError)$' \
    | sed 's/^/FAIL unexpected exception in the log:/' | grep . && fail=1
  return 0
}

rehearse() {
  local f=$1 smoke=$2 fake n=0 pids=() lines=() i p
  [ -f "$smoke/manifest.json" ] && grep -q '"smoke"' "$smoke/manifest.json" || { echo "$smoke is not a smoke index (build_dense_index --smoke)"; exit 1; }
  fake=$(mktemp -d "${TMPDIR:-/tmp}/rehearsal.XXXX")
  mkdir -p "$fake/retrievers/e5-base-v2" "$fake/e5_runs" "$fake/results" "$fake/cache"
  ln -s "$smoke"/* "$fake/retrievers/e5-base-v2/"
  touch "$fake/retrievers/e5-base-v2/ivf8192_flat_ip.faiss"   # the preflight line only tests that it exists
  echo e5 > "$fake/e5_runs/RETRIEVER"
  echo "rehearsal of $f in $fake"
  local RENV=(env -i HOME="$fake" USER="$USER" PATH=/usr/bin:/bin SLURM_JOB_ID=rehearsal LANG=C.UTF-8
    HF_HOME="$HOME/.cache/huggingface" NLTK_DATA="$HOME/nltk_data" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    OPENAI_API_KEY=dummy WANDB_API_KEY=dummy WANDB_MODE=disabled GEPA_USE_WANDB=0
    GEPA_MAX_METRIC_CALLS=1 GEPA_DENSE_ALLOW_SMOKE=1 GEPA_RETRIEVER_CACHE="$fake/retriever_cache")
  while IFS= read -r l; do
    case $l in \#*|'') continue ;; esac
    l=${l//\{portnum\}/9}
    if [[ $l == *scripts.run_experiments* ]]; then l=${l/ --seed / --dry_run --seed }; fi
    if [[ $l == *scripts.retrievers.eval_program* ]]; then
      n=$((n + 1)); l=${l/ --strict/}; l=${l/--out results\//--out $fake/results/}
      l=${l/eval_program /eval_program --limit 2 --cache_dir $fake/cache/$n }
    fi
    if [[ $l == wait ]]; then
      for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || echo "background line exited with $? (124: the rehearsal timeout): ${lines[$i]:0:200}" >> "$fake/background_failures"
      done
      pids=(); lines=(); continue
    fi
    if [[ $l =~ ^(.*[^[:space:]\&])[[:space:]]*\&[[:space:]]*$ ]]; then
      timeout 20m "${RENV[@]}" bash -uc "${BASH_REMATCH[1]}" >> "$fake/log.txt" 2>&1 & pids+=($!); lines+=("$l")
    else
      timeout 10m "${RENV[@]}" bash -uc "$l" >> "$fake/log.txt" 2>&1 || { bad "foreground line failed: ${l:0:150}"; break; }
    fi
  done < "$f"
  for p in "${pids[@]}"; do wait "$p" || echo "background line without a following 'wait' exited with $?" >> "$fake/background_failures"; done
  check "$f" "$fake"
}

# one block, read whole before it runs, so editing this file during a rehearsal cannot change what the rehearsal does
{
case $mode in
  lint) [ $# -ge 1 ] || { sed -n '2,5p' "$0"; exit 2; }; for f in "$@"; do lint "$f"; done ;;
  run) [ $# -eq 2 ] || { sed -n '2,5p' "$0"; exit 2; }; lint "$1"; rehearse "$1" "$2" ;;
  check) [ $# -eq 2 ] || { sed -n '2,5p' "$0"; exit 2; }; check "$1" "$2" ;;
  *) sed -n '2,21p' "$0"; exit 2 ;;
esac
[ $fail -eq 0 ] && echo "PASS" || { echo "FAILED"; exit 1; }
exit 0
}
