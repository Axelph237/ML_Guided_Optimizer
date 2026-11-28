#!/bin/bash
# Runs inside the container from /root, where the rule files live. Labels
# every run directory listed in <list> in parallel; each run's labels and log
# go to <densify dir>/labels/<gateset>/<seed>/<circuit>/.
#   densify_runs.sh <densify dir> <list> <states_per_run> <budget_s> <max_gates>
set -u
DST="$1"; LIST="$2"; STATES="$3"; BUDGET_S="$4"; MAX_GATES="$5"
LOGBACK="$(cd "$(dirname "$0")" && pwd)/logback-densify.xml"
cd /root
fail=0
pids=()
while read -r run; do
  [ -n "$run" ] || continue
  rel="${run#*/logs/}"
  gs="${rel%%/*}"
  # Same rule files optimize.sh passes as -r and -sr.
  case "$gs" in
    ibmnew) r=rules_ibmnew_q3_5.txt; sr=anchored_ibmnew_q3.txt ;;
    nam) r=rules_nam_q3_5.txt; sr=anchored_nam_q3.txt ;;
    *) echo "unknown gateset $gs in $run" >&2; fail=1; continue ;;
  esac
  out="$DST/labels/$rel"
  mkdir -p "$out"
  java --enable-preview -Xss256m -Xmx8g -Dsemantics.pool.size=2 -Dlogback.configurationFile="$LOGBACK" -cp "$DST/qsymb.jar" Densify \
    -run "/project/$run" -out "$out/labels.jsonl" -r "$r" -sr "$sr" \
    -states "$STATES" -budget "$BUDGET_S" -maxgates "$MAX_GATES" -gain > "$out/densify.log" 2>&1 &
  pids+=($!)
  echo "[$(date +%H:%M:%S)] started $rel"
done < "$LIST"
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[$(date +%H:%M:%S)] done, failures: $fail"
exit "$fail"
