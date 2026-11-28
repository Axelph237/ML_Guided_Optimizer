#!/bin/bash
# Runs inside the container from /root, where the rule files live. Runs every
# "<run> <shard> <seed shard>" unit listed in <list> in parallel; each unit
# labels one state of its run into
# <densify dir>/labels/<gateset>/<seed>/<circuit>/labels_<shard>[_s<seed shard>].jsonl.
#   rollout_units.sh <densify dir> <list> <stochastic|reseed|tree> <shards> <seeds> <horizon> <max_gates> <seed_shards>
set -u
DST="$1"; LIST="$2"; MODE="$3"; SHARDS="$4"; SEEDS="$5"; HORIZON="$6"; MAX_GATES="$7"; SEED_SHARDS="$8"
case "$MODE" in
  stochastic) flags=(-rollouts "$SEEDS" -horizon "$HORIZON") ;;
  reseed) flags=(-rollouts "$SEEDS" -horizon "$HORIZON" -reseed) ;;
  tree) flags=(-tree) ;;
  *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
LOGBACK="$(cd "$(dirname "$0")" && pwd)/logback-densify.xml"
cd /root
fail=0
pids=()
while read -r run shard seed_shard; do
  [ -n "$run" ] || continue
  rel="${run#*/logs/}"
  gs="${rel%%/*}"
  # Same rule files optimize.sh passes as -r and -sr; Densify builds the -lr list from -r.
  case "$gs" in
    ibmnew) r=rules_ibmnew_q3_5.txt; sr=anchored_ibmnew_q3.txt ;;
    nam) r=rules_nam_q3_5.txt; sr=anchored_nam_q3.txt ;;
    *) echo "unknown gateset $gs in $run" >&2; fail=1; continue ;;
  esac
  out="$DST/labels/$rel"
  mkdir -p "$out"
  name="$shard"
  extra=()
  if [ "$SEED_SHARDS" -gt 1 ]; then
    name="${shard}_s${seed_shard}"
    extra=(-seedshard "$seed_shard/$SEED_SHARDS")
  fi
  java --enable-preview -Xss256m -Xmx8g -Dsemantics.pool.size=2 -Dlongrule.reverse=true -Dlogback.configurationFile="$LOGBACK" -cp "$DST/qsymb.jar" Densify \
    -run "/project/$run" -out "$out/labels_$name.jsonl" -r "$r" -sr "$sr" \
    -states 1 -shard "$shard/$SHARDS" "${flags[@]}" ${extra[@]+"${extra[@]}"} -maxgates "$MAX_GATES" \
    > "$out/densify_$name.log" 2>&1 &
  pids+=($!)
  echo "[$(date +%H:%M:%S)] started $rel shard $name"
done < "$LIST"
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[$(date +%H:%M:%S)] done, failures: $fail"
exit "$fail"
