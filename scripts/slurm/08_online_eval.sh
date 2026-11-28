#!/bin/bash
# Submits a live evaluation: full optimizer runs of one split's circuits under
# each policy, one run per array task (2 CPUs, 16 GB), with trajectory logging.
# Every policy runs every circuit with the same seeds, so policies compare
# circuit by circuit. Run on a login node from the project root:
#   bash scripts/slurm/08_online_eval.sh <name> <ranking.json> [policies] [seeds] [timeout_s] [split] [gatesets]
# Defaults: policies "uniform ranked", seeds "1 2 3 4 5", timeout 600, split val, gatesets ibmnew.
# A policy named ranked-<label> also runs the ranking, under its own name, so a
# second ranking compares with earlier campaigns without colliding with "ranked".
# The ranking file comes from python -m qpolicy.eval.ranking and is copied into
# the campaign. Analyze with: uv run python -m qpolicy.eval.online runs/eval_<name>
set -euo pipefail
USAGE="usage: 08_online_eval.sh <name> <ranking.json> [policies] [seeds] [timeout_s] [split] [gatesets]"
CAMPAIGN="runs/eval_${1:?$USAGE}"
RANKING="${2:?$USAGE}"
POLICIES="${3:-uniform ranked}"
SEEDS="${4:-1 2 3 4 5}"
TIMEOUT_S="${5:-600}"
SPLIT="${6:-val}"
GATESETS="${7:-ibmnew}"
MAX_PARALLEL="${MAX_PARALLEL:-1000}"
# The run's own budget plus time for the JVM, rule loading and writing results.
TIME_MIN=$(( TIMEOUT_S / 60 + 20 ))

[ -f "$RANKING" ] || { echo "FATAL: $RANKING not found" >&2; exit 1; }
[ -f "splits/$SPLIT.txt" ] || { echo "FATAL: splits/$SPLIT.txt not found" >&2; exit 1; }
[ ! -e "$CAMPAIGN" ] || { echo "FATAL: $CAMPAIGN already exists; pick a new name" >&2; exit 1; }
for p in $POLICIES; do
  case "$p" in uniform|ranked|ranked-*) ;; *) echo "FATAL: unknown policy $p" >&2; exit 1 ;; esac
done
# A ranked run dies at startup if its ranking does not fit the run's rules, so check it first against a rule set an
# earlier campaign logged for each gate set. Plain python3 (3.6 on the login nodes) is enough.
if [[ " $POLICIES " == *" ranked"* ]]; then
  for gs in $GATESETS; do
    # -print -quit, not | head -1: head closing the pipe kills find, and pipefail then exits the script silently.
    rules=$(find runs/collect_*/logs/"$gs" -name rules.json -print -quit 2>/dev/null || true)
    if [ -z "$rules" ]; then echo "WARN: no logged rules.json for $gs; ranking not checked" >&2; continue; fi
    python3 - "$RANKING" "$rules" <<'PY' || { echo "FATAL: $RANKING does not fit $rules" >&2; exit 1; }
import json, sys
ranking, rules = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))["rules"]
ids, keys = ranking["rule_ids"], ranking["rule_keys"]
assert len(ids) == len(keys) == len(set(ids)), "rule_ids and rule_keys must pair up without repeats"
bad = [i for i, k in zip(ids, keys) if not 0 <= i < len(rules) or rules[i]["key"] != k]
assert not bad, "rule ids whose key does not match: %s" % bad[:5]
print("ranking fits %s (%d rules)" % (sys.argv[2], len(rules)))
PY
  done
fi
mkdir -p "$CAMPAIGN/lists" runs/slurm
cp "$RANKING" "$CAMPAIGN/ranking.json"

: > "$CAMPAIGN/tasks.txt"
while read -r b; do
  [ -n "$b" ] || continue
  echo "$b" > "$CAMPAIGN/lists/$b.txt"
  for gs in $GATESETS; do
    for seed in $SEEDS; do
      for p in $POLICIES; do echo "$p $gs $seed $b" >> "$CAMPAIGN/tasks.txt"; done
    done
  done
done < "splits/$SPLIT.txt"
NTASKS=$(wc -l < "$CAMPAIGN/tasks.txt")
printf 'policies=%s\nseeds=%s\ntimeout_s=%s\nsplit=%s\ngatesets=%s\nranking=%s\nsubmitted=%s\nproject_commit=%s\nfork_commit=%s\n' \
  "$POLICIES" "$SEEDS" "$TIMEOUT_S" "$SPLIT" "$GATESETS" "$RANKING" "$(date -Iseconds)" "$(git rev-parse HEAD)" \
  "$(git -C third_party/qsymb rev-parse HEAD)" > "$CAMPAIGN/campaign.txt"

BUILD=$(sbatch --parsable scripts/slurm/05a_build_jar.sbatch "$CAMPAIGN")
ARRAY=$(sbatch --parsable --dependency=afterok:"$BUILD" --array=0-$((NTASKS - 1))%"$MAX_PARALLEL" \
  --time="$TIME_MIN" scripts/slurm/08b_eval_task.sbatch "$CAMPAIGN" "$TIMEOUT_S")
echo "eval $CAMPAIGN: $NTASKS runs of ${TIMEOUT_S}s (policies: $POLICIES), build job $BUILD, array job $ARRAY"
