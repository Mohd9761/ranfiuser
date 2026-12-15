#!/usr/bin/env bash
# Run Model 2 seeds to completion, one seed per process, retrying any seed that dies
# (runs were killed repeatedly for memory while other apps were open), then merge all
# seeds into results/model2.json.
#
#   nohup scripts/run_model2_supervised.sh > results/model2_supervised.log 2>&1 &
#
# Seed 0 also runs the poisoning scenario. Every seed runs the twin in-process (lower
# memory); the Sync/Feedback transport figures come from a process-mode run given in
# TRANSPORT_FROM.
set -u
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
SEEDS="${SEEDS:-0 1 2}"
MAX_TRIES="${MAX_TRIES:-10}"
TRANSPORT_FROM="${TRANSPORT_FROM:-results/model2_v1/model2_seed0.json}"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

inputs=""
for s in $SEEDS; do
  out="results/model2_seed$s.json"
  inputs="$inputs $out"
  extra="--skip-poison"
  [ "$s" = "0" ] && extra=""
  try=1
  until [ -s "$out" ] && "$PY" -c "import json,sys; d=json.load(open('$out')); sys.exit(0 if d.get('per_seed') and d['protocol'].get('version') == 3 else 1)" 2>/dev/null; do
    if [ "$try" -gt "$MAX_TRIES" ]; then
      echo "[$(stamp)] seed $s: giving up after $MAX_TRIES attempts"; exit 1
    fi
    echo "[$(stamp)] seed $s: attempt $try"
    caffeinate -i -s "$PY" -u scripts/run_model2.py --seeds "$s" --twin inproc $extra --out "$out"
    code=$?
    echo "[$(stamp)] seed $s: attempt $try exited with code $code"
    try=$((try + 1))
    [ -s "$out" ] || sleep 60
  done
  echo "[$(stamp)] seed $s: done -> $out"
done

echo "[$(stamp)] merging:$inputs (transport from $TRANSPORT_FROM)"
"$PY" scripts/merge_model2_seeds.py $inputs --out results/model2.json --transport-from "$TRANSPORT_FROM"
echo "[$(stamp)] all done"
