#!/usr/bin/env bash
# queue: "model seed epochs N" — runs up to $P at once on the GPU, skips finished runs
cd "$(dirname "$0")"; PY=../.venv-accel/bin/python; P=${P:-3}
JOBS=( "cnn 1 40 100" "cnn 2 40 100" "cnn 0 40 300"
       "flyeye 1 40 100" "rewired 1 40 100" "flyeye 2 40 100" "rewired 2 40 100"
       "flyeye 0 30 300" "rewired 0 30 300" "cnn 1 40 300" "cnn 2 40 300"
       "flyeye 1 30 300" "rewired 1 30 300" )
for j in "${JOBS[@]}"; do
  set -- $j; tag="$1-s$2-n$4"
  [ -f out/runs/$tag.json ] && continue
  while [ "$(pgrep -f 'train.py' | wc -l)" -ge $((P + 4)) ]; do sleep 5; done
  $PY train.py $1 $2 $3 $4 > out/run-$tag.err 2>&1 &
  ./st.py log "queued → running $tag"
  sleep 2
done; wait
