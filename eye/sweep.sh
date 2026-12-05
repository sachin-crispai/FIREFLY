#!/usr/bin/env bash
# data-efficiency sweep: N train clips x 3 models x 3 seeds (connectome models are cheap at small N)
cd "$(dirname "$0")"; PY=../.venv-accel/bin/python
for N in ${SWEEP_N:-100 300 1000}; do for s in 0 1 2; do
  EP=$(( N <= 300 ? 40 : 15 ))
  for M in flyeye rewired cnn; do
    [ -f out/runs/$M-s$s-n$N.json ] || $PY train.py $M $s $EP $N > out/run-$M-$s-$N.err 2>&1 &
  done; wait
  ./st.py log "sweep N=$N seed $s done"
done; done
