#!/bin/bash
# Final analysis run on the frozen dataset (2026-11-22): main-model E3 (main analysis set), cross-cut + mechanisms,
# all downstream analyses, then the one-line all-trials sensitivity (TRIAL_SET=all, results tagged syn_v4_all).
# usage: bash scripts/final_chain.sh <suffix>
cd "$(dirname "$0")/.."
S=${1:-final}; PY="${PY:-python}"; step() { n=$1; shift; echo "START $n $(date -u +%H:%M:%S)"; "$@" > logs/${n}_$S.log 2>&1; rc=$?; echo "END $n rc=$rc $(date -u +%H:%M:%S)"; }
E2_DEMO=1 step run_real $PY src/run_real.py runs/syn_v4/model.pt
step crosscut $PY src/crosscut.py
step mechanisms $PY src/mechanisms.py
bash scripts/downstream_chain.sh $S
E2_DEMO=1 TRIAL_SET=all step run_real_all $PY src/run_real.py runs/syn_v4/model.pt
step impact_all_trials $PY src/impact.py syn_v4_all all
echo "FINAL CHAIN DONE"
