#!/bin/bash
# Fresh baselines for the real pairs (2026-11-22): export R inputs for the superset of pairs (TRIAL_SET=all, so the
# main analysis and the all-trials sensitivity share one set of baseline fits), move old outputs aside (stale-cache rule),
# run flexsurv/RP/cure (baselines.R), survextrap and SurvivalPFN (GPU) in parallel.
# usage: bash scripts/baseline_chain.sh <stamp>
cd "$(dirname "$0")/.."
ST=${1:-$(date -u +%Y%m%d_%H%M)}
mkdir -p results/_stale_$ST data/proc/r_in/_stale_$ST
for d in r_real sx_real pfn_real; do [ -d results/$d ] && mv results/$d results/_stale_$ST/$d; done
[ -d data/proc/r_in/real ] && mv data/proc/r_in/real data/proc/r_in/_stale_$ST/real
TRIAL_SET=all "${PY:-python}" src/run_real.py export > logs/export_r_$ST.log 2>&1 || { echo "EXPORT FAILED"; exit 1; }
tail -1 logs/export_r_$ST.log
mkdir -p results/r_real results/sx_real results/pfn_real
Rscript scripts/baselines.R data/proc/r_in/real results/r_real 24 > logs/baselines_$ST.log 2>&1 &
Rscript scripts/survextrap_bl.R data/proc/r_in/real results/sx_real 24 > logs/survextrap_$ST.log 2>&1 &
"${PY:-python}" scripts/pfn_baseline.py data/proc/r_in/real results/pfn_real > logs/pfn_$ST.log 2>&1 &
wait
echo "BASELINES DONE r_real $(ls results/r_real | wc -l) sx_real $(ls results/sx_real | wc -l) pfn $(ls results/pfn_real | grep -c csv)"
