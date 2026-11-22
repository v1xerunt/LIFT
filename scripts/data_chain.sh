#!/bin/bash
# Rebuild the curated dataset after read / geometry fixes (2026-11-22):
#   reconstruct (all panels) -> drop old 'PENDING RE-READ' exclusions -> curate -> qc_facts -> facts gate (adds PENDING
#   exclusions for severe paper-fact mismatches) -> curate again -> qc_facts again (final).
# The gate always judges a curate run that includes every panel, so a fixed panel comes back and a broken one stays out.
# usage: bash scripts/data_chain.sh <suffix>
cd "$(dirname "$0")/.."
S=${1:-fix}; PY="${PY:-python}"
step() { n=$1; shift; echo "START $n $(date -u +%H:%M:%S)"; "$@" > logs/${n}_$S.log 2>&1; rc=$?; echo "END $n rc=$rc $(date -u +%H:%M:%S)"; [ $rc -eq 0 ] || { echo "CHAIN FAILED at $n"; exit 1; }; }
step reconstruct $PY scripts/digitize/reconstruct.py bench
step reset_gate $PY -c "
import csv
f='data/real/exclude_tasks.csv'; ex=[e for e in csv.DictReader(open(f,encoding='utf-8')) if not e['reason'].startswith('PENDING RE-READ')]
w=csv.DictWriter(open(f,'w',newline='',encoding='utf-8'),['task_id','reason'],quoting=csv.QUOTE_ALL); w.writeheader(); w.writerows(ex); print(len(ex))"
step curate1 $PY scripts/digitize/curate.py
step qc1 $PY src/qc_facts.py
step gate $PY scripts/digitize/facts_gate.py
step curate2 $PY scripts/digitize/curate.py
step qc2 $PY src/qc_facts.py
echo "DATA CHAIN DONE"
