#!/bin/bash
# Downstream analyses after run_real (main analysis set unless TRIAL_SET=all). Writes logs/<step>_<suffix>.log and
# logs/downstream_<suffix>.done when finished. usage: bash scripts/downstream_chain.sh <suffix>
cd "$(dirname "$0")/.."
S=${1:-nice}; PY=.venv/bin/python; export CUDA_VISIBLE_DEVICES=5
rm -f logs/downstream_$S.done
step() { n=$1; shift; echo "START $n $(date -u +%H:%M:%S)"; "$@" > logs/${n}_$S.log 2>&1; rc=$?; echo "END $n rc=$rc $(date -u +%H:%M:%S)"; }
step impact_all  $PY src/impact.py syn_v4 all
step impact_conf $PY src/impact.py syn_v4 conf
step impact_disc $PY src/impact.py syn_v4 disc
step dose        $PY src/dose_response.py syn_v4
step maturity    $PY src/maturity.py
step stats_cluster $PY src/stats_cluster.py
cp logs/stats_cluster_$S.log results/stats_cluster.txt
step decisive    $PY src/decisive.py
cp logs/decisive_$S.log results/decisive.txt
step landmark_e3 $PY src/landmark_e3.py
cp logs/landmark_e3_$S.log results/landmark_e3.txt
step nice_landmarks $PY src/nice_landmarks.py
cp logs/nice_landmarks_$S.log results/nice_landmarks.txt
echo ALL_DONE > logs/downstream_$S.done; echo "CHAIN DONE"
