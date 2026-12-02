#!/bin/bash
cd ${SURB_ROOT:?}/ntk_smallnet_1106/code
PY=${SURB_ROOT:?}/envs/reveal/bin/python
SYNC=${SURB_ROOT:?}/reveal_status
export CUDA_VISIBLE_DEVICES=0
T=pm1
( while true; do sleep 1200; { echo "[ntk $T] progress $(date -u +%FT%TZ)"; tail -3 ../full_$T.log 2>/dev/null; } > $SYNC/ntk_smallnet_pm1_progress.txt; done ) &
LOOP=$!
$PY ntk_shortcut.py --grid smoke --device cuda --jobs 4 --targets $T --out ../smoke_cuda_$T > ../smoke_cuda_$T.log 2>&1
$PY ntk_shortcut.py --grid full --device cuda --jobs 4 --targets $T --out ../results_$T > ../full_$T.log 2>&1
RC=$?
kill $LOOP 2>/dev/null
{ echo "[ntk $T] finished rc=$RC $(date -u +%FT%TZ)"; echo "--- smoke (cuda) tail"; tail -25 ../smoke_cuda_$T.log; echo "--- full tail"; tail -80 ../full_$T.log; } > $SYNC/ntk_smallnet_$T.txt
