#!/bin/bash
# tfree_post.sh (second build, 2026-11-15, CPU only; started by tfree_smoke.sh when the primary generator passes): waits for the
# continuous-readout files of this build (flag "done tfree M SEED" and at least 894 lines each: 447 cases x 2 cells), then runs
# tfree_boot.py (the analysis fixed in sections 4 and 5 of the pre-registration) and publishes its "[tfree2" lines (aggregates
# only) as add1115_tfree2_<id>_result.txt in the mirror.
# Which secondary generator to wait for is read from reveal_esd/logs/add_1114/tfree_<id>_sec.txt, written by the pre-run check
# (d256sa, or empty when it was left out); TF_SEC overrides it. The analysis starts when the three files of the primary
# generator (d256ev3) are done and every run of the secondary generator is done, FAILED or noted as stalled (flag unchanged for
# 3 h), or when the primary has been complete for TF_GRACE seconds (default 3 h); tfree_boot.py leaves an incomplete secondary
# arm out. tfree_boot.py first computes the analysis of the first build again and compares it with that build's stored result
# (reveal_esd/logs/add_1114/tfree_result_<old id>.txt); when the lines differ nothing of the added generators is published.
# One watcher per build (flock); polls every 5 min; gives up after 96 h. A run that finishes after this watcher has ended is
# analysed by starting this script again by hand (it then publishes the result again, with that run).
set -u
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ID=$(basename "$K"); ID=${ID#g_}; SUF=_${ID:0:6}
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/tfree; PY=$V/envs/reveal/bin/python
M=${SURB_ROOT:?}/reveal_status; S=$L/add_1114/tfree_${ID}_status.txt; mkdir -p $L/add_1114
OLD=01a726719356; OLDSUF=_${OLD:0:6}; EXP=$L/add_1114/tfree_result_${OLD}.txt
SEC=${TF_SEC-$(cat $L/add_1114/tfree_${ID}_sec.txt 2> /dev/null || echo d256sa)}; GRACE=${TF_GRACE:-10800}
exec 9> $L/add_1114/tfree_post_${ID}.lock
flock -n 9 || { echo "[tfree2 post] not started $(date -u +%FT%H:%MZ): another watcher of this build holds the lock" >> $S; exit 0; }
note(){ echo "[tfree2 post] $*" >> $S; t=$M/.add1115_tfree2_part_$$; cp $S $t && mv $t $M/add1115_tfree2_${ID}_status.txt; }
py(){ env -u HF_TOKEN -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
flag(){ echo $L/job_tfree_${1}_$2$SUF.flag; }
ok(){ grep -q "^done tfree $1 $2 " $(flag $1 $2) 2> /dev/null && [ "$(grep -c . $O/tfree_${1}_$2$SUF.jsonl 2> /dev/null)" -ge 894 ]; }
failed(){ grep -q "^FAILED" $(flag $1 $2) 2> /dev/null; }
note "watcher start $(date -u +%FT%H:%MZ) (secondary generator: ${SEC:-none})"
seen=" "; stale=" "; pdone=0
for i in $(seq 1 1152); do
  prim=1; settled=1; sec=1
  for s in s42 s1337 s2024; do
    ok d256ev3 $s || prim=0
    for m in d256ev3 $SEC; do
      f=$(flag $m $s)
      if failed $m $s; then
        case "$seen" in *" ${m}_$s "*) ;; *) seen="$seen${m}_$s "; note "${m}_$s: FAILED flag $(date -u +%H:%MZ) (reason: reveal_esd/logs/tfree_${m}_$s$SUF.log on the server)";; esac
      elif [ -f $f ] && grep -q " since " $f && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 10800 ]; then
        case "$stale" in *" ${m}_$s "*) ;; *) stale="$stale${m}_$s "; note "${m}_$s: flag unchanged for 3 h ('$(cut -c1-60 $f)'); the run may have been killed $(date -u +%H:%MZ)";; esac
      fi
    done
    for m in $SEC; do
      ok $m $s || sec=0
      ok $m $s || failed $m $s || case "$stale" in *" ${m}_$s "*) ;; *) settled=0;; esac
    done
  done
  if [ $prim = 1 ] && [ $pdone = 0 ]; then pdone=$(date +%s); fi
  if [ $prim = 1 ] && [ $settled = 0 ] && [ $(( $(date +%s) - pdone )) -gt $GRACE ]; then
    note "the primary generator has been complete for more than $GRACE s and the secondary one is not: analysed without waiting $(date -u +%H:%MZ)"; settled=1
  fi
  if [ $prim = 1 ] && [ $settled = 1 ]; then
    cd $V/mm_uncbirads || { note "cannot enter mm_uncbirads"; exit 3; }
    py $K/tfree_boot.py --reps 2000 --suffix $SUF --old-suffix $OLDSUF --expect $EXP --out $L/add_1114/tfree_boot_${ID}.json > $L/add_1114/tfree_boot_${ID}.log 2>&1; rc=$?
    grep -E '^\[tfree2' $L/add_1114/tfree_boot_${ID}.log > $L/add_1114/tfree_result_${ID}.txt
    if [ $rc -eq 0 ] && grep -q '^\[tfree2\] finished' $L/add_1114/tfree_result_${ID}.txt; then
      t=$M/.add1115_tfree2_part_$$
      if cp $L/add_1114/tfree_result_${ID}.txt $t && mv $t $M/add1115_tfree2_${ID}_result.txt; then
        note "analysis done $(date -u +%FT%H:%MZ): $(grep -c . $L/add_1114/tfree_result_${ID}.txt) lines (secondary generator $([ -n "$SEC" ] && [ $sec = 1 ] && echo complete || echo 'not complete or left out: see the result lines'))"
      else
        note "analysis done $(date -u +%FT%H:%MZ), but the result could not be copied to the mirror (it is in reveal_esd/logs/add_1114/tfree_result_${ID}.txt on the server)"; exit 5
      fi
    else
      note "analysis FAILED (exit $rc): $(grep -E '^\[tfree2( check)?\] ' $L/add_1114/tfree_boot_${ID}.log | tail -n 1 | cut -c1-250) (full log: reveal_esd/logs/add_1114/tfree_boot_${ID}.log on the server)"
    fi
    exit $rc
  fi
  sleep 300
done
note "gave up after 96 h $(date -u +%FT%H:%MZ)"
exit 4
