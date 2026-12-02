#!/bin/bash
# tfree_post.sh (2026-11-14, CPU only; started by tfree_smoke.sh on PASS): waits for the nine continuous-readout files of this
# build (flag "done tfree M SEED" and at least 894 lines each: 447 cases x 2 cells), then runs tfree_boot.py (the pre-registered
# analysis) and publishes its "[tfree" lines (aggregates only) as add1114_tfree_<id>_result.txt in the mirror. The analysis
# starts when the six primary files (d256evcf3, d256ev3sa) are done and every random-negative run is either done or FAILED;
# tfree_boot.py leaves that arm out when it is incomplete. A run whose flag has not changed for 3 h is noted once (a killed
# job writes no FAILED flag). One watcher per build (flock); polls every 5 min; gives up after 96 h. A run queued again after
# this watcher has ended is analysed by starting this script again by hand.
set -u
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ID=$(basename "$K"); ID=${ID#g_}; SUF=_${ID:0:6}
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/tfree; PY=$V/envs/reveal/bin/python
M=${SURB_ROOT:?}/reveal_status; S=$L/add_1114/tfree_${ID}_status.txt; mkdir -p $L/add_1114
exec 9> $L/add_1114/tfree_post_${ID}.lock
flock -n 9 || exit 0
note(){ echo "[tfree post] $*" >> $S; t=$M/.add1114_tfree_part_$$; cp $S $t && mv $t $M/add1114_tfree_${ID}_status.txt; }
py(){ env -u HF_TOKEN -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
flag(){ echo $L/job_tfree_${1}_$2$SUF.flag; }
ok(){ grep -q "^done tfree $1 $2 " $(flag $1 $2) 2> /dev/null && [ "$(grep -c . $O/tfree_${1}_$2$SUF.jsonl 2> /dev/null)" -ge 894 ]; }
failed(){ grep -q "^FAILED" $(flag $1 $2) 2> /dev/null; }
note "watcher start $(date -u +%FT%H:%MZ)"
seen=" "; stale=" "
for i in $(seq 1 1152); do
  prim=1; settled=1; rnd=1
  for s in s42 s1337 s2024; do
    for m in d256evcf3 d256ev3sa; do ok $m $s || prim=0; done
    ok d256evcf3r $s || rnd=0
    ok d256evcf3r $s || failed d256evcf3r $s || settled=0
    for m in d256evcf3 d256ev3sa d256evcf3r; do
      f=$(flag $m $s)
      if failed $m $s; then
        case "$seen" in *" ${m}_$s "*) ;; *) seen="$seen${m}_$s "; note "${m}_$s: FAILED flag $(date -u +%H:%MZ) (reason: reveal_esd/logs/tfree_${m}_$s$SUF.log on the server)";; esac
      elif [ -f $f ] && grep -q " since " $f && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 10800 ]; then
        case "$stale" in *" ${m}_$s "*) ;; *) stale="$stale${m}_$s "; note "${m}_$s: flag unchanged for 3 h ('$(cut -c1-60 $f)'); the run may have been killed $(date -u +%H:%MZ)";; esac
      fi
    done
  done
  if [ $prim = 1 ] && [ $settled = 1 ]; then
    cd $V/mm_uncbirads || { note "cannot enter mm_uncbirads"; exit 3; }
    py $K/tfree_boot.py --reps 2000 --suffix $SUF --out $L/add_1114/tfree_boot_${ID}.json > $L/add_1114/tfree_boot_${ID}.log 2>&1; rc=$?
    grep -E '^\[tfree' $L/add_1114/tfree_boot_${ID}.log > $L/add_1114/tfree_result_${ID}.txt
    if [ $rc -eq 0 ] && grep -q '^\[tfree\] finished' $L/add_1114/tfree_result_${ID}.txt; then
      t=$M/.add1114_tfree_part_$$; cp $L/add_1114/tfree_result_${ID}.txt $t && mv $t $M/add1114_tfree_${ID}_result.txt
      note "analysis done $(date -u +%FT%H:%MZ): $(grep -c . $L/add_1114/tfree_result_${ID}.txt) lines (random-negative arm $([ $rnd = 1 ] && echo complete || echo 'incomplete: see the result lines'))"
    else
      note "analysis FAILED (exit $rc): $(grep -E '^\[tfree\] ' $L/add_1114/tfree_boot_${ID}.log | tail -n 1 | cut -c1-250) (full log: reveal_esd/logs/add_1114/tfree_boot_${ID}.log on the server)"
    fi
    exit $rc
  fi
  sleep 300
done
note "gave up after 96 h $(date -u +%FT%H:%MZ)"
