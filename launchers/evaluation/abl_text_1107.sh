#!/bin/bash
# abl_text_1107.sh (11-07, CPU only; written into setup/ by patch_rescore.sh and started by it with nohup setsid). For each
# split in reveal_esd/logs/abl_text_1107/splits.txt: moves an earlier result of this run's own file out/zs_score_<split>.json
# aside, runs `abl_text_1107.py score <split> <key>` once per key of ready_<split>.txt (saved decodes only, the control key
# first; if the control does not reproduce 'generator' the split stops there), then `abl_text_1107.py check`. Each score
# call imports zs_score.py and writes only reveal_esd/logs/abl_text_1107/out/zs_score_<split>.json. No lock is taken, as no
# shared file is written: reveal_status/zs_score_<split>.json is only read, and its sha256 is logged at the start and the end
# of each split (informational: other scorers may write it). Same invocation as the 11-06 re-scoring (cd reveal_esd/code,
# CUDA_VISIBLE_DEVICES= , envs/reveal python), plus nice and 4 OpenMP threads.
# Log: reveal_status/abl_text_1107.log; results: reveal_status/abl_text_1107_<split>.json and abl_text_1107.tsv.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; L=$V/reveal_esd/logs; RUN=$L/abl_text_1107
ST=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python; LOG=$ST/abl_text_1107.log
echo $$ > $RUN/driver.pid
cd $C || { echo "[abl_text] cannot enter $C; nothing scored" >> $LOG; exit 1; }
cpu(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 "$@" < /dev/null; }
h16(){ if [ -f "$1" ]; then sha256sum "$1" | cut -c1-16; else echo absent; fi; }
cat $RUN/prelaunch.txt >> $LOG 2>/dev/null   # what patch_rescore.sh printed up to the start: scorer check and precheck
nd=$(grep -c '^\[abl_text\]   ' $RUN/precheck.txt 2>/dev/null); [ "${nd:-0}" -gt 8 ] && grep '^\[abl_text\]   ' $RUN/precheck.txt | tail -n +9 >> $LOG
echo "[abl_text] scoring started $(date -u +%FT%TZ) (pid $$; splits $(cat $RUN/splits.txt))" >> $LOG
mkdir -p $RUN/out; D=$(date -u +%m%dT%H%M%S)
for sp in $(cat $RUN/splits.txt); do
  K=$RUN/ready_$sp.txt
  [ -s $K ] || { echo "[abl_text] $sp: no key ready, nothing scored" >> $LOG; continue; }
  h0=$(h16 $ST/zs_score_$sp.json)
  [ -f $RUN/out/zs_score_$sp.json ] && mv -f $RUN/out/zs_score_$sp.json $RUN/out/zs_score_$sp.prev_$D.json
  n=0; t0=$(date +%s)
  while read -r k; do
    [ -n "$k" ] || continue
    cpu timeout 5400 $PY $S/abl_text_1107.py score $sp "$k" > $RUN/score_${sp}_$n.log 2>&1; rc=$?
    grep -h '^\[score' $RUN/score_${sp}_$n.log | grep -v '] wrote ' | cut -c1-420 >> $LOG
    if [ $rc -ne 0 ]; then
      echo "[abl_text] $sp $k: score exit $rc (logs/abl_text_1107/score_${sp}_$n.log): $(tail -n 1 $RUN/score_${sp}_$n.log | cut -c1-240)" >> $LOG
    fi
    n=$((n + 1))
    if [ $n -eq 1 ]; then
      cpu $PY $S/abl_text_1107.py ctl $sp $ST $RUN >> $LOG 2>&1 || { echo "[abl_text] $sp: control does not reproduce generator; other keys of this split not scored" >> $LOG; break; }
    fi
  done < $K
  cpu $PY $S/abl_text_1107.py check $sp $ST $RUN >> $LOG 2>&1 || echo "[abl_text] $sp: check exit $? (see the verdict line above)" >> $LOG
  h1=$(h16 $ST/zs_score_$sp.json)
  [ "$h0" = "$h1" ] && same="unchanged" || same="changed by another writer (this run writes only logs/abl_text_1107/out)"
  echo "[abl_text] $sp: $n scorer calls in $(( ($(date +%s) - t0) / 60 )) min; reveal_status/zs_score_$sp.json sha256 $h0 at start, $h1 at end: $same" >> $LOG
done
echo "[abl_text] finished $(date -u +%FT%TZ); zs_score.py $(h16 $C/zs_score.py)" >> $LOG
