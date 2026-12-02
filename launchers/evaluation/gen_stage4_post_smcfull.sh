#!/bin/bash
# gen_stage4_post_smcfull.sh (11-01, CPU only; the analysis of the stage 4 agreed on 10-31 with the full run and the projection rule):
# waits for the stage-4 runs of the full set smcfull, the projection set d256evcf3gf_smcfull_proj and the strict +-15% set
# d256evcf3gf_smcfull (seeds s42/s1337/s2024). Once all three seeds of a set are scored it appends to reveal_status/eyes_s4_smcfull.txt:
# per seed, the generated-branch summary (train log), the rows that got a generated pair (run_config n_gen_rows; the frames of the
# pairs files for reference) and how run_config differs from the matched-negative control d256evcf3 of the same seed (anything besides
# the negatives confounds the comparison); then eyes_stage4_boot.py against d256evcf3 and the five construction baselines; projection
# vs strict once both are done. Also reports a set the post hook did not queue, a FAILED flag (once) and a full run that ended without
# stage 4. Polls every 10 min; gives up after 40 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_smcfull.txt; FS=$ST/gen_full_smcfull.txt; GS=$V/reveal_esd/out/gen/samples_smcfull
PJ=d256evcf3gf_smcfull_proj; SJ=d256evcf3gf_smcfull; BASE=d256evcf3,d256evcf3r,d256evcf3blank,d256evcf3cor,d256evcf3bn,d256evcf3bnv
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
done3(){ for s in s42 s1337 s2024; do grep -q "^done eyes $1 $s " $L/job_eyes_$1_$s.flag 2>/dev/null || return 1; done; }
branch(){ echo "[s4 $1] frames with a generated negative: pairs_proj.jsonl $(cat $GS/pairs_proj.jsonl 2>/dev/null | wc -l), pairs.jsonl $(cat $GS/pairs.jsonl 2>/dev/null | wc -l)"
  for s in s42 s1337 s2024; do
    echo "[s4 $1 $s] $(grep -h '"branch_summary"' $L/train_eyes_$1_$s.log 2>/dev/null | tail -n 1) | $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('rows', c.get('n_rows'), 'with a negative', c.get('n_with_negative'), 'with a generated pair', c.get('n_gen_rows'))" $TR/$1_$s/run_config.json 2>&1 | tail -n 1)"
    echo "[s4 $1 $s] $(py $C/eyes_stage4_boot.py $1_$s d256evcf3_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-700)"
  done; }
boot(){ lab=$1; shift; py $C/eyes_stage4_boot.py "$@" > $L/s4boot_$lab.log 2>&1
  grep -E "^\[s4boot" $L/s4boot_$lab.log >> $OUT || echo "[s4 $lab] boot FAILED: $(grep -E 'Error' $L/s4boot_$lab.log | tail -n 1 | cut -c1-250)" >> $OUT; }
cd $V/mm_uncbirads
echo "[s4 smcfull] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
dp=0; dq=0; fl=" "
for i in $(seq 1 240); do
  for f in $(ls $L/job_eyes_${PJ}_s*.flag $L/job_eyes_${SJ}_s*.flag 2>/dev/null); do
    if grep -q "^FAILED" $f; then
      case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[s4 smcfull] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
    fi
  done
  g=$(cat $FS 2>/dev/null); q4=$(echo "$g" | grep "stage 4 queued")
  if [ -n "$q4" ]; then
    if [ $dp = 0 ] && ! echo "$q4" | grep -q "projection set"; then dp=2; echo "[s4 smcfull] projection set not queued: $q4" >> $OUT; fi
    if [ $dq = 0 ] && ! echo "$q4" | grep -q "strict"; then dq=2; echo "[s4 smcfull] strict set not queued: $q4" >> $OUT; fi
  elif echo "$g" | grep -q -E "finished|rc [1-9]|rc 0/[1-9]|stopping our shards"; then
    echo "[s4 smcfull] full run ended without stage 4: $(echo "$g" | tail -n 1)" >> $OUT; exit 1
  fi
  if [ $dp = 0 ] && done3 $PJ; then dp=1; branch $PJ >> $OUT; boot proj $PJ $BASE --reps 2000; fi
  if [ $dq = 0 ] && done3 $SJ; then dq=1; branch $SJ >> $OUT; boot strict $SJ $BASE --reps 2000; fi
  if [ $dp != 0 ] && [ $dq != 0 ]; then
    if [ $dp = 1 ] && [ $dq = 1 ]; then boot proj_strict $PJ $SJ --reps 2000; fi
    echo "[s4 smcfull] finished $(date -u +%FT%H:%MZ)" >> $OUT; exit 0
  fi
  sleep 600
done
echo "[s4 smcfull] gave up after 40 h $(date -u +%FT%H:%MZ) (projection $dp, strict $dq)" >> $OUT
