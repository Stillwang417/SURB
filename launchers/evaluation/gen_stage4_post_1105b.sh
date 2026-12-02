#!/bin/bash
# gen_stage4_post_1105b.sh (11-05 noon, CPU only): once d256evcf3dirgab_smcfull_proj (s42, s1337, s2024) is scored, its settings and
# cfgdiff against d256evcf3gab_smcfull_proj, then eyes_stage4_boot.py (2000 reps), eyes_s4_diag.py parts i,ii and eyes_seedperm.py
# against d256evcf3, d256evcf3w2, d256evcf3dir, d256evcf3gab_smcfull_proj and d256evcf3balgab_smcfull_proj, appended to
# reveal_status/eyes_s4_1105b.txt. Reports FAILED flags once. Polls every 10 min; gives up after 72 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_1105b.txt; A=d256evcf3dirgab_smcfull_proj; S3=s42,s1337,s2024
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
done1(){ grep -q "^done eyes $1 $2 " $L/job_eyes_${1}_$2.flag 2>/dev/null; }
cd $V/mm_uncbirads
echo "[1105b] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "
for i in $(seq 1 432); do
  for s in s42 s1337 s2024; do
    f=$L/job_eyes_${A}_$s.flag
    if [ -f $f ] && grep -q "^FAILED" $f; then
      case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[1105b] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
    fi
  done
  if done1 $A s42 && done1 $A s1337 && done1 $A s2024; then
    for s in s42 s1337 s2024; do
      echo "[1105b dirgab $A $s] $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('seed', c.get('seed'), 'cf_bal', c.get('cf_bal'), 'gen_add', c.get('gen_add'), 'gen_bal', c.get('gen_bal'), 'gen_tok', c.get('gen_tok'))" $TR/${A}_$s/run_config.json 2>&1 | tail -n 1 | cut -c1-400)" >> $OUT
      echo "[1105b dirgab cfgdiff $s] $(py $C/eyes_stage4_boot.py ${A}_$s d256evcf3gab_smcfull_proj_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-600)" >> $OUT
    done
    B=d256evcf3,d256evcf3w2,d256evcf3dir,d256evcf3gab_smcfull_proj,d256evcf3balgab_smcfull_proj
    py $C/eyes_stage4_boot.py $A $B --seeds $S3 --reps 2000 > $L/s4boot_1105_dirgab.log 2>&1
    if grep -q '^\[s4boot' $L/s4boot_1105_dirgab.log; then grep '^\[s4boot' $L/s4boot_1105_dirgab.log | sed "s/^\[s4boot/[s4boot dirgab/" >> $OUT
    else echo "[1105b] boot dirgab FAILED: $(grep -E 'Error' $L/s4boot_1105_dirgab.log | tail -n 1 | cut -c1-250)" >> $OUT; fi
    py $C/eyes_s4_diag.py $A $B --seeds $S3 --parts i,ii >> $OUT 2>&1 || echo "[1105b] diag dirgab FAILED" >> $OUT
    py $C/eyes_seedperm.py $A $B --seeds $S3 >> $OUT 2>&1 || echo "[1105b] seedperm dirgab FAILED" >> $OUT
    echo "[1105b] dirgab finished $(date -u +%FT%H:%MZ)" >> $OUT; exit 0
  fi
  sleep 600
done
echo "[1105b] watcher gave up after 72 h $(date -u +%FT%H:%MZ)" >> $OUT
