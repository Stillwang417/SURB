#!/bin/bash
# gen_stage4_post_genadd.sh (11-01, CPU only): the analysis of stage 4 "add, not replace" (d256evcf3ga_smcfull_proj, seeds
# s42/s1337/s2024). Once all three seeds are scored it appends to reveal_status/eyes_s4_genadd.txt:
# per seed, the generated-branch summary (train log), the rows with a generated pair and gen_add (run_config) and how run_config
# differs from d256evcf3 of the same seed; then eyes_stage4_boot.py against d256evcf3 (hinge weight 1), d256evcf3w2 (weight 2; the add
# arm's total hinge weight lies in between, so a gain counts for the generated negatives only if it beats both on the edited
# descriptors), the replacement arms d256evcf3gf_smcfull_proj and d256evcf3gf_smcfull, and the five construction baselines. Reports a
# FAILED flag once. Polls every 10 min; gives up after 30 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_genadd.txt; AJ=d256evcf3ga_smcfull_proj
BASE=d256evcf3,d256evcf3w2,d256evcf3gf_smcfull_proj,d256evcf3gf_smcfull,d256evcf3r,d256evcf3blank,d256evcf3cor,d256evcf3bn,d256evcf3bnv
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
done3(){ for s in s42 s1337 s2024; do grep -q "^done eyes $1 $s " $L/job_eyes_$1_$s.flag 2>/dev/null || return 1; done; }
cd $V/mm_uncbirads
echo "[s4 genadd] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "
for i in $(seq 1 180); do
  for f in $(ls $L/job_eyes_${AJ}_s*.flag 2>/dev/null); do
    if grep -q "^FAILED" $f; then
      case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[s4 genadd] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
    fi
  done
  if done3 $AJ; then
    for s in s42 s1337 s2024; do
      echo "[s4 $AJ $s] $(grep -h '"branch_summary"' $L/train_eyes_${AJ}_$s.log 2>/dev/null | tail -n 1) | $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('rows', c.get('n_rows'), 'with a negative', c.get('n_with_negative'), 'with a generated pair', c.get('n_gen_rows'), 'gen_add', c.get('gen_add'))" $TR/${AJ}_$s/run_config.json 2>&1 | tail -n 1)" >> $OUT
      echo "[s4 $AJ $s] $(py $C/eyes_stage4_boot.py ${AJ}_$s d256evcf3_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-700)" >> $OUT
    done
    py $C/eyes_stage4_boot.py $AJ $BASE --reps 2000 > $L/s4boot_genadd.log 2>&1
    grep -E "^\[s4boot" $L/s4boot_genadd.log >> $OUT || echo "[s4 genadd] boot FAILED: $(grep -E 'Error' $L/s4boot_genadd.log | tail -n 1 | cut -c1-250)" >> $OUT
    echo "[s4 genadd] finished $(date -u +%FT%H:%MZ)" >> $OUT; exit 0
  fi
  sleep 600
done
echo "[s4 genadd] gave up after 30 h $(date -u +%FT%H:%MZ)" >> $OUT
