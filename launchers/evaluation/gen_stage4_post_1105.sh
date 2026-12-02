#!/bin/bash
# gen_stage4_post_1105.sh (11-05, CPU only): analyses appended to reveal_status/eyes_s4_1105.txt, each once:
#   bal5 / dir5: d256evcf3bal and d256evcf3dir at five repeats (s42, s1337, s2024, s7, s99) against d256evcf3 and d256evcf3w2 (bal also
#     against d256evcf3dir), once s7 and s99 of both are scored;
#   bal6 / dir6: the same at six repeats (plus s314), once s314 of both is scored;
#   balgab: d256evcf3balgab_smcfull_proj (s42, s1337, s2024) against d256evcf3, d256evcf3w2, d256evcf3bal and d256evcf3gab_smcfull_proj,
#     once its three runs are scored.
# Each: run_config summary and cfgdiff of the new runs, eyes_stage4_boot.py (2000 reps), eyes_s4_diag.py parts i,ii, eyes_seedperm.py.
# Reports FAILED flags once. Polls every 10 min; gives up after 72 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_1105.txt
S3=s42,s1337,s2024; S5=s42,s1337,s2024,s7,s99; S6=s42,s1337,s2024,s7,s99,s314; BG=d256evcf3balgab_smcfull_proj
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
done1(){ grep -q "^done eyes $1 $2 " $L/job_eyes_${1}_$2.flag 2>/dev/null; }
cfg(){   # cfg NAME A CONTROL SEED...
  local n=$1 A=$2 K=$3 s; shift 3
  for s in "$@"; do
    echo "[1105 $n $A $s] $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('seed', c.get('seed'), 'init_seed', c.get('init_seed'), 'cf_bal', c.get('cf_bal'), 'gen_add', c.get('gen_add'), 'gen_bal', c.get('gen_bal'), 'gen_tok', c.get('gen_tok'))" $TR/${A}_$s/run_config.json 2>&1 | tail -n 1 | cut -c1-400)" >> $OUT
    echo "[1105 $n cfgdiff $s] $(py $C/eyes_stage4_boot.py ${A}_$s ${K}_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-600)" >> $OUT
  done
}
analyse(){   # analyse NAME A CONTROLS SEEDS
  local n=$1 A=$2 B=$3 SS=$4
  py $C/eyes_stage4_boot.py $A $B --seeds $SS --reps 2000 > $L/s4boot_1105_$n.log 2>&1
  if grep -q '^\[s4boot' $L/s4boot_1105_$n.log; then grep '^\[s4boot' $L/s4boot_1105_$n.log | sed "s/^\[s4boot/[s4boot $n/" >> $OUT
  else echo "[1105] boot $n FAILED: $(grep -E 'Error' $L/s4boot_1105_$n.log | tail -n 1 | cut -c1-250)" >> $OUT; fi
  py $C/eyes_s4_diag.py $A $B --seeds $SS --parts i,ii >> $OUT 2>&1 || echo "[1105] diag $n FAILED" >> $OUT
  py $C/eyes_seedperm.py $A $B --seeds $SS >> $OUT 2>&1 || echo "[1105] seedperm $n FAILED" >> $OUT
  echo "[1105] $n finished $(date -u +%FT%H:%MZ)" >> $OUT
}
cd $V/mm_uncbirads
echo "[1105] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "; dn=" "
for i in $(seq 1 432); do
  for f in $L/job_eyes_d256evcf3bal_s7.flag $L/job_eyes_d256evcf3bal_s99.flag $L/job_eyes_d256evcf3bal_s314.flag \
           $L/job_eyes_d256evcf3dir_s7.flag $L/job_eyes_d256evcf3dir_s99.flag $L/job_eyes_d256evcf3dir_s314.flag \
           $L/job_eyes_${BG}_s42.flag $L/job_eyes_${BG}_s1337.flag $L/job_eyes_${BG}_s2024.flag; do
    if [ -f $f ] && grep -q "^FAILED" $f; then
      case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[1105] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
    fi
  done
  case "$dn" in *" b5 "*) ;; *) if done1 d256evcf3bal s7 && done1 d256evcf3bal s99 && done1 d256evcf3dir s7 && done1 d256evcf3dir s99; then
    cfg bal5 d256evcf3bal d256evcf3 s7 s99; cfg dir5 d256evcf3dir d256evcf3 s7 s99
    analyse bal5 d256evcf3bal d256evcf3,d256evcf3w2,d256evcf3dir $S5; analyse dir5 d256evcf3dir d256evcf3,d256evcf3w2 $S5; dn="$dn b5 "; fi;; esac
  case "$dn" in *" bg "*) ;; *) if done1 $BG s42 && done1 $BG s1337 && done1 $BG s2024; then
    cfg balgab $BG d256evcf3gab_smcfull_proj s42 s1337 s2024
    analyse balgab $BG d256evcf3,d256evcf3w2,d256evcf3bal,d256evcf3gab_smcfull_proj $S3; dn="$dn bg "; fi;; esac
  case "$dn" in *" b6 "*) ;; *) if done1 d256evcf3bal s7 && done1 d256evcf3bal s99 && done1 d256evcf3dir s7 && done1 d256evcf3dir s99 \
      && done1 d256evcf3bal s314 && done1 d256evcf3dir s314; then
    cfg bal6 d256evcf3bal d256evcf3 s314; cfg dir6 d256evcf3dir d256evcf3 s314
    analyse bal6 d256evcf3bal d256evcf3,d256evcf3w2,d256evcf3dir $S6; analyse dir6 d256evcf3dir d256evcf3,d256evcf3w2 $S6; dn="$dn b6 "; fi;; esac
  case "$dn" in *" b5 "*) case "$dn" in *" b6 "*) case "$dn" in *" bg "*) echo "[1105] watcher done $(date -u +%FT%H:%MZ)" >> $OUT; exit 0;; esac;; esac;; esac
  sleep 600
done
echo "[1105] watcher gave up after 72 h $(date -u +%FT%H:%MZ)" >> $OUT
