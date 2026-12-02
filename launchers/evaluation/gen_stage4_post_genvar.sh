#!/bin/bash
# gen_stage4_post_genvar.sh (11-03, CPU only): analyses of the 11-03 batch, each once, appended to reveal_status/eyes_s4_genvar.txt:
#   d256evcf3bal and d256evcf3dir (size-matched hinge balanced across 4a; 10-27 s42 plus the 11-03 s1337/s2024) against d256evcf3 and
#   d256evcf3w2, once all four new runs are scored;
#   d256evcf3gab_smcfull_proj and d256evcf3gat_smcfull_proj (patch_genvar.py) against d256evcf3, d256evcf3w2 and
#   d256evcf3ga_smcfull_proj, once the variant's three runs are scored.
# Each: run_config summary, cfgdiff against the matching control run, eyes_stage4_boot.py (3 seeds, 2000 reps), eyes_s4_diag.py
# parts i,ii, eyes_seedperm.py. Reports FAILED flags once. Polls every 10 min; gives up after 72 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_genvar.txt; S3=s42,s1337,s2024
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
done1(){ grep -q "^done eyes $1 $2 " $L/job_eyes_${1}_$2.flag 2>/dev/null; }
analyse(){   # analyse NAME A CONTROLS CFGCONTROL
  local n=$1 A=$2 B=$3 K=$4
  for s in s42 s1337 s2024; do
    echo "[genvar $n $A $s] $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('seed', c.get('seed'), 'cf_bal', c.get('cf_bal'), 'gen_add', c.get('gen_add'), 'gen_bal', c.get('gen_bal'), 'gen_tok', c.get('gen_tok'))" $TR/${A}_$s/run_config.json 2>&1 | tail -n 1 | cut -c1-400)" >> $OUT
    echo "[genvar $n cfgdiff $s] $(py $C/eyes_stage4_boot.py ${A}_$s ${K}_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-600)" >> $OUT
  done
  py $C/eyes_stage4_boot.py $A $B --seeds $S3 --reps 2000 > $L/s4boot_genvar_$n.log 2>&1
  if grep -q '^\[s4boot' $L/s4boot_genvar_$n.log; then grep '^\[s4boot' $L/s4boot_genvar_$n.log | sed "s/^\[s4boot/[s4boot $n/" >> $OUT
  else echo "[genvar] boot $n FAILED: $(grep -E 'Error' $L/s4boot_genvar_$n.log | tail -n 1 | cut -c1-250)" >> $OUT; fi
  py $C/eyes_s4_diag.py $A $B --seeds $S3 --parts i,ii >> $OUT 2>&1 || echo "[genvar] diag $n FAILED" >> $OUT
  py $C/eyes_seedperm.py $A $B --seeds $S3 >> $OUT 2>&1 || echo "[genvar] seedperm $n FAILED" >> $OUT
  echo "[genvar] $n finished $(date -u +%FT%H:%MZ)" >> $OUT
}
cd $V/mm_uncbirads
echo "[genvar] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "; dn=" "
for i in $(seq 1 432); do
  for m in d256evcf3bal d256evcf3dir d256evcf3gab_smcfull_proj d256evcf3gat_smcfull_proj; do
    for s in s42 s1337 s2024; do
      f=$L/job_eyes_${m}_$s.flag
      if [ -f $f ] && grep -q "^FAILED" $f; then
        case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[genvar] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
      fi
    done
  done
  case "$dn" in *" bal "*) ;; *) if done1 d256evcf3bal s1337 && done1 d256evcf3bal s2024 && done1 d256evcf3dir s1337 && done1 d256evcf3dir s2024; then
    analyse bal d256evcf3bal d256evcf3,d256evcf3w2,d256evcf3dir d256evcf3; analyse dir d256evcf3dir d256evcf3,d256evcf3w2 d256evcf3; dn="$dn bal "; fi;; esac
  for v in gab gat; do
    A=d256evcf3${v}_smcfull_proj
    case "$dn" in *" $v "*) ;; *) if done1 $A s42 && done1 $A s1337 && done1 $A s2024; then
      analyse $v $A d256evcf3,d256evcf3w2,d256evcf3ga_smcfull_proj d256evcf3ga_smcfull_proj; dn="$dn $v "; fi;; esac
  done
  case "$dn" in *" bal "*) case "$dn" in *" gab "*) case "$dn" in *" gat "*) echo "[genvar] watcher done $(date -u +%FT%H:%MZ)" >> $OUT; exit 0;; esac;; esac;; esac
  sleep 600
done
echo "[genvar] watcher gave up after 72 h $(date -u +%FT%H:%MZ)" >> $OUT
