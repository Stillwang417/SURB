#!/bin/bash
# gen_stage4_post_rep.sh (11-02, CPU only): the analysis of the stage-4 repeats. Arms
# d256evcf3ga_smcfull_proj ("add, not replace"), d256evcf3 and d256evcf3w2 at the new randomness seeds s7/s99/s314, which start from
# the deployed adapters of s42/s1337/s2024. Once all nine are scored it appends to reveal_status/eyes_s4_rep.txt: per run the seed,
# init_seed and negatives from run_config; per new seed the cfgdiff of ga against d256evcf3; eyes_stage4_boot.py of ga against
# d256evcf3 and d256evcf3w2 over the six seeds (s42/s1337/s2024 of 11-01 plus the new three) and over the new three alone; then
# eyes_seedperm.py over the six seeds. Reports a FAILED flag once. Polls every 10 min; gives up after 72 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_rep.txt; AJ=d256evcf3ga_smcfull_proj
MS="d256evcf3ga_smcfull_proj d256evcf3 d256evcf3w2"; NS="s7 s99 s314"; S6=s42,s1337,s2024,s7,s99,s314
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
alldone(){ for m in $MS; do for s in $NS; do grep -q "^done eyes $m $s " $L/job_eyes_${m}_$s.flag 2>/dev/null || return 1; done; done; }
boot(){
  py $C/eyes_stage4_boot.py $AJ d256evcf3,d256evcf3w2 --seeds $2 --reps 2000 > $L/s4boot_rep_$1.log 2>&1
  if grep -q '^\[s4boot' $L/s4boot_rep_$1.log; then grep '^\[s4boot' $L/s4boot_rep_$1.log | sed "s/^\[s4boot/[s4boot $1/" >> $OUT
  else echo "[s4 rep] boot $1 FAILED: $(grep -E 'Error' $L/s4boot_rep_$1.log | tail -n 1 | cut -c1-250)" >> $OUT; fi
}
cd $V/mm_uncbirads
echo "[s4 rep] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "
for i in $(seq 1 432); do
  for m in $MS; do
    for s in $NS; do
      f=$L/job_eyes_${m}_$s.flag
      if [ -f $f ] && grep -q "^FAILED" $f; then
        case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[s4 rep] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
      fi
    done
  done
  if alldone; then
    for s in $NS; do
      for m in $MS; do
        echo "[s4 rep $m $s] $(py -c "import json,sys; c=json.load(open(sys.argv[1])); print('seed', c.get('seed'), 'init_seed', c.get('init_seed'), 'rows', c.get('n_rows'), 'with a negative', c.get('n_with_negative'), 'with a generated pair', c.get('n_gen_rows'), 'gen_add', c.get('gen_add'))" $TR/${m}_$s/run_config.json 2>&1 | tail -n 1)" >> $OUT
      done
      echo "[s4 rep $AJ $s] $(py $C/eyes_stage4_boot.py ${AJ}_$s d256evcf3_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-700)" >> $OUT
    done
    boot six $S6
    boot new3 s7,s99,s314
    py $C/eyes_seedperm.py $AJ d256evcf3,d256evcf3w2 --seeds $S6 >> $OUT 2>&1 || echo "[s4 rep] seedperm FAILED" >> $OUT
    echo "[s4 rep] finished $(date -u +%FT%H:%MZ)" >> $OUT
    exit 0
  fi
  sleep 600
done
echo "[s4 rep] gave up after 72 h $(date -u +%FT%H:%MZ)" >> $OUT
