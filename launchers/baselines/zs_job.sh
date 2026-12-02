#!/bin/bash
# Zero-shot decode of zs_<SPLIT>_<cond>.jsonl for MODEL on GPU G, one worker, batch 8; resumable.
# Outputs: reveal_esd_train/zs_<MODEL>_s0/{eval,eval_test,eval_breast}/gen_<cond>.jsonl (field generated_report, as the other
# generators). Usage: zs_job.sh MODEL SPLIT "COND ..." GPU
set -u
M=$1; SP=$2; CONDS=$3; G=$4; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; Z=$V/reveal_esd/out/zs; C=$V/reveal_esd/code
PQ=$V/envs/qwen38/bin/python; S=${SURB_ROOT:?}/reveal_status
case $SP in val) E=eval;; test) E=eval_test;; breast) E=eval_breast;; *) echo "bad split $SP"; exit 1;; esac
O=$V/reveal_esd_train/zs_${M}_s0/$E; F=$L/job_zs_${M}_$SP.flag; mkdir -p $O
envq(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN -u PYTHONPATH CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 "$@"; }
cd $V/mm_uncbirads
for c in $CONDS; do
  want=$(grep -c . $Z/zs_${SP}_$c.jsonl); have=0; [ -s $O/gen_$c.jsonl ] && have=$(grep -c . $O/gen_$c.jsonl)
  [ "$have" -ge "$want" ] && continue
  echo "zs $M $SP $c gpu$G since $(date -u +%H:%MZ)" > $F
  envq $PQ $C/zs_gen.py $M $Z/zs_${SP}_$c.jsonl $O/gen_$c.jsonl --bs 8 > $L/zs_${M}_${SP}_$c.log 2>&1
  rc=$?; n=$(grep -c . $O/gen_$c.jsonl 2>/dev/null)
  if [ $rc -ne 0 ] || [ "${n:-0}" -lt "$want" ]; then
    echo "FAILED zs $M $SP $c rc=$rc $n/$want" > $F
    echo "[zs] $(date -u +%FT%TZ) FAILED $M $SP $c rc=$rc $n/$want $(grep -E 'Error' $L/zs_${M}_${SP}_$c.log | tail -1 | cut -c1-150)" >> $S/zs_status.txt; exit 1
  fi
  echo "[zs] $(date -u +%FT%TZ) done $M $SP $c $n rows | $(grep -E '^DONE' $L/zs_${M}_${SP}_$c.log | tail -1)" >> $S/zs_status.txt
done
echo "done zs $M $SP $(date -u +%H:%MZ)" > $F
