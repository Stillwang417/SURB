#!/bin/bash
# Validation only. Deployed report adapters under extra metadata conditions (records val_<cond>.jsonl): decode on GPU $1 with
# 2 workers for seeds $2 and conditions $3, then motiv_table.py over every condition decoded so far. v2 (10-15): a condition whose
# decode is incomplete (fewer non-empty reports than records, e.g. a CUDA OOM on a shared card) is re-decoded from scratch, up to
# 3 tries, instead of leaving a truncated file that later runs would skip.
set -u
G=${1:?gpu}; SEEDS=${2:-s42}; CONDS=${3:-meas ownsize}; V=${SURB_ROOT:?}; D=$V/reveal_esd/out/motiv; PY=$V/envs/reveal/bin/python
CODE=$V/reveal_esd/code/esd_gpu.py; L=$V/reveal_esd/logs; S=${SURB_ROOT:?}/reveal_status; F=$L/job_mcond_${SEEDS// /_}.flag
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
nrep(){ local n=0; [ -s "$1" ] && n=$(grep -c '"generated_report": "[^"]' "$1"); echo "${n:-0}"; }
cd $V/mm_uncbirads
for s in $SEEDS; do
  AD=$V/lexfix/interp/${s}_a0.5/lora_adapter
  for c in $CONDS; do
    want=$(grep -c . $D/val_$c.jsonl)
    for try in 1 2 3; do
      [ "$(nrep $D/gen_${c}_$s.jsonl)" -ge "$want" ] && break
      rm -f $D/gen_${c}_$s.jsonl $D/gen_${c}_$s.shard*.jsonl
      echo "decode $c $s gpu$G try $try since $(date -u +%H:%MZ)" > $F
      printf '[ {"kind": "gen", "records": "%s/val_%s.jsonl", "transform": "none", "out": "%s/gen_%s_%s.shard{shard}.jsonl"} ]\n' "$D" "$c" "$D" "$c" "$s" > $D/tasks_${c}_$s.json
      for k in 0 1; do envr $PY $CODE multi --tasks $D/tasks_${c}_$s.json --adapter $AD --shard $k --nshard 2 > $D/log_${c}_${s}_$k.log 2>&1 & done; wait
      cat $D/gen_${c}_$s.shard*.jsonl > $D/gen_${c}_$s.jsonl 2>/dev/null
      [ "$(nrep $D/gen_${c}_$s.jsonl)" -ge "$want" ] || { echo "$(date -u +%FT%TZ) incomplete $c $s try $try: $(nrep $D/gen_${c}_$s.jsonl)/$want $(grep -hE 'Error' $D/log_${c}_${s}_*.log | tail -1 | cut -c1-100)" >> $L/motiv_retry.log; sleep 120; }
    done
  done
done
echo "analysis $(date -u +%H:%MZ)" > $F
env -u HF_TOKEN PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= $PY $V/setup/motiv_table.py > $D/motiv_conds.txt 2>&1
grep -vE "Warning|warn" $D/motiv_conds.txt | tail -40 > $S/motiv_conds.txt
echo "done mcond $SEEDS $(date -u +%H:%MZ)" > $F
