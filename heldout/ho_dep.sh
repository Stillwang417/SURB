#!/bin/bash
# Held-out decodes of the deployed report adapter: conditions $3 of reveal_esd/heldout/$4 (test|breast) with
# the adapter of seed $2 on GPU $1, as motiv_run.sh decoded the validation conditions. Writes gen_<cond>_<seed>.jsonl next to the
# condition files; no scoring here.
set -u
G=${1:?gpu}; S=${2:?seed}; CONDS=${3:?conds}; SPLIT=${4:-test}; V=${SURB_ROOT:?}; D=$V/reveal_esd/heldout/$SPLIT
PY=$V/envs/reveal/bin/python; CODE=$V/reveal_esd/code/esd_gpu.py; L=$V/reveal_esd/logs; F=$L/job_ho_dep_${SPLIT}_$S.flag
AD=$V/lexfix/interp/${S}_a0.5/lora_adapter; cd $V/mm_uncbirads
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
for c in $CONDS; do
  want=$(wc -l < $D/val_$c.jsonl)
  [ -s $D/gen_${c}_$S.jsonl ] && [ "$(wc -l < $D/gen_${c}_$S.jsonl)" -ge $want ] && continue
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); N=1; [ "${FREE:-0}" -gt 72000 ] && N=2
  echo "gen $c dep $S $SPLIT gpu$G x$N since $(date -u +%H:%MZ)" > $F
  printf '[ {"kind": "gen", "records": "%s/val_%s.jsonl", "transform": "none", "out": "%s/gen_%s_%s.shard{shard}.jsonl"} ]\n' "$D" "$c" "$D" "$c" "$S" > $D/tasks_${c}_$S.json
  for k in $(seq 0 $((N-1))); do envr $PY $CODE multi --tasks $D/tasks_${c}_$S.json --adapter $AD --shard $k --nshard $N > $D/log_${c}_${S}_$k.log 2>&1 & done; wait
  cat $D/gen_${c}_$S.shard*.jsonl | $PY -c "import sys, json; d = {}
for l in sys.stdin:
    if l.strip(): d[str(json.loads(l)['sample_id'])] = l.rstrip('\n')
print('\n'.join(d.values()))" > $D/gen_${c}_$S.jsonl
  n=$(grep -c . $D/gen_${c}_$S.jsonl); [ $n -ge $want ] || { echo "FAILED dep $c $S $SPLIT: $n/$want" > $F; exit 1; }
done
echo "done ho_dep $S $SPLIT $(date -u +%H:%MZ)" > $F
