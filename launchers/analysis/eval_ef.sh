#!/bin/bash
# Evaluate evidence-first adapter M on GPU $2 with N workers (validation only).
#   gen  phase 1: findings with no metadata in context; phase 2: conclusion with an empty clinical turn.
#   tf   findings top-K plus BI-RADS distributions under the empty, own and swapped clinical turns.
set -u
M=${1:?model}; G=${2:?gpu}; N=${3:-2}; V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; O=$TR/eval/$M; SEED=${M#*_}
PY=$V/envs/reveal/bin/python; C=$V/reveal_esd/code/esd_ef.py; REC=$V/lexfix/r3/no6/$SEED/decode_val/full_test_predictions.jsonl
SW=$V/reveal_esd/out/motiv/val_swap.jsonl; LOG=$V/reveal_esd/logs/eval_one.log; mkdir -p $O; cd $V/mm_uncbirads
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
for k in $(seq 0 $((N-1))); do envr $PY $C gen --model_dir $TR/$M --records $REC --out $O/gen_val_nometa.shard{shard}.jsonl --shard $k --nshard $N > $O/A_$k.log 2>&1 & done; wait
cat $O/gen_val_nometa.shard*.jsonl > $O/gen_val_nometa.jsonl
for k in $(seq 0 $((N-1))); do envr $PY $C tf --model_dir $TR/$M --records $O/gen_val_nometa.jsonl --swap_records $SW --out_dir $O/tf_val_nometa --shard $k --nshard $N > $O/B_$k.log 2>&1 & done; wait
n=$(ls $O/tf_val_nometa 2>/dev/null | wc -l); echo "$(date -u +%FT%TZ) $M (EF) done: gen $(wc -l < $O/gen_val_nometa.jsonl) tf $n" >> $LOG
[ "$n" -ge 440 ] && touch $O/EVAL_DONE
