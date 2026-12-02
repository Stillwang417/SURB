#!/bin/bash
# Cross-family replication of the context shortcut on Qwen3.8-27B (QLoRA, deployed recipe; validation only) on GPU $3:
# waits for the qwen38 env and the weights, writes plain inputs (xf_prep.py, reveal env), smoke (4 steps, 2 records), training,
# greedy decoding of own / swapped / no metadata with 2 workers, fill + table (reveal env). A finished adapter skips to decoding.
# Usage: xf2_job.sh NAME SEED GPU
set -u
NAME=$1; SEED=$2; G=$3; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; M=${NAME}_$SEED; O=$TR/$M/eval
C=$V/reveal_esd/code; S=${SURB_ROOT:?}/reveal_status; F=$L/job_$M.flag; SM=$V/tmp/xf2smoke_$M
PY=$V/envs/reveal/bin/python; PQ=$V/envs/qwen38/bin/python; QD=$V/mm_uncbirads/checkpoints/backbones/Qwen__Qwen3.8-27B
envq(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN -u PYTHONPATH CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 "$@"; }
envr(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 "$@"; }
cd $V/mm_uncbirads; echo "wait env+weights $M $(date -u +%H:%MZ)" > $F
for i in $(seq 1 72); do [ -f $V/envs/qwen38/ENV_OK ] && [ -f $QD/DL_DONE ] && break; sleep 300; done
[ -f $V/envs/qwen38/ENV_OK ] && [ -f $QD/DL_DONE ] || { echo "FAILED $M: env or weights missing after 6 h" > $F; exit 1; }
mkdir -p $O; envr $PY $C/xf_prep.py prep $O > $L/xf2_prep_$M.log 2>&1 || { echo "FAILED prep $M" > $F; exit 1; }
if [ ! -s $TR/$M/lora_adapter/adapter_model.safetensors ]; then
  echo "smoke $M gpu$G $(date -u +%H:%MZ)" > $F; rm -rf $SM; mkdir -p $SM; head -2 $O/xf_val_none.jsonl > $SM/two.jsonl
  envq $PQ $C/esd_xf2.py train --train $O/xf_train.jsonl --seed $SEED --max_steps 4 --out_dir $SM > $L/xf2smoke_${M}_train.log 2>&1
  envq $PQ $C/esd_xf2.py gen --model_dir $SM --records $SM/two.jsonl --out $SM/gen.jsonl > $L/xf2smoke_${M}_gen.log 2>&1
  { grep -hE '^\{|^DONE|trainable|Error' $L/xf2smoke_${M}_train.log | tail -4 | cut -c1-200; tail -1 $L/xf2smoke_${M}_gen.log
    $PY -c "import json; [print('R:', r['raw'][:100]) for r in map(json.loads, open('$SM/gen.jsonl', encoding='utf-8'))]" 2>&1 | tail -2; } > $S/xf2smoke_$M.txt
  ok=1; grep -q '^DONE seen 4' $L/xf2smoke_${M}_train.log || ok=0; grep -q '^DONE 2' $L/xf2smoke_${M}_gen.log || ok=0
  [ $ok -eq 1 ] || { echo "FAILED smoke $M $(grep -hE 'Error' $L/xf2smoke_${M}_*.log | tail -1 | cut -c1-120)" > $F; exit 1; }
  echo "train $M gpu$G since $(date -u +%H:%MZ)" > $F
  envq $PQ $C/esd_xf2.py train --train $O/xf_train.jsonl --seed $SEED --out_dir $TR/$M > $L/train2_$M.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) $M rc=$rc gpu=$G xf2" >> $L/run_train.log
  [ $rc -eq 0 ] || { echo "FAILED train $M rc=$rc $(grep -E 'Error' $L/train2_$M.log | tail -1 | cut -c1-100)" > $F; exit 1; }
fi
echo "gen $M gpu$G since $(date -u +%H:%MZ)" > $F
for c in none swap nometa; do
  [ -s $O/raw_$c.jsonl ] && continue
  for k in 0 1; do envq $PQ $C/esd_xf2.py gen --model_dir $TR/$M --records $O/xf_val_$c.jsonl --out $O/raw_$c.shard{shard}.jsonl --shard $k --nshard 2 > $O/G_${c}_$k.log 2>&1 & done; wait
  cat $O/raw_$c.shard*.jsonl > $O/raw_$c.jsonl
done
echo "analysis $M" > $F
envr $PY $C/xf_prep.py fill $O > $L/xf2_fill_$M.log 2>&1
envr $PY $C/esd_xf.py table --model_dir $TR/$M --seed $SEED > $L/xf_table_$M.log 2>&1
grep -vE "Warning|warn" $L/xf_table_$M.log | tail -5 | cut -c1-230 > $S/xf_$M.txt
echo "done $M $(date -u +%H:%MZ)" > $F
