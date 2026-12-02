#!/bin/bash
# Same-recipe fine-tuned baseline on GPU G: QLoRA of BASE with the esd_xf2 recipe (smoke, then
# one epoch; an existing adapter skips both), batched greedy decoding of the own record, no record, another patient's record
# and the blank frame on the given splits, then fill. Resumable. Usage: xf3_job.sh TAG SEED GPU BASE_DIR "val test breast"
set -u
TAG=$1; SEED=$2; G=$3; BASE=$4; SPLITS=${5:-"val test breast"}
V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; M=${TAG}_$SEED; C=$V/reveal_esd/code
X=$V/reveal_esd/out/xf3; S=${SURB_ROOT:?}/reveal_status; F=$L/job_xf3_$M.flag; SM=$V/tmp/xf3smoke_$M
PY=$V/envs/reveal/bin/python; PQ=$V/envs/qwen38/bin/python
envq(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN -u PYTHONPATH XF_BASE=$BASE CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 "$@"; }
envr(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 "$@"; }
st(){ echo "[xf3] $(date -u +%FT%TZ) $M $*" >> $S/xf3_status.txt; }
cd $V/mm_uncbirads
if [ ! -s $X/xf_breast_metaonly.jsonl ]; then
  echo "prep $(date -u +%H:%MZ)" > $F; envr $PY $C/xf_prep3.py prep $X > $L/xf3_prep.log 2>&1 || { echo "FAILED prep" > $F; st FAILED prep; exit 1; }
fi
mkdir -p $TR/$M
if [ ! -s $TR/$M/lora_adapter/adapter_model.safetensors ]; then
  echo "smoke $M gpu$G $(date -u +%H:%MZ)" > $F; rm -rf $SM; mkdir -p $SM; head -2 $X/xf_val_none.jsonl > $SM/two.jsonl
  envq $PQ $C/esd_xf3.py train --train $X/xf_train.jsonl --seed $SEED --max_steps 4 --out_dir $SM > $L/xf3smoke_${M}_train.log 2>&1
  envq $PQ $C/esd_xf3.py gen --model_dir $SM --records $SM/two.jsonl --out $SM/gen.jsonl --bs 2 > $L/xf3smoke_${M}_gen.log 2>&1
  ok=1; grep -q '^DONE seen 4' $L/xf3smoke_${M}_train.log || ok=0; grep -q '^DONE 2' $L/xf3smoke_${M}_gen.log || ok=0
  [ $ok -eq 1 ] || { echo "FAILED smoke $M" > $F; st "FAILED smoke $(grep -hE 'Error' $L/xf3smoke_${M}_*.log | tail -1 | cut -c1-160)"; exit 1; }
  st "smoke ok ($(grep -E '^\{' $L/xf3smoke_${M}_train.log | tail -1 | cut -c1-90))"
  echo "train $M gpu$G since $(date -u +%H:%MZ)" > $F
  envq $PQ $C/esd_xf3.py train --train $X/xf_train.jsonl --seed $SEED --out_dir $TR/$M > $L/train3_$M.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) $M rc=$rc gpu=$G xf3 base=$BASE" >> $L/run_train.log
  [ $rc -eq 0 ] || { echo "FAILED train $M rc=$rc" > $F; st "FAILED train rc=$rc $(grep -E 'Error' $L/train3_$M.log | tail -1 | cut -c1-120)"; exit 1; }
  st "trained ($(grep -E '^DONE' $L/train3_$M.log | tail -1))"
fi
for sp in $SPLITS; do
  case $sp in val) E=eval;; test) E=eval_test;; breast) E=eval_breast;; *) continue;; esac; mkdir -p $TR/$M/$E
  for c in none nometa swap metaonly; do
    want=$(grep -c . $X/xf_${sp}_$c.jsonl); out=$TR/$M/$E/raw_${sp}_$c.jsonl; have=0
    [ -s $out ] && have=$(grep -c . $out)
    [ $sp = val ] && [ -s $TR/$M/$E/raw_$c.jsonl ] && have=$(grep -c . $TR/$M/$E/raw_$c.jsonl)
    [ "$have" -ge "$want" ] && continue
    echo "gen $M $sp $c gpu$G since $(date -u +%H:%MZ)" > $F
    envq $PQ $C/esd_xf3.py gen --model_dir $TR/$M --records $X/xf_${sp}_$c.jsonl --out $out --bs 8 > $L/xf3_${M}_${sp}_$c.log 2>&1
    n=$(grep -c . $out 2>/dev/null); [ "${n:-0}" -ge "$want" ] || { echo "FAILED gen $M $sp $c" > $F; st "FAILED gen $sp $c ${n:-0}/$want"; exit 1; }
    st "decoded $sp $c $n ($(tail -1 $L/xf3_${M}_${sp}_$c.log | cut -c1-40))"
  done
done
echo "fill $M $(date -u +%H:%MZ)" > $F
envr $PY $C/xf_prep3.py fill $TR/$M > $L/xf3_fill_$M.log 2>&1 && st "filled: $(grep -c filled $L/xf3_fill_$M.log) files" || st "FAILED fill"
echo "done xf3 $M $(date -u +%H:%MZ)" > $F
