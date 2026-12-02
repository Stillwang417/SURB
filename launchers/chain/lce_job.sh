#!/bin/bash
# lce_job.sh M SEED GPU: licensed chain with image evidence (esd_lce.py), validation only. Train (unless the adapter exists) ->
# gen on the own-record frames and on the blank-image frames -> tf under the record conditions (plus reference findings for s42)
# -> lce_score.py (reference findings only for the findings layout). LCE_SMOKE=1: 4 training samples, 3 records, separate model dir and status file.
set -u
M=$1; SEED=$2; G=$3
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; D=$V/reveal_esd/out/motiv
S=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python
case $M in
  lce)  XA="--p_err 0.2 --cf 0.5 0.1 1.0";;
  lces) XA="--p_err 0.2 --cf 0.5 0.1 1.0 --conc_ctx slots";;   # the conclusion reads the slots only, not the findings
  lceo) XA="--p_err 0.2 --cf 0.5 0.1 1.0 --ord_w 1.0";;
  *) echo "FAILED lce: unknown config $M" > $L/job_lce_${M}_$SEED.flag; exit 2;;
esac
SM=${LCE_SMOKE:-0}; TAG=""; LIM=""; XS=""; NREC=447
if [ "$SM" = 1 ]; then TAG=_smoke; LIM="--limit 3"; XS="--max_steps 4"; NREC=3; fi
MD=$TR/${M}${TAG}_$SEED; O=$MD/eval; F=$L/job_lce_${M}_$SEED$TAG.flag; mkdir -p $O
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 "$@"; }
nw(){ local FREE; FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); [ "${FREE:-0}" -gt 72000 ] && [ "$SM" != 1 ] && echo 2 || echo 1; }
cd $V/mm_uncbirads
if [ ! -s $MD/lora_adapter/adapter_config.json ]; then
  echo "train lce $M $SEED$TAG gpu$G since $(date -u +%H:%MZ)" > $F
  envr $PY $C/esd_lce.py train --seed $SEED --out_dir $MD $XA $XS > $L/train_lce_${M}_$SEED$TAG.log 2>&1 || { echo "FAILED train lce $M $SEED$TAG" > $F; exit 1; }
fi
for c in none metaonly; do
  [ -s $O/gen_$c.jsonl ] && [ "$(wc -l < $O/gen_$c.jsonl)" -ge $NREC ] && continue
  NW=$(nw); echo "gen $c lce $M $SEED$TAG gpu$G x$NW since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $C/esd_lce.py gen --model_dir $MD --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW $LIM > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl > $O/gen_$c.jsonl
done
CONDS=""; for c in swap f_size sc050 sc080 sc125 sc200 agep20 agem20; do CONDS="$CONDS,$c=$D/val_$c.jsonl"; done; CONDS=${CONDS#,}
tfrun(){   # $1 out subdir, $2 records, then extra args
  local sub=$1 rec=$2; shift 2; NW=$(nw); echo "tf $sub lce $M $SEED$TAG gpu$G x$NW since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $C/esd_lce.py tf --model_dir $MD --records $rec --out_dir $O/$sub --shard $k --nshard $NW $LIM "$@" > $O/${sub}_$k.log 2>&1 & done; wait
}
tfrun tf_none $O/gen_none.jsonl --conds "$CONDS"
tfrun tf_metaonly $O/gen_metaonly.jsonl --image_cond blank
[ "$SEED" = s42 ] && [ "$M" != lces ] && tfrun tf_ref $O/gen_none.jsonl --find_src ref --conds "swap=$D/val_swap.jsonl"
grep -h "DONE" $O/tf_none_*.log $O/gen_none_*.log 2>/dev/null | tail -3 > $O/done_lines.txt
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $PY $C/lce_score.py ${M}${TAG} $SEED > $O/score.txt 2>&1
{ cat $O/score.txt; echo "--- logs"; cat $O/done_lines.txt; tail -2 $L/train_lce_${M}_$SEED$TAG.log; } | grep -vE "Warning|warn" > $S/lce_${M}_$SEED$TAG.txt
echo "done lce $M $SEED$TAG $(date -u +%H:%MZ)" > $F
