#!/bin/bash
# Held-out decodes of an evidence generator: adapter reveal_esd_train/<M>_<seed> ($1 $2) on GPU $3, conditions
# $4 of reveal_esd/heldout/$5 (test|breast), with the glasses settings of eyes_job.sh (the check against run_config.json still applies)
# and the held-out evidence lines added through esd_eyes_ho.py. Writes reveal_esd_train/<M>_<seed>/eval_<split>/gen_<cond>.jsonl.
set -u
M=${1:?model}; SEED=${2:?seed}; G=${3:?gpu}; CONDS=${4:?conds}; SPLIT=${5:-test}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; H=$V/reveal_esd/heldout; D=$H/$SPLIT
PY=$V/envs/reveal/bin/python; F=$L/job_ho_eyes_${M}_${SEED}_$SPLIT.flag
case $M in
  d256evcf3) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl";;
  d256ev3sa) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_SWAPAUG=0.5";;
  *) echo "FAILED ho eyes: unknown $M" > $F; exit 2;;
esac
MD=$TR/${M}_$SEED; O=$MD/eval_$SPLIT; mkdir -p $O
[ -s $MD/lora_adapter/adapter_config.json ] || { echo "FAILED ho eyes $M $SEED: no adapter" > $F; exit 3; }
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 HO_EVID_EXTRA=$H/evid_heldout_$SPLIT.jsonl $EV "$@"; }
cd $V/mm_uncbirads
for c in $CONDS; do
  want=$(grep -c . $D/val_$c.jsonl)
  [ -s $O/gen_$c.jsonl ] && [ "$(grep -c . $O/gen_$c.jsonl)" -ge $want ] && continue
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); NW=1; [ "${FREE:-0}" -gt 72000 ] && NW=2
  echo "gen $c ho eyes $M $SEED $SPLIT gpu$G x$NW since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $H/esd_eyes_ho.py gen --model_dir $MD --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl | $PY -c "import sys, json; d = {}
for l in sys.stdin:
    if l.strip(): d[str(json.loads(l)['sample_id'])] = l.rstrip('\n')
print('\n'.join(d.values()))" > $O/gen_$c.jsonl
  n=$(grep -c . $O/gen_$c.jsonl); [ $n -ge $want ] || { echo "FAILED ho eyes $M $SEED $SPLIT $c: $n/$want" > $F; exit 1; }
done
echo "done ho_eyes $M $SEED $SPLIT $(date -u +%H:%MZ)" > $F
