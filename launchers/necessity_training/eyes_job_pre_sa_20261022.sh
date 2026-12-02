#!/bin/bash
# eyes_job.sh M SEED GPU: train the deployed recipe (esd_sp: fresh LoRA, 1 epoch) wearing the glasses that M names, then decode the
# motivating cells (own metadata / another patient's metadata / no metadata / own metadata + blank image / own metadata + another
# patient's image) and score them (validation only). M=sp14 decodes the existing 256-px control adapter without training.
set -u
M=$1; SEED=$2; G=$3; XA=""
# EYES_CONDS / EYES_TAG (10-21): decode extra record conditions (val_<cond>.jsonl) for an already trained adapter; never trains.
CONDS=${EYES_CONDS:-none nometa metaonly imgswap swap}; TAG=${EYES_TAG:-}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; D=$V/reveal_esd/out/motiv
S=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python; F=$L/job_eyes_${M}_$SEED$TAG.flag
case $M in
  sp14)    EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS=";;
  e256fix) EV="EYES_MAX=256 EYES_FIXAR=1 EYES_VIEWS=";;
  e720)    EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=";;
  e720f)   EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea";;
  e720fa)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic";;
  e720fw)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,window";;
  e720facf) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0";;
  sp14cf)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0";;
  d256)    EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720)    EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS= EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720fa)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720facf) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed"; XA="--lr 5e-5";;
  d256cf)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed"; XA="--lr 5e-5";;
  d256ev)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_rel720.jsonl"; XA="--lr 5e-5";;
  d256evcf) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_rel720.jsonl"; XA="--lr 5e-5";;
  d256evcf2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl"; XA="--lr 5e-5";;
  d256evcf2r) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl EYES_CFNEG=random"; XA="--lr 5e-5";;
  d256evcf3) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3r) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=random"; XA="--lr 5e-5";;
  d256evcf3nb) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_EVID_NOBI=1"; XA="--lr 5e-5";;
  d256evcf3w2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,2.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3m2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.2,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3w05) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,0.5 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3m005) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.05,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256ev3) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256ev2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl"; XA="--lr 5e-5";;
  d720facfg) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_ENC=$V/reveal_esd/out/eyes/glasses_${GLASSES:-g_full_tgc}/glasses_encoder.pt"; XA="--lr 5e-5";;
  *) echo "FAILED eyes: unknown glasses $M" > $F; exit 2;;
esac
MD=$TR/${M}_$SEED; O=$MD/eval; mkdir -p $O
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $EV "$@"; }
cd $V/mm_uncbirads
if [ ! -s $MD/lora_adapter/adapter_config.json ]; then
  [ -n "$TAG" ] && { echo "FAILED eyes $M $SEED$TAG: no trained adapter" > $F; exit 3; }
  echo "train eyes $M $SEED gpu$G since $(date -u +%H:%MZ)" > $F
  envr $PY $C/esd_eyes.py train --seed $SEED --out_dir $MD $XA > $L/train_eyes_${M}_$SEED.log 2>&1 || { echo "FAILED train eyes $M $SEED" > $F; exit 1; }
fi
for c in $CONDS; do
  [ -s $D/val_$c.jsonl ] || { echo "$(date -u +%FT%TZ) $M $SEED: missing val_$c" >> $L/eyes_cond_missing.log; continue; }
  n=$(cat $O/gen_$c.shard*.jsonl 2>/dev/null | wc -l)
  [ -s $O/gen_$c.jsonl ] && [ "$(wc -l < $O/gen_$c.jsonl)" -ge 447 ] && continue
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); NW=1; [ "${FREE:-0}" -gt 72000 ] && NW=2
  echo "gen $c eyes $M $SEED gpu$G x$NW since $(date -u +%H:%MZ) (had $n)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $C/esd_eyes.py gen --model_dir $MD --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl > $O/gen_$c.jsonl
done
EYES_EXTRA="$([ -n "$TAG" ] && echo $CONDS)" envr $PY $C/eyes_score.py $O $M $SEED > $S/eyes_${M}_$SEED$TAG.txt 2>&1
echo "done eyes $M $SEED$TAG $(date -u +%H:%MZ)" > $F
