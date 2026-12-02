#!/bin/bash
# suval_job.sh M SEED G (11-07): the validation U_B (definition B) of the 447 validation cases under the trained adapter
# reveal_esd_train/M_SEED (su_val.py: forward only, no decoding, about 15 min), into reveal_esd/out/su/su_val_M_SEED.jsonl. The
# glasses are those of d256evcf3, which d256evcf3su and d256evcf3sushuf share (EYES_SU is not part of them). Pre-run check only:
# SU_LIMIT=N and SU_TAG=_x write N cases into su_val_M_SEED_x.jsonl under their own flag, so a check never stands in for a full file.
set -u
M=$1; SEED=$2; G=$3; TAG=${SU_TAG:-}; LIM=${SU_LIMIT:-0}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/su
PY=$V/envs/reveal/bin/python; F=$L/job_suval_${M}_$SEED$TAG.flag
case $M in
  d256evcf3|d256evcf3su|d256evcf3sushuf) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl";;
  *) echo "FAILED suval: unknown model $M" > $F; exit 2;;
esac
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $EV "$@"; }
MD=$TR/${M}_$SEED; OF=$O/su_val_${M}_$SEED$TAG.jsonl; mkdir -p $O; cd $V/mm_uncbirads
[ -s $MD/lora_adapter/adapter_config.json ] || { echo "FAILED suval $M $SEED$TAG: no trained adapter" > $F; exit 3; }
echo "suval $M $SEED$TAG gpu$G since $(date -u +%H:%MZ)" > $F
envr $PY $C/su_val.py $MD $OF --limit $LIM > $L/suval_${M}_$SEED$TAG.log 2>&1 || { echo "FAILED suval $M $SEED$TAG" > $F; exit 1; }
echo "done suval $M $SEED$TAG $(date -u +%H:%MZ) $(grep -c . $OF) cases" > $F
