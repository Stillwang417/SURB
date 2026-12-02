#!/bin/bash
# tfree_job.sh M SEED G (2026-11-14; second build 2026-11-15, pre-registration section 5: two more generators, d256ev3 and
# d256sa; nothing else changed): the continuous readout of pre-registration part 2b for one trained adapter
# reveal_esd_train/M_SEED (tfree_val.py: forward only, no decoding, validation only; about 10 min), into
# reveal_esd/out/tfree/tfree_M_SEED_<id6>.jsonl. Called through the shim setup/tfree_<id>_job.sh M SEED G, which the scheduler
# counts as one job on card G. The EYES strings are those of setup/eyes_job.sh for the same M (checked by the dispatch).
# Output, flag and log names end in the first six characters of the build id, so another build never continues these files.
# Pre-run check only: TF_LIMIT=N and TF_TAG=_x write N cases per cell into tfree_M_SEED_x_<id6>.jsonl under their own flag.
set -u
M=$1; SEED=$2; G=$3; TAG=${TF_TAG:-}; LIM=${TF_LIMIT:-0}; CELLS=${TF_CELLS:-none,swap}
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ID=$(basename "$K"); ID=${ID#g_}; SUF=_${ID:0:6}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/tfree
PY=$V/envs/reveal/bin/python; F=$L/job_tfree_${M}_$SEED$TAG$SUF.flag
case $M in
  d256evcf3)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl";;
  d256evcf3r) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=random";;
  d256ev3sa)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_SWAPAUG=0.5";;
  d256ev3)    EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl";;
  d256sa)     EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_SWAPAUG=0.5";;
  *) echo "FAILED tfree: unknown model $M" > $F; exit 2;;
esac
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $EV "$@"; }
MD=$TR/${M}_$SEED; OF=$O/tfree_${M}_$SEED$TAG$SUF.jsonl; mkdir -p $O
cd $V/mm_uncbirads || { echo "FAILED tfree $M $SEED$TAG: cannot enter mm_uncbirads" > $F; exit 3; }
[ -s $MD/lora_adapter/adapter_config.json ] || { echo "FAILED tfree $M $SEED$TAG: no trained adapter" > $F; exit 3; }
echo "tfree $M $SEED$TAG gpu$G since $(date -u +%H:%MZ)" > $F
envr $PY $K/tfree_val.py $MD $OF --cells $CELLS --limit $LIM > $L/tfree_${M}_$SEED$TAG$SUF.log 2>&1 || { echo "FAILED tfree $M $SEED$TAG" > $F; exit 1; }
echo "done tfree $M $SEED$TAG $(date -u +%H:%MZ) $(grep -c . $OF) lines" > $F
