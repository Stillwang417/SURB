#!/bin/bash
# eyes_glasses_job.sh TAG GPU [eyes_train.py flags]: lexicon-supervised ultrasound glasses, one configuration (validation only;
# the summary line goes to reveal_status/eyes_glasses.txt)
set -u
TAG=$1; G=$2; shift 2
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; S=${SURB_ROOT:?}/reveal_status
PY=$V/envs/reveal/bin/python; O=$V/reveal_esd/out/eyes/glasses_$TAG; F=$L/job_glasses_$TAG.flag; mkdir -p $O
echo "glasses $TAG gpu$G since $(date -u +%H:%MZ)" > $F
cd $V/mm_uncbirads
env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $PY $C/eyes_train.py --tag $TAG --out $O "$@" > $L/glasses_$TAG.log 2>&1 \
  || { echo "FAILED glasses $TAG" > $F; echo "[glasses $TAG] FAILED: $(grep -E 'Error|error' $L/glasses_$TAG.log | tail -1 | cut -c1-200)" >> $S/eyes_glasses.txt; exit 1; }
grep -E "^\[glasses" $L/glasses_$TAG.log | tail -1 >> $S/eyes_glasses.txt
echo "done glasses $TAG $(date -u +%H:%MZ)" > $F
