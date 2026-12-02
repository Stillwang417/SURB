#!/bin/bash
# eyes_probe_job.sh GPU: frozen-encoder probe ladder for the ultrasound glasses (validation only, aggregates to reveal_status)
set -u
G=$1; V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; S=${SURB_ROOT:?}/reveal_status
PY=$V/envs/reveal/bin/python; F=$L/job_eyes_probe.flag
echo "probe gpu$G since $(date -u +%H:%MZ)" > $F
cd $V/mm_uncbirads
env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $PY $C/eyes_probe.py > $L/eyes_probe.log 2>&1 \
  || { echo "FAILED probe" > $F; grep -E "Error|error" $L/eyes_probe.log | tail -3 > $S/eyes_probe.txt; exit 1; }
grep -E "^\[(probe|encoder)\]" $L/eyes_probe.log > $S/eyes_probe.txt
echo "done probe $(date -u +%H:%MZ)" > $F
