#!/bin/bash
# Held-out glasses inference: the five g_cfb folds checked on validation, then on test and the BrEaST
# sealed half, on GPU $1. Outputs in reveal_esd/heldout/glasses; counts and differences only in reveal_status/ho_glasses.txt.
set -u
G=${1:?gpu}; V=${SURB_ROOT:?}; H=$V/reveal_esd/heldout; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
F=$L/job_ho_glasses.flag
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$V/reveal_esd/code OMP_NUM_THREADS=4 "$@"; }
cd $V/mm_uncbirads
echo "[ho_glasses] started $(date -u +%FT%TZ) gpu$G" > $ST/ho_glasses.txt
for s in val test breast; do
  echo "glasses $s gpu$G since $(date -u +%H:%MZ)" > $F
  X=""; [ $s = val ] && X="--check"
  envr $V/envs/reveal/bin/python $H/ho_glasses.py --split $s $X > $L/ho_glasses_$s.log 2>&1 || { echo "FAILED glasses $s" > $F; grep -E "Error" $L/ho_glasses_$s.log | tail -2 | cut -c1-300 >> $ST/ho_glasses.txt; exit 1; }
  grep -E "^\[(glasses|check|write)\]" $L/ho_glasses_$s.log >> $ST/ho_glasses.txt
done
echo "done ho_glasses $(date -u +%H:%MZ)" > $F; echo "[ho_glasses] finished $(date -u +%FT%TZ)" >> $ST/ho_glasses.txt
