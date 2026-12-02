#!/bin/bash
# BrEaST scoring with the dataset's labels (written after unsealing, 2026-10-25; disclosed): ho_breast_lab.py builds breast_lab
# (BI-RADS) and breast_path (pathology) copies, then the frozen scorers run on both from mm_uncbirads. Outputs
# reveal_status/heldout_breast{lab,path}_*.txt and _fig_data2.json.
set -u
V=${SURB_ROOT:?}; H=$V/reveal_esd/heldout; C=$V/reveal_esd/code; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/heldout_breast_lab.txt
cd $V/mm_uncbirads
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C $PY $H/ho_breast_lab.py > $OUT 2>&1 || { echo "[ho_breast_score] label copies failed" >> $OUT; exit 1; }
sc(){ local set=$1 tag=$2; shift 2
  env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 HO_MOTIV=$H/breast_$tag HO_EVAL=eval_breast_$tag HO_GLASSES_SPLIT=breast \
    HO_MANIFEST=$H/breast_$tag/manifest.jsonl HO_FIGDATA=$ST/heldout_${set}_fig_data2.json nice -n 10 $PY "$@" 2>&1 | grep -vE "Warning|warn|^ |_methods|ret = |return _"; }
for tag in lab path; do
  set=breast$tag
  sc $set $tag $H/rb_metrics_ho.py final > $ST/heldout_${set}_rbm_final.txt
  sc $set $tag $H/lce_score_ho.py lce s42,s1337,s2024 fuse=0.5 > $ST/heldout_${set}_lce_ccd0.5.txt
  sc $set $tag $H/fig_data2_ho.py > $ST/heldout_${set}_fig.txt
  echo "[ho_breast_score] $set done; errors $(cat $ST/heldout_${set}_*.txt | grep -c Traceback)" >> $OUT
done
echo "[ho_breast_score] finished $(date -u +%FT%TZ)" >> $OUT
