#!/bin/bash
# sc_score.sh: after the development-half decodes: reference categories from the dataset's BI-RADS labels (sc_lab.py), the frozen chain
# scorer (lce_score_ho.py, fuse 0.5) on the half, then the pre-registered recalibration analysis (sc_recal.py). CPU; aggregates to
# reveal_status/sitecal_*.
set -u
V=${SURB_ROOT:?}; H=$V/reveal_esd/heldout; SC=$V/reveal_esd/sitecal; C=$V/reveal_esd/code; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/sitecal.txt
cd $V/mm_uncbirads
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C $PY $SC/sc_lab.py >> $OUT 2>&1 || { echo "[sc_score] label copies failed" >> $OUT; exit 1; }
sc(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 HO_MOTIV=$H/breast_dev_lab HO_EVAL=eval_breast_dev_lab \
  HO_GLASSES_SPLIT=breast_dev HO_MANIFEST=$H/breast_dev_lab/manifest.jsonl nice -n 10 $PY "$@" 2>&1 | grep -vE "Warning|warn|^ |_methods|ret = |return _"; }
sc $H/lce_score_ho.py lce s42,s1337,s2024 fuse=0.5 > $ST/sitecal_lce_frozen.txt
sc $SC/sc_recal.py $ST/sitecal_breast_dev.json > $ST/sitecal_recal.txt
echo "[sc_score] finished $(date -u +%FT%TZ); tracebacks $(cat $ST/sitecal_lce_frozen.txt $ST/sitecal_recal.txt | grep -c Traceback)" >> $OUT
