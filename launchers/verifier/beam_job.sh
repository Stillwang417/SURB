#!/bin/bash
# beam_job.sh TAG GPU [eyes_train.py flags]: glasses with an ultrasound-native unit (BeamUnit in eyes_train.py), then the external test
# of that run and the paired comparison of every finished run (validation and public external data only; aggregates to reveal_status)
set -u
TAG=$1; G=$2; shift 2
V=${SURB_ROOT:?}; S=$V/setup; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; E=$V/reveal_esd/out/eyes; ST=${SURB_ROOT:?}/reveal_status
bash $S/eyes_glasses_job.sh $TAG $G "$@" || exit 1
cd $V/mm_uncbirads
if env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $V/envs/reveal/bin/python $C/eyes_extern.py --part dev $E/glasses_$TAG > $L/extern_$TAG.log 2>&1; then
  grep -E "^\[extern glasses" $L/extern_$TAG.log >> $ST/eyes_extern_beam.txt
else
  echo "[extern glasses_$TAG] FAILED: $(grep -E 'Error' $L/extern_$TAG.log | tail -1 | cut -c1-200)" >> $ST/eyes_extern_beam.txt
fi
bash $S/beam_cmp.sh
