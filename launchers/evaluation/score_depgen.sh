#!/bin/bash
# CPU, aggregates only. Every scorer run takes the same lock, since each merges its models into zs_score_<split>.json.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
FL=$(command -v flock > /dev/null && echo "flock -w 7200 $L/zs_score.lock")
cd $V/mm_uncbirads
for sp in val test primary breast; do
  $FL env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $V/envs/reveal/bin/python $C/zs_score.py $sp deployed generator >> $L/zs_score_depgen.log 2>&1
done
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $V/envs/reveal/bin/python $C/rec_only.py > $L/rec_only.log 2>&1
grep -hE '^\[score|^\[rec_only' $L/zs_score_depgen.log $L/rec_only.log | cut -c1-420 > $ST/depgen_score.txt
