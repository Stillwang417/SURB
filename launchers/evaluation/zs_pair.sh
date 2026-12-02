#!/bin/bash
# CPU, aggregates only: paired kappa differences (generator minus each model) for the comparison table, on every split.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
cd $V/mm_uncbirads
for sp in primary breast test val; do
  env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $V/envs/reveal/bin/python $C/zs_pair.py $sp >> $L/zs_pair.log 2>&1
  grep -hE "^\[pair|^\[check|Error|Traceback" $L/zs_pair.log | cut -c1-400 > $ST/zs_pair.txt
done
