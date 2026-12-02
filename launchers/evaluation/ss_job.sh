#!/bin/bash
# ss_job.sh: 4a+ sensitivity, specificity, call rate and ordinal AUC per configuration, with paired patient bootstrap CIs (CPU, validation only)
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
CF=${SS_CONFIGS:-deployed,d256,d256cf,d256ev,d256evcf,d256ev2,d256evcf2,d256evcf2r,d256ev3,d256evcf3}
PR=${SS_PAIRS:-d256evcf2:d256evcf2r,d256evcf3:d256evcf2,d256evcf2:d256ev2,d256evcf3:d256ev3}
OUT=${SS_OUT:-eyes_ss.txt}; LOG=$L/ss_${OUT%.txt}.log
cd $V/mm_uncbirads
echo "[ss] started $(date -u +%FT%TZ)" > $ST/$OUT
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 \
  nice -n 10 $V/envs/reveal/bin/python $C/eyes_sensspec.py --configs $CF --pairs $PR --reps 2000 > $LOG 2>&1
grep -E "^\[ss" $LOG >> $ST/$OUT || echo "[ss] FAILED: $(grep -E 'Error' $LOG | tail -1 | cut -c1-250)" >> $ST/$OUT
echo "[ss] finished $(date -u +%FT%TZ)" >> $ST/$OUT
