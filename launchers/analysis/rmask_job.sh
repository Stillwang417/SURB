#!/bin/bash
# rmask_job.sh G SEED (v3): readout-masked conditions through the hook (activated by the tasks_rm_* file names); runs rm_none
# first and stops unless at least 400 frame reads were redirected to the masked copies, then rm_nometa and rm_meas.
set -u
V=${SURB_ROOT:?}; G=$1; SEED=$2; HL=$V/logs/rmask_hook_auto.log
grep -q '"hook_test": "PNG PNG"' $V/rmask/stats.json || { echo "masking not ready"; exit 3; }
cd $V && bash setup/motiv_cond.sh $G $SEED "rm_none" || exit 4
fr=$(grep " tasks_rm_none_$SEED frame " $HL 2>/dev/null | awk '{s+=$4} END {print s+0}')
echo "rm_none $SEED frame redirects $fr"
[ "$fr" -ge 400 ] || { echo "too few frame redirects ($fr); stop"; exit 5; }
exec bash setup/motiv_cond.sh $G $SEED "rm_nometa rm_meas"
