#!/bin/bash
# gen_job.sh NAME GPU SCRIPT [ARGS...] (10-30, negative generation): run a generator script (code/gen_*.py) with the generator's
# environment (diffusers 0.40 from pydeps_gen ahead of the env; HF offline; our TMPDIR). GPU "-" runs on CPU. Log logs/gen_NAME.log,
# flag logs/job_gen_NAME.flag; the "[gen" lines go to reveal_status/gen_NAME.txt every 5 min while it runs and once at the end.
set -u
NAME=$1; G=$2; shift 2
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
F=$L/job_gen_$NAME.flag; LOG=$L/gen_$NAME.log; [ "$G" = "-" ] && G=""
echo "gen $NAME gpu${G:-cpu} since $(date -u +%H:%MZ)" > $F
cd $V/mm_uncbirads
env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps_gen:$V/pydeps:$C OMP_NUM_THREADS=8 $V/envs/reveal/bin/python "$@" > $LOG 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do grep -E "^\[gen" $LOG > $ST/gen_$NAME.txt 2>/dev/null; sleep 300 & wait $! 2>/dev/null; kill -0 $PID 2>/dev/null || break; done
wait $PID; rc=$?
grep -E "^\[gen" $LOG > $ST/gen_$NAME.txt 2>/dev/null
if [ $rc = 0 ]; then echo "done gen $NAME $(date -u +%H:%MZ)" > $F
else echo "FAILED gen $NAME rc=$rc $(date -u +%H:%MZ)" > $F; echo "[gen $NAME] FAILED rc=$rc: $(grep -E 'Error|error' $LOG | tail -2 | cut -c1-300 | tr '\n' ' ')" >> $ST/gen_$NAME.txt; fi
exit $rc
