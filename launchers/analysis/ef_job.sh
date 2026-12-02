#!/bin/bash
# One evidence-first run (validation only). Train NAME_SEED with esd_ef.py train "ARGS" on GPU $3.
# Then eval_ef.sh (2 workers, on the emptier of GPUs 5/6 once >= 36 GB is free), then ef_eval.py into the status unit.
# Usage: ef_job.sh NAME SEED GPU "TRAIN_ARGS"
set -u
NAME=$1; SEED=$2; G=$3; ARGS=$4; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; M=${NAME}_$SEED
C=$V/reveal_esd/code; S=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python; F=$L/job_$M.flag
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps "$@"; }
cd $V/mm_uncbirads
echo "train $M gpu$G since $(date -u +%H:%MZ)" > $F
envr CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=6 $PY $C/esd_ef.py train --seed $SEED $ARGS --out_dir $TR/$M > $L/train2_$M.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) $M rc=$rc gpu=$G ef" >> $L/run_train.log
[ $rc -eq 0 ] || { echo "FAILED train $M rc=$rc $(grep -E 'Error' $L/train2_$M.log | tail -1 | cut -c1-100)" > $F; exit 1; }
pick(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v A=" $(tr -cs '0-9' ' ' < ${SURB_ROOT:?}/setup/gpus.txt) " 'index(A, " " $1 " ") && $1 != 7 && $2>=36000 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2; }
echo "wait-eval $M" > $F; while [ -z "$(pick)" ]; do sleep 120; done; G2=$(pick)
echo "eval $M gpu$G2 since $(date -u +%H:%MZ)" > $F; bash $V/setup/eval_ef.sh $M $G2 2
echo "analysis $M" > $F
envr OMP_NUM_THREADS=8 $PY $C/ef_eval.py $SEED $M > $L/ef_eval_$M.log 2>&1
grep -vE "Warning|warn" $L/ef_eval_$M.log | grep -E "n=|gate:|^$M (B0.0|Binf|W0.1 |G90/0.1/u0|R0.1|C0.1|O0.1)|G90/0.1/u0 +vs deployed|Binf +vs deployed|Error|Traceback" | cut -c1-230 > $S/ef_eval_$M.txt
echo "done $M $(date -u +%H:%MZ)" > $F
