#!/bin/bash
# ctx_zs_job.sh BACKEND GPU: zero-shot context probe (validation only; no training). prep (reveal env, once) -> smoke (4 rows of
# none and nometa) -> all conditions with 1 worker (resumable) -> table (reveal env, CPU) into reveal_status/ctx_zs.txt.
# BACKEND: hulu (base Hulu-Med-14B, reveal env) | qwen38 (base Qwen3.8-27B 4-bit, qwen38 env).
set -u
B=$1; G=$2; V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/ctx_zs
S=${SURB_ROOT:?}/reveal_status; F=$L/job_zs_$B.flag; PY=$V/envs/reveal/bin/python
if [ "$B" = qwen38 ]; then BP=$V/envs/qwen38/bin/python; PP=; else BP=$PY; PP=$V/pydeps; fi
envb(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN -u PYTHONPATH CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 ${PP:+PYTHONPATH=$PP} "$@"; }
envr(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 "$@"; }
mkdir -p $O; cd $V/mm_uncbirads
[ -s $O/ctxzs_none.jsonl ] || envr $PY $C/ctx_zs_prep.py $O > $L/ctx_zs_prep.log 2>&1 || { echo "FAILED prep zs" > $F; exit 1; }
echo "smoke zs $B gpu$G since $(date -u +%H:%MZ)" > $F; rm -rf $O/smoke_$B
envb $BP $C/ctx_zs.py $B $O $O/smoke_$B --conds none,nometa --limit 4 > $L/ctx_zs_smoke_$B.log 2>&1
{ grep -hE '^\[' $L/ctx_zs_prep.log | cut -c1-200; grep -hE '^\[|^DONE|Error' $L/ctx_zs_smoke_$B.log | tail -8 | cut -c1-200; } > $S/ctx_zs_smoke_$B.txt
grep -q '^DONE 8' $L/ctx_zs_smoke_$B.log || { echo "FAILED smoke zs $B $(grep -E 'Error' $L/ctx_zs_smoke_$B.log | tail -1 | cut -c1-120)" > $F; tail -4 $L/ctx_zs_smoke_$B.log | cut -c1-200 >> $S/ctx_zs_smoke_$B.txt; exit 3; }
echo "run zs $B gpu$G since $(date -u +%H:%MZ)" > $F
envb $BP $C/ctx_zs.py $B $O $O/$B > $L/ctx_zs_$B.log 2>&1 || { echo "FAILED run zs $B $(grep -E 'Error' $L/ctx_zs_$B.log | tail -1 | cut -c1-120)" > $F; exit 1; }
echo "analysis zs $B" > $F
envr $PY $C/ctx_zs_table.py $O > $L/ctx_zs_table.log 2>&1
grep -vE "Warning|warn" $L/ctx_zs_table.log | tail -40 | cut -c1-230 > $S/ctx_zs.txt
echo "done zs $B $(date -u +%H:%MZ)" > $F
