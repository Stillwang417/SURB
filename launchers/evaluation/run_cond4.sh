#!/bin/bash
# run_cond4.sh (10-28): wait (<= 2 h) until gen_imgswapA_s42 is fully decoded and every other cell exists, then eyes_condprobe4.py
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; M=$V/reveal_esd/out/motiv; ST=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python
for t in $(seq 1 120); do
  ok=1
  for c in none swap imgswap metaonly imgswapA recordonly noauto blanknometa; do for s in s42 s1337 s2024; do [ -s $M/gen_${c}_$s.jsonl ] || ok=0; done; done
  n=0; [ -s $M/gen_imgswapA_s42.jsonl ] && n=$(wc -l < $M/gen_imgswapA_s42.jsonl); [ "$n" -ge 447 ] || ok=0
  [ $ok = 1 ] && break; sleep 60
done
sleep 30; echo "[run_cond4] start $(date -u +%FT%TZ)" > $V/reveal_esd/logs/eyes_cond4.err
cd $V/mm_uncbirads
env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 nice -n 10 timeout 10800 $PY $C/eyes_condprobe4.py --reps 1000 > $ST/eyes_cond4.txt 2>> $V/reveal_esd/logs/eyes_cond4.err
