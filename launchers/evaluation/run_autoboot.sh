#!/bin/bash
# run_autoboot.sh A B OUT [HOURS] (10-29): wait (<= HOURS h, default 30) until the four reading-line cells of A and B are fully
# decoded for seeds 42 / 1337 / 2024, then auto_boot.py A B -> reveal_status/OUT (CPU).
set -u
A=$1; B=$2; OUT=$3; H=${4:-30}
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; TR=$V/reveal_esd_train; ST=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python
ok=0
for t in $(seq 1 $((H * 6))); do
  ok=1
  for m in $A $B; do for sd in s42 s1337 s2024; do for c in none noauto recordonly blanknometa; do
    f=$TR/${m}_$sd/eval/gen_$c.jsonl; n=0; [ -s $f ] && n=$(wc -l < $f); [ "$n" -ge 447 ] || ok=0
  done; done; done
  [ $ok = 1 ] && break; sleep 600
done
[ $ok = 1 ] || { echo "[autoboot] $A vs $B: line cells incomplete after $H h" > $ST/$OUT; exit 1; }
cd $V/mm_uncbirads
env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 nice -n 10 timeout 10800 $PY $S/auto_boot.py $A $B > $ST/$OUT 2> $V/reveal_esd/logs/${OUT%.txt}.err
