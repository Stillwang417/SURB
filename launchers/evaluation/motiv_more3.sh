#!/bin/bash
# Motivating test, GPU-agnostic. For each seed and condition with fewer than 447 complete records, decode the missing ones on the
# emptier of GPUs 5/6: 2 workers when >= 34 GB is free, 1 worker when >= 18 GB. Old shard files count as done; truncated lines are
# skipped. Then the analysis per seed goes into the status unit.
set -u
V=${SURB_ROOT:?}; D=$V/reveal_esd/out/motiv; PY=$V/envs/reveal/bin/python; CODE=$V/reveal_esd/code/esd_gpu.py
S=${SURB_ROOT:?}/reveal_status; L=$V/reveal_esd/logs; cd $V/mm_uncbirads
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
best(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==5||$1==6 {print $2, $1}' | sort -rn | head -1; }
merge(){ cat $D/gen_$1_$2.*shard*.jsonl 2>/dev/null | $PY -c "
import sys, json
d = {}
for l in sys.stdin:
    try:
        r = json.loads(l)
    except Exception:
        continue
    if (r.get('generated_report') or '').strip():
        d[str(r['sample_id'])] = json.dumps(r, ensure_ascii=False)
sys.stdout.write(''.join(v + '\n' for v in d.values()))" > $D/gen_$1_$2.jsonl; wc -l < $D/gen_$1_$2.jsonl; }
for s in s42 s1337 s2024; do
  AD=$V/lexfix/interp/${s}_a0.5/lora_adapter
  for c in none swap agep20 agem20; do
    n=$(merge $c $s)
    if [ "$n" -lt 447 ]; then
      $PY -c "
import json
done = {json.loads(l)['sample_id'] for l in open('$D/gen_${c}_$s.jsonl', encoding='utf-8')}
with open('$D/todo_${c}_$s.jsonl', 'w', encoding='utf-8') as f:
    for l in open('$D/val_$c.jsonl', encoding='utf-8'):
        if l.strip() and str(json.loads(l)['sample_id']) not in done:
            f.write(l)"
      while :; do set -- $(best); [ "$1" -ge 18000 ] && break; sleep 60; done
      G=$2; N=1; [ "$1" -ge 34000 ] && N=2
      echo "motiv $s $c ($n/447 done) gpu$G x$N since $(date -u +%H:%MZ)" > $L/motiv.flag
      printf '[ {"kind": "gen", "records": "%s/todo_%s_%s.jsonl", "transform": "none", "out": "%s/gen_%s_%s.r3shard{shard}.jsonl"} ]\n' "$D" "$c" "$s" "$D" "$c" "$s" > $D/tasks3_${c}_$s.json
      for k in $(seq 0 $((N-1))); do CUDA_VISIBLE_DEVICES=$G envr $PY $CODE multi --tasks $D/tasks3_${c}_$s.json --adapter $AD --shard $k --nshard $N > $D/log4_${c}_${s}_$k.log 2>&1 & done; wait
      n=$(merge $c $s)
    fi
    echo "$(date -u +%FT%TZ) $c $s $n" >> $D/run.log
  done
  envr $PY $V/reveal_esd/code/motiv_analyze.py $s > $D/motiv_$s.txt 2>&1; grep -vE "Warning|warn|_methods|ret = ret" $D/motiv_$s.txt > $S/motiv_$s.txt
  echo "motiv $s analysed $(date -u +%H:%MZ)" > $L/motiv.flag
done
echo "motiv all seeds done $(date -u +%H:%MZ)" > $L/motiv.flag
