#!/bin/bash
# Zero-shot smoke (validation only): zs_prep.py once, then 4 own-record records per model (batch 4) on GPU $1. Parse rate, parsed
# fields and seconds per record go to reveal_status/zs_smoke.txt; the generated texts stay on the training server.
set -u
G=${1:?gpu}; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; Z=$V/reveal_esd/out/zs; C=$V/reveal_esd/code; SM=$V/tmp/zs_smoke
PY=$V/envs/reveal/bin/python; PQ=$V/envs/qwen38/bin/python; S=${SURB_ROOT:?}/reveal_status; F=$L/job_zs_smoke.flag
envq(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN -u PYTHONPATH CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 "$@"; }
envr(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 "$@"; }
cd $V/mm_uncbirads; mkdir -p $SM $Z
echo "zs prep $(date -u +%H:%MZ)" > $F
envr $PY $C/zs_prep.py $Z > $L/zs_prep.log 2>&1 || { echo "FAILED zs_prep" > $F; exit 1; }     # inputs follow the current template
{ echo "[zs_smoke] $(date -u +%FT%TZ) gpu$G"; cat $L/zs_prep.log; } > $S/zs_smoke.txt
for m in ${2:-qwen35_9b internvl35_8b lingshu_i8b huatuo_7b hmflash_27b qwen38_27b}; do
  echo "zs smoke $m gpu$G $(date -u +%H:%MZ)" > $F; rm -f $SM/$m.jsonl
  envq $PQ $C/zs_gen.py $m $Z/zs_val_none.jsonl $SM/$m.jsonl --limit 4 --bs 4 > $L/zs_smoke_$m.log 2>&1
  rc=$?
  echo "[zs_smoke] $m rc=$rc $(grep -E '^DONE' $L/zs_smoke_$m.log | tail -1) $(grep -E 'Error' $L/zs_smoke_$m.log | tail -1 | cut -c1-200)" >> $S/zs_smoke.txt
done
envr $PY - >> $S/zs_smoke.txt 2>&1 <<"PYEOF"
import json, glob, os
import esd_lib as X
for p in sorted(glob.glob((__import__('os').environ['SURB_ROOT'] + '/tmp/zs_smoke/*.jsonl'))):
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    P = [X.parse(r.get('generated_report', '')) for r in rows]
    nb = sum(1 for q in P if q.get('birads') in X.ORD)
    nd = [sum(1 for f in X.D7 if q.get(f)) for q in P]
    L = [len(r.get('generated_report', '')) for r in rows]
    head = rows[0]['generated_report'][:70].replace('\n', ' ') if rows else ''
    ends = [r.get('generated_report', '')[-26:].replace('\n', ' ') for r in rows]
    nbr = sum(1 for r in rows if '[' in r.get('raw_report', ''))
    print(f"[zs_smoke parse] {os.path.basename(p)[:-6]}: rows {len(rows)}, BI-RADS parsed {nb}, descriptors parsed per report {nd}, chars {L}, raw with brackets {nbr} | starts: {head} | ends: {ends}")
PYEOF
echo "done zs smoke $(date -u +%H:%MZ)" > $F
