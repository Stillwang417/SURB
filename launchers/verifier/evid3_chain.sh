#!/bin/bash
# evid3_chain.sh: wait for the five BUS-BRA + BUSI cross-fitted glasses (g_cfb0-4), build image evidence v3 from them (CPU), and
# only if the file is complete queue the evidence + necessity generator on it (d256evcf3, 3 seeds) and the no-hinge control
# (d256ev3, seed 42). Validation only. Runs in the background and gives up after 30 h.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; E=$V/reveal_esd/out/eyes; ST=${SURB_ROOT:?}/reveal_status
echo "[evid3] waiting for g_cfb0-4 since $(date -u +%FT%TZ)" > $ST/eyes_evid3.txt
ok=0
for i in $(seq 1 180); do
  ok=1; for k in 0 1 2 3 4; do { [ -s $E/glasses_g_cfb$k/trainfold_probs.jsonl ] && [ -s $E/glasses_g_cfb$k/val_probs.jsonl ]; } || ok=0; done
  [ $ok = 1 ] && break
  sleep 600
done
if [ $ok != 1 ]; then echo "[evid3] gave up: g_cfb folds incomplete after 30 h" >> $ST/eyes_evid3.txt; exit 1; fi
cd $V/mm_uncbirads
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 \
  nice -n 10 $V/envs/reveal/bin/python $C/eyes_evid2.py --prefix g_cfb --out evid_gcfb.jsonl > $L/evid3.log 2>&1
if ! grep -qE "^\[evid2" $L/evid3.log; then
  echo "[evid3] FAILED: $(grep -E 'Error' $L/evid3.log | tail -1 | cut -c1-200)" >> $ST/eyes_evid3.txt; exit 1
fi
grep -E "^\[evid2" $L/evid3.log | sed 's/^\[evid2/[evid3/' >> $ST/eyes_evid3.txt
n=$(wc -l < $E/evid_gcfb.jsonl)
if [ "$n" -gt 2000 ]; then
  $V/envs/reveal/bin/python - >> $ST/eyes_evid3.txt 2>&1 <<'PY'
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add = [['0', 'eyes_d256evcf3_42_1019', '26000', 'bash setup/eyes_job.sh d256evcf3 s42 {G}'],
       ['0', 'eyes_d256evcf3_1337_1019', '26000', 'bash setup/eyes_job.sh d256evcf3 s1337 {G}'],
       ['0', 'eyes_d256evcf3_2024_1019', '26000', 'bash setup/eyes_job.sh d256evcf3 s2024 {G}'],
       ['2', 'eyes_d256ev3_42_1019', '26000', 'bash setup/eyes_job.sh d256ev3 s42 {G}']]
rows += [a for a in add if a[1] not in have]
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[evid3] queued d256evcf3 x3 (prio 0) and d256ev3 seed 42 (prio 2)')
PY
else
  echo "[evid3] FAILED: evid_gcfb.jsonl has only $n lines; nothing queued" >> $ST/eyes_evid3.txt
fi
