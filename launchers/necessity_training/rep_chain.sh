#!/bin/bash
# rep_chain.sh (11-02). New randomness seeds s7/s99/s314 start from the
# deployed adapters of s42/s1337/s2024 (EYES_INIT_SEED) for d256evcf3ga_smcfull_proj, d256evcf3 and d256evcf3w2, so within a seed the
# three arms share start point and randomness. Steps, each reported in reveal_status/eyes_s4_rep.txt:
#   1. environment against the last good run: files in envs/reveal or pydeps newer than 11-01's ga s42 run_config (pyc aside), and
#      the installed package list saved for later diffs;
#   2. smoke of ga s7 from s42 (EYES_SMOKE=24, generated-pair frames first) on the card of ours (0 or 4) with the most free memory;
#      PASS needs rc 0, run_config seed s7 / init_seed s42 / gen_add true / 820 rows with a pair / a size-matched negative on every
#      row, and both hinges active;
#   3. the nine jobs in setup/jobs.tsv, seed by seed (s7 prio 0, s99 prio 1, s314 prio 2);
#   4. gen_stage4_post_rep.sh.
set -u
V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_rep.txt; M=d256evcf3ga_smcfull_proj
REF=$TR/${M}_s42/run_config.json; PK=$L/packages_reveal_20261102.txt
nch=$(find $V/envs/reveal $V/pydeps -newer $REF -type f ! -name '*.pyc' 2>/dev/null | wc -l)
env -u HF_TOKEN $PY -I -c "import importlib.metadata as m; print(chr(10).join(sorted({d.metadata['Name'] + '==' + d.version for d in m.distributions()})))" > $PK 2>&1
echo "[s4 rep] env $(date -u +%FT%H:%MZ): files in envs/reveal or pydeps changed since 11-01's ga s42 run: $nch; $(wc -l < $PK) packages saved; $(grep -i -E '^(torch|transformers|peft|accelerate|bitsandbytes)==' $PK | tr '\n' ' ')" >> $OUT
if [ "$nch" != 0 ]; then
  echo "[s4 rep] changed files (first 5): $(find $V/envs/reveal $V/pydeps -newer $REF -type f ! -name '*.pyc' 2>/dev/null | head -n 5 | tr '\n' ' ')" >> $OUT
fi
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
echo "[s4 rep] smoke on gpu$G $(date -u +%FT%H:%MZ)" >> $OUT
EYES_SMOKE=24 EYES_SMOKE_GENFIRST=1 EYES_INIT_SEED=s42 bash $S/eyes_job.sh $M s7 $G > $L/rep_smoke.log 2>&1; rc=$?
SD=$(ls -dt $TR/smoke_${M}_s7_* 2>/dev/null | head -n 1)
bs=$(grep -h '"branch_summary"' $SD/train.log 2>/dev/null | tail -n 1)
ok=$($PY -I -c "
import json, sys
c = json.load(open(sys.argv[2])); b = json.loads(sys.argv[1]) if sys.argv[1].strip().startswith('{') else {}
good = (c.get('seed') == 's7' and c.get('init_seed') == 's42' and c.get('gen_add') is True and c.get('n_gen_rows') == 820
        and c.get('n_with_negative') == c.get('n_rows') and (b.get('gen_n') or 0) > 0 and (b.get('size_n') or 0) > 0)
print('PASS' if good else 'FAIL', 'seed', c.get('seed'), 'init_seed', c.get('init_seed'), 'gen_add', c.get('gen_add'), 'rows', c.get('n_rows'),
      'with a negative', c.get('n_with_negative'), 'with a pair', c.get('n_gen_rows'), 'gen_n', b.get('gen_n'), 'size_n', b.get('size_n'))
" "$bs" $SD/run_config.json 2>&1 | tail -n 1)
echo "[s4 rep] smoke rc=$rc $(date -u +%H:%MZ) | $ok" >> $OUT
if [ $rc != 0 ] || [ "${ok%% *}" != PASS ]; then
  echo "[s4 rep] smoke failed; nothing queued: $(grep -E 'Error|Traceback' $L/rep_smoke.log $SD/train.log 2>/dev/null | tail -n 2 | cut -c1-250)" >> $OUT
  exit 1
fi
$PY -I - >> $OUT 2>&1 <<'PY'
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add = [[str(k), f'eyes_{m}_{s}_1102', '26000', f'EYES_INIT_SEED=s{i} bash setup/eyes_job.sh {m} s{s} {{G}}']
       for k, (s, i) in enumerate((('7', '42'), ('99', '1337'), ('314', '2024'))) for m in ('d256evcf3ga_smcfull_proj', 'd256evcf3', 'd256evcf3w2')]
rows += [a for a in add if a[1] not in have]
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[s4 rep] queued 9 (s7 prio 0, s99 prio 1, s314 prio 2): ' + ' '.join(a[1] for a in add))
PY
(cd $V; exec setsid nohup bash $S/gen_stage4_post_rep.sh > $L/gen_stage4_post_rep.log 2>&1 < /dev/null) > /dev/null 2>&1 &
echo "[s4 rep] watcher started $(date -u +%H:%MZ)" >> $OUT
