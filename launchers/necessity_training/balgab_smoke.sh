#!/bin/bash
# balgab_smoke.sh G (11-05): run by the scheduler as a job on our card G. Smoke of d256evcf3balgab_smcfull_proj (EYES_SMOKE=24,
# generated-pair frames first): the size-matched hinge balanced benign vs 4a+ (EYES_CFBAL=bh, as d256evcf3bal) plus the
# direction-balanced generated hinge of d256evcf3gab_smcfull_proj. PASS: rc 0, run_config cf_bal bh, gen_add true, 820 frames with a
# pair, a size-matched negative on every row, gen_bal mode dir, both hinges active. On PASS its three runs (s42/s1337/s2024: the start
# points and randomness of the gab runs) go into setup/jobs.tsv at prio 0. Either way the sixth repeats of d256evcf3bal and
# d256evcf3dir (s314 from the s2024 start point, as the controls' s314) go in at prio 1. Reports in reveal_status/eyes_s4_1105.txt.
set -u
G=$1; V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_1105.txt; M=d256evcf3balgab_smcfull_proj; Q=""
echo "[1105] smoke $M on gpu$G $(date -u +%FT%H:%MZ)" >> $OUT
EYES_SMOKE=24 EYES_SMOKE_GENFIRST=1 bash $S/eyes_job.sh $M s42 $G > $L/balgab_smoke.log 2>&1; rc=$?
SD=$(ls -dt $TR/smoke_${M}_s42_* 2>/dev/null | head -n 1)
bs=$(grep -h '"branch_summary"' $SD/train.log 2>/dev/null | tail -n 1)
ok=$($PY -I -c "
import json, sys
c = json.load(open(sys.argv[2])); b = json.loads(sys.argv[1]) if sys.argv[1].strip().startswith('{') else {}
v = c.get('gen_bal')
good = (c.get('cf_bal') == 'bh' and c.get('gen_add') is True and c.get('n_gen_rows') == 820 and c.get('n_with_negative') == c.get('n_rows')
        and isinstance(v, dict) and v.get('mode') == 'dir' and (b.get('gen_n') or 0) > 0 and (b.get('size_n') or 0) > 0)
print('PASS' if good else 'FAIL', 'cf_bal', c.get('cf_bal'), json.dumps(v, ensure_ascii=False), '| gen_n', b.get('gen_n'), 'size_n', b.get('size_n'),
      'gen_gap_mean', b.get('gen_gap_mean'), 'gen_active_mean', b.get('gen_active_mean'))
" "$bs" $SD/run_config.json 2>&1 | tail -n 1)
echo "[1105] smoke $M rc=$rc $(date -u +%H:%MZ) | $ok" >> $OUT
if [ $rc = 0 ] && [ "${ok%% *}" = PASS ]; then Q=$M
else echo "[1105] $M not queued: $(grep -hE 'Error|Traceback|SystemExit' $L/balgab_smoke.log $SD/train.log 2>/dev/null | tail -n 2 | cut -c1-250)" >> $OUT; fi
$PY -I - "$Q" >> $OUT 2>&1 <<'PY'
import sys
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
m = sys.argv[1]
add = [['0', f'eyes_{m}_{s}_1105', '26000', f'bash setup/eyes_job.sh {m} s{s} {{G}}'] for s in ('42', '1337', '2024')] if m else []
add += [['1', f'eyes_{b}_314_1105', '26000', f'EYES_INIT_SEED=s2024 bash setup/eyes_job.sh {b} s314 {{G}}'] for b in ('d256evcf3bal', 'd256evcf3dir')]
new = [a for a in add if a[1] not in have]; rows += new
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[1105] queued: ' + ' '.join(f'{a[1]}(prio {a[0]})' for a in new))
PY
