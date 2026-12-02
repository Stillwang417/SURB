#!/bin/bash
# genvar_smoke.sh G (11-03): run by the scheduler as a job on our card G. Smoke of the two generated-hinge variants of patch_genvar.py
# (EYES_SMOKE=24, generated-pair frames first, necessity term on every sample). PASS: rc 0, run_config gen_add true, 820 frames with
# a pair, a size-matched negative on every row, the variant's key (gen_bal / gen_tok), both hinges active; for gat also token
# selections made with at most 10% falling back. For each variant that passes, its three paired runs (s42/s1337/s2024: the start
# points and randomness of d256evcf3ga_smcfull_proj) go into setup/jobs.tsv (gat at prio 0, gab at prio 1). Reports in reveal_status/eyes_s4_genvar.txt.
set -u
G=$1; V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_genvar.txt; Q=""
for M in d256evcf3gab_smcfull_proj d256evcf3gat_smcfull_proj; do
  echo "[genvar] smoke $M on gpu$G $(date -u +%FT%H:%MZ)" >> $OUT
  EYES_SMOKE=24 EYES_SMOKE_GENFIRST=1 bash $S/eyes_job.sh $M s42 $G > $L/genvar_smoke_$M.log 2>&1; rc=$?
  SD=$(ls -dt $TR/smoke_${M}_s42_* 2>/dev/null | head -n 1)
  bs=$(grep -h '"branch_summary"' $SD/train.log 2>/dev/null | tail -n 1)
  ok=$($PY -I -c "
import json, sys
c = json.load(open(sys.argv[2])); b = json.loads(sys.argv[1]) if sys.argv[1].strip().startswith('{') else {}; m = sys.argv[3]
v = c.get('gen_bal') if 'gab_' in m else c.get('gen_tok')
good = (c.get('gen_add') is True and c.get('n_gen_rows') == 820 and c.get('n_with_negative') == c.get('n_rows') and isinstance(v, dict)
        and (b.get('gen_n') or 0) > 0 and (b.get('size_n') or 0) > 0)
if 'gat_' in m:
    good = good and (b.get('gen_sel_n') or 0) > 0 and (b.get('gen_sel_fallback') or 0) <= 0.1 * (b.get('gen_sel_n') or 0)
print('PASS' if good else 'FAIL', json.dumps(v, ensure_ascii=False), '| gen_n', b.get('gen_n'), 'size_n', b.get('size_n'), 'gen_gap_mean',
      b.get('gen_gap_mean'), 'gen_active_mean', b.get('gen_active_mean'), 'selections', b.get('gen_sel_n'), 'fallback', b.get('gen_sel_fallback'))
" "$bs" $SD/run_config.json $M 2>&1 | tail -n 1)
  echo "[genvar] smoke $M rc=$rc $(date -u +%H:%MZ) | $ok" >> $OUT
  if [ $rc = 0 ] && [ "${ok%% *}" = PASS ]; then Q="$Q $M"
  else echo "[genvar] $M not queued: $(grep -hE 'Error|Traceback|SystemExit' $L/genvar_smoke_$M.log $SD/train.log 2>/dev/null | tail -n 2 | cut -c1-250)" >> $OUT; fi
done
[ -z "$Q" ] && exit 1
$PY -I - $Q >> $OUT 2>&1 <<'PY'
import sys
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add = [[('0' if 'gat_' in m else '1'), f'eyes_{m}_{s}_1103', '26000', f'bash setup/eyes_job.sh {m} s{s} {{G}}'] for m in sys.argv[1:] for s in ('42', '1337', '2024')]   # gat first, so one variant completes in the first round
new = [a for a in add if a[1] not in have]; rows += new
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[genvar] queued: ' + ' '.join(f'{a[1]}(prio {a[0]})' for a in new))
PY
exit 0
