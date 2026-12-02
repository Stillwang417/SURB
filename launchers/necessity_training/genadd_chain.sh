#!/bin/bash
# genadd_chain.sh (11-01): smoke of stage 4 "add, not replace" (EYES_SMOKE=24, generated-pair frames first, necessity terms on every
# sample) on the card of ours (0 or 4) with the most free memory. If it ran (rc 0) and both hinges fired (branch summary gen_n > 0 and
# size_n > 0; run_config gen_add true, 820 rows with a pair, every row with a size-matched negative), it queues
# d256evcf3ga_smcfull_proj seeds 42/1337/2024 at prio 0 in setup/jobs.tsv and starts gen_stage4_post_genadd.sh. Every step is
# reported in reveal_status/eyes_s4_genadd.txt.
set -u
V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_genadd.txt; M=d256evcf3ga_smcfull_proj
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
echo "[s4 genadd] smoke on gpu$G $(date -u +%FT%H:%MZ)" >> $OUT
EYES_SMOKE=24 EYES_SMOKE_GENFIRST=1 bash $S/eyes_job.sh $M s42 $G > $L/genadd_smoke.log 2>&1; rc=$?
SD=$(ls -dt $TR/smoke_${M}_s42_* 2>/dev/null | head -n 1)
bs=$(grep -h '"branch_summary"' $SD/train.log 2>/dev/null | tail -n 1)
ok=$($PY -I -c "
import json, sys
c = json.load(open(sys.argv[2])); b = json.loads(sys.argv[1]) if sys.argv[1].strip().startswith('{') else {}
good = c.get('gen_add') is True and c.get('n_gen_rows') == 820 and c.get('n_with_negative') == c.get('n_rows') and (b.get('gen_n') or 0) > 0 and (b.get('size_n') or 0) > 0
print('PASS' if good else 'FAIL', 'gen_add', c.get('gen_add'), 'rows', c.get('n_rows'), 'with a negative', c.get('n_with_negative'), 'with a pair', c.get('n_gen_rows'), 'gen_n', b.get('gen_n'), 'size_n', b.get('size_n'), 'gen_gap', b.get('gen_gap_mean'), 'size_gap', b.get('size_gap_mean'))
" "$bs" $SD/run_config.json 2>&1 | tail -n 1)
echo "[s4 genadd] smoke rc=$rc $(date -u +%H:%MZ) | $ok" >> $OUT
if [ $rc != 0 ] || [ "${ok%% *}" != PASS ]; then
  echo "[s4 genadd] smoke failed; nothing queued: $(grep -E 'Error|Traceback' $L/genadd_smoke.log $SD/train.log 2>/dev/null | tail -n 2 | cut -c1-250)" >> $OUT; exit 1
fi
$PY -I - >> $OUT 2>&1 <<'PY'
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add = [['0', f'eyes_d256evcf3ga_smcfull_proj_{s}_1101', '26000', f'bash setup/eyes_job.sh d256evcf3ga_smcfull_proj s{s} {{G}}'] for s in (42, 1337, 2024)]
rows += [a for a in add if a[1] not in have]
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[s4 genadd] queued d256evcf3ga_smcfull_proj s42/s1337/s2024 at prio 0')
PY
cd $V && setsid nohup bash $S/gen_stage4_post_genadd.sh > $L/gen_stage4_post_genadd.log 2>&1 < /dev/null &
echo "[s4 genadd] watcher started $(date -u +%H:%MZ)" >> $OUT
