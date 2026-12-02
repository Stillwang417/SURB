#!/bin/bash
# genvar_job.sh M SEED G (11-03): one run of a generated-hinge variant of patch_genvar.py (M = d256evcf3gab_<TAG> or
# d256evcf3gat_<TAG>), guarded by a smoke, so the variant runs can sit in setup/jobs.tsv right away and every freed card takes one.
# The first job of M to start runs the smoke for M (EYES_SMOKE=24, generated-pair frames first, necessity term on every sample) and
# writes logs/genvar_smoke_<M>.pass or .fail; later jobs of M read the marker. PASS: rc 0, run_config gen_add true, 820 frames with a
# pair, a size-matched negative on every row, the variant's key (gen_bal / gen_tok), both hinges active; for gat also token
# selections made with at most 10% falling back. PASS: runs setup/eyes_job.sh M SEED G. FAIL: FAILED in the job's flag, exit 1.
# Smoke lines go to reveal_status/eyes_s4_genvar.txt.
set -u
M=$1; SEED=$2; G=$3; V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_s4_genvar.txt; F=$L/job_eyes_${M}_$SEED.flag; P=$L/genvar_smoke_$M
if [ ! -e $P.pass ] && [ ! -e $P.fail ]; then
  echo "smoke $M before $SEED gpu$G since $(date -u +%H:%MZ)" > $F
  echo "[genvar] smoke $M on gpu$G before $SEED $(date -u +%FT%H:%MZ)" >> $OUT
  EYES_SMOKE=24 EYES_SMOKE_GENFIRST=1 bash $S/eyes_job.sh $M s42 $G > $L/genvar_smoke_${M}_$SEED.log 2>&1; rc=$?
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
  if [ $rc = 0 ] && [ "${ok%% *}" = PASS ]; then echo "$ok" > $P.pass
  else echo "$ok | $(grep -hE 'Error|Traceback|SystemExit' $L/genvar_smoke_${M}_$SEED.log $SD/train.log 2>/dev/null | tail -n 2 | cut -c1-250)" > $P.fail; cat $P.fail >> $OUT; fi
fi
if [ -e $P.pass ]; then exec bash $S/eyes_job.sh $M $SEED $G; fi
echo "FAILED eyes $M $SEED: smoke failed: $(head -c 200 $P.fail 2>/dev/null)" > $F
exit 1
