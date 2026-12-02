#!/bin/bash
# tfree_smoke.sh M SEED G (second build, 2026-11-15; pre-registration section 5): pre-run check of the continuous readout on
# 16 cases per cell for the two generators that section 5 adds: the line-only generator (d256ev3 s42, primary) and the
# swapped-record augmentation without the evidence line (d256sa s42, secondary), one after the other on card G (two model
# loads, about 8 min). Called through the shim setup/tfsmoke_<id>_job.sh d256ev3 s42 G. It looks only at whether the readout
# works (lines, finite probabilities that sum to one, a digit found, the readout's call equal to the written one); no
# sensitivity, specificity or AUC is computed here. When the primary generator passes, its three full runs are queued
# (setup/jobs.tsv, priority 2, new names only, and only while setup/gpus.txt still reads "0 4"), together with the three runs
# of the secondary generator when that one passes too, and the watcher tfree_post.sh (CPU) is started. When the primary
# generator does not pass, HOLD queues nothing; a secondary generator that does not pass is left out (the choice is written to
# reveal_esd/logs/add_1114/tfree_<id>_sec.txt for the watcher).
# Report: add1115_tfree2_<id>_status.txt in the mirror. A log line reaches the mirror only when it is the readout's own summary
# (counts and shares); an error text stays on the server, since it can hold a file path.
set -u
G=$3; K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ID=$(basename "$K"); ID=${ID#g_}; SUF=_${ID:0:6}
V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/tfree; PY=$V/envs/reveal/bin/python
M=${SURB_ROOT:?}/reveal_status; S=$L/add_1114/tfree_${ID}_status.txt; mkdir -p $L/add_1114
note(){ echo "[tfree2 smoke] $*" >> $S; t=$M/.add1115_tfree2_part_$$; cp $S $t && mv $t $M/add1115_tfree2_${ID}_status.txt; }
note "start $(date -u +%FT%H:%MZ) build g_$ID gpu$G: 16 cases per cell, d256ev3 (primary) and d256sa (secondary) at s42"
PASSED=""
for m in d256ev3 d256sa; do
  rm -f $O/tfree_${m}_s42_smoke$SUF.jsonl
  TF_LIMIT=16 TF_TAG=_smoke bash $K/tfree_job.sh $m s42 $G
  fl=$(cut -c1-80 $L/job_tfree_${m}_s42_smoke$SUF.flag 2> /dev/null); lt=$(tail -n 1 $L/tfree_${m}_s42_smoke$SUF.log 2> /dev/null | cut -c1-400)
  case "$lt" in '{"tfree_val"'*) ;; *) lt="(log line withheld: see reveal_esd/logs/tfree_${m}_s42_smoke$SUF.log on the server)";; esac
  note "$m s42: $fl | $lt"
  res="HOLD: the readout did not finish"
  case "$fl" in "done tfree"*)
    res=$($PY -I - $O/tfree_${m}_s42_smoke$SUF.jsonl 2> /dev/null <<'PYEOF'
import json, math, sys
bad = []
dig = lambda q: (q[0], q[1], q[2] + q[3] + q[4], q[5])
for f in sys.argv[1:]:
    name = f.split('/')[-1]
    try:
        rows = [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]
    except (OSError, ValueError):
        bad.append(f'{name}: unreadable'); continue
    for c in ('none', 'swap'):
        r = [q for q in rows if q['cell'] == c]; w = [q for q in r if q['q'] is not None]
        fin = all(len(q['q']) == 6 and all(math.isfinite(x) and x >= 0 for x in q['q']) and abs(sum(q['q']) - 1) < 1e-3 and math.isfinite(q['s']) for q in w)
        same = sum((max(range(4), key=lambda j: dig(q['q'])[j]) >= 2) == (q['cat'][0] in '45') for q in w)
        if len(r) != 16 or len(w) < 14 or not fin or same < len(w) - 1:
            bad.append(f'{name} {c}: lines {len(r)} with digit {len(w)} finite {fin} call=written {same}/{len(w)}')
print('PASS' if not bad else 'HOLD: ' + '; '.join(bad))
PYEOF
)
    res=$(echo "$res" | tail -n 1 | cut -c1-400)
    case "$res" in PASS|HOLD:*) ;; *) res="HOLD: the check itself did not run";; esac
    ;;
  esac
  note "check $m: $res"
  if [ "$res" = PASS ]; then
    PASSED="$PASSED $m"
  elif [ $m = d256ev3 ]; then
    note "HOLD $(date -u +%FT%H:%MZ): the primary generator did not pass; nothing queued"; exit 0
  else
    note "$m is left out: its runs are not queued; the primary readout goes on"
  fi
done
gp=$(tr -cs '0-9' '\n' < $V/setup/gpus.txt | grep . | sort -n | xargs)
if [ "$gp" != "0 4" ]; then note "HOLD $(date -u +%FT%H:%MZ): the check passed, but setup/gpus.txt now reads '$gp', not '0 4'; nothing queued"; exit 0; fi
q=$($PY -I - $V/setup/jobs.tsv $V/setup/jobs.done $ID $PASSED 2> /dev/null <<'PYEOF'
import sys
tsv, done, bid = sys.argv[1:4]; models = [m for m in sys.argv[4:] if m in ('d256ev3', 'd256sa')]
have = {l.rstrip('\n').split('\t')[1] for l in open(tsv) if l.strip() and len(l.split('\t')) > 1} | {l.strip() for l in open(done) if l.strip()}
add = [('2', f'tfree_{m}_{s}_{bid[:6]}', '20000', f'bash setup/tfree_{bid}_job.sh {m} s{s} {{G}}')
       for s in ('42', '1337', '2024') for m in models]
new = [r for r in add if r[1] not in have]
if new:
    with open(tsv, 'rb+') as f:
        f.seek(0, 2)
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b'\n':
                f.write(b'\n')
        f.write(''.join('\t'.join(r) + '\n' for r in new).encode())
print(f'queued {len(new)} of {len(add)} full runs (priority 2, need 20000 MiB each)')
PYEOF
)
q=$(echo "$q" | tail -n 1 | cut -c1-200)
note "PASS $(date -u +%FT%H:%MZ) for$PASSED: ${q:-queueing did not run}"
case "$q" in "queued 0 "*|"") note "no new run queued: the watcher is not started";;
*) SEC=""; case " $PASSED " in *" d256sa "*) SEC=d256sa;; esac
   echo "$SEC" > $L/add_1114/tfree_${ID}_sec.txt      # read by tfree_post.sh, also when it is started again by hand
   (cd $V; exec setsid nohup bash $K/tfree_post.sh > /dev/null 2>&1 < /dev/null) > /dev/null 2>&1 &
   note "watcher tfree_post.sh started (CPU; secondary generator: ${SEC:-none}); the result goes to add1115_tfree2_${ID}_result.txt";;
esac
