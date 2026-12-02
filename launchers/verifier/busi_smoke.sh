#!/bin/bash
# busi_smoke.sh: CPU check of the BUSI + UNED rows (counts per head, one dataset item) and the zero-shot physics statistic against
# the UNED posterior votes; on success queue the BUS-BRA + BUSI glasses (with and without physics in the trunk), 3 seeds each.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python
cd $V/mm_uncbirads
env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 timeout 1200 $PY - > $L/busi_smoke.out 2>&1 <<'PYS'
import argparse, sys
import numpy as np
from collections import Counter
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes as E
import eyes_train as ET
from sklearn.metrics import roc_auc_score
rows = ET.busi_rows()
print('[busi rows]', len(rows), '| labelled per head', {h: sum(r['y'][h] >= 0 for r in rows) for h in ET.UCOL})
print('[busi labels] posterior', dict(Counter(r['y']['posterior'] for r in rows)), '| echo', dict(Counter(r['y']['echo'] for r in rows)), '| birads', dict(Counter(r['y']['birads'] for r in rows)))
F = []
for r in rows:
    im = E.rgb(r['img']); F.append(ET.phys_feats(im, E.lesion_box(im, r['box'])))
F = np.array(F); yp = np.array([r['y']['posterior'] for r in rows]); ok = (yp >= 0) & (F[:, 2] > 0)
for name, cls, sign in (('enhancement', 2, 1), ('shadowing', 1, -1)):
    y = (yp[ok] == cls).astype(int)
    print(f'[busi zero-shot physics] {name} +{y.sum()}/{len(y)} AUROC {roc_auc_score(y, sign * F[ok, 1]):.3f} | median z: {name} {np.median(F[ok][y == 1, 1]) * 4:+.2f} others {np.median(F[ok][y == 0, 1]) * 4:+.2f}')
a = argparse.Namespace(fixar=1, frame_max=720, views='frame,fovea,acoustic', tgc=0.0)
x = ET.DS(rows[:3], {}, a, True)[0]
print('[busi item] views', len(x['views']), [tuple(v[0].shape) for v in x['views']], '| y', {k: v for k, v in x['y'].items() if k != 'size'}, '| phys', np.round(x['phys'], 3).tolist())
print('[busi smoke] ok')
PYS
grep -E "^\[busi|Error" $L/busi_smoke.out | head -8 | cut -c1-400 > $ST/eyes_busi_smoke.txt
if grep -qF "[busi smoke] ok" $L/busi_smoke.out; then
  $PY - >> $ST/eyes_busi_smoke.txt 2>&1 <<'PYQ'
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
F = '--views frame,fovea,acoustic --rel 1 --lex 1 --la 1 --busbra 1 --busi 1'
add = []
for s in ('42', '1337', '2024'):
    sd = '' if s == '42' else f' --seed {s}'; tg = '' if s == '42' else f'_s{s}'
    add.append(['0', f'glasses_gbb_{s}', '34000', f'bash setup/beam_job.sh gbb{tg} {{G}} {F}{sd}'])
    add.append(['1', f'glasses_gbbP_{s}', '34000', f'bash setup/beam_job.sh gbbP{tg} {{G}} {F} --phys 2{sd}'])
rows += [a for a in add if a[1] not in have]
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
done = open((__import__('os').environ['SURB_ROOT'] + '/setup/jobs.done')).read().split()
print('[queued] ' + ' '.join(r[0] + ':' + r[1] for r in sorted(rows, key=lambda r: (int(r[0]), r[1])) if r[1] not in done))
PYQ
else
  echo "[busi smoke] FAILED: nothing queued" >> $ST/eyes_busi_smoke.txt
fi
