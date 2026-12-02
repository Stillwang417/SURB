#!/usr/bin/env python3
"""Audit of the necessity negatives (10-27, innovation 1). Training rows only, CPU, aggregates only.
For the record-matched sampler (esd_eyes.negatives, mode size), the same sampler with the benign/4a+ balanced hinge weights
(EYES_CFBAL=bh) and the random sampler (any other patient's frame), averaged over the uniform draw: the negative's BI-RADS group
given the positive's group, how often the two share the exact category or all 7 descriptors (possible false negatives), how many
descriptors differ, how far apart the recorded sizes are, and which way the hinge pushes (a benign report pushed down on a 4a+
frame, or a 4a+ report pushed down on a benign frame)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_eyes as EE
from esd_lc import meta_ab
from esd_ef import split_prompt
T0 = EE.T0
KEYS = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo')
G = ('benign', 'hi', 'other')
rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
rows = [r for r in rows if r.get('image_path') and Path(EE.img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
n = len(rows); par = [T0.X.parse(r['reference_report']) for r in rows]
cat = [str(p.get('birads')) for p in par]; grp = [EE._grp(r) for r in rows]
desc = [tuple(str(p.get(k)) for k in KEYS) for p in par]; pid = [str(r['patient_id']) for r in rows]
la = np.array([(lambda a: np.log(a[0] * a[1]) if a else np.nan)(meta_ab(split_prompt(r['input_prompt'])[1])) for r in rows])


def summarise(name, cands, wfun=None):
    M = defaultdict(float); tot = same_cat = same_desc = same_grp = 0.0; ndiff = Counter(); push = Counter(); npos = Counter(); dsz = []
    for i, js in cands.items():
        npos[grp[i]] += 1
        for j in js:
            w = (1.0 if wfun is None else wfun(i, j)) / len(js); tot += w
            M[(grp[i], grp[j])] += w; same_cat += w * (cat[j] == cat[i]); same_desc += w * (desc[j] == desc[i]); same_grp += w * (grp[j] == grp[i])
            ndiff[sum(a != b for a, b in zip(desc[i], desc[j]))] += w
            key = ('benign report pushed down on a 4a+ frame' if grp[i] == 'benign' and grp[j] == 'hi' else
                   '4a+ report pushed down on a benign frame' if grp[i] == 'hi' and grp[j] == 'benign' else
                   'same group' if grp[i] == grp[j] else 'other')
            push[key] += w
        if np.isfinite(la[i]):
            d = np.abs(la[js] - la[i]); d = d[np.isfinite(d)]
            if len(d):
                dsz.append(float(np.median(d)))
    print(f'[neg {name}] positives with a negative {len(cands)} of {n} (' + ', '.join(f'{g} {npos[g]}' for g in G) + ')')
    for g in G:
        s = sum(M[(g, h)] for h in G)
        if s:
            print(f'[neg {name}]   positive {g}: negative group ' + ', '.join(f'{h} {100 * M[(g, h)] / s:.1f}%' for h in G))
    print(f'[neg {name}] same BI-RADS group {100 * same_grp / tot:.1f}% | same exact category {100 * same_cat / tot:.1f}% | same 7 descriptors {100 * same_desc / tot:.1f}%')
    print(f'[neg {name}] descriptors differing (share of draws) ' + ', '.join(f'{d}:{100 * ndiff[d] / tot:.1f}%' for d in sorted(ndiff)))
    print(f'[neg {name}] hinge direction (share of hinge weight) ' + ', '.join(f'{k} {100 * v / tot:.1f}%' for k, v in push.most_common()))
    if dsz:
        print(f'[neg {name}] |log area difference|, median over positives of the median over candidates {np.median(dsz):.3f} (n={len(dsz)})')


NEG = EE.negatives(rows, 'size')
summarise('matched', NEG)
summarise('matched, bh-weighted', NEG, EE.cf_balance(rows, NEG, 'bh'))
summarise('matched, dir-weighted', NEG, EE.cf_balance(rows, NEG, 'dir'))
summarise('random', {i: [j for j in range(n) if pid[j] != pid[i]] for i in range(n)})
print('[neg data] rows', n, '| with a recorded size', int(np.isfinite(la).sum()), '| categories', dict(sorted(Counter(cat).items())))
