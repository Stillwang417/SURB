#!/usr/bin/env python3
"""Score the motivating cells of one adapter (validation only, aggregates only).
Per cell: kappa / sens4a / desc (esd_lib.metrics) and the share of BI-RADS changed against own metadata + real image.
Image reliance: kappa(own) - kappa(own metadata + blank image), kappa(own) - kappa(own metadata + another patient's image).
Descriptors (own and no-metadata cells): agreement with the radiologist, macro-F1 and F1 of the rare class; vascularity also on
colour-Doppler frames only, where it can be seen. Usage: eyes_score.py EVAL_DIR NAME SEED"""
import json, os, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
from esd_s2 import img_path

O, M, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
jl = lambda p: {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
_rp = (__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{seed}/decode_val/full_test_predictions.jsonl')
orig = jl(_rp if Path(_rp).exists() else _rp.replace(f'/{seed}/', '/s42/'))   # 11-02: new seeds take s42's references (seed-independent)
ref = {i: X.parse(orig[i]['reference_report']) for i in orig}
EXTRA = tuple(c for c in os.environ.get('EYES_EXTRA', '').split() if c != 'none')   # extra record conditions (eyes_job.sh EYES_CONDS)
CELLS = ('none',) + EXTRA if EXTRA else ('none', 'swap', 'nometa', 'metaonly', 'imgswap')
LV = ['2', '3', '4a', '4b', '4c', '5']
lv = lambda b: (lambda s: LV.index(s) if s in LV else None)(re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower()))
G = {c: {i: X.parse(r['generated_report']) for i, r in jl(O / f'gen_{c}.jsonl').items() if i in ref}
     for c in CELLS if (O / f'gen_{c}.jsonl').exists()}
own = G.get('none', {}); K = {}
for c, g in G.items():
    ids = sorted(g) if c == 'none' else sorted(i for i in g if i in own)
    m = X.metrics({i: (g[i], ref[i]) for i in ids}, ids); K[c] = m['kappa']
    ch = np.mean([g[i].get('birads') != own[i].get('birads') for i in ids]) if c != 'none' else 0.0
    ud = ''
    if EXTRA and c != 'none':   # direction of the moves against own metadata, on cases where both levels parse
        pr = [(lv(own[i].get('birads')), lv(g[i].get('birads'))) for i in ids]; pr = [(a, b) for a, b in pr if a is not None and b is not None]
        ud = (f" (up {100 * np.mean([b > a for a, b in pr]):.1f}%, down {100 * np.mean([b < a for a, b in pr]):.1f}%, "
              f"4a+ calls {100 * np.mean([b >= 2 for a, b in pr]):.1f}% vs own {100 * np.mean([a >= 2 for a, b in pr]):.1f}%)")
    print(f"[{M} {seed}] {c:8s} n={len(ids)} kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f} | BI-RADS changed vs own {100 * ch:.1f}%{ud}")
if EXTRA:
    sys.exit(0)
if all(c in K for c in ('none', 'metaonly', 'imgswap', 'nometa', 'swap')):
    print(f"[{M} {seed}] image reliance: own-blank {K['none'] - K['metaonly']:+.3f}, own-other-image {K['none'] - K['imgswap']:+.3f}; "
          f"no-metadata {K['nometa']:.3f}; swapped metadata {K['swap']:.3f}")
POS = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减', 'vascularity': '有', 'echo': '无回声'}
cache = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/colour_val.json')); cache.parent.mkdir(parents=True, exist_ok=True)
if cache.exists():
    colour = json.load(open(cache))
else:
    colour = {}
    for i, r in orig.items():
        try:
            a = np.asarray(Image.open(img_path(r['image_path'])).convert('RGB')).astype(np.int16)
            colour[i] = float(((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])) > 30).mean())
        except Exception:
            pass
    json.dump(colour, open(cache, 'w'))


def f1s(S, k, keep=None):
    ids = [i for i in ref if ref[i].get(k) not in (None, '', []) and i in S and S[i].get(k) not in (None, '', []) and (keep is None or keep(i))]
    if len(ids) < 20:
        return float('nan'), float('nan'), len(ids)
    y = [str(ref[i][k]) for i in ids]; p = [str(S[i][k]) for i in ids]; out = {}
    for c in sorted(set(y)):
        tp = sum(a == c and b == c for a, b in zip(y, p)); fp = sum(a != c and b == c for a, b in zip(y, p)); fn = sum(a == c and b != c for a, b in zip(y, p))
        out[c] = 2 * tp / max(2 * tp + fp + fn, 1)
    return float(np.mean(list(out.values()))), out.get(POS[k], float('nan')), sum(a == POS[k] for a in y)


for c in ('none', 'nometa'):
    if c not in G:
        continue
    row = []
    for k in POS:
        mf, pf, npos = f1s(G[c], k)
        row.append(f"{k} {mf:.2f}/{pf:.2f}(n+{npos})")
    mf, pf, npos = f1s(G[c], 'vascularity', keep=lambda i: colour.get(i, 0) > 0.005)
    row.append(f"vasc@colour {mf:.2f}/{pf:.2f}(n+{npos})")
    print(f"[{M} {seed}] descriptors {c} macroF1/rareF1: " + ' '.join(row))
