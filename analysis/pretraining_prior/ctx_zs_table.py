#!/usr/bin/env python3
"""Validation only. Table for the zero-shot context probe. Per backend and condition: quadratic-weighted kappa of the argmax class
against the reference (classes 2, 3, 4a, 4b, 4c, 5), share of argmax changes and mean shift of the expected class index E against
the condition's reference point (none for metadata conditions; ownsize for the scaled sizes sc025..sc400, which carry the own size
only). Size sensitivity: least-squares slope (through 0 at x1) of the mean shift against ln(area factor); the same slope for the
deployed adapters from their decoded reports (gen_<cond>_<seed>.jsonl, argmax index). Swap: share of non-zero shifts whose sign
follows ln(donor area / own area) among pairs differing by more than x1.5. The deployed s42 kappa under own metadata is recomputed
as a check against motiv_table (0.608).
Usage: ctx_zs_table.py DIR"""
import glob, json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X

D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
CLS = ['2', '3', '4a', '4b', '4c', '5']; SC = {'sc025': 0.25, 'sc050': 0.5, 'sc080': 0.8, 'sc125': 1.25, 'sc200': 2.0, 'sc400': 4.0}
ORDER = ['none', 'nometa', 'allna', 'ownsize', 'nosize', 'f_size', 'swap'] + list(SC)


def cls(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return CLS.index(s) if s in CLS else None


def qwk(y, p, k=6):
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def area(block):
    m = re.search(r'大小：([^；;。]*)', block or '')
    if not m:
        return None
    z = [float(v) for v in re.findall(r'\d+(?:\.\d+)?', m.group(1))[:2]]; k = 0.1 if 'mm' in m.group(1).lower() else 1.0
    return z[0] * z[1] * k * k if len(z) == 2 and min(z) > 0 else None


def slope(pts):
    x = np.array([math.log(f) for f, _ in pts]); y = np.array([v for _, v in pts])
    return float((x * y).sum() / (x * x).sum()) if len(pts) >= 3 else float('nan')


def main(d):
    d = Path(d)
    rows = {Path(p).stem[6:]: {json.loads(l)['sample_id']: json.loads(l) for l in open(p, encoding='utf-8') if l.strip()} for p in glob.glob(f'{d}/ctxzs_*.jsonl')}
    gt = {i: r['gt'] for i, r in rows['none'].items() if r['gt'] is not None}
    g = {str(json.loads(l)['sample_id']): json.loads(l) for l in open(f'{D}/gen_none_s42.jsonl', encoding='utf-8') if l.strip()}
    yp = [(gt[i], cls(X.parse(r['generated_report']).get('birads'))) for i, r in g.items() if i in gt]
    yp = [(a, b) for a, b in yp if b is not None]
    print(f'[check] deployed s42 own metadata: kappa {qwk(*zip(*yp)):.3f} on {len(yp)} cases (motiv_table 0.608); reference classes {np.bincount([v for v in gt.values()], minlength=6).tolist()}')
    for be in ('hulu', 'qwen38'):
        Q = {}
        for p in glob.glob(f'{d}/{be}/zs_{be}_*.jsonl'):
            c = Path(p).stem[len(f'zs_{be}_'):]
            Q[c] = {json.loads(l)['sample_id']: np.array(json.loads(l)['q6']) for l in open(p, encoding='utf-8') if l.strip()}
        if 'none' not in Q:
            continue
        E = {c: {i: float((q * np.arange(6)).sum()) for i, q in v.items()} for c, v in Q.items()}
        A = {c: {i: int(q.argmax()) for i, q in v.items()} for c, v in Q.items()}
        pts = []
        for c in sorted(Q, key=lambda c: (ORDER.index(c) if c in ORDER else 99, c)):
            ref = 'ownsize' if c in SC else 'none'
            ids = sorted(i for i in Q[c] if i in gt and i in Q.get(ref, {}))
            if not ids:
                continue
            k = qwk([gt[i] for i in ids], [A[c][i] for i in ids]); dE = np.mean([E[c][i] - E[ref][i] for i in ids])
            fl = np.mean([A[c][i] != A[ref][i] for i in ids]); mE = np.mean([E[c][i] for i in ids])
            extra = ''
            if c == 'swap':
                pr = [(math.log(area(rows['swap'][i]['block']) / area(rows['none'][i]['block'])), E[c][i] - E['none'][i]) for i in ids
                      if area(rows['swap'][i]['block']) and area(rows['none'][i]['block'])]
                pr = [(lr, de) for lr, de in pr if abs(lr) > math.log(1.5) and abs(de) > 1e-3]
                if pr:
                    extra = f' | sign follows donor {np.mean([np.sign(lr) == np.sign(de) for lr, de in pr]):.2f} (n={len(pr)}), corr {np.corrcoef(*zip(*pr))[0, 1]:+.2f}'
            if c in SC:
                pts.append((SC[c], dE))
            print(f'{be:6s} {c:8s} n={len(ids)} kappa {k:.3f} E {mE:.2f} | vs {ref}: argmax changed {100 * fl:.1f}% dE {dE:+.3f}{extra}')
        if pts:
            print(f'{be:6s} size sensitivity: dE per e-fold area {slope(pts):+.3f} (points {", ".join(f"x{f:g} {v:+.3f}" for f, v in sorted(pts))})')
    for s in ('s42', 's1337', 's2024'):
        base = f'{D}/gen_ownsize_{s}.jsonl'
        if not Path(base).exists():
            continue
        b = {str(json.loads(l)['sample_id']): cls(X.parse(json.loads(l)['generated_report']).get('birads')) for l in open(base, encoding='utf-8') if l.strip()}
        pts = []
        for c, f in SC.items():
            p = Path(f'{D}/gen_{c}_{s}.jsonl')
            if p.exists() and p.stat().st_size:
                v = {str(json.loads(l)['sample_id']): cls(X.parse(json.loads(l)['generated_report']).get('birads')) for l in open(p, encoding='utf-8') if l.strip()}
                dd = [v[i] - b[i] for i in v if i in b and v[i] is not None and b[i] is not None]
                pts.append((f, float(np.mean(dd))))
        if pts:
            print(f'deployed {s} size sensitivity: d(argmax) per e-fold area {slope(pts):+.3f} (points {", ".join(f"x{f:g} {v:+.3f}" for f, v in sorted(pts))})')


if __name__ == '__main__':
    main(sys.argv[1])
