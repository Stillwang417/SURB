#!/usr/bin/env python3
"""Paired comparison of glasses runs on the external sets (public data; aggregates only).
Usage: [PART=dev] eyes_extern_cmp.py REF_DIR[,REF_DIR...] RUN_DIR[,RUN_DIR...] [...]   (PART picks extern_<set>_<PART>.npz)
Each comma group (seeds of one configuration) is averaged; its difference from the reference group is bootstrapped over patients,
paired (the same resampled patients for every run). The seed spread of the reference group is printed beside it, because the
patient bootstrap does not contain seed noise."""
import os, sys
from pathlib import Path
import numpy as np


def rankdata(s):
    """ranks 1..n with ties averaged (numpy only)"""
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); cum = np.cumsum(cnt)
    return ((cum - cnt + 1 + cum) / 2)[inv]

B = 2000
MET = {'breast': {'post_any': lambda d: (d['y_any'], 1 - d['post'][:, 0], d['y_any'] >= 0),
                  'shadowing': lambda d: (d['y_sh'], d['post'][:, 1], d['y_sh'] >= 0),
                  'enhancement': lambda d: (d['y_en'], d['post'][:, 2], d['y_en'] >= 0),
                  'post_room>=0.15': lambda d: (d['y_any'], 1 - d['post'][:, 0], (d['y_any'] >= 0) & (d['room'] >= 0.15)),
                  'malignancy': lambda d: (d['malig'], d['pb'][:, 2:].sum(1), d['malig'] >= 0)},
       'busbra': {'malignancy': lambda d: (d['malig'], d['pb'][:, 2:].sum(1), d['malig'] >= 0)}}


def auc(y, s, ix):
    y, s = y[ix], s[ix]; npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)     # Mann-Whitney with tied ranks averaged


def main():
    groups = [[Path(p) for p in g.split(',') if p] for g in sys.argv[1:]]
    rng = np.random.default_rng(0); part = os.environ.get('PART', ''); sfx = f'_{part}' if part else ''
    for name, mets in MET.items():
        if part == 'dev' and name == 'busbra':
            continue       # BUS-BRA is not read during development
        runs = [[np.load(p / f'extern_{name}{sfx}.npz') for p in g if (p / f'extern_{name}{sfx}.npz').exists()] for g in groups]
        if not runs[0] or not any(runs[1:]):
            print(f'[cmp {name}] missing reference or test runs'); continue
        pid = runs[0][0]['pid']; uniq, inv = np.unique(pid, return_inverse=True); members = [np.nonzero(inv == u)[0] for u in range(len(uniq))]
        boots = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(B)]
        for m, f in mets.items():
            per = []
            for g in runs:
                vals = []
                for d in g:
                    assert np.array_equal(d['pid'], pid), 'row order differs between runs'
                    y, s, ok = f(d); vals.append((y, s, ok))
                per.append(vals)
            def gmean(vals, ix):
                return np.nanmean([auc(y, s, ix[ok[ix]]) for y, s, ok in vals]) if vals else np.nan
            full = np.arange(len(pid)); ref_each = [auc(y, s, full[ok]) for y, s, ok in per[0]]
            ref = gmean(per[0], full); y0, _, ok0 = per[0][0]
            head = f'[cmp {name}{sfx.replace("_", "/")} {m} (+{int(y0[ok0].sum())}/{int(ok0.sum())})] ref {ref:.3f} ({min(ref_each):.3f}-{max(ref_each):.3f}, n {len(ref_each)})'
            parts = []
            for g, vals in zip(groups[1:], per[1:]):
                if not vals:
                    continue
                est = gmean(vals, full); bs = np.array([gmean(vals, ix) - gmean(per[0], ix) for ix in boots])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]); tag = g[0].name.replace('glasses_', '')
                parts.append(f'{tag}(n {len(vals)}) {est:.3f} d {est - ref:+.3f} [{lo:+.3f},{hi:+.3f}]')
            print(head + ' | ' + ' | '.join(parts), flush=True)


if __name__ == '__main__':
    main()
