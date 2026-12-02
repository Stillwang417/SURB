#!/usr/bin/env python3
"""Innovation-2 table (10-23): one set of measures for every generator variant,
validation only, aggregates only, CPU. Variants (greedy reports, three seeds): deployed; d256 (deployed adapter + 1 epoch, no
evidence, no hinge); d256cf (hinge only); d256ev3 (evidence only); d256evcf3 (evidence + hinge with size-matched negatives, the
final generator); d256evcf3r (random negatives); d256evcf3nb (no BI-RADS in the evidence line); d256ev3sa / d256sa (Words or
Vision swapped-record augmentation with / without evidence) when present. Per variant: esd_lib kappa under the own record, no
record, another patient's record, a blank frame and another patient's frame; 4a+ sensitivity / specificity with the own record;
TPR, its no-record share and the excess TPR (rb_extra.py); flips vs the own record; 4a+ calls on the blank frame. Paired patient
bootstrap (2000) of variant - d256evcf3 for excess TPR, flips, sensitivity. Usage: rb_ablate.py"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard as EG
import esd_lib as X
import esd_gpu as GG

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); MOTIV = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv'))
SEEDS = ('s42', 's1337', 's2024'); LV = ['2', '3', '4a', '4b', '4c', '5']; REPS = 2000
CONDS = ('none', 'nometa', 'swap', 'metaonly', 'imgswap')
VARIANTS = ('deployed', 'd256', 'd256cf', 'd256ev3', 'd256evcf3', 'd256evcf3r', 'd256evcf3nb', 'd256ev3sa', 'd256sa')
import os     # 11-07: RB_EXTRA_VARIANTS='m1 m2' adds generator rows (the shortcut-uncertainty arms); unset: as before
VARIANTS += tuple(v for v in os.environ.get('RB_EXTRA_VARIANTS', '').split() if v not in VARIANTS)


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def main():
    ctx = EG.Ctx(); va = {str(r['sample_id']): r for r in ctx.va}; ref = {i: X.parse(r['reference_report']) for i, r in va.items()}
    y = {i: EG.lab(r) for i, r in va.items()}
    meta = lambda p: (lambda m: m.group(0) if m else '')(GG.META_RE.search(p or ''))
    own = {}
    for i, r in jl(MOTIV / 'val_none.jsonl').items():
        own.setdefault(meta(r['prompt']), []).append(i)
    donor = {}
    for i, r in jl(MOTIV / 'val_swap.jsonl').items():
        c = [s for s in own.get(meta(r['prompt']), []) if s != i]
        if len(c) == 1:
            donor[i] = c[0]
    P = {}   # variant -> seed -> cond -> {sid: (class, parsed report)}
    for v in VARIANTS:
        for s in SEEDS:
            for c in CONDS:
                f = MOTIV / f'gen_{c}_{s}.jsonl' if v == 'deployed' else TR / f'{v}_{s}' / 'eval' / f'gen_{c}.jsonl'
                if f.exists() and f.stat().st_size > 0:
                    P.setdefault(v, {}).setdefault(s, {})[c] = {i: (lambda g: (lv(g.get('birads')), g))(X.parse(r.get('generated_report', ''))) for i, r in jl(f).items() if i in va}
    sids = sorted(va); pid = {i: str(va[i].get('patient_id') or i) for i in sids}; up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]
    full = lambda v: v in P and all(s in P[v] and all(c in P[v][s] for c in ('none', 'nometa', 'swap')) for s in SEEDS)

    def kappa(v, s, c):
        G = P[v][s].get(c)
        return X.metrics({i: (G[i][1], ref[i]) for i in G}, list(G))['kappa'] if G else np.nan

    def share(v, s, c, ids, which='donor'):
        G = P[v][s].get(c, {})
        w = [G[i][0] == (y[donor[i]] if which == 'donor' else y[i]) for i in ids
             if i in G and i in donor and y[i] is not None and y.get(donor[i]) is not None and y[donor[i]] != y[i]]
        return float(np.mean(w)) if w else np.nan

    def flips(v, s, c, ids):
        G, O = P[v][s].get(c, {}), P[v][s].get('none', {})
        w = [G[i][0] != O[i][0] for i in ids if i in G and i in O and G[i][0] >= 0 and O[i][0] >= 0]
        return float(np.mean(w)) if w else np.nan

    def sens(v, s, ids, pos=True):
        G = P[v][s].get('none', {})
        w = [(G[i][0] >= 2) == pos for i in ids if i in G and G[i][0] >= 0 and y[i] is not None and (y[i] >= 2) == pos]
        return float(np.mean(w)) if w else np.nan

    def calls(v, s):
        G = P[v][s].get('metaonly', {}); w = [G[i][0] >= 2 for i in G if G[i][0] >= 0]
        return float(np.mean(w)) if w else np.nan
    avg = lambda fn: float(np.nanmean([fn(s) for s in SEEDS]))
    exc = lambda v: (lambda s, ids: share(v, s, 'swap', ids) - share(v, s, 'nometa', ids))

    def ci(fa, fb):
        pt = float(np.nanmean([fa(s, sids) - fb(s, sids) for s in SEEDS]))
        bs = np.array([np.nanmean([fa(s, b) - fb(s, b) for s in SEEDS]) for b in boots])
        return f'{100 * pt:+.1f} [{100 * np.nanpercentile(bs, 2.5):+.1f}, {100 * np.nanpercentile(bs, 97.5):+.1f}]'
    print('[abl] three-seed means; kappa = esd_lib over 447 cases; shares in %; CI = paired patient bootstrap of variant - d256evcf3 (pts)', flush=True)
    for v in VARIANTS:
        if not full(v):
            print(f'[abl {v}] incomplete: seeds {sorted(P.get(v, {}))}', flush=True); continue
        k = {c: avg(lambda s: kappa(v, s, c)) for c in CONDS}
        line = (f'[abl {v}] kappa own {k["none"]:.3f} none {k["nometa"]:.3f} swap {k["swap"]:.3f} blank {k["metaonly"]:.3f} other-image {k["imgswap"]:.3f} | '
                f'sens {100 * avg(lambda s: sens(v, s, sids)):.1f} spec {100 * avg(lambda s: sens(v, s, sids, False)):.1f} | '
                f'TPR {100 * avg(lambda s: share(v, s, "swap", sids)):.1f} no-record {100 * avg(lambda s: share(v, s, "nometa", sids)):.1f} | '
                f'flips swap {100 * avg(lambda s: flips(v, s, "swap", sids)):.1f} none {100 * avg(lambda s: flips(v, s, "nometa", sids)):.1f} | '
                f'blank 4a+ calls {100 * avg(lambda s: calls(v, s)):.1f}')
        if v != 'd256evcf3' and full('d256evcf3'):
            line += (f' || vs final: excess TPR {ci(exc(v), exc("d256evcf3"))} | flips swap {ci(lambda s, ids: flips(v, s, "swap", ids), lambda s, ids: flips("d256evcf3", s, "swap", ids))}'
                     f' | sens {ci(lambda s, ids: sens(v, s, ids), lambda s, ids: sens("d256evcf3", s, ids))}')
        else:
            line += f' || excess TPR (swap - no record) {ci(exc(v), lambda s, ids: 0.0)}'
        print(line, flush=True)
    print('[abl] finished', flush=True)


if __name__ == '__main__':
    main()
