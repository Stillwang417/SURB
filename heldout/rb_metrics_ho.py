#!/usr/bin/env python3
"""Context-robustness metrics in the field's standard form (validation only, aggregates only; CPU). Models: the deployed report
generator, the evidence + necessity generator (d256evcf3, greedy reports), the licensed chain (lce, argmax of its BI-RADS
distribution) and the chain with the CCD-style fusion (beta 0.5, as lce_score.py fuse=0.5); three seeds each; 447 validation
cases. Per record condition: esd_lib kappa (the scale of every earlier number); six-class accuracy; accuracy normalised by the
own-record accuracy (Words or Vision, CVPR 2025); flips against the own-record decision.
Swapped record (another patient's full record): the donor is identified by its unique metadata block (401 of 447 cases);
TPR = on cases whose donor BI-RADS differs from their own, the share of outputs equal to the donor's BI-RADS (text preference),
with the share still equal to their own; switch-to-misleading (MC-CXR) = among outputs that the swap changed, the share equal to
the donor's BI-RADS. Size x0.5 / x2: share of changes in the size's direction. Image reliance: kappa drop and 4a+ call rate with
a blank image, and kappa drop with another patient's image (not decoded for the chain).
Paired patient bootstrap (2000 replicates, per-seed values averaged inside each) for chain - generator, generator - deployed and
fused chain - generator. The chain rows use the argmax of their (fused) distribution or, with the argument final, the argmin
expected quadratic cost inside the glasses' guardrail set S_alpha (alpha 0.1, q from the pooled held-out training folds, as
lce_score.py). Excess TPR (10-22, rb_extra.py): TPR minus the share of no-record outputs equal to the donor's BI-RADS on the
same cases. Usage: rb_metrics.py [final]"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG
import lce_pre_ho as LP
import esd_lib as X
import esd_gpu as GG

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); MOTIV = Path(__import__('os').environ.get('HO_MOTIV', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')))
SEEDS = ('s42', 's1337', 's2024'); LV = ['2', '3', '4a', '4b', '4c', '5']
CONDS = ('none', 'nometa', 'swap', 'f_size', 'sc050', 'sc200', 'agep20', 'agem20', 'metaonly', 'imgswap')
CH = {'own': 'none', 'empty': 'nometa', 'swap': 'swap', 'f_size': 'f_size', 'sc050': 'sc050', 'sc200': 'sc200', 'agep20': 'agep20', 'agem20': 'agem20'}
BETA, REPS = 0.5, 2000
RULE = sys.argv[1] if len(sys.argv) > 1 else 'argmax'


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def main():
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va}; ref = {i: X.parse(r['reference_report']) for i, r in va.items()}
    y = {i: EG.lab(r) for i, r in va.items()}
    blank = next(json.loads(l) for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl'), encoding='utf-8') if '"blank"' in l)
    pb = np.clip(np.asarray(blank['bi'], float), 1e-6, 1); pb /= pb.sum()
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    qhat = EG.conformal_q(st[np.arange(len(yt)), yt], 0.1)

    def pick(v, pg):
        if RULE != 'final':
            return int(np.asarray(v).argmax())
        pg = np.asarray(pg, float)[None]
        return int(EG.decide(np.asarray(v, float)[None], EG.guard_sets(EG.nested_scores(pg), qhat, pg))[0])
    # donors of the swapped records (unique metadata block)
    meta = lambda p: (lambda m: m.group(0) if m else '')(GG.META_RE.search(p or ''))
    own = {}
    for i, r in jl(MOTIV / 'val_none.jsonl').items():
        own.setdefault(meta(r['prompt']), []).append(i)
    donor = {}
    for i, r in jl(MOTIV / 'val_swap.jsonl').items():
        c = [s for s in own.get(meta(r['prompt']), []) if s != i]
        if len(c) == 1:
            donor[i] = c[0]
    # predictions: model -> seed -> cond -> {sid: (class index or -1, parsed report for esd_lib)}
    P = {m: {s: {} for s in SEEDS} for m in ('deployed', 'generator', 'chain', 'chain+CCD')}
    for s in SEEDS:
        for c in CONDS:
            for m, f in (('deployed', MOTIV / f'gen_{c}_{s}.jsonl'), ('generator', TR / f'd256evcf3_{s}' / __import__('os').environ.get('HO_EVAL', 'eval') / f'gen_{c}.jsonl')):
                if f.exists():
                    P[m][s][c] = {i: (lambda g: (lv(g.get('birads')), g))(X.parse(r.get('generated_report', ''))) for i, r in jl(f).items() if i in va}
        d = TR / f'lce_{s}' / __import__('os').environ.get('HO_EVAL', 'eval')

        def put(c, sid, q, pg):
            q = np.asarray(q, float)
            bq = np.clip(np.log(np.clip(pg, 1e-6, 1) / ctx.prior), -np.log(10.0), np.log(10.0)); qf = q * np.exp(BETA * bq); qf /= qf.sum()
            for m, v in (('chain', q), ('chain+CCD', qf)):
                k = pick(v, pg); P[m][s].setdefault(c, {})[sid] = (k, dict(ref[sid], birads=LV[k]))
        for p in sorted((d / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid in va and sid in gva:
                for c, q in rec['q6'].items():
                    if c in CH:
                        put(CH[c], sid, q, gva[sid]['pg'])
        for p in sorted((d / 'tf_metaonly').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid in va and 'own' in rec['q6']:
                put('metaonly', sid, rec['q6']['own'], pb)
    sids = sorted(va); pid = {i: str(va[i].get('patient_id') or i) for i in sids}
    up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]

    def kappa(m, s, c):
        G = P[m][s].get(c)
        if not G:
            return np.nan
        ids = [i for i in G]
        return X.metrics({i: (G[i][1], ref[i]) for i in ids}, ids)['kappa']

    def acc(m, s, c, ids):
        G = P[m][s].get(c, {}); v = [G[i][0] == y[i] for i in ids if i in G and y[i] is not None]
        return float(np.mean(v)) if v else np.nan

    def flips(m, s, c, ids):
        G, O = P[m][s].get(c, {}), P[m][s].get('none', {})
        v = [G[i][0] != O[i][0] for i in ids if i in G and i in O and G[i][0] >= 0 and O[i][0] >= 0]
        return float(np.mean(v)) if v else np.nan

    def tpr(m, s, ids, which='donor', cond='swap'):
        G = P[m][s].get(cond, {})
        v = [G[i][0] == (y[donor[i]] if which == 'donor' else y[i]) for i in ids
             if i in G and i in donor and y[i] is not None and y.get(donor[i]) is not None and y[donor[i]] != y[i]]
        return float(np.mean(v)) if v else np.nan

    def switch(m, s, ids):
        G, O = P[m][s].get('swap', {}), P[m][s].get('none', {})
        v = [G[i][0] == y[donor[i]] for i in ids if i in G and i in O and i in donor and y.get(donor[i]) is not None
             and G[i][0] >= 0 and O[i][0] >= 0 and G[i][0] != O[i][0]]
        return float(np.mean(v)) if v else np.nan

    def direction(m, s, c, ids):
        G, O = P[m][s].get(c, {}), P[m][s].get('none', {})
        ch = [(O[i][0], G[i][0]) for i in ids if i in G and i in O and G[i][0] >= 0 and O[i][0] >= 0 and G[i][0] != O[i][0]]
        if not ch:
            return np.nan
        return float(np.mean([(b > a) if c == 'sc200' else (b < a) for a, b in ch]))

    def calls(m, s, c, ids):
        G = P[m][s].get(c, {}); v = [G[i][0] >= 2 for i in ids if i in G and G[i][0] >= 0]
        return float(np.mean(v)) if v else np.nan

    avg = lambda fn: float(np.nanmean([fn(s) for s in SEEDS]))

    def cid(fa, fb):
        pt = float(np.nanmean([fa(s, sids) - fb(s, sids) for s in SEEDS]))
        bs = np.array([np.nanmean([fa(s, b) - fb(s, b) for s in SEEDS]) for b in boots])
        return f'{100 * pt:+.1f} [{100 * np.nanpercentile(bs, 2.5):+.1f}, {100 * np.nanpercentile(bs, 97.5):+.1f}] pts'
    for m in P:
        print(f'[rb {m}] (3 seeds; chain rule {RULE}; esd_lib kappa | 6-class acc | acc / own acc | flips vs own)', flush=True)
        for c in CONDS:
            if not any(c in P[m][s] for s in SEEDS):
                continue
            k = avg(lambda s: kappa(m, s, c)); a = avg(lambda s: acc(m, s, c, sids)); a0 = avg(lambda s: acc(m, s, 'none', sids))
            extra = ''
            if c == 'swap':
                extra = (f' | TPR (follows the donor) {100 * avg(lambda s: tpr(m, s, sids)):.1f}% | keeps own label {100 * avg(lambda s: tpr(m, s, sids, "own")):.1f}%'
                         f' | switch-to-misleading {100 * avg(lambda s: switch(m, s, sids)):.1f}%'
                         f' | TPR with no record {100 * avg(lambda s: tpr(m, s, sids, cond="nometa")):.1f}%'
                         f' | excess TPR {cid(lambda s, ids: tpr(m, s, ids), lambda s, ids: tpr(m, s, ids, cond="nometa"))}')
            elif c in ('sc050', 'sc200'):
                extra = f' | changes in the size direction {100 * avg(lambda s: direction(m, s, c, sids)):.0f}%'
            elif c == 'metaonly':
                extra = f' | blank image: 4a+ calls {100 * avg(lambda s: calls(m, s, c, sids)):.1f}%'
            fl = '' if c == 'none' else f' | flips {100 * avg(lambda s: flips(m, s, c, sids)):.1f}%'
            print(f'[rb {m}] {c:8s} kappa {k:.3f} | acc {a:.3f} | norm {a / a0:.3f}{fl}{extra}', flush=True)
        kd = avg(lambda s: kappa(m, s, 'none') - kappa(m, s, 'metaonly')) if any('metaonly' in P[m][s] for s in SEEDS) else np.nan
        ki = avg(lambda s: kappa(m, s, 'none') - kappa(m, s, 'imgswap')) if any('imgswap' in P[m][s] for s in SEEDS) else np.nan
        print(f'[rb {m}] image reliance: kappa drop with a blank image {kd:+.3f}; with another patient\'s image {ki:+.3f}', flush=True)

    def ci(fa, fb):
        pt = float(np.nanmean([fa(s, sids) - fb(s, sids) for s in SEEDS]))
        bs = np.array([np.nanmean([fa(s, b) - fb(s, b) for s in SEEDS]) for b in boots])
        return f'{100 * pt:+.1f} [{100 * np.nanpercentile(bs, 2.5):+.1f}, {100 * np.nanpercentile(bs, 97.5):+.1f}] pts'
    for a_, b_ in (('chain', 'generator'), ('generator', 'deployed'), ('chain+CCD', 'generator'), ('chain+CCD', 'chain')):
        print(f'[rb diff {a_} - {b_}] TPR {ci(lambda s, ids: tpr(a_, s, ids), lambda s, ids: tpr(b_, s, ids))} | '
              f'excess TPR {ci(lambda s, ids: tpr(a_, s, ids) - tpr(a_, s, ids, cond="nometa"), lambda s, ids: tpr(b_, s, ids) - tpr(b_, s, ids, cond="nometa"))} | '
              f'switch-to-misleading {ci(lambda s, ids: switch(a_, s, ids), lambda s, ids: switch(b_, s, ids))} | '
              f'flips swap {ci(lambda s, ids: flips(a_, s, "swap", ids), lambda s, ids: flips(b_, s, "swap", ids))} | '
              f'flips no record {ci(lambda s, ids: flips(a_, s, "nometa", ids), lambda s, ids: flips(b_, s, "nometa", ids))} | '
              f'acc own {ci(lambda s, ids: acc(a_, s, "none", ids), lambda s, ids: acc(b_, s, "none", ids))}', flush=True)
    print('[rb] finished', flush=True)


if __name__ == '__main__':
    main()
