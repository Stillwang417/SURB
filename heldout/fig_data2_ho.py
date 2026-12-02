#!/usr/bin/env python3
"""Aggregates for the composite result figures (10-23). Validation only, CPU.
Writes reveal_status/fig_data2.json. Per model and condition: per-seed esd_lib kappa, flips vs own, 4a+ sensitivity/specificity,
41 quantiles (0..100 by 2.5) of the 3-seed-mean bootstrap distribution (2000 patient replicates) of kappa (six-class quadratic
kappa shifted to the esd_lib point) and flips; paired bootstrap two-sided p for key contrasts; excess TPR; per-descriptor
macro-F1 per seed (chain descriptors come from its record-blind findings); dose response per seed; chain verdict shares per
condition; guardrail coverage/size by class and size histogram; CCD beta sweep (final rule); quality-gate statistics quantiles.
Usage: fig_data2.py"""
import json, math, re, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG
import lce_pre_ho as LP
import esd_lib as X
import esd_gpu as GG
from esd_lc import meta_ab
from esd_ef import split_prompt

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); MOTIV = Path(__import__('os').environ.get('HO_MOTIV', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')))
SEEDS = ('s42', 's1337', 's2024'); LV = ['2', '3', '4a', '4b', '4c', '5']; REPS = 2000
DESC = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo')
CONDS = ('none', 'nometa', 'swap', 'metaonly', 'imgswap', 'f_size', 'sc050', 'sc200', 'agep20', 'agem20')
GEN = (('deployed', None), ('one more epoch', 'd256'), ('necessity only', 'd256cf'), ('evidence only', 'd256ev3'), ('generator', 'd256evcf3'),
       ('random negatives', 'd256evcf3r'), ('no category line', 'd256evcf3nb'), ('m0.05', 'd256evcf3m005'), ('m0.2', 'd256evcf3m2'),
       ('w0.5', 'd256evcf3w05'), ('w2', 'd256evcf3w2'), ('qwen', 'xf38'), ('swapaug+evidence', 'd256ev3sa'), ('swapaug', 'd256sa'))
CH = {'own': 'none', 'empty': 'nometa', 'swap': 'swap', 'f_size': 'f_size', 'sc050': 'sc050', 'sc200': 'sc200', 'agep20': 'agep20', 'agem20': 'agem20'}
BINS = [0.0, 0.5, 1.0, 1.5, 2.0, np.inf]; QS = list(np.arange(0, 100.1, 2.5))


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def qwk(a, b, K=6):
    O = np.zeros((K, K)); np.add.at(O, (np.asarray(a, int), np.asarray(b, int)), 1)
    if O.sum() == 0:
        return np.nan
    W = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


def mf1(pairs):
    labs = sorted({r for r, _ in pairs})
    f = []
    for L in labs:
        tp = sum(r == L and p == L for r, p in pairs); fp = sum(r != L and p == L for r, p in pairs); fn = sum(r == L and p != L for r, p in pairs)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else np.nan


def logarea(prompt):
    ab = meta_ab(split_prompt(prompt)[1])
    return math.log(ab[0] * ab[1]) if ab and ab[0] > 0 and ab[1] > 0 else None


def istats(path):
    im = np.asarray(Image.open(path).convert('L').resize((256, 256)), dtype=np.float32); a = im[64:192, 64:192]
    gx = np.abs(np.diff(a, axis=1))[:-1, :]; gy = np.abs(np.diff(a, axis=0))[:, :-1]
    return float(a.std()), float(((gx > 8) | (gy > 8)).mean())


def main():
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va}; ref = {i: X.parse(r['reference_report']) for i, r in va.items()}
    y = {i: EG.lab(r) for i, r in va.items()}; sids = sorted(va)
    pn, ps = jl(MOTIV / 'val_none.jsonl'), jl(MOTIV / 'val_swap.jsonl')
    lr = {i: (lambda a, b: None if a is None or b is None else b - a)(logarea(pn[i]['prompt']), logarea(ps[i]['prompt'])) for i in sids if i in pn and i in ps}
    meta = lambda p: (lambda m: m.group(0) if m else '')(GG.META_RE.search(p or ''))
    own = {}
    for i, r in pn.items():
        own.setdefault(meta(r['prompt']), []).append(i)
    donor = {}
    for i, r in ps.items():
        c = [s for s in own.get(meta(r['prompt']), []) if s != i]
        if len(c) == 1:
            donor[i] = c[0]
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    qhat = EG.conformal_q(st[np.arange(len(yt)), yt], 0.1)
    sets = {i: EG.guard_sets(EG.nested_scores(np.asarray(gva[i]['pg'], float)[None]), qhat, np.asarray(gva[i]['pg'], float)[None]) for i in sids if i in gva}
    P, Dsc, Q, VER = {}, {}, {}, {}   # classes; parsed descriptors; chain distributions; verdicts
    for s in SEEDS:
        for m, d in GEN:
            for c in CONDS:
                f = MOTIV / f'gen_{c}_{s}.jsonl' if d is None else TR / f'{d}_{s}' / __import__('os').environ.get('HO_EVAL', 'eval') / f'gen_{c}.jsonl'
                if f.exists() and f.stat().st_size:
                    rows = {i: X.parse(r.get('generated_report', '')) for i, r in jl(f).items() if i in va}
                    P.setdefault(m, {}).setdefault(s, {})[c] = {i: lv(g.get('birads')) for i, g in rows.items()}
                    Dsc.setdefault(m, {}).setdefault(s, {})[c] = {i: {k: g.get(k) for k in DESC} for i, g in rows.items()}
        d = TR / f'lce_{s}' / __import__('os').environ.get('HO_EVAL', 'eval'); gen = jl(d / 'gen_none.jsonl')
        fd = {i: X.parse(gen[i].get('generated_report') or gen[i].get('findings', '')) for i in gen if i in va}
        for p in sorted((d / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid not in va or sid not in sets:
                continue
            for c, q in rec['q6'].items():
                if c in CH:
                    q = np.asarray(q, float); Q.setdefault(s, {}).setdefault(CH[c], {})[sid] = q / q.sum()
                    VER.setdefault(s, {}).setdefault(CH[c], {})[sid] = rec['verdict'].get(c)
        for m in ('chain', 'chain+CCD'):
            for c in Q[s]:
                Dsc.setdefault(m, {}).setdefault(s, {})[c] = {i: {k: fd.get(i, {}).get(k) for k in DESC} for i in Q[s][c]}
    prior = ctx.prior

    def chain_pred(s, c, beta):
        out = {}
        for i, q in Q[s][c].items():
            b = np.clip(np.log(np.clip(gva[i]['pg'], 1e-6, 1) / prior), -np.log(10.0), np.log(10.0)); v = q * np.exp(beta * b); v /= v.sum()
            out[i] = int(EG.decide(v[None], sets[i])[0])
        return out
    for m, beta in (('chain', 0.0), ('chain+CCD', 0.5)):
        for s in SEEDS:
            for c in Q[s]:
                P.setdefault(m, {}).setdefault(s, {})[c] = chain_pred(s, c, beta)
    pid = {i: str(va[i].get('patient_id') or i) for i in sids}; up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]
    have = lambda m, c: m in P and all(s in P[m] and c in P[m][s] for s in SEEDS)

    def k_lib(m, s, c):
        G = P[m][s][c]; ids = [i for i in G if G[i] >= 0]
        return X.metrics({i: (dict(ref[i], birads=LV[G[i]]), ref[i]) for i in ids}, ids)['kappa']

    def k_q(m, s, c, ids):
        G = P[m][s][c]; pr = [(y[i], G[i]) for i in ids if i in G and G[i] >= 0 and y[i] is not None]
        return qwk([a for a, _ in pr], [b for _, b in pr]) if pr else np.nan

    def fl(m, s, c, ids):
        G, O = P[m][s][c], P[m][s]['none']; w = [G[i] != O[i] for i in ids if i in G and i in O and G[i] >= 0 and O[i] >= 0]
        return float(np.mean(w)) if w else np.nan

    def sens(m, s, c, ids, pos=True):
        G = P[m][s][c]; w = [(G[i] >= 2) == pos for i in ids if i in G and G[i] >= 0 and y[i] is not None and (y[i] >= 2) == pos]
        return float(np.mean(w)) if w else np.nan

    def share(m, s, c, ids):
        G = P[m][s].get(c, {}); w = [G[i] == y[donor[i]] for i in ids if i in G and i in donor and y[i] is not None and y.get(donor[i]) is not None and y[donor[i]] != y[i]]
        return float(np.mean(w)) if w else np.nan
    BS = {}   # (metric, m, c) -> array of bootstrap 3-seed means
    out = {'models': {}, 'p': {}, 'dose': {}, 'verdict': {}, 'coverage': {}, 'beta': {}, 'gate': {}}
    for m in P:
        mo = out['models'][m] = {}
        for c in CONDS:
            if not have(m, c):
                continue
            e = mo[c] = {'kappa_seed': [round(k_lib(m, s, c), 4) for s in SEEDS]}
            pt = float(np.mean(e['kappa_seed'])); q0 = float(np.mean([k_q(m, s, c, sids) for s in SEEDS]))
            bk = np.array([np.nanmean([k_q(m, s, c, b) for s in SEEDS]) for b in boots]) + (pt - q0); BS[('kappa', m, c)] = bk
            e['kappa_q'] = [round(float(v), 4) for v in np.nanpercentile(bk, QS)]
            e['sens_seed'] = [round(sens(m, s, c, sids), 4) for s in SEEDS]; e['spec_seed'] = [round(sens(m, s, c, sids, False), 4) for s in SEEDS]
            BS[('sens', m, c)] = np.array([np.nanmean([sens(m, s, c, b) for s in SEEDS]) for b in boots])
            if c != 'none' and have(m, 'none'):
                e['flips_seed'] = [round(100 * fl(m, s, c, sids), 2) for s in SEEDS]
                bf = np.array([np.nanmean([fl(m, s, c, b) for s in SEEDS]) for b in boots]); BS[('flips', m, c)] = bf
                e['flips_q'] = [round(100 * float(v), 2) for v in np.nanpercentile(bf, QS)]
            if Dsc.get(m) and all(c in Dsc[m].get(s, {}) for s in SEEDS):
                e['desc_f1_seed'] = {k: [round(mf1([(ref[i].get(k), Dsc[m][s][c][i].get(k)) for i in Dsc[m][s][c] if ref[i].get(k)]), 4) for s in SEEDS] for k in DESC}
        if have(m, 'swap') and have(m, 'nometa'):
            ex = np.array([np.nanmean([share(m, s, 'swap', b) - share(m, s, 'nometa', b) for s in SEEDS]) for b in boots]); BS[('excess', m, 'swap')] = ex
            mo['excess'] = {'point': round(100 * float(np.nanmean([share(m, s, 'swap', sids) - share(m, s, 'nometa', sids) for s in SEEDS])), 2),
                            'q': [round(100 * float(v), 2) for v in np.nanpercentile(ex, QS)],
                            'tpr': round(100 * float(np.nanmean([share(m, s, 'swap', sids) for s in SEEDS])), 2),
                            'tpr_norecord': round(100 * float(np.nanmean([share(m, s, 'nometa', sids) for s in SEEDS])), 2)}
        if have(m, 'swap') and have(m, 'none'):
            rate = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                per = []
                for s in SEEDS:
                    G, O = P[m][s]['swap'], P[m][s]['none']
                    w = [G[i] != O[i] for i in sids if lr.get(i) is not None and lo <= abs(lr[i]) < hi and i in G and i in O and G[i] >= 0 and O[i] >= 0]
                    per.append(round(100 * float(np.mean(w)), 2) if w else None)
                rate.append(per)
            n = [sum(1 for i in sids if lr.get(i) is not None and lo <= abs(lr[i]) < hi) for lo, hi in zip(BINS[:-1], BINS[1:])]
            tw = ch = 0
            for s in SEEDS:
                G, O = P[m][s]['swap'], P[m][s]['none']
                for i in sids:
                    if lr.get(i) and i in G and i in O and G[i] >= 0 and O[i] >= 0 and G[i] != O[i]:
                        ch += 1; tw += (G[i] > O[i]) == (lr[i] > 0)
            out['dose'][m] = {'bins': ['<0.5', '0.5-1', '1-1.5', '1.5-2', '>=2'], 'rate_per_seed': rate, 'n': n, 'changed': ch, 'toward_donor': tw}
    for a, b in (('generator', 'swapaug+evidence'), ('generator', 'swapaug'), ('generator', 'deployed'), ('generator', 'evidence only'), ('generator', 'necessity only'), ('generator', 'one more epoch'), ('random negatives', 'generator'),
                 ('no category line', 'generator'), ('chain+CCD', 'generator'), ('chain', 'generator'), ('chain+CCD', 'chain'), ('evidence only', 'deployed')):
        for (met, m, c), arr in list(BS.items()):
            if m == a and (met, b, c) in BS:
                dd = arr - BS[(met, b, c)]; dd = dd[~np.isnan(dd)]
                if len(dd):
                    p = 2 * min(np.mean(dd <= 0), np.mean(dd >= 0)); out['p'][f'{met}|{a}|{b}|{c}'] = round(float(max(p, 1.0 / REPS)), 4)
    for s in SEEDS:
        for c, D in VER[s].items():
            v = list(D.values()); out['verdict'].setdefault(c, []).append({k: round(v.count(k) / len(v), 4) for k in ('yes', 'no', 'na')})
    sz = {i: int(sets[i][0].sum()) for i in sets}
    for k in range(6):
        ids = [i for i in sids if i in sets and y[i] == k]
        if ids:
            out['coverage'][LV[k]] = {'n': len(ids), 'coverage': round(float(np.mean([sets[i][0, k] for i in ids])), 3), 'size_hist': [sum(sz[i] == j for i in ids) for j in range(1, 7)]}
    ids = [i for i in sids if i in sets and y[i] is not None]
    out['coverage']['all'] = {'n': len(ids), 'coverage': round(float(np.mean([sets[i][0, y[i]] for i in ids])), 3), 'size_hist': [sum(sz[i] == j for i in ids) for j in range(1, 7)]}
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        out['beta'][str(beta)] = {}
        for c in ('none', 'nometa', 'swap'):
            ks = []
            for s in SEEDS:
                G = chain_pred(s, c, beta); idx = [i for i in G if G[i] >= 0]
                ks.append(X.metrics({i: (dict(ref[i], birads=LV[G[i]]), ref[i]) for i in idx}, idx)['kappa'])
            out['beta'][str(beta)][c] = [round(v, 4) for v in ks]
    trp = [r['image_path'] for r in ctx.tr.values() if r.get('image_path')]; vap = [va[i]['image_path'] for i in sids]
    blank = next(iter({json.loads(l)['image_path'] for l in open(MOTIV / 'val_metaonly.jsonl', encoding='utf-8') if l.strip()}))
    St = np.array([istats(p) for p in trp]); Sv = np.array([istats(p) for p in vap]); Sb = istats(blank)
    out['gate'] = {'train_std_q': [round(float(v), 2) for v in np.percentile(St[:, 0], QS)], 'train_edge_q': [round(float(v), 4) for v in np.percentile(St[:, 1], QS)],
                   'val_std_q': [round(float(v), 2) for v in np.percentile(Sv[:, 0], QS)], 'val_edge_q': [round(float(v), 4) for v in np.percentile(Sv[:, 1], QS)],
                   'blank': [round(Sb[0], 3), round(Sb[1], 4)], 'thr': [round(0.5 * float(St[:, 0].min()), 3), round(0.5 * float(St[:, 1].min()), 4)], 'n': [len(St), len(Sv)]}
    json.dump(out, open(__import__('os').environ.get('HO_FIGDATA', (__import__('os').environ['SURB_ROOT'] + '/reveal_status/fig_data2.json')), 'w'), separators=(',', ':'))
    print('[fig2] models', sorted(out['models']), 'p keys', len(out['p']), 'bytes', len(json.dumps(out, separators=(",", ":"))), flush=True)
    print('[fig2] finished', flush=True)


if __name__ == '__main__':
    main()
