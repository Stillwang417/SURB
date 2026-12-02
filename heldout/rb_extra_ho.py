#!/usr/bin/env python3
"""Three CPU checks on the validation outputs, aggregates only (10-22).
(A) Chance baseline of the text-following rate: on the cases whose swap donor has a different BI-RADS, the share of outputs equal to
    the donor's BI-RADS with the swapped record, with no record and with the own record. With no record the donor cannot act, so
    swap - no record is the part of TPR the record causes (excess TPR); the same for the share still equal to the own BI-RADS.
(B) Findings-conclusion consistency (HERO-style unsupported diagnosis): a findings -> BI-RADS map, multinomial logistic regression on
    the one-hot lexicon descriptors (echo, margin, shape, orientation, calcification, posterior, vascularity) of the training
    reference reports, C by 5-fold cross-fitted log-loss; an APS threshold on the cross-fitted training predictions puts 90% of the
    radiologists' own training conclusions inside the set. A conclusion is unsupported when its BI-RADS lies outside the set built
    from the descriptors of the same report. Rates for the radiologists' validation reports and each model's own-record output,
    split by correct / wrong. Probe (diagnostic only, not a method change): the chain's distribution times map^gamma.
(C) Image quality gate for the blank frame: grey-level standard deviation and edge density (share of pixels whose difference to a
    neighbour exceeds 8 grey levels) of the whole frame and of its central half, for every training and validation frame and the
    blank frame; gate = central std and central edge density both below half the training minimum.
Models: deployed and generator d256evcf3 (greedy reports), chain lce (argmax of its BI-RADS distribution) and chain + CCD (beta 0.5,
as lce_score.py fuse=0.5); three seeds; paired patient bootstrap, 2000 replicates. Usage: rb_extra.py"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG
import lce_pre_ho as LP
import esd_lib as X
import esd_gpu as GG

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); MOTIV = Path(__import__('os').environ.get('HO_MOTIV', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')))
SEEDS = ('s42', 's1337', 's2024'); LV = ['2', '3', '4a', '4b', '4c', '5']
DESC = ('echo', 'margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity')
CH = {'own': 'none', 'empty': 'nometa', 'swap': 'swap'}
MODELS = ('deployed', 'generator', 'chain', 'chain+CCD')
BETA, REPS, ALPHA = 0.5, 2000, 0.1


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def dfeat(p):
    return {f'{k}={p.get(k)}' for k in DESC if p and p.get(k)}


def istats(path):
    """grey-level std and edge density of the whole frame and of its central half (frame resized to 256 x 256)"""
    im = np.asarray(Image.open(path).convert('L').resize((256, 256)), dtype=np.float32); out = []
    for a in (im, im[64:192, 64:192]):
        gx = np.abs(np.diff(a, axis=1))[:-1, :]; gy = np.abs(np.diff(a, axis=0))[:, :-1]
        out += [float(a.std()), float(((gx > 8) | (gy > 8)).mean())]
    return out


def aps(prob, k):
    return float(prob[prob > prob[k]].sum() + prob[k])


def main():
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va}; ref = {i: X.parse(r['reference_report']) for i, r in va.items()}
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
    # P: model -> seed -> cond -> {sid: class index or -1}; F: parsed own-record report of each output; Q: chain distributions
    P = {m: {s: {} for s in SEEDS} for m in MODELS}; F = {m: {s: {} for s in SEEDS} for m in MODELS}
    Q = {m: {s: {} for s in SEEDS} for m in ('chain', 'chain+CCD')}
    for s in SEEDS:
        for c in ('none', 'nometa', 'swap'):
            for m, f in (('deployed', MOTIV / f'gen_{c}_{s}.jsonl'), ('generator', TR / f'd256evcf3_{s}' / __import__('os').environ.get('HO_EVAL', 'eval') / f'gen_{c}.jsonl')):
                if not f.exists():
                    continue
                for i, r in jl(f).items():
                    if i in va:
                        g = X.parse(r.get('generated_report', '')); P[m][s].setdefault(c, {})[i] = lv(g.get('birads'))
                        if c == 'none':
                            F[m][s][i] = g
        d = TR / f'lce_{s}' / __import__('os').environ.get('HO_EVAL', 'eval'); gen = jl(d / 'gen_none.jsonl')
        for p in sorted((d / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid not in va or sid not in gva:
                continue
            b = np.clip(np.log(np.clip(gva[sid]['pg'], 1e-6, 1) / ctx.prior), -np.log(10.0), np.log(10.0))
            for c, q in rec['q6'].items():
                if c not in CH:
                    continue
                q = np.asarray(q, float); q = q / q.sum(); qf = q * np.exp(BETA * b); qf /= qf.sum()
                for m, v in (('chain', q), ('chain+CCD', qf)):
                    P[m][s].setdefault(CH[c], {})[sid] = int(v.argmax())
                    if c == 'own':
                        Q[m][s][sid] = v
            if sid in gen:
                F['chain'][s][sid] = F['chain+CCD'][s][sid] = X.parse(gen[sid].get('generated_report') or gen[sid].get('findings', ''))
    sids = sorted(va); pid = {i: str(va[i].get('patient_id') or i) for i in sids}
    up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]

    def ci(f, scale=100.0, unit=' pts'):   # f(seed, ids): 3-seed mean, paired patient bootstrap
        pt = float(np.nanmean([f(s, sids) for s in SEEDS]))
        bs = np.array([np.nanmean([f(s, b) for s in SEEDS]) for b in boots])
        return f'{scale * pt:+.1f} [{scale * np.nanpercentile(bs, 2.5):+.1f}, {scale * np.nanpercentile(bs, 97.5):+.1f}]{unit}'
    avg = lambda fn: float(np.nanmean([fn(s) for s in SEEDS]))

    # (A) chance baseline of the text-following rate
    def share(m, s, c, ids, which='donor'):
        G = P[m][s].get(c, {})
        v = [G[i] == (y[donor[i]] if which == 'donor' else y[i]) for i in ids
             if i in G and i in donor and y[i] is not None and y.get(donor[i]) is not None and y[donor[i]] != y[i]]
        return float(np.mean(v)) if v else np.nan
    nA = len([i for i in sids if i in donor and y[i] is not None and y.get(donor[i]) is not None and y[donor[i]] != y[i]])
    print(f'[rbx A] {nA} cases whose swap donor has another BI-RADS; share of outputs equal to the donor\'s / own BI-RADS (3 seeds)', flush=True)
    for m in MODELS:
        t = {c: avg(lambda s: share(m, s, c, sids)) for c in ('swap', 'nometa', 'none')}
        o = {c: avg(lambda s: share(m, s, c, sids, 'own')) for c in ('swap', 'nometa', 'none')}
        exc = ci(lambda s, ids: share(m, s, 'swap', ids) - share(m, s, 'nometa', ids))
        loss = ci(lambda s, ids: share(m, s, 'nometa', ids, 'own') - share(m, s, 'swap', ids, 'own'))
        print(f'[rbx A {m}] donor label: swap {100 * t["swap"]:.1f}% | no record {100 * t["nometa"]:.1f}% | own record {100 * t["none"]:.1f}% | '
              f'excess TPR (swap - no record) {exc} || own label: swap {100 * o["swap"]:.1f}% | no record {100 * o["nometa"]:.1f}% | '
              f'own record {100 * o["none"]:.1f}% | own-label loss (no record - swap) {loss}', flush=True)
    exc_of = lambda m: (lambda s, ids: share(m, s, 'swap', ids) - share(m, s, 'nometa', ids))
    for a_, b_ in (('generator', 'deployed'), ('chain', 'generator'), ('chain+CCD', 'generator'), ('chain+CCD', 'chain')):
        fa, fb = exc_of(a_), exc_of(b_)
        print(f'[rbx A diff {a_} - {b_}] excess TPR {ci(lambda s, ids: fa(s, ids) - fb(s, ids))}', flush=True)

    # (B) findings-conclusion consistency
    trs = [r for r in ctx.tr.values() if EG.lab(r) is not None]; ptr = [X.parse(r['reference_report']) for r in trs]
    vocab = sorted(set().union(*(dfeat(p) for p in ptr))); vix = {k: j for j, k in enumerate(vocab)}

    def vec(p):
        x = np.zeros(len(vocab))
        for k in dfeat(p):
            if k in vix:
                x[vix[k]] = 1.0
        return x
    Xt = np.array([vec(p) for p in ptr]); yt = np.array([EG.lab(r) for r in trs]); has = Xt.sum(1) > 0; n_no = int((~has).sum())
    Xt, yt = Xt[has], yt[has]; assert sorted(set(yt.tolist())) == list(range(6))
    skf = StratifiedKFold(5, shuffle=True, random_state=0); best = None
    for Cc in (0.1, 0.3, 1.0, 3.0):
        pr = cross_val_predict(LogisticRegression(C=Cc, max_iter=5000), Xt, yt, cv=skf, method='predict_proba')
        ll = -float(np.mean(np.log(np.clip(pr[np.arange(len(yt)), yt], 1e-9, 1))))
        if best is None or ll < best[0]:
            best = (ll, Cc, pr)
    ll, Cb, pr = best
    mp = LogisticRegression(C=Cb, max_iter=5000).fit(Xt, yt); assert list(mp.classes_) == list(range(6))
    sc = np.array([aps(pr[i], yt[i]) for i in range(len(yt))]); n = len(sc)
    qa = float(np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method='higher'))
    cache = {}

    def pm_of(p):
        k = frozenset(dfeat(p))
        if k not in cache:
            cache[k] = mp.predict_proba(vec(p)[None])[0]
        return cache[k]
    print(f'[rbx B] findings -> BI-RADS map: {len(vocab)} descriptor values; {n} training reports with descriptors ({n_no} without); '
          f'C {Cb}; cross-fitted log-loss {ll:.3f}, accuracy {np.mean(pr.argmax(1) == yt):.3f}; APS threshold {qa:.3f}', flush=True)
    vi = [i for i in sids if dfeat(ref[i]) and y[i] is not None]
    out_ref = {i: aps(pm_of(ref[i]), y[i]) > qa for i in vi}
    kq = cohen_kappa_score([y[i] for i in vi], [int(pm_of(ref[i]).argmax()) for i in vi], weights='quadratic')
    print(f'[rbx B reference] validation reports with descriptors {len(vi)}/{len(sids)}: map accuracy '
          f'{np.mean([int(pm_of(ref[i]).argmax()) == y[i] for i in vi]):.3f}, quadratic kappa {kq:.3f}; '
          f'radiologists\' conclusions outside the 90% set {100 * np.mean(list(out_ref.values())):.1f}%', flush=True)
    U = {m: {s: {} for s in SEEDS} for m in MODELS}   # sid -> (unsupported, correct or None)
    for m in MODELS:
        for s in SEEDS:
            G = P[m][s].get('none', {})
            for i, f in F[m][s].items():
                if i in G and G[i] >= 0 and dfeat(f):
                    U[m][s][i] = (aps(pm_of(f), G[i]) > qa, None if y[i] is None else G[i] == y[i])

    def unsup(m, s, ids, which='all'):
        v = [U[m][s][i][0] for i in ids if i in U[m][s] and (which == 'all' or (U[m][s][i][1] is not None and U[m][s][i][1] == (which == 'correct')))]
        return float(np.mean(v)) if v else np.nan
    ref_u = lambda ids: float(np.mean([out_ref[i] for i in ids if i in out_ref])) if any(i in out_ref for i in ids) else np.nan
    for m in MODELS:
        cov = avg(lambda s: len(U[m][s]) / len(sids))
        print(f'[rbx B {m}] reports with descriptors {100 * cov:.0f}% | unsupported {100 * avg(lambda s: unsup(m, s, sids)):.1f}% '
              f'(correct {100 * avg(lambda s: unsup(m, s, sids, "correct")):.1f}%, wrong {100 * avg(lambda s: unsup(m, s, sids, "wrong")):.1f}%) | '
              f'minus radiologists {ci(lambda s, ids: unsup(m, s, ids) - ref_u(ids))}', flush=True)
    for a_, b_ in (('generator', 'deployed'), ('chain', 'generator'), ('chain+CCD', 'chain')):
        print(f'[rbx B diff {a_} - {b_}] unsupported {ci(lambda s, ids: unsup(a_, s, ids) - unsup(b_, s, ids))}', flush=True)
    for m in ('generator', 'chain', 'chain+CCD'):
        a = b = c = d = 0
        for s in SEEDS:
            for i, (u, ok) in U[m][s].items():
                if not u or ok is None:
                    continue
                mk = int(pm_of(F[m][s][i]).argmax())
                if ok:
                    a += 1; b += mk != y[i]
                else:
                    c += 1; d += mk == y[i]
        print(f'[rbx B {m}] unsupported conclusions pooled over seeds: {a} correct (the map\'s top class wrong on {b}), {c} wrong (the map\'s top class right on {d})', flush=True)

    def kap(sel):
        ids = [i for i in sids if i in sel]
        return X.metrics({i: (dict(ref[i], birads=LV[sel[i]]), ref[i]) for i in ids}, ids)['kappa']
    for m in ('chain', 'chain+CCD'):
        for g in (0.5, 1.0):
            rows = []
            for s in SEEDS:
                base = {i: int(v.argmax()) for i, v in Q[m][s].items()}; new = {}
                for i, v in Q[m][s].items():
                    f = F[m][s].get(i); w = v * pm_of(f) ** g if dfeat(f) else v; new[i] = int(np.argmax(w))
                rows.append((kap(base), kap(new), float(np.mean([base[i] != new[i] for i in base]))))
            print(f'[rbx B probe {m} x map^{g}] esd_lib kappa ' + ' | '.join(f'{s} {a:.3f} -> {b:.3f} (changed {100 * c:.1f}%)' for s, (a, b, c) in zip(SEEDS, rows))
                  + f' | mean delta {np.mean([b - a for a, b, _ in rows]):+.3f}', flush=True)

    # (C) image quality gate
    trp = [r['image_path'] for r in ctx.tr.values() if r.get('image_path')]; vap = [va[i]['image_path'] for i in sids]
    blank = next(iter({json.loads(l)['image_path'] for l in open(MOTIV / 'val_metaonly.jsonl', encoding='utf-8') if l.strip()}))

    def stats(ps):
        out = []
        for p in ps:
            try:
                out.append(istats(p))
            except Exception:
                pass
        return np.array(out)
    St, Sv, Sb = stats(trp), stats(vap), np.array(istats(blank))
    thr = 0.5 * St.min(0); gate = lambda a: (a[..., 2] < thr[2]) & (a[..., 3] < thr[3])
    print(f'[rbx C] frames read: training {len(St)}/{len(trp)}, validation {len(Sv)}/{len(vap)}', flush=True)
    for j, nm in enumerate(('whole std', 'whole edge', 'centre std', 'centre edge')):
        print(f'[rbx C {nm}] training min {St[:, j].min():.3f} p01 {np.percentile(St[:, j], 1):.3f} median {np.median(St[:, j]):.3f} | '
              f'validation min {Sv[:, j].min():.3f} | blank {Sb[j]:.3f}', flush=True)
    gb = bool(gate(Sb))
    print(f'[rbx C gate] centre std < {thr[2]:.3f} and centre edge density < {thr[3]:.4f}: validation frames deferred {int(gate(Sv).sum())}/{len(Sv)}, '
          f'training {int(gate(St).sum())}/{len(St)}, blank frame deferred {gb}'
          + (' -> blank-image condition: 447/447 deferred instead of 100% 4a+ calls' if gb else ' -> the blank frame is NOT caught'), flush=True)
    print('[rbx] finished', flush=True)


if __name__ == '__main__':
    main()
