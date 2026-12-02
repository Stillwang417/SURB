#!/usr/bin/env python3
"""Site recalibration of the chain's category decision on the BrEaST development half. Written and registered
before any development-half output existed; the sealed half is never read. CPU; aggregates only.

Frozen decision (lce_score_ho.py lce s42,s1337,s2024 fuse=0.5): per seed, the six-class chain distribution with the own record, times
(p_g / prior)^0.5 (log ratio clipped to +-log 10; p_g the glasses' fold-mean BI-RADS distribution), renormalised; category = argmin
expected quadratic cost inside the glasses' guardrail set (alpha 0.1, q from the in-house training folds).
Site recalibration, one parameter: an ordinal tilt q_c <- q_c exp(delta * c), c = 0..5 for 2/3/4a/4b/4c/5, applied to the fused
distribution before the decision; the guardrail set is unchanged; delta < 0 moves mass toward lower categories.
  delta: grid -3..1 step 0.05, the value maximising the mean over the three seeds of quadratic kappa (eyes_guard qwk, six classes) on
  the training folds; ties -> the value closest to 0.
  evaluation: patient-grouped 5-fold cross-validation, 20 repeats (rng seeds 0..19); out-of-fold categories per chain seed; kappa,
  4a+ sensitivity and specificity averaged over seeds and repeats; 95% CI from 2000 patient bootstrap replicates of the out-of-fold
  categories, differences to the frozen decision paired on the same replicate.
  deployment value: delta fitted on the whole development half, with its in-sample metrics (optimistic by construction).
  robustness: each fold's delta applied to the distributions with another patient's record (kappa; share of categories that change).
Label-free variant: the site's class frequencies estimated by EM (Saerens, Latinne and Decaestecker 2002) from the fused own-record
distributions of the training folds, labels unused; q_c <- q_c pi_site(c) / prior(c); evaluated out of fold the same way.
References on the same cases (frozen): the evidence generator's greedy reports (d256evcf3, same seeds; unparsed reports dropped, as
in the first kappa line of lce_score_ho.py) and the glasses alone (argmin expected quadratic cost of p_g, as ref_img.py), the latter
also with its own cross-validated tilt.
Env: HO_MOTIV, HO_EVAL, HO_GLASSES_SPLIT, HO_MANIFEST as for lce_score_ho.py. Usage: sc_recal.py OUT_JSON"""
import json, os, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); SEEDS = ('s42', 's1337', 's2024'); BETA, ALPHA = 0.5, 0.1
GRID = np.round(np.arange(-3.0, 1.0001, 0.05), 2); K = np.arange(6); REPS, NF, BOOT = 20, 5, 2000
LV = ['2', '3', '4a', '4b', '4c', '5']


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else None)


def tilt(P, d):
    Q = P * np.exp(d * K)[None, :]
    return Q / Q.sum(1, keepdims=True)


def em_prior(P, prior, it=500):
    pi = np.asarray(prior, float).copy()
    for _ in range(it):
        Q = P * (pi / prior)[None, :]; Q /= Q.sum(1, keepdims=True); new = Q.mean(0)
        if np.abs(new - pi).max() < 1e-9:
            return new
        pi = new
    return pi


def reweight(P, pi, prior):
    Q = P * (pi / prior)[None, :]
    return Q / Q.sum(1, keepdims=True)


def met(y, d):
    ok = d >= 0; y, d = y[ok], d[ok]
    s4 = np.mean(d[y >= 2] >= 2) if np.any(y >= 2) else np.nan; sp = np.mean(d[y < 2] < 2) if np.any(y < 2) else np.nan
    return np.array([EG.qwk(y, d), s4, sp])


def best_delta(y, Ps, ins):
    sc = np.array([np.mean([EG.qwk(y, EG.decide(tilt(P, d), ins)) for P in Ps]) for d in GRID])
    top = np.flatnonzero(sc >= sc.max() - 1e-12)
    return float(GRID[top[np.argmin(np.abs(GRID[top]))]])


def analyse(y, pid, Po, Ps, ins, pg, gen, prior):
    """y (n,) labels 0..5, pid (n,) patients, Po / Ps: lists over seeds of (n, 6) fused distributions with the own / another patient's
    record (Ps may be empty), ins (n, 6) guardrail sets, pg (n, 6) glasses, gen: list over seeds of (n,) greedy categories (-1 =
    unparsed), prior (6,) training frequencies"""
    n, S = len(y), len(Po); up = np.unique(pid); rows_of = {u: np.flatnonzero(pid == u) for u in up}
    F0 = np.array([EG.decide(P, ins) for P in Po]); F0S = np.array([EG.decide(P, ins) for P in Ps]) if Ps else None
    GL = EG.decide(pg)
    OT = np.full((REPS, S, n), -1); OE = np.full((REPS, S, n), -1); OTS = np.full((REPS, len(Ps), n), -1); OG = np.full((REPS, 1, n), -1)
    deltas, gdeltas = [], []
    for r in range(REPS):
        u = up.copy(); np.random.default_rng(r).shuffle(u)
        for fp in np.array_split(u, NF):
            te = np.isin(pid, fp); tr = ~te
            d = best_delta(y[tr], [P[tr] for P in Po], ins[tr]); deltas.append(d)
            dg = best_delta(y[tr], [pg[tr]], None); gdeltas.append(dg); OG[r, 0, te] = EG.decide(tilt(pg[te], dg))
            for j, P in enumerate(Po):
                OT[r, j, te] = EG.decide(tilt(P[te], d), ins[te])
                OE[r, j, te] = EG.decide(reweight(P[te], em_prior(P[tr], prior), prior), ins[te])
            for j, P in enumerate(Ps):
                OTS[r, j, te] = EG.decide(tilt(P[te], d), ins[te])
    def mean_met(A, idx):
        A = A.reshape(-1, A.shape[-1]); return np.nanmean([met(y[idx], a[idx]) for a in A], 0)
    G = np.array(gen) if gen else None
    blocks = {'frozen': F0, 'tilt': OT, 'em': OE, 'glasses': GL[None], 'glasses_tilt': OG}
    if G is not None:
        blocks['generator'] = G
    if Ps:
        blocks['frozen_swap'] = F0S; blocks['tilt_swap'] = OTS
    full = np.arange(n); point = {k: mean_met(v, full) for k, v in blocks.items()}
    rng = np.random.default_rng(12345); boot = {k: [] for k in blocks}
    for _ in range(BOOT):
        idx = np.concatenate([rows_of[u] for u in rng.choice(up, len(up))])
        for k, v in blocks.items():
            boot[k].append(mean_met(v, idx))
    boot = {k: np.array(v) for k, v in boot.items()}
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    res = {k: {m: [float(point[k][i])] + ci(boot[k][:, i]) for i, m in enumerate(('kappa', 'sens', 'spec'))} for k in blocks}
    for k in ('tilt', 'em', 'glasses_tilt'):
        base = 'glasses' if k == 'glasses_tilt' else 'frozen'
        res[f'{k}_minus_{base}'] = {m: [float(point[k][i] - point[base][i])] + ci(boot[k][:, i] - boot[base][:, i]) for i, m in enumerate(('kappa', 'sens', 'spec'))}
    if Ps:
        res['flips'] = {'frozen': float(np.mean(F0S != F0)), 'tilt': float(np.mean(OTS != OT))}
    dfull = best_delta(y, Po, ins); Dfull = np.array([EG.decide(tilt(P, dfull), ins) for P in Po])
    res['deploy'] = {'delta': dfull, 'in_sample': dict(zip(('kappa', 'sens', 'spec'), map(float, mean_met(Dfull, full))))}
    q = np.percentile(deltas, [0, 25, 50, 75, 100]); qg = np.percentile(gdeltas, [0, 25, 50, 75, 100])
    res['delta_folds'] = {'min_q1_median_q3_max': [float(v) for v in q], 'n': len(deltas)}
    res['glasses_delta_folds'] = {'min_q1_median_q3_max': [float(v) for v in qg]}
    pis = np.mean([em_prior(P, prior) for P in Po], 0)
    res['class_mix'] = {'train_prior': [float(v) for v in prior], 'em_site_label_free': [float(v) for v in pis],
                        'labels': [float(v) for v in np.bincount(y, minlength=6) / n]}
    res['n'] = int(n); res['patients'] = int(len(up)); res['label_counts'] = [int(v) for v in np.bincount(y, minlength=6)]
    return res


def load():
    import torch
    import lce_pre_ho as LP
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va if EG.lab(r) is not None and str(r['sample_id']) in gva}
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    q = EG.conformal_q(st[np.arange(len(yt)), yt], ALPHA)

    def fuse(p, pg):
        b = np.clip(np.log(np.clip(pg, 1e-6, 1) / ctx.prior), -np.log(10.0), np.log(10.0)); v = np.asarray(p, float) * np.exp(BETA * b)
        return v / v.sum()
    ev = os.environ.get('HO_EVAL', 'eval'); Q = {}
    for s in SEEDS:
        for p in sorted((TR / f'lce_{s}' / ev / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = str(rec['sample_id'])
            if sid in gva:
                for c in ('own', 'swap'):
                    if c in rec['q6']:
                        Q.setdefault((s, c), {})[sid] = fuse(rec['q6'][c], gva[sid]['pg'])
    ids = sorted(set(va).intersection(*[set(Q.get((s, 'own'), {})) for s in SEEDS]))
    y = np.array([EG.lab(va[i]) for i in ids]); pid = np.array([str(va[i].get('patient_id') or i) for i in ids])
    pg = np.array([gva[i]['pg'] for i in ids]); ins = EG.guard_sets(EG.nested_scores(pg), q, pg)
    Po = [np.array([Q[(s, 'own')][i] for i in ids]) for s in SEEDS]
    Ps = [np.array([Q[(s, 'swap')][i] for i in ids]) for s in SEEDS] if all(all(i in Q.get((s, 'swap'), {}) for i in ids) for s in SEEDS) else []
    gen = []
    for s in SEEDS:
        f = TR / f'd256evcf3_{s}' / ev / 'gen_none.jsonl'
        if f.exists():
            import esd_lib as X
            g = {str(json.loads(l)['sample_id']): lv(X.parse(json.loads(l)['generated_report']).get('birads')) for l in open(f, encoding='utf-8') if l.strip()}
            gen.append(np.array([g[i] if g.get(i) is not None else -1 for i in ids]))
    print(f'[recal] n {len(ids)} reports, {len(set(pid))} patients | guardrail q {q:.3f}, coverage {np.mean(ins[np.arange(len(y)), y]):.3f}, '
          f'mean size {ins.sum(1).mean():.2f} | swapped-record distributions {"yes" if Ps else "no"} | generator seeds {len(gen)}', flush=True)
    return y, pid, Po, Ps, ins, pg, gen, ctx.prior


def main():
    res = analyse(*load()); json.dump(res, open(sys.argv[1], 'w'), indent=1)
    f = lambda m: f'{m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]'
    for k in ('frozen', 'tilt', 'em', 'generator', 'glasses', 'glasses_tilt', 'frozen_swap', 'tilt_swap'):
        if k in res:
            print(f'[recal {k}] kappa {f(res[k]["kappa"])} | 4a+ sens {f(res[k]["sens"])} spec {f(res[k]["spec"])}', flush=True)
    for k in ('tilt_minus_frozen', 'em_minus_frozen', 'glasses_tilt_minus_glasses'):
        print(f'[recal {k}] kappa {f(res[k]["kappa"])} | sens {f(res[k]["sens"])} | spec {f(res[k]["spec"])}', flush=True)
    print(f'[recal delta] folds min/q1/median/q3/max {res["delta_folds"]["min_q1_median_q3_max"]} | deploy {res["deploy"]} | '
          f'glasses folds {res["glasses_delta_folds"]["min_q1_median_q3_max"]}', flush=True)
    if 'flips' in res:
        print(f'[recal flips] own -> another record: frozen {res["flips"]["frozen"]:.3f}, tilted {res["flips"]["tilt"]:.3f}', flush=True)
    print(f'[recal class mix] train prior {np.round(res["class_mix"]["train_prior"], 3).tolist()} | EM site estimate (no labels) '
          f'{np.round(res["class_mix"]["em_site_label_free"], 3).tolist()} | labels {np.round(res["class_mix"]["labels"], 3).tolist()}', flush=True)


if __name__ == '__main__':
    main()
