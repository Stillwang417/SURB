#!/usr/bin/env python3
"""Licensed chain scores (validation only, aggregates only). Reads esd_lce.py tf outputs of one or more seeds.

Two decisions per record condition, both fixed before training:
  argmax  of the six-class distribution, compared with the evidence generator's greedy reports (d256evcf3, same seed);
  final   argmin expected quadratic cost inside the guardrail set (alpha 0.1, lce_pre), compared with the report-level IGCA
          of lce_pre (p_err 0.2, decision argmin expected quadratic cost).
Kappa is quadratic-weighted over 2/3/4a/4b/4c/5 (eyes_guard.qwk) on the labelled cases where both sides of a comparison have a
class (the paired differences use that common subset); a second line per condition gives esd_lib.metrics kappa on all cases, the
scale of every earlier number (generated reports without a BI-RADS count as wrong there). 4a+ sensitivity and specificity;
flips = share of cases whose decision differs from the own-record decision. On the blank image the guardrail set is the one the
glasses give for the blank image itself (evid_gcfb split blank). With reference findings (tf_ref, findings layout only) the own
and swapped-record lines are printed as the handoff diagnostic. Paired patient bootstrap (2000 replicates); with several seeds the per-seed
metrics are averaged inside each replicate. Then the pre-registered checks:
  C1a argmax - evcf3 greedy, kappa, own / swap / nometa: CI lower >= -0.03
  C1b final - report-level IGCA, kappa, own / swap / nometa: CI lower >= -0.03
  C2  final - evcf3 greedy, own record: sensitivity diff >= 0 with CI lower >= -0.05; specificity CI lower >= -0.02
  C3  flips of final - flips of evcf3 greedy on f_size / sc050 / sc200: CI upper < 0 on at least two
  C4  guardrail coverage >= 0.90
Optional third argument fuse=BETA (10-22, CCD-style): before deciding, each chain distribution is multiplied by
(p_g / prior)^BETA with the log ratio clipped to +-log 10, where p_g is the glasses' BI-RADS distribution for the image shown
(the blank-image output on the blank frames) and prior the training class frequencies; then renormalised.
Usage: lce_score.py NAME SEED[,SEED...] [fuse=BETA]"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG
import lce_pre_ho as LP
import esd_lib as X

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); MOTIV = Path(__import__('os').environ.get('HO_MOTIV', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')))
CH2MO = {'own': 'none', 'empty': 'nometa', 'swap': 'swap', 'f_size': 'f_size', 'sc050': 'sc050', 'sc080': 'sc080', 'sc125': 'sc125',
         'sc200': 'sc200', 'agep20': 'agep20', 'agem20': 'agem20'}
LV = ['2', '3', '4a', '4b', '4c', '5']
P_ERR, ALPHA, REPS = 0.2, 0.1, 2000


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else None)


def metrics(y, p):
    if not len(y):
        return np.array([np.nan] * 3)
    s4 = np.mean(p[y >= 2] >= 2) if np.any(y >= 2) else np.nan; sp = np.mean(p[y < 2] < 2) if np.any(y < 2) else np.nan
    return np.array([EG.qwk(y, p), s4, sp])


def main():
    name, seeds = sys.argv[1], sys.argv[2].split(',')
    beta = float(sys.argv[3].split('=', 1)[1]) if len(sys.argv) > 3 and sys.argv[3].startswith('fuse=') else 0.0
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    blank0 = next(json.loads(l) for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl'), encoding='utf-8') if '"blank"' in l)
    pb0 = np.clip(np.asarray(blank0['bi'], float), 1e-6, 1); pb0 /= pb0.sum()

    def fuse(p, pg):
        """CCD-style bias of the chain's BI-RADS distribution by the glasses' calibrated log-likelihood ratio"""
        if not beta:
            return p
        b = np.clip(np.log(np.clip(pg, 1e-6, 1) / ctx.prior), -np.log(10.0), np.log(10.0))
        q = np.asarray(p, float) * np.exp(beta * b)
        return q / q.sum()
    va = {str(r['sample_id']): r for r in ctx.va if EG.lab(r) is not None and str(r['sample_id']) in gva}
    # guardrail sets (lce_pre): q from the pooled held-out training folds, sets on the five-fold-mean validation p_g
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    q = EG.conformal_q(st[np.arange(len(yt)), yt], ALPHA)
    # per seed: chain distributions per condition, evcf3 greedy classes per condition
    chain, gen, genrep, refq = {}, {}, {}, {}
    for seed in seeds:
        d = TR / f'{name}_{seed}' / __import__('os').environ.get('HO_EVAL', 'eval')
        Q = {}
        for p in sorted((d / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False)
            for c, v in rec['q6'].items():
                sid = rec['sample_id']; pg_ = gva[sid]['pg'] if sid in gva else None
                Q.setdefault(c, {})[sid] = (fuse(np.asarray(v, float), pg_) if pg_ is not None else np.asarray(v, float), rec['verdict'].get(c))
        for p in sorted((d / 'tf_metaonly').glob('*.pt')):
            rec = torch.load(p, weights_only=False)
            if 'own' in rec['q6']:
                Q.setdefault('blank', {})[rec['sample_id']] = (fuse(np.asarray(rec['q6']['own'], float), pb0), rec['verdict'].get('own'))
        R = {}
        for p in sorted((d / 'tf_ref').glob('*.pt')):
            rec = torch.load(p, weights_only=False)
            for c, v in rec['q6'].items():
                sid = rec['sample_id']; R.setdefault(c, {})[sid] = fuse(np.asarray(v, float), gva[sid]['pg']) if sid in gva else np.asarray(v, float)
        chain[seed] = Q; refq[seed] = R; ge, gr = {}, {}
        for c, mo in list(CH2MO.items()) + [('blank', 'metaonly')]:
            f = TR / f'd256evcf3_{seed}' / __import__('os').environ.get('HO_EVAL', 'eval') / f'gen_{mo}.jsonl'
            if f.exists():
                gr[c] = {str(json.loads(l)['sample_id']): X.parse(json.loads(l)['generated_report']) for l in open(f, encoding='utf-8') if l.strip()}
                ge[c] = {i: lv(g.get('birads')) for i, g in gr[c].items()}
        gen[seed] = ge; genrep[seed] = gr
    conds = [c for c in list(CH2MO) + ['blank'] if all(c in chain[s] for s in seeds)]
    if 'own' not in conds:
        print(f'[lce {name}] no own-record distributions in tf_none for {seeds}; nothing to score', flush=True); return
    ids = sorted(set.intersection(*[set(chain[s]['own']) for s in seeds]) & set(va))
    y = np.array([EG.lab(va[i]) for i in ids]); pid = np.array([str(va[i].get('patient_id') or i) for i in ids])
    pg = np.array([gva[i]['pg'] for i in ids]); ins = EG.guard_sets(EG.nested_scores(pg), q, pg)
    blank = next(json.loads(l) for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl'), encoding='utf-8') if '"blank"' in l)
    pb = np.clip(np.asarray(blank['bi'], float), 1e-6, 1); pb /= pb.sum()
    insb = np.repeat(EG.guard_sets(EG.nested_scores(pb[None, :]), q, pb[None, :]), len(ids), 0)
    print(f'[lce {name} {",".join(seeds)}{" fuse beta " + str(beta) if beta else ""}] n={len(ids)} patients {len(set(pid))} | guardrail alpha {ALPHA}: q {q:.3f} coverage '
          f'{np.mean(ins[np.arange(len(y)), y]):.3f} mean size {np.mean(ins.sum(1)):.2f}', flush=True)
    # report-level IGCA comparator per condition (lce_pre, p_err 0.2)
    igca = {}
    for c, mo in CH2MO.items():
        recs = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open(MOTIV / f'val_{mo}.jsonl', encoding='utf-8') if l.strip()}
        P = []
        for i, p in zip(ids, pg):
            meta = LP.meta_of_prompt(recs.get(i, '')); pm, _ = ctx.pm(meta); pc = p * pm / ctx.prior; pc /= pc.sum()
            pi = LP.pi_of(gva[i], meta, ctx.kde, P_ERR); pi = (1 - P_ERR) if pi is None else pi
            P.append(pi * pc + (1 - pi) * p)
        igca[c] = EG.decide(np.array(P))
    # decisions per seed and condition
    dec = {s: {} for s in seeds}
    for s in seeds:
        for c in conds:
            D = chain[s][c]; ok = np.array([i in D for i in ids]); P = np.array([D[i][0] if i in D else np.ones(6) / 6 for i in ids])
            dec[s][c] = {'argmax': np.where(ok, P.argmax(1), -1), 'final': np.where(ok, EG.decide(P, insb if c == 'blank' else ins), -1),
                         'gen': np.array([gen[s].get(c, {}).get(i) if gen[s].get(c, {}).get(i) is not None else -1 for i in ids]),
                         'verdict': [D[i][1] if i in D else None for i in ids]}
    up = np.unique(pid); rows_of = {u: np.nonzero(pid == u)[0] for u in up}; rng = np.random.default_rng(0)
    boots = [np.concatenate([rows_of[u] for u in rng.choice(up, len(up))]) for _ in range(REPS)]

    def stat(fn):
        """point estimate and 95% CI of the seed-averaged fn(idx)"""
        pt = float(np.nanmean([fn(s, np.arange(len(ids))) for s in seeds]))
        bs = np.array([np.nanmean([fn(s, b) for s in seeds]) for b in boots])
        return pt, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

    def mtr(a_key, c, k, ref=None):
        def fn(s, idx):
            a = dec[s][c][a_key][idx] if a_key in dec[s][c] else igca[c][idx]; yy = y[idx]; ok = a >= 0
            v = metrics(yy[ok], a[ok])[k]
            if ref is None:
                return v
            b = (dec[s][c][ref][idx] if ref in dec[s][c] else igca[c][idx]); ok2 = (a >= 0) & (b >= 0)
            return metrics(yy[ok2], a[ok2])[k] - metrics(yy[ok2], b[ok2])[k]
        return fn

    def flips(a_key, c, ref=None):
        def fn(s, idx):
            def fr(key):
                a = dec[s][c][key][idx] if key in dec[s][c] else igca[c][idx]
                o = dec[s]['own'][key][idx] if key in dec[s]['own'] else igca['own'][idx]; ok = (a >= 0) & (o >= 0)
                return np.mean(a[ok] != o[ok])
            return fr(a_key) - (fr(ref) if ref else 0.0)
        return fn

    fmt = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
    res = {}
    for c in conds:
        vs = [v for s in seeds for v in dec[s][c]['verdict']]; vr = {k: 100 * np.mean([v == k for v in vs]) for k in ('yes', 'no', 'na')}
        line = f'[lce {name}] {c:7s} verdict yes {vr["yes"]:.0f}% no {vr["no"]:.0f}% na {vr["na"]:.0f}%'
        for key in ('argmax', 'final', 'gen') + (('igca',) if c in igca else ()):
            m = [stat(mtr(key, c, k))[0] for k in range(3)]
            line += f' | {key} kappa {m[0]:.3f} sens {m[1]:.3f} spec {m[2]:.3f}'
            if c != 'own' and key != 'igca':
                line += f' flips {100 * stat(flips(key, c))[0]:.1f}%'
            elif c != 'own' and c in igca:
                line += f' flips {100 * stat(flips("igca", c))[0]:.1f}%'
        print(line, flush=True)
        res[(c, 'k_am_gen')] = stat(mtr('argmax', c, 0, 'gen'))
        if c in igca:
            res[(c, 'k_fin_igca')] = stat(mtr('final', c, 0, 'igca'))
        res[(c, 'sens_fin_gen')] = stat(mtr('final', c, 1, 'gen')); res[(c, 'spec_fin_gen')] = stat(mtr('final', c, 2, 'gen'))
        if c != 'own':
            res[(c, 'flip_fin_gen')] = stat(flips('final', c, 'gen'))
        print(f'[lce {name}] {c:7s} paired: kappa argmax-gen {fmt(res[(c, "k_am_gen")])}'
              + (f' | kappa final-IGCA {fmt(res[(c, "k_fin_igca")])}' if c in igca else '')
              + f' | sens final-gen {fmt(res[(c, "sens_fin_gen")])} | spec final-gen {fmt(res[(c, "spec_fin_gen")])}'
              + (f' | flips final-gen {fmt(res[(c, "flip_fin_gen")])}' if c != 'own' else ''), flush=True)
    vall = {str(r['sample_id']): r for r in ctx.va}; refp = {i: X.parse(r['reference_report']) for i, r in vall.items()}
    km = lambda G: X.metrics({i: (G[i], refp[i]) for i in G}, list(G))['kappa']
    ids_all = sorted(set.intersection(*[set(chain[s]['own']) for s in seeds]) & set(vall) & set(gva))
    pga = np.array([gva[i]['pg'] for i in ids_all]); insa = EG.guard_sets(EG.nested_scores(pga), q, pga)
    for c in conds:
        row = {}
        for key in ('argmax', 'final'):
            vals = []
            for s in seeds:
                D = chain[s][c]; P = np.array([D[i][0] if i in D else np.ones(6) / 6 for i in ids_all])
                k = P.argmax(1) if key == 'argmax' else EG.decide(P, np.repeat(insb[:1], len(ids_all), 0) if c == 'blank' else insa)
                vals.append(km({i: dict(refp[i], birads=LV[int(kk)]) for i, kk in zip(ids_all, k)}))
            row[key] = np.mean(vals)
        gk = [km({i: genrep[s][c][i] for i in ids_all if i in genrep[s].get(c, {})}) for s in seeds if c in genrep[s]]
        print(f'[lce {name}] {c:7s} esd_lib kappa, all {len(ids_all)} cases: argmax {row["argmax"]:.3f} final {row["final"]:.3f}'
              + (f' | evcf3 greedy {np.mean(gk):.3f}' if gk else ''), flush=True)
    for c in ('own', 'swap'):
        if all(c in refq[s] for s in seeds):
            vals = [km({i: dict(refp[i], birads=LV[int(refq[s][c][i].argmax())]) for i in ids_all if i in refq[s][c]}) for s in seeds]
            print(f'[lce {name}] {c:7s} handoff diagnostic, REFERENCE findings in the conclusion context: esd_lib kappa argmax {np.mean(vals):.3f}', flush=True)
    ok = lambda t, lo: t[1] >= lo
    c1a = all(ok(res[(c, 'k_am_gen')], -0.03) for c in ('own', 'swap', 'empty') if (c, 'k_am_gen') in res)
    c1b = all(ok(res[(c, 'k_fin_igca')], -0.03) for c in ('own', 'swap', 'empty') if (c, 'k_fin_igca') in res)
    s, sp = res[('own', 'sens_fin_gen')], res[('own', 'spec_fin_gen')]; c2 = s[0] >= 0 and s[1] >= -0.05 and sp[1] >= -0.02
    c3n = sum(res[(c, 'flip_fin_gen')][2] < 0 for c in ('f_size', 'sc050', 'sc200') if (c, 'flip_fin_gen') in res)
    cov = float(np.mean(ins[np.arange(len(y)), y]))
    print(f'[lce {name}] pre-registered: C1a {"PASS" if c1a else "FAIL"} | C1b {"PASS" if c1b else "FAIL"} | C2 {"PASS" if c2 else "FAIL"} | '
          f'C3 {c3n}/3 {"PASS" if c3n >= 2 else "FAIL"} | C4 coverage {cov:.3f} {"PASS" if cov >= 0.90 else "FAIL"} | seeds {",".join(seeds)}', flush=True)


if __name__ == '__main__':
    main()
