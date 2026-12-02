#!/usr/bin/env python3
"""eyes_stage4_boot.py (CPU; 11-01): paired patient bootstrap for stage 4 of innovation 1, the report generator trained with generated
negatives, against the matched-negative control (d256evcf3) and the negative-construction baselines, over matched seeds (validation
only, aggregates only). One patient draw per replicate is shared by every model, record cell and quantity, so every difference is
paired; eyes_pair_boot.py draws separately per record cell, so its intervals differ slightly from these (same point estimates).
Quantities (per seed, then averaged over seeds):
  kappa and the sensitivity for BI-RADS >= 4a (esd_lib.metrics, as eyes_pair_boot.py) in each record cell: own record, swapped
    record, no record, own record + blank image, own record + another patient's image;
  image reliance (as eyes_score.py): kappa(own) - kappa(blank image), kappa(own) - kappa(another patient's image);
  descriptors in the own-record cell: F1 of the rare class (as eyes_score.py: cases with a reference and a generated value; nan
    below 20 such cases or without a rare reference; intervals use the finite replicates, their number printed when short).
A model enters a cell only if it decoded it for every seed; the cases of a cell are those decoded by every such model and seed.
Output: the pre-stated readouts first (rare-class F1 of posterior features and calcification; kappa with a swapped record, which
should not regress), then the full-set level of every model, then the full grid of A - B with 95% percentile intervals and P(A > B).
--cfgdiff: A and B are run directories; prints how A's run_config.json differs from B's (the negatives aside) and exits.
Usage: eyes_stage4_boot.py A B1[,B2,...] [--seeds s42,s1337,s2024] [--reps 2000] | eyes_stage4_boot.py RUN CONTROL --cfgdiff"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import esd_train as T0

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train'))
CELLS = ('none', 'swap', 'nometa', 'metaonly', 'imgswap')
REL = (('blank', 'metaonly'), ('other', 'imgswap'))
POS = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减', 'vascularity': '有', 'echo': '无回声'}
EMPTY = (None, '', [])
NEGKEYS = {'out_dir', 'seed', 'cf_neg', 'gen_pairs', 'gen_frac', 'gen_fallback', 'n_gen_rows'}


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def rf1(e, y, p, w):
    """F1 of the rare class under case weights w (e eligible, y rare reference, p rare generated value; y and p lie within e)"""
    if w[e].sum() < 20 or w[y].sum() == 0:
        return np.nan
    tp, fp, fn = w[y & p].sum(), w[p & ~y].sum(), w[y & ~p].sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def nm(v):
    return float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')


def cfgdiff(run, ctl):
    x, y = (json.load(open(TR / r / 'run_config.json', encoding='utf-8')) for r in (run, ctl))
    dif = [f'{k}: {x[k]!r} vs {y[k]!r}' for k in sorted(x) if k in y and k not in NEGKEYS and x[k] != y[k]]
    new = [f'{k}={x[k]!r}' for k in sorted(x) if k not in y and k not in NEGKEYS]
    old = [k for k in sorted(y) if k not in x and k not in NEGKEYS]
    print(f'{run} vs {ctl}: differs ' + ('; '.join(dif) or 'nothing') + ' | keys new since the control ' + (', '.join(new) or 'none')
          + (' | keys only in the control ' + ', '.join(old) if old else ''), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('A'); ap.add_argument('B'); ap.add_argument('--seeds', default='s42,s1337,s2024')
    ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--cfgdiff', action='store_true'); a = ap.parse_args()
    if a.cfgdiff:
        return cfgdiff(a.A, a.B)
    seeds = a.seeds.split(','); Bs = a.B.split(','); MS = [a.A] + Bs; t0 = time.time()
    pid = {str(r['sample_id']): str(r.get('patient_id') or r['sample_id']) for r in (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip())}
    ref, G = {}, {m: {} for m in MS}
    for s in seeds:
        rp = (__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl')   # 11-02: new seeds take s42's references
        orig = jl(rp if Path(rp).exists() else rp.replace(f'/{s}/', '/s42/')); ref[s] = {i: X.parse(orig[i]['reference_report']) for i in orig}
        for m in MS:
            for c in CELLS:
                p = TR / f'{m}_{s}' / 'eval' / f'gen_{c}.jsonl'
                if p.exists():
                    G[m].setdefault(c, {})[s] = {i: X.parse(r['generated_report']) for i, r in jl(p).items() if i in ref[s]}
    av = {c: [m for m in MS if len(G[m].get(c, {})) == len(seeds)] for c in CELLS}
    cells = [c for c in CELLS if a.A in av[c]]
    if 'none' not in cells:
        raise SystemExit(f'{a.A}: the own-record cell is missing for some seed')
    ids = {c: sorted(set.intersection(*[set(G[m][c][s]) for m in av[c] for s in seeds])) for c in cells}
    pats = sorted({pid.get(i, i) for c in cells for i in ids[c]}); px = {q: k for k, q in enumerate(pats)}
    cidx = {c: np.array([px[pid.get(i, i)] for i in ids[c]], int) for c in cells}
    F = {}
    for m in av['none']:
        for s in seeds:
            g, r = G[m]['none'][s], ref[s]
            for k, v in POS.items():
                e = np.array([r[i].get(k) not in EMPTY and g[i].get(k) not in EMPTY for i in ids['none']], bool)
                F[m, s, k] = (e, e & np.array([str(r[i].get(k)) == v for i in ids['none']], bool), e & np.array([str(g[i].get(k)) == v for i in ids['none']], bool))

    def draw(cnt):
        d = {}
        for c in cells:
            w = cnt[cidx[c]]; cid = [i for i, k in zip(ids[c], w) for _ in range(int(k))]
            d[c] = ([f'{i}#{n}' for n, i in enumerate(cid)], cid, w)   # one key per draw, so a case drawn twice counts twice
        return d

    def stats(m, d):
        q = {}
        for c in cells:
            if m in av[c]:
                keys, cid, _ = d[c]
                for s in seeds:
                    g, r = G[m][c][s], ref[s]; mt = X.metrics({k: (g[i], r[i]) for k, i in zip(keys, cid)}, keys)
                    q.setdefault(('kappa', c), []).append(mt['kappa']); q.setdefault(('sens4a', c), []).append(mt['sens4a'])
        for o, c in REL:
            if ('kappa', 'none') in q and ('kappa', c) in q:
                q['reliance', o] = np.array(q['kappa', 'none'], float) - np.array(q['kappa', c], float)
        if m in av['none']:
            for k in POS:
                q['rareF1', k] = [rf1(*F[m, s, k], d['none'][2]) for s in seeds]
        return {k: np.array(v, float) for k, v in q.items()}

    full = {m: stats(m, draw(np.ones(len(pats), int))) for m in MS}
    rng = np.random.default_rng(20261101); bt = {b: {} for b in Bs}
    for _ in range(a.reps):
        d = draw(np.bincount(rng.choice(len(pats), len(pats), replace=True), minlength=len(pats))); qa = stats(a.A, d)
        for b in Bs:
            qb = stats(b, d)
            for k in qa:
                if k in qb:
                    bt[b].setdefault(k, []).append(nm(qa[k] - qb[k]))

    def ci(b, k):
        if k not in full[a.A] or k not in full[b]:
            return 'n/a'
        v = nm(full[a.A][k] - full[b][k]); x = np.array(bt[b].get(k, []), float); x = x[np.isfinite(x)]
        if not len(x):
            return f'{v:+.3f} [no finite replicate]'
        lo, hi = np.percentile(x, [2.5, 97.5])
        return f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}] P {np.mean(x > 0):.2f}' + (f' ({len(x)}/{a.reps} finite)' if len(x) < a.reps else '')

    skipped = [f'{m}:{c}' for c in CELLS for m in MS if m not in av[c]]
    print(f"[s4boot] {a.A} vs {','.join(Bs)}; seeds {','.join(seeds)}; reps {a.reps}; patients {len(pats)}; cases "
          + ' '.join(f'{c} {len(ids[c])}' for c in cells) + (f"; not decoded: {' '.join(skipped)}" if skipped else ''), flush=True)
    for b in Bs:
        print(f"[s4boot primary {a.A} - {b}] rareF1 own: posterior {ci(b, ('rareF1', 'posterior'))}; calcification {ci(b, ('rareF1', 'calcification'))}"
              f" | kappa swapped record (should not regress) {ci(b, ('kappa', 'swap'))}", flush=True)
    for m in MS:
        q = full[m]; part = [f'{t} ' + ' '.join(f'{c} {nm(q[t, c]):.3f}' for c in cells if (t, c) in q) for t in ('kappa', 'sens4a')]
        part.append('reliance ' + ' '.join(f"{o} {nm(q['reliance', o]):+.3f}" for o, _ in REL if ('reliance', o) in q))
        if m in av['none']:
            part.append('rareF1 own ' + ' '.join(f"{k} {nm(q['rareF1', k]):.2f}(n+{int(F[m, seeds[0], k][1].sum())})" for k in POS))
        print(f'[s4boot level] {m}: ' + ' | '.join(part), flush=True)
    for b in Bs:
        for t in ('kappa', 'sens4a'):
            print(f'[s4boot {a.A} - {b}] {t}: ' + '; '.join(f'{c} {ci(b, (t, c))}' for c in cells if (t, c) in full[b]), flush=True)
        print(f'[s4boot {a.A} - {b}] reliance: ' + '; '.join(f"{o} {ci(b, ('reliance', o))}" for o, _ in REL), flush=True)
        print(f'[s4boot {a.A} - {b}] rareF1 own: ' + '; '.join(f"{k} {ci(b, ('rareF1', k))}" for k in POS), flush=True)
    print(f'[s4boot] done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
