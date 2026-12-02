#!/usr/bin/env python3
"""Paired differences for the comparison table (aggregates only; CPU). For every model, kappa of our generator minus kappa
of that model under the own record and under another patient's record, with a 95% CI from the same 2,000 patient-clustered
bootstrap replicates as zs_score.py (numpy rng seed 0, same patient order); multi-seed models are averaged over seeds inside
every replicate. Kappa is the quadratic-weighted kappa over the six categories on the cases whose output and reference both
parse. The script first checks that this kappa reproduces esd_lib's on every full set; if any run differs, every replicate
is computed with esd_lib instead (cases duplicated by the resampling are kept under distinct keys).
Usage: zs_pair.py SPLIT [MODEL ...]      (default: every model in zs_score_<split>.json except the generator)"""
import json, sys
import numpy as np
import zs_score as Z

CONDS = ('none', 'swap')


def qwk(a, b, K=6):
    if len(a) == 0:
        return float('nan')
    O = np.zeros((K, K)); np.add.at(O, (a, b), 1)
    w = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); d = (w * E).sum()
    return float(1 - (w * O).sum() / d) if d > 0 else float('nan')


def main():
    split = sys.argv[1]
    models = sys.argv[2:] or [m for m in json.load(open(Z.OUT / f'zs_score_{split}.json')) if m != 'generator']
    ref_rows = Z.jl(Z.REF[split] / 'val_none.jsonl'); ids = sorted(ref_rows); pos = {i: j for j, i in enumerate(ids)}
    ref = {i: Z.X.parse(r['reference_report']) for i, r in ref_rows.items()}
    yv = np.array([Z.lv(ref[i].get('birads')) for i in ids])
    pid = {i: str(ref_rows[i].get('patient_id') or i) for i in ids}; up = sorted(set(pid.values())); rows_of = {}
    for i in ids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(Z.REPS)]
    bidx = [np.array([pos[i] for i in b]) for b in boots]

    def load(m):
        runs = {}
        for s in Z.seeds_of(m):
            for c in CONDS:
                g = Z.jl(Z.gen_file(m, split, s, c))
                if g:
                    G = {i: Z.X.parse(g[i].get('generated_report', '')) for i in ids if i in g}
                    runs[(s, c)] = (G, np.array([Z.lv(G[i].get('birads')) if i in G else -1 for i in ids]))
        return runs

    def kap(pred, idx=None):
        p, t = (pred, yv) if idx is None else (pred[idx], yv[idx]); ok = (p >= 0) & (t >= 0)
        return qwk(p[ok], t[ok])

    R = {'generator': load('generator')}
    for m in models:
        R[m] = load(m)
    worst = 0.0
    for m, runs in R.items():
        for (s, c), (G, pred) in runs.items():
            k = [i for i in ids if i in G]
            worst = max(worst, abs(kap(pred) - Z.X.metrics({i: (G[i], ref[i]) for i in k}, k)['kappa']))
    own_ok = worst < 1e-9
    print(f'[check {split}] quadratic kappa vs esd_lib on {sum(len(r) for r in R.values())} full sets: max |diff| {worst:.2e} -> '
          f'{"own kappa" if own_ok else "esd_lib for every replicate"}', flush=True)

    def kap_rep(G, pred, r):
        if own_ok:
            return kap(pred, bidx[r])
        keys = [(f'{i}#{j}', i) for j, i in enumerate(boots[r]) if i in G]
        return Z.X.metrics({k: (G[i], ref[i]) for k, i in keys}, [k for k, _ in keys])['kappa']

    def seed_mean(m, c, r=None):
        v = [kap(pred) if r is None else kap_rep(G, pred, r) for (s, cc), (G, pred) in R[m].items() if cc == c]
        return float(np.nanmean(v)) if v else float('nan')

    gen_rep = {c: np.array([seed_mean('generator', c, r) for r in range(Z.REPS)]) for c in CONDS}
    out = {}
    for m in models:
        if not R[m]:
            print(f'[pair {split}] {m}: no decodes', flush=True); continue
        o = {}
        for c in CONDS:
            if not any(cc == c for (_, cc) in R[m]):
                continue
            d = seed_mean('generator', c) - seed_mean(m, c)
            bs = gen_rep[c] - np.array([seed_mean(m, c, r) for r in range(Z.REPS)])
            o[{'none': 'own', 'swap': 'swap'}[c]] = [d, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        out[m] = o
        f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]' if v else '--'
        print(f'[pair {split}] generator minus {m} | kappa own {f(o.get("own"))} | kappa swap {f(o.get("swap"))}', flush=True)
    json.dump(out, open(Z.OUT / f'zs_pair_{split}.json', 'w'), indent=1)
    print(f'[pair {split}] wrote zs_pair_{split}.json', flush=True)


if __name__ == '__main__':
    main()
