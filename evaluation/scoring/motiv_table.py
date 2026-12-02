"""Validation only. One table over every condition decoded so far for the deployed adapters (gen_<cond>_<seed>.jsonl in motiv/):
BI-RADS kappa, sensitivity for >= 4a, descriptor score, share of BI-RADS changed against the own-metadata decode ('none'),
and the paired patient-bootstrap kappa difference against 'nometa' when present."""
import glob, json, re, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
ORDER = ['none', 'nometa', 'meas', 'ownsize', 'f_size', 'f_loc', 'f_age', 'swap']
def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
for s in ('s42', 's1337', 's2024'):
    files = {}
    for p in glob.glob(f'{D}/gen_*_{s}.jsonl'):
        mt = re.fullmatch(rf'gen_(.+)_{s}\.jsonl', p.rsplit('/', 1)[-1])
        if mt:
            files[mt.group(1)] = p
    if 'none' not in files:
        continue
    orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl'))
    G = {c: jl(p) for c, p in files.items()}; ref = {i: X.parse(orig[i]['reference_report']) for i in orig}
    par = {c: {i: X.parse(g[i]['generated_report']) for i in g if i in orig} for c, g in G.items()}
    pid = {i: str(orig[i].get('patient_id')) for i in orig}; rng = np.random.default_rng(20261014)
    for c in sorted(par, key=lambda c: (ORDER.index(c) if c in ORDER else 99, c)):
        ids = sorted(i for i in par[c] if i in par['none']); m = X.metrics({i: (par[c][i], ref[i]) for i in ids}, ids)
        bch = np.mean([par['none'][i].get('birads') != par[c][i].get('birads') for i in ids]); ds = ''
        if 'nometa' in par and c != 'nometa':
            jd = [i for i in ids if i in par['nometa']]; pats = sorted({pid[i] for i in jd}); by = {}
            for i in jd:
                by.setdefault(pid[i], []).append(i)
            bt = []
            for _ in range(500):
                b = [i for j in rng.choice(len(pats), len(pats)) for i in by[pats[j]]]
                bt.append(X.metrics({i: (par[c][i], ref[i]) for i in b}, b)['kappa'] - X.metrics({i: (par['nometa'][i], ref[i]) for i in b}, b)['kappa'])
            ds = f" | dkappa vs nometa {np.mean(bt):+.3f} [{np.percentile(bt, 2.5):+.3f},{np.percentile(bt, 97.5):+.3f}]"
        print(f"{s} {c:8s} n={len(ids)} kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f} | BI-RADS changed vs own {100 * bch:.1f}%{ds}", flush=True)
