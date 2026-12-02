"""Validation only. How much the deployed report path's written claims change when only the metadata change (swap to another patient's,
age +20, age -20), against the same-input re-decode on the training server ('none'; its flips against the decode made on the earlier server give the hardware-noise floor).
Per slot: flip rate with Wilson 95% interval; BI-RADS ordinal shift; endpoint metrics per condition; patient-clustered bootstrap for the
pooled descriptor flip rate. Usage: motiv_analyze.py SEED"""
import json, math, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
seed = sys.argv[1]; D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
jl = lambda p: {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{seed}/decode_val/full_test_predictions.jsonl'))
G = {c: jl(f'{D}/gen_{c}_{seed}.jsonl') for c in ('none', 'swap', 'agep20', 'agem20')}
ids = sorted(set(orig).intersection(*[set(g) for g in G.values()]))
ref = {s: X.parse(orig[s]['reference_report']) for s in ids}; pid = {s: str(orig[s]['patient_id']) for s in ids}
par = {c: {s: X.parse(G[c][s]['generated_report']) for s in ids} for c in G}; par['a800'] = {s: X.parse(orig[s]['generated_report']) for s in ids}
def wilson(k, n):
    if n == 0: return (float('nan'),) * 3
    p = k / n; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h
SL = X.D7 + ['birads']; out = {'n': len(ids), 'flip': {}, 'metrics': {}, 'birads_shift': {}}
for a, b in [('a800', 'none'), ('none', 'swap'), ('none', 'agep20'), ('none', 'agem20')]:
    key = f'{a}->{b}'; out['flip'][key] = {}
    for s in SL:
        pairs = [(par[a][i].get(s), par[b][i].get(s)) for i in ids if par[a][i].get(s) is not None or par[b][i].get(s) is not None]
        k = sum(x != y for x, y in pairs); out['flip'][key][s] = wilson(k, len(pairs)) + (k, len(pairs))
    oi = [(X.ORD.index(par[a][i]['birads']), X.ORD.index(par[b][i]['birads'])) for i in ids if par[a][i].get('birads') in X.ORD and par[b][i].get('birads') in X.ORD]
    if oi:
        d = np.array([y - x for x, y in oi]); out['birads_shift'][key] = {'mean': float(d.mean()), 'up': float((d > 0).mean()), 'down': float((d < 0).mean()), 'n': len(d)}
for c in ('a800', 'none', 'swap', 'agep20', 'agem20'):
    m = X.metrics({i: (par[c][i], ref[i]) for i in ids}, ids); out['metrics'][c] = {k: m[k] for k in ('desc', 'kappa', 'sens4a')}
pats = sorted(set(pid.values())); by = {}
for i, p in pid.items(): by.setdefault(p, []).append(i)
rng = np.random.default_rng(20260729); boot = {k: [] for k in ('swap', 'agep20', 'agem20', 'noise')}
for _ in range(2000):
    dr = rng.choice(len(pats), len(pats)); bid = [i for j in dr for i in by[pats[j]]]
    for k, (a, b) in {'swap': ('none', 'swap'), 'agep20': ('none', 'agep20'), 'agem20': ('none', 'agem20'), 'noise': ('a800', 'none')}.items():
        boot[k].append(np.mean([par[a][i].get(s) != par[b][i].get(s) for i in bid for s in X.D7]))
out['desc_flip_pooled'] = {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
json.dump(out, open(f'{D}/motiv_{seed}.json', 'w'), indent=1, ensure_ascii=False)
print(f'n={len(ids)}  descriptor claims flipped (pooled, 95% CI):', {k: [round(x, 4) for x in v] for k, v in out['desc_flip_pooled'].items()})
for key, d in out['flip'].items():
    print(key, ' '.join(f'{s[:4]} {d[s][0]:.3f}' for s in SL))
print('BI-RADS ordinal shift:', {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in out['birads_shift'].items()})
print('metrics:', {c: {k: round(v, 4) for k, v in m.items()} for c, m in out['metrics'].items()})
