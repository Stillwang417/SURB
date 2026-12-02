#!/usr/bin/env python3
"""auto_boot.py A B [SEEDS] (10-29, D1 follow-up; validation only, aggregates only): joint patient x seed bootstrap of the
reading-line cells (auto_job.sh) for a control adapter A and its size-permuted twin B (d256 / d256perm, sp14 / sp14perm).
Per model, averaged over seeds: kappa of the full input (own frame + own reading line + own record), line only (blank frame +
own line, no record), record only (blank frame + record, no line) and no line (own frame + record); the drop when the line is
removed (full - no line) and what the pixels add without the line (no line - record only); then the differences B - A.
Seeds are resampled with the same index for A and B, patients for all cells at once. kappa = esd_lib.metrics, as eyes_score.py."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import esd_train as T0
TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train'))
A, B = sys.argv[1], sys.argv[2]
SEEDS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['s42', 's1337', 's2024']
REPS = 1000
CO = {'full': 'none', 'line only': 'blanknometa', 'record only': 'recordonly', 'no line': 'noauto'}
jl = lambda p: {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
pid = {str(r['sample_id']): str(r.get('patient_id') or r['sample_id'])
       for r in (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip())}
orig = jl((__import__('os').environ['SURB_ROOT'] + '/lexfix/r3/no6/s42/decode_val/full_test_predictions.jsonl'))
ref = {i: X.parse(orig[i]['reference_report']) for i in orig}
G = {(m, sd, c): {i: X.parse(r['generated_report']) for i, r in jl(TR / f'{m}_{sd}' / 'eval' / f'gen_{f}.jsonl').items() if i in ref}
     for m in (A, B) for sd in SEEDS for c, f in CO.items()}
common = sorted(set(ref).intersection(*[set(g) for g in G.values()])); P = {}
for i in common:
    P.setdefault(pid.get(i, i), []).append(i)
pats = list(P)


def kap(m, sd, c, ids):
    keys = [f'{i}#{n}' for n, i in enumerate(ids)]
    return X.metrics({k: (G[m, sd, c][i], ref[i]) for k, i in zip(keys, ids)}, keys)['kappa']


def stat(ids, sds):
    k = {(m, sd, c): kap(m, sd, c, ids) for m in (A, B) for sd in set(sds) for c in CO}
    mean = lambda f: float(np.mean([f(sd) for sd in sds]))
    out = {}
    for m in (A, B):
        for c in CO:
            out[f'{m} kappa {c}'] = mean(lambda sd: k[m, sd, c])
        out[f'{m} drop when the line is removed'] = mean(lambda sd: k[m, sd, 'full'] - k[m, sd, 'no line'])
        out[f'{m} pixels added without the line'] = mean(lambda sd: k[m, sd, 'no line'] - k[m, sd, 'record only'])
    for q in ('kappa full', 'kappa line only', 'kappa record only', 'drop when the line is removed', 'pixels added without the line'):
        out[f'{B} - {A}: {q}'] = out[f'{B} {q}'] - out[f'{A} {q}']
    return out


print(f'[autoboot] {A} vs {B}, seeds {",".join(SEEDS)}, n {len(common)}, patients {len(pats)}, reps {REPS} '
      f'(patients and seeds resampled; the same seed index for both models; kappa = esd_lib.metrics)', flush=True)
for m in (A, B):
    for sd in SEEDS:
        print(f'[autoboot] {m} {sd} kappa: ' + ' | '.join(f'{c} {kap(m, sd, c, common):.3f}' for c in CO), flush=True)
F0 = stat(common, SEEDS); rng = np.random.default_rng(20261029); BS = []
for _ in range(REPS):
    pick = rng.choice(len(pats), len(pats), replace=True)
    BS.append(stat([i for q in pick for i in P[pats[q]]], [SEEDS[j] for j in rng.choice(len(SEEDS), len(SEEDS), replace=True)]))
for n, f in F0.items():
    v = np.array([b[n] for b in BS])
    print(f'[autoboot] {n:52s} {f:+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] P(>0) {np.mean(v > 0):.3f}', flush=True)
