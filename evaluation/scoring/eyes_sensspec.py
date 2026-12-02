#!/usr/bin/env python3
"""Sensitivity, specificity, call rate and ordinal AUC for BI-RADS >= 4a per generator configuration, seed and evaluation
condition, plus paired patient-bootstrap differences A - B (validation only, aggregates only).
Question: does a configuration's higher 4a+ sensitivity come with lower specificity, i.e. a shift toward calling 'suspicious'?
Binarization follows esd_lib.metrics: a case is called suspicious when the generated BI-RADS is in HI; a missing generated
BI-RADS counts as not suspicious and is reported separately (miss). Ordinal AUC ranks the generated BI-RADS (missing lowest),
ties count one half. A seed is used only after its job wrote the status file eyes_<config>_<seed>.txt.
Usage: eyes_sensspec.py --configs d256evcf2,d256evcf2r [--pairs A:B,...] [--seeds s42,s1337,s2024] [--reps 2000]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import esd_train as T0

TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')); ST = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_status'))
ORD, HI = X.ORD, X.HI; NAMES = ('sens', 'spec', 'call', 'auc', 'miss')


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def stats(pairs):
    """pairs: (generated BI-RADS or None, reference BI-RADS); a case drawn twice counts twice."""
    pairs = [(g, r) for g, r in pairs if r in ORD]
    pos = [g for g, r in pairs if r in HI]; neg = [g for g, r in pairs if r not in HI]
    sens = np.mean([g in HI for g in pos]) if pos else np.nan
    spec = np.mean([g not in HI for g in neg]) if neg else np.nan
    call = np.mean([g in HI for g, _ in pairs]) if pairs else np.nan
    miss = np.mean([g not in ORD for g, _ in pairs]) if pairs else np.nan
    cp = np.bincount([ORD.index(g) + 1 if g in ORD else 0 for g in pos], minlength=len(ORD) + 1).astype(float)
    cn = np.bincount([ORD.index(g) + 1 if g in ORD else 0 for g in neg], minlength=len(ORD) + 1).astype(float)
    auc = (np.sum(cp * (np.cumsum(cn) - cn)) + 0.5 * np.sum(cp * cn)) / (cp.sum() * cn.sum()) if pos and neg else np.nan
    return np.array([sens, spec, call, auc, miss], dtype=float)


def load(cfg, seeds):
    """{seed: {cond: {sample_id: generated BI-RADS}}} for finished seeds, plus {seed: {sample_id: reference BI-RADS}}."""
    G, R = {}, {}
    for s in seeds:
        orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl'))
        R[s] = {i: X.parse(orig[i]['reference_report']).get('birads') for i in orig}
        if cfg == 'deployed':
            key = next((k for k in ('generated_report', 'prediction', 'generated') if k in next(iter(orig.values()))), None)
            if key:
                G[s] = {'none': {i: X.parse(orig[i][key]).get('birads') for i in orig}}
            continue
        if not (ST / f'eyes_{cfg}_{s}.txt').exists():
            continue
        ev = TR / f'{cfg}_{s}' / 'eval'
        G[s] = {p.name[4:-6]: {i: X.parse(r['generated_report']).get('birads') for i, r in jl(p).items()} for p in sorted(ev.glob('gen_*.jsonl'))}
    return G, R


def fmt(v):
    return ' | '.join(f'{n} {x:.3f}' for n, x in zip(NAMES, v))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--configs', default=''); ap.add_argument('--pairs', default='')
    ap.add_argument('--seeds', default='s42,s1337,s2024'); ap.add_argument('--reps', type=int, default=2000); a = ap.parse_args()
    seeds = a.seeds.split(','); cache = {}

    def get(cfg):
        if cfg not in cache:
            cache[cfg] = load(cfg, seeds)
        return cache[cfg]

    for cfg in [c for c in a.configs.split(',') if c]:
        G, R = get(cfg)
        for cond in sorted({c for s in G for c in G[s]}):
            per = {s: stats([(G[s][cond][i], R[s][i]) for i in G[s][cond] if i in R[s]]) for s in G if cond in G[s]}
            m = np.nanmean(np.array(list(per.values())), axis=0)
            print(f'[ss {cfg}] {cond:10s} seeds {len(per)} | {fmt(m)} | sens/spec per seed '
                  + ' '.join(f'{v[0]:.2f}/{v[1]:.2f}' for v in per.values()), flush=True)
    pid = {str(r['sample_id']): str(r.get('patient_id') or r['sample_id']) for r in (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip())}
    rng = np.random.default_rng(20261021)
    for pr in [p for p in a.pairs.split(',') if p]:
        A, B = pr.split(':'); GA, R = get(A); GB, _ = get(B)
        for cond in sorted({c for s in GA for c in GA[s]} & {c for s in GB for c in GB[s]}):
            ss = [s for s in seeds if s in GA and s in GB and cond in GA[s] and cond in GB[s]]
            if not ss:
                continue
            common = sorted(set.intersection(*[set(GA[s][cond]) & set(GB[s][cond]) & set(R[s]) for s in ss])); P = {}
            for i in common:
                P.setdefault(pid.get(i, i), []).append(i)
            pats = list(P)

            def diff(ids):
                return np.nanmean([stats([(GA[s][cond][i], R[s][i]) for i in ids]) - stats([(GB[s][cond][i], R[s][i]) for i in ids]) for s in ss], axis=0)

            full = diff(common); Bt = []
            for _ in range(a.reps):
                pick = rng.choice(len(pats), len(pats), replace=True); Bt.append(diff([i for k in pick for i in P[pats[k]]]))
            lo, hi = np.nanpercentile(np.array(Bt), [2.5, 97.5], axis=0)
            print(f'[ssboot {A} - {B}] {cond:10s} seeds {len(ss)} n {len(common)} patients {len(pats)} | '
                  + ' | '.join(f'{n} {f:+.3f} [{l:+.3f}, {h:+.3f}]' for n, f, l, h in zip(NAMES[:4], full, lo, hi)), flush=True)


if __name__ == '__main__':
    main()
