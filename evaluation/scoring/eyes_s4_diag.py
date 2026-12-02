#!/usr/bin/env python3
"""eyes_s4_diag.py (CPU; 11-03): checks behind the stage-4 repeats of 11-03 (validation only, aggregates only).
 (i)  BI-RADS calls with the own record: among cases whose reference is BI-RADS 2 or 3, the share called 4a or higher (false-positive
      rate at the biopsy threshold; specificity = 1 - it), the share of 4a+ calls over all cases, and the mean ordinal shift
      (generated minus reference grade on esd_lib.ORD); per model the mean over seeds, per-seed values, and a paired patient bootstrap
      of A - B (one patient draw per replicate shared by all models, as eyes_stage4_boot.py).
 (ii) Descriptor calls with the own record: per descriptor, the share of eligible cases (reference and generated value present)
      generated with the rare value (eyes_stage4_boot.POS), against the reference share.
 (iii) Repainted positives of samples_TAG: the gate reader's calcification probability (probs.jsonl of gen_gates.py) on the original
      frame and on x+, for frames whose reference reports calcification and for the others; shares above the operating point
      (Youden on the training frames, as gen_gates.operating_points).
 (iv) Generated pairs (pairs_proj.jsonl): negatives by edited descriptor and frame direction, split by the reference calcification.
Usage: eyes_s4_diag.py A B1,B2 [--seeds s42,s1337,s2024,s7,s99,s314] [--tag smcfull] [--reps 2000] [--parts i,ii,iii,iv]"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import esd_train as T0
import eyes_stage4_boot as B

GEN_OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/gen')); E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('A'); ap.add_argument('B'); ap.add_argument('--seeds', default='s42,s1337,s2024,s7,s99,s314')
    ap.add_argument('--tag', default='smcfull'); ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--parts', default='i,ii,iii,iv'); a = ap.parse_args(); parts = a.parts.split(',')
    seeds = a.seeds.split(','); Bs = a.B.split(','); MS = [a.A] + Bs
    pid = {str(r['sample_id']): str(r.get('patient_id') or r['sample_id']) for r in (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip())}
    ref, G = {}, {m: {} for m in MS}
    for s in seeds:
        rp = (__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl')
        orig = B.jl(rp if Path(rp).exists() else rp.replace(f'/{s}/', '/s42/')); ref[s] = {i: X.parse(orig[i]['reference_report']) for i in orig}
        for m in MS:
            p = B.TR / f'{m}_{s}' / 'eval' / 'gen_none.jsonl'
            G[m][s] = {i: X.parse(r['generated_report']) for i, r in B.jl(p).items() if i in ref[s]}
    ids = sorted(set.intersection(*[set(G[m][s]) for m in MS for s in seeds]))
    pats = sorted({pid.get(i, i) for i in ids}); px = {q: k for k, q in enumerate(pats)}; ci_ = np.array([px[pid.get(i, i)] for i in ids])
    O = X.ORD
    # per model and seed, per case: benign reference, 4a+ call, ordinal shift
    R = {s: (np.array([str(ref[s][i].get('birads')) in ('2', '3') for i in ids]), np.array([str(ref[s][i].get('birads')) in O for i in ids]),
             np.array([O.index(str(ref[s][i].get('birads'))) if str(ref[s][i].get('birads')) in O else -1 for i in ids])) for s in seeds}
    Q = {}
    for m in MS:
        for s in seeds:
            g = G[m][s]; hi = np.array([str(g[i].get('birads')) in B.X.HI if hasattr(B.X, 'HI') else str(g[i].get('birads')) in ('4a', '4b', '4c', '5', '6') for i in ids])
            go = np.array([O.index(str(g[i].get('birads'))) if str(g[i].get('birads')) in O else -1 for i in ids])
            Q[m, s] = (hi, go)

    def stats(m, w):
        fpr, call, shift = [], [], []
        for s in seeds:
            ben, val, ro = R[s]; hi, go = Q[m, s]; ok = val & (go >= 0)
            fpr.append((w * (ben & hi)).sum() / max((w * ben).sum(), 1e-9)); call.append((w * hi).sum() / w.sum())
            shift.append((w * ok * (go - ro)).sum() / max((w * ok).sum(), 1e-9))
        return {'fpr': np.array(fpr), 'call4a': np.array(call), 'shift': np.array(shift)}

    w1 = np.ones(len(ids)); full = {m: stats(m, w1) for m in MS}
    rng = np.random.default_rng(20261103); bt = {b: {} for b in Bs}
    for _ in range(a.reps):
        cnt = np.bincount(rng.choice(len(pats), len(pats), replace=True), minlength=len(pats)); w = cnt[ci_].astype(float); qa = stats(a.A, w)
        for b in Bs:
            qb = stats(b, w)
            for k in qa:
                bt[b].setdefault(k, []).append(float(np.mean(qa[k] - qb[k])))
    nb = int(R[seeds[0]][0].sum())
    print(f'[s4diag] {a.A} vs {",".join(Bs)}; seeds {",".join(seeds)}; own-record cell, cases {len(ids)} (BI-RADS 2/3 reference {nb}), patients {len(pats)}, reps {a.reps}', flush=True)
    for m in MS:
        q = full[m]
        print(f'[s4diag (i) {m}] benign called 4a+ {q["fpr"].mean():.3f} (per seed {" ".join(f"{v:.3f}" for v in q["fpr"])}); 4a+ calls overall {q["call4a"].mean():.3f}; '
              f'mean grade shift {q["shift"].mean():+.3f}', flush=True)
    for b in Bs:
        out = []
        for k in ('fpr', 'call4a', 'shift'):
            x = np.array(bt[b][k]); lo, hi_ = np.percentile(x, [2.5, 97.5]); out.append(f'{k} {np.mean(full[a.A][k] - full[b][k]):+.3f} [{lo:+.3f}, {hi_:+.3f}]')
        print(f'[s4diag (i) {a.A} - {b}] ' + '; '.join(out), flush=True)
    # (ii) rare-value shares
    for m in MS:
        part = []
        for k, v in B.POS.items():
            gs, rs_ = [], []
            for s in seeds:
                e = [i for i in ids if ref[s][i].get(k) not in B.EMPTY and G[m][s][i].get(k) not in B.EMPTY]
                gs.append(np.mean([str(G[m][s][i].get(k)) == v for i in e]) if e else np.nan); rs_.append(np.mean([str(ref[s][i].get(k)) == v for i in e]) if e else np.nan)
            part.append(f'{k} {np.nanmean(gs):.3f}/{np.nanmean(rs_):.3f}')
        print(f'[s4diag (ii) {m}] rare value generated/reference share: ' + ' '.join(part), flush=True)
    calc_seed = {m: ' '.join(f'{np.mean([str(G[m][s][i].get("calcification")) == "有" for i in ids if G[m][s][i].get("calcification") not in B.EMPTY]):.3f}' for s in seeds) for m in MS}
    print('[s4diag (ii) calcification generated share per seed] ' + ' | '.join(f'{m}: {v}' for m, v in calc_seed.items()), flush=True)
    if not ({'iii', 'iv'} & set(parts)):
        return
    # (iii) repainted positives
    od = GEN_OUT / f'samples_{a.tag}'; tr = {r['image_path']: r for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')}
    import eyes_train as ET
    cls = ET.HEADS['calcification']; ic = cls.index('有')
    pr = {}
    for l in open(od / 'probs.jsonl', encoding='utf-8'):
        if l.strip():
            q = json.loads(l); pr[q['img']] = q['pr']
    ev = {q['img']: q['p'] for q in (json.loads(l) for l in open(E_DIR / 'evid_gcfb.jsonl', encoding='utf-8')) if q.get('split') == 'train'}
    yy, pp = [], []
    for ip, r in tr.items():
        q = ev.get(ip); v = X.parse(r['reference_report']).get('calcification')
        if q is None or 'calcification' not in q or v in B.EMPTY:
            continue
        yy.append(str(v) == '有'); pp.append(float(q['calcification']))
    yy, pp = np.array(yy), np.array(pp)
    op = float(max(np.unique(pp), key=lambda t: (pp[yy] >= t).mean() - (pp[~yy] >= t).mean())) if len(pp) else 0.15
    M = [json.loads(l) for p in sorted(od.glob('manifest*.jsonl')) for l in open(p, encoding='utf-8') if l.strip()]
    used = set()
    for l in open(od / 'pairs_proj.jsonl', encoding='utf-8'):
        if l.strip():
            used.add(json.loads(l)['pos'])
    for grp in ('calcification in the reference', 'no calcification in the reference'):
        for sub in ('all frames', 'frames in pairs_proj'):
            o_, p_ = [], []
            for q in M:
                r = tr.get(q['image_path']); xp = str(od / q['pos'])
                if r is None or q['img'] not in pr or xp not in pr:
                    continue
                c = str(X.parse(r['reference_report']).get('calcification')) == '有'
                if c != (grp.startswith('calcification')) or (sub != 'all frames' and xp not in used):
                    continue
                o_.append(pr[q['img']]['calcification'][ic]); p_.append(pr[xp]['calcification'][ic])
            o_, p_ = np.array(o_), np.array(p_)
            if len(o_):
                print(f'[s4diag (iii) {a.tag}] {grp}, {sub} (n {len(o_)}): P(calcification) original {o_.mean():.3f} vs repainted positive {p_.mean():.3f}; '
                      f'above the operating point {op:.3f}: original {np.mean(o_ >= op):.3f}, repainted {np.mean(p_ >= op):.3f}; lost (orig above, x+ below) '
                      f'{np.mean((o_ >= op) & (p_ < op)):.3f}, gained {np.mean((o_ < op) & (p_ >= op)):.3f}', flush=True)
    # (iv) pairs by edited descriptor, direction, reference calcification
    dirs = {}
    for q in M:
        dirs.setdefault(q['image_path'], set()).add(q['dir'])
    cnt = Counter(); fr = Counter()
    for l in open(od / 'pairs_proj.jsonl', encoding='utf-8'):
        if l.strip():
            q = json.loads(l); r = tr.get(q['image_path'])
            if r is None:
                continue
            c = 'calc+' if str(X.parse(r['reference_report']).get('calcification')) == '有' else 'calc-'
            d = '/'.join(sorted(dirs.get(q['image_path'], {'?'}))); fr[c, d] += 1
            for e in q['edits']:
                cnt[c, d, '+'.join(k for k, _ in e)] += 1
    print('[s4diag (iv) frames] ' + ', '.join(f'{c} {d}: {n}' for (c, d), n in sorted(fr.items())), flush=True)
    for c in ('calc+', 'calc-'):
        print(f'[s4diag (iv) negatives, {c} frames] ' + ', '.join(f'{d} {k}: {n}' for (cc, d, k), n in sorted(cnt.items()) if cc == c), flush=True)


if __name__ == '__main__':
    main()
