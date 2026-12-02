#!/usr/bin/env python3
"""eyes_seedperm.py (CPU; 11-02): seed-level permutation tests for stage 4 of innovation 1, from the per-seed score files written by
eyes_score.py (reveal_status/eyes_<model>_<seed>.txt; validation only, aggregates only). For each quantity it prints the per-seed
values of A and B, the mean difference A - B, and two two-sided p values:
  unpaired: all splits of the pooled seed values into two groups of the original sizes (as on 11-01);
  paired: all sign flips of the per-seed differences (within a seed, A and B share the start point and the randomness).
Quantities: kappa and sensitivity for BI-RADS >= 4a with the own record (none) and a swapped record (swap); kappa with the own record
and a blank image (metaonly, the record-only reading); rare-class F1 of the seven descriptors with the own record.
Usage: eyes_seedperm.py A B1[,B2,...] [--seeds s42,s1337,s2024,s7,s99,s314]"""
import argparse, itertools, math, re
from pathlib import Path

ST = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_status'))
DESC = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo')
NUM = r'(-?[0-9.]+|nan)'


def read(m, s):
    t = (ST / f'eyes_{m}_{s}.txt').read_text(encoding='utf-8'); q = {}
    for c in ('none', 'swap', 'metaonly'):
        x = re.search(rf'\] {c}\s+n=\d+ kappa {NUM} sens4a {NUM}', t)
        if x:
            q['kappa', c], q['sens4a', c] = float(x.group(1)), float(x.group(2))
    x = re.search(r'descriptors none macroF1/rareF1: (.*)', t)
    if x:
        for k, _, rf in re.findall(rf'(\w+) {NUM}/{NUM}\(n\+\d+\)', x.group(1)):
            if k in DESC:
                q['rareF1', k] = float(rf)
    return q


def perm(a, b):
    obs = sum(a) / len(a) - sum(b) / len(b); pool = a + b; hit = tot = 0
    for idx in itertools.combinations(range(len(pool)), len(a)):
        x = [pool[i] for i in idx]; y = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1; hit += abs(sum(x) / len(x) - sum(y) / len(y)) >= abs(obs) - 1e-12
    d = [u - v for u, v in zip(a, b)]; md = sum(d) / len(d); h2 = t2 = 0
    for sg in itertools.product((1, -1), repeat=len(d)):
        t2 += 1; h2 += abs(sum(g * v for g, v in zip(sg, d)) / len(d)) >= abs(md) - 1e-12
    return obs, hit / tot, h2 / t2, tot, t2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('A'); ap.add_argument('B'); ap.add_argument('--seeds', default='s42,s1337,s2024')
    a = ap.parse_args(); seeds = a.seeds.split(','); MS = [a.A] + a.B.split(',')
    Q = {m: {s: read(m, s) for s in seeds} for m in MS}
    keys = [('kappa', 'none'), ('kappa', 'swap'), ('sens4a', 'none'), ('sens4a', 'swap'), ('kappa', 'metaonly')] + [('rareF1', k) for k in DESC]
    print(f"[seedperm] {a.A} vs {','.join(MS[1:])}; seeds {','.join(seeds)}; p two-sided, unpaired = all splits of the pooled seeds, "
          f"paired = all sign flips", flush=True)
    for b in MS[1:]:
        for k in keys:
            va = [Q[a.A][s].get(k, math.nan) for s in seeds]; vb = [Q[b][s].get(k, math.nan) for s in seeds]
            ok = [i for i in range(len(seeds)) if math.isfinite(va[i]) and math.isfinite(vb[i])]
            if len(ok) < 2:
                print(f'[seedperm {a.A} - {b}] {k[0]} {k[1]}: fewer than 2 seeds with both values', flush=True)
                continue
            obs, pu, pp, nu, npf = perm([va[i] for i in ok], [vb[i] for i in ok])
            print(f"[seedperm {a.A} - {b}] {k[0]} {k[1]}: diff {obs:+.3f}; p unpaired {pu:.3f} ({nu} splits), paired {pp:.3f} "
                  f"({npf} flips), seeds {len(ok)} | A {' '.join(f'{v:.3f}' for v in va)} | B {' '.join(f'{v:.3f}' for v in vb)}", flush=True)


if __name__ == '__main__':
    main()
