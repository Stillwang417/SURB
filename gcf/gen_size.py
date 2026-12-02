#!/usr/bin/env python3
"""gen_size.py (CPU; 10-31): the size-balance check of proposition 37(iii) on the gated candidates of one sample tag, for one or more
gate runs (OUT/samples_<tag>/gates<NAME>.jsonl from gen_gates.py --lock T --name NAME; NAME '' is the default run).
Per run, by edit direction (up: towards the suspicious value; down) and overall:
  coverage: frames with >= 1 accepted negative, of all gated frames;
  first order, on the accepted negatives: mean dla, dla = log area(x-) - log area(x+), and P(dla > 0) (+ ties / 2), the AUC of a
     size-only reader that knows the size of x+; proposition 37(iii) needs E[dla | what the reader sees] = 0;
  second order: mean dla^2 (the (H/2) E dla^2 term) and P(z_neg > z_pos) (+ ties / 2), the AUC of a size-only reader that compares
     the lesion size in the image with the record (the licence z of gen_gates.py); 0.5 means the record does not betray the edit;
  95% intervals: 1000 bootstrap resamples of frames (seed 0);
  by the edited descriptors: n, mean dla, P(dla > 0);
  the pool the lock selects from (A1, effect, keep and licence pass; any size change): dla quantiles 5/25/50/75/95%.
Direction-balanced selection of every run (_bal15 from the +-15% run, _bal30 from _l30): within each edit direction the accepted
negatives, sorted by dla, lose their most extreme value on the side of the mean while that brings the mean closer to 0; the same
report for the selection, and pairs_bal15.jsonl / pairs_bal30.jsonl (evidence lines in evid_gen.jsonl / evid_gen_l30.jsonl).
Aggregates only on stdout. Usage: gen_size.py --tag smcfull [--names ,_l30]"""
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/gen')


def boot(groups, stat, B=1000, seed=0):
    """point estimate and 95% interval of stat over the pooled values of frame groups resampled with replacement"""
    groups = [g for g in groups if len(g)]
    if not groups:
        return float('nan'), float('nan'), float('nan')
    est = stat(np.concatenate(groups)); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        idx = rng.integers(0, len(groups), len(groups)); bs.append(stat(np.concatenate([groups[i] for i in idx])))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def auc_pos(v):
    """P(v > 0) + P(v = 0) / 2"""
    return float(np.mean((v > 0) + 0.5 * (v == 0)))


def fmt(t, d=3):
    return f'{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]'


def analyse(rows, label):
    """the report lines of one gate run (rows of gates<NAME>.jsonl)"""
    out, fr = [], defaultdict(list)
    for q in rows:
        fr[(q['image_path'], q['frac'])].append(q)
    for d in ('all', 'up', 'down'):
        F = {k: v for k, v in fr.items() if d == 'all' or v[0]['dir'] == d}
        acc = {k: [q for q in v if q['accept'] and q.get('dla') is not None] for k, v in F.items()}
        nf, ncov = len(F), sum(bool(v) for v in acc.values()); na = sum(len(v) for v in acc.values())
        out.append(f'{label} {d}: frames {nf}, with >= 1 accepted {ncov} ({ncov / max(nf, 1):.1%}); accepted negatives {na}')
        if not na:
            continue
        g = [np.array([q['dla'] for q in v], float) for v in acc.values()]
        zg = [np.array([float(q['z_neg'] > q['z_pos']) + 0.5 * float(q['z_neg'] == q['z_pos']) for q in v
                        if q.get('z_neg') is not None and q.get('z_pos') is not None
                        and math.isfinite(q['z_neg']) and math.isfinite(q['z_pos'])], float) for v in acc.values()]
        nz = sum(len(z) for z in zg)
        out.append(f'{label} {d}: first order mean dla {fmt(boot(g, np.mean))}, P(dla>0) {fmt(boot(g, auc_pos))}; '
                   f'second order mean dla^2 {fmt(boot(g, lambda v: float(np.mean(v ** 2))), 4)}, '
                   f'P(z_neg>z_pos) {fmt(boot(zg, np.mean)) if nz else "n/a"} (n {nz})')
        by = defaultdict(list)
        for v in acc.values():
            for q in v:
                by['+'.join(k for k, _ in q['e'])].append(q['dla'])
        out.append(f'{label} {d}: by edited descriptor ' + '; '.join(
            f'{k} n {len(v)} mean {np.mean(v):+.3f} P>0 {auc_pos(np.array(v)):.2f}' for k, v in sorted(by.items(), key=lambda t: -len(t[1]))))
        pool = np.array([q['dla'] for v in F.values() for q in v
                         if q['A1'] and q['A2_eff'] and q['A2_keep'] and q.get('lic_neg') and q['A3'] and q.get('dla') is not None], float)
        if len(pool):
            out.append(f'{label} {d}: pool before the size bound n {len(pool)}, dla quantiles 5/25/50/75/95% '
                       + ' / '.join(f'{x:+.3f}' for x in np.percentile(pool, [5, 25, 50, 75, 95]))
                       + f'; share within log 1.15 {np.mean(np.abs(pool) <= math.log(1.15)):.1%}, within log 1.3 {np.mean(np.abs(pool) <= math.log(1.3)):.1%}')
    return out


def balance(rows):
    """direction-balanced selection: per direction, trim the extreme dla on the side of the mean while |mean| decreases; returns
    the rows with accept restricted to the selection, and the selected negatives"""
    sel = set()
    for d in ('up', 'down'):
        acc = sorted((q for q in rows if q['accept'] and q['dir'] == d and q.get('dla') is not None), key=lambda q: q['dla'])
        lo, hi = 0, len(acc); tot = sum(q['dla'] for q in acc)
        while hi - lo > 1:
            m = tot / (hi - lo); j = hi - 1 if m > 0 else lo
            nt = tot - acc[j]['dla']
            if m == 0 or abs(nt / (hi - lo - 1)) >= abs(m):
                break
            tot = nt; hi, lo = (hi - 1, lo) if m > 0 else (hi, lo + 1)
        sel |= {q['neg'] for q in acc[lo:hi]}
    return [dict(q, accept=bool(q['accept'] and q['neg'] in sel)) for q in rows], sel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--names', default='')
    a = ap.parse_args()
    for nm in a.names.split(','):
        p = f'{OUT}/samples_{a.tag}/gates{nm}.jsonl'
        rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
        miss = sum('dla' not in q for q in rows)
        print(f'[gen size {a.tag}{nm}] {p}: candidates {len(rows)}' + (f'; {miss} rows without dla (gates run before 10-31)' if miss else ''), flush=True)
        for line in analyse(rows, f'[gen size {a.tag}{nm or "_l15"}]'):
            print(line, flush=True)
        if not miss:
            bn = '_bal30' if nm == '_l30' else '_bal15'; brows, sel = balance(rows); od = Path(OUT) / f'samples_{a.tag}'
            ab = {str(od / x) for x in sel}; nl = 0
            with open(od / f'pairs{bn}.jsonl', 'w', encoding='utf-8') as fh:
                for l in open(od / f'pairs{nm}.jsonl', encoding='utf-8'):
                    if l.strip():
                        q = json.loads(l); kept = [(n, e) for n, e in zip(q['negs'], q['edits']) if n in ab]
                        if kept:
                            q['negs'], q['edits'] = [n for n, _ in kept], [e for _, e in kept]
                            fh.write(json.dumps(q, ensure_ascii=False) + '\n'); nl += 1
            print(f'[gen size {a.tag}{bn}] direction-balanced selection of {p}: negatives kept {len(sel)}; pairs{bn}.jsonl frames {nl}',
                  flush=True)
            for line in analyse(brows, f'[gen size {a.tag}{bn}]'):
                print(line, flush=True)


if __name__ == '__main__':
    main()
