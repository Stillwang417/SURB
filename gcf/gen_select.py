#!/usr/bin/env python3
"""gen_select.py (CPU; 10-31): the projection rule for choosing negatives among the gated candidates, the acceptance-stage analogue
of definition 32 and proposition 34. Proposition 37 needs its keep and size conditions only in expectation, so per pair only the
conditions that define a counterfactual are kept, the candidate closest to the original is taken, and the size is balanced over the
selection. Input: gates<NAME>.jsonl of a gen_gates.py run with --keep_flip 6 (keep never binds; rows carry n_flip) and --lock 1.3.
  per pair: the run's accept, i.e. A1 (positive fidelity), the target edit reached, the licence and |dla| <= log 1.3;
  per frame and target edit: the accepted candidate with the fewest non-edited readings changed (n_flip), then the smallest |dla|;
  per direction: the size balance of gen_size.balance (trim the extreme dla on the side of the mean while |mean| decreases).
Writes pairs_proj.jsonl (pairs<NAME>.jsonl restricted to the selection; evidence lines in evid_gen<NAME>.jsonl). Aggregates only on
stdout: coverage by direction, n_flip of the selection, then the gen_size report of the selection.
Usage: gen_select.py --tag smcfull [--name _sel]"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_size as GZ


def select(rows):
    """closest accepted candidate per frame and target edit, then the per-direction size balance; returns rows with accept restricted
    to the selection, and the selected negatives"""
    best = {}
    for q in rows:
        if q['accept'] and q.get('dla') is not None:
            k = (q['image_path'], q['frac'], json.dumps(q['e'])); c = (q.get('n_flip', 0), abs(q['dla']))
            if k not in best or c < best[k][0]:
                best[k] = (c, q)
    chosen = {v[1]['neg'] for v in best.values()}
    return GZ.balance([dict(q, accept=bool(q['accept'] and q['neg'] in chosen)) for q in rows])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--name', default='_sel')
    a = ap.parse_args(); od = Path(GZ.OUT) / f'samples_{a.tag}'
    rows = [json.loads(l) for l in open(od / f'gates{a.name}.jsonl', encoding='utf-8') if l.strip()]
    if any('n_flip' not in q or 'dla' not in q for q in rows):
        raise SystemExit(f'gates{a.name}.jsonl lacks n_flip or dla: run gen_gates.py with --keep_flip')
    srows, sel = select(rows); ab = {str(od / x) for x in sel}; nl = 0
    with open(od / 'pairs_proj.jsonl', 'w', encoding='utf-8') as fh:
        for l in open(od / f'pairs{a.name}.jsonl', encoding='utf-8'):
            if l.strip():
                q = json.loads(l); kept = [(n, e) for n, e in zip(q['negs'], q['edits']) if n in ab]
                if kept:
                    q['negs'], q['edits'] = [n for n, _ in kept], [e for _, e in kept]
                    fh.write(json.dumps(q, ensure_ascii=False) + '\n'); nl += 1
    S = [q for q in srows if q['accept']]; fl = Counter(min(q['n_flip'], 3) for q in S)
    print(f'[gen select {a.tag}] gates{a.name}.jsonl candidates {len(rows)}, run-accepted {sum(q["accept"] for q in rows)}; '
          f'selected negatives {len(S)}; pairs_proj.jsonl frames {nl}', flush=True)
    print(f'[gen select {a.tag}] non-edited readings changed in the selection: mean {np.mean([q["n_flip"] for q in S]) if S else float("nan"):.2f}; '
          + ', '.join(f'{k if k < 3 else ">=3"}: {fl[k] / max(len(S), 1):.0%}' for k in range(4)), flush=True)
    for line in GZ.analyse(srows, f'[gen select {a.tag}_proj]'):
        print(line, flush=True)


if __name__ == '__main__':
    main()
