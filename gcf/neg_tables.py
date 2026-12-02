#!/usr/bin/env python3
"""Negative-construction tables v2 (10-30 night; CPU prep for the construction-level innovation 1, before any generator exists).
v1 (neg_tables_v1_20261030.py) reported, per train/val frame, the lesion box, record size, reference descriptors, the evidence
model's reading, and minimal edits under a threshold rule. v2 replaces the rule by the quantities the design note defines:
 (1) cross-modal lock: besides the license rejection rate after rescaling the lesion area by f, the within-pair ranking accuracy
     of the size-consistency statistic z (share of frames whose z rises under the rescale: the InfoNCE critic compares a positive
     and its negatives under the same record) and the limit of the InfoNCE estimator for a critic that sees only the license T,
     E log((K+1)/(1+J)) with J ~ Bin(K, 1 - rho_f).
 (2) gate reliability: AUC of the evidence model's reading against the reference label, per descriptor (as v1).
 (3) minimal sufficient descriptor edit: the Tian-Pearl probability of sufficiency under exogeneity and monotonicity, from the
     cross-fitted descriptor -> BI-RADS probe pi: PS = (pi(d') - pi(d)) / (1 - pi(d)) upward, (pi(d) - pi(d')) / pi(d) downward.
     Availability on a grid of PS thresholds x edit sizes 1-3 x support floors; per-frame tables for the chosen rule (PS >= --ps,
     size <= --max-card, support >= --nmin) -> out/negs/neg_edits_v2_*.jsonl, with a model-free check on supported tuples.
Per-frame tables stay on the training server; aggregates only on stdout. Usage: neg_tables.py [--ps 0.5] [--max-card 3] [--nmin 5] [--K 4]"""
import argparse, itertools, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_probe as EP
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path, ROI_INDEX
from esd_ef import split_prompt
from esd_lc import Geo, meta_ab
from eyes_condprobe import meta_feats

EVID = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl')
OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/negs'))
NOEDIT = {'vascularity'}          # Doppler flow: not reachable by a B-mode lesion edit
NA, OTHER = '缺失', '其他'
FS = (0.5, 0.67, 0.8, 1.25, 1.5, 2.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ps', type=float, default=0.5); ap.add_argument('--max-card', type=int, default=3)
    ap.add_argument('--nmin', type=int, default=5); ap.add_argument('--K', type=int, default=4); ap.add_argument('--min-count', type=int, default=20); a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip())
                if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    P = {s: [X.parse(r['reference_report']) for r in rows[s]] for s in rows}
    L = {s: [EP.labels(p) for p in P[s]] for s in rows}
    D7 = list(X.D7); ED = [k for k in D7 if k not in NOEDIT]
    raw = lambda p, k: None if p.get(k) in (None, '', []) else str(p[k])
    cnt = {k: Counter(v for p in P['train'] for v in [raw(p, k)] if v is not None) for k in D7}
    V = {k: sorted(v for v, c in cnt[k].items() if c >= a.min_count) for k in D7}
    val = lambda p, k: NA if raw(p, k) is None else (raw(p, k) if raw(p, k) in V[k] else OTHER)
    print(f'[neg2] frames train {len(rows["train"])}, val {len(rows["val"])}; editable {ED}; rule PS >= {a.ps}, size <= {a.max_card}, support >= {a.nmin}', flush=True)
    cols = [(k, v) for k in D7 for v in V[k] + [OTHER, NA]]; ci = {c: j for j, c in enumerate(cols)}
    M = {s: np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows[s]]) for s in rows}

    def enc(d, m):
        x = np.zeros(len(cols) + len(m)); x[len(cols):] = m
        for k in D7:
            x[ci[(k, d[k])]] = 1.0
        return x
    Dv = {s: [{k: val(p, k) for k in D7} for p in P[s]] for s in rows}
    tup = lambda d: tuple(d[k] for k in ED)
    sup = Counter(tup(d) for d in Dv['train'])
    pos = defaultdict(int)
    for d, l in zip(Dv['train'], L['train']):
        if l['birads_ge4a'] is not None:
            pos[tup(d)] += l['birads_ge4a']
    nlab = Counter(tup(d) for d, l in zip(Dv['train'], L['train']) if l['birads_ge4a'] is not None)

    # (1) cross-modal lock
    geo = Geo(rows['train']); st = geo.stats
    print(f'[lock] Geo fit on train: {st["n_fit"]} frames, {st["n_res"]} resolutions; median |log area err| {st["mae_log_area"]:.3f}; tau90 {st["tau90"]:.3f}', flush=True)
    lim = lambda rho: sum(math.comb(a.K, j) * (1 - rho) ** j * rho ** (a.K - j) * math.log((a.K + 1) / (1 + j)) for j in range(a.K + 1))
    for s in rows:
        Z, Zf = [], defaultdict(list)
        for r in rows[s]:
            b, meta = geo._raw(r['image_path']), split_prompt(r['input_prompt'])[1]
            if not b or not meta_ab(meta):
                continue
            Z.append(geo.z(geo._meas(b), meta))
            for f in FS:
                Zf[f].append(geo.z(geo._meas(b, np.log(f)), meta))
        Z = np.array(Z); ok = Z <= geo.tau; rate = {f: float(np.mean((np.array(Zf[f]) > geo.tau) & ok) / max(np.mean(ok), 1e-9)) for f in FS}
        print(f'[lock {s}] frames {len(Z)}; license rejection after rescaling area by f: ' + ', '.join(f'{f} {rate[f]:.3f}' for f in FS) +
              ' | within-pair z rises: ' + ', '.join(f'{f} {np.mean(np.array(Zf[f]) > Z):.3f}' for f in FS) +
              f' | InfoNCE limit of a license-only critic, K={a.K} (nats; cap {math.log(a.K + 1):.3f}): ' + ', '.join(f'{f} {lim(rate[f]):.3f}' for f in FS), flush=True)

    # (2) evidence-gate reliability
    ev = {}
    for q in (json.loads(l) for l in open(EVID, encoding='utf-8') if l.strip()):
        ev[str(q['img'])] = q; ev[str(img_path(q['img']))] = q
    E = {s: [ev.get(str(r['image_path'])) or ev.get(str(img_path(r['image_path']))) for r in rows[s]] for s in rows}
    keys = sorted({k for q in ev.values() for k in q.get('p', {})})
    for s in rows:
        out = []
        for t in keys + ['bi>=4a']:
            sc, yy = [], []
            for q, l in zip(E[s], L[s]):
                y = l.get('birads_ge4a' if t == 'bi>=4a' else t)
                if q is None or y is None or (t != 'bi>=4a' and t not in q.get('p', {})):
                    continue
                sc.append(float(sum((q.get('bi') or [0, 0])[2:])) if t == 'bi>=4a' else float(q['p'][t])); yy.append(y)
            if len(set(yy)) == 2:
                out.append(f'{t} {roc_auc_score(yy, sc):.3f}')
        print(f'[gate {s}] AUC ' + ' | '.join(out), flush=True)

    # (3) minimal sufficient descriptor edits under the probability of sufficiency
    def edits(d):
        kn = [k for k in ED if d[k] not in (NA, OTHER)]; out = []
        for n in range(1, a.max_card + 1):
            for ks in itertools.combinations(kn, n):
                for vs in itertools.product(*[[v for v in V[k] if v != d[k]] for k in ks]):
                    out.append(tuple(zip(ks, vs)))
        return out
    psf = lambda p0, p, y: (p - p0) / max(1 - p0, 1e-6) if y == 0 else (p0 - p) / max(p0, 1e-6)
    pid = {s: np.array([str(r['patient_id']) for r in rows[s]]) for s in rows}
    yb = {s: np.array([-1 if l['birads_ge4a'] is None else l['birads_ge4a'] for l in L[s]]) for s in rows}
    Xs = {s: np.array([enc(d, m) for d, m in zip(Dv[s], M[s])]) for s in rows}
    itr = np.where(yb['train'] >= 0)[0]
    plan = {'train': [(itr[te], itr[tr]) for tr, te in GroupKFold(5).split(itr, groups=pid['train'][itr])],
            'val': [(np.where(yb['val'] >= 0)[0], itr)]}
    TH, NM = (0.3, 0.5, 0.7), (0, 5, 10)
    for s in rows:
        res = {}
        for ev_ix, fit_ix in plan[s]:
            mb = LogisticRegression(C=1.0, max_iter=5000).fit(Xs['train'][fit_ix], yb['train'][fit_ix])
            E_list = [(i, e) for i in ev_ix for e in [()] + edits(Dv[s][i])]
            Xe = []
            for i, e in E_list:
                d = dict(Dv[s][i]); d.update(dict(e)); Xe.append(enc(d, M[s][i]))
            pb = mb.predict_proba(np.array(Xe))[:, 1]
            for (i, e), p in zip(E_list, pb):
                res.setdefault(i, []).append((e, float(p)))
        grid = Counter(); ndir = Counter(); incon = Counter(); per_key = Counter(); emp_ok, emp_rate, ps_hist = [], [], Counter()
        fe = open(OUT / f'neg_edits_v2_{s}.jsonl', 'w', encoding='utf-8')
        for i, lst in sorted(res.items()):
            r, d, y = rows[s][i], Dv[s][i], int(yb[s][i]); dr = 'down' if y == 1 else 'up'
            (e0, p0), rest = lst[0], lst[1:]; ndir[dr] += 1; incon[dr] += (p0 >= 0.5) != (y == 1)
            sc = [(e, p, psf(p0, p, y), sup[tup({**d, **dict(e)})]) for e, p in rest]
            for th in TH:
                for nm in NM:
                    m = min((len(e) for e, p, q, n in sc if q >= th and n >= nm), default=0)
                    for c in range(1, a.max_card + 1):
                        grid[(dr, th, nm, c)] += 0 < m <= c
            ok = [t for t in sc if t[2] >= a.ps and t[3] >= a.nmin]; m = min((len(t[0]) for t in ok), default=0)
            best = sorted([t for t in ok if len(t[0]) == m], key=lambda t: (-t[3], -t[2]))
            if best:
                for k, v in best[0][0]:
                    per_key[(k, dr)] += 1
                ps_hist[min(int(best[0][2] * 10), 9)] += 1
                for e, p, q, n in best:
                    t2 = tup({**d, **dict(e)}); n2 = nlab[t2]
                    if n2 >= 10:
                        rt = pos[t2] / n2; emp_ok.append(int((rt >= 0.5) == (y == 0))); emp_rate.append(rt if y == 0 else 1 - rt)
            fe.write(json.dumps({'image_path': r['image_path'], 'dir': dr, 'y_ge4a': y, 'p0': round(p0, 4), 'consistent': bool((p0 >= 0.5) == (y == 1)), 'm': m,
                                 'edits': [{'e': [list(kv) for kv in e], 'p': round(p, 4), 'ps': round(q, 4), 'support': n} for e, p, q, n in best[:8]]},
                                ensure_ascii=False) + '\n')
        fe.close()
        for dr in ('up', 'down'):
            cells = [f'PS>={th}: ' + ' / '.join(','.join(str(grid[(dr, th, nm, c)]) for c in range(1, a.max_card + 1)) for nm in NM) for th in TH]
            print(f'[edit2 {s} {dr}] frames {ndir[dr]} (probe disagrees with label {incon[dr]}); available with size <=1,2,3 at support >= {NM}: ' + ' | '.join(cells), flush=True)
        print(f'[edit2 {s}] chosen rule: first-choice keys ' + ', '.join(f'{k}/{dr} {c}' for (k, dr), c in per_key.most_common()) +
              f'; PS of the first choice (deciles) {dict(sorted(ps_hist.items()))}; model-free check on tuples with >= 10 labelled frames: '
              f'flipped side {np.mean(emp_ok) if emp_ok else float("nan"):.3f}, mean empirical rate of the new category {np.mean(emp_rate) if emp_rate else float("nan"):.3f} (n {len(emp_ok)})', flush=True)
    print('[neg2] finished', flush=True)


if __name__ == '__main__':
    main()
