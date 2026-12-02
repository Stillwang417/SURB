#!/usr/bin/env python3
"""Conditional probe v5 (10-29 night; gate for a pixel-necessity variant of innovation 1). Does the frame carry label information
beyond the evidence line E, the reading line A and the record C? By lemma 4 of the 10-29 report, the warranted pixel reliance
given (E, A, C) is bounded below by I(X;Y|E,A,C); its V-estimate decides whether pixel-level counterfactual negatives (e.g.
diffusion edits with the evidence line held fixed) are worth training. Same probes as eyes_condprobe4.py (PCA-256 frozen image
features, record features, one-hot reading-line descriptors, logistic regression C=0.3) plus E: the image-only evidence model's
descriptor and BI-RADS probabilities from evid_gcfb.jsonl (cross-fitted on training frames). Reported: kappa and validation
log-loss of each probe, and per-row log-loss gates with a patient bootstrap: I_V(X->Y|C,A) (repeat of v4), I_V(X->Y|E,A,C)
(the gate), I_V(E->Y|X,A,C), I_V(E->Y|A,C), I_V(X->Y|E). Validation only, aggregates only, CPU.
Usage: eyes_condprobe5.py [--sets rel720,dep256] [--reps 1000]"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_probe as EP
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path
from esd_ef import split_prompt
from eyes_condprobe import SETS, BI, meta_feats
from eyes_condprobe4 import first_line, a_tokens

EVID = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default='rel720,dep256'); ap.add_argument('--reps', type=int, default=1000); a = ap.parse_args()
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import log_loss
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip())
                if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    lab = {s: [EP.labels(X.parse(r['reference_report']))['birads'] for r in rows[s]] for s in rows}
    ev = {}
    for q in (json.loads(l) for l in open(EVID, encoding='utf-8') if l.strip()):
        ev[str(q['img'])] = q; ev[str(img_path(q['img']))] = q
    keys = sorted({k for q in ev.values() for k in q.get('p', {})}); nbi = max(len(q.get('bi') or []) for q in ev.values())

    def evec(r):
        q = ev.get(str(r['image_path'])) or ev.get(str(img_path(r['image_path'])))
        if q is None:
            return None
        p = q.get('p', {}); b = [float(v) for v in (q.get('bi') or [])]
        return np.array([float(p.get(k, 0.0)) for k in keys] + b + [0.0] * (nbi - len(b)))
    Ev = {s: [evec(r) for r in rows[s]] for s in rows}
    miss = {s: sum(v is None for v in Ev[s]) for s in rows}
    M = {s: np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows[s]]) for s in rows}
    Ltxt = {s: [first_line(r.get('input_prompt', '')) for r in rows[s]] for s in rows}
    cnt = Counter(t for l in Ltxt['train'] for t in set(a_tokens(l)))
    vocab = sorted(t for t, c in cnt.items() if c >= 5); vi = {t: j for j, t in enumerate(vocab)}

    def avec(l):
        v = np.zeros(len(vocab))
        for t in a_tokens(l):
            if t in vi:
                v[vi[t]] = 1.0
        return v
    A = {s: np.array([avec(l) for l in Ltxt[s]]) for s in rows}
    E = {s: np.array([v if v is not None else np.zeros(len(keys) + nbi) for v in Ev[s]]) for s in rows}
    itr = np.array([i for i, y in enumerate(lab['train']) if y is not None and Ev['train'][i] is not None])
    iva = np.array([i for i, y in enumerate(lab['val']) if y is not None and Ev['val'][i] is not None])
    ytr = np.array([lab['train'][i] for i in itr]); yva = np.array([lab['val'][i] for i in iva])
    nline = {s: sum(l is not None for l in Ltxt[s]) for s in rows}
    print(f'[cond5] evidence keys {len(keys)} + BI-RADS {nbi}; missing evidence train {miss["train"]}, val {miss["val"]}; reading lines '
          f'train {nline["train"]}/{len(rows["train"])}, val {nline["val"]}/{len(rows["val"])}; line vocabulary {len(vocab)}; rows used train {len(itr)}, val {len(iva)}', flush=True)
    ref = [X.parse(r['reference_report']) for r in rows['val']]; pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2
    pat = defaultdict(list)
    for k, i in enumerate(iva):
        pat[str(rows['val'][i]['patient_id'])].append(k)
    P_ids = list(pat); rng = np.random.default_rng(0)
    draws = [np.array([k for p in rng.choice(P_ids, len(P_ids)) for k in pat[p]]) for _ in range(a.reps)]

    def kap(pred):
        g = {f'{rows["val"][i]["sample_id"]}#{k}': (dict(ref[i], birads=BI[pred[k]]), ref[i]) for k, i in enumerate(iva)}
        return X.metrics(g, list(g))['kappa']
    ci = lambda v: f'[{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]'
    for st in a.sets.split(','):
        F = {s: np.concatenate([dict(np.load(EP.OUT / f'probe_feats_{s}.npz'))[k] for k in SETS[st]], 1) for s in rows}
        sc = StandardScaler().fit(F['train'][itr]); pca = PCA(n_components=256, random_state=0).fit(sc.transform(F['train'][itr]))
        Z = {s: pca.transform(sc.transform(F[s])) / np.sqrt(256) for s in rows}

        def zs(D):
            m = StandardScaler().fit(D['train'][itr])
            return {s: m.transform(D[s]) for s in rows}
        Mz, Az, Ez = zs(M), zs(A), zs(E)
        cfg = {'C': (Mz,), 'CA': (Mz, Az), 'XCA': (Z, Mz, Az), 'E': (Ez,), 'EAC': (Ez, Az, Mz), 'XEAC': (Z, Ez, Az, Mz), 'XE': (Z, Ez), 'X': (Z,)}
        nl, K, ll = {}, {}, {}
        for name, parts in cfg.items():
            Xtr = np.hstack([p['train'][itr] for p in parts]); Xva = np.hstack([p['val'][iva] for p in parts])
            mu = LogisticRegression(C=0.3, max_iter=5000).fit(Xtr, ytr)
            Pu = np.zeros((len(Xva), 6)); Pu[:, mu.classes_] = mu.predict_proba(Xva)
            nl[name] = -np.log(np.clip(Pu[np.arange(len(yva)), yva], 1e-6, 1)); ll[name] = log_loss(yva, np.clip(Pu, 1e-6, 1), labels=list(range(6)))
            mb = LogisticRegression(C=0.3, class_weight='balanced', max_iter=5000).fit(Xtr, ytr)
            Pb = np.zeros((len(Xva), 6)); Pb[:, mb.classes_] = mb.predict_proba(Xva); K[name] = kap((Pb @ cost).argmin(1))
        G = {'I_V(X->Y|C,A)': ('CA', 'XCA'), 'I_V(X->Y|E,A,C) [gate]': ('EAC', 'XEAC'), 'I_V(E->Y|X,A,C)': ('XCA', 'XEAC'),
             'I_V(E->Y|A,C)': ('CA', 'EAC'), 'I_V(X->Y|E)': ('E', 'XE')}
        print(f'[cond5 {st}] kappa: ' + ' | '.join(f'{n} {K[n]:.3f}' for n in cfg), flush=True)
        print(f'[cond5 {st}] log-loss (nats): ' + ' | '.join(f'{n} {ll[n]:.4f}' for n in cfg), flush=True)
        out = []
        for g, (lo, hi) in G.items():
            d = nl[lo] - nl[hi]; bs = np.array([float(np.mean(d[ix])) for ix in draws])
            out.append(f'{g} {np.mean(d):+.4f} {ci(bs)} P(>0) {np.mean(bs > 0):.3f}')
        print(f'[cond5 {st}] gates (per-row log-loss differences, patient bootstrap {a.reps}): ' + ' | '.join(out), flush=True)
    print('[cond5] finished', flush=True)


if __name__ == '__main__':
    main()
