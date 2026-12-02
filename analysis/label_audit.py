#!/usr/bin/env python3
"""Label audit (10-27, clinical-context shortcut, "task and label source" level; aggregates only, CPU).
Question: does the radiologist's BI-RADS depend on the recorded size beyond the morphology the same radiologist wrote down?
If it does, following the size is partly label-consistent; if it does not, the generator's reliance on the size is a shortcut.
Probes on the training split, evaluated on validation (and 5-fold patient-grouped CV over train+val for stability):
P(Y | D) with the 7 reference descriptors one-hot, P(Y | D, S) adding log area / log aspect / has-size, P(Y | S) alone.
Reports log-loss (nats), the plug-in conditional information I(Y; S | D) = H(Y|D) - H(Y|D,S) and I(Y; D | S), 6-class quadratic
kappa (expected-cost decision) and 4a+ AUROC."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path
from esd_lc import meta_ab
from esd_ef import split_prompt

KEYS = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo')
BI = ['2', '3', '4a', '4b', '4c', '5']


def load(split):
    out = []
    for l in open(f'{T0.MAN}/{split}.jsonl', encoding='utf-8'):
        if not l.strip():
            continue
        r = json.loads(l); p = X.parse(r['reference_report']); b = str(p.get('birads'))
        if b == '6':
            b = '5'
        if b not in BI:
            continue
        ab = meta_ab(split_prompt(r['input_prompt'])[1])
        out.append({'pid': str(r['patient_id']), 'y': BI.index(b), 'd': [str(p.get(k)) for k in KEYS],
                    's': [math.log(ab[0] * ab[1]), math.log(ab[0] / ab[1]), 1.0] if ab else [0.0, 0.0, 0.0]})
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score, cohen_kappa_score
    from sklearn.model_selection import GroupKFold
    tr, va = load('train'), load('val'); allr = tr + va
    levels = [sorted({r['d'][k] for r in allr}) for k in range(len(KEYS))]
    def D(rs):
        return np.array([[1.0 if r['d'][k] == v else 0.0 for k in range(len(KEYS)) for v in levels[k]] for r in rs])
    def S(rs):
        return np.array([r['s'] for r in rs])
    feats = {'size only': lambda rs: S(rs), 'descriptors': lambda rs: D(rs), 'descriptors+size': lambda rs: np.hstack([D(rs), S(rs)])}
    cost = (np.arange(6)[:, None] - np.arange(6)[None, :]) ** 2

    def evaluate(rtr, rte):
        ytr = np.array([r['y'] for r in rtr]); yte = np.array([r['y'] for r in rte]); res = {}
        mu_s, sd_s = S(rtr).mean(0), S(rtr).std(0) + 1e-6
        for name, f in feats.items():
            Xtr, Xte = f(rtr), f(rte)
            if 'size' in name:
                k = 3; Xtr = Xtr.copy(); Xte = Xte.copy(); Xtr[:, -k:] = (Xtr[:, -k:] - mu_s) / sd_s; Xte[:, -k:] = (Xte[:, -k:] - mu_s) / sd_s
            m = LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr)
            P = np.zeros((len(Xte), 6)); P[:, m.classes_] = m.predict_proba(Xte)
            pred = (P @ cost).argmin(1)
            res[name] = (log_loss(yte, np.clip(P, 1e-6, 1), labels=list(range(6))), cohen_kappa_score(yte, pred, weights='quadratic'),
                         roc_auc_score(yte >= 2, P[:, 2:].sum(1)) if 0 < (yte >= 2).sum() < len(yte) else float('nan'))
        return res

    r = evaluate(tr, va)
    print(f'[label audit] train {len(tr)} / val {len(va)} reports; with a recorded size: train {sum(x["s"][2] > 0 for x in tr)}, val {sum(x["s"][2] > 0 for x in va)}', flush=True)
    for k, (ll, kp, au) in r.items():
        print(f'[label audit val] {k:16s} log-loss {ll:.4f} nats | quadratic kappa {kp:.3f} | 4a+ AUROC {au:.3f}', flush=True)
    print(f'[label audit val] I(Y;S|D) = {r["descriptors"][0] - r["descriptors+size"][0]:+.4f} nats | I(Y;D|S) = {r["size only"][0] - r["descriptors+size"][0]:+.4f} nats', flush=True)
    gk = GroupKFold(n_splits=5); groups = [x['pid'] for x in allr]; acc = {k: [] for k in feats}
    for a_idx, b_idx in gk.split(allr, groups=groups):
        rr = evaluate([allr[i] for i in a_idx], [allr[i] for i in b_idx])
        for k in feats:
            acc[k].append(rr[k])
    m = {k: np.mean(np.array(v), 0) for k, v in acc.items()}
    for k, (ll, kp, au) in m.items():
        print(f'[label audit cv5] {k:16s} log-loss {ll:.4f} nats | quadratic kappa {kp:.3f} | 4a+ AUROC {au:.3f}', flush=True)
    d = [a[0] - b[0] for a, b in zip(acc['descriptors'], acc['descriptors+size'])]
    print(f'[label audit cv5] I(Y;S|D) per fold {", ".join(f"{x:+.4f}" for x in d)} | mean {np.mean(d):+.4f} nats', flush=True)


if __name__ == '__main__':
    main()
