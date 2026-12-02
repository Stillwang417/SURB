#!/usr/bin/env python3
"""Explicit image evidence for the generator (validation only, aggregates only). From the probe ladder's cached features of the
deployed model's own (frozen) eye, linear heads give calibrated probabilities of the lexicon descriptors and of BI-RADS:
cross-fitted (5 patient-grouped folds) for every training row, a full-training fit for validation rows and for the blank image.
The generator never sees a probability that was fitted on its own row. Output: out/eyes/evid_<SET>.jsonl, one line per image
path ({'img', 'p': {descriptor: prob}, 'bi': [6 probs]}), plus the cross-fitted head quality on the training split.
Usage: eyes_evid.py [--set rel720] [--C 0.03]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_probe as EP
import eyes as E
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path

SETS = {'rel720': ['fix720', 'les720', 'rel720'], 'les720': ['fix720', 'les720'], 'dep256': ['dep256']}
DESC = ['margin_unclear', 'shape_irregular', 'orient_vertical', 'calcification', 'vascularity', 'posterior_any', 'echo_anechoic']


def head(C, multi=False):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(n_components=256, random_state=0), LogisticRegression(C=C, max_iter=4000))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='rel720'); ap.add_argument('--C', type=float, default=0.03); a = ap.parse_args()
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score, log_loss
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    F = {s: dict(np.load(EP.OUT / f'probe_feats_{s}.npz')) for s in ('train', 'val')}
    Xs = {s: np.concatenate([F[s][k] for k in SETS[a.set]], 1) for s in F}
    Y = {s: [EP.labels(X.parse(r['reference_report'])) for r in rows[s]] for s in rows}
    g = np.array([str(r['patient_id']) for r in rows['train']])
    import torch
    enc = EP.load_encoder(torch.device('cpu')); proc = EP.HuluMedProcessorCompat(str(EP.B), image_max_size=E.BIG)   # blank image, on CPU
    im = E.rgb(T0.G.BLANK_IMG); W, H = im.size; b = E.lesion_box(im, None)
    T = EP.tokens(enc, proc, E.thumb(im, 720), True, torch.device('cpu')); les, rel = EP.lesion_feats(T, b, W, H)
    blank = {'fix720': T.reshape(-1, 1152).mean(0), 'les720': les, 'rel720': rel, 'dep256': EP.tokens(enc, proc, E.thumb(im, 256), False, torch.device('cpu')).reshape(-1, 1152).mean(0)}
    Xb = np.concatenate([blank[k] for k in SETS[a.set]])[None]
    P = {'train': [dict() for _ in rows['train']], 'val': [dict() for _ in rows['val']], 'blank': [dict()]}; qual = []
    for t in DESC + ['birads']:
        itr = np.array([i for i, y in enumerate(Y['train']) if y[t] is not None]); ytr = np.array([Y['train'][i][t] for i in itr])
        oof = np.zeros((len(itr), 6 if t == 'birads' else 2))
        for tr, te in GroupKFold(5).split(itr, ytr, g[itr]):
            m = head(a.C).fit(Xs['train'][itr[tr]], ytr[tr]); pr = m.predict_proba(Xs['train'][itr[te]])
            oof[np.ix_(te, m.classes_)] = pr
        m = head(a.C).fit(Xs['train'][itr], ytr); pv = np.zeros((len(rows['val']), oof.shape[1])); pv[:, m.classes_] = m.predict_proba(Xs['val'])
        pb = np.zeros((1, oof.shape[1])); pb[:, m.classes_] = m.predict_proba(Xb)
        full_tr = np.zeros((len(rows['train']), oof.shape[1])); full_tr[:] = np.nan; full_tr[itr] = oof
        for name, arr in (('train', full_tr), ('val', pv), ('blank', pb)):
            for i in range(len(arr)):
                if not np.isnan(arr[i]).any():
                    P[name][i][t] = arr[i].tolist() if t == 'birads' else float(arr[i, 1])
        iva = np.array([i for i, y in enumerate(Y['val']) if y[t] is not None]); yva = np.array([Y['val'][i][t] for i in iva])
        if t == 'birads':
            qual.append(f"birads oof log-loss {log_loss(ytr, np.clip(oof, 1e-6, 1), labels=list(range(6))):.3f} val {log_loss(yva, np.clip(pv[iva], 1e-6, 1), labels=list(range(6))):.3f}")
        else:
            qual.append(f"{t} oof AUROC {roc_auc_score(ytr, oof[:, 1]):.3f} val {roc_auc_score(yva, pv[iva, 1]):.3f} mean p blank {pb[0, 1]:.3f}")
    out = EP.OUT / f'evid_{a.set}.jsonl'
    with open(out, 'w', encoding='utf-8') as f:
        for name in ('train', 'val'):
            for r, p in zip(rows[name], P[name]):
                f.write(json.dumps({'img': r['image_path'], 'split': name, 'p': {k: v for k, v in p.items() if k != 'birads'}, 'bi': p.get('birads')}, ensure_ascii=False) + '\n')
        f.write(json.dumps({'img': T0.G.BLANK_IMG, 'split': 'blank', 'p': {k: v for k, v in P['blank'][0].items() if k != 'birads'}, 'bi': P['blank'][0].get('birads')}) + '\n')
    print(f'[evid {a.set}] ' + ' | '.join(qual), flush=True)


if __name__ == '__main__':
    main()
