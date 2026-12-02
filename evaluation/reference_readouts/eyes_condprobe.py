#!/usr/bin/env python3
"""Conditional probe (validation only, aggregates only): how much does the image add beyond the metadata, and does the deployed
generator realise it? Linear BI-RADS probes on the cached frozen-eye features (probe ladder) and on the metadata fields that the
prompt carries (recorded size: log area, log aspect, has-size; age; side), fitted on the training split.
Reports, per input: 6-class kappa (esd_lib.metrics, expected-quadratic-cost decision) and validation log-loss (unweighted fit);
the log-loss gap meta-only minus image+meta is a plug-in estimate of I(Y; phi(X) | C) in nats (a lower bound up to probe
misspecification). Also with another patient's metadata (motiv val_swap prompts) to show what the image buys under wrong metadata.
Usage: eyes_condprobe.py [--set rel720]"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_probe as EP
import esd_train as T0
import esd_lib as X
import esd_gpu as GG
from esd_s2 import img_path
from esd_lc import meta_ab
from esd_ef import split_prompt

SETS = {'rel720': ['fix720', 'les720', 'rel720'], 'dep256': ['dep256']}
BI = ['2', '3', '4a', '4b', '4c', '5']


def meta_feats(meta_text):
    ab = meta_ab(meta_text); age = re.search(r'年龄[：:]\s*(\d+)', meta_text or ''); side = re.search(r'(左|右)乳', meta_text or '')
    la = math.log(ab[0] * ab[1]) if ab else 0.0; asp = math.log(ab[0] / ab[1]) if ab else 0.0
    return [la, asp, float(bool(ab)), (float(age.group(1)) - 45) / 12 if age else 0.0, float(bool(age)),
            1.0 if side and side.group(1) == '左' else 0.0, 1.0 if side and side.group(1) == '右' else 0.0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='rel720'); a = ap.parse_args()
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import log_loss
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    F = {s: np.concatenate([dict(np.load(EP.OUT / f'probe_feats_{s}.npz'))[k] for k in SETS[a.set]], 1) for s in rows}
    lab = {s: [EP.labels(X.parse(r['reference_report']))['birads'] for r in rows[s]] for s in rows}
    swp = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv/val_swap.jsonl'), encoding='utf-8') if l.strip()}
    getm = lambda p: (GG.META_RE.search(p).group(0) if GG.META_RE.search(p) else '')
    M = {'train': np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows['train']]),
         'val': np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows['val']]),
         'valswap': np.array([meta_feats(getm(swp.get(str(r['sample_id']), ''))) for r in rows['val']])}
    itr = np.array([i for i, y in enumerate(lab['train']) if y is not None]); iva = np.array([i for i, y in enumerate(lab['val']) if y is not None])
    ytr = np.array([lab['train'][i] for i in itr]); yva = np.array([lab['val'][i] for i in iva])
    sc = StandardScaler().fit(F['train'][itr]); pca = PCA(n_components=256, random_state=0).fit(sc.transform(F['train'][itr]))
    Z = {s: pca.transform(sc.transform(F[s])) for s in ('train', 'val')}; Z = {k: v / np.sqrt(256) for k, v in Z.items()}
    ms = StandardScaler().fit(M['train'][itr]); Mz = {k: ms.transform(v) for k, v in M.items()}
    ref = {str(r['sample_id']): X.parse(r['reference_report']) for r in rows['val']}; pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2
    def run(name, Xtr, Xva_list):
        out = []
        for bal in ('balanced', None):
            m = LogisticRegression(C=0.3, class_weight=bal, max_iter=5000).fit(Xtr, ytr)
            for tag, Xva in Xva_list:
                P = np.zeros((len(Xva), 6)); P[:, m.classes_] = m.predict_proba(Xva)
                if bal == 'balanced':
                    pred = (P @ cost).argmin(1); ids = [str(rows['val'][i]['sample_id']) for i in iva]
                    gen = {sid: dict(ref[sid], birads=BI[k]) for sid, k in zip(ids, pred[iva] if len(P) == len(rows['val']) else pred)}
                    out.append(f"{tag} kappa {X.metrics({i: (gen[i], ref[i]) for i in ids}, ids)['kappa']:.3f}")
                else:
                    out.append(f"{tag} logloss {log_loss(yva, np.clip(P[iva], 1e-6, 1), labels=list(range(6))):.4f}")
        print(f'[cond {a.set}] {name}: ' + ' | '.join(out), flush=True)
    run('meta only', Mz['train'][itr], [('own', Mz['val']), ('swap', Mz['valswap'])])
    run('image only', Z['train'][itr], [('image', Z['val'])])
    run('image+meta', np.hstack([Z['train'][itr], Mz['train'][itr]]), [('own', np.hstack([Z['val'], Mz['val']])), ('swap', np.hstack([Z['val'], Mz['valswap']]))])
    print('[cond] reference: deployed generator own 0.648, no metadata 0.443, swapped 0.152 (3-seed means); the meta-only minus image+meta '
          'log-loss gap estimates I(Y; phi(X) | C) in nats', flush=True)


if __name__ == '__main__':
    main()
