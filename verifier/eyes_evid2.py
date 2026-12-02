#!/usr/bin/env python3
"""Image evidence v2 for the generator (validation only, aggregates only): calibrated probabilities from the 5-fold cross-fitted
lexicon glasses (g_cf0-4, trained with BUS-BRA) instead of the frozen-eye probe. Training rows get the fold model that held them
out; validation rows the mean of the five fold models; the blank-image entry (used only by the blank-image control) is copied from
the probe evidence file. Same line format as eyes_evid.py, so EYES_EVID can point at either file.
Usage: eyes_evid2.py [--out evid_gcf.jsonl]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path

E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))
RARE = {'margin_unclear': ('margin', 1), 'shape_irregular': ('shape', 1), 'orient_vertical': ('orientation', 1), 'calcification': ('calcification', 1),
        'vascularity': ('vascularity', 1), 'echo_anechoic': ('echo', 1)}


def desc(pr):
    d = {k: float(pr[h][j]) for k, (h, j) in RARE.items() if h in pr}
    if 'posterior' in pr:
        d['posterior_any'] = float(1.0 - pr['posterior'][0])
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='evid_gcf.jsonl'); ap.add_argument('--prefix', default='g_cf'); a = ap.parse_args()
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    tf, vv = {}, {}
    for k in range(5):
        d = E_DIR / f'glasses_{a.prefix}{k}'
        for l in open(d / 'trainfold_probs.jsonl', encoding='utf-8'):
            q = json.loads(l); tf[str(q['sid'])] = q['probs']
        for l in open(d / 'val_probs.jsonl', encoding='utf-8'):
            q = json.loads(l); vv.setdefault(str(q['sid']), []).append(q['probs'])
    avg = lambda lst: {h: np.mean([np.asarray(p[h], float) for p in lst], 0).tolist() for h in lst[0]}
    blank = next(q for q in (json.loads(l) for l in open(E_DIR / 'evid_rel720.jsonl', encoding='utf-8')) if q.get('split') == 'blank')
    n = {'train': 0, 'val': 0, 'missing': 0}; keep = {'train': [], 'val': []}
    with open(E_DIR / a.out, 'w', encoding='utf-8') as f:
        for s in ('train', 'val'):
            for r in rows[s]:
                sid = str(r['sample_id']); pr = tf.get(sid) if s == 'train' else (avg(vv[sid]) if sid in vv else None)
                if pr is None:
                    n['missing'] += 1; continue
                f.write(json.dumps({'img': r['image_path'], 'split': s, 'p': desc(pr), 'bi': [float(v) for v in pr['birads']]}, ensure_ascii=False) + '\n')
                n[s] += 1; keep[s].append((r, pr))
        f.write(json.dumps(blank, ensure_ascii=False) + '\n')
    from sklearn.metrics import roc_auc_score
    import eyes_train as ET
    q = []
    for s in ('train', 'val'):
        for k, (h, j) in RARE.items():
            yy = [(int(ET.labels(r)[h] == j), pr[h][j]) for r, pr in keep[s] if h in pr and ET.labels(r)[h] >= 0]
            if yy and 0 < sum(y for y, _ in yy) < len(yy):
                q.append(f'{s}:{k} {roc_auc_score([y for y, _ in yy], [p for _, p in yy]):.3f}')
    print(f'[evid2 {a.out}] rows {n} | ' + ' '.join(q), flush=True)


if __name__ == '__main__':
    main()
