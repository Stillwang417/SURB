#!/usr/bin/env python3
"""gen_diag.py (CPU; 10-30): why does no up-direction candidate pass the effectiveness gate in the pilot (samples_v1p)?
(1) Real training frames: per descriptor head, the cross-fitted evidence probability of the rare value (evid_gcfb.jsonl) against the
reference label: prevalence, AUC, the share of real positives reaching 0.6, and the operating threshold t_k that maximises Youden's J
(sensitivity + specificity - 1) on the training frames. (2) Pilot candidates (gates.jsonl): the target-value probability by direction and
edited descriptor, and how many would pass the effectiveness test at 0.6 versus at the real-frame operating point t_k (rare targets:
p_rare >= t_k; common targets: p_rare < t_k, with p_rare = 1 - p_target on binary heads). (3) Lock failures split into license and pair
area. Aggregates only. Usage: gen_diag.py --tag v1p"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
import gen_common as G
from sklearn.metrics import roc_auc_score

RAREP = {'margin': ('margin_unclear', '不清'), 'shape': ('shape_irregular', '不规则'), 'orientation': ('orient_vertical', '垂直'),
         'calcification': ('calcification', '有'), 'posterior': ('posterior_any', '衰减'), 'echo': ('echo_anechoic', '无回声')}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='v1p'); a = ap.parse_args()
    ev = {}
    for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl'), encoding='utf-8'):
        q = json.loads(l)
        if q.get('split') == 'train':
            ev[q['img']] = q['p']
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    thr = {}
    for k, (pk, rare) in RAREP.items():
        yy, pp = [], []
        for r in rows:
            q = ev.get(r['image_path']); v = X.parse(r['reference_report']).get(k)
            if q is None or pk not in q or v in (None, '', []):
                continue
            if k == 'echo' and str(v) not in ('低回声', '无回声'):
                continue
            yy.append(int(str(v) == rare)); pp.append(float(q[pk]))
        yy, pp = np.array(yy), np.array(pp)
        if yy.sum() < 5:
            continue
        cand = np.unique(pp); best = max(cand, key=lambda t: (pp[yy == 1] >= t).mean() - (pp[yy == 0] >= t).mean()); thr[k] = float(best)
        print(f'[gen diag] real {k}={rare}: n {len(yy)}, prevalence {yy.mean():.3f}, AUC {roc_auc_score(yy, pp):.3f}; positives with p >= 0.6 '
              f'{(pp[yy == 1] >= 0.6).mean():.1%}, median p on positives {np.median(pp[yy == 1]):.2f}, on negatives {np.median(pp[yy == 0]):.3f}; '
              f'Youden threshold {best:.3f} (sens {(pp[yy == 1] >= best).mean():.2f}, spec {(pp[yy == 0] < best).mean():.2f})', flush=True)
    od = G.OUT / f'samples_{a.tag}'
    gs = [json.loads(l) for l in open(od / 'gates.jsonl', encoding='utf-8') if l.strip()]
    st = defaultdict(lambda: [0, 0, 0, []])
    for g in gs:
        ok06, okt = True, True
        for k, v in g['e']:
            p = g['p_target'].get(k)
            if p is None or k not in thr:
                ok06 = okt = False; continue
            rare = RAREP[k][1]; p_rare = p if v == rare else 1.0 - p
            ok06 &= p >= 0.6; okt &= (p_rare >= thr[k]) if v == rare else (p_rare < thr[k])
            st[(g['dir'], k, v)][3].append(p)
        for key in (('all', g['dir']),):
            st[key][0] += 1; st[key][1] += ok06; st[key][2] += okt
    for key, (n, a06, at, _) in sorted(((k, v) for k, v in st.items() if k[0] == 'all'), key=str):
        print(f'[gen diag] pilot {key[1]}: candidates {n}; effectiveness at 0.6 {a06 / n:.1%}; at the real-frame operating point {at / n:.1%}', flush=True)
    for key, v in sorted(((k, v) for k, v in st.items() if k[0] != 'all'), key=str):
        p = np.array(v[3])
        if len(p) >= 4:
            print(f'[gen diag] pilot {key[0]} {key[1]}->{key[2]}: n {len(p)}, target probability median {np.median(p):.3f}, p90 {np.quantile(p, 0.9):.3f}, max {p.max():.3f}', flush=True)
    lk = [g for g in gs if not g['A2_lock']]
    print(f'[gen diag] lock failures {len(lk)} of {len(gs)}: no box on the negative {sum(g.get("box_neg") is None for g in lk)}, no box on the positive {sum(g.get("box_pos") is None for g in lk)}', flush=True)
    ar = []
    for g in gs:
        bp, bn = g.get('box_pos'), g.get('box_neg')
        if bp and bn:
            ar.append(np.log(max((bn[2] - bn[0]) * (bn[3] - bn[1]), 1e-6) / max((bp[2] - bp[0]) * (bp[3] - bp[1]), 1e-6)))
    ar = np.array(ar)
    print(f'[gen diag] log area ratio negative / positive: median {np.median(ar):+.3f}, IQR [{np.quantile(ar, 0.25):+.3f}, {np.quantile(ar, 0.75):+.3f}], '
          f'within log 1.15 {np.mean(np.abs(ar) <= np.log(1.15)):.1%}, within log 1.3 {np.mean(np.abs(ar) <= np.log(1.3)):.1%}', flush=True)
    print('[gen diag] thresholds ' + json.dumps({k: round(v, 4) for k, v in thr.items()}), flush=True)
    cp = od / 'probs.jsonl'
    if cp.exists():      # does the evidence model still read a suspicious value on the generator's null edit of a lesion that has it?
        PR = {q['img']: q['pr'] for q in (json.loads(l) for l in open(cp, encoding='utf-8') if l.strip())}
        RI = {'margin': 1, 'shape': 1, 'orientation': 1, 'calcification': 1, 'echo': 1}
        pr_ = lambda pr, k: (1.0 - pr[k][0]) if k == 'posterior' else pr[k][RI[k]]
        man = [q for p in sorted(od.glob('manifest*.jsonl')) for l in open(p, encoding='utf-8') if l.strip() for q in [json.loads(l)]]
        hold = defaultdict(lambda: [0, 0])
        for q in man:
            x, xp = q['img'], str(od / q['pos'])
            if x not in PR or xp not in PR:
                continue
            for k in thr:
                if k in PR[x] and pr_(PR[x], k) >= thr[k]:
                    hold[k][0] += 1; hold[k][1] += pr_(PR[xp], k) >= thr[k]
        print('[gen diag] suspicious value read on the original -> still read on the null edit x+: ' +
              '; '.join(f'{k} {v[1]}/{v[0]}' for k, v in sorted(hold.items())), flush=True)


if __name__ == '__main__':
    main()
