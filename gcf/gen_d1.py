#!/usr/bin/env python3
"""gen_d1.py (GPU, light; 10-31): D1 of the 10-31 theory report. How much does the generator's conditioning context predict the report
descriptors (overlap / positivity, proposition 35 (ii))?
Windows: the generator's rows with descriptors (hospital frames without a colour overlay, and BUSI), with the sampling-time window
(scale 3) and region. Four context codes, each probed together with the pooled keep mask, because the UNet reads the mask geometry too:
  A  clean latent, box region        m_box * Enc(x with the box region filled)
  B  clean latent, footprint region  m_fp  * Enc(x with the footprint region filled)
  C  leaky latent, box region        m_box * Enc(x)            (what the current generator reads)
  D  leaky latent, footprint region  m_fp  * Enc(x)
Footprint region: the box dilated x1.3 (margin band), union the transposed box (orientation), union the columns of the dilated box from
the box top down to the bottom of the window (posterior features). Fill: the per-channel mean of the window outside the region.
Probe per descriptor: the masked 4x4 block means of the kept latents (4 x 16 x 16) plus the pooled keep mask (16 x 16), standardised,
PCA 128, L2 logistic regression. Out-of-fold propensities come from 5-fold GroupKFold over patients.
Reports per code and descriptor: n, prevalence, AUC (descriptive only), Brier score, and the lower tail P(e < eps) and upper tail
P(e > 1 - eps) for eps 0.01 and 0.02, overall and within each reference class. Aggregates only.
Usage: gen_d1.py [--max 0]"""
import argparse, json, sys
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
from diffusers import VQModel

dev = torch.device('cuda')
RARE = {'margin': ('不清',), 'shape': ('不规则',), 'orientation': ('垂直',), 'calcification': ('有',), 'posterior': ('衰减', '增强'),
        'echo': ('无回声',)}
NAMES = {'A': 'clean latent, box', 'B': 'clean latent, footprint', 'C': 'leaky latent, box (current)', 'D': 'leaky latent, footprint'}


def label(desc, k):
    """1 = rare value (suspicious; anechoic for echo; any posterior feature), 0 = the other recorded values, None = unknown;
    echo is anechoic vs hypoechoic only, as at the evidence operating points"""
    v = desc.get(k)
    if v in (None, '', []):
        return None
    v = str(v)
    if k == 'echo' and v not in ('无回声', '低回声'):
        return None
    return int(v in RARE[k])


def footprint(bc, res=G.RES):
    """footprint region (res x res, True = repaint) for a box in crop coordinates"""
    x0, y0, x1, y1 = bc
    m = G.region(bc, {'box', 'orient'}, dil=1.3)
    ex = (x1 - x0) * 0.15 + G.PAD
    u0, u1 = max(0, int(np.floor(x0 - ex))), min(res, int(np.ceil(x1 + ex)))
    m[max(0, int(np.floor(y0))):res, u0:u1] = True
    return m


def fill(x, rep):
    """x (3, res, res) in [-1, 1], rep (res, res) bool: a copy with the region set to the per-channel mean outside it"""
    y = x.copy(); keep = ~rep
    for c in range(3):
        y[c][rep] = float(x[c][keep].mean()) if keep.any() else 0.0
    return y


def feats(z, keep):
    """z (B, 4, 64, 64), keep (B, 1, 64, 64) with 1 = kept: masked 4x4 block means of the kept latents and the pooled mask"""
    F = torch.nn.functional
    num, den = F.avg_pool2d(z * keep, 4), F.avg_pool2d(keep, 4)
    zm = num / den.clamp_min(1e-6) * (den > 0)
    return torch.cat([zm.flatten(1), den.flatten(1)], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max', type=int, default=0); ap.add_argument('--bs', type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r['src'] in ('hosp', 'busi') and not r['colour'] and r.get('desc')]
    if a.max:
        rows = rows[:a.max]
    print(f'[gen d1] windows {len(rows)} (hosp {sum(r["src"] == "hosp" for r in rows)}, busi {sum(r["src"] == "busi" for r in rows)})', flush=True)
    movq = VQModel.from_pretrained(str(G.KAND / 'movq')).to(dev).eval()
    codes = {c: [] for c in 'ABCD'}
    for i in range(0, len(rows), a.bs):
        X, Xb, Xf, Kb, Kf = [], [], [], [], []
        for r in rows[i:i + a.bs]:
            im = G.rgb(r['img']); x0, y0, side = G.window(*im.size, r['box']); x = G.crop_array(im, x0, y0, side)
            bc = G.to_crop(r['box'], x0, y0, side); rb, rf = G.region(bc, {'box'}), footprint(bc)
            X.append(x); Xb.append(fill(x, rb)); Xf.append(fill(x, rf)); Kb.append(G.latent_keep(rb)); Kf.append(G.latent_keep(rf))
        with torch.no_grad():
            enc = lambda arr: movq.encode(torch.tensor(np.stack(arr)).to(dev)).latents.float()
            z, zb, zf = enc(X), enc(Xb), enc(Xf)
            kb = torch.tensor(np.stack(Kb))[:, None].to(dev); kf = torch.tensor(np.stack(Kf))[:, None].to(dev)
            codes['A'].append(feats(zb, kb).cpu()); codes['B'].append(feats(zf, kf).cpu())
            codes['C'].append(feats(z, kb).cpu()); codes['D'].append(feats(z, kf).cpu())
        if (i // a.bs) % 25 == 0:
            print(f'[gen d1] encoded {min(i + a.bs, len(rows))}/{len(rows)}', flush=True)
    codes = {c: torch.cat(v).numpy() for c, v in codes.items()}
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    groups = np.array([f'{r["src"]}:{r.get("pid")}' for r in rows])
    summary = {}
    for k in RARE:
        lab = [label(r['desc'], k) for r in rows]
        y = np.array([-1 if v is None else v for v in lab]); ok = y >= 0
        if ok.sum() < 100 or y[ok].sum() < 10:
            print(f'[gen d1] {k}: too few labelled windows ({int(ok.sum())}, rare {int(y[ok].sum())})', flush=True)
            continue
        for c in 'ABCD':
            Xc, yc, gc = codes[c][ok], y[ok], groups[ok]; e = np.zeros(len(yc))
            for tr, te in GroupKFold(5).split(Xc, yc, gc):
                clf = make_pipeline(StandardScaler(), PCA(128, random_state=0), LogisticRegression(C=0.1, max_iter=3000))
                clf.fit(Xc[tr], yc[tr]); e[te] = clf.predict_proba(Xc[te])[:, 1]
            res = {'n': int(len(yc)), 'prev': float(yc.mean()), 'auc': float(roc_auc_score(yc, e)), 'brier': float(np.mean((e - yc) ** 2))}
            for eps in (0.01, 0.02):
                res[f'lo{eps}'] = float(np.mean(e < eps)); res[f'lo{eps}_ref0'] = float(np.mean(e[yc == 0] < eps))
                res[f'lo{eps}_ref1'] = float(np.mean(e[yc == 1] < eps))
                res[f'hi{eps}'] = float(np.mean(e > 1 - eps)); res[f'hi{eps}_ref1'] = float(np.mean(e[yc == 1] > 1 - eps))
            summary[f'{k}|{c}'] = res
            print(f'[gen d1] {k} | {c} {NAMES[c]}: n {res["n"]}, prevalence {res["prev"]:.3f}, AUC {res["auc"]:.3f}, Brier {res["brier"]:.4f}; '
                  f'P(e<0.01) all {res["lo0.01"]:.1%}, ref-common {res["lo0.01_ref0"]:.1%}, ref-rare {res["lo0.01_ref1"]:.1%}; '
                  f'P(e<0.02) all {res["lo0.02"]:.1%}; P(e>0.99) all {res["hi0.01"]:.1%}, ref-rare {res["hi0.01_ref1"]:.1%}', flush=True)
    with open(G.OUT / 'diag_d1.json', 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print('[gen d1] reading: C vs A = the leak through the encoder (same region); A vs B = the footprint (descendants outside the box). '
          'The lower tail P(e<0.01) is the share of windows whose context almost never co-occurs with the rare value (proposition 35 (ii)).', flush=True)
    print('[gen d1] DONE', flush=True)


if __name__ == '__main__':
    main()
