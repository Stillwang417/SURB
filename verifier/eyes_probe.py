#!/usr/bin/env python3
"""Probe ladder for the ultrasound glasses (validation only, aggregates only).

Before any language-model training: which glasses expose what the radiologist names? Frozen Hulu-Med vision encoder (the
deployed model's own eye), features under each pair of glasses, linear probes fitted on the training split (C by patient-grouped
5-fold CV), scored once on validation with patient-bootstrap 95% CIs. Hand-crafted ultrasound measures (Horsch-style: geometry,
echo against the surrounding tissue, posterior column against the same depth, bright specks, edge sharpness, colour flow) are the
classical reference.
Feature sets: dep256 deployed frame (256 px, transposed aspect) | fix256 | fix720 | les720 lesion tokens of the 720 frame and lesion
minus ring | rel720 posterior minus same-depth sides on the 720 tokens | fov fovea crop, its interior, interior minus margin band |
pan acoustic panel, posterior minus sides | hand | combinations. Usage: eyes_probe.py GPU_TAG"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'))
import eyes as E
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path
from mm_uncbirads.models.backbones.hulumed_processor_compat import HuluMedProcessorCompat

B = Path((__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B'))
OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes')); OUT.mkdir(parents=True, exist_ok=True)
POS = {'margin_unclear': ('margin', '不清'), 'shape_irregular': ('shape', '不规则'), 'orient_vertical': ('orientation', '垂直'),
       'calcification': ('calcification', '有'), 'vascularity': ('vascularity', '有')}
BI = ['2', '3', '4a', '4b', '4c', '5']


def labels(p):
    y = {}
    for t, (k, v) in POS.items():
        y[t] = None if p.get(k) in (None, '', []) else int(str(p[k]) == v)
    y['posterior_any'] = None if p.get('posterior') in (None, '', []) else int(str(p['posterior']) in ('衰减', '增强'))
    y['echo_anechoic'] = int(str(p['echo']) == '无回声') if str(p.get('echo')) in ('低回声', '无回声') else None
    b = str(p.get('birads'))
    y['birads_ge4a'] = None if b not in BI + ['6'] else int(b in ('4a', '4b', '4c', '5', '6'))
    y['birads_2'] = None if b not in BI + ['6'] else int(b == '2')
    y['birads'] = None if b not in BI + ['6'] else min(BI.index(b) if b in BI else 5, 5)
    return y


def load_encoder(dev, attn='sdpa'):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from safetensors import safe_open
    Enc = get_class_from_dynamic_module('modeling_hulumed_encoder.HulumedVisionEncoderModel', str(B))
    Cfg = get_class_from_dynamic_module('configuration_hulumed_encoder.HulumedVisionEncoderConfig', str(B))
    vc = json.load(open(B / 'config.json'))['vision_encoder_config']; cfg = Cfg(**vc); cfg._attn_implementation = attn
    enc = Enc(cfg); idx = json.load(open(B / 'model.safetensors.index.json'))['weight_map']; sd = {}
    for shard in sorted({v for k, v in idx.items() if k.startswith('model.vision_encoder.')}):
        with safe_open(str(B / shard), 'pt') as f:
            for k in f.keys():
                if k.startswith('model.vision_encoder.'):
                    sd[k[len('model.vision_encoder.'):]] = f.get_tensor(k)
    miss, unexp = enc.load_state_dict(sd, strict=False)
    print(f'[encoder] tensors {len(sd)} missing {len(miss)} unexpected {len(unexp)}', flush=True)
    return enc.to(dev, torch.bfloat16).eval()


@torch.no_grad()
def tokens(enc, proc, im, fixed, dev):
    ii = proc.image_processor(images=[np.asarray(im) if fixed else im])
    pv = torch.as_tensor(np.asarray(ii['pixel_values']), dtype=torch.float32).to(dev, torch.bfloat16)
    gs = torch.as_tensor(np.asarray(ii['grid_sizes']), dtype=torch.long).to(dev); ms = torch.as_tensor(np.asarray(ii['merge_sizes']), dtype=torch.long).to(dev)
    h = enc(pixel_values=pv, grid_sizes=gs, merge_sizes=ms).float().cpu().numpy()
    t, gh, gw = [int(v) for v in gs[0]]; m = int(ms[0])
    return h.reshape(gh // m, gw // m, -1)


def pool(T, fx0, fy0, fx1, fy1):
    gh, gw, c = T.shape
    r0 = min(max(int(math.floor(fy0 * gh)), 0), gh - 1); r1 = min(max(int(math.ceil(fy1 * gh)), r0 + 1), gh)
    c0 = min(max(int(math.floor(fx0 * gw)), 0), gw - 1); c1 = min(max(int(math.ceil(fx1 * gw)), c0 + 1), gw)
    return T[r0:r1, c0:c1].reshape(-1, c).mean(0), (r1 - r0) * (c1 - c0)


def lesion_feats(T, b, W, H):
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0; d = min(max(h, 0.08 * H), 0.25 * H); g = 0.25 * w
    roi, n_roi = pool(T, x0 / W, y0 / H, x1 / W, y1 / H)
    big, n_big = pool(T, (x0 - w) / W, (y0 - h) / H, (x1 + w) / W, (y1 + h) / H)
    ring = (big * n_big - roi * n_roi) / max(n_big - n_roi, 1)
    post, _ = pool(T, x0 / W, y1 / H, x1 / W, (y1 + d) / H)
    left, _ = pool(T, (x0 - g - w) / W, y1 / H, (x0 - g) / W, (y1 + d) / H); right, _ = pool(T, (x1 + g) / W, y1 / H, (x1 + g + w) / W, (y1 + d) / H)
    return np.concatenate([roi, roi - ring]), np.concatenate([post - (left + right) / 2, post])


def hand(im, b):
    a = np.asarray(im).astype(np.float32); g = a.mean(-1); H, W = g.shape
    col = (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])) > 30
    x0, y0, x1, y1 = b; w, h = max(x1 - x0, 2), max(y1 - y0, 2); d = min(max(h, 0.08 * H), 0.25 * H); gp = 0.25 * w
    def reg(X0, Y0, X1, Y1, arr=g):
        X0, Y0, X1, Y1 = max(0, int(X0)), max(0, int(Y0)), min(W, int(math.ceil(X1))), min(H, int(math.ceil(Y1)))
        return arr[Y0:max(Y1, Y0 + 1), X0:max(X1, X0 + 1)]
    inner = reg(x0 + 0.2 * w, y0 + 0.2 * h, x1 - 0.2 * w, y1 - 0.2 * h); box = reg(x0, y0, x1, y1)
    big = reg(x0 - 0.5 * w, y0 - 0.5 * h, x1 + 0.5 * w, y1 + 0.5 * h); ring_mean = (big.sum() - box.sum()) / max(big.size - box.size, 1)
    post = reg(x0, y1, x1, y1 + d); lat = np.concatenate([reg(x0 - gp - w, y1, x0 - gp, y1 + d).ravel(), reg(x1 + gp, y1, x1 + gp + w, y1 + d).ravel()])
    gy, gx = np.gradient(g); gm = np.hypot(gx, gy)
    edge_out = reg(x0 - 3, y0 - 3, x1 + 3, y1 + 3, gm); edge_in = reg(x0 + 3, y0 + 3, x1 - 3, y1 - 3, gm)
    edge = (edge_out.sum() - edge_in.sum()) / max(edge_out.size - edge_in.size, 1)
    mi, si = float(inner.mean()), float(inner.std())
    cb = reg(x0, y0, x1, y1, col); cr = reg(x0 - 0.5 * w, y0 - 0.5 * h, x1 + 0.5 * w, y1 + 0.5 * h, col)
    return np.array([math.log(h / w), math.log(w * h / (W * H)), (y0 + y1) / 2 / H, mi, si / (mi + 1), float((inner < 25).mean()),
                     math.log((mi + 1) / (ring_mean + 1)), math.log((post.mean() + 1) / ((lat.mean() if lat.size else post.mean()) + 1)),
                     float(np.percentile(box, 99) - np.percentile(box, 50)), float((box > mi + 3 * si).mean()),
                     math.log((edge + 1e-3) / (float(edge_in.mean()) + 1e-3)) if edge_in.size else 0.0,
                     float(cb.mean()), float(cr.mean()), math.log(W / H)], np.float32)


def extract(rows, enc, proc, box, dev):
    F = {k: [] for k in ('dep256', 'fix256', 'fix720', 'les720', 'rel720', 'fov', 'pan', 'hand')}; t0 = time.time()
    for n, r in enumerate(rows, 1):
        im = E.rgb(img_path(r['image_path'])); W, H = im.size; b = E.lesion_box(im, box.get(r['image_path']))
        F['dep256'].append(tokens(enc, proc, E.thumb(im, 256), False, dev).reshape(-1, 1152).mean(0))
        F['fix256'].append(tokens(enc, proc, E.thumb(im, 256), True, dev).reshape(-1, 1152).mean(0))
        T = tokens(enc, proc, E.thumb(im, 720), True, dev); F['fix720'].append(T.reshape(-1, 1152).mean(0))
        les, rel = lesion_feats(T, b, W, H); F['les720'].append(les); F['rel720'].append(rel)
        fv = E.fovea(im, b, 448); fv = E.thumb(im, 448) if fv is None else fv; Tf = tokens(enc, proc, fv, True, dev)
        x0, y0, x1, y1 = b; m = 0.25 * max(x1 - x0, y1 - y0, 32); fw, fh = (x1 - x0) + 2 * m, (y1 - y0) + 2 * m
        inner, n_in = pool(Tf, m / fw, m / fh, (fw - m) / fw, (fh - m) / fh); allv = Tf.reshape(-1, 1152); n_all = len(allv)
        band = (allv.sum(0) - inner * n_in) / max(n_all - n_in, 1); F['fov'].append(np.concatenate([allv.mean(0), inner, inner - band]))
        pn = E.acoustic(im, b, 160)
        if pn is None:
            F['pan'].append(np.zeros(2 * 1152, np.float32))
        else:
            Tp = tokens(enc, proc, pn, True, dev); gw = Tp.shape[1]; k = gw // 3
            l_, p_, r_ = Tp[:, :k].reshape(-1, 1152).mean(0), Tp[:, k:2 * k].reshape(-1, 1152).mean(0), Tp[:, 2 * k:].reshape(-1, 1152).mean(0)
            F['pan'].append(np.concatenate([p_ - (l_ + r_) / 2, p_]))
        F['hand'].append(hand(im, b))
        if n % 250 == 0:
            print(f'[extract] {n}/{len(rows)} {(time.time() - t0) / n:.2f}s/img', flush=True)
    return {k: np.stack(v).astype(np.float32) for k, v in F.items()}


def probe(Xtr, ytr, gtr, Xva):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda C: make_pipeline(StandardScaler(), PCA(n_components=min(256, Xtr.shape[1]), random_state=0),
                                 LogisticRegression(C=C, class_weight='balanced', max_iter=3000))
    best = (-1, None)
    for C in (0.003, 0.03, 0.3):
        s = []
        for tr, te in GroupKFold(5).split(Xtr, ytr, gtr):
            if 0 < ytr[tr].sum() < len(tr) and 0 < ytr[te].sum() < len(te):
                s.append(roc_auc_score(ytr[te], mk(C).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[te])[:, 1]))
        if s and np.mean(s) > best[0]:
            best = (float(np.mean(s)), C)
    best = best if best[1] is not None else (float("nan"), 0.03)
    return mk(best[1]).fit(Xtr, ytr).predict_proba(Xva)[:, 1], best


def boot_auc(y, s, g, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score, average_precision_score
    rng = np.random.default_rng(seed); pats = np.unique(g); idx = {p: np.nonzero(g == p)[0] for p in pats}; out = []
    for _ in range(n):
        ii = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
        if 0 < y[ii].sum() < len(ii):
            out.append(roc_auc_score(y[ii], s[ii]))
    out = out or [float("nan")]
    return roc_auc_score(y, s), np.percentile(out, 2.5), np.percentile(out, 97.5), average_precision_score(y, s)


def main():
    dev = torch.device('cuda'); enc = load_encoder(dev); proc = HuluMedProcessorCompat(str(B), image_max_size=E.BIG)
    box = E.load_boxes(img_path); data = {}
    for s in ('train', 'val'):
        cache = OUT / f'probe_feats_{s}.npz'
        rows = [json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()]
        rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists()]
        if cache.exists():
            F = dict(np.load(cache))
        else:
            F = extract(rows, enc, proc, box, dev); np.savez_compressed(cache, **F)
        Y = [labels(X.parse(r['reference_report'])) for r in rows]
        data[s] = (rows, F, Y, np.array([str(r['patient_id']) for r in rows]))
    sets = {'dep256': ['dep256'], 'fix256': ['fix256'], 'fix720': ['fix720'], 'les720': ['fix720', 'les720'], 'rel720': ['fix720', 'les720', 'rel720'],
            'fov': ['fov'], 'fov+pan': ['fov', 'pan'], 'hand': ['hand'], 'f720+fov+pan': ['fix720', 'les720', 'fov', 'pan'],
            'all+hand': ['fix720', 'les720', 'rel720', 'fov', 'pan', 'hand']}
    tasks = list(POS) + ['posterior_any', 'echo_anechoic', 'birads_ge4a', 'birads_2']; res = {}
    (rtr, Ftr, Ytr, gtr), (rva, Fva, Yva, gva) = data['train'], data['val']
    for t in tasks:
        itr = np.array([i for i, y in enumerate(Ytr) if y[t] is not None]); iva = np.array([i for i, y in enumerate(Yva) if y[t] is not None])
        ytr = np.array([Ytr[i][t] for i in itr]); yva = np.array([Yva[i][t] for i in iva]); line = []
        for name, parts in sets.items():
            Xtr = np.concatenate([Ftr[p][itr] for p in parts], 1); Xva = np.concatenate([Fva[p][iva] for p in parts], 1)
            s, (cv, C) = probe(Xtr, ytr, gtr[itr], Xva); auc, lo, hi, ap = boot_auc(yva, s, gva[iva])
            res[f'{t}|{name}'] = {'auc': auc, 'lo': lo, 'hi': hi, 'ap': ap, 'cv_auc': cv, 'C': C, 'n_pos_val': int(yva.sum()), 'prev_val': float(yva.mean())}
            line.append(f'{name} {auc:.2f}[{lo:.2f},{hi:.2f}]')
        print(f'[probe] {t} (val +{int(yva.sum())}/{len(yva)}, AP base {yva.mean():.2f}): ' + ' | '.join(line), flush=True)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    itr = np.array([i for i, y in enumerate(Ytr) if y['birads'] is not None]); ytr = np.array([Ytr[i]['birads'] for i in itr])
    ref = {str(r['sample_id']): X.parse(r['reference_report']) for r in rva}; pos = np.arange(len(BI)); cost = (pos[:, None] - pos[None, :]) ** 2; line = []
    for name, parts in sets.items():
        Xtr = np.concatenate([Ftr[p][itr] for p in parts], 1); Xva = np.concatenate([Fva[p] for p in parts], 1)
        m = make_pipeline(StandardScaler(), PCA(n_components=min(256, Xtr.shape[1]), random_state=0), LogisticRegression(C=0.03, class_weight='balanced', max_iter=4000)).fit(Xtr, ytr)
        P = np.zeros((len(Xva), len(BI))); P[:, m.classes_] = m.predict_proba(Xva); pred = (P @ cost).argmin(1)
        ids = list(ref); gen = {str(r['sample_id']): {'birads': BI[k]} for r, k in zip(rva, pred)}
        try:
            kap = X.metrics({i: (dict(ref[i], birads=gen[i]['birads']), ref[i]) for i in ids}, ids)['kappa']
        except Exception as e:
            print('[probe] kappa failed:', repr(e)[:160], flush=True); kap = float('nan')
        res[f'birads_kappa|{name}'] = kap; line.append(f'{name} {kap:.3f}')
    print('[probe] BI-RADS 6-class kappa from the image alone (esd_lib.metrics): ' + ' | '.join(line), flush=True)
    json.dump(res, open(OUT / 'probe_results.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
