#!/usr/bin/env python3
"""External test of the ultrasound glasses (inference only; public data; aggregates only).
BUS-BRA (Zenodo 8231412): BI-RADS 2/3/4/5 (our 4a/4b/4c pooled into 4), pathology, device; box from the tumour mask.
BrEaST-Lesions-USG (TCIA 10.7937/9WKK-Q141): shape, margin, echogenicity, posterior features, calcification, BI-RADS with 4a/4b/4c,
pathology; box from the tumour mask (largest component when several files are listed).
Metrics: descriptor AUROC of the rare class (patient bootstrap), BI-RADS kappa (quadratic, expected-cost decision from the calibrated
distribution), malignancy AUROC of P(BI-RADS >= 4a), per device for BUS-BRA. Usage: eyes_extern.py [--part dev|sealed|all] GLASSES_DIR [GLASSES_DIR ...]
--part dev: BrEaST patients whose sha256(patient id) is even only (BUS-BRA not read); --part sealed: the odd half and BUS-BRA."""
import ast, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes as E
import eyes_train as ET
from eyes_probe import load_encoder, boot_auc

X = Path((__import__('os').environ['SURB_ROOT'] + '/external'))


def mask_box(p):
    m = np.asarray(Image.open(p).convert('L')) > 127; ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def busbra_rows():
    import pandas as pd
    t = pd.read_csv(next(X.glob('busbra/**/bus_data.csv'))); root = next(X.glob('busbra/**/Images')).parent; rows = []
    for _, r in t.iterrows():
        img = next(iter(root.glob(f"Images/{r['ID']}.*")), None)
        if img is None:
            continue
        mp = next(iter(root.glob(f"Masks/mask_{str(r['ID']).replace('bus_', '')}.*")), None)   # the delineation, not the BBOX string (its layout is undocumented)
        b = mask_box(mp) if mp else None
        rows.append({'img': str(img), 'box': b, 'pid': f"bra_{r['Case']}", 'birads4': str(r['BIRADS']), 'malig': int(r['Pathology'] == 'malignant'), 'device': str(r['Device'])})
    return rows


def breast_rows():
    import pandas as pd
    t = pd.read_excel(X / 'breast_raw/clinical.xlsx'); root = next(X.glob('breast/**/'))
    files = {p.name: p for p in X.glob('breast/**/*.png')}; rows = []
    for _, r in t.iterrows():
        img = files.get(str(r['Image_filename']))
        if img is None:
            continue
        boxes = [mask_box(files[f]) for f in str(r['Mask_tumor_filename']).split('&') if f in files]
        boxes = [b for b in boxes if b]
        b = max(boxes, key=lambda z: (z[2] - z[0]) * (z[3] - z[1])) if boxes else None
        sh, mg, ec, po, ca, bi = (str(r[k]).strip().lower() for k in ('Shape', 'Margin', 'Echogenicity', 'Posterior_features', 'Calcifications', 'BIRADS'))
        y = {'shape': None if sh == 'not applicable' else int(sh == 'irregular'),
             'margin': None if mg == 'not applicable' else int(mg.startswith('not circumscribed')),
             'echo': None if ec == 'not applicable' else int(ec == 'anechoic'),
             'posterior': None if po == 'not applicable' else int(po in ('shadowing', 'combined', 'enhancement')),
             'post_sh': None if po == 'not applicable' else int(po in ('shadowing', 'combined')),
             'post_en': None if po == 'not applicable' else int(po in ('enhancement', 'combined')),
             'calcification': None if ca in ('not applicable', 'indefinable') else int(ca != 'no')}
        Hh = Image.open(img).size[1]; room = None if b is None else (Hh - b[3]) / Hh
        rows.append({'img': str(img), 'box': b, 'room': room, 'pid': f"breast_{r['CaseID']}", 'birads': bi, 'malig': None if str(r['Classification']) == 'normal' else int(str(r['Classification']) == 'malignant'), 'y': y,
                     'device': 'BrEaST'})
    return rows


class XDS(torch.utils.data.Dataset):
    def __init__(self, rows, a):
        self.rows, self.a, self.proc = rows, a, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        pp = getattr(self.a, 'pp', None)     # an encoder other than Hulu-Med (eyes_train.EncAdapter): its own preprocessing
        if self.proc is None and not pp:
            self.proc = ET.HuluMedProcessorCompat(str(ET.B), image_max_size=E.BIG)
        r = self.rows[i]; im = E.rgb(r['img']); W, H = im.size; b = E.lesion_box(im, r['box'])
        enc = (lambda v: ET.prep_image(v, pp)) if pp else lambda v: (lambda ii: (np.asarray(ii['pixel_values'], np.float32), np.asarray(ii['grid_sizes'], np.int64), np.asarray(ii['merge_sizes'], np.int64)))(
            self.proc.image_processor(images=[np.asarray(v) if self.a.fixar else v]))
        views = [enc(E.thumb(im, self.a.frame_max))]; geo = [b[0] / W, b[1] / H, b[2] / W, b[3] / H, H]
        if 'fovea' in self.a.views:
            fv = E.fovea(im, b, 448); fv = E.thumb(im, 448) if fv is None else fv; views.append(enc(fv))
            m = 0.25 * max(b[2] - b[0], b[3] - b[1], 32); fw, fh = (b[2] - b[0]) + 2 * m, (b[3] - b[1]) + 2 * m; geo += [m / fw, m / fh, (fw - m) / fw, (fh - m) / fh]
        if 'acoustic' in self.a.views:
            pn = E.acoustic(im, b, 160); views.append(enc(pn if pn is not None else E.thumb(im, 160)))
        return {'views': views, 'geo': np.array(geo, np.float32), 'i': i, 'phys': ET.phys_feats(im, b)}


def run(gd, rows, dev):
    ck = torch.load(Path(gd) / 'glasses_full.pt', map_location='cpu'); sa = __import__('argparse').Namespace(**ck['args'])
    prior = {k: np.array(v) for k, v in ck['prior'].items()}; T = ck['T']
    if getattr(sa, 'encoder', 'hulu') != 'hulu':
        enc = ET.EncAdapter(sa.encoder).float()
    else:
        enc = load_encoder(dev, 'flash_attention_2' if ET.FLASH else 'sdpa').float()
    model = ET.Glasses(enc, sa, prior).to(dev)
    model.load_state_dict(ck['state'], strict=False); model.eval(); out = [None] * len(rows)
    dl = torch.utils.data.DataLoader(XDS(rows, sa), batch_size=8, shuffle=False, num_workers=6, collate_fn=lambda z: z)
    with torch.no_grad():
        for batch in dl:
            lg, sz = model(batch, dev)
            for j, x in enumerate(batch):
                out[x['i']] = {k: torch.softmax((v[j] + sa.la * model.prior[k].to(dev)).float().cpu() / T[k], 0).numpy() for k, v in lg.items()}
    return out


def half(pid):
    return int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 2      # 0 = dev, 1 = sealed


def main():
    args = sys.argv[1:]; part = 'all'
    if args and args[0] == '--part':
        part, args = args[1], args[2:]
    assert part in ('dev', 'sealed', 'all'), part
    dev = torch.device('cuda'); br = breast_rows()
    sets = {'breast': [r for r in br if half(r['pid']) == 0]} if part == 'dev' else \
        {'busbra': busbra_rows(), 'breast': [r for r in br if half(r['pid']) == 1]} if part == 'sealed' else {'busbra': busbra_rows(), 'breast': br}
    sfx = '' if part == 'all' else f'_{part}'
    print('[extern] rows ' + ' '.join(f'{k} {len(v)} (no box {sum(r["box"] is None for r in v)})' for k, v in sets.items()), flush=True)
    H = ET.HEADS; pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2
    def qk(a, b, k):
        O = np.zeros((k, k))
        for i, j in zip(a, b):
            O[i, j] += 1
        Wt = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]); Ex = np.outer(O.sum(1), O.sum(0)) / O.sum()
        return 1 - (Wt * O).sum() / (Wt * Ex).sum()
    for gd in args:
        for name, rows in sets.items():
            P = run(gd, rows, dev); g = np.array([r['pid'] for r in rows]); lines = []
            pb = np.array([p['birads'] for p in P]); dec = (pb @ cost).argmin(1); hi = pb[:, 2:].sum(1)
            mal = np.array([r['malig'] if r['malig'] is not None else -1 for r in rows]); ok = mal >= 0
            auc, lo, hi_, ap = boot_auc(mal[ok], hi[ok], g[ok]); lines.append(f'malignancy AUROC {auc:.3f}[{lo:.3f},{hi_:.3f}]')
            if name == 'busbra':
                ref = np.array([{'2': 0, '3': 1, '4': 2, '5': 3}.get(r['birads4'], -1) for r in rows]); pred = np.minimum(np.where(dec >= 2, np.where(dec == 5, 3, 2), dec), 3)
                m = ref >= 0; lines.append(f'BI-RADS 4-class kappa {qk(ref[m], pred[m], 4):.3f}')
                for d in sorted(set(r['device'] for r in rows)):
                    s = np.array([r['device'] == d for r in rows]) & ok
                    if 0 < mal[s].sum() < s.sum():
                        lines.append(f'{d.split(" @")[0]} (n {s.sum()}) AUROC {boot_auc(mal[s], hi[s], g[s])[0]:.3f}')
            else:
                order = ['2', '3', '4a', '4b', '4c', '5']; ref = np.array([order.index(r['birads']) if r['birads'] in order else -1 for r in rows]); m = ref >= 0
                lines.append(f'BI-RADS 6-class kappa {qk(ref[m], dec[m], 6):.3f}')
                room = np.array([r['room'] if r['room'] is not None else -1.0 for r in rows])
                for k, (head, j) in {'shape': ('shape', 1), 'margin': ('margin', 1), 'echo': ('echo', 1), 'posterior': ('posterior', None), 'calcification': ('calcification', 1),
                                     'shadowing': ('posterior', 1), 'enhancement': ('posterior', 2), 'posterior room>=0.15': ('posterior', None)}.items():
                    if head not in P[0]:
                        continue
                    yk = {'shadowing': 'post_sh', 'enhancement': 'post_en', 'posterior room>=0.15': 'posterior'}.get(k, k)
                    yi = np.array([r['y'][yk] if r['y'][yk] is not None else -1 for r in rows]); s = (yi >= 0) & ((room >= 0.15) if k.startswith('posterior room') else True)
                    sc = np.array([1 - P[i][head][0] if j is None else P[i][head][j] for i in range(len(rows))])
                    if 0 < yi[s].sum() < s.sum():
                        a_, l_, h_, ap_ = boot_auc(yi[s], sc[s], g[s]); lines.append(f'{k} (+{yi[s].sum()}/{s.sum()}) {a_:.3f}[{l_:.3f},{h_:.3f}]')
            if name == 'breast':
                lines.append(f"room<0.08 {int(((room >= 0) & (room < 0.08)).sum())}/{int((room >= 0).sum())}")
            yv = lambda key: np.array([(r.get('y') or {}).get(key) if (r.get('y') or {}).get(key) is not None else -1 for r in rows])
            np.savez(Path(gd) / f'extern_{name}{sfx}.npz', pid=g, malig=mal, pb=pb, post=np.array([p['posterior'] if 'posterior' in p else np.zeros(3) for p in P]),
                     y_any=yv('posterior'), y_sh=yv('post_sh'), y_en=yv('post_en'), room=np.array([r.get('room') if r.get('room') is not None else -1.0 for r in rows]))
            print(f'[extern {Path(gd).name} {name}{sfx.replace("_", "/")}] ' + ' | '.join(lines), flush=True)


if __name__ == '__main__':
    main()
