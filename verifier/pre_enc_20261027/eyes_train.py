#!/usr/bin/env python3
"""Lexicon-supervised ultrasound glasses (validation only, aggregates only).

The deployed model's own vision encoder (Hulu-Med, SigLIP-so400m with 2D RoPE) is fine-tuned, its last blocks only, to name what
the radiologist names: margin, shape, orientation, calcification, posterior features, vascularity, echo pattern, BI-RADS, and the
lesion size (heteroscedastic Gaussian on log area, i.e. the image-conditioned size model q(c|x) of the arbitration). The glasses
never see the text metadata. Labels are parsed from the training reports; the size label is the recorded size.
Views (flags): the frame at --frame_max with its own aspect ratio (--fixar), pooled whole / on the lesion / lesion minus ring /
posterior column minus the tissue at the same depth (--rel); the fovea (interior, interior minus margin band); the acoustic panel
(posterior column between the two same-depth columns). Rare classes: logit adjustment (Menon et al.) during training (--la).
Calibration: one temperature per head fitted on a patient-grouped 10% hold-out of the training split; validation is scored once.
Iso-depth normalisation inside the encoder (--idn 1): see IsoDepthNorm.
Physics features (--phys 1 sign-constrained paths, 2 trunk only): see phys_feats.
BUSI + UNED descriptors (--busi 1): extra training rows with majority-vote lexicon labels (see busi_rows).
BUS-BRA (--busbra 1): extra training rows with partial BI-RADS labels only (see busbra_rows).
Ultrasound-native unit (--unit): applied to the frame token grid before pooling, see BeamUnit.
Cross-fitting (--fold k --nfold n): train on the other folds, predict fold k of the training split (for the language model).
Outputs in --out: val_probs.jsonl (and train fold probs), metrics.json, glasses_encoder.pt (trainable blocks), summary lines."""
import argparse, json, math, random, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'))
import eyes as E
import esd_train as T0
import esd_lib as X
from esd_s2 import img_path
from esd_lc import meta_ab
from esd_ef import split_prompt
from mm_uncbirads.models.backbones.hulumed_processor_compat import HuluMedProcessorCompat
from eyes_probe import load_encoder, B, boot_auc

try:
    import flash_attn  # noqa: F401
    FLASH = True
except Exception:
    FLASH = False
HEADS = {'margin': ['清', '不清'], 'shape': ['规则', '不规则'], 'orientation': ['水平', '垂直'], 'calcification': ['无', '有'],
         'posterior': ['无明显变化', '衰减', '增强'], 'vascularity': ['无', '有'], 'echo': ['低回声', '无回声', '其他'],
         'birads': ['2', '3', '4a', '4b', '4c', '5']}
RARE = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减', 'vascularity': '有', 'echo': '无回声'}


def labels(r):
    p = X.parse(r['reference_report']); y = {}
    for k, cls in HEADS.items():
        v = str(p.get(k)) if p.get(k) not in (None, '', []) else None
        if k == 'echo' and v is not None and v not in cls:
            v = '其他'
        if k == 'birads' and v == '6':
            v = '5'
        y[k] = cls.index(v) if v in cls else -1
    ab = meta_ab(split_prompt(r['input_prompt'])[1]) if r.get('input_prompt') else None
    y['size'] = math.log(ab[0] * ab[1]) if ab else float('nan')
    return y


BRA4 = {'2': [0], '3': [1], '4': [2, 3, 4], '5': [5]}


def phys_feats(im, b):
    """[f_post, z_post, ok_post, f_in, z_in, ok_in]: same-depth differentials on the grey display (exact under depth-only gain)"""
    a = np.asarray(im.convert('L'), np.float32); H, W = a.shape; x0, y0, x1, y1 = [float(v) for v in b]; w, h = x1 - x0, y1 - y0
    d = min(max(h, 0.08 * H), 0.25 * H); g = 0.25 * w
    def cut(xa, xb, ya, yb):
        xa, xb, ya, yb = int(max(0, round(xa))), int(min(W, round(xb))), int(max(0, round(ya))), int(min(H, round(yb)))
        return a[ya:yb, xa:xb] if (xb - xa) >= 2 and (yb - ya) >= 2 else None
    out = []
    for ya, yb in ((y1, y1 + d), (y0, y1)):
        core = cut(x0, x1, ya, yb); parts = [q for q in (cut(x0 - g - w, x0 - g, ya, yb), cut(x1 + g, x1 + g + w, ya, yb)) if q is not None]
        if core is None or not parts or core.shape[0] != parts[0].shape[0]:
            out += [0.0, 0.0, 0.0]; continue
        lat = np.concatenate(parts, axis=1)                                     # same rows, both sides
        ml = np.median(lat, axis=1); drow = np.median(core, axis=1) - ml; mad = np.median(np.abs(lat - ml[:, None]), axis=1)
        f = float(np.median(drow)); z = f / (float(np.median(mad)) + 1.0)
        out += [f / 64.0, float(np.clip(z, -20.0, 20.0)) / 4.0, 1.0]
    return np.array(out, np.float32)


def busbra_rows():
    """BUS-BRA as extra training rows: BI-RADS 2/3/4/5 (4 = any of 4a/4b/4c), box from the tumour mask, no descriptor or size labels"""
    import pandas as pd
    X = Path((__import__('os').environ['SURB_ROOT'] + '/external'))
    t = pd.read_csv(next(X.glob('busbra/**/bus_data.csv'))); root = next(X.glob('busbra/**/Images')).parent
    imgs = {q.stem: q for q in (root / 'Images').iterdir()}; masks = {q.stem: q for q in (root / 'Masks').iterdir()}; rows = []
    for _, r in t.iterrows():
        sid = str(r['ID']); img = imgs.get(sid); mp = masks.get('mask_' + sid.replace('bus_', ''))
        if img is None or mp is None or str(r['BIRADS']) not in BRA4:
            continue
        m = np.asarray(Image.open(mp).convert('L')) > 127; ys, xs = np.nonzero(m)
        if len(xs):
            rows.append({'src': 'busbra', 'img': str(img), 'box': (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                         'sample_id': f'bra_{sid}', 'patient_id': f"bra_{r['Case']}", 'bset': BRA4[str(r['BIRADS'])]})
    return rows


UNED = {'margin': {'circumscribed': 0, 'indistinct': 1, 'microlobulated': 1, 'spiculated': 1, 'angulated': 1},
        'shape': {'oval': 0, 'round': 0, 'irregular': 1}, 'orientation': {'parallel': 0, 'not parallel': 1},
        'calcification': {'no calcifications': 0, 'calcifications': 1}, 'posterior': {'no features': 0, 'shadowing': 1, 'enhancement': 2},
        'echo': {'hypoechoic': 0, 'anechoic': 1, 'isoechoic': 2, 'hyperechoic': 2, 'heterogeneous': 2, 'complex cystic and solid': 2},
        'birads': {'2': 0, '3': 1, '4A': 2, '4B': 3, '4C': 4, '5': 5}}
UCOL = {'margin': 'Margin', 'shape': 'Shape', 'orientation': 'Orientation', 'calcification': 'Calcifications', 'posterior': 'Posterior',
        'echo': 'Echogenicity', 'birads': 'BIRADS'}


def busi_rows():
    """BUSI lesions with UNED majority-vote descriptor labels (training only)"""
    import pandas as pd
    X = Path((__import__('os').environ['SURB_ROOT'] + '/external')); root = X / 'busi' / 'Dataset_BUSI_with_GT'
    files = {q.stem: q for q in root.rglob('*.png')}
    t = pd.read_csv(X / 'uned' / 'BCD_data.csv', sep=None, engine='python'); rows = []
    for lid, g in t.groupby('Identidad'):
        m = re.match(r'BCD_(benign|malignant|normal)_(\d+)_(\d*)$', str(lid))
        if not m:
            continue
        cls, n, k = m.group(1), m.group(2), int(m.group(3) or 1)
        base = f'{cls} ({n})'; img = files.get(base); mk = files.get(f'{base}_mask' if k == 1 else f'{base}_mask_{k - 1}')
        if img is None or mk is None:
            continue
        a = np.asarray(Image.open(mk).convert('L')) > 127; ys, xs = np.nonzero(a)
        if not len(xs):
            continue
        y = {h: -1 for h in HEADS}; y['size'] = float('nan')
        for h, col in UCOL.items():
            v = [UNED[h].get(str(x).strip()) for x in g[col]]; v = [x for x in v if x is not None]
            if v:
                c = Counter(v).most_common()
                if c[0][1] * 2 > len(v):
                    y[h] = c[0][0]
        rows.append({'src': 'busi', 'img': str(img), 'box': (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                     'sample_id': f'busi_{lid}', 'patient_id': f'busi_{cls}_{n}', 'y': y})
    return rows


def bra_labels(r):
    y = {k: -1 for k in HEADS}; y['size'] = float('nan'); y['bset'] = list(r['bset'])
    return y


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, box, a, train):
        self.rows, self.box, self.a, self.train = rows, box, a, train; self.proc = None

    def __len__(self):
        return len(self.rows)

    def enc_in(self, im):
        ii = self.proc.image_processor(images=[np.asarray(im) if self.a.fixar else im])
        return (np.asarray(ii['pixel_values'], np.float32), np.asarray(ii['grid_sizes'], np.int64), np.asarray(ii['merge_sizes'], np.int64))

    def __getitem__(self, i):
        if self.proc is None:
            self.proc = HuluMedProcessorCompat(str(B), image_max_size=E.BIG)
        r = self.rows[i]; bra = r.get('src') in ('busbra', 'busi'); im = E.rgb(r['img'] if bra else img_path(r['image_path'])); W, H = im.size
        b = list(E.lesion_box(im, r['box'] if bra else self.box.get(r['image_path'])))
        if self.train:
            rng = random.Random(); w, h = b[2] - b[0], b[3] - b[1]
            b = [b[0] + rng.uniform(-.1, .1) * w, b[1] + rng.uniform(-.1, .1) * h, b[2] + rng.uniform(-.1, .1) * w, b[3] + rng.uniform(-.1, .1) * h]
            if rng.random() < 0.5:     # left-right only: depth (rows) carries the posterior and orientation semantics
                im = im.transpose(Image.FLIP_LEFT_RIGHT); b = [W - b[2], b[1], W - b[0], b[3]]
            g, gam = rng.uniform(.85, 1.15), rng.uniform(.85, 1.15)
            a_ = np.asarray(im).astype(np.float32) / 255.0; im = Image.fromarray((np.clip(g * a_ ** gam, 0, 1) * 255).astype(np.uint8))
            if self.a.tgc > 0:     # depth-only gain curve on the log-compressed display (the nuisance of proposition 1)
                a_ = np.asarray(im).astype(np.float32); z = np.linspace(0, 1, a_.shape[0])[:, None]
                gz = sum(rng.uniform(-1, 1) * np.cos(np.pi * k * z) for k in (1, 2, 3)) * self.a.tgc / 2 + rng.uniform(-0.3, 0.3) * self.a.tgc
                im = Image.fromarray(np.clip(a_ + gz[..., None], 0, 255).astype(np.uint8))
        b = (max(0., b[0]), max(0., b[1]), min(W, b[2]), min(H, b[3]))
        views = [self.enc_in(E.thumb(im, self.a.frame_max))]; geo = [b[0] / W, b[1] / H, b[2] / W, b[3] / H, H]
        if 'fovea' in self.a.views:
            fv = E.fovea(im, b, 448); fv = E.thumb(im, 448) if fv is None else fv; views.append(self.enc_in(fv))
            m = 0.25 * max(b[2] - b[0], b[3] - b[1], 32); fw, fh = (b[2] - b[0]) + 2 * m, (b[3] - b[1]) + 2 * m; geo += [m / fw, m / fh, (fw - m) / fw, (fh - m) / fh]
        if 'acoustic' in self.a.views:
            pn = E.acoustic(im, b, 160); views.append(self.enc_in(pn if pn is not None else E.thumb(im, 160)))
        return {'views': views, 'geo': np.array(geo, np.float32), 'y': (dict(r['y']) if r.get('src') == 'busi' else bra_labels(r)) if bra else labels(r), 'sid': str(r['sample_id']), 'pid': str(r['patient_id']),
                'phys': phys_feats(im, b)}


def collate(xs):
    return xs


def region(T, fx0, fy0, fx1, fy1):
    gh, gw, c = T.shape
    r0 = min(max(int(math.floor(fy0 * gh)), 0), gh - 1); r1 = min(max(int(math.ceil(fy1 * gh)), r0 + 1), gh)
    c0 = min(max(int(math.floor(fx0 * gw)), 0), gw - 1); c1 = min(max(int(math.ceil(fx1 * gw)), c0 + 1), gw)
    return T[r0:r1, c0:c1].reshape(-1, c).sum(0), (r1 - r0) * (c1 - c0)


class BeamUnit(nn.Module):
    """Ultrasound-native units on the frame token grid (rows = depth, columns = beams of a linear probe); residual, zero-initialised.
    Increments a >= 0 come from a 3-row vertical window of one column; the state S integrates them down the column exactly (lambda = 1,
    reset at the probe face), so S at row z depends only on rows <= z + 1. Nothing mixes columns except same-depth means, so the unit
    commutes with any permutation of the columns. Modes, all with the same parameters:
      loc  no integration (S = a);
      B    causal integral from the probe face (pulse-echo forward model: attenuation acts on everything deeper);
      Bup  integral from the bottom (the wrong direction; the vertically flipped physics);
      Bbi  column total (non-causal);
      A    iso-depth normalisation: the same-depth mean is removed before the increments and from the outputs; no integration;
      AB   both: the output is the lateral deviation of the cumulative attenuation (proposition B3)."""
    MODES = ("loc", "B", "Bup", "Bbi", "A", "AB")

    def __init__(self, C, mode, K=32):
        super().__init__(); assert mode in self.MODES, mode; self.mode = mode
        self.ln = nn.LayerNorm(C); self.inc = nn.Conv2d(C, K, kernel_size=(3, 1), padding=(1, 0)); self.out = nn.Linear(2 * K, C)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, T):
        gh = T.shape[0]; Xn = self.ln(T)
        if "A" in self.mode:
            Xn = Xn - Xn.mean(1, keepdim=True)
        a = Fn.softplus(self.inc(Xn.permute(2, 0, 1)[None])[0]).permute(1, 2, 0)
        if self.mode in ("B", "AB"):
            S = a.cumsum(0) / gh
        elif self.mode == "Bup":
            S = a.flip(0).cumsum(0).flip(0) / gh
        elif self.mode == "Bbi":
            S = a.sum(0, keepdim=True).expand_as(a) / gh
        else:
            S = a
        if "A" in self.mode:
            S = S - S.mean(1, keepdim=True); a = a - a.mean(1, keepdim=True)
        return T + self.out(torch.cat([S, a], -1))


class IsoDepthNorm(nn.Module):
    """LayerNorm, then remove a learned fraction a = sigmoid(w) of the same-depth mean (per channel); rows set per image by Glasses"""
    def __init__(self, ln, C, init=-4.0, scalar=False, learn=True):
        super().__init__(); self.ln = ln; self.rows = None; self.nrows = 0
        self.idn_w = nn.Parameter(torch.full((1 if scalar else C,), float(init)), requires_grad=learn)

    def forward(self, x):
        y = self.ln(x)
        if self.rows is None or y.dim() != 2 or y.shape[0] != self.rows.shape[0]:
            return y
        mu = torch.zeros(self.nrows, y.shape[1], device=y.device, dtype=torch.float32).index_add_(0, self.rows, y.float())
        mu = mu / torch.bincount(self.rows, minlength=self.nrows).clamp_min(1).to(torch.float32)[:, None]
        return y - (torch.sigmoid(self.idn_w).float() * mu[self.rows]).to(y.dtype)


def idn_rows(g, m):
    """depth row of every token, in the encoder's token order (merge windows; same construction as rot_pos_emb)"""
    t, h, w = [int(v) for v in g[0]]; m = int(m[0])
    return torch.arange(h).unsqueeze(1).expand(-1, w).reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten().repeat(t), h


class Glasses(nn.Module):
    def __init__(self, enc, a, prior):
        super().__init__(); self.enc, self.a = enc, a; C = 1152
        d = C * (3 if not a.rel else 5) + (3 * C if 'fovea' in a.views else 0) + (2 * C if 'acoustic' in a.views else 0)
        self.phys = int(getattr(a, 'phys', 0)); d += 6 if self.phys else 0
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.1))
        self.phys_w = nn.Parameter(torch.full((3,), 0.5413)) if self.phys == 1 else None     # softplus(0.5413) = 1
        heads = HEADS if a.lex else {'birads': HEADS['birads']}
        self.heads = nn.ModuleDict({k: nn.Linear(512, len(v)) for k, v in heads.items()}); self.size = nn.Linear(512, 2)
        self.unit = BeamUnit(C, a.unit, getattr(a, "unit_k", 32)) if getattr(a, "unit", "") else None
        self.idn = []
        if getattr(a, 'idn', 0):
            assert not FLASH, 'iso-depth normalisation needs one image per encoder call'
            for blk in enc.encoder.layers[-max(int(getattr(a, 'unfreeze', 6)), 1):]:
                kw = {1: dict(init=-4.0), 2: dict(init=20.0, learn=False), 3: dict(init=0.0, scalar=True)}[int(a.idn)]
                blk.layer_norm1 = IsoDepthNorm(blk.layer_norm1, C, **kw); blk.layer_norm2 = IsoDepthNorm(blk.layer_norm2, C, **kw)
                self.idn += [blk.layer_norm1, blk.layer_norm2]
        self.register_buffer('logprior', torch.zeros(1)); self.prior = {k: torch.tensor(np.log(prior[k]), dtype=torch.float32) for k in heads}

    def frame_feats(self, T, g):
        fx0, fy0, fx1, fy1, H = [float(v) for v in g[:5]]; w, h = fx1 - fx0, fy1 - fy0
        allm = T.reshape(-1, T.shape[-1]).mean(0)
        s_roi, n_roi = region(T, fx0, fy0, fx1, fy1); s_big, n_big = region(T, fx0 - w, fy0 - h, fx1 + w, fy1 + h)
        roi = s_roi / n_roi; ring = (s_big - s_roi) / max(n_big - n_roi, 1); out = [allm, roi, roi - ring]
        if self.a.rel:
            d = min(max(h, 0.08), 0.25); gp = 0.25 * w
            sp, n_p = region(T, fx0, fy1, fx1, fy1 + d); sl, nl = region(T, fx0 - gp - w, fy1, fx0 - gp, fy1 + d); sr, nr = region(T, fx1 + gp, fy1, fx1 + gp + w, fy1 + d)
            post = sp / n_p; lat = (sl + sr) / max(nl + nr, 1); out += [post - lat, post]
        return out

    def forward(self, batch, dev):
        pv, gs, ms, per = [], [], [], []
        for x in batch:
            per.append(len(x['views']))
            for p, g, m in x['views']:
                pv.append(torch.from_numpy(p)); gs.append(torch.from_numpy(g)); ms.append(torch.from_numpy(m))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if FLASH:      # packed, variable-length flash attention: images never attend to each other
                pv_, gs_, ms_ = torch.cat(pv).to(dev), torch.cat(gs).to(dev), torch.cat(ms).to(dev)
                lens = (gs_.prod(1) // (ms_ ** 2)).tolist(); chunks = [c.float() for c in self.enc(pixel_values=pv_, grid_sizes=gs_, merge_sizes=ms_).split(lens)]
            else:          # sdpa would build a dense mask over the whole pack: one image per call
                chunks = []
                for p_, g_, m_ in zip(pv, gs, ms):
                    if self.idn:
                        rows, nr = idn_rows(g_, m_); rows = rows.to(dev)
                        for mod in self.idn:
                            mod.rows, mod.nrows = rows, nr
                    chunks.append(self.enc(pixel_values=p_.to(dev), grid_sizes=g_.to(dev), merge_sizes=m_.to(dev)).float())
        k = 0; feats = []
        for x, nv in zip(batch, per):
            grids = [(int(g[0, 1]) // int(m[0]), int(g[0, 2]) // int(m[0])) for _, g, m in x['views']]
            T = chunks[k].reshape(grids[0][0], grids[0][1], -1); T = self.unit(T) if self.unit is not None else T; f = self.frame_feats(T, x['geo']); j = 1
            if 'fovea' in self.a.views:
                Tf = chunks[k + j].reshape(grids[j][0], grids[j][1], -1); a0, b0, a1, b1 = [float(v) for v in x['geo'][5:9]]
                s_in, n_in = region(Tf, a0, b0, a1, b1); allv = Tf.reshape(-1, Tf.shape[-1]); inner = s_in / n_in
                band = (allv.sum(0) - s_in) / max(len(allv) - n_in, 1); f += [allv.mean(0), inner, inner - band]; j += 1
            if 'acoustic' in self.a.views:
                Tp = chunks[k + j].reshape(grids[j][0], grids[j][1], -1); q = Tp.shape[1] // 3
                l_, p_, r_ = Tp[:, :q].reshape(-1, Tp.shape[-1]).mean(0), Tp[:, q:2 * q].reshape(-1, Tp.shape[-1]).mean(0), Tp[:, 2 * q:].reshape(-1, Tp.shape[-1]).mean(0)
                f += [p_ - (l_ + r_) / 2, p_]; j += 1
            if self.phys:
                f.append(torch.as_tensor(x['phys'], dtype=torch.float32, device=f[0].device))
            feats.append(torch.cat(f)); k += nv
        z = self.trunk(torch.stack(feats)); out = {k: hd(z) for k, hd in self.heads.items()}
        if self.phys == 1:     # physics-signed paths: darker below = shadowing, brighter below = enhancement, darker inside = anechoic
            P = torch.stack([torch.as_tensor(x['phys'], dtype=torch.float32) for x in batch]).to(z.device); sw = Fn.softplus(self.phys_w)
            zp, zi = P[:, 1] * P[:, 2], P[:, 4] * P[:, 5]
            if 'posterior' in out:
                adj = torch.zeros_like(out['posterior']); adj[:, 1] = sw[0] * (-zp); adj[:, 2] = sw[1] * zp; out['posterior'] = out['posterior'] + adj
            if 'echo' in out:
                adj = torch.zeros_like(out['echo']); adj[:, 1] = sw[2] * (-zi); out['echo'] = out['echo'] + adj
        return out, self.size(z)


def evaluate(a):
    """--eval_only DIR: the saved glasses of DIR on validation (and, with a --tag containing tasks_rm_, on readout-masked frames)"""
    ck = torch.load(Path(a.eval_only) / 'glasses_full.pt', map_location='cpu'); sa = argparse.Namespace(**ck['args']); dev = torch.device('cuda')
    prior = {k: np.array(v) for k, v in ck['prior'].items()}; T = ck['T']
    enc = load_encoder(dev, 'flash_attention_2' if FLASH else 'sdpa').float(); model = Glasses(enc, sa, prior).to(dev)
    miss, unexp = model.load_state_dict(ck['state'], strict=False); print('[eval] loaded; unexpected', len(unexp), flush=True)
    rows = [r for r in (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()]
    box = E.load_boxes(img_path); model.eval(); V = []
    dlp = torch.utils.data.DataLoader(DS(rows, box, sa, False), batch_size=8, shuffle=False, num_workers=6, collate_fn=collate)
    with torch.no_grad():
        for batch in dlp:
            lg, sz = model(batch, dev)
            for i, x in enumerate(batch):
                V.append({'sid': x['sid'], 'pid': x['pid'], 'y': x['y'], 'logits': {k: (v[i] + sa.la * model.prior[k].to(dev)).tolist() for k, v in lg.items()},
                          'size_mu': float(sz[i, 0]), 'size_sd': math.exp(0.5 * float(sz[i, 1].clamp(-6, 4)))})
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)      # same layout as a training run, so eyes_igca.py can read it
    with open(od / 'val_probs.jsonl', 'w', encoding='utf-8') as f:
        for r in V:
            f.write(json.dumps({'sid': r['sid'], 'pid': r['pid'], 'size_mu': r['size_mu'], 'size_sd': r['size_sd']}) + '\n')
    g = np.array([r['pid'] for r in V]); lines = []
    for k in model.heads:
        if k == 'birads':
            continue
        ix = [i for i, r in enumerate(V) if r['y'][k] >= 0]; j = HEADS[k].index(RARE[k])
        y = np.array([int(V[i]['y'][k] == j) for i in ix]); sc = np.array([torch.softmax(torch.tensor(V[i]['logits'][k]) / T[k], 0)[j].item() for i in ix])
        if 0 < y.sum() < len(y):
            auc, lo, hi, ap_ = boot_auc(y, sc, g[ix]); lines.append(f'{k} {auc:.2f}[{lo:.2f},{hi:.2f}]')
    orig = {str(json.loads(l)['sample_id']): json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip()}
    pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2; ref = {}; gen = {}
    for r in V:
        pb = torch.softmax(torch.tensor(r['logits']['birads']) / T['birads'], 0).numpy(); ref[r['sid']] = X.parse(orig[r['sid']]['reference_report'])
        gen[r['sid']] = dict(ref[r['sid']], birads=HEADS['birads'][int((pb @ cost).argmin())])
    ids = list(gen); kap = X.metrics({i: (gen[i], ref[i]) for i in ids}, ids)['kappa']
    ok = [r for r in V if not math.isnan(r['y']['size'])]; rr = float(np.corrcoef([r['size_mu'] for r in ok], [r['y']['size'] for r in ok])[0, 1])
    print(f"[glasses-eval {a.tag}] BI-RADS kappa (image only) {kap:.3f} | size r {rr:.2f} | " + ' | '.join(lines), flush=True)


def run(a):
    if a.eval_only:
        return evaluate(a)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda'); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    pat = sorted({str(r['patient_id']) for r in rows['train']}); rng = random.Random(1000 + a.seed); rng.shuffle(pat)
    fold_of = {p: i % a.nfold for i, p in enumerate(pat)} if a.nfold > 1 else {}
    pool = [r for r in rows['train'] if a.nfold <= 1 or fold_of[str(r['patient_id'])] != a.fold]
    pp = sorted({str(r['patient_id']) for r in pool}); rng.shuffle(pp); hold_p = set(pp[:max(1, len(pp) // 10)])
    tr = [r for r in pool if str(r['patient_id']) not in hold_p]; ho = [r for r in pool if str(r['patient_id']) in hold_p]
    pred_sets = {'val': rows['val'], 'hold': ho}
    if a.nfold > 1:
        pred_sets['trainfold'] = [r for r in rows['train'] if fold_of[str(r['patient_id'])] == a.fold]
    Y = [labels(r) for r in tr]; prior = {}
    for k, cls in HEADS.items():
        c = np.bincount([y[k] for y in Y if y[k] >= 0], minlength=len(cls)) + 1.0; prior[k] = c / c.sum()
    if a.busbra:     # after the prior: logit adjustment and calibration stay internal
        bra = busbra_rows(); tr = tr + bra; print(f'[busbra] {len(bra)} training rows added (partial BI-RADS labels only)', flush=True)
    if getattr(a, 'busi', 0):
        bu = busi_rows(); tr = tr + bu
        print(f'[busi] {len(bu)} lesions added; labelled per head: ' + ' '.join(f"{h} {sum(r['y'][h] >= 0 for r in bu)}" for h in UCOL)
              + f" | posterior enhancement {sum(r['y']['posterior'] == 2 for r in bu)} shadowing {sum(r['y']['posterior'] == 1 for r in bu)}", flush=True)
    enc = load_encoder(dev, 'flash_attention_2' if FLASH else 'sdpa').float(); print(f'[attention] flash {FLASH}', flush=True)
    for p in enc.parameters():
        p.requires_grad_(False)
    blocks = enc.encoder.layers[-a.unfreeze:] if a.unfreeze > 0 else []
    for blk in blocks:
        for p in blk.parameters():
            p.requires_grad_(True)
    for p in enc.post_layernorm.parameters():
        p.requires_grad_(a.unfreeze > 0)
    model = Glasses(enc, a, prior).to(dev)
    box = E.load_boxes(img_path)
    with torch.no_grad():      # packed images must not attend to each other
        ds0 = DS(rows['val'][:2], box, a, False); x0, x1 = ds0[0], ds0[1]
        h1 = model.enc(pixel_values=torch.from_numpy(x0['views'][0][0]).to(dev), grid_sizes=torch.from_numpy(x0['views'][0][1]).to(dev), merge_sizes=torch.from_numpy(x0['views'][0][2]).to(dev))
        h2 = model.enc(pixel_values=torch.cat([torch.from_numpy(x0['views'][0][0]), torch.from_numpy(x1['views'][0][0])]).to(dev),
                       grid_sizes=torch.cat([torch.from_numpy(x0['views'][0][1]), torch.from_numpy(x1['views'][0][1])]).to(dev),
                       merge_sizes=torch.cat([torch.from_numpy(x0['views'][0][2]), torch.from_numpy(x1['views'][0][2])]).to(dev))
        print(f'[pack check] max |diff| {float((h1 - h2[:len(h1)]).abs().max()):.4f} (0 = images kept apart)', flush=True)
    dl = torch.utils.data.DataLoader(DS(tr, box, a, True), batch_size=a.bs, shuffle=True, num_workers=10, collate_fn=collate, drop_last=True, persistent_workers=True, prefetch_factor=4)
    hp = [p for n, p in model.named_parameters() if not n.startswith('enc.')]
    ep_ = [p for n, p in model.enc.named_parameters() if p.requires_grad and 'idn_w' not in n]
    ip_ = [p for n, p in model.enc.named_parameters() if p.requires_grad and 'idn_w' in n]
    groups = [{'params': hp, 'lr': a.lr_head}, {'params': ep_, 'lr': a.lr_enc}] + ([{'params': ip_, 'lr': a.lr_idn, 'weight_decay': 0.0}] if ip_ else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    total = a.epochs * len(dl); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 50) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    t0 = time.time(); step = 0
    for ep in range(a.epochs):
        model.train(); agg = []
        for batch in dl:
            if a.max_batches and len(agg) >= a.max_batches:
                break
            logits, sz = model(batch, dev); loss = 0.0
            for k, lg in logits.items():
                y = torch.tensor([x['y'][k] for x in batch], device=dev)
                if (y >= 0).any():
                    adj = lg + (a.la * model.prior[k].to(dev))
                    loss = loss + Fn.cross_entropy(adj[y >= 0], y[y >= 0]) * (2.0 if k == 'birads' else 1.0)
                if k == 'birads':      # partial labels: -log of the probability mass on the allowed classes
                    sets = [x['y'].get('bset') or [] for x in batch]; ix = [j for j, st in enumerate(sets) if st]
                    if ix:
                        Mk = torch.zeros(len(ix), lg.shape[1], dtype=torch.bool, device=dev)
                        for q, j in enumerate(ix):
                            Mk[q, sets[j]] = True
                        adj = (lg + a.la * model.prior[k].to(dev))[ix]
                        loss = loss + a.busbra_w * 2.0 * (torch.logsumexp(adj, 1) - torch.logsumexp(adj.masked_fill(~Mk, float('-inf')), 1)).mean()
            ys = torch.tensor([x['y']['size'] for x in batch], device=dev); ok = ~torch.isnan(ys)
            if ok.any():
                mu, lv = sz[ok, 0], sz[ok, 1].clamp(-6, 4); loss = loss + 0.5 * (0.5 * (lv + (ys[ok] - mu) ** 2 / lv.exp())).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
            opt.step(); sched.step(); step += 1; agg.append(float(loss))
        print(json.dumps({'epoch': ep + 1, 'loss': round(float(np.mean(agg)), 4), 'min': round((time.time() - t0) / 60, 1)}), flush=True)
    model.eval(); P = {}
    for name, rs in pred_sets.items():
        rs = rs[:a.pred_limit] if a.pred_limit else rs
        dlp = torch.utils.data.DataLoader(DS(rs, box, a, False), batch_size=a.bs, shuffle=False, num_workers=6, collate_fn=collate)
        res = []
        with torch.no_grad():
            for batch in dlp:
                lg, sz = model(batch, dev)
                for i, x in enumerate(batch):
                    res.append({'sid': x['sid'], 'pid': x['pid'], 'y': x['y'], 'logits': {k: (v[i] + a.la * model.prior[k].to(dev)).tolist() for k, v in lg.items()},
                                'size_mu': float(sz[i, 0]), 'size_lv': float(sz[i, 1].clamp(-6, 4))})
        P[name] = res
    T = {}
    for k in model.heads:     # temperature on the hold-out (logits already carry the training prior)
        L = torch.tensor([r['logits'][k] for r in P['hold'] if r['y'][k] >= 0]); y = torch.tensor([r['y'][k] for r in P['hold'] if r['y'][k] >= 0])
        T[k] = float(min((Fn.cross_entropy(L / t, y).item(), t) for t in np.exp(np.linspace(-1.5, 1.5, 61)))[1]) if len(y) >= 20 else 1.0
    for name, res in P.items():
        with open(out / f'{name}_probs.jsonl', 'w', encoding='utf-8') as f:
            for r in res:
                pr = {k: torch.softmax(torch.tensor(v) / T[k], 0).tolist() for k, v in r['logits'].items()}
                f.write(json.dumps({'sid': r['sid'], 'pid': r['pid'], 'probs': pr, 'size_mu': r['size_mu'], 'size_sd': math.exp(0.5 * r['size_lv'])}, ensure_ascii=False) + '\n')
    M = {'args': vars(a), 'temperature': T, 'n_train': len(tr), 'n_hold': len(ho)}; V = P['val']; g = np.array([r['pid'] for r in V]); lines = []
    for k in model.heads:
        if k == 'birads':
            continue
        ix = [i for i, r in enumerate(V) if r['y'][k] >= 0]; j = HEADS[k].index(RARE[k])
        y = np.array([int(V[i]['y'][k] == j) for i in ix]); s = np.array([torch.softmax(torch.tensor(V[i]['logits'][k]) / T[k], 0)[j].item() for i in ix])
        if 0 < y.sum() < len(y):
            auc, lo, hi, ap = boot_auc(y, s, g[ix]); bins = np.linspace(0, 1, 11); ece = 0.0
            for lo_, hi_ in zip(bins[:-1], bins[1:]):
                sel = (s >= lo_) & ((s < hi_) if hi_ < 1 else (s <= hi_))
                ece += sel.mean() * abs(s[sel].mean() - y[sel].mean()) if sel.any() else 0.0
            M[k] = {'auc': auc, 'lo': lo, 'hi': hi, 'ap': ap, 'ece': float(ece), 'n_pos': int(y.sum())}; lines.append(f'{k}+{int(y.sum())} {auc:.2f}[{lo:.2f},{hi:.2f}] AP {ap:.2f} ECE {ece:.3f}')
    ref = {}; orig = {str(json.loads(l)['sample_id']): json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip()}
    pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2; gen = {}
    for r in V:
        pb = torch.softmax(torch.tensor(r['logits']['birads']) / T['birads'], 0).numpy(); gen[r['sid']] = {'birads': HEADS['birads'][int((pb @ cost).argmin())]}
        ref[r['sid']] = X.parse(orig[r['sid']]['reference_report'])
    torch.save({n: p.detach().cpu() for n, p in model.enc.named_parameters() if p.requires_grad}, out / 'glasses_encoder.pt')   # before any metric can fail
    keep = {n for n, p in model.named_parameters() if p.requires_grad or not n.startswith('enc.')}
    torch.save({'state': {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}, 'args': vars(a), 'prior': {k: v.tolist() for k, v in prior.items()},
                'T': T}, out / 'glasses_full.pt')
    ids = list(gen)
    try:      # the reference parse with only BI-RADS replaced, so esd_lib.metrics sees complete records
        kap = X.metrics({i: (dict(ref[i], birads=gen[i]['birads']), ref[i]) for i in ids}, ids)['kappa']
    except Exception as e:
        print('[glasses] kappa failed:', repr(e)[:200], flush=True); kap = float('nan')
    M['birads_kappa'] = kap
    ok = [r for r in V if not math.isnan(r['y']['size'])]; mu = np.array([r['size_mu'] for r in ok]); ys = np.array([r['y']['size'] for r in ok])
    M['size_r'] = float(np.corrcoef(mu, ys)[0, 1]) if len(ok) > 2 else float('nan'); M['size_mae_log'] = float(np.median(np.abs(mu - ys))) if len(ok) else float('nan')
    json.dump(M, open(out / 'metrics.json', 'w'), indent=1)
    print(f"[glasses {a.tag}] BI-RADS kappa (image only) {kap:.3f} | size r {M['size_r']:.2f} | " + ' | '.join(lines), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--views', default='frame,fovea,acoustic'); ap.add_argument('--frame_max', type=int, default=720); ap.add_argument('--fixar', type=int, default=1)
    ap.add_argument('--rel', type=int, default=1); ap.add_argument('--lex', type=int, default=1); ap.add_argument('--la', type=float, default=1.0)
    ap.add_argument('--unfreeze', type=int, default=6); ap.add_argument('--epochs', type=int, default=6); ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr_enc', type=float, default=2e-5); ap.add_argument('--lr_head', type=float, default=1e-3); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--fold', type=int, default=0); ap.add_argument('--nfold', type=int, default=1)
    ap.add_argument('--max_batches', type=int, default=0); ap.add_argument('--pred_limit', type=int, default=0)
    ap.add_argument('--tgc', type=float, default=0.0)
    ap.add_argument('--unit', default=''); ap.add_argument('--unit_k', type=int, default=32)
    ap.add_argument('--busbra', type=int, default=0); ap.add_argument('--busbra_w', type=float, default=1.0)
    ap.add_argument('--phys', type=int, default=0); ap.add_argument('--idn', type=int, default=0); ap.add_argument('--lr_idn', type=float, default=1e-2)
    ap.add_argument('--busi', type=int, default=0)
    ap.add_argument('--eval_only', default='')
    a = ap.parse_args(); a.views = [v for v in a.views.split(',') if v and v != 'frame']; run(a)
