#!/usr/bin/env python3
"""gen_smc.py (GPU; 10-31): the negative kernel of definition 32 (10-31 theory report),
    Q*(x- | x)  proportional to  K(x- | x) exp(-sum_j lambda_j l_j(x-; x)),
sampled by a Feynman-Kac particle filter (FK steering; no gradients) over a stochastic DDIM sampler, the reference kernel K, with the
multipliers lambda shared by all frames and set by dual ascent.
Frames: those of gen_sample.frames (hospital training frames with a minimal sufficient edit). Per frame one window and one repaint region:
v4 checkpoints use the area-scaled window, gen_common.region_v4, the clean context keep x Enc(window with the region filled) and the size
condition; earlier checkpoints the window, region and context of gen_sample.py. Abduction: deterministic inversion of the window under
the reference descriptors d to the start level n (--frac of the --steps grid), xi. Positive x+ = DDIM (eta 0) from xi under d.
Per edit e (target d'_e): --particles N copies of xi move by stochastic DDIM steps (--eta) under d'_e with guidance --w; the kept area is
replaced by the inversion trajectory of the original after every step. At the check levels (--checks, fractions of n) every particle's
predicted clean latent is decoded, pasted into the frame, measured (gen_gates.Measurer) and read by the guide reader: a glasses model
with another encoder, structurally independent of the gate reader (lemma 29). Weights are multiplied by exp(-sum_j lambda_j
(l_j(now) - l_j(previous check))) and a group of N is resampled (systematic) when its effective sample size drops below N/2; the
final sample gets the last increment, so each lineage carries exp(-sum_j lambda_j l_j(final)) (Feynman-Kac telescoping).
Losses, each in [0, 1]: eff = mean over the edited descriptors of 1 - p_guide(target value); keep = mean over the other editable
descriptors of TV(p_guide(. | x-), p_guide(. | x+)); size = min(1, |log area(x-) - log area(x+)|) of the measured boxes.
Reversibility is not sampled for (gate A3 never discriminated); run gen_gates.py with --no_a3.
Dual ascent: --dual rounds on the first --dual_frames frames, lambda_j <- max(0, lambda_j + eta_j (E_Q l_j - alpha_j)) with E_Q the
self-normalised particle average; then the run on all frames with the final lambda. Output as gen_sample.py (samples_<tag>/<key>/
f<f>_pos.png, f<f>_neg<j>.png, manifest.jsonl): the --keep highest-weight particles of every edit become separate negatives, so
gen_gates.py applies the gates unchanged. Aggregates only on stdout.
Usage: gen_smc.py --ckpt CKPT --tag TAG [--frames 120] [--frac 0.8] [--particles 8] [--keep 2] [--w 3] [--eta 1] [--dual 2]"""
import argparse, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
import gen_gates as GG
import gen_sample as GS
from gen_train import DescCond
import eyes as E
import eyes_train as ET
import eyes_extern as EX
from diffusers import UNet2DConditionModel, VQModel, DDIMScheduler

dev = torch.device('cuda')
_rgb = E.rgb
E.rgb = lambda p: p.convert('RGB') if isinstance(p, Image.Image) else _rgb(p)     # the reader dataset may get frames in memory


def load(ckpt):
    ck = torch.load(ckpt, map_location='cpu')
    unet = UNet2DConditionModel.from_pretrained(str(G.KAND / 'unet'), torch_dtype=torch.bfloat16)
    if ck.get('spatial'):
        G.widen_conv_in(unet, sum(ck['spatial']))
    miss, unexp = unet.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck['unet_ema'].items()}, strict=False)
    assert not unexp and not [m for m in miss if 'weight' in m or 'bias' in m], (miss[:5], unexp[:5])
    cond = DescCond(ck['keys'], ck['values'], size=bool(ck.get('size_cond'))); cond.load_state_dict(ck['cond_ema'])
    movq = VQModel.from_pretrained(str(G.KAND / 'movq')).to(dev).eval()
    return unet.to(dev).eval(), cond.to(dev).eval(), movq, DDIMScheduler.from_pretrained(str(G.KAND / 'scheduler')), ck


class Reader:
    """a glasses model loaded once (eyes_extern.run reloads it per call); reads PIL frames with their boxes"""
    def __init__(self, gd):
        ck = torch.load(Path(gd) / 'glasses_full.pt', map_location='cpu'); self.sa = argparse.Namespace(**ck['args'])
        prior = {k: np.array(v) for k, v in ck['prior'].items()}; self.T = ck['T']
        if getattr(self.sa, 'encoder', 'hulu') != 'hulu':
            enc = ET.EncAdapter(self.sa.encoder).float()
        else:
            enc = EX.load_encoder(dev, 'flash_attention_2' if ET.FLASH else 'sdpa').float()
        self.model = ET.Glasses(enc, self.sa, prior).to(dev); self.model.load_state_dict(ck['state'], strict=False); self.model.eval()

    @torch.no_grad()
    def __call__(self, ims, boxes):
        rows = [{'img': im, 'box': b} for im, b in zip(ims, boxes)]; out = [None] * len(rows)
        dl = torch.utils.data.DataLoader(EX.XDS(rows, self.sa), batch_size=8, shuffle=False, num_workers=0, collate_fn=lambda z: z)
        for batch in dl:
            lg, _ = self.model(batch, dev)
            for j, x in enumerate(batch):
                out[x['i']] = {k: torch.softmax((v[j] + self.sa.la * self.model.prior[k].to(dev)).float().cpu() / self.T[k], 0).numpy()
                               for k, v in lg.items()}
        return out


def find_guide(names):
    for n in names.split(','):
        p = GG.E_DIR / f'glasses_{n}'
        if (p / 'glasses_full.pt').exists():
            return n, p
    raise SystemExit(f'no guide glasses among {names}')


def eps_fn(unet, x, ctx, keep, e, e0, t, w, dm=None):
    inp = torch.cat([x, ctx, keep], 1)
    if w == 1.0:
        inp, emb = (torch.cat([inp, dm], 1) if dm is not None else inp), e
    else:
        inp = torch.cat([torch.cat([inp, torch.zeros_like(dm)], 1), torch.cat([inp, dm], 1)]) if dm is not None else torch.cat([inp, inp])
        emb = torch.cat([e0, e])
    tt = torch.full((inp.shape[0],), int(t), device=dev, dtype=torch.long)
    out = torch.cat([unet(sample=inp[k:k + 48].to(torch.bfloat16), timestep=tt[k:k + 48], encoder_hidden_states=None,
                          added_cond_kwargs={'image_embeds': emb[k:k + 48].to(torch.bfloat16)}).sample[:, :4].float() for k in range(0, len(inp), 48)])
    if w == 1.0:
        return out
    u, c = out.chunk(2)
    return u + w * (c - u)


def systematic(logw, rng):
    w = np.exp(logw - logw.max()); w /= w.sum(); c = np.cumsum(w); c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(len(w))) / len(w))


def ess(logw):
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / (w ** 2).sum())


class Ctx:
    def __init__(self, a, unet, cond, movq, sch, ck, guide, meas):
        self.a, self.unet, self.cond, self.movq, self.ck, self.guide, self.meas = a, unet, cond, movq, ck, guide, meas
        self.keys, self.values = ck['keys'], ck['values']; self.v4 = ck.get('region') == 'v4'; self.sizes = ck.get('spatial')
        self.ac = sch.alphas_cumprod.to(dev); step = sch.config.num_train_timesteps // a.steps
        self.ts = [sch.config.steps_offset + i * step for i in range(a.steps)]

    def al(self, t):
        return self.ac[t] if t >= 0 else self.ac[0]

    def dmap(self, idx, keep):
        return G.desc_map(idx, 1 - keep, self.sizes) if self.sizes else None

    def emb(self, idx, zs):
        return self.cond(idx, zs) if self.v4 else self.cond(idx)

    def decode_paste(self, z, frames, wins, reps):
        with torch.no_grad():
            img = torch.cat([self.movq.decode(z[k:k + 8], force_not_quantize=True).sample for k in range(0, len(z), 8)]).cpu().numpy()
        return [G.paste(fr, G.to_pil(img[i]), rp, *wn) for i, (fr, wn, rp) in enumerate(zip(frames, wins, reps))]

    def read(self, ims, boxes0):
        bx = [self.meas.box(im) for im in ims]
        pr = self.guide(ims, [b if b else b0 for b, b0 in zip(bx, boxes0)])
        return bx, pr


def losses(pr, bx, S_e, pr_pos, bx_pos):
    """eff, keep, size of one image against its frame's positive"""
    ef = [1.0 - float(pr[k][tc]) for k, v in S_e if k in pr and (tc := GG.target_class(k, v)) is not None]
    sk = {k for k, _ in S_e}
    kp = [0.5 * float(np.abs(pr[k] - pr_pos[k]).sum()) for k in GG.EDITABLE if k not in sk and k in pr and k in pr_pos]
    sz = min(1.0, abs(math.log(max(GG_area(bx), 1e-6)) - math.log(max(GG_area(bx_pos), 1e-6)))) if bx and bx_pos else 1.0
    return np.array([np.mean(ef) if ef else 0.0, np.mean(kp) if kp else 0.0, sz])


def GG_area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def run(C, F, lam, od=None, man=None):
    """SMC over the frames F with multipliers lam; returns per-group self-normalised mean final losses; writes images if od"""
    a = C.a; N = a.particles; n = max(1, int(round(a.frac * a.steps))); checks = sorted({max(1, int(round(c * n))) for c in a.checks}, reverse=True)
    stats = []; t0 = time.time()
    for i in range(0, len(F), a.bf):
        B = F[i:i + a.bf]; P = []
        for r in B:
            im = G.rgb(r['img']); x0, y0, side = G.window(*im.size, r['box'], by_area=C.v4); bc = G.to_crop(r['box'], x0, y0, side)
            if C.v4:
                rep, kinds = G.region_v4(bc, c=a.region_c), [f'v4c{a.region_c}']
            else:
                kinds = sorted(set().union(*[G.edit_kinds(c['e']) for c in r['edits']])); rep = G.region(bc, set(kinds))
            x = G.crop_array(im, x0, y0, side)
            P.append(dict(im=im, win=(x0, y0, side), rep=rep, kinds=kinds, x=x, xbar=G.fill_region(x, rep) if C.v4 else x,
                          keep=G.latent_keep(rep), zs=G.scale_cond(bc) if C.v4 else 0.0))
        X = torch.tensor(np.stack([p['x'] for p in P])).to(dev); XB = torch.tensor(np.stack([p['xbar'] for p in P])).to(dev)
        keep = torch.tensor(np.stack([p['keep'] for p in P]))[:, None].to(dev); zs = torch.tensor([p['zs'] for p in P], dtype=torch.float32, device=dev)
        with torch.no_grad():
            z0 = C.movq.encode(X).latents; ctx = (C.movq.encode(XB).latents if C.v4 else z0) * keep
            d = torch.tensor([G.encode_desc(r['desc'], C.keys, C.values) for r in B], device=dev)
            ed, e0 = C.emb(d, zs), C.emb(torch.zeros_like(d), zs)
            traj, xx = [z0], z0
            for j, t in enumerate(C.ts[:n]):      # deterministic inversion under d (guidance 1): abduction
                tp = C.ts[j - 1] if j else -1; ep = eps_fn(C.unet, xx, ctx, keep, ed, e0, t, 1.0, C.dmap(d, keep))
                x0_ = (xx - (1 - C.al(tp)).sqrt() * ep) / C.al(tp).sqrt(); xx = C.al(t).sqrt() * x0_ + (1 - C.al(t)).sqrt() * ep; traj.append(xx)
            zp = traj[n]
            for j in range(n - 1, -1, -1):        # positive: DDIM eta 0 from xi under d
                t, tp = C.ts[j], (C.ts[j - 1] if j else -1); ep = eps_fn(C.unet, zp, ctx, keep, ed, e0, t, a.w, C.dmap(d, keep))
                x0_ = (zp - (1 - C.al(t)).sqrt() * ep) / C.al(t).sqrt(); zp = C.al(tp).sqrt() * x0_ + (1 - C.al(tp)).sqrt() * ep
                zp = keep * traj[j] + (1 - keep) * zp
        pos_ims = C.decode_paste(zp, [p['im'] for p in P], [p['win'] for p in P], [p['rep'] for p in P])
        bx_pos, pr_pos = C.read(pos_ims, [r['box'] for r in B])
        # particle jobs: (frame, edit) groups of N
        G_ = [(fi, ei) for fi, r in enumerate(B) for ei in range(len(r['edits']))]
        jf = torch.tensor([fi for fi, _ in G_ for _ in range(N)], device=dev)
        idx = []
        for fi, ei in G_:
            dd = dict(B[fi]['desc']); dd.update({k: v for k, v in B[fi]['edits'][ei]['e']}); idx += [G.encode_desc(dd, C.keys, C.values)] * N
        idx = torch.tensor(idx, device=dev)
        with torch.no_grad():
            ej, e0j = C.emb(idx, zs[jf]), C.emb(torch.zeros_like(idx), zs[jf])
        gen = torch.Generator(device=dev).manual_seed(int(B[0]['key'][:8], 16))
        rng = np.random.default_rng(int(B[0]['key'][8:16], 16))
        z = traj[n][jf].clone(); kj, cj = keep[jf], ctx[jf]; logw = np.zeros(len(G_) * N); last = np.zeros((len(G_) * N, 3))
        frames_j = [P[fi]['im'] for fi in jf.tolist()]; wins_j = [P[fi]['win'] for fi in jf.tolist()]; reps_j = [P[fi]['rep'] for fi in jf.tolist()]
        boxes0_j = [B[fi]['box'] for fi in jf.tolist()]

        def score(lat):
            ims = C.decode_paste(lat, frames_j, wins_j, reps_j); bx, pr = C.read(ims, boxes0_j)
            L = np.stack([losses(pr[q], bx[q], B[G_[q // N][0]]['edits'][G_[q // N][1]]['e'], pr_pos[G_[q // N][0]], bx_pos[G_[q // N][0]])
                          for q in range(len(ims))])
            return L, ims, bx

        for j in range(n - 1, -1, -1):
            t, tp = C.ts[j], (C.ts[j - 1] if j else -1)
            with torch.no_grad():
                ep = eps_fn(C.unet, z, cj, kj, ej, e0j, t, a.w, C.dmap(idx, kj))
                at, ap = C.al(t), C.al(tp); x0_ = (z - (1 - at).sqrt() * ep) / at.sqrt()
                sig = a.eta * ((1 - ap) / (1 - at)).sqrt() * (1 - at / ap).sqrt() if j else torch.zeros((), device=dev)
                z = ap.sqrt() * x0_ + (1 - ap - sig ** 2).clamp(min=0).sqrt() * ep + sig * torch.randn(z.shape, generator=gen, device=dev)
                z = kj * traj[j][jf] + (1 - kj) * z
            if j in checks and j > 0:
                L, _, _ = score(kj * z0[jf] + (1 - kj) * x0_)
                logw += -(L - last) @ lam; last = L
                for g in range(len(G_)):
                    s = slice(g * N, (g + 1) * N)
                    if ess(logw[s]) < N / 2:
                        ix = systematic(logw[s], rng) + g * N; sel = torch.tensor(ix, device=dev)
                        z[g * N:(g + 1) * N] = z[sel]; last[s] = last[ix]; logw[s] = 0.0
        L, ims, bx = score(z)
        logw += -(L - last) @ lam
        for g, (fi, ei) in enumerate(G_):
            s = slice(g * N, (g + 1) * N); w = np.exp(logw[s] - logw[s].max()); w /= w.sum()
            stats.append((w[:, None] * L[s]).sum(0))
        if od is not None:
            pos = {}
            for fi, r in enumerate(B):
                p = P[fi]; Wd, Hd = p['im'].size; m = G.region_px(p['rep'], *p['win'], Wd, Hd); kd = od / r['key']; kd.mkdir(exist_ok=True)
                pos_ims[fi].save(kd / f'f{a.frac}_pos.png')
                pos[fi] = {'image_path': r['image_path'], 'img': r['img'], 'key': r['key'], 'dir': r['dir'], 'y_ge4a': r['y_ge4a'], 'frac': a.frac,
                           'kinds': p['kinds'], 'window': list(p['win']), 'box': r['box'], 'desc': r['desc'], 'pos': f'{r["key"]}/f{a.frac}_pos.png',
                           'psnr_pos': round(float(G.psnr(pos_ims[fi], p['im'], m)), 3), 'negs': [], 'm': m}
            for g, (fi, ei) in enumerate(G_):
                s = np.arange(g * N, (g + 1) * N); top = s[np.argsort(-logw[s])][:a.keep]; c = B[fi]['edits'][ei]; rec = pos[fi]
                for q in top:
                    jn = len(rec['negs']); ims[q].save(od / B[fi]['key'] / f'f{a.frac}_neg{jn}.png')
                    rec['negs'].append({'e': c['e'], 'ps': c['ps'], 'support': c['support'], 'img': f'{B[fi]["key"]}/f{a.frac}_neg{jn}.png',
                                        'psnr_rev': None, 'psnr_neg_x': round(float(G.psnr(ims[q], P[fi]['im'], rec['m'])), 3),
                                        'smc': {'logw': round(float(logw[q] - logw[s].max()), 4), 'loss': [round(float(v), 4) for v in L[q]]}})
            for fi in range(len(B)):
                rec = dict(pos[fi]); rec.pop('m'); man.write(json.dumps(rec, ensure_ascii=False) + '\n')
            man.flush()
        done = min(i + a.bf, len(F))
        if done % 12 < a.bf or done == len(F):
            print(f'[gen smc {a.tag}] {done}/{len(F)} frames, {(time.time() - t0) / done:.1f}s/frame', flush=True)
    return np.array(stats)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--frames', type=int, default=120); ap.add_argument('--edits', type=int, default=3); ap.add_argument('--frac', type=float, default=0.8)
    ap.add_argument('--steps', type=int, default=25); ap.add_argument('--w', type=float, default=3.0); ap.add_argument('--eta', type=float, default=1.0)
    ap.add_argument('--particles', type=int, default=8); ap.add_argument('--keep', type=int, default=2); ap.add_argument('--bf', type=int, default=2)
    ap.add_argument('--checks', default='0.5,0.25'); ap.add_argument('--guide', default='enc_lingshu,enc_internvit,enc_sl2so')
    ap.add_argument('--lam0', default='4,4,4'); ap.add_argument('--alpha', default='0.35,0.10,0.18'); ap.add_argument('--eta_dual', default='4,4,4')
    ap.add_argument('--dual', type=int, default=2); ap.add_argument('--dual_frames', type=int, default=16)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--region_c', type=float, default=2.0, help='v4 region: square side c x sqrt(box area) (proposition 38: smaller c, more specificity)')
    a = ap.parse_args(); a.checks = [float(c) for c in a.checks.split(',') if c]
    unet, cond, movq, sch, ck = load(a.ckpt); gname, gdir = find_guide(a.guide)
    C = Ctx(a, unet, cond, movq, sch, ck, Reader(gdir), GG.Measurer())
    rows = [json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()]
    F = GS.frames(a, C.keys, C.values, rows)
    lam, alpha, eta = (np.array([float(v) for v in s.split(',')]) for s in (a.lam0, a.alpha, a.eta_dual))
    print(f'[gen smc {a.tag}] ckpt {a.ckpt} step {ck["step"]} region {ck.get("region", "v1")} size {bool(ck.get("size_cond"))}; guide {gname}; '
          f'frames {len(F)} (' + ', '.join(f'{k} {v}' for k, v in Counter(r["dir"] for r in F).items()) + f'); N {a.particles}, keep {a.keep}, '
          f'frac {a.frac}, w {a.w}, eta {a.eta}, checks {a.checks}, region_c {a.region_c}; lambda0 {lam.tolist()}, alpha {alpha.tolist()}', flush=True)
    Fd = [F[k] for k in np.random.default_rng(7).permutation(len(F))[:a.dual_frames]]
    for rd in range(a.dual):
        m = run(C, Fd, lam).mean(0); lam = np.maximum(0.0, lam + eta * (m - alpha))
        print(f'[gen smc {a.tag}] dual round {rd + 1}: E_Q loss (eff, keep, size) {np.round(m, 3).tolist()} -> lambda {np.round(lam, 3).tolist()}', flush=True)
    od = G.OUT / f'samples_{a.tag}'; od.mkdir(parents=True, exist_ok=True)
    with open(od / (f'manifest_s{a.shard}.jsonl' if a.nshard > 1 else 'manifest.jsonl'), 'a', encoding='utf-8') as man:
        m = run(C, F, lam, od, man).mean(0)
    print(f'[gen smc {a.tag}] final lambda {np.round(lam, 3).tolist()}; E_Q loss (eff, keep, size) {np.round(m, 3).tolist()}', flush=True)
    print(f'[gen smc {a.tag}] DONE', flush=True)


if __name__ == '__main__':
    main()
