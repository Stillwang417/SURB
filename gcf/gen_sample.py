#!/usr/bin/env python3
"""gen_sample.py (GPU; 10-30): candidate positive / negative pairs for the hospital training frames from the fine-tuned generator.
Frames: neg_edits_v2_train.jsonl rows whose descriptor -> BI-RADS probe agrees with the reference label and that have a minimal
sufficient edit, without a colour overlay in the lesion window; the first --edits edits of each row in the table's order (the first is
the minimal sufficient edit of definition 19, then the next ones). --frames N takes N/2 up and N/2 down frames (fixed hash order).
One window (scale 3) and one repaint region per frame: the union of what the chosen edits need (box; + transposed box for orientation;
+ the area below for posterior), so every image of a frame passes through the same encoder, region, sampler and decoder.
For each start fraction f of an --steps DDIM grid: deterministic inversion of the window under the reference descriptors d (guidance 1,
kept area fixed to the clean latents) to one noise xi, then DDIM (eta 0, guidance --w, the kept area replaced at every level by the
inversion trajectory of the original):
  positive  x+   = G(xi, d)        (the null edit; composition gate A1 compares it with x)
  negative  x-_e = G(xi, d'_e)     (one per edit e)
  reversal  x^_e = G(Inv(x-_e, d'_e), d)   (reversibility gate A3 compares it with x+; only the distance is kept)
Windows are pasted back into the native frame inside the feathered region only. Saved under OUT/samples_<tag>/<key>/: f<f>_pos.png and
f<f>_neg<j>.png; OUT/samples_<tag>/manifest[_shard].jsonl has one line per frame and fraction with the region PSNRs (native
resolution, grey levels). The gates (evidence model, size lock, thresholds) are gen_gates.py.
Usage: gen_sample.py --ckpt OUT/ckpt_v1/step8000.pt --tag v1p [--frames 200] [--fracs 0.6,0.8] [--w 3] [--steps 25] [--edits 3]
       [--shard k --nshard n]"""
import argparse, hashlib, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
from gen_train import DescCond
from diffusers import UNet2DConditionModel, VQModel, DDIMScheduler

dev = torch.device('cuda')
NEGS = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/negs'))


def load(ckpt):
    """ckpt 'none' (pipeline smoke test only): the pretrained UNet and an untrained descriptor embedding"""
    unet = UNet2DConditionModel.from_pretrained(str(G.KAND / 'unet'), torch_dtype=torch.bfloat16)
    if ckpt != 'none' and torch.load(ckpt, map_location='cpu', mmap=True).get('spatial'):
        G.widen_conv_in(unet, sum(torch.load(ckpt, map_location='cpu', mmap=True)['spatial']))
    if ckpt == 'none':
        keys, values = G.load_vocab(); torch.manual_seed(0); cond = DescCond(keys, values); ck = {'keys': keys, 'values': values, 'step': 0}
    else:
        ck = torch.load(ckpt, map_location='cpu')
        miss, unexp = unet.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck['unet_ema'].items()}, strict=False)
        assert not unexp and not [m for m in miss if 'weight' in m or 'bias' in m], (miss[:5], unexp[:5])
        cond = DescCond(ck['keys'], ck['values']); cond.load_state_dict(ck['cond_ema'])
    movq = VQModel.from_pretrained(str(G.KAND / 'movq')).to(dev).eval()
    return unet.to(dev).eval(), cond.to(dev).eval(), movq, DDIMScheduler.from_pretrained(str(G.KAND / 'scheduler')), ck


class Sampler:
    def __init__(self, unet, sch, n, sizes=None):
        self.unet, self.ac, self.sizes = unet, sch.alphas_cumprod.to(dev), sizes; step = sch.config.num_train_timesteps // n
        self.idx = None     # descriptor indices of the current jobs (v3 spatial map)
        self.ts = [sch.config.steps_offset + i * step for i in range(n)]

    def a(self, t):
        return self.ac[t] if t >= 0 else self.ac[0]

    @torch.no_grad()
    def eps(self, x, z0k, keep, e, t, e_null=None, w=1.0, idx=None):
        inp = torch.cat([x, z0k, keep], 1)
        dm = G.desc_map(idx, 1 - keep, self.sizes) if self.sizes else None
        if e_null is None or w == 1.0:
            emb, rep = e, 1
            if dm is not None:
                inp = torch.cat([inp, dm], 1)
        else:
            if dm is not None:
                inp = torch.cat([torch.cat([inp, torch.zeros_like(dm)], 1), torch.cat([inp, dm], 1)]); emb, rep = torch.cat([e_null.expand(e.shape[0], -1), e]), 2
            else:
                inp, emb, rep = torch.cat([inp, inp]), torch.cat([e_null.expand(e.shape[0], -1), e]), 2
        tt = torch.full((inp.shape[0],), int(t), device=dev, dtype=torch.long)
        out = self.unet(sample=inp.to(torch.bfloat16), timestep=tt, encoder_hidden_states=None,
                        added_cond_kwargs={'image_embeds': emb.to(torch.bfloat16)}).sample[:, :4].float()
        if rep == 1:
            return out
        u, c = out.chunk(2)
        return u + w * (c - u)

    @torch.no_grad()
    def invert(self, z, z0k, keep, e, n, idx=None):
        """inversion of z up to level n (epsilon at the target level); returns the trajectory [z, x_t1, ..., x_tn]"""
        traj, x = [z], z
        for j, t in enumerate(self.ts[:n]):
            tp = self.ts[j - 1] if j else -1; ep = self.eps(x, z0k, keep, e, t, idx=idx)
            x0 = (x - (1 - self.a(tp)).sqrt() * ep) / self.a(tp).sqrt(); x = self.a(t).sqrt() * x0 + (1 - self.a(t)).sqrt() * ep; traj.append(x)
        return traj

    @torch.no_grad()
    def sample(self, x, z0k, keep, e, e_null, w, n, traj, idx=None):
        """DDIM (eta 0) from level n down to 0; traj[j] (level j, of the original) replaces the kept area after every step"""
        for j in range(n - 1, -1, -1):
            t, tp = self.ts[j], (self.ts[j - 1] if j else -1); ep = self.eps(x, z0k, keep, e, t, e_null, w, idx=idx)
            x0 = (x - (1 - self.a(t)).sqrt() * ep) / self.a(t).sqrt(); x = self.a(tp).sqrt() * x0 + (1 - self.a(tp)).sqrt() * ep
            x = keep * traj[j] + (1 - keep) * x
        return x


def frames(a, keys, values, rows):
    hosp = {r['image_path']: r for r in rows if r['src'] == 'hosp'}
    T = [json.loads(l) for l in open(NEGS / 'neg_edits_v2_train.jsonl', encoding='utf-8') if l.strip()]
    out = []
    for q in T:
        r = hosp.get(q['image_path'])
        if not (q['consistent'] and q['m'] > 0 and r and not r['colour']):
            continue
        ed = []
        for c in q['edits']:
            e = [(k, v) for k, v in c['e']]
            if all(k in keys and v in values[k] for k, v in e):
                ed.append({'e': e, 'ps': c['ps'], 'support': c['support']})
            if len(ed) >= a.edits:
                break
        if ed:
            out.append({**r, 'dir': q['dir'], 'y_ge4a': q['y_ge4a'], 'edits': ed, 'key': hashlib.md5(r['image_path'].encode()).hexdigest()[:16]})
    out.sort(key=lambda r: r['key'])
    if a.frames:
        up, dn = [r for r in out if r['dir'] == 'up'], [r for r in out if r['dir'] == 'down']
        nd = min(len(dn), a.frames // 2); out = dn[:nd] + up[:a.frames - nd]
    return out[a.shard::a.nshard]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--frames', type=int, default=0); ap.add_argument('--fracs', default='0.6,0.8'); ap.add_argument('--w', type=float, default=3.0)
    ap.add_argument('--steps', type=int, default=25); ap.add_argument('--edits', type=int, default=3); ap.add_argument('--bf', type=int, default=4)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--noise', default='inv', choices=['inv', 'sdedit'], help='inv: DDIM inversion of the original; sdedit: forward noise with a\n'
                    'per-frame seed shared by the positive, the negatives and the reversals (the kept area follows the same noised trajectory)')
    a = ap.parse_args()
    unet, cond, movq, sch, ck = load(a.ckpt); keys, values = ck['keys'], ck['values']; S = Sampler(unet, sch, a.steps, ck.get('spatial'))
    rows = [json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()]
    F = frames(a, keys, values, rows); od = G.OUT / f'samples_{a.tag}'; od.mkdir(parents=True, exist_ok=True)
    fracs = [float(f) for f in a.fracs.split(',')]
    print(f'[gen sample {a.tag}] ckpt {a.ckpt} step {ck["step"]}; frames {len(F)} (' + ', '.join(f'{k} {v}' for k, v in Counter(r["dir"] for r in F).items()) +
          f'); edits/frame {np.mean([len(r["edits"]) for r in F]):.2f}; fracs {fracs}; w {a.w}; grid {a.steps}; noise {a.noise}', flush=True)
    man = open(od / (f'manifest_s{a.shard}.jsonl' if a.nshard > 1 else 'manifest.jsonl'), 'a', encoding='utf-8')
    with torch.no_grad():
        e_null = cond(torch.zeros(1, len(keys), dtype=torch.long, device=dev))
    t0 = time.time(); done = 0
    for i in range(0, len(F), a.bf):
        B = F[i:i + a.bf]; ims, X, K, R, W = [], [], [], [], []
        for r in B:
            im = G.rgb(r['img']); x0, y0, side = G.window(*im.size, r['box']); kinds = set().union(*[G.edit_kinds(c['e']) for c in r['edits']])
            rep = G.region(G.to_crop(r['box'], x0, y0, side), kinds); ims.append(im); X.append(G.crop_array(im, x0, y0, side)); R.append(rep)
            K.append(G.latent_keep(rep)); W.append((x0, y0, side, sorted(kinds)))
        x = torch.tensor(np.stack(X)).to(dev); keep = torch.tensor(np.stack(K))[:, None].to(dev)
        with torch.no_grad():
            z0 = movq.encode(x).latents
        z0k = z0 * keep
        d = torch.tensor([G.encode_desc(r['desc'], keys, values) for r in B], device=dev)
        jf, jd = list(range(len(B))), [G.encode_desc(r['desc'], keys, values) for r in B]      # jobs: positives first, then negatives
        for fi, r in enumerate(B):
            for c in r['edits']:
                dd = dict(r['desc']); dd.update({k: v for k, v in c['e']}); jf.append(fi); jd.append(G.encode_desc(dd, keys, values))
        jf_t = torch.tensor(jf, device=dev)
        with torch.no_grad():
            ed, ejd = cond(d), cond(torch.tensor(jd, device=dev))
        for f in fracs:
            n = max(1, int(round(f * a.steps)))
            if a.noise == 'inv':
                traj = S.invert(z0, z0k, keep, ed, n, idx=d)
            else:      # one fixed noise per frame (seeded by the frame key), shared by every image of the frame
                eps0 = torch.stack([torch.randn(z0.shape[1:], generator=torch.Generator().manual_seed(int(r['key'][:8], 16))) for r in B]).to(dev)
                traj = [z0] + [S.a(t).sqrt() * z0 + (1 - S.a(t)).sqrt() * eps0 for t in S.ts[:n]]
            jt = [t[jf_t] for t in traj]
            jdt = torch.tensor(jd, device=dev)
            z = S.sample(jt[n], z0k[jf_t], keep[jf_t], ejd, e_null, a.w, n, jt, idx=jdt)
            nb = len(B); neg = jf_t[nb:]
            if a.noise == 'inv':
                rt = S.invert(z[nb:], z0k[neg], keep[neg], ejd[nb:], n, idx=jdt[nb:])
            else:      # re-noise the negative with the frame's own noise to the start level
                tn = S.ts[n - 1]; rt = [None] * n + [S.a(tn).sqrt() * z[nb:] + (1 - S.a(tn)).sqrt() * eps0[neg]]
            zr = S.sample(rt[n], z0k[neg], keep[neg], ed[neg], e_null, a.w, n, [t[neg] for t in traj], idx=d[neg])
            with torch.no_grad():
                img = torch.cat([movq.decode(z[k:k + 8], force_not_quantize=True).sample for k in range(0, len(z), 8)]).cpu().numpy()
                imr = torch.cat([movq.decode(zr[k:k + 8], force_not_quantize=True).sample for k in range(0, len(zr), 8)]).cpu().numpy()
            pos = {}
            for fi, r in enumerate(B):
                x0, y0, side, kinds = W[fi]; fr = ims[fi]; Wd, Hd = fr.size; m = G.region_px(R[fi], x0, y0, side, Wd, Hd)
                p = G.paste(fr, G.to_pil(img[fi]), R[fi], x0, y0, side); kd = od / r['key']; kd.mkdir(exist_ok=True)
                p.save(kd / f'f{f}_pos.png'); pos[fi] = (p, m, {'image_path': r['image_path'], 'img': r['img'], 'key': r['key'], 'dir': r['dir'],
                       'y_ge4a': r['y_ge4a'], 'frac': f, 'kinds': kinds, 'window': [x0, y0, side], 'box': r['box'], 'desc': r['desc'],
                       'pos': f'{r["key"]}/f{f}_pos.png', 'psnr_pos': round(float(G.psnr(p, fr, m)), 3), 'negs': []})
            for q in range(nb, len(jf)):
                fi = jf[q]; r = B[fi]; x0, y0, side, _ = W[fi]; p, m, rec = pos[fi]; j = len(rec['negs'])
                nimg = G.paste(ims[fi], G.to_pil(img[q]), R[fi], x0, y0, side); nimg.save(od / r['key'] / f'f{f}_neg{j}.png')
                rimg = G.paste(ims[fi], G.to_pil(imr[q - nb]), R[fi], x0, y0, side); c = r['edits'][j]
                rec['negs'].append({'e': c['e'], 'ps': c['ps'], 'support': c['support'], 'img': f'{r["key"]}/f{f}_neg{j}.png',
                                    'psnr_rev': round(float(G.psnr(rimg, p, m)), 3), 'psnr_neg_x': round(float(G.psnr(nimg, ims[fi], m)), 3)})
            for fi in range(nb):
                man.write(json.dumps(pos[fi][2], ensure_ascii=False) + '\n')
            man.flush()
        done += len(B)
        if done % 20 < a.bf or done == len(F):
            print(f'[gen sample {a.tag}] {done}/{len(F)} frames, {(time.time() - t0) / done:.1f}s/frame', flush=True)
    print(f'[gen sample {a.tag}] DONE {done} frames in {(time.time() - t0) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
