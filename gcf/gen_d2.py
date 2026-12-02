#!/usr/bin/env python3
"""gen_d2.py (GPU, light; 10-31): D2 of the 10-31 theory report. How much information does the generator actually take from the
report descriptors, and does the leaky context code replace it?
Windows: the 64 held-out hospital windows of gen_train.py (same selection), with the sampling-time window and box region. The
denoising error inside the repaint region is measured under four inputs, {descriptors d, null condition} x {leaky context
m * Enc(x), clean context m * Enc(x with the region filled)}, on a grid of levels t, with 4 fixed noise draws per window and level.
With S(t) the sum over the repaint latents of the squared epsilon error and gamma = abar / (1 - abar), the I-MMSE relation gives the
information the model uses from d over the covered range of t:
  I ~ 1/2 * integral (S_null - S_d) d log(gamma)   (nats per window)
Run per checkpoint (by default v1 step 8000 and v3 step 6000). The clean-context numbers carry a train/test mismatch: the model only
ever saw leaky contexts in training. Aggregates only.
Usage: gen_d2.py [--ckpts a,b] [--draws 4]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
from gen_train import held_out
from gen_sample import load

dev = torch.device('cuda')
TS = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950]


def fill(x, rep):
    """x (3, res, res) in [-1, 1], rep (res, res) bool: a copy with the region set to the per-channel mean outside it"""
    y = x.copy(); keep = ~rep
    for c in range(3):
        y[c][rep] = float(x[c][keep].mean()) if keep.any() else 0.0
    return y


def integrate(gap, lg):
    """trapezoid over log gamma; gap (levels, windows) with levels in ascending t, i.e. descending log gamma"""
    return 0.5 * sum((lg[i] - lg[i + 1]) * (gap[i] + gap[i + 1]) / 2 for i in range(len(lg) - 1))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default=f'{G.OUT}/ckpt_v1/step8000.pt,{G.OUT}/ckpt_v3/step6000.pt')
    ap.add_argument('--draws', type=int, default=4); a = ap.parse_args()
    rows = [r for r in (json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()) if not r['colour']]
    ho = [r for r in rows if r['src'] == 'hosp' and held_out(r['pid'])][:64]
    print(f'[gen d2] held-out hospital windows {len(ho)}; t grid {TS}; draws {a.draws}', flush=True)
    out = {}
    for ck in a.ckpts.split(','):
        tag = f'{Path(ck).parent.name}/{Path(ck).stem}'
        unet, cond, movq, sch, meta = load(ck); keys, values, sizes = meta['keys'], meta['values'], meta.get('spatial')
        ac = sch.alphas_cumprod.to(dev)
        X, XF, K, IDX = [], [], [], []
        for r in ho:
            im = G.rgb(r['img']); x0, y0, side = G.window(*im.size, r['box']); x = G.crop_array(im, x0, y0, side)
            rep = G.region(G.to_crop(r['box'], x0, y0, side), {'box'})
            X.append(x); XF.append(fill(x, rep)); K.append(G.latent_keep(rep)); IDX.append(G.encode_desc(r['desc'], keys, values))
        enc = lambda arr: torch.cat([movq.encode(torch.tensor(np.stack(arr[i:i + 16])).to(dev)).latents.float() for i in range(0, len(arr), 16)])
        z0, zf = enc(X), enc(XF)
        keep = torch.tensor(np.stack(K))[:, None].to(dev); rep = 1 - keep; idx = torch.tensor(IDX, device=dev); idx0 = torch.zeros_like(idx)
        emb = {'d': (cond(idx).float(), idx), 'null': (cond(idx0).float(), idx0)}
        ctx = {'leaky': z0 * keep, 'clean': zf * keep}
        S = {(c, q): np.zeros((len(TS), len(ho))) for c in emb for q in ctx}
        for ti, t in enumerate(TS):
            for dr in range(a.draws):
                n = torch.randn(z0.shape, generator=torch.Generator(device='cpu').manual_seed(1000 * ti + dr)).to(dev)
                zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * n
                for q, cz in ctx.items():
                    for c, (e, ii) in emb.items():
                        inp = [zt, cz, keep] + ([G.desc_map(ii, rep, sizes)] if sizes else [])
                        inp = torch.cat(inp, 1); preds = []
                        for j in range(0, len(ho), 16):
                            tt = torch.full((inp[j:j + 16].shape[0],), t, device=dev, dtype=torch.long)
                            preds.append(unet(sample=inp[j:j + 16].to(torch.bfloat16), timestep=tt, encoder_hidden_states=None,
                                              added_cond_kwargs={'image_embeds': e[j:j + 16].to(torch.bfloat16)}).sample[:, :4].float())
                        pred = torch.cat(preds)
                        S[(c, q)][ti] += (((pred - n) ** 2) * rep).sum((1, 2, 3)).cpu().numpy() / a.draws
        lg = [float(torch.log(ac[t] / (1 - ac[t]))) for t in TS]
        nd = float(rep.sum((1, 2, 3)).mean()) * 4
        res = {}
        for q in ctx:
            gap = S[('null', q)] - S[('d', q)]
            info = integrate(gap, lg)
            res[q] = {'info_nats_mean': float(info.mean()), 'info_nats_median': float(np.median(info)), 'info_nats_q25': float(np.quantile(info, 0.25)),
                      'gap_per_t': [float(v) for v in gap.mean(1)], 'S_d_per_dim': [float(v) for v in S[('d', q)].mean(1) / nd],
                      'S_null_per_dim': [float(v) for v in S[('null', q)].mean(1) / nd]}
            print(f'[gen d2 {tag}] {q} context: information from d ~ {info.mean():.1f} nats per window (median {np.median(info):.1f}, '
                  f'IQR from {np.quantile(info, 0.25):.1f}; repaint latent dims {nd:.0f}); per-dim error with d / null at t ' +
                  ', '.join(f'{t}: {a1:.4f}/{a2:.4f}' for t, a1, a2 in zip(TS, res[q]['S_d_per_dim'], res[q]['S_null_per_dim'])), flush=True)
        out[tag] = res
        del unet; torch.cuda.empty_cache()
    with open(G.OUT / 'diag_d2.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print('[gen d2] reading: if the information from d is much smaller with the leaky context than with the clean one, the network reads '
          'the leak instead of the descriptors (proposition 35 (i)). The integral covers t 50-950 only.', flush=True)
    print('[gen d2] DONE', flush=True)


if __name__ == '__main__':
    main()
