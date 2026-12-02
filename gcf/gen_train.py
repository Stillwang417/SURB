#!/usr/bin/env python3
"""gen_train.py (GPU; 10-30): fine-tune the Kandinsky 2.2 decoder-inpaint UNet on breast-ultrasound windows, conditioned on the seven
report descriptors instead of a CLIP image embedding (no prior is used or downloaded).
Data (gen_data.py, OUT/gen_rows_train.jsonl): hospital training frames without a colour overlay, BUSI with UNED descriptors, BUS-BRA
without descriptors; sampled with weights 2 / 1 / 0.5 so that about 60% of the windows are hospital frames. 5% of the hospital patients
(hash of the patient id) are held out for a fixed held-out denoising loss; they are still VLM training frames, never validation frames.
Window: side ~ U(2.4, 3.6) x the longer box side (>= 192 px), centre jittered by up to 8% of the side, horizontal flip with p 0.5
(no vertical flip: posterior features point down), resized to 512. Repaint region: the box dilated by U(1.05, 1.5) (55%), box U
transposed box (15%), box plus one box height below (15%), or a random rectangle over 10-40% of the window (15%); latent keep mask as
the pipeline (1 = keep, repaint grown by one latent pixel); the masked-latent input is the clean latent times the keep mask.
Condition: e = e_null + sum_k E_k[d_k] with E_k[0] = 0 (unknown); each descriptor drops to unknown with p 0.1 and the whole condition to
e_null with p 0.1 (classifier-free guidance). e enters where the UNet reads a CLIP image embedding (image_proj and add-embedding).
Loss: epsilon MSE on the four latent channels (the DDIM sampler ignores the variance channels), weight 1 in the repaint area and 0.1
outside. AdamW 8-bit, lr 2e-5 UNet / 1e-3 embeddings, 500 warm-up steps, bf16 autocast, gradient checkpointing, EMA 0.999 of all
trainable weights; EMA checkpoints (bf16) at --save steps.
v2 options (10-30, after pilot 1 rendered no suspicious morphology): --init (continue from an EMA checkpoint), --balance (oversample
windows carrying suspicious descriptor values), --p_drop / --p_uncond (condition dropout, i.e. how much classifier-free guidance can amplify).
v4 (10-31, the 10-31 theory report, definition 32 reference kernel): --v4 1 = window side scale x sqrt(box area); repaint region
gen_common.region_v4 (size-only square of c ~ U(1.8, 2.2) x sqrt(area) plus the full column below; random rectangles 15%); clean context
keep x Enc(window with the region filled); size condition log(window side / sqrt(box area)) through a zero-initialised MLP added to e.
Usage: gen_train.py --tag v1 [--steps 8000] [--bs 8] [--save 4000] [--init CKPT --balance 3 --p_drop 0.15 --p_uncond 0.15] [--v4 1]"""
import argparse, hashlib, json, math, random, sys, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
from diffusers import UNet2DConditionModel, VQModel, DDPMScheduler


def fourier(zs):
    """v4 size feature: z = (log scale - 1.2) / 0.6 and sin, cos of 2^k pi z for k = 0..4 -> (B, 11)"""
    z = ((zs.float() - 1.2) / 0.6)[:, None]; f = (2.0 ** torch.arange(5, device=z.device))[None] * math.pi * z
    return torch.cat([z, torch.sin(f), torch.cos(f)], 1)


class DescCond(nn.Module):
    def __init__(self, keys, values, dim=1280, size=False):
        super().__init__()
        self.keys = list(keys)
        self.tabs = nn.ModuleList([nn.Embedding(len(values[k]) + 1, dim, padding_idx=0) for k in self.keys])
        self.null = nn.Parameter(torch.randn(dim))
        for t in self.tabs:
            nn.init.normal_(t.weight, std=1.0); t.weight.data[0].zero_()
        self.size = size
        if size:     # v4: zero-initialised output, so an init checkpoint computes what it computed before
            self.sz = nn.Sequential(nn.Linear(11, 256), nn.SiLU(), nn.Linear(256, dim)); nn.init.zeros_(self.sz[2].weight); nn.init.zeros_(self.sz[2].bias)

    def forward(self, idx, zs=None):
        e = self.null.expand(idx.shape[0], -1)
        for j, t in enumerate(self.tabs):
            e = e + t(idx[:, j])
        if self.size and zs is not None:
            e = e + self.sz(fourier(zs))
        return e


def held_out(pid):
    return int(hashlib.sha256(str(pid).encode()).hexdigest(), 16) % 20 == 0


def rand_rect(rng):
    a = rng.uniform(0.1, 0.4) * G.RES ** 2; ar = math.exp(rng.uniform(-0.7, 0.7)); w = min(G.RES, int(math.sqrt(a * ar))); h = min(G.RES, int(math.sqrt(a / ar)))
    u0, v0 = rng.randint(0, G.RES - w), rng.randint(0, G.RES - h); rep = np.zeros((G.RES, G.RES), bool); rep[v0:v0 + h, u0:u0 + w] = True
    return rep


class WinDS(torch.utils.data.Dataset):
    def __init__(self, rows, keys, values, train=True, v4=False):
        self.rows, self.keys, self.values, self.train, self.v4 = rows, keys, values, train, v4

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; rng = random.Random() if self.train else random.Random(i)
        im = G.rgb(r['img']); W, H = im.size; b = r['box']
        s = rng.uniform(2.4, 3.6); jx, jy = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)
        x0, y0, side = G.window(W, H, b, scale=s, jx=jx, jy=jy, by_area=self.v4); x = G.crop_array(im, x0, y0, side); bc = G.to_crop(b, x0, y0, side)
        u = rng.random()
        if self.v4:
            rep = G.region_v4(bc, c=rng.uniform(1.8, 2.2)) if u < 0.85 else rand_rect(rng)
        elif u < 0.55:
            rep = G.region(bc, {'box'}, dil=rng.uniform(1.05, 1.5))
        elif u < 0.70:
            rep = G.region(bc, {'box', 'orient'})
        elif u < 0.85:
            rep = G.region(bc, {'box', 'post'})
        else:
            rep = rand_rect(rng)
        if self.train and rng.random() < 0.5:
            x = x[:, :, ::-1].copy(); rep = rep[:, ::-1].copy()
        idx = G.encode_desc(r['desc'], self.keys, self.values)
        item = {'x': torch.from_numpy(np.ascontiguousarray(x)), 'keep': torch.from_numpy(G.latent_keep(rep))[None], 'idx': torch.tensor(idx, dtype=torch.long)}
        if self.v4:
            item['xbar'] = torch.from_numpy(np.ascontiguousarray(G.fill_region(x, rep))); item['zs'] = torch.tensor(G.scale_cond(bc), dtype=torch.float32)
        return item


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--save', type=int, default=4000); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lr_cond', type=float, default=1e-3); ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default='', help='start from an EMA checkpoint of an earlier run (UNet and embeddings)')
    ap.add_argument('--balance', type=float, default=0.0, help='sampling weight x (1 + balance x number of suspicious descriptor values)')
    ap.add_argument('--p_drop', type=float, default=0.1); ap.add_argument('--p_uncond', type=float, default=0.1)
    ap.add_argument('--spatial', type=int, default=0, help='v3: also feed the descriptors as a spatial one-hot map inside the repaint area (extra input channels)')
    ap.add_argument('--lr_in', type=float, default=1e-4, help='learning rate of the widened input convolution (v3)')
    ap.add_argument('--v4', type=int, default=0, help='v4: area-scaled window, size-only region with the column below, clean context, size condition')
    a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    out = G.OUT / f'ckpt_{a.tag}'; out.mkdir(parents=True, exist_ok=True)
    keys, values = G.load_vocab()
    rows = [r for r in (json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()) if not r['colour']]
    tr = [r for r in rows if not (r['src'] == 'hosp' and held_out(r['pid']))]; ho = [r for r in rows if r['src'] == 'hosp' and held_out(r['pid'])][:64]
    wsrc = {'hosp': 2.0, 'busi': 1.0, 'busbra': 0.5}
    SUSP = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减'}
    nsusp = lambda r: sum(r['desc'].get(k) == v for k, v in SUSP.items())
    wts = [wsrc[r['src']] * (1.0 + a.balance * nsusp(r)) for r in tr]
    smp = torch.utils.data.WeightedRandomSampler(wts, num_samples=a.steps * a.bs, replacement=True)
    if a.balance:
        sh = sum(w for w, r in zip(wts, tr) if nsusp(r)) / sum(wts)
        print(f'[gen train {a.tag}] balance {a.balance}: windows with a suspicious value drawn {sh:.1%} of the time (unweighted {np.mean([nsusp(r) > 0 for r in tr]):.1%})', flush=True)
    dl = torch.utils.data.DataLoader(WinDS(tr, keys, values, v4=bool(a.v4)), batch_size=a.bs, sampler=smp, num_workers=8, drop_last=True, persistent_workers=True)
    hb = next(iter(torch.utils.data.DataLoader(WinDS(ho, keys, values, train=False, v4=bool(a.v4)), batch_size=len(ho), shuffle=False, num_workers=4)))
    print(f'[gen train {a.tag}] windows: train {len(tr)} (' + ', '.join(f'{s} {sum(r["src"] == s for r in tr)}' for s in wsrc) +
          f'), held-out hospital {len(ho)}; steps {a.steps} x bs {a.bs}; descriptors {keys}', flush=True)
    movq = VQModel.from_pretrained(str(G.KAND / 'movq')).to(dev).eval().requires_grad_(False)
    unet = UNet2DConditionModel.from_pretrained(str(G.KAND / 'unet')).to(dev); unet.enable_gradient_checkpointing(); unet.train()
    cond = DescCond(keys, values, size=bool(a.v4)).to(dev); sch = DDPMScheduler.from_pretrained(str(G.KAND / 'scheduler'))
    if a.init:
        ck = torch.load(a.init, map_location='cpu'); assert ck['keys'] == keys and ck['values'] == values, 'vocabulary differs from the init checkpoint'
        miss, unexp = unet.load_state_dict({k: v.float() for k, v in ck['unet_ema'].items()}, strict=False); cond.load_state_dict(ck['cond_ema'], strict=not a.v4)
        print(f'[gen train {a.tag}] init from {a.init} (step {ck["step"]}); unexpected {len(unexp)}', flush=True)
    sizes = [len(values[k]) for k in keys]
    if a.spatial:
        G.widen_conv_in(unet, sum(sizes)); print(f'[gen train {a.tag}] spatial descriptor map: {sum(sizes)} extra input channels {dict(zip(keys, sizes))}', flush=True)
    try:
        import bitsandbytes as bnb
        pin = list(unet.conv_in.parameters()) if a.spatial else []; pid = {id(q) for q in pin}
        groups = [{'params': [q for q in unet.parameters() if id(q) not in pid], 'lr': a.lr}, {'params': cond.parameters(), 'lr': a.lr_cond}] + ([{'params': pin, 'lr': a.lr_in}] if pin else [])
        opt = bnb.optim.AdamW8bit(groups, weight_decay=1e-2)
    except Exception as ex:
        print(f'[gen train {a.tag}] bitsandbytes unavailable ({type(ex).__name__}); torch AdamW', flush=True)
        pin = list(unet.conv_in.parameters()) if a.spatial else []; pid = {id(q) for q in pin}
        groups = [{'params': [q for q in unet.parameters() if id(q) not in pid], 'lr': a.lr}, {'params': cond.parameters(), 'lr': a.lr_cond}] + ([{'params': pin, 'lr': a.lr_in}] if pin else [])
        opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    lam = lambda s: min(1.0, (s + 1) / 500); lrs = torch.optim.lr_scheduler.LambdaLR(opt, [lam] * len(opt.param_groups))
    params = list(unet.parameters()) + list(cond.parameters()); ema = [p.detach().clone() for p in params]
    ac = sch.alphas_cumprod.to(dev)
    g = torch.Generator(device='cpu').manual_seed(1234)
    hx, hk, hi = hb['x'].to(dev), hb['keep'].to(dev), hb['idx'].to(dev)
    ht = torch.tensor([100, 300, 500, 700, 900] * 13, dtype=torch.long)[:len(ho)].to(dev)
    with torch.no_grad():
        hz = movq.encode(hx).latents; hn = torch.randn(hz.shape, generator=g).to(dev)
        hzc = movq.encode(hb['xbar'].to(dev)).latents if a.v4 else hz
    hzs = hb['zs'].to(dev) if a.v4 else None

    def loss_of(z0, zc, keep, idx, zs, t, n, model_cond):
        zt = ac[t].sqrt()[:, None, None, None] * z0 + (1 - ac[t]).sqrt()[:, None, None, None] * n
        inp = [zt, zc * keep, keep] + ([G.desc_map(idx, 1 - keep, sizes)] if a.spatial else [])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = unet(sample=torch.cat(inp, 1), timestep=t, encoder_hidden_states=None,
                        added_cond_kwargs={'image_embeds': model_cond(idx, zs)}).sample[:, :4]
        w = 0.1 + 0.9 * (1 - keep)
        return (((pred.float() - n) ** 2) * w).sum() / (w.sum() * 4)

    def held():
        unet.eval()
        with torch.no_grad():
            r = float(sum(loss_of(hz[j:j + 16], hzc[j:j + 16], hk[j:j + 16], hi[j:j + 16], hzs[j:j + 16] if hzs is not None else None, ht[j:j + 16], hn[j:j + 16], cond)
                          for j in range(0, len(ho), 16)) / math.ceil(len(ho) / 16))
        unet.train(); return r

    print(f'[gen train {a.tag}] held-out loss before fine-tuning {held():.4f}', flush=True)
    t0 = time.time(); run = []
    for step, b in enumerate(dl, 1):
        x, keep, idx = b['x'].to(dev, non_blocking=True), b['keep'].to(dev), b['idx'].to(dev)
        drop = (torch.rand(idx.shape, device=dev) < a.p_drop) | (torch.rand(idx.shape[0], 1, device=dev) < a.p_uncond)
        idx = idx.masked_fill(drop, 0)
        with torch.no_grad():
            z0 = movq.encode(x).latents
            zc = movq.encode(b['xbar'].to(dev, non_blocking=True)).latents if a.v4 else z0
        zs = b['zs'].to(dev) if a.v4 else None
        t = torch.randint(0, sch.config.num_train_timesteps, (x.shape[0],), device=dev); n = torch.randn_like(z0)
        loss = loss_of(z0, zc, keep, idx, zs, t, n, cond); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); lrs.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_mul_(ema, a.ema); torch._foreach_add_(ema, [p.detach() for p in params], alpha=1 - a.ema)
        run.append(float(loss))
        if step % 100 == 0:
            print(f'[gen train {a.tag}] step {step} loss {np.mean(run[-100:]):.4f} {(time.time() - t0) / step:.2f}s/step', flush=True)
        if step % 1000 == 0:
            bk = [p.detach().clone() for p in params]
            with torch.no_grad():
                for p, e in zip(params, ema):
                    p.copy_(e)
            hl = held()
            with torch.no_grad():
                for p, q in zip(params, bk):
                    p.copy_(q)
            del bk; print(f'[gen train {a.tag}] step {step} held-out loss (EMA) {hl:.4f}', flush=True)
        if step % a.save == 0 or step == a.steps:
            names = [n for n, _ in unet.named_parameters()]; nu = len(names)
            torch.save({'unet_ema': {n: e.to(torch.bfloat16).cpu() for n, e in zip(names, ema[:nu])},
                        'cond_ema': {n: e.cpu() for (n, _), e in zip(cond.named_parameters(), ema[nu:])},
                        'keys': keys, 'values': values, 'args': vars(a), 'step': step, 'spatial': sizes if a.spatial else None,
                        'size_cond': bool(a.v4), 'region': 'v4' if a.v4 else 'v1'}, out / f'step{step}.pt')
            print(f'[gen train {a.tag}] saved {out}/step{step}.pt', flush=True)
        if step >= a.steps:
            break
    print(f'[gen train {a.tag}] DONE {step} steps in {(time.time() - t0) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
