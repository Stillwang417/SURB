#!/usr/bin/env python3
"""Shared pieces of the negative-sample generator (10-30, innovation 1 at the construction level; Kandinsky 2.2 decoder-inpaint,
Apache-2.0, kandinsky-community/kandinsky-2-2-decoder-inpaint: unet + movq only, no prior).
Geometry: a lesion-centred square window (side = SCALE x the longer box side, at least MIN_SIDE px, clamped to the frame) resized to
RES. Repaint regions inside it: the dilated box; box U transposed box for an orientation edit (the lesion may turn); the box extended
one box height downwards for a posterior edit (shadowing / enhancement lies below the lesion). Every pair of one frame shares one
region, so the positive and its negatives pass through the same encoder, sampler, decoder and paste-back.
Latent mask convention (diffusers KandinskyV22InpaintPipeline): 1 = keep, 0 = repaint; the repaint area is grown by one latent pixel.
Conditioning: the seven reference-report descriptors with the vocabulary of neg_tables.py v2 (values seen >= 20 times in the training
reports), index 0 = unknown (missing, rare or unmapped); written by gen_data.py into OUT/gen_vocab.json."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps

V = Path(__import__('os').environ['SURB_ROOT']); OUT = V / 'reveal_esd' / 'out' / 'gen'; KAND = V / 'models' / 'kandinsky22_inpaint'
RES, LAT, MIN_SIDE, SCALE, DIL, PAD = 512, 64, 192, 3.0, 1.15, 4


def load_vocab():
    q = json.load(open(OUT / 'gen_vocab.json', encoding='utf-8'))
    return q['keys'], q['values']


def encode_desc(desc, keys, values):
    """descriptor dict -> one index per key (0 = unknown)"""
    return [(values[k].index(desc[k]) + 1) if desc.get(k) in values[k] else 0 for k in keys]


def rgb(p):
    return ImageOps.exif_transpose(Image.open(p)).convert('RGB')


def window(W, H, box, scale=SCALE, min_side=MIN_SIDE, jx=0.0, jy=0.0, by_area=False):
    """(x0, y0, side): a square around the box centre (shifted by jx, jy times the side), clamped inside the frame. The side is scale x
    the longer box side, or (by_area, v4) scale x sqrt(box area): then the lesion's share of the window depends on its size only, not
    on its aspect (with the longer side as the unit, that share is 1 / (scale^2 x aspect))"""
    bw, bh = box[2] - box[0], box[3] - box[1]
    ref = float(np.sqrt(max(bw * bh, 1.0))) if by_area else max(bw, bh)
    side = int(round(min(max(min_side, scale * ref), W, H)))
    cx, cy = (box[0] + box[2]) / 2 + jx * side, (box[1] + box[3]) / 2 + jy * side
    x0 = int(round(min(max(cx - side / 2, 0), W - side))); y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    return x0, y0, side


def to_crop(box, x0, y0, side, res=RES):
    s = res / side
    return ((box[0] - x0) * s, (box[1] - y0) * s, (box[2] - x0) * s, (box[3] - y0) * s)


def edit_kinds(edit):
    """repaint kinds an edit needs: the box always; orientation also the transposed box; posterior also the area below"""
    ks = {'box'}
    for k, _ in edit:
        ks |= {'orient'} if k == 'orientation' else {'post'} if k == 'posterior' else set()
    return ks


def region(bc, kinds, res=RES, dil=DIL, pad=PAD):
    """repaint mask (res x res, True = repaint) for a box in crop coordinates"""
    x0, y0, x1, y1 = bc; cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    rects = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
    if 'orient' in kinds:
        rects.append((cx - h / 2, cy - w / 2, cx + h / 2, cy + w / 2))
    if 'post' in kinds:
        rects.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2 + h))
    m = np.zeros((res, res), bool)
    for a0, b0, a1, b1 in rects:
        ex, ey = (a1 - a0) * (dil - 1) / 2 + pad, (b1 - b0) * (dil - 1) / 2 + pad
        u0, v0 = max(0, int(np.floor(a0 - ex))), max(0, int(np.floor(b0 - ey)))
        u1, v1 = min(res, int(np.ceil(a1 + ex))), min(res, int(np.ceil(b1 + ey)))
        m[v0:v1, u0:u1] = True
    return m


def latent_keep(rep, lat=LAT):
    """repaint mask (res x res) -> keep mask (lat x lat float, 1 = keep): a latent pixel is repainted if any of its pixels is, and the
    repaint area grows by one latent pixel (the pipeline's prepare_mask)"""
    f = rep.shape[0] // lat; r = rep.reshape(lat, f, lat, f).any(axis=(1, 3))
    g = np.pad(r, 1)
    grown = np.zeros_like(r)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            grown |= g[dy:dy + lat, dx:dx + lat]
    return (~grown).astype(np.float32)


def crop_array(im, x0, y0, side, res=RES):
    """PIL frame -> (3, res, res) float32 in [-1, 1]"""
    c = im.crop((x0, y0, x0 + side, y0 + side)).resize((res, res), Image.BICUBIC)
    return np.asarray(c, np.float32).transpose(2, 0, 1) / 127.5 - 1.0


def to_pil(a):
    """(3, h, w) in [-1, 1] -> PIL; the three channels are averaged (B-mode is grey)"""
    g = np.clip((np.asarray(a, np.float32).mean(0) + 1.0) * 127.5, 0, 255).round().astype(np.uint8)
    return Image.fromarray(g).convert('RGB')


def paste(frame, crop, rep, x0, y0, side, feather=2):
    """the generated crop (PIL, res x res) back into a copy of the native frame: only the repaint region (resized to the native window,
    feathered by a few pixels) replaces native pixels; everything else stays the original frame"""
    out = frame.copy(); c = crop.resize((side, side), Image.BICUBIC)
    a = Image.fromarray((rep * 255).astype(np.uint8)).resize((side, side), Image.NEAREST)
    if feather:
        a = a.filter(ImageFilter.GaussianBlur(feather))
    out.paste(c, (x0, y0), a)
    return out


def region_px(rep, x0, y0, side, W, H):
    """the repaint region at native resolution as a boolean frame mask"""
    a = np.asarray(Image.fromarray((rep * 255).astype(np.uint8)).resize((side, side), Image.NEAREST)) > 127
    m = np.zeros((H, W), bool); m[y0:y0 + side, x0:x0 + side] = a
    return m


def psnr(a, b, m):
    """PSNR (dB, 8-bit grey) of two PIL frames inside mask m"""
    x = np.asarray(a.convert('L'), np.float32)[m]; y = np.asarray(b.convert('L'), np.float32)[m]
    mse = float(np.mean((x - y) ** 2)) if x.size else 0.0
    return 99.0 if mse <= 1e-8 else 10 * np.log10(255.0 ** 2 / mse)


def widen_conv_in(unet, extra):
    """v3 (10-30): extra input channels for the spatial descriptor map; the pretrained weights keep the first channels, the new ones start
    at zero, so the widened network computes exactly what it computed before until training moves them"""
    import torch
    old = unet.conv_in
    new = torch.nn.Conv2d(old.in_channels + extra, old.out_channels, old.kernel_size, old.stride, old.padding).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.weight.zero_(); new.weight[:, :old.in_channels] = old.weight; new.bias.copy_(old.bias)
    unet.conv_in = new
    return unet


def desc_map(idx, rep, sizes):
    """spatial descriptor map: per descriptor a one-hot over its values (unknown = all zero), painted inside the repaint area only.
    idx (B, K) long, rep (B, 1, h, w) repaint mask (1 = repaint), sizes = number of values per descriptor -> (B, sum(sizes), h, w)"""
    import torch
    ch = []
    for j, n in enumerate(sizes):
        oh = torch.nn.functional.one_hot(idx[:, j].clamp(0, n), n + 1)[:, 1:].to(rep.dtype)
        ch.append(oh[:, :, None, None] * rep)
    return torch.cat(ch, 1)


def region_v4(bc, res=RES, c=2.0, dil=DIL, pad=PAD, post=True):
    """v4 repaint region (10-31; proposition 35 (i) of the 10-31 theory report, amended: the region and its keep mask are generator
    inputs, so their shape may depend on the lesion size and centre only, never on its aspect or outline). A square of side
    c x sqrt(box area) centred on the box and, with post, the columns of that square from its top to the bottom of the window (the
    posterior footprint); united with the dilated box and its transpose, which changes the shape only for lesions more elongated than
    about (c / dil)^2 : 1"""
    x0, y0, x1, y1 = bc; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = c * float(np.sqrt(max((x1 - x0) * (y1 - y0), 1.0))) / 2 + pad
    u0, v0 = max(0, int(np.floor(cx - s))), max(0, int(np.floor(cy - s))); u1, v1 = min(res, int(np.ceil(cx + s))), min(res, int(np.ceil(cy + s)))
    m = np.zeros((res, res), bool); m[v0:(res if post else v1), u0:u1] = True
    return m | region(bc, {'box', 'orient'}, res, dil, pad)


def fill_region(x, rep):
    """clean context (v4): the window (3, res, res) with the repaint region set to the per-channel mean outside it, so the encoder never
    sees the factual lesion; the masked-latent input becomes keep x Enc(fill_region(x, rep))"""
    y = x.copy(); out = ~rep
    for ch in range(y.shape[0]):
        y[ch][rep] = y[ch][out].mean() if out.any() else 0.0
    return y


def scale_cond(bc, res=RES):
    """size condition (v4): log(window side / sqrt(box area)), a size-only scalar (about log 3, larger for lesions under the minimum
    window side); with the area-scaled window it fixes the lesion's share of the window, so the size lock is part of the law"""
    return float(np.log(res / np.sqrt(max((bc[2] - bc[0]) * (bc[3] - bc[1]), 1.0))))
