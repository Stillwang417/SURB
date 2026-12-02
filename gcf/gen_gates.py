#!/usr/bin/env python3
"""gen_gates.py (GPU, light; 10-30): the acceptance gates of the design note (section 3, A1-A3, and the cross-modal lock of
definition 17) on the candidates of gen_sample.py.
Measurer: the deployment mask branch (scripts_etsp/roi_crops.py: expR18 U-Net with instance norm, 5-fold ensemble, seed 17, 192 px),
re-run on the original frame and on every generated frame, so the lesion box of an edited lesion is measured the way deployment
measures it. Size: esd_lc.Geo fitted on the training rows (per-resolution pixel spacing); license T = 1 iff z(measure, record) <= tau90.
Evidence: the cross-fitted lexicon glasses g_cfb<k>, the fold model k that held the frame out (the fold of evid_gcfb.jsonl), run on the
original x, on x+ and on every x-, each with its own measured box.
Gates per candidate negative x-_e of a frame (record c, reference descriptors d, edit e: S* -> d'):
  A1 (composition, the positive): PSNR(x+, x) in the region >= tau_c, the 10th percentile over the frames of the same start fraction
     (the 90% quantile of the null-edit distance); the argmax reading of every editable descriptor on x+ equals that on x; T(x+, c) = 1.
  A2 (effectiveness): P(head k = d'_k | x-) >= --eff for every k in S*; the argmax reading of every other editable descriptor on x-
     equals that on x+; lock: T(x-, c) = 1 and |log area(x-) - log area(x+)| <= log 1.15 (pixel side, same frame resolution).
  A3 (reversibility): PSNR(x^_e, x+) in the region >= tau_c.
A pair (x+, x-_e) is accepted iff A1, A2 and A3 all pass. Writes OUT/samples_<tag>/gates.jsonl (per candidate), pairs.jsonl (accepted
pairs per frame and fraction) and evid_gen.jsonl (evidence lines of x+ and the accepted x-, the evid_gcfb format, keyed by path);
aggregates only on stdout: pass rates per gate, by direction, by edited descriptor and by record-area tertile.
10-31: --flip F lets A1 and the keep part of A2 tolerate up to F changed readings (definition 32 states keep as a TV level,
not exact agreement); --no_a3 skips reversibility for samplers that do not produce the reversal (gen_smc.py).
10-31: --lock T sets the size-lock tolerance (|log area(x-) - log area(x+)| <= log T, default 1.15); --name SUFFIX writes
gates<SUFFIX>.jsonl, pairs<SUFFIX>.jsonl and evid_gen<SUFFIX>.jsonl (a re-gate from the probs cache needs no GPU); gates rows also carry
dla (log area ratio x- over x+), lic_neg and the licence z of x+ and x- (z_pos, z_neg) for gen_size.py (proposition 37(iii)).
10-31: --keep_flip F sets the tolerance of the keep part of A2 alone (A1 keeps --flip); rows record n_flip for gen_select.py.
Usage: gen_gates.py --tag v1p [--eff 0.6] [--flip 1] [--keep_flip F] [--no_a3] [--lock 1.15] [--name SUFFIX]"""
import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
for _p in ((__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'), (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/reports')):
    if _p not in sys.path:
        sys.path.append(_p)
import gen_common as G
import esd_train as T0
import eyes_extern as EX
import eyes_train as ET
from eyes_evid2 import desc as evid_desc
from esd_lc import Geo, meta_ab
from esd_ef import split_prompt

dev = torch.device('cuda')
E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))
EDITABLE = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'echo')


def swap_bn_to_in(module):
    """as expR18_ablate.swap_bn_to_in (mm_uncbirads reports, 08-17; the module is not on the training server): every BatchNorm2d becomes
    InstanceNorm2d(affine=True, track_running_stats=False), same parameter count"""
    for name, child in module.named_children():
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name, torch.nn.InstanceNorm2d(child.num_features, affine=True, track_running_stats=False))
        else:
            swap_bn_to_in(child)
    return module


MASK_DIRS = (Path((__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/reports/expR18_unet_fulltrain')), Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/gen/expR18_unet_fulltrain')))


class Measurer:
    """the deployment mask branch of scripts_etsp/roi_crops.py, as a function of a PIL frame -> box (x0, y0, x1, y1) or None.
    Checkpoints: the roi_crops.py default directory, else the copy brought from the earlier server (reports_backup_20260817)"""
    def __init__(self, seed=17, min_area=20):
        from mm_uncbirads.models.mask_decoders import build_mask_decoder_probe
        ckpt_dir = next(d for d in MASK_DIRS if (d / f'ckpt_seed{seed}_fold0.pt').exists())
        print(f'[gen gates] mask branch checkpoints: {ckpt_dir}', flush=True)
        self.models, self.min_area = [], min_area
        for f in range(5):
            p = Path(ckpt_dir) / f'ckpt_seed{seed}_fold{f}.pt'
            obj = torch.load(p, map_location='cpu', weights_only=False); m = swap_bn_to_in(build_mask_decoder_probe('unet', base=24))
            m.load_state_dict(obj['state_dict']); self.models.append(m.to(dev).eval())

    @torch.no_grad()
    def box(self, img):
        """as roi_crops.py: 192 px input, flip test-time augmentation, mean of the five folds, >= 0.5, empty below min_area pixels,
        largest component, box scaled back to the native frame"""
        W, H = img.size; F = torch.nn.functional; prob = 0
        x = torch.from_numpy(np.asarray(img.resize((192, 192))).astype('float32') / 255.0).permute(2, 0, 1)[None].to(dev)
        for m in self.models:
            lo, lo2 = m(x), m(torch.flip(x, [3]))
            if lo.shape[-2:] != (192, 192):
                lo = F.interpolate(lo, size=(192, 192), mode='bilinear', align_corners=False)
            if lo2.shape[-2:] != (192, 192):
                lo2 = F.interpolate(lo2, size=(192, 192), mode='bilinear', align_corners=False)
            prob = prob + (torch.sigmoid(lo) + torch.flip(torch.sigmoid(lo2), [3])) / 2
        mk = (prob / len(self.models))[0, 0].cpu().numpy() >= 0.5
        if int(mk.sum()) < self.min_area:
            return None
        from scipy import ndimage
        lab, n = ndimage.label(mk)
        if n > 1:
            mk = lab == (int(np.argmax(ndimage.sum(mk, lab, range(1, n + 1)))) + 1)
        ys, xs = np.where(mk); sx, sy = W / 192.0, H / 192.0
        return (float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy))


def heads_argmax(pr):
    return {k: int(np.argmax(pr[k])) for k in EDITABLE if k in pr}


RARE = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减', 'echo': '无回声'}
EVKEY = {'margin': 'margin_unclear', 'shape': 'shape_irregular', 'orientation': 'orient_vertical', 'calcification': 'calcification',
         'posterior': 'posterior_any', 'echo': 'echo_anechoic'}


def p_rare(pr, k):
    """probability of the rare (suspicious, or anechoic for echo) value under head k; posterior: any posterior feature"""
    cls = ET.HEADS[k]
    return float(1.0 - pr[k][cls.index('无明显变化')]) if k == 'posterior' else float(pr[k][cls.index(RARE[k])])


def operating_points(tr, byp):
    """per head, the threshold on the rare-value probability that maximises Youden's J on the training frames (cross-fitted evidence of
    evid_gcfb.jsonl against the reference report): the operating point at which the evidence model is validated on real lesions"""
    ev = {q['img']: q['p'] for q in (json.loads(l) for l in open(E_DIR / 'evid_gcfb.jsonl', encoding='utf-8')) if q.get('split') == 'train'}
    import esd_lib as X
    out = {}
    for k in EDITABLE:
        yy, pp = [], []
        for r in tr:
            q = ev.get(r['image_path']); v = X.parse(r['reference_report']).get(k)
            if q is None or EVKEY[k] not in q or v in (None, '', []) or (k == 'echo' and str(v) not in ('低回声', '无回声')):
                continue
            yy.append(int(str(v) == RARE[k] or (k == 'posterior' and str(v) == '增强'))); pp.append(float(q[EVKEY[k]]))
        yy, pp = np.array(yy), np.array(pp)
        out[k] = float(max(np.unique(pp), key=lambda t: (pp[yy == 1] >= t).mean() - (pp[yy == 0] >= t).mean()))
    return out


def heads_decision(pr, op):
    """the evidence model's decision per editable head at its validated operating point: rare value present or not"""
    return {k: int(p_rare(pr, k) >= op[k]) for k in EDITABLE if k in pr and k in op}


def target_class(k, v):
    cls = ET.HEADS[k]
    return cls.index(v) if v in cls else (cls.index('其他') if '其他' in cls else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--eff', type=float, default=0.6)
    ap.add_argument('--rule', default='op', choices=['op', 'p'], help='op: decisions at the real-frame operating points (10-30 pilot); p: P(target) >= --eff, argmax readings')
    ap.add_argument('--flip', type=int, default=0, help='changed readings tolerated in A1 and in the keep part of A2'); ap.add_argument('--no_a3', action='store_true')
    ap.add_argument('--lock', type=float, default=1.15, help='size lock: |log area(x-) - log area(x+)| <= log LOCK')
    ap.add_argument('--name', default='', help='suffix of the gates, pairs and evid_gen output files')
    ap.add_argument('--keep_flip', type=int, default=None, help='changed non-edited readings tolerated in keep (default: --flip)')
    a = ap.parse_args()
    od = G.OUT / f'samples_{a.tag}'
    M = [json.loads(l) for p in sorted(od.glob('manifest*.jsonl')) for l in open(p, encoding='utf-8') if l.strip()]
    tr = [r for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')]
    byp = {r['image_path']: r for r in tr}; geo = Geo(tr)
    op = operating_points(tr, byp)
    print(f'[gen gates {a.tag}] rule {a.rule}; operating points (Youden, training frames): ' + json.dumps({k: round(v, 4) for k, v in op.items()}), flush=True)
    fold = {}
    for k in range(5):
        for l in open(E_DIR / f'glasses_g_cfb{k}' / 'trainfold_probs.jsonl', encoding='utf-8'):
            fold[str(json.loads(l)['sid'])] = k
    nf = len(M); M = [q for q in M if q['image_path'] in byp and str(byp[q['image_path']]['sample_id']) in fold]
    print(f'[gen gates {a.tag}] manifest lines without a held-out glasses fold (dropped): {nf - len(M)}', flush=True)
    imgs = {}
    for q in M:
        imgs[q['img']] = q['img']; imgs[str(od / q['pos'])] = str(od / q['pos'])
        for n in q['negs']:
            imgs[str(od / n['img'])] = str(od / n['img'])
    cp, cache = od / 'probs.jsonl', {}     # measured box and evidence per image, so that re-gating under another rule needs no GPU
    if cp.exists():
        for l in open(cp, encoding='utf-8'):
            if l.strip():
                q = json.loads(l); cache[q['img']] = q
    todo = [p for p in imgs if p not in cache]
    boxes = {p: (tuple(cache[p]['box']) if cache[p]['box'] else None) for p in imgs if p in cache}
    if todo:
        meas = Measurer()
        for p in todo:
            boxes[p] = meas.box(G.rgb(p))
    print(f'[gen gates {a.tag}] manifest lines {len(M)}, images {len(imgs)} ({len(todo)} measured now, {len(imgs) - len(todo)} from probs.jsonl), '
          f'empty masks {sum(b is None for b in boxes.values())}', flush=True)
    def iou(p, q):
        ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1])); u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy
        return ix * iy / u if u > 0 else 0.0
    ious = [iou(boxes[q['img']], q['box']) for q in {q['img']: q for q in M}.values() if boxes[q['img']]]
    print(f'[gen gates {a.tag}] measurer re-run on the original frames vs roi_index boxes: IoU median {np.median(ious):.3f}, '
          f'share >= 0.9 {np.mean(np.array(ious) >= 0.9):.1%} (n {len(ious)})', flush=True)
    PR = {p: {h: np.asarray(v, float) for h, v in cache[p]['pr'].items()} for p in imgs if p in cache}
    byfold, need = defaultdict(list), set(todo)
    for q in M:
        k = fold.get(str(byp[q['image_path']]['sample_id']))
        for p in [q['img'], str(od / q['pos'])] + [str(od / n['img']) for n in q['negs']]:
            if p in need:
                byfold[k].append(p)
    for k, ps in byfold.items():
        ps = sorted(set(ps)); rows = [{'img': p, 'box': boxes[p] or ()} for p in ps]
        out = EX.run(str(E_DIR / f'glasses_g_cfb{k}'), rows, dev)
        for p, pr in zip(ps, out):
            PR[p] = {h: np.asarray(v, float) for h, v in pr.items()}
        print(f'[gen gates {a.tag}] glasses g_cfb{k}: {len(ps)} images', flush=True)
    with open(cp, 'a', encoding='utf-8') as fh:
        for p in todo:
            fh.write(json.dumps({'img': p, 'box': list(boxes[p]) if boxes[p] else None, 'pr': {h: v.tolist() for h, v in PR[p].items()}}, ensure_ascii=False) + '\n')
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1]) if b else float('nan')

    def lic(p, r):
        b = boxes[p]
        if not b:
            return False
        W, H = Image.open(p).size; meta = split_prompt(r['input_prompt'])[1]
        if not meta_ab(meta):
            return True              # no recorded size: nothing to lock against (counted separately)
        return geo.z(geo._meas((b[2] - b[0], b[3] - b[1], (W, H))), meta) <= geo.tau

    def zdev(p, r):
        """the licence z of the measured box of p against the recorded size; None without a box or a recorded size"""
        b = boxes[p]; meta = split_prompt(r['input_prompt'])[1]
        if not b or not meta_ab(meta):
            return None
        W, H = Image.open(p).size
        return round(float(geo.z(geo._meas((b[2] - b[0], b[3] - b[1], (W, H))), meta)), 4)

    tau = {f: float(np.percentile([q['psnr_pos'] for q in M if q['frac'] == f], 10)) for f in sorted({q['frac'] for q in M})}
    G_out = open(od / f'gates{a.name}.jsonl', 'w', encoding='utf-8'); P_out = open(od / f'pairs{a.name}.jsonl', 'w', encoding='utf-8'); ev = {}
    cnt = defaultdict(Counter); norec = 0
    la = {q['image_path']: math.log(np.prod(meta_ab(split_prompt(byp[q['image_path']]['input_prompt'])[1]))) for q in M
          if meta_ab(split_prompt(byp[q['image_path']]['input_prompt'])[1])}
    terc = np.quantile(list(la.values()), [1 / 3, 2 / 3]) if la else [0, 0]
    for q in M:
        r = byp[q['image_path']]; x, xp = q['img'], str(od / q['pos']); f = q['frac']
        norec += not meta_ab(split_prompt(r['input_prompt'])[1])
        dec = (lambda pr: heads_decision(pr, op)) if a.rule == 'op' else heads_argmax
        a0, ap_ = dec(PR[x]), dec(PR[xp])
        a1 = (q['psnr_pos'] >= tau[f]) and sum(a0[k] != ap_[k] for k in a0 if k in ap_) <= a.flip and lic(xp, r)
        acc = []; zp = zdev(xp, r)
        for n in q['negs']:
            xn = str(od / n['img']); S = [k for k, _ in n['e']]; an = dec(PR[xn])
            if a.rule == 'op':     # the target value read at the operating point: rare targets above it, common targets below it
                eff = all(k in op and ((p_rare(PR[xn], k) >= op[k]) if v == RARE[k] else (p_rare(PR[xn], k) < op[k])) for k, v in n['e'])
            else:
                eff = all((tc := target_class(k, v)) is not None and PR[xn][k][tc] >= a.eff for k, v in n['e'])
            nfl = sum(an[k] != ap_[k] for k in EDITABLE if k not in S and k in an and k in ap_)
            keep = nfl <= (a.flip if a.keep_flip is None else a.keep_flip)
            dla = math.log(max(area(boxes[xn]), 1e-6)) - math.log(max(area(boxes[xp]), 1e-6)) if boxes[xn] and boxes[xp] else None
            ln = lic(xn, r); lock = bool(ln) and dla is not None and abs(dla) <= math.log(a.lock)
            a3 = True if a.no_a3 or n.get('psnr_rev') is None else n['psnr_rev'] >= tau[f]; ok = a1 and eff and keep and lock and a3
            t = 'na' if q['image_path'] not in la else ('small' if la[q['image_path']] < terc[0] else 'mid' if la[q['image_path']] < terc[1] else 'large')
            g = {'A1': bool(a1), 'A2_eff': bool(eff), 'A2_keep': bool(keep), 'A2_lock': bool(lock), 'A3': bool(a3), 'accept': bool(ok)}   # numpy bools from Geo.z
            G_out.write(json.dumps({'image_path': q['image_path'], 'frac': f, 'dir': q['dir'], 'neg': n['img'], 'e': n['e'], **g,
                                    'psnr_pos': q['psnr_pos'], 'psnr_rev': n['psnr_rev'], 'box_pos': boxes[xp], 'box_neg': boxes[xn],
                                    'dla': None if dla is None else round(dla, 4), 'lic_neg': bool(ln), 'z_pos': zp, 'z_neg': zdev(xn, r), 'n_flip': int(nfl),
                                    'p_target': {k: (float(PR[xn][k][tc]) if (tc := target_class(k, v)) is not None else None) for k, v in n['e']}},
                                   ensure_ascii=False) + '\n')
            for key in (('all',), ('dir', q['dir']), ('frac', f), ('first', '+'.join(k for k, _ in n['e'])), ('size', t)):
                for gk, gv in g.items():
                    cnt[key][gk] += gv
                cnt[key]['n'] += 1
            if ok:
                acc.append(n)
        cnt[('frames', f)]['n'] += 1; cnt[('frames', f)]['any'] += bool(acc); cnt[('frames', f, q['dir'])]['n'] += 1; cnt[('frames', f, q['dir'])]['any'] += bool(acc)
        if acc:
            P_out.write(json.dumps({'image_path': q['image_path'], 'frac': f, 'pos': xp, 'negs': [str(od / n['img']) for n in acc],
                                    'edits': [n['e'] for n in acc]}, ensure_ascii=False) + '\n')
            for p in [xp] + [str(od / n['img']) for n in acc]:
                ev[p] = {'img': p, 'split': 'gen', 'p': evid_desc({h: v.tolist() for h, v in PR[p].items()}), 'bi': PR[p]['birads'].tolist()}
    G_out.close(); P_out.close()
    with open(od / f'evid_gen{a.name}.jsonl', 'w', encoding='utf-8') as fh:
        for v in ev.values():
            fh.write(json.dumps(v, ensure_ascii=False) + '\n')
    print(f'[gen gates {a.tag}] tau_c (10th pct of PSNR(x+, x) per start fraction): ' + ', '.join(f'{f} {t:.1f} dB' for f, t in tau.items()) +
          f'; frames without a recorded size {norec}; rule {a.rule}; lock log {a.lock}; outputs gates{a.name}.jsonl', flush=True)
    for key in sorted(cnt, key=str):
        c = cnt[key]
        if key[0] == 'frames':
            print(f'[gen gates {a.tag}] {key}: frames {c["n"]}, with >= 1 accepted negative {c["any"]} ({c["any"] / max(c["n"], 1):.1%})', flush=True)
        else:
            print(f'[gen gates {a.tag}] {key}: candidates {c["n"]}; ' + ', '.join(f'{g} {c[g] / max(c["n"], 1):.1%}' for g in ('A1', 'A2_eff', 'A2_keep', 'A2_lock', 'A3', 'accept')), flush=True)


if __name__ == '__main__':
    main()
