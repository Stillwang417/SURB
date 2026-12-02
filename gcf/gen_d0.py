#!/usr/bin/env python3
"""gen_d0.py (GPU, light; 10-31): D0 of the 10-31 theory report. Does the gate's evidence model read the lesion, or its context?
On the hospital training frames that have a held-out glasses fold, the deployment measurer (gen_gates.Measurer) gives the lesion box.
The cross-fitted glasses (the fold that held the frame out) then read the frame three times with that same box:
  orig   the original frame;
  shift  the lesion footprint replaced by tissue from the same depth, shifted sideways by one footprint width (flat fill wherever the
         shifted pixels leave the frame, fall on background or fall inside the footprint);
  flat   the lesion footprint replaced by the median grey of a ring around it.
Footprint: the box dilated x1.3 (margin band), union the transposed box, union the columns of the dilated box from the box top to the
bottom of the frame (posterior features).
Per head: AUC of the rare-value probability against the reference report, and the share of reference-rare and reference-common frames
read as rare at the real-frame operating point (gen_gates.operating_points), for orig, shift and flat. If the reader still separates
the classes once the footprint is gone, the effectiveness gate partly scores context (Monteiro et al. 2023, section 3.3).
Filled frames are written under OUT/diag_d0/ (they stay on the training server). Aggregates only on stdout.
Usage: gen_d0.py [--max 0]"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import gen_common as G
import gen_gates as GG
import esd_train as T0
import esd_lib as X
import eyes_extern as EX
from sklearn.metrics import roc_auc_score

dev = torch.device('cuda')


def footprint_px(box, W, H):
    x0, y0, x1, y1 = box; cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    m = np.zeros((H, W), bool)
    for a0, b0, a1, b1 in ((cx - 0.65 * w, cy - 0.65 * h, cx + 0.65 * w, cy + 0.65 * h), (cx - 0.5 * h, cy - 0.5 * w, cx + 0.5 * h, cy + 0.5 * w)):
        m[max(0, int(b0)):min(H, int(np.ceil(b1))), max(0, int(a0)):min(W, int(np.ceil(a1)))] = True
    m[max(0, int(y0)):H, max(0, int(cx - 0.65 * w)):min(W, int(np.ceil(cx + 0.65 * w)))] = True
    return m


def ring_median(arr, fp, box):
    H, W = fp.shape; x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; g = arr.mean(2)
    u0, v0, u1, v1 = max(0, int(x0 - 1.2 * w)), max(0, int(y0 - 1.2 * h)), min(W, int(x1 + 1.2 * w)), min(H, int(y1 + 1.2 * h))
    ring = ~fp[v0:v1, u0:u1] & (g[v0:v1, u0:u1] > 3)
    return float(np.median(g[v0:v1, u0:u1][ring])) if ring.any() else float(np.median(g[g > 3]))


def fill_flat(arr, fp, box):
    out = arr.copy(); out[fp] = np.uint8(round(ring_median(arr, fp, box))); return out


def fill_shift(arr, fp, box):
    H, W = fp.shape; g = arr.mean(2); ys, xs = np.where(fp); cols = np.where(fp.any(0))[0]; wf = int(cols.max() - cols.min() + 1) + 8
    best = None
    for s in (wf, -wf):
        xt = xs + s; ok = (xt >= 0) & (xt < W); ok[ok] &= (~fp[ys[ok], xt[ok]]) & (g[ys[ok], xt[ok]] > 3)
        if best is None or ok.mean() > best[1]:
            best = (s, ok.mean(), xt, ok)
    _, share, xt, ok = best; out = arr.copy()
    out[ys[ok], xs[ok]] = arr[ys[ok], xt[ok]]; out[ys[~ok], xs[~ok]] = np.uint8(round(ring_median(arr, fp, box)))
    return out, float(share)


def label(report, k):
    v = X.parse(report).get(k)
    if v in (None, '', []) or (k == 'echo' and str(v) not in ('低回声', '无回声')):
        return None
    return int(str(v) == GG.RARE[k] or (k == 'posterior' and str(v) == '增强'))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max', type=int, default=0); a = ap.parse_args()
    tr = [r for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')]
    byp = {r['image_path']: r for r in tr}
    fold = {}
    for k in range(5):
        for l in open(GG.E_DIR / f'glasses_g_cfb{k}' / 'trainfold_probs.jsonl', encoding='utf-8'):
            fold[str(json.loads(l)['sid'])] = k
    rows = [json.loads(l) for l in open(G.OUT / 'gen_rows_train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r['src'] == 'hosp' and not r['colour'] and r['image_path'] in byp and str(byp[r['image_path']]['sample_id']) in fold]
    if a.max:
        rows = rows[:a.max]
    op = GG.operating_points(tr, byp)
    print(f'[gen d0] frames {len(rows)}; operating points ' + json.dumps({k: round(v, 4) for k, v in op.items()}), flush=True)
    od = G.OUT / 'diag_d0'; od.mkdir(parents=True, exist_ok=True)
    meas = GG.Measurer(); jobs = defaultdict(list); shares = []; nobox = 0
    for i, r in enumerate(rows):
        im = G.rgb(r['img']); W, H = im.size; b = meas.box(im)
        if b is None:
            nobox += 1; continue
        arr = np.asarray(im).copy(); fp = footprint_px(b, W, H)
        sh, share = fill_shift(arr, fp, b); shares.append(share)
        ps, pf = od / f'{i:05d}_shift.png', od / f'{i:05d}_flat.png'
        Image.fromarray(sh).save(ps); Image.fromarray(fill_flat(arr, fp, b)).save(pf)
        k = fold[str(byp[r['image_path']]['sample_id'])]
        for cond, p in (('orig', r['img']), ('shift', str(ps)), ('flat', str(pf))):
            jobs[k].append((r['image_path'], cond, p, b))
        if i % 200 == 0:
            print(f'[gen d0] prepared {i}/{len(rows)}', flush=True)
    print(f'[gen d0] frames without a measured box (skipped) {nobox}; shift fill: median share of footprint pixels taken from shifted tissue '
          f'{np.median(shares):.1%} (rest flat)', flush=True)
    PR = {}
    for k, js in sorted(jobs.items()):
        out = EX.run(str(GG.E_DIR / f'glasses_g_cfb{k}'), [{'img': p, 'box': b} for _, _, p, b in js], dev)
        for (ip, cond, _, _), pr in zip(js, out):
            PR[(ip, cond)] = {h: np.asarray(v, float) for h, v in pr.items()}
        print(f'[gen d0] glasses g_cfb{k}: {len(js)} images', flush=True)
    summary = {}
    for k in GG.EDITABLE:
        ys, ps = [], defaultdict(list)
        for ip in sorted({ip for ip, _ in PR}):
            y = label(byp[ip]['reference_report'], k)
            if y is None or any((ip, c) not in PR or k not in PR[(ip, c)] for c in ('orig', 'shift', 'flat')):
                continue
            ys.append(y)
            for c in ('orig', 'shift', 'flat'):
                ps[c].append(GG.p_rare(PR[(ip, c)], k))
        ys = np.array(ys)
        if len(ys) < 50 or ys.sum() < 5:
            print(f'[gen d0] {k}: too few labelled frames ({len(ys)}, rare {int(ys.sum())})', flush=True); continue
        res = {'n': int(len(ys)), 'prev': float(ys.mean())}
        for c in ('orig', 'shift', 'flat'):
            p = np.array(ps[c]); res[c] = {'auc': float(roc_auc_score(ys, p)), 'sens_op': float((p[ys == 1] >= op[k]).mean()),
                                           'fpr_op': float((p[ys == 0] >= op[k]).mean()), 'median_rare': float(np.median(p[ys == 1])),
                                           'median_common': float(np.median(p[ys == 0]))}
        summary[k] = res
        print(f'[gen d0] {k}: n {res["n"]}, prevalence {res["prev"]:.3f}; AUC orig {res["orig"]["auc"]:.3f} / shift {res["shift"]["auc"]:.3f} / '
              f'flat {res["flat"]["auc"]:.3f}; read as rare at op among ref-rare {res["orig"]["sens_op"]:.0%} / {res["shift"]["sens_op"]:.0%} / '
              f'{res["flat"]["sens_op"]:.0%}, among ref-common {res["orig"]["fpr_op"]:.0%} / {res["shift"]["fpr_op"]:.0%} / {res["flat"]["fpr_op"]:.0%}', flush=True)
    with open(G.OUT / 'diag_d0.json', 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print('[gen d0] reading: AUC well above 0.5 after the footprint is replaced means the reader scores context outside the lesion '
          'footprint; AUC near 0.5 means the reader reads the lesion and its footprint.', flush=True)
    print('[gen d0] DONE', flush=True)


if __name__ == '__main__':
    main()
