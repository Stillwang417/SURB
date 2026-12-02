#!/usr/bin/env python3
"""gen_data.py (CPU, 10-30): the generator's training rows and conditioning vocabulary.
- hospital training frames (train.jsonl of the frozen manifest, the frames neg_tables.py reads) with an ROI box; a frame whose lesion
  window shows a colour overlay (Doppler flow or colour marks: > 1% of the window's pixels with max - min channel > 40) is kept out
  of the generator's training, since vascularity is not editable and colour blobs are not B-mode texture;
- BUSI lesions with the UNED majority-vote descriptors (eyes_train.busi_rows), mapped onto the hospital vocabulary (unmapped -> unknown);
- BUS-BRA lesions (eyes_train.busbra_rows): no descriptors, all unknown.
Validation and test frames and every BrEaST image are never read. Vocabulary: per descriptor the values seen >= 20 times in the training
reports (as neg_tables.py v2); anything else is unknown. Writes OUT/gen_rows_train.jsonl and OUT/gen_vocab.json; aggregates only."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
import eyes as E
import eyes_train as ET
from esd_s2 import img_path
import gen_common as G

UNED2H = {'margin': {0: ('清', '清晰'), 1: ('不清', '不清晰')}, 'shape': {0: ('规则',), 1: ('不规则',)},
          'orientation': {0: ('水平', '平行'), 1: ('垂直', '不平行')}, 'calcification': {0: ('无',), 1: ('有',)},
          'posterior': {0: ('无明显变化', '无变化', '无'), 1: ('衰减',), 2: ('增强',)}, 'echo': {0: ('低回声',), 1: ('无回声',)}}


def colour_frac(im, x0, y0, side):
    a = np.asarray(im.crop((x0, y0, x0 + side, y0 + side)), np.int16)
    return float(np.mean((a.max(2) - a.min(2)) > 40))


def main():
    G.OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip())
            if r.get('image_path') and Path(img_path(r['image_path'])).exists()]
    keys = list(X.D7); P = [X.parse(r['reference_report']) for r in rows]
    raw = lambda p, k: None if p.get(k) in (None, '', []) else str(p[k])
    cnt = {k: Counter(v for p in P for v in [raw(p, k)] if v is not None) for k in keys}
    vals = {k: sorted(v for v, c in cnt[k].items() if c >= 20) for k in keys}
    json.dump({'keys': keys, 'values': vals}, open(G.OUT / 'gen_vocab.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[gen_data] vocabulary: ' + '; '.join(f'{k}: ' + ', '.join(f'{v} {cnt[k][v]}' for v in vals[k]) for k in keys), flush=True)
    box = E.load_boxes(img_path); out, n = [], Counter(); cf = []
    for r, p in zip(rows, P):
        ip = str(img_path(r['image_path'])); b = box.get(r['image_path']) or box.get(ip)
        if not b:
            n['hosp_nobox'] += 1; continue
        im = G.rgb(ip); W, H = im.size; x0, y0, s = G.window(W, H, b); f = colour_frac(im, x0, y0, s); cf.append(f)
        out.append({'src': 'hosp', 'img': ip, 'image_path': r['image_path'], 'box': [float(v) for v in b], 'W': W, 'H': H,
                    'pid': str(r['patient_id']), 'colour': f > 0.01, 'desc': {k: (raw(p, k) if raw(p, k) in vals[k] else None) for k in keys}})
        n['hosp'] += 1; n['hosp_colour'] += f > 0.01
    mp = {}
    for k, m in UNED2H.items():
        mp[k] = {c: next((v for v in cand if v in vals.get(k, [])), None) for c, cand in m.items()}
    print('[gen_data] UNED -> hospital: ' + '; '.join(f'{k}: ' + ', '.join(f'{c}->{v}' for c, v in m.items()) for k, m in mp.items()), flush=True)
    for r in ET.busi_rows():
        im = G.rgb(r['img']); W, H = im.size
        d = {k: (mp[k].get(int(r['y'][k])) if k in mp and int(r['y'].get(k, -1)) >= 0 else None) for k in keys}
        out.append({'src': 'busi', 'img': r['img'], 'box': list(r['box']), 'W': W, 'H': H, 'pid': r['patient_id'], 'colour': False, 'desc': d})
        n['busi'] += 1
    for r in ET.busbra_rows():
        im = G.rgb(r['img']); W, H = im.size
        out.append({'src': 'busbra', 'img': r['img'], 'box': list(r['box']), 'W': W, 'H': H, 'pid': r['patient_id'], 'colour': False, 'desc': {k: None for k in keys}})
        n['busbra'] += 1
    ext = Counter(Path(q['img']).relative_to((__import__('os').environ['SURB_ROOT'] + '/external')).parts[0] for q in out
                  if str(q['img']).startswith((__import__('os').environ['SURB_ROOT'] + '/external/')))
    print(f'[gen_data] external top-level dirs read: {dict(ext)} (BrEaST must not appear)', flush=True)
    with open(G.OUT / 'gen_rows_train.jsonl', 'w', encoding='utf-8') as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    cf = np.array(cf)
    print(f'[gen_data] rows: ' + ', '.join(f'{k} {v}' for k, v in sorted(n.items())) +
          f'; colour fraction in hospital windows: median {np.median(cf):.4f}, p90 {np.quantile(cf, 0.9):.4f}, > 1%: {int((cf > 0.01).sum())}', flush=True)
    for src in ('hosp', 'busi'):
        Q = [q for q in out if q['src'] == src and not q['colour']]
        print(f'[gen_data] {src} (no colour) {len(Q)}: ' + '; '.join(f'{k} ' + ', '.join(f'{v} {c}' for v, c in Counter(q["desc"][k] for q in Q).most_common()) for k in keys), flush=True)
    sz = np.array([max(q['box'][2] - q['box'][0], q['box'][3] - q['box'][1]) for q in out])
    print(f'[gen_data] longer box side px: median {np.median(sz):.0f}, p10 {np.quantile(sz, 0.1):.0f}, p90 {np.quantile(sz, 0.9):.0f}', flush=True)


if __name__ == '__main__':
    main()
