#!/usr/bin/env python3
"""Held-out glasses inference: the five saved g_cfb fold glasses on one split's frames, written in the format
of the training run's <name>_probs.jsonl: logits + la * prior, probs = softmax(logits / T), size_mu, size_sd = exp(0.5 * clamp(lv)).
--split val --check compares with glasses_g_cfb<k>/val_probs.jsonl (max absolute differences); --split test|breast writes
reveal_esd/heldout/glasses/g_cfb<k>/<split>_probs.jsonl. Never writes into the glasses directories. BrEaST frames get the box
of the dataset's lesion mask, as in eyes_extern.py. Prints counts and differences only (no labels, no metrics)."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_train as ET
import esd_train as T0

E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))
H = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout'))


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def rows_and_boxes(split):
    if split in ('val', 'test'):
        rows = [r for r in jl(f'{T0.MAN}/{split}.jsonl') if r.get('image_path') and Path(ET.img_path(r['image_path'])).exists()]
        return rows, ET.E.load_boxes(ET.img_path)
    import eyes_extern as XE
    keep = {json.loads(l)['sample_id'] for l in open(H / 'breast' / 'val_none.jsonl', encoding='utf-8') if l.strip()}
    fix = lambda v: v.replace((__import__('os').environ['SURB_ROOT'] + '/external_val/'), (__import__('os').environ['SURB_ROOT'] + '/external/breast/')) if isinstance(v, str) else v   # the training server keeps BrEaST under external/breast
    rows = [dict(r, image_path=fix(r['image_path']), mask_path=fix(r.get('mask_path'))) for r in jl((__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_manifests/breast/test.jsonl')) if r['sample_id'] in keep]
    box = {}
    for r in rows:
        b = XE.mask_box(r['mask_path']) if r.get('mask_path') else None
        if b is not None:
            box[r['image_path']] = b; box[str(ET.img_path(r['image_path']))] = b
    return rows, box


def infer(gd, rows, box, dev):
    ck = torch.load(Path(gd) / 'glasses_full.pt', map_location='cpu'); sa = argparse.Namespace(**ck['args'])
    prior = {k: np.array(v) for k, v in ck['prior'].items()}; T = ck['T']
    enc = ET.load_encoder(dev, 'flash_attention_2' if ET.FLASH else 'sdpa').float(); model = ET.Glasses(enc, sa, prior).to(dev)
    model.load_state_dict(ck['state'], strict=False); model.eval(); out = []
    dl = torch.utils.data.DataLoader(ET.DS(rows, box, sa, False), batch_size=8, shuffle=False, num_workers=6, collate_fn=ET.collate)
    with torch.no_grad():
        for batch in dl:
            lg, sz = model(batch, dev)
            for i, x in enumerate(batch):
                logits = {k: (v[i] + sa.la * model.prior[k].to(dev)).tolist() for k, v in lg.items()}
                pr = {k: torch.softmax(torch.tensor(v) / T[k], 0).tolist() for k, v in logits.items()}
                out.append({'sid': x['sid'], 'pid': x['pid'], 'probs': pr, 'size_mu': float(sz[i, 0]),
                            'size_sd': math.exp(0.5 * float(sz[i, 1].clamp(-6, 4)))})
    del model, enc; torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True, choices=['val', 'test', 'breast'])
    ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    dev = torch.device('cuda'); rows, box = rows_and_boxes(a.split)
    print(f'[glasses] split {a.split}: {len(rows)} frames, {sum(1 for r in rows if box.get(r["image_path"]) is not None)} with a box', flush=True)
    for k in range(5):
        gd = E_DIR / f'glasses_g_cfb{k}'; res = infer(gd, rows, box, dev)
        if a.check:
            ref = {str(q['sid']): q for q in jl(gd / f'{a.split}_probs.jsonl')}; dp = ds = 0.0; n = 0
            for q in res:
                r = ref.get(str(q['sid']))
                if r is None:
                    continue
                n += 1; ds = max(ds, abs(q['size_mu'] - r['size_mu']), abs(q['size_sd'] - r['size_sd']))
                dp = max([dp] + [abs(x - y) for h in q['probs'] for x, y in zip(q['probs'][h], r['probs'][h])])
            print(f'[check] g_cfb{k}: matched {n}/{len(res)} of {len(ref)}; max |dprob| {dp:.2e}, max |dsize| {ds:.2e}', flush=True)
        else:
            od = H / 'glasses' / f'g_cfb{k}'; od.mkdir(parents=True, exist_ok=True)
            with open(od / f'{a.split}_probs.jsonl', 'w', encoding='utf-8') as f:
                for q in res:
                    f.write(json.dumps(q, ensure_ascii=False) + '\n')
            print(f'[write] g_cfb{k} {a.split}: {len(res)} rows', flush=True)


if __name__ == '__main__':
    main()
