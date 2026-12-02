#!/usr/bin/env python3
"""Held-out evidence lines: one line per test frame and per BrEaST sealed frame, built as eyes_evid2.py builds the
validation lines (mean over the five g_cfb folds of every head's probabilities; desc(); BI-RADS distribution), from
reveal_esd/heldout/glasses/g_cfb<k>/<split>_probs.jsonl into reveal_esd/heldout/evid_heldout_<split>.jsonl, one file per split
(new frames only; the development file is never touched). Usage: ho_evid.py test|breast. First rebuilds the validation lines from the folds' val_probs.jsonl and requires them identical to
evid_gcfb.jsonl. Prints counts only."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_evid2 as EV2
import esd_train as T0

E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes')); H = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout'))
avg = lambda lst: {h: np.mean([np.asarray(p[h], float) for p in lst], 0).tolist() for h in lst[0]}


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def line(img, split, pr):
    return {'img': img, 'split': split, 'p': EV2.desc(pr), 'bi': [float(v) for v in pr['birads']]}


def folds(fn):
    vv = {}
    for k in range(5):
        for q in jl(fn(k)):
            vv.setdefault(str(q['sid']), []).append(q['probs'])
    return vv


def main():
    vv = folds(lambda k: E_DIR / f'glasses_g_cfb{k}' / 'val_probs.jsonl')
    devall = jl(E_DIR / 'evid_gcfb.jsonl'); dev = {q['img']: q for q in devall if q.get('split') == 'val'}
    rows = [r for r in jl(f'{T0.MAN}/val.jsonl') if r.get('image_path') and Path(EV2.img_path(r['image_path'])).exists()]
    same = sum(1 for r in rows if str(r['sample_id']) in vv and line(r['image_path'], 'val', avg(vv[str(r['sample_id'])])) == dev.get(r['image_path']))
    print(f'[check] validation evidence lines rebuilt identical: {same}/{len(dev)}', flush=True)
    if same != len(dev):
        raise SystemExit('validation reconstruction differs; stop')
    out = []; want = sys.argv[1]; assert want in ('test', 'breast'), want
    for split, rs in (('test', [r for r in jl(f'{T0.MAN}/test.jsonl') if r.get('image_path')]), ('breast', jl(H / 'breast' / 'val_none.jsonl'))):
        if split != want:
            continue
        vv = folds(lambda k: H / 'glasses' / f'g_cfb{k}' / f'{split}_probs.jsonl'); miss = 0
        for r in rs:
            L = vv.get(str(r['sample_id']))
            if not L or len(L) != 5:
                miss += 1; continue
            out.append(line(r['image_path'], split, avg(L)))
        print(f'[evid] {split}: {len(rs) - miss}/{len(rs)} frames with all five folds', flush=True)
        if miss:
            raise SystemExit(f'{split}: {miss} frames without five folds; stop')
    dev_imgs = {q['img'] for q in devall}; clash = sum(1 for q in out if q['img'] in dev_imgs)
    fn = H / f'evid_heldout_{want}.jsonl'
    with open(fn, 'w', encoding='utf-8') as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    print(f'[write] {fn.name}: {len(out)} lines; frames already in the development file {clash}; sha256 {hashlib.sha256(fn.read_bytes()).hexdigest()[:16]}')


if __name__ == '__main__':
    main()
