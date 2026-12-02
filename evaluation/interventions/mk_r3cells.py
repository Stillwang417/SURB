#!/usr/bin/env python3
"""mk_r3cells.py (10-29, rung 3 diagnostic; validation only): decoding cells that separate the evidence line from the pixels for
the evidence-channel models, built from the motiv cells:
- val_blankmean / val_blanknoev / val_blankownev: blank frame and own record (val_metaonly) with the neutral validation-mean
  evidence line, with no evidence line, or with the own frame's evidence line;
- val_evswap: own frame and record with the donor frame's evidence line (the donors of val_imgswap);
- val_pixswap: the donor frame with the own evidence line and the own record.
The field evid_img tells esd_eyes.py (patch_r3) whose evidence line to write; the deployed generator ignores it."""
import json, sys
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
load = lambda c: [json.loads(l) for l in open(f'{D}/val_{c}.jsonl', encoding='utf-8') if l.strip()]
none = {str(r['sample_id']): r for r in load('none')}; isw = {str(r['sample_id']): r for r in load('imgswap')}


def write(name, rows):
    with open(f'{D}/val_{name}.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'[r3cells] val_{name}.jsonl {len(rows)} rows')


meta = load('metaonly')
print(f'[r3cells] val_metaonly rows {len(meta)}, on the blank frame {sum(str(r["image_path"]) == str(T0.G.BLANK_IMG) for r in meta)}')
write('blankmean', [dict(r, evid_img='__valmean__') for r in meta])
write('blanknoev', [dict(r, evid_img='__none__') for r in meta])
write('blankownev', [dict(r, evid_img=none[str(r['sample_id'])]['image_path']) for r in meta if str(r['sample_id']) in none])
write('evswap', [dict(r, evid_img=isw[k]['image_path']) for k, r in none.items() if k in isw])
write('pixswap', [dict(r, evid_img=none[k]['image_path']) for k, r in isw.items() if k in none])
