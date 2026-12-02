#!/usr/bin/env python3
"""val_imgswapA.jsonl (10-28; validation only): the deployed generator's "other image" cell with the reading line swapped as well.
val_imgswap swaps only the pixels and keeps the own reading line (影像自动读片..., the old system's descriptor text of the own
frame). Here the line is replaced by the donor frame's own line, so the cell takes away all image-derived information of the own
frame: (X', a(X')) with the own record. A donor line comes from the donor's validation record, else from train.jsonl; records
whose donor line is not found are left out and counted."""
import json, re, sys
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
EV = re.compile('影像自动读片（[^）]*）：[^。]*。')


def load(c):
    return [json.loads(l) for l in open(f'{D}/val_{c}.jsonl', encoding='utf-8') if l.strip()]


line_of = {}
for r in load('none'):
    m = EV.search(r['prompt']); line_of[r['image_path']] = m.group(0) if m else None
for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()):
    m = EV.search(r.get('input_prompt', '')); line_of.setdefault(r.get('image_path'), m.group(0) if m else None)
out, miss, same = [], 0, 0
for r in load('imgswap'):
    own = EV.search(r['prompt']); don = line_of.get(r['image_path'])
    if own is None or don is None:
        miss += 1; continue
    same += don == own.group(0)
    out.append(dict(r, prompt=r['prompt'].replace(own.group(0), don, 1)))
with open(f'{D}/val_imgswapA.jsonl', 'w', encoding='utf-8') as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')
print(f'[imgswapA] {len(out)} rows written, {miss} without a donor line, {same} donor lines identical to the own line')
