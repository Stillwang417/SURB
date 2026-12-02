#!/usr/bin/env python3
"""Validation only. Plain JSONL for the zero-shot context probe (ctx_zs.py), written in the reveal env so that other model envs
never import the Hulu-era helpers. One file ctxzs_<cond>.jsonl per condition; per record: the absolute frame path, the original
record without its prompt (for esd_s2.images_of), the metadata block of val_<cond>.jsonl ('' for nometa), the reference BI-RADS
class index (2, 3, 4a, 4b, 4c, 5 -> 0..5) and the patient id. Prints aggregate counts only.
Usage: ctx_zs_prep.py OUT_DIR"""
import json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_gpu as G
import esd_lib as X
from esd_s2 import img_path

D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
CONDS = ['none', 'nometa', 'allna', 'ownsize', 'nosize', 'f_size', 'swap', 'sc025', 'sc050', 'sc080', 'sc125', 'sc200', 'sc400']
CLS = ['2', '3', '4a', '4b', '4c', '5']


def cls(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return CLS.index(s) if s in CLS else None


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    orig = {str(json.loads(l)['sample_id']): json.loads(l) for l in
            open((__import__('os').environ['SURB_ROOT'] + '/lexfix/r3/no6/s42/decode_val/full_test_predictions.jsonl'), encoding='utf-8') if l.strip()}
    raw = {i: X.parse(r['reference_report']).get('birads') for i, r in orig.items()}; gt = {i: cls(b) for i, b in raw.items()}
    print('[gt] classes', dict(sorted(Counter(gt.values()).items(), key=lambda kv: str(kv[0]))), 'raw', dict(Counter(map(str, raw.values())).most_common(8)))
    for c in CONDS:
        src = f'{D}/val_{"none" if c == "nometa" else c}.jsonl'
        if not Path(src).exists():
            print('[prep] missing', c); continue
        n = nb = 0
        with open(out / f'ctxzs_{c}.jsonl', 'w', encoding='utf-8') as f:
            for l in open(src, encoding='utf-8'):
                if not l.strip():
                    continue
                r = json.loads(l); sid = str(r['sample_id']); m = G.META_RE.search(r['prompt'])
                block = '' if (c == 'nometa' or not m) else m.group(0); nb += bool(block)
                f.write(json.dumps({'sample_id': sid, 'patient_id': r.get('patient_id'), 'image': img_path(r['image_path']),
                                    'rec': {k: v for k, v in r.items() if k != 'prompt'}, 'block': block, 'gt': gt.get(sid)},
                                   ensure_ascii=False) + '\n'); n += 1
        print('[prep]', c, 'records', n, 'with block', nb)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
