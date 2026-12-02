#!/usr/bin/env python3
"""Plain JSONL inputs for the same-recipe fine-tuned baselines, written in the reveal env so that
the model envs never import the Hulu-era helpers.
prep OUT_DIR: xf_train.jsonl exactly as xf_prep.py (absolute frame path, the record's full input prompt, placeholder report),
  and xf_<split>_<cond>.jsonl from the deployed condition files of each split (val = development; test and breast =
  held-out, decoded once) for the own record (none), no record (nometa), another patient's record (swap) and a blank frame
  with the own record (metaonly).
fill RUN_DIR: puts the record's metadata back into the generated placeholder reports (raw_<split>_<cond>.jsonl, or the
  10-15 names raw_<cond>.jsonl on val, -> gen_<cond>.jsonl in the split's eval directory).
Usage: xf_prep3.py prep OUT_DIR | xf_prep3.py fill RUN_DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_dev_trained as T
from esd_s2 import img_path

V = __import__('os').environ['SURB_ROOT']
SRC = {'val': f'{V}/reveal_esd/out/motiv', 'test': f'{V}/reveal_esd/heldout/test', 'breast': f'{V}/reveal_esd/heldout/breast'}
EV = {'val': 'eval', 'test': 'eval_test', 'breast': 'eval_breast'}
CONDS = ('none', 'nometa', 'swap', 'metaonly')


def prep(out):
    out.mkdir(parents=True, exist_ok=True); n = 0
    with open(out / 'xf_train.jsonl', 'w', encoding='utf-8') as f:
        for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8'):
            if not l.strip():
                continue
            r = json.loads(l); p = r.get('image_path'); tg = T0.placeholder(r.get('reference_report', ''))
            if p and Path(img_path(p)).exists() and tg:
                f.write(json.dumps({'image': img_path(p), 'prompt': r['input_prompt'], 'target': tg}, ensure_ascii=False) + '\n'); n += 1
    print('train', n, flush=True)
    for sp, d in SRC.items():
        for c in CONDS:
            src = Path(d) / f'val_{c}.jsonl'
            if not src.exists():
                print(sp, c, 'missing', flush=True)
                continue
            k = 0
            with open(out / f'xf_{sp}_{c}.jsonl', 'w', encoding='utf-8') as f:
                for l in open(src, encoding='utf-8'):
                    if l.strip():
                        r = json.loads(l)
                        f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'image': img_path(r['image_path']),
                                            'prompt': r['prompt']}, ensure_ascii=False) + '\n'); k += 1
            print(sp, c, k, flush=True)


def fill(run):
    for sp, ev in EV.items():
        for c in CONDS:
            p = run / ev / f'raw_{sp}_{c}.jsonl'
            if not p.exists() and sp == 'val':
                p = run / ev / f'raw_{c}.jsonl'
            if not p.exists():
                continue
            n = 0
            with open(run / ev / f'gen_{c}.jsonl', 'w', encoding='utf-8') as f:
                for l in open(p, encoding='utf-8'):
                    if l.strip():
                        r = json.loads(l); r['generated_report'] = T.fill(r['raw'], r['prompt']); f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            print('filled', sp, c, n, flush=True)


if __name__ == '__main__':
    {'prep': prep, 'fill': fill}[sys.argv[1]](Path(sys.argv[2]))
