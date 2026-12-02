"""Validation only. Plain JSONL inputs for the cross-family run, written in the reveal env (Hulu-era helpers) so that the new-model
env never imports them. train: absolute image path, the record's full input prompt (metadata included), placeholder report.
val_<cond>: the motivating records under own metadata (none), another patient's (swap) and none (nometa).
fill: put the record's metadata back into the generated placeholder reports (gen_<cond>.jsonl -> generated_report).
Usage: xf_prep.py prep OUT_DIR | xf_prep.py fill OUT_DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_dev_trained as T
import esd_gpu as G
from esd_s2 import img_path

D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')


def prep(out):
    out.mkdir(parents=True, exist_ok=True); n = 0
    with open(out / 'xf_train.jsonl', 'w', encoding='utf-8') as f:
        for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8'):
            if not l.strip():
                continue
            r = json.loads(l); p = r.get('image_path'); tg = T0.placeholder(r.get('reference_report', ''))
            if p and Path(img_path(p)).exists() and tg:
                f.write(json.dumps({'image': img_path(p), 'prompt': r['input_prompt'], 'target': tg}, ensure_ascii=False) + '\n'); n += 1
    print('train', n)
    for c, src, nm in (('none', 'val_none', False), ('swap', 'val_swap', False), ('nometa', 'val_none', True)):
        k = 0
        with open(out / f'xf_val_{c}.jsonl', 'w', encoding='utf-8') as f:
            for l in open(f'{D}/{src}.jsonl', encoding='utf-8'):
                if l.strip():
                    r = json.loads(l); pr = G.META_RE.sub(G.NOMETA, r['prompt']) if nm else r['prompt']
                    f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'image': img_path(r['image_path']), 'prompt': pr}, ensure_ascii=False) + '\n'); k += 1
        print(c, k)


def fill(out):
    for c in ('none', 'swap', 'nometa'):
        p = out / f'raw_{c}.jsonl'
        if not p.exists():
            continue
        with open(out / f'gen_{c}.jsonl', 'w', encoding='utf-8') as f:
            for l in open(p, encoding='utf-8'):
                if l.strip():
                    r = json.loads(l); r['generated_report'] = T.fill(r['raw'], r['prompt']); f.write(json.dumps(r, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    {'prep': prep, 'fill': fill}[sys.argv[1]](Path(sys.argv[2]))
