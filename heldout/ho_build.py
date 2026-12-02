#!/usr/bin/env python3
"""Held-out condition files. Rebuilds the record and image
conditions of the development set with the generators used during development, for any split:
  none swap agep20 agem20        motiv_make.py: patient rotation by half the sorted patient list, first record of the donor patient
  nometa                         motiv_nometa.sh: META_RE span -> NOMETA
  f_size                         only the size field, from the rotation donor
  ownsize                        size kept, every other given field -> NA
  sc050 sc080 sc125 sc200        ownsize, every number of the size value x sqrt(area factor), original decimals
  metaonly imgswap               blank image; seeded permutation 20261015 without same-patient donors
--split val --check reproduces reveal_esd/out/motiv/val_<cond>.jsonl and prints equality counts; --split test|breast --out DIR
writes the held-out files. File names keep the val_ prefix so the development scripts read them unchanged; the directory names
the split. Prints counts and sha256 only (no labels, no outputs)."""
import argparse, hashlib, json, math, random, re, sys
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_gpu as G
import esd_train as T0

MOTIV = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv'))
BREAST = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_manifests/breast/test.jsonl'))
OLD_BR, NEW_BR = (__import__('os').environ['SURB_ROOT'] + '/external_val/'), (__import__('os').environ['SURB_ROOT'] + '/external/breast/')
NA = '未提供'
AGE = re.compile(r'(年龄[：:]\s*)(\d+)')
CONDS = ['none', 'nometa', 'swap', 'agep20', 'agem20', 'f_size', 'ownsize', 'sc050', 'sc080', 'sc125', 'sc200', 'metaonly', 'imgswap']
SC = {'sc050': 0.5, 'sc080': 0.8, 'sc125': 1.25, 'sc200': 2.0}


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def img_ok(p):     # the development files kept every manifest row with an image path (447 of 448 validation rows)
    return bool(p)


def base_rows(split):
    if split in ('val', 'test'):
        man = [r for r in jl(f'{T0.MAN}/{split}.jsonl') if img_ok(r.get('image_path'))]
    else:   # BrEaST sealed half: the same rule as eyes_extern.py --part sealed (sha256 of its patient id is odd)
        import eyes_extern as XE
        sealed = {Path(r['img']).name for r in XE.breast_rows() if XE.half(r['pid']) == 1}
        allb = [r for r in jl(BREAST) if img_ok(r.get('image_path'))]
        man = [dict(r, image_path=r['image_path'].replace(OLD_BR, NEW_BR)) for r in allb if Path(r['image_path']).name in sealed]   # the training server keeps BrEaST under external/breast
        print(f'[breast] manifest rows {len(allb)}, eyes_extern sealed images {len(sealed)}, selected {len(man)}')
    return [{'image_path': r['image_path'], 'patient_id': r['patient_id'], 'prompt': r['input_prompt'],
             'reference_report': r['reference_report'], 'sample_id': r['sample_id'], 'has_mask': bool(r.get('has_mask'))} for r in man]


def fields(seg):
    head, body = seg.split('：', 1); end = '。' if body.endswith('。') else ''
    parts = [p for p in re.split('[；;]', body.rstrip('。')) if p]
    return head, [tuple(p.split('：', 1)) if '：' in p else (p, None) for p in parts], end


def join(head, parts, end):
    return head + '：' + '；'.join(k_ if v is None else k_ + '：' + v for k_, v in parts) + end


def put(r, m, new):
    q = dict(r); q['prompt'] = r['prompt'][:m.start()] + new + r['prompt'][m.end():]; return q


def build(rows):
    segs = [G.META_RE.search(r['prompt']) for r in rows]; assert all(segs), 'metadata segment not found'
    pats = sorted({r['patient_id'] for r in rows}); k = len(pats) // 2
    donor_pat = {p: pats[(i + k) % len(pats)] for i, p in enumerate(pats)}; first_of = {}
    for r, m in zip(rows, segs):
        first_of.setdefault(r['patient_id'], m.group(0))
    age = lambda seg, d: AGE.sub(lambda x: x.group(1) + str(min(95, max(18, int(x.group(2)) + d))), seg)
    out = {c: [] for c in CONDS}
    for r, m in zip(rows, segs):
        seg = m.group(0); donor = first_of[donor_pat[r['patient_id']]]
        out['none'].append(dict(r)); out['nometa'].append(put(r, m, G.NOMETA)); out['swap'].append(put(r, m, donor))
        out['agep20'].append(put(r, m, age(seg, 20))); out['agem20'].append(put(r, m, age(seg, -20)))
        h, own, e = fields(seg); dd = dict(fields(donor)[1])
        out['f_size'].append(put(r, m, join(h, [(k_, dd.get(k_, v) if k_ == '大小' else v) for k_, v in own], e)))
        osz = dict((k_, v) for k_, v in own if v is not None).get('大小', NA)
        base = own if '大小' in [k_ for k_, v in own] else own + [('大小', NA)]
        out['ownsize'].append(put(r, m, join(h, [(k_, (osz if k_ == '大小' else (NA if v is not None else v))) for k_, v in base], e)))
    for name, f in SC.items():
        kf = math.sqrt(f)
        for r in out['ownsize']:
            p = r['prompt']; mm0 = G.META_RE.search(p); mm = re.search(r'大小：([^；;。]*)', p[mm0.start():mm0.end()]) if mm0 else None
            q = dict(r)
            if mm and re.search(r'\d', mm.group(1)):
                s0, s1 = mm0.start() + mm.start(1), mm0.start() + mm.end(1)
                new = re.sub(r'\d+(?:\.\d+)?', lambda x: f'{float(x.group()) * kf:.{len(x.group().split(".")[1]) if "." in x.group() else 0}f}', p[s0:s1])
                q['prompt'] = p[:s0] + new + p[s1:]
            out[name].append(q)
    rng = random.Random(20261015); idx = list(range(len(rows)))
    for _ in range(100):
        rng.shuffle(idx)
        if all(rows[i].get('patient_id') != rows[j].get('patient_id') for i, j in zip(range(len(rows)), idx)):
            break
    same = sum(rows[i].get('patient_id') == rows[j].get('patient_id') for i, j in zip(range(len(rows)), idx))
    for i, r in enumerate(rows):
        d = rows[idx[i]]
        out['imgswap'].append(dict(r, image_path=d['image_path'], img_donor=str(d['sample_id'])))
        out['metaonly'].append(dict(r, image_path=G.BLANK_IMG))
    return out, same


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True, choices=['val', 'test', 'breast'])
    ap.add_argument('--out', default=''); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    rows = base_rows(a.split); out, same = build(rows)
    print(f'[build] split {a.split}: {len(rows)} records, {len({r["patient_id"] for r in rows})} patients; image-swap same-patient donors {same}')
    if a.check:
        keys = ('prompt', 'image_path', 'sample_id', 'patient_id', 'img_donor')
        for c in CONDS:
            ref = MOTIV / f'val_{c}.jsonl'
            if not ref.exists():
                print(f'[check] {c}: no development file'); continue
            R = {str(r['sample_id']): r for r in jl(ref)}; n = len(out[c])
            eq = sum(1 for q in out[c] if str(q['sample_id']) in R and all(q.get(k_) == R[str(q['sample_id'])].get(k_) for k_ in keys if k_ in q or k_ in R[str(q['sample_id'])]))
            order = [str(q['sample_id']) for q in out[c]] == list(R)
            print(f'[check] {c}: rows {n} / dev {len(R)}, identical {eq}, same order {order}')
    if a.out:
        od = Path(a.out); od.mkdir(parents=True, exist_ok=True); sums = []
        for c in CONDS:
            fn = od / f'val_{c}.jsonl'
            with open(fn, 'w', encoding='utf-8') as fh:
                for q in out[c]:
                    fh.write(json.dumps({k_: v for k_, v in q.items() if k_ != 'has_mask'}, ensure_ascii=False) + '\n')
            sums.append(f'{hashlib.sha256(fn.read_bytes()).hexdigest()}  {fn.name}')
        if a.split == 'test':   # primary set: patients none of whose frames had a doctor's mask (those 30 patients trained the box network)
            masked = {r['patient_id'] for r in rows if r['has_mask']}
            prim = [str(r['sample_id']) for r in rows if r['patient_id'] not in masked]
            (od / 'primary_sample_ids.txt').write_text('\n'.join(prim) + '\n')
            sums.append(f'{hashlib.sha256((od / "primary_sample_ids.txt").read_bytes()).hexdigest()}  primary_sample_ids.txt')
            print(f'[primary] {len(prim)} reports of {len({r["patient_id"] for r in rows if r["patient_id"] not in masked})} patients; excluded {len(masked)} patients')
        (od / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
        print('[write]', od, len(sums), 'files; sha256 of SHA256SUMS', hashlib.sha256((od / 'SHA256SUMS').read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()
