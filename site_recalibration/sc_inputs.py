#!/usr/bin/env python3
"""BrEaST development half for the site-recalibration analysis. The frozen pipeline's held-out layout for the
even half of BrEaST (sha256 of the patient id even, the half eyes_extern.py --part dev reads), under the split name breast_dev, built
with the registered held-out code imported unchanged (ho_build.build, ho_glasses.infer, ho_evid.folds/line/avg); only the half
differs from the sealed run of 10-24:
  build    reveal_esd/heldout/breast_dev/val_<cond>.jsonl, manifest.jsonl (BrEaST manifest rows, paths remapped), SHA256SUMS
  glasses  reveal_esd/heldout/glasses/g_cfb<k>/breast_dev_probs.jsonl, the five fold glasses (GPU)
  evid     reveal_esd/heldout/evid_heldout_breast_dev.jsonl, one evidence line per frame (mean over the five folds)
The sealed half is read only to assert that none of its patients or images is selected. Prints counts and sha256 only (no labels,
no outputs). Usage: sc_inputs.py build|glasses|evid"""
import hashlib, json, sys
from pathlib import Path
H = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout')); sys.path.insert(0, str(H)); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import ho_build as HB
import eyes_extern as XE

SPLIT = 'breast_dev'; D = H / SPLIT
E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dev_manifest():
    br = XE.breast_rows(); dev = {Path(r['img']).name for r in br if XE.half(r['pid']) == 0}
    sealed = {Path(r['img']).name for r in br if XE.half(r['pid']) == 1}
    allb = [r for r in HB.jl(HB.BREAST) if HB.img_ok(r.get('image_path'))]
    man = [r for r in allb if Path(r['image_path']).name in dev]
    sealed_pids = {r['patient_id'] for r in HB.jl(H / 'breast' / 'val_none.jsonl')}
    ci = sum(Path(r['image_path']).name in sealed for r in man); cp = len({r['patient_id'] for r in man} & sealed_pids)
    print(f'[breast_dev] manifest rows {len(allb)}, development-half images {len(dev)}, selected {len(man)}; '
          f'sealed images among them {ci}, sealed patients among them {cp}', flush=True)
    if ci or cp:
        raise SystemExit('sealed-half overlap; stop')
    return man


def remap(r):
    q = dict(r, image_path=r['image_path'].replace(HB.OLD_BR, HB.NEW_BR))
    if isinstance(q.get('mask_path'), str):
        q['mask_path'] = q['mask_path'].replace(HB.OLD_BR, HB.NEW_BR)
    return q


def build():
    man = dev_manifest()
    rows = [{'image_path': r['image_path'].replace(HB.OLD_BR, HB.NEW_BR), 'patient_id': r['patient_id'], 'prompt': r['input_prompt'],
             'reference_report': r['reference_report'], 'sample_id': r['sample_id'], 'has_mask': bool(r.get('has_mask'))} for r in man]
    out, same = HB.build(rows)
    print(f'[build] {SPLIT}: {len(rows)} records, {len({r["patient_id"] for r in rows})} patients; image-swap same-patient donors {same}', flush=True)
    D.mkdir(parents=True, exist_ok=True); sums = []
    for c in HB.CONDS:
        fn = D / f'val_{c}.jsonl'
        with open(fn, 'w', encoding='utf-8') as fh:
            for q in out[c]:
                fh.write(json.dumps({k: v for k, v in q.items() if k != 'has_mask'}, ensure_ascii=False) + '\n')
        sums.append(f'{sha(fn)}  {fn.name}')
    (D / 'manifest.jsonl').write_text(''.join(json.dumps(remap(r), ensure_ascii=False) + '\n' for r in man), encoding='utf-8')
    sums.append(f'{sha(D / "manifest.jsonl")}  manifest.jsonl')
    (D / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    print(f'[write] {D}: {len(sums)} files; sha256 of SHA256SUMS {sha(D / "SHA256SUMS")[:16]}', flush=True)


def glasses():
    import torch
    import ho_glasses as HG
    import eyes_train as ET
    keep = {json.loads(l)['sample_id'] for l in open(D / 'val_none.jsonl', encoding='utf-8') if l.strip()}
    rows = [remap(r) for r in HB.jl(HB.BREAST) if r['sample_id'] in keep]
    box = {}
    for r in rows:
        b = XE.mask_box(r['mask_path']) if r.get('mask_path') else None
        if b is not None:
            box[r['image_path']] = b; box[str(ET.img_path(r['image_path']))] = b
    print(f'[glasses] {SPLIT}: {len(rows)} frames, {sum(1 for r in rows if box.get(r["image_path"]) is not None)} with a box', flush=True)
    dev = torch.device('cuda')
    for k in range(5):
        res = HG.infer(E_DIR / f'glasses_g_cfb{k}', rows, box, dev)
        od = H / 'glasses' / f'g_cfb{k}'; od.mkdir(parents=True, exist_ok=True)
        with open(od / f'{SPLIT}_probs.jsonl', 'w', encoding='utf-8') as f:
            for q in res:
                f.write(json.dumps(q, ensure_ascii=False) + '\n')
        print(f'[write] g_cfb{k} {SPLIT}: {len(res)} rows', flush=True)


def evid():
    import ho_evid as HV
    vv = HV.folds(lambda k: H / 'glasses' / f'g_cfb{k}' / f'{SPLIT}_probs.jsonl')
    rs = HV.jl(D / 'val_none.jsonl'); out = []; miss = 0
    for r in rs:
        L = vv.get(str(r['sample_id']))
        if not L or len(L) != 5:
            miss += 1; continue
        out.append(HV.line(r['image_path'], SPLIT, HV.avg(L)))
    print(f'[evid] {SPLIT}: {len(rs) - miss}/{len(rs)} frames with all five folds', flush=True)
    if miss:
        raise SystemExit(f'{miss} frames without five folds; stop')
    devimgs = {q['img'] for q in HV.jl(E_DIR / 'evid_gcfb.jsonl')}; sealed = {q['img'] for q in HV.jl(H / 'evid_heldout_breast.jsonl')}
    c1 = sum(q['img'] in devimgs for q in out); c2 = sum(q['img'] in sealed for q in out)
    fn = H / f'evid_heldout_{SPLIT}.jsonl'
    with open(fn, 'w', encoding='utf-8') as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + '\n')
    print(f'[write] {fn.name}: {len(out)} lines; frames also in the development file {c1}, in the sealed-half file {c2}; sha256 {sha(fn)[:16]}', flush=True)
    if c2:
        raise SystemExit('sealed-half frames in the development-half evidence; stop')


if __name__ == '__main__':
    {'build': build, 'glasses': glasses, 'evid': evid}[sys.argv[1]]()
