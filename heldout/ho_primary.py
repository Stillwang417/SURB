#!/usr/bin/env python3
"""Primary held-out layout. Restricts the test condition files, the deployed decodes, the decodes of d256evcf3 and
d256ev3sa and the chain's outputs to the primary sample ids (heldout/test/primary_sample_ids.txt: 369 reports of 196 patients) ->
heldout/test_primary/ and <model dir>/eval_test_primary/; per-sample .pt files of the chain are symlinked. Also writes the manifest
rows that eyes_guard_ho reads (HO_MANIFEST) for the primary set and for the BrEaST sealed half (paths remapped as in ho_build.py).
Prints counts only."""
import json, sys
from pathlib import Path
V = Path(__import__('os').environ['SURB_ROOT']); H = V / 'reveal_esd' / 'heldout'; TR = V / 'reveal_esd_train'
sys.path.insert(0, str(V / 'reveal_esd' / 'code'))
import esd_train as T0

KEEP = set((H / 'test' / 'primary_sample_ids.txt').read_text().split())
SEEDS = ('s42', 's1337', 's2024')


def filt(src, dst):
    n = k = 0
    with open(src, encoding='utf-8') as f, open(dst, 'w', encoding='utf-8') as g:
        for l in f:
            if not l.strip():
                continue
            n += 1
            if str(json.loads(l)['sample_id']) in KEEP:
                g.write(l if l.endswith('\n') else l + '\n'); k += 1
    return n, k


def main():
    P = H / 'test_primary'; P.mkdir(exist_ok=True); tally = {}
    for src in sorted((H / 'test').glob('val_*.jsonl')) + sorted((H / 'test').glob('gen_*_s*.jsonl')):
        if '.shard' in src.name:
            continue
        tally[src.name] = filt(src, P / src.name)
    man = [l for l in open(f'{T0.MAN}/test.jsonl', encoding='utf-8') if l.strip() and str(json.loads(l)['sample_id']) in KEEP]
    (P / 'manifest.jsonl').write_text(''.join(l if l.endswith('\n') else l + '\n' for l in man), encoding='utf-8')
    for mdl in ('d256evcf3', 'd256ev3sa', 'lce'):
        for s in SEEDS:
            src, dst = TR / f'{mdl}_{s}' / 'eval_test', TR / f'{mdl}_{s}' / 'eval_test_primary'
            if not src.is_dir():
                continue
            dst.mkdir(exist_ok=True)
            for f in sorted(src.glob('gen_*.jsonl')):
                if '.shard' not in f.name:
                    tally[f'{mdl}_{s}/{f.name}'] = filt(f, dst / f.name)
            for sub in ('tf_none', 'tf_metaonly'):
                if (src / sub).is_dir():
                    (dst / sub).mkdir(exist_ok=True); k = 0
                    for f in (src / sub).glob('*.pt'):
                        if f.stem in KEEP and not (dst / sub / f.name).exists():
                            (dst / sub / f.name).symlink_to(f)
                        k += f.stem in KEEP
                    tally[f'{mdl}_{s}/{sub}'] = (len(list((src / sub).glob('*.pt'))), k)
    bad = {k: v for k, v in tally.items() if v[1] != 369}
    print(f'[primary] {len(tally)} files or folders restricted to {len(KEEP)} ids; entries not at 369: {bad if bad else "none"}')
    old, new = (__import__('os').environ['SURB_ROOT'] + '/external_val/'), (__import__('os').environ['SURB_ROOT'] + '/external/breast/')
    sealed = {json.loads(l)['sample_id'] for l in open(H / 'breast' / 'val_none.jsonl', encoding='utf-8') if l.strip()}
    rows = []
    for l in open((__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_manifests/breast/test.jsonl'), encoding='utf-8'):
        if l.strip() and json.loads(l)['sample_id'] in sealed:
            r = json.loads(l); r['image_path'] = r['image_path'].replace(old, new)
            if isinstance(r.get('mask_path'), str):
                r['mask_path'] = r['mask_path'].replace(old, new)
            rows.append(json.dumps(r, ensure_ascii=False) + '\n')
    (H / 'breast' / 'manifest.jsonl').write_text(''.join(rows), encoding='utf-8')
    print(f'[breast] manifest rows for HO_MANIFEST: {len(rows)}')
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
