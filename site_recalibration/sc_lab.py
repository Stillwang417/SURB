#!/usr/bin/env python3
"""BrEaST development half: reference categories from the dataset's BI-RADS labels, as ho_breast_lab.py did for the sealed half on
10-25 (its template probe and helpers are imported unchanged). Copies reveal_esd/heldout/breast_dev to breast_dev_lab with one category
sentence appended to every reference report, and each model's eval_breast_dev to eval_breast_dev_lab (reports copied with the same
injection, chain .pt folders symlinked); nothing in the original layout changes. Requires the frozen parser to read back the intended
category for every case. Prints counts only (the label distribution of the half as an aggregate)."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import eyes_extern as XE
import ho_breast_lab as HL

V = Path(__import__('os').environ['SURB_ROOT']); H = V / 'reveal_esd' / 'heldout'; TR = V / 'reveal_esd_train'; SEEDS = ('s42', 's1337', 's2024')
SRC, DST = H / 'breast_dev', H / 'breast_dev_lab'


def main():
    own = {str(r['sample_id']): Path(r['image_path']).name for r in HL.jl(SRC / 'val_none.jsonl')}
    lab = {Path(r['img']).name: r for r in XE.breast_rows()}
    cat = {s: str(lab[n]['birads']) for s, n in own.items()}
    FMT = probe = None
    for f in HL.FMTS:
        probe = {c: X.parse('乳腺结节。' + f.format(c)).get('birads') for c in ('2', '3', '4a', '4b', '4c', '5')}
        if None not in probe.values() and len(set(map(str, probe.values()))) == 6:
            FMT = f; break
    if FMT is None:
        raise SystemExit('no template is read back by the frozen parser; stop')
    print('[breast_dev-lab] template', repr(FMT), '| reference categories', dict(sorted(Counter(cat.values()).items())), flush=True)

    def inj(r):
        s = str(r.get('sample_id'))
        return dict(r, reference_report=r['reference_report'].rstrip() + FMT.format(cat[s])) if s in cat and 'reference_report' in r else r

    def copy(src, dst):
        with open(dst, 'w', encoding='utf-8') as g:
            for r in HL.jl(src):
                g.write(json.dumps(inj(r), ensure_ascii=False) + '\n')

    DST.mkdir(exist_ok=True)
    for f in sorted(SRC.glob('val_*.jsonl')) + [SRC / 'manifest.jsonl']:
        copy(f, DST / f.name)
    for mdl in ('d256evcf3', 'lce'):
        for s in SEEDS:
            src = TR / f'{mdl}_{s}' / 'eval_breast_dev'; dst = TR / f'{mdl}_{s}' / 'eval_breast_dev_lab'
            if not src.is_dir():
                print(f'[breast_dev-lab] missing {src.parent.name}/{src.name}', flush=True); continue
            dst.mkdir(exist_ok=True)
            for f in sorted(src.glob('gen_*.jsonl')):
                if '.shard' not in f.name:
                    copy(f, dst / f.name)
            for sub in ('tf_none', 'tf_metaonly'):
                if (src / sub).is_dir() and not (dst / sub).exists():
                    (dst / sub).symlink_to(src / sub)
    got = {str(r['sample_id']): X.parse(r['reference_report']).get('birads') for r in HL.jl(DST / 'val_none.jsonl')}
    ok = sum(1 for s, c in cat.items() if got.get(s) == probe[c] and probe[c] is not None)
    print(f'[breast_dev-lab] reference categories read back correctly {ok}/{len(cat)}', flush=True)
    if ok != len(cat):
        raise SystemExit('injected categories not read back; stop')


if __name__ == '__main__':
    main()
