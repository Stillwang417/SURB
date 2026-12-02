#!/usr/bin/env python3
"""BrEaST reference categories (written after unsealing, 2026-10-25; disclosed). The BrEaST reference reports carry descriptors but no
category sentence, so the frozen scorers parse no reference category (every kappa NaN). This script copies the BrEaST layout and appends
one category sentence in the internal template to every reference report, with the category taken from the dataset's own labels
(eyes_extern.breast_rows, matched by the patient's own image name): breast_lab = the BI-RADS label; breast_path = pathology
(malignant -> 5, benign -> 2; only the 4a+ threshold is meaningful there). Model outputs are copied with the same injection, chain
.pt files symlinked; nothing in the original layout changes. Requires the frozen parser (esd_lib.parse) to read back the intended
category for every case. Prints counts only."""
import json, sys
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import eyes_extern as XE

V = Path(__import__('os').environ['SURB_ROOT']); H = V / 'reveal_esd' / 'heldout'; TR = V / 'reveal_esd_train'; SEEDS = ('s42', 's1337', 's2024')
FMTS = ['超声提示：乳腺结节,BI-RADS {}类。', '超声提示：乳腺结节，BI-RADS {}类。', '结论：乳腺结节,BI-RADS {}类。', 'BI-RADS {}类。', 'BI-RADS分类：{}类。']


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def main():
    own = {str(r['sample_id']): Path(r['image_path']).name for r in jl(H / 'breast' / 'val_none.jsonl')}
    lab = {Path(r['img']).name: r for r in XE.breast_rows()}
    cats = {'lab': {s: str(lab[n]['birads']) for s, n in own.items()},
            'path': {s: ('5' if int(lab[n]['malig']) == 1 else '2') for s, n in own.items()}}
    FMT = None
    for f in FMTS:   # the first template whose six categories the frozen parser reads back as six distinct values
        probe = {c: X.parse('乳腺结节。' + f.format(c)).get('birads') for c in ('2', '3', '4a', '4b', '4c', '5')}
        if None not in probe.values() and len(set(map(str, probe.values()))) == 6:
            FMT = f; break
    if FMT is None:
        raise SystemExit('no template is read back by the frozen parser; stop')
    print('[breast-lab] template', repr(FMT), 'read back as', probe, flush=True)
    for tag, cat in cats.items():
        D = H / f'breast_{tag}'; D.mkdir(exist_ok=True)

        def inj(r, FMT=FMT):
            s = str(r.get('sample_id'))
            if s not in cat or 'reference_report' not in r:
                return r
            return dict(r, reference_report=r['reference_report'].rstrip() + FMT.format(cat[s]))

        def copy(src, dst):
            with open(dst, 'w', encoding='utf-8') as g:
                for r in jl(src):
                    g.write(json.dumps(inj(r), ensure_ascii=False) + '\n')

        for f in sorted((H / 'breast').glob('val_*.jsonl')) + sorted((H / 'breast').glob('gen_*_s*.jsonl')) + [H / 'breast' / 'manifest.jsonl']:
            if '.shard' not in f.name:
                copy(f, D / f.name)
        for mdl in ('d256evcf3', 'lce'):
            for s in SEEDS:
                src = TR / f'{mdl}_{s}' / 'eval_breast'; dst = TR / f'{mdl}_{s}' / f'eval_breast_{tag}'; dst.mkdir(exist_ok=True)
                for f in sorted(src.glob('gen_*.jsonl')):
                    if '.shard' not in f.name:
                        copy(f, dst / f.name)
                for sub in ('tf_none', 'tf_metaonly'):
                    if (src / sub).is_dir() and not (dst / sub).exists():
                        (dst / sub).symlink_to(src / sub)
        got = {str(r['sample_id']): X.parse(r['reference_report']).get('birads') for r in jl(D / 'val_none.jsonl')}
        want = {s: probe[c] for s, c in cat.items()}
        ok = sum(1 for s in want if got.get(s) == want[s] and want[s] is not None)
        print(f'[breast-{tag}] reference categories read back correctly {ok}/{len(want)}', flush=True)
        if ok != len(want):
            raise SystemExit(f'{tag}: injected categories not read back; stop')


if __name__ == '__main__':
    main()
