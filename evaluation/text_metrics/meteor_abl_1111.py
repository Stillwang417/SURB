#!/usr/bin/env python3
"""METEOR of the ablation rows (keys abl:<tag>@<repeat>,<repeat>,... as in setup/patch_rescore_1107.sh: the files
reveal_esd_train/<tag>_<repeat>/<EVO[split]>/gen_none.jsonl). Same scorer and tokens as meteor_1111.py."""
import json, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code/meteor_1111'))
import meteor_1111 as MM
Z = MM.Z


def gen_file(m, sp, sd, cd):
    return Z.TR / f"{m[4:].split('@', 1)[0]}_{sd}" / Z.EVO[sp] / f'gen_{cd}.jsonl'


def main():
    split = sys.argv[1]; keys = sys.argv[2:]
    ref_rows = Z.jl(Z.REF[split] / 'val_none.jsonl'); ids = sorted(ref_rows)
    reftxt = {i: Z.toks(r['reference_report']) for i, r in ref_rows.items()}
    M = MM.Meteor(); MM.selftest(M); res = {}
    for m in keys:
        assert m.startswith('abl:') and '@' in m, m
        per = []
        for s in m.split('@', 1)[1].split(','):
            g = Z.jl(gen_file(m, split, s, 'none'))
            assert g, f'no decodes for {m} {s}'
            k = [i for i in ids if i in g]
            hy = [Z.toks(g[i].get('generated_report', '')) for i in k]; rf = [reftxt[i] for i in k]
            sc, seg = M.corpus(hy, rf)
            per.append((sc, float(np.mean(seg)), Z.bleu(hy, rf)[0], len(k), sum(1 for h in hy if not h)))
        res[m] = {'meteor': float(np.mean([p[0] for p in per])), 'meteor_segmean': float(np.mean([p[1] for p in per])),
                  'bleu1_check': float(np.mean([p[2] for p in per])), 'n': [p[3] for p in per], 'empty': [p[4] for p in per],
                  'per_repeat': [p[0] for p in per]}
        r = res[m]
        print(m[4:], f"{r['meteor']:.6f}", f"{r['bleu1_check']:.6f}", len(per), min(r['n']), sum(r['empty']), flush=True)
    M.close()
    json.dump(res, open(Z.OUT / f'zs_meteor_abl_{split}.json', 'w'), indent=1)
    print('wrote', f'zs_meteor_abl_{split}.json', flush=True)


if __name__ == '__main__':
    main()
