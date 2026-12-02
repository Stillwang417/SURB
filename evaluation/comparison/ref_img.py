#!/usr/bin/env python3
"""Image-only reference row for the comparison table (aggregates only; CPU). The glasses' category from the five cross-fitted
g_cfb fold models: the mean of their calibrated BI-RADS distributions (validation: each fold model's validation output; test and
BrEaST: the held-out inference of ho_glasses.py), decided by the least expected quadratic cost, as in the glasses' own metric.
Kappa as zs_score.py (esd_lib on the reference parse with only the category replaced), 4a+ sensitivity (esd_lib) and specificity
(share of references below 4a called below 4a). The output never reads the record, so one number holds for every record
condition. Usage: ref_img.py  ->  reveal_status/ref_img.json"""
import json
from pathlib import Path
import numpy as np
import zs_score as Z

E = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes')); HG = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout/glasses'))
LVL = ['2', '3', '4a', '4b', '4c', '5']; COST = (np.arange(6)[:, None] - np.arange(6)[None, :]) ** 2


def fold_probs(split):
    src = {'val': 'val', 'test': 'test', 'primary': 'test', 'breast': 'breast'}[split]; P = {}
    for k in range(5):
        f = E / f'glasses_g_cfb{k}' / 'val_probs.jsonl' if src == 'val' else HG / f'g_cfb{k}' / f'{src}_probs.jsonl'
        for line in open(f, encoding='utf-8'):
            if line.strip():
                r = json.loads(line); P.setdefault(str(r['sid']), []).append(np.array(r['probs']['birads'], float))
    return {s: np.mean(v, 0) for s, v in P.items() if len(v) == 5}


def main():
    out = {}
    for split in ('val', 'primary', 'test', 'breast'):
        rows = Z.jl(Z.REF[split] / 'val_none.jsonl'); ids = sorted(rows); P = fold_probs(split)
        ref = {i: Z.X.parse(rows[i]['reference_report']) for i in ids}; k = [i for i in ids if i in P]
        pred = {i: LVL[int((P[i] @ COST).argmin())] for i in k}
        m = Z.X.metrics({i: (dict(ref[i], birads=pred[i]), ref[i]) for i in k}, k)
        y = {i: Z.lv(ref[i].get('birads')) for i in k}; neg = [i for i in k if 0 <= y[i] <= 1]
        spec = float(np.mean([LVL.index(pred[i]) <= 1 for i in neg])) if neg else float('nan')
        out[split] = {'n': len(k), 'n_ref': len(ids), 'kappa': m['kappa'], 'sens': 100 * m['sens4a'], 'spec': 100 * spec}
        print(f"[ref_img {split}] n {len(k)}/{len(ids)} | kappa {m['kappa']:.3f} | sens {100 * m['sens4a']:.1f} spec {100 * spec:.1f}", flush=True)
    json.dump(out, open(Z.OUT / 'ref_img.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
