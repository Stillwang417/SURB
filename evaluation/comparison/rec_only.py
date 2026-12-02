#!/usr/bin/env python3
"""Record-only reference row (aggregates only; CPU): a multinomial logistic regression from the record fields alone (age, side,
clock position, log recorded area, each with a missing indicator) to the BI-RADS category, fitted on the training split's
records (which, as in the deployed recipe, have fields removed at random) and applied to the own records of validation,
test (all and primary) and BrEaST. Reported with the scorer's definitions: esd_lib kappa, 4a+ sensitivity and specificity
(argmax), and kappa under another patient's record. Majority class is printed for reference.
Usage: rec_only.py"""
import json, math, re, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
import esd_gpu as GG

V = Path(__import__('os').environ['SURB_ROOT']); H = V / 'reveal_esd' / 'heldout'; MOTIV = V / 'reveal_esd' / 'out' / 'motiv'
OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_status'))
REF = {'val': MOTIV, 'test': H / 'test', 'primary': H / 'test_primary', 'breast': H / 'breast_lab'}
LV = ['2', '3', '4a', '4b', '4c', '5']; HI = {2, 3, 4, 5}


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def feats(prompt):
    m = GG.META_RE.search(prompt or ''); t = m.group(0) if m else ''
    age = re.search(r'年龄：(\d+)', t); side = re.search(r'位置：([^；;。]*)', t); clk = re.search(r'几点方向：([\d.]+)', t)
    sz = re.search(r'大小：(\d+(?:\.\d+)?)\D+?(\d+(?:\.\d+)?)', t)
    a = float(age.group(1)) if age else None; s = side.group(1) if side else ''
    c = float(clk.group(1)) if clk else None; u = math.log(float(sz.group(1)) * float(sz.group(2))) if sz and float(sz.group(1)) > 0 and float(sz.group(2)) > 0 else None
    return [(a - 50) / 15 if a is not None else 0.0, float(a is None),
            float('左' in s), float('右' in s), float(not ('左' in s or '右' in s)),
            math.sin(2 * math.pi * c / 12) if c is not None else 0.0, math.cos(2 * math.pi * c / 12) if c is not None else 0.0, float(c is None),
            u if u is not None else 0.0, (u if u is not None else 0.0) ** 2, float(u is None)]


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()} if Path(p).exists() else {}


def main():
    tr = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    Xtr, ytr = [], []
    for r in tr:
        y = lv(X.parse(r.get('reference_report', '')).get('birads'))
        if y >= 0:
            Xtr.append(feats(r.get('input_prompt', ''))); ytr.append(y)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    torch.manual_seed(0); W = torch.zeros(Xt.shape[1], 6, requires_grad=True); b = torch.zeros(6, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(1500):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + 1e-3 * (W ** 2).sum(); loss.backward(); opt.step()
    acc = float(((Xt @ W + b).argmax(1) == yt).float().mean())
    maj = int(np.bincount(ytr).argmax())
    print(f'[rec_only] fitted on {len(ytr)} training records; training accuracy {acc:.3f}; majority class {LV[maj]}', flush=True)
    res = {}
    for sp, d in REF.items():
        own, swp = jl(d / 'val_none.jsonl'), jl(d / 'val_swap.jsonl')
        ids = sorted(own)
        y = {i: lv(X.parse(own[i]['reference_report']).get('birads')) for i in ids}
        P = lambda rows: {i: int((torch.tensor([feats(rows[i]['prompt'])]) @ W + b).argmax(1)) for i in ids if i in rows}
        po, ps = P(own), P(swp)
        k = lambda pr: X.kappa([(y[i], pr[i]) for i in ids if y[i] >= 0 and i in pr])
        pos = [i for i in ids if y[i] in HI]; neg = [i for i in ids if 0 <= y[i] <= 1]
        sens = 100 * np.mean([po[i] in HI for i in pos]) if pos else float('nan'); spec = 100 * np.mean([po[i] <= 1 for i in neg]) if neg else float('nan')
        kmaj = X.kappa([(y[i], maj) for i in ids if y[i] >= 0])
        res[sp] = {'n': len(ids), 'kappa_own': float(k(po)), 'kappa_swap': float(k(ps)), 'sens': float(sens), 'spec': float(spec), 'kappa_majority': float(kmaj)}
        print(f'[rec_only {sp}] n {len(ids)} | record only: kappa own {k(po):.3f} swap {k(ps):.3f} | sens {sens:.1f} spec {spec:.1f} | majority kappa {kmaj:.3f}', flush=True)

    json.dump(res, open(OUT / 'rec_only.json', 'w'), indent=1)
    print('[rec_only] wrote rec_only.json', flush=True)

if __name__ == '__main__':
    main()
