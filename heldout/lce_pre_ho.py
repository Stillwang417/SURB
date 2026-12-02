#!/usr/bin/env python3
"""Chain pre-flight (validation only, aggregates only; CPU). Fixes, before the licensed chain is trained, the verifier's
operating point and the comparators, with the glasses the chain will use.

Glasses: the five cross-fitted g_cfb folds. Training rows: the fold model that held the row out (trainfold_probs). Validation
rows: the mean over the five fold models (BI-RADS probabilities, size_mu and size_sd averaged).
Verifier (IGCA): pi = sigmoid(logit(1 - p_err) + log N(a; size_mu, size_sd) - log e(a)), a = log recorded area, e = KDE of the
training records' log areas; verdict yes iff pi >= 0.5, na when the record has no size.
(1) verdict rates for p_err in {0.05, 0.1, 0.2, 0.5}: training rows under their own record and another patient's record;
    validation rows under each record condition of the motivating set.
(2) report-level IGCA comparator per condition (glasses x record-model fusion of eyes_fuse.py, decision = argmin expected
    quadratic cost), with image only and trust-all; quadratic-weighted kappa over 2/3/4a/4b/4c/5 (eyes_guard.qwk), 4a+
    sensitivity and specificity.
(3) guardrail: q from the pooled held-out training folds (nested interval scores), sets on the 5-fold-mean validation p_g;
    coverage, mean size, singletons; IGCA restricted to the set.
Usage: lce_pre.py"""
import json, math, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_guard_ho as EG
import esd_gpu as GG
from esd_ef import split_prompt
from esd_lc import meta_ab

E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))
import os as _os; _HS = _os.environ.get('HO_GLASSES_SPLIT', ''); _HO = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout/glasses'))   # held-out
MOTIV = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv'))
CONDS = ['none', 'swap', 'nometa', 'f_size', 'sc050', 'sc080', 'sc125', 'sc200', 'agep20', 'agem20']
PERRS = (0.05, 0.1, 0.2, 0.5)


def load_glasses():
    """sid -> {pg, size_mu, size_sd}: training rows from their held-out fold, validation rows averaged over the five folds"""
    tf, vv = {}, {}
    for k in range(5):
        d = E_DIR / f'glasses_g_cfb{k}'
        for l in open(d / 'trainfold_probs.jsonl', encoding='utf-8'):
            if l.strip():
                q = json.loads(l); tf[str(q['sid'])] = q
        for l in open((_HO / f'g_cfb{k}' / f'{_HS}_probs.jsonl') if _HS else (d / 'val_probs.jsonl'), encoding='utf-8'):
            if l.strip():
                q = json.loads(l); vv.setdefault(str(q['sid']), []).append(q)
    norm = lambda p: np.clip(np.asarray(p, float), 1e-6, 1) / np.clip(np.asarray(p, float), 1e-6, 1).sum()
    tr = {s: {'pg': norm(q['probs']['birads']), 'size_mu': float(q['size_mu']), 'size_sd': float(q['size_sd'])} for s, q in tf.items()}
    va = {s: {'pg': norm(np.mean([np.asarray(q['probs']['birads'], float) for q in L], 0)), 'size_mu': float(np.mean([q['size_mu'] for q in L])),
              'size_sd': float(np.mean([q['size_sd'] for q in L]))} for s, L in vv.items()}
    return tr, va


def pi_of(q, meta, kde, p_err):
    """IGCA posterior that the recorded size belongs to this image; None when the record carries no size"""
    ab = meta_ab(meta)
    if not ab:
        return None
    a = math.log(ab[0] * ab[1]); sd = q['size_sd']
    lr = -0.5 * (a - q['size_mu']) ** 2 / sd ** 2 - math.log(sd * math.sqrt(2 * math.pi)) - math.log(max(kde(a)[0], 1e-12))
    z = max(-700.0, min(700.0, math.log((1 - p_err) / p_err) + lr))
    return 1 / (1 + math.exp(-z))


def rates(pis):
    n = len(pis); na = sum(p is None for p in pis); yes = sum(p is not None and p >= 0.5 for p in pis)
    return f'yes {100 * yes / n:.1f}% no {100 * (n - na - yes) / n:.1f}% na {100 * na / n:.1f}%'


def meta_of_prompt(p):
    m = GG.META_RE.search(p or '')
    return m.group(0) if m else ''


def main():
    ctx = EG.Ctx(); gtr, gva = load_glasses()
    print(f'[lce_pre] glasses g_cfb0-4: training rows {len(gtr)}, validation rows {len(gva)}', flush=True)
    # (1a) training rows: own record and another patient's record (seeded)
    rng = random.Random(42); rows = [r for s, r in ctx.tr.items() if s in gtr]; metas = [split_prompt(r['input_prompt'])[1] for r in rows]
    pids = [str(r.get('patient_id')) for r in rows]; swap = []
    for i in range(len(rows)):
        j = rng.randrange(len(rows))
        while pids[j] == pids[i]:
            j = rng.randrange(len(rows))
        swap.append(metas[j])
    for p_err in PERRS:
        own = [pi_of(gtr[str(r['sample_id'])], m, ctx.kde, p_err) for r, m in zip(rows, metas)]
        sw = [pi_of(gtr[str(r['sample_id'])], m, ctx.kde, p_err) for r, m in zip(rows, swap)]
        print(f'[lce_pre] train p_err {p_err}: own {rates(own)} | other patient {rates(sw)}', flush=True)
    # (1b) validation rows under each record condition
    va = [r for r in ctx.va if str(r['sample_id']) in gva and EG.lab(r) is not None]; ids = [str(r['sample_id']) for r in va]
    y = np.array([EG.lab(r) for r in va]); pg = np.array([gva[s]['pg'] for s in ids])
    cm = {}
    for c in CONDS:
        recs = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open(MOTIV / f'val_{c}.jsonl', encoding='utf-8') if l.strip()}
        cm[c] = [meta_of_prompt(recs.get(s, '')) for s in ids]
    for p_err in PERRS:
        print(f'[lce_pre] val p_err {p_err}: ' + ' | '.join(f'{c} {rates([pi_of(gva[s], m, ctx.kde, p_err) for s, m in zip(ids, cm[c])])}' for c in CONDS), flush=True)
    # (2) report-level IGCA comparator and (3) guardrail
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    pgt = np.array([gtr[s]['pg'] for s, _ in T]); yt = np.array([EG.lab(r) for _, r in T]); st = EG.nested_scores(pgt)
    sv = EG.nested_scores(pg); sets = {}
    for alpha in (0.05, 0.1, 0.2):
        q = EG.conformal_q(st[np.arange(len(yt)), yt], alpha); ins = EG.guard_sets(sv, q, pg); sets[alpha] = ins
        print(f'[lce_pre] guardrail alpha {alpha}: q {q:.3f} (n cal {len(yt)}) coverage {np.mean(ins[np.arange(len(y)), y]):.3f} '
              f'mean size {np.mean(ins.sum(1)):.2f} singleton {100 * np.mean(ins.sum(1) == 1):.0f}%', flush=True)

    def score(pred):
        s4 = np.mean(pred[y >= 2] >= 2) if np.any(y >= 2) else float('nan'); sp = np.mean(pred[y < 2] < 2)
        return f'kappa {EG.qwk(y, pred):.3f} sens4a {s4:.3f} spec {sp:.3f}'
    own_pred = {}
    print(f'[lce_pre] image only (5-fold-mean glasses): {score(EG.decide(pg))} | argmax {score(pg.argmax(1))}', flush=True)
    for c in CONDS:
        pcs, mixes = [], {p: [] for p in PERRS}
        for s, m, p in zip(ids, cm[c], pg):
            pm, _ = ctx.pm(m); pc = p * pm / ctx.prior; pc /= pc.sum(); pcs.append(pc)
            for p_err in PERRS:
                pi = pi_of(gva[s], m, ctx.kde, p_err); pi = (1 - p_err) if pi is None else pi
                mixes[p_err].append(pi * pc + (1 - pi) * p)
        pcs = np.array(pcs); line = f'[lce_pre] {c:7s} trust-all {score(EG.decide(pcs))}'
        for p_err in (0.1, 0.2):
            P = np.array(mixes[p_err]); pr = EG.decide(P); line += f' | IGCA p_err {p_err} {score(pr)}'
            if c == 'none':
                own_pred[p_err] = pr
            else:
                line += f' flips {100 * np.mean(pr != own_pred[p_err]):.1f}%'
            pr_g = EG.decide(P, sets[0.1]); line += f' | +guardrail(0.1) {score(pr_g)}'
        print(line, flush=True)


if __name__ == '__main__':
    main()
