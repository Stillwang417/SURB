#!/usr/bin/env python3
"""Image guardrail, E1/E2 (validation only, aggregates only).

The glasses give an image-only BI-RADS distribution p_g(y|x). A conformal set S(x) is a contiguous ordinal interval, grown
from the mode towards the more probable neighbour; it is calibrated so that P(Y in S(X)) >= 1 - alpha whatever the record
says. A context-aware model, the trust-all fusion of eyes_fuse.py (glasses x metadata model), may only choose inside S(x):
y = argmin_{y in S} E_pc[(y - k)^2]. E2 adds a lock: if p_g(>=4a|x) >= tau the lower edge is raised to 4a, with tau set by
conformal risk control so that the worst-case miss risk P(Y >= 4a and lower edge <= 3) <= delta for any record.

Split mode: patient-grouped random splits of the validation set (E1 halves: calibrate / evaluate; E2 thirds: alpha / tau /
evaluate), R repetitions. CF mode: for the cross-fitted glasses g_cf0-4, calibrate on each fold model's held-out training
fold and evaluate that model on the whole validation set. Kappa is quadratic-weighted over the six classes 2, 3, 4a, 4b, 4c,
5 (checked against esd_lib.metrics on the full validation set). Usage: eyes_guard.py [--reps R] DIR [DIR ...]"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_lib as X
import esd_gpu as GG
from esd_lc import meta_ab
from esd_ef import split_prompt
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BI = ['2', '3', '4a', '4b', '4c', '5']
E_DIR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes'))
POS = np.arange(6)
COST = (POS[:, None] - POS[None, :]).astype(float) ** 2
SUSP = 2


def feats(meta):
    ab = meta_ab(meta); age = re.search(r'年龄[：:]\s*(\d+)', meta or ''); side = re.search(r'(左|右)乳', meta or '')
    return [math.log(ab[0] * ab[1]) if ab else 0.0, math.log(ab[0] / ab[1]) if ab else 0.0, float(bool(ab)),
            (float(age.group(1)) - 45) / 12 if age else 0.0, float(bool(age)), float(bool(side and side.group(1) == '左')),
            float(bool(side and side.group(1) == '右'))], ab


def lab(r):
    b = str(X.parse(r['reference_report']).get('birads'))
    return None if b not in BI + ['6'] else min(BI.index(b) if b in BI else 5, 5)


def qwk(a, b):
    O = np.zeros((6, 6)); np.add.at(O, (a, b), 1)
    Wt = (POS[:, None] - POS[None, :]) ** 2 / 25.0
    Ex = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1.0 - (Wt * O).sum() / max((Wt * Ex).sum(), 1e-12)


def nested_scores(pg):
    """s[i, y] = probability mass of the smallest interval in the growth order that contains y."""
    n = len(pg); s = np.zeros((n, 6))
    for i in range(n):
        p = pg[i]; lo = hi = int(p.argmax()); m = p[lo]; s[i, lo] = m
        while lo > 0 or hi < 5:
            left = lo > 0 and (hi == 5 or p[lo - 1] >= p[hi + 1])
            if left:
                lo -= 1; m += p[lo]; s[i, lo] = m
            else:
                hi += 1; m += p[hi]; s[i, hi] = m
    return s


def conformal_q(scores, alpha):
    n = len(scores); k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def guard_sets(s, q, pg):
    ins = s <= q + 1e-12
    ins[np.arange(len(pg)), pg.argmax(1)] = True
    return ins


def decide(P, ins=None):
    c = P @ COST
    if ins is not None:
        c = np.where(ins, c, np.inf)
    return c.argmin(1)


def crc_tau(y, lo_cov, psusp, delta):
    """Largest tau with (n/(n+1)) * mean loss(tau) + 1/(n+1) <= delta; loss = Y >= 4a, unlocked, lower edge <= 3."""
    n = len(y); at_risk = (y >= SUSP) & (lo_cov < SUSP)
    best = 0.0
    for t in np.unique(np.concatenate([[0.0, 1.0 + 1e-9], psusp])):
        risk = np.mean(at_risk & (psusp < t))
        if n / (n + 1) * risk + 1 / (n + 1) <= delta:
            best = max(best, float(t))
    return best


class Ctx:
    def __init__(self):
        tr = [r for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')]
        self.va = [r for r in (json.loads(l) for l in open(__import__('os').environ.get('HO_MANIFEST', f'{T0.MAN}/val.jsonl'), encoding='utf-8') if l.strip()) if r.get('image_path')]
        self.tr = {str(r['sample_id']): r for r in tr}
        Xtr = np.array([feats(split_prompt(r['input_prompt'])[1])[0] for r in tr]); ytr = np.array([lab(r) for r in tr], dtype=object)
        ok = np.array([y is not None for y in ytr])
        self.sc = StandardScaler().fit(Xtr[ok]); self.mm = LogisticRegression(C=1.0, max_iter=5000).fit(self.sc.transform(Xtr[ok]), ytr[ok].astype(int))
        prior = np.bincount(ytr[ok].astype(int), minlength=6) + 1.0; self.prior = prior / prior.sum()
        la = [feats(split_prompt(r['input_prompt'])[1])[1] for r in tr]
        self.kde = gaussian_kde(np.array([math.log(a[0] * a[1]) for a in la if a]))
        self.swp = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open(__import__('os').environ.get('HO_MOTIV', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')) + '/val_swap.jsonl', encoding='utf-8') if l.strip()}

    def pm(self, meta):
        f, ab = feats(meta)
        return np.clip(self.mm.predict_proba(self.sc.transform(np.array([f])))[0], 1e-6, 1), ab

    def meta(self, r, cond):
        if cond == 'own':
            return split_prompt(r['input_prompt'])[1]
        p = self.swp.get(str(r['sample_id']), ''); m = GG.META_RE.search(p)
        return m.group(0) if m else ''


def load_val(ctx, gd):
    P = {str(q['sid']): q for q in (json.loads(l) for l in open((Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout/glasses')) / Path(gd).name.replace('glasses_', '') / (__import__('os').environ['HO_GLASSES_SPLIT'] + '_probs.jsonl')) if __import__('os').environ.get('HO_GLASSES_SPLIT') else (gd / 'val_probs.jsonl'), encoding='utf-8') if l.strip())}
    rows = [r for r in ctx.va if str(r['sample_id']) in P and lab(r) is not None]
    D = {'sid': [str(r['sample_id']) for r in rows], 'y': np.array([lab(r) for r in rows]),
         'pid': np.array([str(P[str(r['sample_id'])].get('pid') or r.get('patient_id') or r['sample_id']) for r in rows]),
         'pg': np.array([np.clip(np.asarray(P[str(r['sample_id'])]['probs']['birads'], float), 1e-6, 1) for r in rows])}
    D['pg'] /= D['pg'].sum(1, keepdims=True)
    for cond in ('own', 'swap'):
        pcs, mix = [], []
        for r, pg in zip(rows, D['pg']):
            q = P[str(r['sample_id'])]; pm, ab = ctx.pm(ctx.meta(r, cond))
            pc = pg * pm / ctx.prior; pc /= pc.sum(); pcs.append(pc)
            if ab:
                a = math.log(ab[0] * ab[1]); sd = q['size_sd']
                lr = -0.5 * (a - q['size_mu']) ** 2 / sd ** 2 - math.log(sd * math.sqrt(2 * math.pi)) - math.log(max(ctx.kde(a)[0], 1e-12))
                z = max(-700.0, min(700.0, math.log(0.9 / 0.1) + lr)); pi = 1 / (1 + math.exp(-z))
            else:
                pi = 0.9
            mix.append(pi * pc + (1 - pi) * pg)
        D['pc_' + cond] = np.array(pcs); D['mix_' + cond] = np.array(mix)
    D['s'] = nested_scores(D['pg'])
    return D, rows


def scores_of(y, d_own, d_swap, idx):
    yy = y[idx]; o = d_own[idx]; w = d_swap[idx]
    sens = lambda d: float(np.mean(d[yy >= SUSP] >= SUSP)) if (yy >= SUSP).any() else float('nan')
    spec = lambda d: float(np.mean(d[yy < SUSP] < SUSP)) if (yy < SUSP).any() else float('nan')
    return [qwk(yy, o), qwk(yy, w), sens(o), sens(w), spec(o), spec(w), float(np.mean(o != w))]


def patient_split(pid, rng, parts):
    u = np.unique(pid); rng.shuffle(u); cut = np.array_split(u, parts)
    return [np.where(np.isin(pid, c))[0] for c in cut]


def fmt(name, M):
    m = np.nanmean(np.array(M), 0)
    return (f"{name}: kappa own {m[0]:.3f} swap {m[1]:.3f} | sens4a own {m[2]:.2f} swap {m[3]:.2f} | spec own {m[4]:.2f} swap {m[5]:.2f}"
            f" | flips {100 * m[6]:.1f}%")


def run_split(ctx, gd, reps):
    D, rows = load_val(ctx, gd); y = D['y']; rng = np.random.default_rng(20261018)
    d_img = decide(D['pg']); d = {c: decide(D['pc_' + c]) for c in ('own', 'swap')}; dm = {c: decide(D['mix_' + c]) for c in ('own', 'swap')}
    allidx = np.arange(len(y))
    full = scores_of(y, d['own'], d['swap'], allidx)
    gen = {sid: dict(X.parse(r['reference_report']), birads=BI[int(k)]) for sid, r, k in zip(D['sid'], rows, d['own'])}
    ref = {sid: X.parse(r['reference_report']) for sid, r in zip(D['sid'], rows)}
    kx = X.metrics({i: (gen[i], ref[i]) for i in D['sid']}, D['sid'])['kappa']
    print(f"[guard {gd.name}] n {len(y)} patients {len(np.unique(D['pid']))} | full-val check: trust-all own kappa {full[0]:.3f}"
          f" (esd_lib {kx:.3f}) swap {full[1]:.3f} | image only {qwk(y, d_img):.3f}", flush=True)
    acc = {k: [] for k in ('img', 'trust', 'igca')}; G = {}; GI = {}; L = {}
    for rep in range(reps):
        cal, ev = patient_split(D['pid'], rng, 2)
        acc['img'].append(scores_of(y, d_img, d_img, ev)); acc['trust'].append(scores_of(y, d['own'], d['swap'], ev))
        acc['igca'].append(scores_of(y, dm['own'], dm['swap'], ev))
        for alpha in (0.05, 0.1, 0.2, 0.3):
            q = conformal_q(D['s'][cal, y[cal]], alpha); ins = guard_sets(D['s'][ev], q, D['pg'][ev])
            go = decide(D['pc_own'][ev], ins); gs = decide(D['pc_swap'][ev], ins); yy = y[ev]
            lo = np.argmax(ins, 1)
            GI.setdefault(alpha, []).append(scores_of(yy, decide(D['mix_own'][ev], ins), decide(D['mix_swap'][ev], ins), np.arange(len(ev))))
            G.setdefault(alpha, []).append(scores_of(yy, go, gs, np.arange(len(ev))) + [
                float(np.mean(ins[np.arange(len(ev)), yy])), float(np.mean(ins.sum(1))), float(np.mean(ins.sum(1) == 1)),
                float(np.mean((yy >= SUSP) & (lo < SUSP))), float(np.mean((yy >= SUSP) & (lo >= SUSP)) / max(np.mean(yy >= SUSP), 1e-9))])
        a_idx, t_idx, e_idx = patient_split(D['pid'], rng, 3)
        q = conformal_q(D['s'][a_idx, y[a_idx]], 0.1)
        for delta in (0.05, 0.1):
            ins_t = guard_sets(D['s'][t_idx], q, D['pg'][t_idx]); lo_t = np.argmax(ins_t, 1)
            tau = crc_tau(y[t_idx], lo_t, D['pg'][t_idx, SUSP:].sum(1), delta)
            ins = guard_sets(D['s'][e_idx], q, D['pg'][e_idx]); lock = D['pg'][e_idx, SUSP:].sum(1) >= tau
            ins[lock, :SUSP] = False
            empty = ~ins.any(1); ins[empty, SUSP] = True
            go = decide(D['pc_own'][e_idx], ins); gs = decide(D['pc_swap'][e_idx], ins); yy = y[e_idx]; lo = np.argmax(ins, 1)
            L.setdefault(delta, []).append(scores_of(yy, go, gs, np.arange(len(e_idx))) + [
                float(np.mean(ins[np.arange(len(e_idx)), yy])), float(np.mean(ins.sum(1))), float(np.mean(lock)),
                float(np.mean((yy >= SUSP) & (lo < SUSP))), tau])
    for k, name in (('img', 'image only'), ('trust', 'trust-all (no guardrail)'), ('igca', 'IGCA p_err 0.1')):
        print(f"[guard {gd.name}] split x{reps} {fmt(name, acc[k])}", flush=True)
    for alpha, M in G.items():
        m = np.nanmean(np.array(M), 0)
        print(f"[guard {gd.name}] split x{reps} {fmt(f'guardrail alpha {alpha}', M)} | coverage {m[7]:.3f} size {m[8]:.2f}"
              f" singleton {100 * m[9]:.0f}% | worst-case miss {100 * m[10]:.1f}% of cases | suspicious locked {100 * m[11]:.0f}%", flush=True)
    for alpha, M in GI.items():
        print(f"[guard {gd.name}] split x{reps} {fmt(f'guardrail alpha {alpha} + IGCA selector', M)}", flush=True)
    for delta, M in L.items():
        m = np.nanmean(np.array(M), 0)
        print(f"[guard {gd.name}] thirds x{reps} {fmt(f'guardrail 0.1 + lock delta {delta}', M)} | coverage {m[7]:.3f} size {m[8]:.2f}"
              f" locked {100 * m[9]:.0f}% | worst-case miss {100 * m[10]:.1f}% of cases | tau {m[11]:.2f}", flush=True)


def run_cf(ctx):
    dirs = [E_DIR / f'glasses_g_cf{k}' for k in range(5)]
    if not all((d / 'trainfold_probs.jsonl').exists() and (d / 'val_probs.jsonl').exists() for d in dirs):
        print('[guard cf] skipped: cross-fitted outputs missing', flush=True); return
    R = {a: [] for a in (0.05, 0.1, 0.2)}
    for d in dirs:
        T = [json.loads(l) for l in open(d / 'trainfold_probs.jsonl', encoding='utf-8') if l.strip()]
        T = [q for q in T if str(q['sid']) in ctx.tr and lab(ctx.tr[str(q['sid'])]) is not None]
        pgt = np.array([np.clip(np.asarray(q['probs']['birads'], float), 1e-6, 1) for q in T]); pgt /= pgt.sum(1, keepdims=True)
        yt = np.array([lab(ctx.tr[str(q['sid'])]) for q in T]); st = nested_scores(pgt)
        D, _ = load_val(ctx, d); y = D['y']
        for alpha in R:
            q = conformal_q(st[np.arange(len(yt)), yt], alpha); ins = guard_sets(D['s'], q, D['pg'])
            go = decide(D['pc_own'], ins); gs = decide(D['pc_swap'], ins)
            R[alpha].append(scores_of(y, go, gs, np.arange(len(y))) + [float(np.mean(ins[np.arange(len(y)), y])), float(np.mean(ins.sum(1))),
                                                                     float(np.mean(ins.sum(1) == 1)), len(yt)]
                            + scores_of(y, decide(D['pc_own']), decide(D['pc_swap']), np.arange(len(y)))[:2] + [qwk(y, decide(D['pg']))])
    for alpha, M in R.items():
        m = np.nanmean(np.array(M), 0)
        print(f"[guard cf5] calibrated on held-out training folds (n~{m[10]:.0f}), full validation | {fmt(f'guardrail alpha {alpha}', M)}"
              f" | coverage {m[7]:.3f} size {m[8]:.2f} singleton {100 * m[9]:.0f}% | same models trust-all own {m[11]:.3f} swap {m[12]:.3f}"
              f" image only {m[13]:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=200); ap.add_argument('dirs', nargs='*'); a = ap.parse_args()
    ctx = Ctx()
    for g in a.dirs:
        run_split(ctx, Path(g), a.reps)
    run_cf(ctx)


if __name__ == '__main__':
    main()
