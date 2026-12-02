"""ESD fusion: discounted Dempster combination of the report LM's slot opinion with the lesion-anchored image experts
and the metadata expert, decision with class offsets, report rewriting. Development runs on the validation split only
(patient-grouped cross-validation); the test split is scored once, by esd_final.py, after the method is frozen."""
import json, sys
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X

EXPERTS = ['llm', 'roi15', 'roi3', 'frame', 'meta']


def exp_classes(slot):
    if slot == 'birads':
        return X.BI
    return X.EXP_VOCAB[slot]


def birads_alpha(al):
    """experts vocab [2,3,4,4a,4b,4c,5,6] -> [2,3,4a,4b,4c,5] by Dirichlet aggregation (4 into 4a, 6 into 5)"""
    a = np.asarray(al, float)
    return np.array([a[0], a[1], a[2] + a[3], a[4], a[5], a[6] + a[7]])


def q_to_expert(slot, q):
    """report-label distribution -> expert label space"""
    if slot == 'birads':
        return np.asarray(q, float)
    cls = exp_classes(slot); v = np.zeros(len(cls))
    for lab, p in zip(X.REPORT_LABELS[slot], q):
        v[cls.index(X.to_expert_label(slot, lab))] += p
    return v / v.sum()


def build_rows(seed, llm_cond, exp_sets, text_cond, tm, vacuous_roi=False):
    """One row per case: LLM opinion (from llm_cond), expert alphas, reference labels, the text that is rewritten
    (text_cond decode) and the patient id. exp_sets: list of (expert npz name, which experts to take from it)."""
    tf = X.load_tf(seed, llm_cond); recs_llm = X.load_recs(seed, llm_cond); recs_txt = X.load_recs(seed, text_cond)
    E = {}
    for name, which in exp_sets:
        ex, _ = X.load_experts(name)
        E[name] = (ex, which)
    rows = []
    for sid, r in recs_txt.items():
        if sid not in tf or sid not in recs_llm:
            continue
        q, _ = X.llm_opinion(tf[sid], recs_llm[sid]['generated_report'], tm)
        al = {}
        for name, (ex, which) in E.items():
            src = ex.get(sid) if sid in ex else (next(iter(ex.values())) if which != ['meta'] and len(ex) else None)
            if src is None:
                continue
            for slot, d in src.items():
                for m in which:
                    if m in d:
                        al.setdefault(slot, {})[m] = d[m]
        ref = X.parse(r.get('reference_report'))
        rows.append({'sid': sid, 'pid': str(r.get('patient_id')), 'q': q, 'al': al, 'ref': ref,
                     'text': r['generated_report'], 'vacuous_roi': vacuous_roi})
    return rows


def prep(slot, rows, experts):
    """constant tensors for one slot: LLM q in expert space (N,K) with a presence mask, and each expert's alpha (N,K)"""
    K = len(exp_classes(slot)); N = len(rows)
    Q = torch.full((N, K), 1.0 / K, dtype=torch.float64); has_q = torch.zeros(N, 1, dtype=torch.float64)
    A = {}
    for i, r in enumerate(rows):
        q = r['q'].get(slot)
        if q is not None:
            Q[i] = torch.tensor(q_to_expert(slot, q)); has_q[i] = 1.0
    for m in experts:
        if m == 'llm':
            continue
        T = torch.ones((N, K), dtype=torch.float64)
        for i, r in enumerate(rows):
            v = r['al'].get(slot, {}).get(m)
            if v is not None and not (r.get('vacuous_roi') and m in ('roi15', 'roi3')):
                T[i] = torch.tensor(birads_alpha(v) if slot == 'birads' else v)
        A[m] = T
    return {'Q': Q, 'has_q': has_q, 'A': A, 'K': K}


class Fusion(torch.nn.Module):
    """contextual=True: class-wise discounting (one reliability per expert, slot and class; Mercier et al. 2008).
    The metadata bound of Proposition 1 holds for any discounted metadata opinion, with rho its discounted belief mass."""
    def __init__(self, slots, experts=EXPERTS, contextual=False, rho_max=1.0):
        super().__init__()
        self.rho_max = rho_max
        self.slots, self.experts = slots, experts
        self.ctx = set(slots) if contextual is True else set(contextual or ())
        self.log_lam = torch.nn.Parameter(torch.full((len(slots),), np.log(10.0), dtype=torch.float64))
        kmax = max(len(exp_classes(s)) for s in slots)
        self.r_logit = torch.nn.Parameter(torch.full((len(slots), len(experts), kmax), 1.5, dtype=torch.float64))

    def fuse_prepped(self, si, P):
        K = P['K']; b = u = None
        for mi, m in enumerate(self.experts):
            if m == 'llm':
                al = 1.0 + P['has_q'] * torch.exp(self.log_lam[si]) * P['Q']
            else:
                al = P['A'][m]
            S = al.sum(-1, keepdim=True); bm = (al - 1) / S
            r_ = torch.sigmoid(self.r_logit[si, mi, :K] if self.slots[si] in self.ctx else self.r_logit[si, mi, :1])
            if m == 'meta':
                r_ = self.rho_max * r_          # metadata influence budget: rho = sum_k r_k beta_k <= rho_max
            if m == 'meta':
                r_ = self.rho_max * r_
            bm = r_ * bm; um = 1 - bm.sum(-1, keepdim=True)
            if b is None:
                b, u = bm, um
            else:
                C = (b.unsqueeze(2) * bm.unsqueeze(1)).sum((1, 2)) - (b * bm).sum(1)
                C = C.unsqueeze(1).clamp(max=0.999)
                b, u = (b * bm + b * um + bm * u) / (1 - C), (u * um) / (1 - C)
        return b + u / K, u

    def fuse(self, si, slot, rows):
        return self.fuse_prepped(si, prep(slot, rows, self.experts))


def ref_index(slot, row):
    lab = row['ref'].get(slot)
    if lab is None:
        return None
    if slot == 'birads':
        return X.BI.index(lab) if lab in X.BI else (X.BI.index('5') if lab == '6' else None)
    e = X.to_expert_label(slot, lab)
    cls = exp_classes(slot)
    return cls.index(e) if e in cls else None


def fit(model, rows, steps=300, lr=0.05, cw_power=0.5):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = []
    for si, slot in enumerate(model.slots):
        idx = [i for i, r in enumerate(rows) if ref_index(slot, r) is not None]
        y = torch.tensor([ref_index(slot, rows[i]) for i in idx])
        K = len(exp_classes(slot)); cnt = torch.bincount(y, minlength=K).double().clamp(min=1)
        w = cnt ** (-cw_power); w = w / (w[y].mean())
        data.append((si, prep(slot, [rows[i] for i in idx], model.experts), y, w))
    for _ in range(steps):
        opt.zero_grad(); loss = 0.0
        for si, P, y, w in data:
            p, _ = model.fuse_prepped(si, P)
            loss = loss + (w[y] * -torch.log(p[torch.arange(len(y)), y].clamp_min(1e-9))).mean()
        loss = loss + 1e-3 * (model.r_logit ** 2).sum()
        loss.backward(); opt.step()
    return model


def macro_f1_idx(y, yhat, K):
    return X.RV.f1s([str(a) for a in y], [str(b) for b in yhat])


def to_report(slot, k, row):
    """expert-space class index -> report label (echo 'other' resolved by the LLM among the other words)"""
    if slot == 'birads':
        return X.BI[k]
    e = exp_classes(slot)[k]
    if slot == 'echo' and e == '\u5176\u4ed6\u56de\u58f0':
        q = row['q'].get('echo'); others = [w for w in X.ECHO_WORDS if X.to_expert_label('echo', w) == e]
        return max(others, key=lambda w: q[X.ECHO_WORDS.index(w)]) if q is not None else '\u7b49\u56de\u58f0'
    if slot == 'vascularity':
        return '\u6709' if e == '\u53ef\u89c1\u8840\u6d41\u4fe1\u53f7' else '\u65e0'
    return e


def report_score(slot, refs, preds):
    """the paper's per-slot objective in report-label space: union-label macro-F1, or quadratic kappa for BI-RADS"""
    if slot == 'birads':
        return X.kappa([(X.ORD.index(a), X.ORD.index(b)) for a, b in zip(refs, preds) if a in X.ORD and b in X.ORD])
    return X.RV.f1s(refs, [b if b is not None else '__missing__' for b in preds])


def birads_mean_decision(p, shift=0.0):
    """expected ordinal index over [2,3,4a,4b,4c,5], shifted, rounded: the decision that targets quadratic kappa"""
    idx = (p * np.arange(p.shape[1])).sum(1) + shift
    return np.clip(np.floor(idx + 0.5), 0, p.shape[1] - 1).astype(int)


def tune_offsets(P, rows, slot, mode='offsets', grid=np.linspace(-2, 2, 17), iters=2, prior=None):
    """decision parameters fitted on training rows with the report-space objective.
    mode: 'none' (argmax), 'offsets' (class offsets on log p, coordinate ascent), 'mean' (BI-RADS expected index + shift)"""
    refs = [r['ref'].get(slot) for r in rows]
    if slot == 'birads':
        refs = [a if a in X.ORD else None for a in refs]
    lp = np.log(np.clip(P, 1e-9, 1)); K = P.shape[1]

    def labels(kk):
        return [to_report(slot, int(k), r) for k, r in zip(kk, rows)]

    def score(par):
        if mode == 'mean':
            kk = birads_mean_decision(P, par)
        else:
            kk = (lp + par).argmax(1)
        pr = labels(kk); m = [i for i, a in enumerate(refs) if a]
        return report_score(slot, [refs[i] for i in m], [pr[i] for i in m])
    if mode == 'none':
        return np.zeros(K), score(np.zeros(K))
    if mode == 'prior':           # argmax log p - tau log prior: one parameter per slot
        lpr = np.log(prior); best, bs = np.zeros(K), score(np.zeros(K))
        for tau in np.linspace(0, 1.5, 16):
            sc = score(-tau * lpr)
            if sc > bs + 1e-9:
                best, bs = -tau * lpr, sc
        return best, bs
    if mode == 'keep':
        base = np.array([int(np.argmax(r['q']['birads'])) if r['q'].get('birads') is not None else int(np.argmax(P[i]))
                         for i, r in enumerate(rows)])
        lpk = np.log(np.clip(P, 1e-9, 1))

        def sc_keep(g):
            z = lpk.copy(); z[np.arange(len(base)), base] += g
            pr = labels(z.argmax(1)); m = [i for i, a in enumerate(refs) if a]
            return report_score(slot, [refs[i] for i in m], [pr[i] for i in m])
        best, bs = 50.0, sc_keep(50.0)
        for g in [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]:
            sc = sc_keep(g)
            if sc > bs + 1e-9:
                best, bs = g, sc
        return best, bs
    if mode == 'upgrade':
        base = np.array([int(np.argmax(r['q']['birads'])) if r['q'].get('birads') is not None else int(np.argmax(P[i]))
                         for i, r in enumerate(rows)])
        p4 = P[:, 2:].sum(1); hi = P[:, 2:].argmax(1) + 2

        def lab_up(t):
            return np.where((base < 2) & (p4 > t), hi, base)

        def sc_up(t):
            pr = labels(lab_up(t)); m = [i for i, a in enumerate(refs) if a]
            return report_score(slot, [refs[i] for i in m], [pr[i] for i in m])
        best, bs = 1.01, sc_up(1.01)
        for t in np.linspace(0.05, 0.95, 19):
            sc = sc_up(t)
            if sc > bs + 1e-9:
                best, bs = t, sc
        return best, bs
    if mode == 'mean':
        best, bs = 0.0, score(0.0)
        for g in np.linspace(-1, 1, 21):
            sc = score(g)
            if sc > bs + 1e-9:
                best, bs = g, sc
        return best, bs
    beta = np.zeros(K); best = score(beta)
    for _ in range(iters):
        for k in range(1, K):
            for g in grid:
                bt = beta.copy(); bt[k] = g; sc = score(bt)
                if sc > best + 1e-9:
                    best, beta = sc, bt
    return beta, best


def decide(model, rows, offsets, modes=None):
    out = [dict() for _ in rows]; U = [dict() for _ in rows]
    with torch.no_grad():
        for si, slot in enumerate(model.slots):
            p, u = model.fuse(si, slot, rows)
            p = p.numpy(); u = u.numpy()[:, 0]
            mode = (modes or {}).get(slot, 'offsets')
            if mode == 'mean':
                kk = birads_mean_decision(p, offsets.get(slot, 0.0))
            elif mode == 'keep':
                base = np.array([int(np.argmax(r['q']['birads'])) if r['q'].get('birads') is not None else int(np.argmax(p[i]))
                                 for i, r in enumerate(rows)])
                z = np.log(np.clip(p, 1e-9, 1)); z[np.arange(len(base)), base] += offsets.get(slot, 50.0); kk = z.argmax(1)
            elif mode == 'upgrade':
                base = np.array([int(np.argmax(r['q']['birads'])) if r['q'].get('birads') is not None else int(np.argmax(p[i]))
                                 for i, r in enumerate(rows)])
                kk = np.where((base < 2) & (p[:, 2:].sum(1) > offsets.get(slot, 1.01)), p[:, 2:].argmax(1) + 2, base)
            else:
                kk = (np.log(np.clip(p, 1e-9, 1)) + offsets.get(slot, 0)).argmax(1)
            for i, r in enumerate(rows):
                out[i][slot] = to_report(slot, int(kk[i]), r); U[i][slot] = float(u[i])
    return out, U


def fit_and_offsets(rows, experts=EXPERTS, slots=X.SLOTS, steps=300, cw_power=0.5, modes=None, contextual=False, rho_max=1.0):
    model = fit(Fusion(slots, experts, contextual, rho_max), rows, steps=steps, cw_power=cw_power)
    offsets = {}
    with torch.no_grad():
        for si, slot in enumerate(slots):
            idx = [i for i, r in enumerate(rows) if ref_index(slot, r) is not None]
            p, _ = model.fuse(si, slot, [rows[i] for i in idx])
            prior = np.bincount([ref_index(slot, rows[i]) for i in idx], minlength=p.shape[1]) + 1.0
            offsets[slot], _ = tune_offsets(p.numpy(), [rows[i] for i in idx], slot, mode=(modes or {}).get(slot, 'offsets'),
                                            prior=prior / prior.sum())
    return model, offsets


def group_folds(rows, k=5, seed=0):
    pats = sorted({r['pid'] for r in rows}); rng = np.random.default_rng(seed); rng.shuffle(pats)
    fold = {p: i % k for i, p in enumerate(pats)}
    return [fold[r['pid']] for r in rows]


def cv_predict(rows, experts=EXPERTS, k=5, steps=300, cw_power=0.5, modes=None, contextual=False, rho_max=1.0):
    f = group_folds(rows, k); labels = [None] * len(rows); unc = [None] * len(rows)
    for fo in range(k):
        tr = [r for r, g in zip(rows, f) if g != fo]; te_i = [i for i, g in enumerate(f) if g == fo]
        model, off = fit_and_offsets(tr, experts, steps=steps, cw_power=cw_power, modes=modes, contextual=contextual, rho_max=rho_max)
        lab, U = decide(model, [rows[i] for i in te_i], off, modes)
        for j, i in enumerate(te_i):
            labels[i], unc[i] = lab[j], U[j]
    return labels, unc


def evaluate_labels(rows, labels):
    P = {}
    for r, lab in zip(rows, labels):
        t = X.rewrite(r['text'], lab)
        P[r['sid']] = (X.parse(t), r['ref'])
    return X.metrics(P, sorted(P)), P


def evaluate_texts(rows):
    P = {r['sid']: (X.parse(r['text']), r['ref']) for r in rows}
    return X.metrics(P, sorted(P)), P
