"""Bounded channel (BCH): the one fusion used both to train the report model (esd_train2.py) and to decode (esd_eval2.py).

Sources for each slot: the report model's slot opinion (alpha = 1 + lam * q; the model never sees the metadata), three
image experts (roi15, roi3: lesion crops; frame: whole frame) and the metadata expert (meta), all as cross-fitted
Dirichlet alphas. Expert opinions are discounted class-wise, b_k = r_k (alpha_k - 1) / S. For the metadata expert
r_k = cap_s * sigmoid(theta_k), so its belief mass rho = sum_k b_k <= cap_s and the metadata moves the fused slot
distribution by at most rho in total variation (Proposition 1). How the metadata opinion meets the image fusion (rule):
  ds    Dempster's rule (the method);
  fpoe  floored product: the image pignistic distribution times the factor 1 - rho + b_k, which lies in [1 - rho, 1]
        (Dempster's rule with the image opinion made Bayesian, i.e. its vacuity ignored);
  lin   linear pool (1 - rho) p_img + b (same additive bound, but no multiplicative bound).
BI-RADS is fused at the digit level [2, 3, 4, 5]. The 4 is split into 4a/4b/4c by an image-only fusion (the model's
sub-letter distribution after '4' and the image experts), so the bound holds for all six written categories.
meta_form 'belief' discounts the metadata expert's Dirichlet belief (alpha - 1) / S; 'mean' discounts its predictive mean
alpha / S, so rho = cap * sum_k sigmoid(theta_k) pbar_k can reach the cap even when the expert's evidence is weak (the bound
only needs rho <= cap). Parameters: cap per slot and lam per key are fixed; the expert trusts theta are fitted once on the training rows'
cross-fitted expert alphas without the report model (bch_fit.py) and then frozen for training and decoding.
"""
import json
import math
import numpy as np
import torch

IMG = ['roi15', 'roi3', 'frame']
EXPERTS = IMG + ['meta']
DIG = ['2', '3', '4', '5']
SUBL = ['a', 'b', 'c']
BI6 = ['2', '3', '4a', '4b', '4c', '5']
RULES = ('ds', 'fpoe', 'lin')


def bi_digits(a8):
    """experts' BI-RADS alphas [2,3,4,4a,4b,4c,5,6] (..., 8) -> digit alphas [2,3,4,5], summing evidence (alpha - 1)"""
    e = (a8 - 1.0).clamp_min(0.0)
    return torch.stack([e[..., 0], e[..., 1], e[..., 2] + e[..., 3] + e[..., 4] + e[..., 5], e[..., 6] + e[..., 7]], -1) + 1.0


def bi_sub(a8):
    """-> [4a,4b,4c] alphas; evidence for an unsubtyped 4 is split evenly"""
    e = (a8 - 1.0).clamp_min(0.0)
    return torch.stack([e[..., 3], e[..., 4], e[..., 5]], -1) + e[..., 2:3] / 3.0 + 1.0


def six_to_dig_sub(q6):
    """model distribution over [2,3,4a,4b,4c,5] (..., 6) -> digit distribution (..., 4) and 4a/4b/4c given 4 (..., 3)"""
    d4 = q6[..., 2:5].sum(-1, keepdim=True)
    dig = torch.cat([q6[..., 0:2], d4, q6[..., 5:6]], -1)
    sub = torch.where(d4 > 0, q6[..., 2:5] / d4.clamp_min(1e-12), torch.full_like(q6[..., 2:5], 1.0 / 3.0))
    return dig, sub


def opinion(alpha, r):
    S = alpha.sum(-1, keepdim=True)
    b = r * (alpha - 1.0) / S
    return b, 1.0 - b.sum(-1, keepdim=True)


def ds(b1, u1, b2, u2):
    """Dempster's rule for two subjective-logic opinions (..., K); returns belief, vacuity and conflict"""
    C = (b1.sum(-1, keepdim=True) * b2.sum(-1, keepdim=True) - (b1 * b2).sum(-1, keepdim=True)).clamp(max=0.999)
    return (b1 * b2 + b1 * u2 + b2 * u1) / (1 - C), (u1 * u2) / (1 - C), C


class Channel:
    def __init__(self, params):
        if isinstance(params, str):
            params = json.load(open(params, encoding='utf-8'))
        self.P = params
        self.rule, self.cap, self.lam, self.theta = params['rule'], params['cap'], params['lam'], params['theta']
        self.meta_form = params.get('meta_form', 'belief')
        self.experts = list(params.get('experts', EXPERTS))           # which experts the channel uses (stage 2: ['meta'])
        assert self.rule in RULES and self.meta_form in ('belief', 'mean'), (self.rule, self.meta_form)

    def slot_of(self, key):
        return 'birads' if key.startswith('birads') else key

    def trust(self, m, key, K, like):
        th = torch.as_tensor(self.theta[m][key][:K], dtype=like.dtype, device=like.device)
        r = torch.sigmoid(th)
        return r * self.cap[self.slot_of(key)] if m == 'meta' else r

    def fuse(self, key, q, A, use_meta=True, has_q=None):
        """key: a descriptor slot, 'birads' (digits) or 'birads_sub'. q: model distribution (..., K) or None.
        A: {expert: alphas (..., K)} already in this key's class space. has_q (..., 1): 0 where the model gave no opinion.
        Returns p (fused), p_img (no metadata), u_img, rho (effective metadata mass), chi (image-metadata conflict)."""
        like = q if q is not None else next(iter(A.values()))
        K = like.shape[-1]
        b = u = None
        if q is not None:
            lam = self.lam[key] if has_q is None else self.lam[key] * has_q
            b, u = opinion(1.0 + lam * q, torch.ones(K, dtype=like.dtype, device=like.device))
        for m in IMG:
            if m in A and m in self.experts:
                bm, um = opinion(A[m], self.trust(m, key, K, like))
                if b is None:
                    b, u = bm, um
                else:
                    b, u, _ = ds(b, u, bm, um)
        if b is None:                     # no image-side source (metadata-only fit): a vacuous image opinion
            b = torch.zeros_like(like); u = torch.ones_like(like[..., :1])
        p_img = b + u / K
        zero = torch.zeros_like(u)
        out = {'p_img': p_img, 'u_img': u, 'rho': zero, 'chi': zero, 'p': p_img}
        if not use_meta or key == 'birads_sub' or 'meta' not in A or 'meta' not in self.experts:
            return out
        r = self.trust('meta', key, K, like)
        if self.meta_form == 'mean':
            bm = r * A['meta'] / A['meta'].sum(-1, keepdim=True); um = 1.0 - bm.sum(-1, keepdim=True)
        else:
            bm, um = opinion(A['meta'], r)
        rho = bm.sum(-1, keepdim=True)
        if self.rule == 'ds':
            bf, uf, C = ds(b, u, bm, um)
            p = bf + uf / K
        elif self.rule == 'fpoe':
            w = p_img * (1.0 - rho + bm)
            p = w / w.sum(-1, keepdim=True)
            C = rho - (p_img * bm).sum(-1, keepdim=True)
        else:
            p = (1.0 - rho) * p_img + bm
            C = zero
        out.update(p=p, rho=rho, chi=C)
        return out

    def fuse_birads(self, q_dig, q_sub, A8, use_meta=True, has_q=None, has_q_sub='same'):
        """digit-level fusion with the metadata, image-only split of 4; returns the six-class p and p_img plus parts.
        has_q_sub: the sub-letter opinion's weight ('same' = has_q; None = the fixed lam)"""
        d = self.fuse('birads', q_dig, {m: bi_digits(a) for m, a in A8.items()}, use_meta, has_q)
        hs = has_q if isinstance(has_q_sub, str) else has_q_sub
        s = self.fuse('birads_sub', q_sub, {m: bi_sub(a) for m, a in A8.items() if m in IMG}, False, hs)
        six = lambda pd: torch.cat([pd[..., 0:2], pd[..., 2:3] * s['p'], pd[..., 3:4]], -1)
        return {'p': six(d['p']), 'p_img': six(d['p_img']), 'u_img': d['u_img'], 'rho': d['rho'], 'chi': d['chi'],
                'dig': d, 'sub': s}


def eps_bound(rule, cap, K):
    """multiplicative bound: p_m(k) / p_m'(k) in [exp(-eps), exp(eps)] for any two metadata m, m' (lin: none)"""
    if rule == 'lin':
        return float('inf')
    if rule == 'fpoe':
        return -2.0 * math.log(1.0 - cap)
    return 2.0 * math.log((1.0 + (K - 1) * cap) / (1.0 - cap))
