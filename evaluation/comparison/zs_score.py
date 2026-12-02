#!/usr/bin/env python3
"""Comparison-table scorer (aggregates only; CPU). For each model and split, with the definitions of rb_metrics.py:
esd_lib kappa (parsed pairs) under the own record, no record, another patient's record and a blank frame; the parse rate;
4a+ sensitivity and specificity and descriptor macro-F1 with the own record; flips against the own record; TPR and excess
TPR (donor = the patient whose unique metadata block the swapped record carries) with a patient-clustered bootstrap CI; and
character-level BLEU-1/4, ROUGE-L and CIDEr-D of the own-record report against the reference report, with numbers replaced
by a placeholder in both.
Multi-seed models are averaged over seeds (inside every bootstrap replicate for the intervals).
Usage: zs_score.py SPLIT [MODEL ...]     SPLIT: val | test | primary | breast; MODEL: deployed, generator, zs:<name>, ft:<tag>"""
import json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
import esd_gpu as GG

V = Path(__import__('os').environ['SURB_ROOT']); TR = V / 'reveal_esd_train'; H = V / 'reveal_esd' / 'heldout'; MOTIV = V / 'reveal_esd' / 'out' / 'motiv'
OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_status'))
REF = {'val': MOTIV, 'test': H / 'test', 'primary': H / 'test_primary', 'breast': H / 'breast_lab'}
EV = {'val': 'eval', 'test': 'eval_test', 'primary': 'eval_test', 'breast': 'eval_breast'}
EVO = {'val': 'eval', 'test': 'eval_test', 'primary': 'eval_test_primary', 'breast': 'eval_breast_lab'}
SEEDS = ('s42', 's1337', 's2024'); CONDS = ('none', 'nometa', 'swap', 'metaonly'); LV = ['2', '3', '4a', '4b', '4c', '5']
REPS = 2000


def jl(p):
    p = Path(p)
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()} if p.exists() else {}


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def gen_file(model, split, seed, cond):
    if model == 'deployed':
        return (MOTIV if split == 'val' else REF[split]) / f'gen_{cond}_{seed}.jsonl'
    if model == 'generator':
        return TR / f'd256evcf3_{seed}' / EVO[split] / f'gen_{cond}.jsonl'
    kind, name = model.split(':', 1)
    if kind == 'zs':
        return TR / f'zs_{name}_s0' / EV[split] / f'gen_{cond}.jsonl'
    return TR / f'{name}_{seed}' / EV[split] / f'gen_{cond}.jsonl'   # xf3_job.sh writes eval, eval_test, eval_breast


def seeds_of(model):
    return ('s0',) if model.startswith('zs:') else SEEDS


# ---- character-level text metrics (one reference per case) ----
def toks(s):
    """characters; numbers (sizes, clock positions copied from the record) become one placeholder, and '#\u70b9' becomes '#'"""
    s = re.sub(r'\d+(?:\.\d+)?', '#', re.sub(r'\s+', '', s or '')).replace('#\u70b9', '#')
    return list(s)


def ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def bleu(hyps, refs, N=4):
    """corpus BLEU-1..N with the brevity penalty (Papineni et al.)"""
    out = []
    hl = sum(len(h) for h in hyps); rl = sum(len(r) for r in refs); bp = 1.0 if hl > rl else math.exp(1 - rl / max(hl, 1))
    logs = []
    for n in range(1, N + 1):
        m = sum(sum((ngrams(h, n) & ngrams(r, n)).values()) for h, r in zip(hyps, refs)); t = sum(max(len(h) - n + 1, 0) for h in hyps)
        logs.append(math.log(m / t) if m > 0 and t > 0 else -1e9)
        out.append(bp * math.exp(sum(logs) / n) if min(logs) > -1e8 else 0.0)
    return out


def rouge_l(h, r, beta=1.2):
    if not h or not r:
        return 0.0
    dp = [0] * (len(r) + 1)
    for a in h:
        prev = 0
        for j, b in enumerate(r, 1):
            cur = dp[j]; dp[j] = prev + 1 if a == b else max(dp[j], dp[j - 1]); prev = cur
    l = dp[-1]
    if l == 0:
        return 0.0
    p, rc = l / len(h), l / len(r)
    return (1 + beta ** 2) * p * rc / (rc + beta ** 2 * p)


def cider_d(hyps, refs, sigma=6.0):
    """CIDEr-D as in the coco-caption code: tf-idf n-grams (n = 1..4), clipped, Gaussian length penalty, x10"""
    N = len(refs); df = Counter()
    for r in refs:
        for n in range(1, 5):
            df.update(set(ngrams(r, n)))
    lref = math.log(float(N))

    def vec(t):
        v, norm = [], []
        for n in range(1, 5):
            g = ngrams(t, n); d = {k: c * (lref - math.log(max(1.0, df[k]))) for k, c in g.items()}
            v.append(d); norm.append(math.sqrt(sum(x * x for x in d.values())))
        return v, norm, len(t)
    scores = []
    for h, r in zip(hyps, refs):
        vh, nh, lh = vec(h); vr, nr, lr = vec(r); s = 0.0
        for n in range(4):
            val = sum(min(vh[n][k], vr[n][k]) * vr[n][k] for k in vh[n] if k in vr[n])
            if nh[n] and nr[n]:
                val /= nh[n] * nr[n]
            s += val * math.exp(-((lh - lr) ** 2) / (2 * sigma ** 2))
        scores.append(10.0 * s / 4)
    return float(np.mean(scores)) if scores else float('nan')


def main():
    split = sys.argv[1]; models = sys.argv[2:] or ['deployed', 'generator']
    ref_rows = jl(REF[split] / 'val_none.jsonl'); ids = sorted(ref_rows)
    ref = {i: X.parse(r['reference_report']) for i, r in ref_rows.items()}; y = {i: lv(ref[i].get('birads')) for i in ids}
    reftxt = {i: toks(r['reference_report']) for i, r in ref_rows.items()}
    meta = lambda p: (lambda m: m.group(0) if m else '')(GG.META_RE.search(p or ''))
    own = {}
    for i, r in ref_rows.items():
        own.setdefault(meta(r['prompt']), []).append(i)
    donor = {}
    for i, r in jl(REF[split] / 'val_swap.jsonl').items():
        c = [s for s in own.get(meta(r['prompt']), []) if s != i]
        if len(c) == 1:
            donor[i] = c[0]
    pid = {i: str(ref_rows[i].get('patient_id') or i) for i in ids}; up = sorted(set(pid.values())); rows_of = {}
    for i in ids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]
    res = {}
    for m in models:
        P = {}
        for s in seeds_of(m):
            for c in CONDS:
                g = jl(gen_file(m, split, s, c))
                if g:
                    P.setdefault(s, {})[c] = {i: X.parse(g[i].get('generated_report', '')) for i in ids if i in g}
                    if c == 'none':
                        P[s]['_txt'] = {i: toks(g[i].get('generated_report', '')) for i in ids if i in g}
        S = [s for s in P if 'none' in P[s]]
        if not S:
            print(f'[score {split}] {m}: no decodes', flush=True); continue
        cls = lambda s, c, i: lv(P[s][c][i].get('birads')) if i in P[s].get(c, {}) else -1

        def kappa(s, c):
            G = P[s].get(c)
            if not G:
                return float('nan')
            k = [i for i in ids if i in G]
            return X.metrics({i: (G[i], ref[i]) for i in k}, k)['kappa']

        def flips(s, c, sub):
            v = [cls(s, c, i) != cls(s, 'none', i) for i in sub if cls(s, c, i) >= 0 and cls(s, 'none', i) >= 0]
            return float(np.mean(v)) if v else float('nan')

        def tpr(s, sub, cond):
            v = [cls(s, cond, i) == y[donor[i]] for i in sub
                 if i in donor and y[i] >= 0 and y[donor[i]] >= 0 and y[donor[i]] != y[i] and i in P[s].get(cond, {})]
            return float(np.mean(v)) if v else float('nan')
        r = {'seeds': S}
        for c in CONDS:
            if all(c in P[s] for s in S):
                r[f'kappa_{c}'] = float(np.mean([kappa(s, c) for s in S]))
                r[f'parse_{c}'] = float(np.mean([np.mean([cls(s, c, i) >= 0 for i in ids if i in P[s][c]]) for s in S]))
                if c != 'none':
                    r[f'flips_{c}'] = 100 * float(np.mean([flips(s, c, ids) for s in S]))
        mm = [X.metrics({i: (P[s]['none'][i], ref[i]) for i in ids if i in P[s]['none']}, [i for i in ids if i in P[s]['none']]) for s in S]
        r['sens'] = 100 * float(np.nanmean([q['sens4a'] for q in mm])); r['desc'] = float(np.nanmean([q['desc'] for q in mm]))
        r['bi_f1'] = float(np.nanmean([q['bi_f1'] if q['bi_f1'] is not None else float('nan') for q in mm]))  # 11-06
        neg = [i for i in ids if 0 <= y[i] <= 1]
        r['spec'] = 100 * float(np.mean([np.mean([0 <= cls(s, 'none', i) <= 1 for i in neg if cls(s, 'none', i) >= 0]) for s in S])) if neg else float('nan')
        if all('swap' in P[s] and 'nometa' in P[s] for s in S):
            fa = lambda sub: np.nanmean([tpr(s, sub, 'swap') - tpr(s, sub, 'nometa') for s in S])
            bs = np.array([fa(b) for b in boots])
            r['excess'] = [100 * float(fa(ids)), 100 * float(np.nanpercentile(bs, 2.5)), 100 * float(np.nanpercentile(bs, 97.5))]
            r['tpr'] = 100 * float(np.nanmean([tpr(s, ids, 'swap') for s in S]))
        nl = []
        for s in S:
            k = [i for i in ids if i in P[s]['_txt']]
            hy, rf = [P[s]['_txt'][i] for i in k], [reftxt[i] for i in k]
            b = bleu(hy, rf); nl.append((b[0], b[3], float(np.mean([rouge_l(h, t) for h, t in zip(hy, rf)])), cider_d(hy, rf), b[1], b[2]))
        r['bleu1'], r['bleu4'], r['rougeL'], r['cider'] = [float(np.mean([t[j] for t in nl])) for j in range(4)]
        r['bleu2'], r['bleu3'] = [float(np.mean([t[j] for t in nl])) for j in (4, 5)]  # 11-06: stored, same bleu()
        res[m] = r
        ex = r.get('excess', [float('nan')] * 3)
        print(f"[score {split}] {m} ({len(S)} seed{'s' if len(S) > 1 else ''}) | parse {r.get('parse_none', float('nan')):.3f} | kappa own "
              f"{r.get('kappa_none', float('nan')):.3f} none {r.get('kappa_nometa', float('nan')):.3f} swap {r.get('kappa_swap', float('nan')):.3f} "
              f"blank {r.get('kappa_metaonly', float('nan')):.3f} | sens {r['sens']:.1f} spec {r['spec']:.1f} desc {r['desc']:.3f} | flips swap "
              f"{r.get('flips_swap', float('nan')):.1f} none {r.get('flips_nometa', float('nan')):.1f} | excess TPR {ex[0]:+.1f} [{ex[1]:+.1f}, {ex[2]:+.1f}] | "
              f"BLEU-1 {r['bleu1']:.3f} BLEU-4 {r['bleu4']:.3f} ROUGE-L {r['rougeL']:.3f} CIDEr {r['cider']:.3f}", flush=True)
    out = OUT / f'zs_score_{split}.json'
    old = json.load(open(out)) if out.exists() else {}
    old.update(res); json.dump(old, open(out, 'w'), indent=1)
    print(f'[score {split}] wrote {out.name}', flush=True)


if __name__ == '__main__':
    main()
