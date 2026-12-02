#!/usr/bin/env python3
"""Conditional probe v4 (10-28 evening, definition draft: the reading line A = a(X)). eyes_condprobe3.py plus the reading line.
Every prompt carries 影像自动读片..., the old system's descriptor text of the own frame, and every earlier counterfactual cell kept
the own line, so the generator's R_X|C so far was pixels-only (R^pix). This version adds
- generator cells: imgswapA (another frame together with that frame's line, own record) for R^img by swap, recordonly (blank
  frame, no line, own record) for R^img by removal, noauto (own frame and record, no line) and blanknometa (blank frame, own line,
  no record), with BI-RADS change rates against the own cell;
- an A-aware reference g_A: the same linear probes on [image features, record features, one-hot reading-line descriptors], with
  the record swap (own line kept), the pixel-only swap (other frame, own line: the analogue of the generator's imgswap cell) and
  the image swap with the donor's line (the analogue of imgswapA);
- the gate of definition (c) with the line among the inputs, I_V(X->Y|C,A) = H(Y|C,A) - H(Y|X,C,A), next to I_V(X->Y|C) and
  I_V(A->Y|X,C), and the line-only probe (sanity check: it should come near the size-permuted generator's 0.508 from the line);
- the generator's imgswapA cell split by whether the donor line differs from the own line.
Joint bootstrap as in v3 (patients and generator seeds resampled); one set of draws is shared by every quantity and both feature
sets. Validation only, aggregates only, CPU. Usage: eyes_condprobe4.py [--sets rel720,dep256] [--reps 1000]"""
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes_probe as EP
import esd_train as T0
import esd_lib as X
import esd_gpu as GG
from esd_s2 import img_path
from esd_ef import split_prompt
from eyes_condprobe import SETS, BI, meta_feats

MOTIV = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
SEEDS = ('s42', 's1337', 's2024')
CELLS = {'own': 'none', 'swap': 'swap', 'imgswap': 'imgswap', 'blank': 'metaonly', 'imgA': 'imgswapA', 'rec': 'recordonly',
         'noauto': 'noauto', 'aonly': 'blanknometa'}
DIFF = {'C': 'swap', 'Xpix': 'imgswap', 'Xblank': 'blank', 'Ximg': 'imgA', 'Xrm': 'rec', 'line': 'noauto'}
EV = re.compile('影像自动读片（[^）]*）：[^。]*。')


def first_line(s):
    m = EV.search(s or '')
    return m.group(0) if m else None


def a_tokens(line):
    """descriptor segments of one reading line (numbers and bracketed notes removed)"""
    if not line:
        return []
    body = line.split('：', 1)[1] if '：' in line else line
    segs = (re.sub(r'[（(][^）)]*[）)]|[0-9.%]+', '', s).strip() for s in re.split('[；;，,。]', body))
    return [s for s in segs if s]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default='rel720,dep256'); ap.add_argument('--reps', type=int, default=1000); a = ap.parse_args()
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import log_loss
    rows = {s: [r for r in (json.loads(l) for l in open(f'{T0.MAN}/{s}.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path') and Path(img_path(r['image_path'])).exists()] for s in ('train', 'val')}
    lab = {s: [EP.labels(X.parse(r['reference_report']))['birads'] for r in rows[s]] for s in rows}
    jl = lambda p: {str(q['sample_id']): q for q in (json.loads(l) for l in open(p, encoding='utf-8') if l.strip())}
    swp, isw = jl(f'{MOTIV}/val_swap.jsonl'), jl(f'{MOTIV}/val_imgswap.jsonl')
    getm = lambda p: (GG.META_RE.search(p).group(0) if GG.META_RE.search(p) else '')
    M = {'train': np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows['train']]),
         'val': np.array([meta_feats(split_prompt(r['input_prompt'])[1]) for r in rows['val']]),
         'valswap': np.array([meta_feats(getm(swp[str(r['sample_id'])]['prompt']) if str(r['sample_id']) in swp else '') for r in rows['val']])}
    # reading lines, looked up as mk_imgswapA.py did: validation lines from val_none, all others from train.jsonl
    line_of = {}
    for q in (json.loads(l) for l in open(f'{MOTIV}/val_none.jsonl', encoding='utf-8') if l.strip()):
        line_of[str(q['image_path'])] = first_line(q['prompt'])
    for r in (json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()):
        line_of.setdefault(str(r.get('image_path')), first_line(r.get('input_prompt', '')))
    L, src = {'train': [first_line(r['input_prompt']) for r in rows['train']], 'val': [], 'valdon': []}, Counter()
    for r in rows['val']:
        l = line_of.get(str(r['image_path']))
        if l:
            src['own line from val_none'] += 1
        else:
            l = first_line(r.get('input_prompt', '')); src['own line from input_prompt' if l else 'own line missing'] += 1
        L['val'].append(l)
        q = isw.get(str(r['sample_id'])); d = line_of.get(str(q['image_path'])) if q else None
        src['donor line found' if d else 'donor line missing'] += 1
        L['valdon'].append(d)
    cnt = Counter(t for l in L['train'] for t in set(a_tokens(l)))
    vocab = sorted(t for t, c in cnt.items() if c >= 5); vi = {t: j for j, t in enumerate(vocab)}

    def avec(l):
        v = np.zeros(len(vocab))
        for t in a_tokens(l):
            if t in vi:
                v[vi[t]] = 1.0
        return v
    A = {k: np.array([avec(l) for l in v]) for k, v in L.items()}
    print(f'[cond4] reading lines: train {sum(l is not None for l in L["train"])}/{len(L["train"])} | ' + ', '.join(f'{k} {v}' for k, v in sorted(src.items())) +
          f' | descriptor vocabulary {len(vocab)} (in >= 5 training lines); most frequent: ' + ', '.join(f'{t} {c}' for t, c in cnt.most_common(12)), flush=True)
    where = {}
    for s in ('train', 'val'):
        for k, r in enumerate(rows[s]):
            where.setdefault(str(r['image_path']), (s, k)); where.setdefault(str(img_path(r['image_path'])), (s, k))
    donor = []
    for r in rows['val']:
        q = isw.get(str(r['sample_id'])); donor.append(where.get(str(q['image_path'])) if q else None)
    n_found = sum(d is not None for d in donor)
    itr = np.array([i for i, y in enumerate(lab['train']) if y is not None]); iva = np.array([i for i, y in enumerate(lab['val']) if y is not None and donor[i] is not None])
    ytr = np.array([lab['train'][i] for i in itr]); yva = np.array([lab['val'][i] for i in iva])
    ref = [X.parse(r['reference_report']) for r in rows['val']]; pos = np.arange(6); cost = (pos[:, None] - pos[None, :]) ** 2
    pat = defaultdict(list)
    for i in iva:
        pat[str(rows['val'][i]['patient_id'])].append(i)
    P_ids = list(pat); IV = list(iva); pos_of = {i: k for k, i in enumerate(IV)}
    print(f'[cond4] val rows {len(rows["val"])}, labelled with a donor image found {len(iva)} ({n_found} donors found), patients {len(P_ids)}', flush=True)
    GEN = {(sd, c): {str(q['sample_id']): X.parse(q['generated_report']) for q in (json.loads(l) for l in open(f'{MOTIV}/gen_{f}_{sd}.jsonl', encoding='utf-8') if l.strip())}
           for sd in SEEDS for c, f in CELLS.items()}
    print('[cond4] generator rows per cell: ' + ' '.join(f'{c}/{sd} {len(GEN[(sd, c)])}' for c in CELLS for sd in SEEDS), flush=True)

    def kapg(sd, c, idxs):
        g = {}
        for k, i in enumerate(idxs):
            sid = str(rows['val'][i]['sample_id']); q = GEN[(sd, c)].get(sid)
            if q is not None:
                g[f'{sid}#{k}'] = (q, ref[i])
        return X.metrics(g, list(g))['kappa']

    def chg(sd, c, idxs):
        n = d = 0
        for i in idxs:
            sid = str(rows['val'][i]['sample_id']); q, o = GEN[(sd, c)].get(sid), GEN[(sd, 'own')].get(sid)
            if q is not None and o is not None:
                n += 1; d += q.get('birads') != o.get('birads')
        return d / max(n, 1)

    def fstats(seeds, idxs):
        """the generator's reliance on each intervention, each averaged over the given seeds (repeats allowed)"""
        kk = {sd: {c: kapg(sd, c, idxs) for c in CELLS} for sd in set(seeds)}
        out = {k: float(np.mean([kk[sd]['own'] - kk[sd][c] for sd in seeds])) for k, c in DIFF.items()}
        out['aonly'] = float(np.mean([kk[sd]['aonly'] for sd in seeds])); out['own'] = float(np.mean([kk[sd]['own'] for sd in seeds]))
        return out
    for sd in SEEDS:
        print(f'[cond4] generator {sd} kappa: ' + ' '.join(f'{c} {kapg(sd, c, IV):.3f}' for c in CELLS) +
              ' | BI-RADS changed vs own: ' + ' '.join(f'{c} {100 * chg(sd, c, IV):.1f}%' for c in CELLS if c != 'own'), flush=True)
    D1 = [i for i in IV if L['valdon'][i] is not None and L['valdon'][i] != L['val'][i]]; s1 = set(D1); D0 = [i for i in IV if i not in s1]
    for nm, sub in (('donor line differs', D1), ('donor line identical', D0)):
        print(f'[cond4] {nm} (n={len(sub)}): ' + ' | '.join(
            f'{c} ' + ' '.join(f'{kapg(sd, c, sub):.3f}' for sd in SEEDS) + f' (mean {np.mean([kapg(sd, c, sub) for sd in SEEDS]):.3f})' for c in ('own', 'imgswap', 'imgA')), flush=True)
    rng = np.random.default_rng(0)
    draws = [([i for p in rng.choice(P_ids, len(P_ids)) for i in pat[p]], [str(s) for s in rng.choice(SEEDS, len(SEEDS))]) for _ in range(a.reps)]
    F0 = fstats(SEEDS, IV); FB = [fstats(sds, idx) for idx, sds in draws]
    ci = lambda v: f'[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]'
    pp = lambda v: f'{np.mean(np.array(v) > 0):.3f}'
    fb = lambda k: [b[k] for b in FB]
    print(f'[cond4] generator, 3 seeds, joint bootstrap ({a.reps} reps; patients and seeds resampled): own {F0["own"]:.3f} | R_C|X {F0["C"]:+.3f} {ci(fb("C"))} | '
          f'R^pix other frame, own line {F0["Xpix"]:+.3f} {ci(fb("Xpix"))} | R^pix blank, own line {F0["Xblank"]:+.3f} {ci(fb("Xblank"))} | '
          f'R^img swap, other frame + its line {F0["Ximg"]:+.3f} {ci(fb("Ximg"))} | R^img removal, blank and no line {F0["Xrm"]:+.3f} {ci(fb("Xrm"))} | '
          f'line removed {F0["line"]:+.3f} {ci(fb("line"))} | line only (blank, no record) kappa {F0["aonly"]:.3f} {ci(fb("aonly"))}', flush=True)

    def kap(pred, idxs):
        g = {}
        for k, i in enumerate(idxs):
            sid = f"{rows['val'][i]['sample_id']}#{k}"; g[sid] = (dict(ref[i], birads=BI[pred[i]]), ref[i])
        return X.metrics(g, list(g))['kappa']

    RQ = lambda k: {'R_C(g)': k[('both', 'own')] - k[('both', 'swap')], 'R_X(g) other image': k[('both', 'own')] - k[('both', 'imgswap')],
                    'R_X(g) removal': k[('both', 'own')] - k[('meta', 'own')], 'R_C(gA)': k[('bothA', 'own')] - k[('bothA', 'swap')],
                    'R^pix(gA) other frame, own line': k[('bothA', 'own')] - k[('bothA', 'pix')],
                    'R^img(gA) other frame + its line': k[('bothA', 'own')] - k[('bothA', 'imgA')], 'R^img(gA) removal': k[('bothA', 'own')] - k[('meta', 'own')]}
    BQ = lambda r, f: {'B_C vs g': f['C'] - r['R_C(g)'], 'B_C vs gA': f['C'] - r['R_C(gA)'],
                       'B_X swap, A-aware (primary)': r['R^img(gA) other frame + its line'] - f['Ximg'],
                       'B_X pixels given the line (gA)': r['R^pix(gA) other frame, own line'] - f['Xpix'],
                       'B_X swap vs g': r['R_X(g) other image'] - f['Ximg'], 'B_X pixels vs g (v3)': r['R_X(g) other image'] - f['Xpix'],
                       'B_X removal vs g': r['R_X(g) removal'] - f['Xrm'], 'B_X removal vs gA': r['R^img(gA) removal'] - f['Xrm']}
    need = [('both', t) for t in ('own', 'swap', 'imgswap')] + [('bothA', t) for t in ('own', 'swap', 'pix', 'imgA')] + [('meta', 'own')]
    GN = ('I_V(X->Y|C)', 'I_V(X->Y|C,A)', 'I_V(A->Y|X,C)')
    for st in a.sets.split(','):
        F = {s: np.concatenate([dict(np.load(EP.OUT / f'probe_feats_{s}.npz'))[k] for k in SETS[st]], 1) for s in rows}
        sc = StandardScaler().fit(F['train'][itr]); pca = PCA(n_components=256, random_state=0).fit(sc.transform(F['train'][itr]))
        Z = {s: pca.transform(sc.transform(F[s])) / np.sqrt(256) for s in ('train', 'val')}
        Zd = np.zeros_like(Z['val'])
        for i, d in enumerate(donor):
            if d is not None:
                Zd[i] = Z[d[0]][d[1]] if d[0] == 'val' else pca.transform(sc.transform(F['train'][d[1]:d[1] + 1]))[0] / np.sqrt(256)
        ms = StandardScaler().fit(M['train'][itr]); Mz = {k: ms.transform(v) for k, v in M.items()}
        az = StandardScaler().fit(A['train'][itr]); Az = {k: az.transform(v) for k, v in A.items()}
        H = lambda *b: np.hstack(b)
        cfg = (('meta', Mz['train'][itr], {'own': Mz['val']}),
               ('image', Z['train'][itr], {'own': Z['val']}),
               ('line', Az['train'][itr], {'own': Az['val']}),
               ('metaA', H(Mz['train'][itr], Az['train'][itr]), {'own': H(Mz['val'], Az['val'])}),
               ('both', H(Z['train'][itr], Mz['train'][itr]), {'own': H(Z['val'], Mz['val']), 'swap': H(Z['val'], Mz['valswap']), 'imgswap': H(Zd, Mz['val'])}),
               ('bothA', H(Z['train'][itr], Mz['train'][itr], Az['train'][itr]),
                {'own': H(Z['val'], Mz['val'], Az['val']), 'swap': H(Z['val'], Mz['valswap'], Az['val']),
                 'pix': H(Zd, Mz['val'], Az['val']), 'imgA': H(Zd, Mz['val'], Az['valdon'])}))
        res, ll, nl = {}, {}, {}
        for name, Xtr, evals in cfg:
            mb = LogisticRegression(C=0.3, class_weight='balanced', max_iter=5000).fit(Xtr, ytr)
            mu = LogisticRegression(C=0.3, max_iter=5000).fit(Xtr, ytr)
            for tag, Xva in evals.items():
                Pb = np.zeros((len(Xva), 6)); Pb[:, mb.classes_] = mb.predict_proba(Xva); res[(name, tag)] = (Pb @ cost).argmin(1)
                Pu = np.zeros((len(Xva), 6)); Pu[:, mu.classes_] = mu.predict_proba(Xva)
                ll[(name, tag)] = log_loss(yva, np.clip(Pu[iva], 1e-6, 1), labels=list(range(6)))
                if tag == 'own':
                    nl[name] = -np.log(np.clip(Pu[iva, yva], 1e-6, 1))
        K = {k: kap(v, IV) for k, v in res.items()}
        gate = lambda ps: (float(np.mean(nl['meta'][ps] - nl['both'][ps])), float(np.mean(nl['metaA'][ps] - nl['bothA'][ps])), float(np.mean(nl['both'][ps] - nl['bothA'][ps])))
        G0, R0 = gate(np.arange(len(IV))), RQ(K); B0 = BQ(R0, F0)
        boot = defaultdict(list)
        for r, (idx, sds) in enumerate(draws):
            rb = RQ({k: kap(res[k], idx) for k in need})
            for k, v in list(rb.items()) + list(BQ(rb, FB[r]).items()) + list(zip(GN, gate(np.array([pos_of[i] for i in idx])))):
                boot[k].append(v)
        print(f'[cond4 {st}] kappa: record only {K[("meta", "own")]:.3f} | image only {K[("image", "own")]:.3f} | line only {K[("line", "own")]:.3f} | '
              f'record+line {K[("metaA", "own")]:.3f} | image+record {K[("both", "own")]:.3f} | image+record+line {K[("bothA", "own")]:.3f} || image+record: '
              f'swapped record {K[("both", "swap")]:.3f}, other image {K[("both", "imgswap")]:.3f} || image+record+line: swapped record {K[("bothA", "swap")]:.3f}, '
              f'other frame own line {K[("bothA", "pix")]:.3f}, other frame + its line {K[("bothA", "imgA")]:.3f}', flush=True)
        print(f'[cond4 {st}] log-loss (nats): ' + ' | '.join(f'{n} {ll[(n, "own")]:.4f}' for n in ('meta', 'image', 'line', 'metaA', 'both', 'bothA')), flush=True)
        print(f'[cond4 {st}] gates (per-row log-loss differences, patient bootstrap): ' + ' | '.join(f'{k} {v:.4f} {ci(boot[k])} P(>0) {pp(boot[k])}' for k, v in zip(GN, G0)), flush=True)
        print(f'[cond4 {st}] reference reliance: ' + ' | '.join(f'{k} {v:+.3f} {ci(boot[k])}' for k, v in R0.items()), flush=True)
        print(f'[cond4 {st}] gaps (joint bootstrap): ' + ' | '.join(f'{k} {v:+.3f} {ci(boot[k])} P(>0) {pp(boot[k])}' for k, v in B0.items()), flush=True)
    print('[cond4] finished', flush=True)


if __name__ == '__main__':
    main()
