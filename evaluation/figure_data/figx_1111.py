#!/usr/bin/env python3
"""figx_1111: aggregate data for richer result figures of the REVEAL paper (written 2026-11-11). CPU only; reads saved
decodes and saved chain distributions only; decodes nothing, trains nothing, changes no existing file.

  figx_1111.py driver WORKDIR [TAG]   runs the three parts below as subprocesses (each with the environment of the scorer it
                                      mirrors), and only if every check passes moves four new files into the status mirror:
                                      TAG_dist_quantiles.json, TAG_transitions.json, TAG_breast_examples.json, TAG_README.txt
  figx_1111.py part SPLIT WORKDIR     SPLIT = val | primary | breast; writes WORKDIR/part_SPLIT.json (nothing in the mirror)

What is computed (definitions are the scorers'; nothing is re-defined here):
  rows      the twelve comparison rows: the eleven keys of zs_score_<split>.json, with zs_score.py's loading, parser, category
            map, patient-clustered bootstrap (numpy default_rng(0), 2,000 replicates, repeats averaged inside each replicate)
            and esd_lib kappa in every replicate (as zs_pair.py does), plus the row 'chain' (Chain + prior: licensed chain,
            CCD beta 0.5, decision inside the guardrail set, built with fig_data2.py's lines) scored the same way.
  variants  the fig_data2 family (validation: its sixteen variants; primary: the five of heldout_primary_fig_data2.json) with
            fig_data2.py's estimator: six-class quadratic kappa of every replicate, shifted to the esd_lib point.
  per entry kappa with the own record, with no record, with another patient's record; share of categories changed by another
            patient's record; sensitivity and specificity of the call 4a or higher with the own record: the point estimate
            and a 41-point quantile grid (0, 2.5, ..., 100 %) of the replicates.
  transitions  6 x 6 counts over (2, 3, 4a, 4b, 4c, 5), pooled over repeats, for the twelve rows.
  examples  six cases of the sealed half of BrEaST-Lesions-USG (public), chosen by a rule fixed before any output was read.
Replicate statistics are computed from the replicate's case multiplicities (matrix products); this is checked against
esd_lib.metrics on every full set and on two replicates of every run before anything is published."""
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

V = Path(os.environ.get('FIGX_V', __import__('os').environ['SURB_ROOT']))
ST = Path(os.environ.get('FIGX_ST', (__import__('os').environ['SURB_ROOT'] + '/reveal_status')))
PY = os.environ.get('FIGX_PY', str(V / 'envs' / 'reveal' / 'bin' / 'python'))
C = V / 'reveal_esd' / 'code'; H = V / 'reveal_esd' / 'heldout'
TOL_K, TOL_P = 0.002, 0.2
EXPECT = json.loads(os.environ.get('FIGX_EXPECT', '{"val": [447, 226], "primary": [369, 196], "breast": [118, 118]}'))
CONDK = (('none', 'kappa_own'), ('nometa', 'kappa_norecord'), ('swap', 'kappa_swap'))
METRICS = ('kappa_own', 'kappa_norecord', 'kappa_swap', 'flips_swap', 'sens', 'spec')
FIGFILE = {'val': 'fig_data2.json', 'primary': 'heldout_primary_fig_data2.json', 'breast': 'heldout_breastlab_fig_data2.json'}
RULE = ("Fixed on 2026-11-11 before any model output was read. Cases: the sealed half of BrEaST-Lesions-USG as decoded (118 "
        "cases, heldout/breast_lab). Sort key: the public image file name stem (case###, three digits, so string order is the "
        "order of the case number). Dataset label: the BI-RADS label of the dataset, as injected into the reference by "
        "ho_breast_lab.py and read back by the frozen parser. Take the first three cases in that order whose label is 4a, 4b, "
        "4c or 5 and the first three whose label is 2 or 3. No model output enters the choice. Models: the baseline generator, "
        "the three fine-tuned models, the zero-shot model with the highest own-record kappa in zs_score_val.json, our generator "
        "and our chain; first repeat only (s42; the zero-shot model has one run, s0). Conclusion sentence: the text between the "
        "previous Chinese full stop or line break and the next one around the first 'BI-RADS' of the generated report (the "
        "mention the frozen parser reads), at most 200 characters. The chain writes one conclusion (conclusion0, under the "
        "measured size and the verdict 'cannot check'), not one per record; per record it gives a category (CCD beta 0.5, "
        "decision inside the guardrail set), the verifier's verdict and the size that was licensed into the conclusion.")


def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def clean(x):
    """JSON-safe: numpy -> python, nan/inf -> None"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, 'tolist'):
        return clean(x.tolist())
    if isinstance(x, float):
        return x if x == x and abs(x) != float('inf') else None
    return x


def concl_sentence(t):
    t = (t or '').strip(); m = re.search(r'BI-?RADS', t, re.I)
    if not m:
        return None
    a = max(t.rfind(ch, 0, m.start()) for ch in '。\n') + 1
    e = [t.find(ch, m.end()) for ch in '。\n']; e = min([x for x in e if x >= 0] or [len(t) - 1]) + 1
    return t[a:e].strip()[:200]


def size_field(meta):
    m = re.search('大小[：:]\\s*([^；;。\n]+)', meta or '')
    return m.group(1).strip() if m else None


# ------------------------------------------------------------------------------------------------ one split
def part(split, work):
    import importlib, warnings
    import numpy as np
    warnings.filterwarnings('ignore')
    t0 = time.time(); log = lambda *a: print(f'[figx {split}]', *a, flush=True)
    import zs_score as Z
    F = importlib.import_module('fig_data2' if split == 'val' else 'fig_data2_ho')
    import torch
    X, EG, LP = Z.X, F.EG, F.LP
    LV, ORD, QS, R, SEEDS = list(F.LV), list(X.ORD), [float(q) for q in F.QS], int(Z.REPS), tuple(F.SEEDS)
    assert int(F.REPS) == R and len(QS) == 41 and ORD[:6] == LV == list(Z.LV) and tuple(Z.SEEDS) == SEEDS, 'scorer constants differ'
    EVAL = os.environ.get('HO_EVAL', 'eval'); I3 = [1, 20, 39]
    out = {'split': split, 'flags': [], 'notes': [], 'cons': [], 'info': []}
    worst = {'vec_lib_full': 0.0, 'vec_lib_rep': 0.0, 'n_lib_calls': 0}
    log(f'numpy {np.__version__} from {os.path.dirname(np.__file__)} | torch {torch.__version__} | cuda visible: {torch.cuda.is_available()} | imports {time.time() - t0:.0f} s')

    def note(s):
        out['notes'].append(s); log('note:', s)

    def flag(s):
        out['flags'].append(s); log('FLAG:', s)

    # ---- fig_data2.py lines 71-88 and 98-122: glasses, guardrail sets, chain distributions (no descriptors needed)
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va}; refE = {i: X.parse(r['reference_report']) for i, r in va.items()}
    yE_ = {i: EG.lab(r) for i, r in va.items()}; sids = sorted(va)
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    qhat = EG.conformal_q(st[np.arange(len(yt)), yt], 0.1)
    sets = {i: EG.guard_sets(EG.nested_scores(np.asarray(gva[i]['pg'], float)[None]), qhat, np.asarray(gva[i]['pg'], float)[None]) for i in sids if i in gva}
    Q, EXTRA = {}, {}
    for s in SEEDS:
        for p in sorted((F.TR / f'lce_{s}' / EVAL / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid not in va or sid not in sets:
                continue
            for c, q in rec['q6'].items():
                if c in F.CH:
                    q = np.asarray(q, float); Q.setdefault(s, {}).setdefault(F.CH[c], {})[sid] = q / q.sum()
            if split == 'breast' and s == SEEDS[0]:
                EXTRA[sid] = {k: rec.get(k) for k in ('lic', 'pi', 'verdict', 'meas')}
    prior = ctx.prior

    def chain_pred(s, c, beta):
        o = {}
        for i, q in Q[s][c].items():
            b = np.clip(np.log(np.clip(gva[i]['pg'], 1e-6, 1) / prior), -np.log(10.0), np.log(10.0)); v = q * np.exp(beta * b); v /= v.sum()
            o[i] = int(EG.decide(v[None], sets[i])[0])
        return o
    CHAIN = {m: {s: {c: chain_pred(s, c, beta) for c in Q[s] if c in ('none', 'nometa', 'swap')} for s in SEEDS} for m, beta in (('chain', 0.0), ('chain+CCD', 0.5))}
    log(f'chain: manifest rows {len(sids)}, glasses {len(gva)}, sets {len(sets)}, calibration {len(yt)}, qhat {qhat:.4f}, tf records {[len(Q[s].get("none", {})) for s in SEEDS]} | {time.time() - t0:.0f} s')

    # ---- zs_score.py main(): reference rows, ids, patients, bootstrap
    ref_rows = Z.jl(Z.REF[split] / 'val_none.jsonl'); ids = sorted(ref_rows); n = len(ids)
    ref = {i: X.parse(r['reference_report']) for i, r in ref_rows.items()}
    pid = {i: str(ref_rows[i].get('patient_id') or i) for i in ids}; up = sorted(set(pid.values())); rows_of = {}
    for i in ids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(R)]
    # ---- fig_data2.py lines 123-126: the same construction on the manifest rows
    pidE = {i: str(va[i].get('patient_id') or i) for i in sids}; upE = sorted(set(pidE.values())); rowsE = {}
    for i in sids:
        rowsE.setdefault(pidE[i], []).append(i)
    rngE = np.random.default_rng(0); bootsE = [[i for u in rngE.choice(upE, len(upE)) for i in rowsE[u]] for _ in range(R)]

    def mult(bb, idl):
        p = {i: j for j, i in enumerate(idl)}; Mx = np.zeros((len(bb), len(idl)))
        for r, b in enumerate(bb):
            Mx[r] = np.bincount([p[i] for i in b], minlength=len(idl))
        return Mx
    M, ME = mult(boots, ids), mult(bootsE, sids)
    same = ids == sids and boots == bootsE and all(ref[i].get('birads') == refE[i].get('birads') for i in ids if i in refE)
    rord = np.array([ORD.index(ref[i].get('birads')) if ref[i].get('birads') in ORD else -1 for i in ids])
    ycls = np.array([Z.lv(ref[i].get('birads')) for i in ids])
    rordE = np.array([ORD.index(refE[i].get('birads')) if refE[i].get('birads') in ORD else -1 for i in sids])
    yE = np.array([-1 if yE_[i] is None else int(yE_[i]) for i in sids])
    out['n'] = {'cases': n, 'patients': len(up), 'manifest_cases': len(sids), 'manifest_patients': len(upE), 'same_ids_boots_refs': bool(same),
                'ref_category': {LV[k]: int((ycls == k).sum()) for k in range(6)}, 'ref_is_6': int((rord == 6).sum()), 'ref_no_category': int((ycls < 0).sum()),
                'chain_cases': [len(CHAIN['chain+CCD'][s].get('none', {})) for s in SEEDS]}
    log('counts', json.dumps(out['n']))
    if [n, len(up)] != list(EXPECT[split]):
        flag(f'counts: {n} cases of {len(up)} patients, expected {EXPECT[split]}')
    if not same:
        note('reference file and manifest differ in ids, replicates or reference categories; rows use the reference file, variants the manifest')
    uni = set(ids) | set(sids); cache = {}

    def parsed(path):
        k = str(path)
        if k not in cache:
            g = Z.jl(path) if os.path.isfile(k) and os.path.getsize(k) else {}
            cache[k] = {i: X.parse(r.get('generated_report', '')) for i, r in g.items() if i in uni}
        return cache[k]

    def arr(G, idl, lv):
        pres = np.zeros(len(idl), bool); go = np.full(len(idl), -1); gc = np.full(len(idl), -1)
        for j, i in enumerate(idl):
            g = G.get(i)
            if g is not None:
                b = g.get('birads'); pres[j] = True; go[j] = ORD.index(b) if b in ORD else -1; gc[j] = lv(b)
        return pres, go, gc

    def onehot(a, b, valid, K):
        OH = np.zeros((len(a), K * K)); j = np.nonzero(valid)[0]; OH[j, a[j] * K + b[j]] = 1.0
        return OH

    def kap(O, K, strict):
        """rows of O are K x K count tables (reference, model). strict: esd_lib.kappa; else fig_data2.qwk"""
        O3 = O.reshape(-1, K, K); tot = O3.sum((1, 2)); W = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K - 1) ** 2
        with np.errstate(all='ignore'):
            den = np.einsum('ri,rj,ij->r', O3.sum(2), O3.sum(1), W) / (np.maximum(tot, 1) if strict else tot)
            k = 1 - (O3 * W).sum((1, 2)) / den
        return np.where(tot > 0, np.where(den != 0, k, np.nan) if strict else k, np.nan)

    def both(Mx, OH, K, strict):
        return float(kap(OH.sum(0)[None], K, strict)[0]), kap(Mx @ OH, K, strict)

    def rat(Mx, num, den):
        num, den = num.astype(float), den.astype(float); a, b = num.sum(), den.sum(); d = Mx @ den
        with np.errstate(all='ignore'):
            return (float(a / b) if b > 0 else float('nan')), np.where(d > 0, (Mx @ num) / d, np.nan)

    def smean(L):
        with np.errstate(all='ignore'):
            return np.nanmean(np.vstack(L), 0)

    def entry(pt, bs, kind):
        d = 4 if kind == 'k' else 2
        with np.errstate(all='ignore'):
            q = np.nanpercentile(bs, QS) if np.isfinite(bs).any() else np.full(41, np.nan)
        e = {'point': round(float(pt), d) if pt == pt else None, 'q': [round(float(v), d) if v == v else None for v in q]}
        if not np.isfinite(bs).all():
            e['replicates_undefined'] = int((~np.isfinite(bs)).sum())
        return e

    def libcheck(G, run_c, c, tag):
        """esd_lib.metrics on the full set and on two replicates against the matrix form; returns the library's values"""
        k = [i for i in ids if i in G]; m0 = X.metrics({i: (G[i], ref[i]) for i in k}, k); worst['n_lib_calls'] += 1
        pres, go, gc = run_c; valid = pres & (rord >= 0) & (go >= 0); OH = onehot(rord, go, valid, 7); kf, kr = both(M, OH, 7, True)
        pm = pres & (rord >= 2); sf, sr = rat(M, pm & (go >= 2), pm)
        d = [abs(kf - m0['kappa']) if kf == kf or m0['kappa'] == m0['kappa'] else 0.0]
        if c == 'none':
            d.append(abs(sf - m0['sens4a']) if sf == sf or m0['sens4a'] == m0['sens4a'] else 0.0)
        worst['vec_lib_full'] = max([worst['vec_lib_full']] + [x if x == x else 1.0 for x in d])
        for r in (0, R - 1):
            keys = [(f'{i}#{j}', i) for j, i in enumerate(boots[r]) if i in G]
            mr = X.metrics({kk: (G[i], ref[i]) for kk, i in keys}, [kk for kk, _ in keys]); worst['n_lib_calls'] += 1
            d = [abs(kr[r] - mr['kappa']) if kr[r] == kr[r] or mr['kappa'] == mr['kappa'] else 0.0]
            if c == 'none':
                d.append(abs(sr[r] - mr['sens4a']) if sr[r] == sr[r] or mr['sens4a'] == mr['sens4a'] else 0.0)
            worst['vec_lib_rep'] = max([worst['vec_lib_rep']] + [x if x == x else 1.0 for x in d])
        return m0

    def cons(fam, name, key, pt, spt, q3, sq3=None, dq=None, src=''):
        tol = TOL_K if key.startswith('kappa') else TOL_P
        dp = abs(pt - spt) if spt is not None and pt == pt and spt == spt else None
        bad = (dp is not None and dp > tol) or (dq is not None and dq > tol) or (spt is not None and (pt == pt) != (spt == spt))
        out['cons'].append({'fam': fam, 'name': name, 'key': key, 'pt': pt, 'spt': spt, 'q3': q3, 'sq3': sq3, 'dq': dq, 'src': src, 'bad': bool(bad)})
        if bad:
            flag(f'{fam} {name} {key}: now {pt:.4f} stored {spt if spt is None else round(spt, 4)} (percentile diff {dq}) [{src}]')

    # ---- the twelve rows (zs_score.py definitions; esd_lib kappa in every replicate)
    def lib_row(G_of, seeds, name):
        """G_of(seed, cond) -> {id: parsed report} or {}; returns entry dict, per-seed class arrays"""
        runs = {}
        for s in seeds:
            for c, _ in CONDK:
                G = G_of(s, c)
                if G:
                    runs.setdefault(s, {})[c] = (arr(G, ids, Z.lv), G)
        S = [s for s in runs if 'none' in runs[s]]; per = {}
        for s in S:
            for c, key in CONDK:
                if c in runs[s]:
                    (pres, go, gc), G = runs[s][c]; m0 = libcheck(G, (pres, go, gc), c, name)
                    f, rep = both(M, onehot(rord, go, pres & (rord >= 0) & (go >= 0), 7), 7, True)
                    per.setdefault(key, []).append((m0['kappa'], rep))
                    if c == 'none':
                        pm = pres & (rord >= 2); f, rep = rat(M, pm & (go >= 2), pm); per.setdefault('sens', []).append((m0['sens4a'], rep))
                        ng = (ycls >= 0) & (ycls <= 1) & (gc >= 0); per.setdefault('spec', []).append(rat(M, ng & (gc <= 1), ng))
            if 'swap' in runs[s]:
                a, b = runs[s]['swap'][0][2], runs[s]['none'][0][2]; v = (a >= 0) & (b >= 0); per.setdefault('flips_swap', []).append(rat(M, v & (a != b), v))
        e = {'repeats': len(S)}; raw = {}
        for key in METRICS:
            L = per.get(key, [])
            if not S or len(L) != len(S):
                continue
            sc = 1.0 if key.startswith('kappa') else 100.0; full = [v for v, _ in L]
            pt = sc * float(np.nanmean(full) if key == 'sens' else np.mean(full)); bs = sc * smean([r for _, r in L])
            e[key] = entry(pt, bs, 'k' if sc == 1.0 else 'p'); raw[key] = (pt, bs)
        return e, raw, {s: {c: runs[s][c][0] for c in runs[s]} for s in S}

    def transitions(cls):
        t = {k: np.zeros((6, 6), int) for k in ('own_to_swap', 'ref_by_own', 'ref_by_swap')}; d = {'pairs': 0, 'own_swap_dropped': 0, 'ref_own_dropped': 0, 'ref_swap_dropped': 0}
        for s, ru in cls.items():
            if 'none' not in ru or 'swap' not in ru:
                continue
            a, b = ru['none'][2], ru['swap'][2]; d['pairs'] += len(a)
            for key, x, y_ in (('own_to_swap', a, b), ('ref_by_own', ycls, a), ('ref_by_swap', ycls, b)):
                v = (x >= 0) & (y_ >= 0); np.add.at(t[key], (x[v], y_[v]), 1)
                d[{'own_to_swap': 'own_swap_dropped', 'ref_by_own': 'ref_own_dropped', 'ref_by_swap': 'ref_swap_dropped'}[key]] += int((~v).sum())
        return dict({k: v.tolist() for k, v in t.items()}, **d, repeats=len(cls))

    stored = json.load(open(Z.OUT / f'zs_score_{split}.json')) if (Z.OUT / f'zs_score_{split}.json').is_file() else {}
    figp = Z.OUT / FIGFILE[split]; FIG = json.load(open(figp))['models'] if figp.is_file() else {}
    if not FIG:
        note(f'{FIGFILE[split]} not found: no stored values for the fig_data2 family and the chain on this split')
    SK = {'kappa_own': 'kappa_none', 'kappa_norecord': 'kappa_nometa', 'kappa_swap': 'kappa_swap', 'flips_swap': 'flips_swap', 'sens': 'sens', 'spec': 'spec'}
    out['rows'], out['transitions'], RAW = {}, {}, {}
    if split != 'breast':
        if len(stored) != 11:
            flag(f'zs_score_{split}.json holds {len(stored)} rows, expected 11')
        for m in stored:
            e, raw, cls = lib_row(lambda s, c, m=m: parsed(Z.gen_file(m, split, s, c)), Z.seeds_of(m), m)
            if len(e) != 7:
                flag(f'row {m}: {sorted(e)} (a condition is missing for a repeat)')
            out['rows'][m] = e; out['transitions'][m] = transitions(cls); RAW[m] = raw
            for key, (pt, bs) in raw.items():
                with np.errstate(all='ignore'):
                    q = np.nanpercentile(bs, QS) if np.isfinite(bs).any() else np.full(41, np.nan)
                cons('row', m, key, pt, stored[m].get(SK[key]), [float(q[j]) for j in I3], src=f'zs_score_{split}.json')
            log(f'row {m}: kappa own {e.get("kappa_own", {}).get("point")} swap {e.get("kappa_swap", {}).get("point")} | {time.time() - t0:.0f} s')
    # ---- the chain as a row (same statistics; its category is the decision)
    cc = CHAIN['chain+CCD']
    if split != 'breast':
        e, raw, cls = lib_row(lambda s, c: {i: dict(ref[i], birads=LV[k]) for i, k in cc[s].get(c, {}).items() if i in ref}, SEEDS, 'chain')
        out['rows']['chain'] = e; out['transitions']['chain'] = transitions(cls); RAW['chain'] = raw
        sf = FIG.get('chain+CCD', {})
        for key, (pt, bs) in raw.items():
            c = {'kappa_own': 'none', 'kappa_norecord': 'nometa', 'kappa_swap': 'swap', 'flips_swap': 'swap', 'sens': 'none', 'spec': 'none'}[key]
            f = {'flips_swap': 'flips_seed', 'sens': 'sens_seed', 'spec': 'spec_seed'}.get(key, 'kappa_seed')
            spt = float(np.mean(sf[c][f])) * (100.0 if key in ('sens', 'spec') else 1.0) if f in sf.get(c, {}) else None
            with np.errstate(all='ignore'):
                q = np.nanpercentile(bs, QS)
            cons('row', 'chain', key, pt, spt, [float(q[j]) for j in I3], src=FIGFILE[split] + ' (repeat mean)')
        if split == 'primary':   # the two files the comparison table reads its chain row from (tools/make_compare_table.py)
            txt = {}
            p = Z.OUT / 'heldout_primary_rbm_final.txt'
            for line in (p.read_text(encoding='utf-8').splitlines() if p.is_file() else []):
                mm = re.match(r'\[rb chain\+CCD\] (none|nometa|swap)\s+kappa (-?[\d.]+)', line)
                if mm:
                    txt[{'none': 'kappa_own', 'nometa': 'kappa_norecord', 'swap': 'kappa_swap'}[mm.group(1)]] = float(mm.group(2))
                    if mm.group(1) == 'swap':
                        txt['flips_swap'] = float(re.search(r'flips ([\d.]+)%', line).group(1))
            p = Z.OUT / 'heldout_primary_lce_ccd0.5.txt'
            for line in (p.read_text(encoding='utf-8').splitlines() if p.is_file() else []):
                mm = re.match(r'\[lce lce\] own .*\| final kappa [\d.]+ sens ([\d.]+) spec ([\d.]+)', line)
                if mm:
                    txt['sens'], txt['spec'] = 100 * float(mm.group(1)), 100 * float(mm.group(2))
            for key, v in txt.items():
                if key in raw:
                    cons('row', 'chain', key, raw[key][0], v, None, src='heldout_primary_rbm_final.txt / lce_ccd0.5.txt')
            if len(txt) != 6:
                note(f'chain row: only {sorted(txt)} found in the two held-out text files')
        log(f'row chain: kappa own {e.get("kappa_own", {}).get("point")} swap {e.get("kappa_swap", {}).get("point")} | {time.time() - t0:.0f} s')

    # ---- the fig_data2 family (fig_data2.py lines 90-97 and 127-164), on the manifest rows
    def fig_runs(m, d):
        runs = {}
        for s in SEEDS:
            for c, _ in CONDK:
                if m in CHAIN:
                    if c in CHAIN[m][s]:
                        runs.setdefault(s, {})[c] = arr({i: {'birads': LV[k]} for i, k in CHAIN[m][s][c].items()}, sids, F.lv)
                else:
                    f = F.MOTIV / f'gen_{c}_{s}.jsonl' if d is None else F.TR / f'{d}_{s}' / EVAL / f'gen_{c}.jsonl'
                    if f.exists() and f.stat().st_size:
                        runs.setdefault(s, {})[c] = arr(parsed(f), sids, F.lv)
        return runs

    def fig_entry(m, runs):
        have = lambda c: all(c in runs.get(s, {}) for s in SEEDS)
        e, raw, seedv = {'repeats': len(SEEDS)}, {}, {}
        for c, key in CONDK:
            if not have(c):
                continue
            ks, kq, kr = [], [], []
            for s in SEEDS:
                pres, go, gc = runs[s][c]; g = [i for j, i in enumerate(sids) if pres[j] and gc[j] >= 0]; gk = {i: int(gc[j]) for j, i in enumerate(sids)}
                kl = X.metrics({i: (dict(refE[i], birads=LV[gk[i]]), refE[i]) for i in g}, g)['kappa']; worst['n_lib_calls'] += 1
                kv = float(kap(onehot(rordE, gc, pres & (gc >= 0) & (rordE >= 0), 7).sum(0)[None], 7, True)[0])
                worst['vec_lib_full'] = max(worst['vec_lib_full'], abs(kv - kl) if kv == kv or kl == kl else 0.0)
                f, rep = both(ME, onehot(yE, gc, pres & (gc >= 0) & (yE >= 0), 6), 6, False)
                ks.append(round(kl, 4)); kq.append(f); kr.append(rep)
            pt = float(np.mean(ks)); bk = smean(kr) + (pt - float(np.mean(kq)))
            e[key] = entry(pt, bk, 'k'); raw[key] = (pt, bk); seedv[key] = ks
        if have('none'):
            L = [(lambda p, go, gc: (rat(ME, p & (gc >= 0) & (yE >= 2) & (gc >= 2), p & (gc >= 0) & (yE >= 2)),
                                     rat(ME, p & (gc >= 0) & (yE >= 0) & (yE < 2) & (gc < 2), p & (gc >= 0) & (yE >= 0) & (yE < 2))))(*runs[s]['none']) for s in SEEDS]
            for j, key in enumerate(('sens', 'spec')):
                sv = [round(x[j][0], 4) for x in L]; pt = 100 * float(np.mean(sv)); bs = 100 * smean([x[j][1] for x in L])
                e[key] = entry(pt, bs, 'p'); raw[key] = (pt, bs); seedv[key] = sv
        if have('none') and have('swap'):
            L = [(lambda a, b, pa, pb: rat(ME, pa & pb & (a >= 0) & (b >= 0) & (a != b), pa & pb & (a >= 0) & (b >= 0)))(runs[s]['swap'][2], runs[s]['none'][2], runs[s]['swap'][0], runs[s]['none'][0]) for s in SEEDS]
            sv = [round(100 * x[0], 2) for x in L]; pt = float(np.mean(sv)); bs = 100 * smean([x[1] for x in L])
            e['flips_swap'] = entry(pt, bs, 'p'); raw['flips_swap'] = (pt, bs); seedv['flips_swap'] = sv
        return e, raw, seedv

    out['variants'] = {}
    for m, d in list(F.GEN) + [('chain', None), ('chain+CCD', None)]:
        runs = fig_runs(m, d)
        if not all('none' in runs.get(s, {}) for s in SEEDS):
            continue
        e, raw, seedv = fig_entry(m, runs); out['variants'][m] = e; sf = FIG.get(m, {})
        for key, (pt, bs) in raw.items():
            c = {'kappa_own': 'none', 'kappa_norecord': 'nometa', 'kappa_swap': 'swap', 'flips_swap': 'swap', 'sens': 'none', 'spec': 'none'}[key]
            f = {'flips_swap': 'flips', 'sens': 'sens', 'spec': 'spec'}.get(key, 'kappa'); sc = 100.0 if key in ('sens', 'spec') else 1.0
            with np.errstate(all='ignore'):
                q = np.nanpercentile(bs, QS)
            se = sf.get(c, {}); spt = sc * float(np.mean(se[f + '_seed'])) if f + '_seed' in se else None
            sq = se.get(f + '_q'); dq = float(np.nanmax(np.abs(np.round(q, 4 if f == 'kappa' else 2) - np.array(sq, float)))) if sq else None
            cons('var', m, key, pt, spt, [float(q[j]) for j in I3], [sq[j] for j in I3] if sq else None, dq, src=FIGFILE[split])
            rw = {'deployed': 'deployed', 'generator': 'generator', 'qwen': 'ft:xf38', 'chain+CCD': 'chain'}.get(m)
            if key.startswith('kappa') and key in RAW.get(rw, {}):   # two estimators, same runs: information only
                with np.errstate(all='ignore'):
                    out['info'].append([m, key, float(np.nanmax(np.abs(np.nanpercentile(RAW[rw][key][1], QS) - q)))])
    log(f'variants {len(out["variants"])}: {sorted(out["variants"])} | {time.time() - t0:.0f} s')
    if split == 'val' and len(out['variants']) != 16:
        flag(f'validation variants: {len(out["variants"])}, expected 16')
    if split == 'breast':
        out['variants'] = {}     # used for the checks only: BrEaST contributes the examples
    if worst['vec_lib_full'] > 1e-9 or worst['vec_lib_rep'] > 1e-9:
        flag(f'matrix form differs from esd_lib.metrics: full sets {worst["vec_lib_full"]:.2e}, replicates {worst["vec_lib_rep"]:.2e}')
    out['worst'] = worst

    # ---- BrEaST examples (public images; selection rule in RULE)
    if split == 'breast':
        swap_rows = Z.jl(Z.REF[split] / 'val_swap.jsonl'); meta = lambda p: (lambda mm: mm.group(0) if mm else '')(Z.GG.META_RE.search(p or ''))
        stem = {i: Path(ref_rows[i]['image_path']).stem for i in ids}; lab = {i: ref[i].get('birads') for i in ids}
        if not all(re.fullmatch(r'case\d{3}', v) for v in stem.values()) or len(set(stem.values())) != n:
            flag('BrEaST image names are not unique case### stems'); stem = {}
        if any(lab[i] not in LV for i in ids):
            flag(f'BrEaST labels not read back for {sum(lab[i] not in LV for i in ids)} cases')
        own = {}
        for i in ids:
            own.setdefault(meta(ref_rows[i]['prompt']), []).append(i)
        order = sorted(ids, key=lambda i: stem.get(i, i))
        pick = [i for i in order if lab[i] in ('4a', '4b', '4c', '5')][:3] + [i for i in order if lab[i] in ('2', '3')][:3]
        zs = {k: v.get('kappa_none') for k, v in (json.load(open(Z.OUT / 'zs_score_val.json')) if (Z.OUT / 'zs_score_val.json').is_file() else {}).items() if k.startswith('zs:')}
        best = max(zs, key=zs.get) if zs else None
        if best is None:
            flag('no zero-shot row in zs_score_val.json')
        models = ['deployed', 'ft:q35', 'ft:xf38', 'ft:hmf'] + ([best] if best else []) + ['generator']
        conc0 = Z.jl(F.TR / f'lce_{SEEDS[0]}' / EVAL / 'gen_none.jsonl'); ex = []
        for i in pick:
            donors = [s for s in own.get(meta(swap_rows[i]['prompt']), []) if s != i] if i in swap_rows else []
            c = {'case': stem.get(i), 'sample_id': i, 'group': 'label 4a or higher' if lab[i] in ('4a', '4b', '4c', '5') else 'label 2 or 3', 'dataset_label': lab[i],
                 'size_own_record': size_field(meta(ref_rows[i]['prompt'])),
                 'size_exchanged_record': size_field(meta(swap_rows[i]['prompt'])) if donors else None,
                 'exchanged_record_from': stem.get(donors[0]) if len(donors) == 1 else (None if not donors else f'{len(donors)} sealed cases share this record'),
                 'models': {}}
            if not donors:
                c['note'] = 'the exchanged record is not the own record of another sealed-half case: its size is withheld'
            for m in models:
                s0 = Z.seeds_of(m)[0]; o = {'repeat': s0}
                for cd, name in (('none', 'own_record'), ('swap', 'exchanged_record')):
                    g = Z.jl(Z.gen_file(m, split, s0, cd)).get(i); t = (g or {}).get('generated_report', '') if g else ''
                    o[name] = {'category': X.parse(t).get('birads') if g else None, 'sentence': concl_sentence(t) if g else None}
                c['models'][m] = o
            x = EXTRA.get(i, {}); o = {'repeat': SEEDS[0], 'sentence_is_per_record': False, 'conclusion0': concl_sentence((conc0.get(i) or {}).get('conclusion0', '')) or ((conc0.get(i) or {}).get('conclusion0') or '')[:200] or None,
                                       'measured_size': x.get('meas')}
            for cd, name, qk in (('none', 'own_record', 'own'), ('swap', 'exchanged_record', 'swap')):
                k = cc[SEEDS[0]].get(cd, {}).get(i); lic = (x.get('lic') or {}).get(qk); pi = (x.get('pi') or {}).get(qk)
                o[name] = {'category': LV[k] if k is not None else None, 'verdict': (x.get('verdict') or {}).get(qk), 'licensed_size': lic[0] if isinstance(lic, (tuple, list)) and lic else None,
                           'verifier_posterior': round(float(pi), 3) if pi is not None else None}
            c['models']['chain'] = o; ex.append(c)
        blob = json.dumps(clean(ex), ensure_ascii=False)
        if re.search(r'\d{6,}', blob):
            for c in ex:      # withhold any sentence with a run of six or more digits
                for o in c['models'].values():
                    for name in ('own_record', 'exchanged_record'):
                        if o.get(name, {}).get('sentence') and re.search(r'\d{6,}', o[name]['sentence']):
                            o[name]['sentence'] = None; o[name]['withheld'] = 'run of six or more digits'
            if re.search(r'\d{6,}', json.dumps(clean(ex), ensure_ascii=False)):
                flag('examples still hold a run of six or more digits'); ex = []
        out['examples'] = {'rule': RULE, 'best_zero_shot': best, 'best_zero_shot_validation_kappa': round(zs[best], 4) if best else None, 'cases_in_half': n,
                           'label_counts': {k: sum(1 for i in ids if lab[i] == k) for k in LV}, 'case_number_equals_sample_id_number': sum(1 for i in ids if stem.get(i, '')[4:].lstrip('0') == i.split('_')[-1]),
                           'exchanged_record_unique_donor_in_half': sum(1 for i in ids if i in swap_rows and len([s for s in own.get(meta(swap_rows[i]['prompt']), []) if s != i]) == 1),
                           'models': models + ['chain'], 'cases': ex}
        if len(ex) != 6:
            flag(f'examples: {len(ex)} cases, expected 6')
        log(f'examples: {len(ex)} cases, best zero-shot {best}')
    out['seconds'] = round(time.time() - t0)
    tmp = Path(work) / f'part_{split}.json.tmp'; json.dump(clean(out), open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); os.replace(tmp, Path(work) / f'part_{split}.json')
    log(f'done in {out["seconds"]} s | flags {len(out["flags"])} | compared {len(out["cons"])} | lib calls {worst["n_lib_calls"]} | matrix vs esd_lib: full {worst["vec_lib_full"]:.1e} replicates {worst["vec_lib_rep"]:.1e}')
    return 3 if out['flags'] else 0


# ------------------------------------------------------------------------------------------------ driver
def driver(work, tag):
    work = Path(work); work.mkdir(parents=True, exist_ok=True); me = Path(__file__).resolve(); t0 = time.time()
    say = lambda *a: print('[figx]', *a, flush=True)
    names = {k: f'{tag}_{k}' for k in ('dist_quantiles.json', 'transitions.json', 'breast_examples.json', 'README.txt')}
    say(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} script {me.name} sha256 {sha_file(me)} | work {work} | tag {tag}')
    if any((ST / v).exists() for v in names.values()):
        say('STOP: a target file already exists in the mirror; nothing replaced (a re-run needs another tag)'); return 4
    base = {k: v for k, v in os.environ.items() if k != 'HF_TOKEN' and not k.startswith('HO_')}
    base.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    if (V / 'tmp').is_dir():
        base['TMPDIR'] = str(V / 'tmp')
    envs = {'val': {'PYTHONPATH': f'{V}/pydeps:{C}'},
            'primary': {'PYTHONPATH': f'{H}:{V}/pydeps:{C}', 'HO_MOTIV': f'{H}/test_primary', 'HO_EVAL': 'eval_test_primary', 'HO_GLASSES_SPLIT': 'test', 'HO_MANIFEST': f'{H}/test_primary/manifest.jsonl'},
            'breast': {'PYTHONPATH': f'{H}:{V}/pydeps:{C}', 'HO_MOTIV': f'{H}/breast_lab', 'HO_EVAL': 'eval_breast_lab', 'HO_GLASSES_SPLIT': 'breast', 'HO_MANIFEST': f'{H}/breast_lab/manifest.jsonl'}}
    P, rc = {}, {}
    for sp, e in envs.items():
        env = dict(base, **e); env['HO_FIGDATA'] = str(work / f'unused_fig_data2_{sp}.json')    # never written: no scorer main() is called
        if os.environ.get('FIGX_PYTHONPATH'):
            env['PYTHONPATH'] = os.environ['FIGX_PYTHONPATH']
        cwd = V / 'mm_uncbirads'
        rc[sp] = subprocess.run([PY, str(me), 'part', sp, str(work)], cwd=str(cwd if cwd.is_dir() else work), env=env).returncode
        p = work / f'part_{sp}.json'; P[sp] = json.load(open(p, encoding='utf-8')) if p.is_file() else None
        say(f'part {sp}: exit {rc[sp]}, flags {len(P[sp]["flags"]) if P[sp] else "no output"}, {P[sp]["seconds"] if P[sp] else "-"} s')
    flags = [f'{sp}: {f}' for sp in P if P[sp] for f in P[sp]['flags']]
    if any(P[sp] is None for sp in P) or any(rc[sp] not in (0, 3) for sp in rc):
        say('STOP: a part did not finish; nothing published'); return 5
    if flags and os.environ.get('FIGX_PUBLISH_WITH_FLAGS') != '1':
        for f in flags[:12]:
            say('flag', f[:300])
        say(f'STOP: {len(flags)} flags; nothing published'); return 3
    grid = [round(2.5 * j, 1) for j in range(41)]
    meta = {'written': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'script': me.name, 'script_sha256': sha_file(me), 'replicates': 2000,
            'bootstrap': 'patients resampled with replacement (numpy default_rng(0), sorted patient ids, as zs_score.py and fig_data2.py); repeats averaged inside each replicate',
            'grid_percent': grid, 'units': {'kappa_*': 'kappa', 'flips_swap': 'percent of cases', 'sens': 'percent', 'spec': 'percent'},
            'metrics': {'kappa_own': 'own record (scorer condition none)', 'kappa_norecord': 'no record (nometa)', 'kappa_swap': "another patient's record (swap)",
                        'flips_swap': "cases whose category differs between the own and another patient's record, among cases parsed under both",
                        'sens': 'reference 4a or higher called 4a or higher, own record', 'spec': 'reference 2 or 3 called 2 or 3, own record'},
            'estimators': {'rows': 'zs_score.py definitions; kappa = esd_lib kappa (seven levels, reference 6 kept apart) recomputed in every replicate, as zs_pair.py; '
                                   'sensitivity counts an unparsed output of a 4a+ case as a miss, specificity and flips use parsed outputs; row chain = chain + prior (CCD beta 0.5, guardrail decision)',
                           'variants': 'fig_data2.py definitions; point = mean over repeats of esd_lib kappa; replicates = six-class quadratic kappa (6 mapped to 5) shifted by (point - six-class kappa of the full set); '
                                       'sensitivity, specificity and flips on parsed outputs'},
            'splits': {sp: P[sp]['n'] for sp in ('val', 'primary')}}
    dist = {'meta': meta, 'rows': {sp: P[sp]['rows'] for sp in ('val', 'primary')}, 'variants': {sp: P[sp]['variants'] for sp in ('val', 'primary')}}
    trans = {'meta': {'written': meta['written'], 'script_sha256': meta['script_sha256'], 'categories': ['2', '3', '4a', '4b', '4c', '5'],
                      'layout': 'matrix[i][j]: i = first axis, j = second axis; own_to_swap: category with the own record -> category with another patient\'s record; '
                                'ref_by_own / ref_by_swap: radiologist\'s category x model category',
                      'pooling': 'counts are summed over the repeats of a row (pairs = cases x repeats)',
                      'rule': 'categories by the scorer\'s map (zs_score.lv): 6 counts as 5; a case enters a matrix only if both of its categories are read; the *_dropped fields count the excluded pairs '
                              '(unparsed or missing output, or a reference without category)',
                      'splits': {sp: P[sp]['n'] for sp in ('val', 'primary')}},
             'rows': {sp: P[sp]['transitions'] for sp in ('val', 'primary')}}
    exa = dict({'meta': {'written': meta['written'], 'script_sha256': meta['script_sha256'], 'dataset': 'BrEaST-Lesions-USG (public), sealed half'}}, **P['breast']['examples'])
    payload = {'dist_quantiles.json': dist, 'transitions.json': trans, 'breast_examples.json': exa}
    stage = {}
    for k, obj in payload.items():
        p = work / names[k]; json.dump(clean(obj), open(p, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); stage[k] = p
    # consistency table
    f4 = lambda v: '--' if v is None or v != v else f'{v:.4f}'
    L, ncmp, nbad, wk, wp = [], 0, 0, 0.0, 0.0
    for sp in ('val', 'primary', 'breast'):
        groups = {}
        for c in P[sp]['cons']:
            groups.setdefault((c['fam'], c['name'], c['src']), []).append(c)
        for (fam, name, src), cs in groups.items():
            cell = []
            for c in cs:
                dp = abs(c['pt'] - c['spt']) if c['pt'] is not None and c['spt'] is not None else None; dd = max([x for x in (dp, c['dq']) if x is not None] or [0.0])
                if c['spt'] is not None or c['dq'] is not None:
                    ncmp += 1; nbad += c['bad']
                    if c['key'].startswith('kappa'):
                        wk = max(wk, dd)
                    else:
                        wp = max(wp, dd)
                q3 = '' if not c['q3'] else ' [' + ' '.join(f4(v) for v in c['q3']) + ']'
                sq = '' if not c['sq3'] else ' stored [' + ' '.join(f4(v) for v in c['sq3']) + f'] maxdiff41 {f4(c["dq"])}'
                cell.append(f'{c["key"]} {f4(c["pt"])} ({f4(c["spt"])}){q3}{sq}{" FLAG" if c["bad"] else ""}')
            L.append(f'{sp:7s} {fam:3s} {name:18s} | ' + ' | '.join(cell) + f' | vs {src}')
    info = [f'{sp} {m} {k}: {d:.4f}' for sp in ('val', 'primary') for m, k, d in P[sp]['info']]
    wl = {sp: P[sp]['worst'] for sp in P}
    R = [f'figx_1111: aggregates for the result figures (REVEAL). Written {meta["written"]} on the training server by reveal_esd/code/figx_1111/{me.name}',
         f'script sha256 {meta["script_sha256"]}; CPU only; saved decodes and saved chain distributions only; no existing file changed.',
         '',
         'Files (flat names in the status mirror; the local names are the part after the tag):',
         *[f'  {names[k]}  sha256 {sha_file(stage[k])}  {stage[k].stat().st_size} bytes' for k in payload],
         f'  {names["README.txt"]}  (this file)',
         '',
         'Counts: ' + ' | '.join(f'{sp}: {P[sp]["n"]["cases"]} cases, {P[sp]["n"]["patients"]} patients, reference categories {P[sp]["n"]["ref_category"]}, reference 6: {P[sp]["n"]["ref_is_6"]}, '
                                  f'no reference category: {P[sp]["n"]["ref_no_category"]}, chain cases per repeat {P[sp]["n"]["chain_cases"]}' for sp in ('val', 'primary', 'breast')),
         f'Rows: {len(dist["rows"]["val"])} (validation), {len(dist["rows"]["primary"])} (primary). Variants: {len(dist["variants"]["val"])} (validation), {len(dist["variants"]["primary"])} (primary: {sorted(dist["variants"]["primary"])}).',
         'Bootstrap: 2,000 patient-clustered replicates, numpy default_rng(0), repeats averaged inside each replicate; 41 quantiles 0, 2.5, ..., 100 %.',
         'Estimators: rows = ' + meta['estimators']['rows'] + '.',
         '            variants = ' + meta['estimators']['variants'] + '.',
         'Transitions: ' + trans['meta']['rule'] + '; ' + trans['meta']['pooling'] + '.',
         'Examples, selection rule: ' + RULE,
         f'Examples: best zero-shot model {exa.get("best_zero_shot")} (validation kappa {exa.get("best_zero_shot_validation_kappa")}); labels in the half {exa.get("label_counts")}; '
         f'cases whose exchanged record is the own record of exactly one other sealed case: {exa.get("exchanged_record_unique_donor_in_half")}/{exa.get("cases_in_half")}; '
         f'cases whose case number equals the number in the sample id: {exa.get("case_number_equals_sample_id_number")}/{exa.get("cases_in_half")}.',
         '',
         'Checks before publishing:',
         *[f'  {sp}: matrix form against esd_lib.metrics, largest difference on full sets {wl[sp]["vec_lib_full"]:.1e}, on two replicates of every run {wl[sp]["vec_lib_rep"]:.1e} ({wl[sp]["n_lib_calls"]} library calls)' for sp in wl],
         f'  consistency with stored values: {ncmp} comparisons, {nbad} flagged (thresholds {TOL_K} kappa, {TOL_P} points); largest difference kappa {wk:.4f}, points {wp:.2f}',
         f'  notes: {[f"{sp}: {x}" for sp in P for x in P[sp]["notes"]]}',
         f'  flags: {flags}',
         '  information only (two estimators on the same runs, largest difference of the 41 kappa quantiles, rows minus variants): ' + ('; '.join(info) if info else 'none'),
         '',
         'Consistency table. Each cell: metric recomputed-point (stored-point) [2.5th 50th 97.5th percentile now]; for the fig_data2 family also the stored percentiles and the largest',
         'difference over the 41 stored quantiles. kappa in kappa units, the other metrics in percent. BrEaST lines are checks of the chain and loaders only (BrEaST gives the examples).',
         *L, '']
    stage['README.txt'] = work / names['README.txt']; stage['README.txt'].write_text('\n'.join(R), encoding='utf-8')
    if any((ST / v).exists() for v in names.values()):
        say('STOP: a target file appeared in the mirror meanwhile; nothing replaced'); return 4
    for k in ('dist_quantiles.json', 'transitions.json', 'breast_examples.json', 'README.txt'):
        try:
            os.replace(stage[k], ST / names[k])
        except OSError:
            t = ST / (names[k] + '.part'); t.write_bytes(stage[k].read_bytes()); os.replace(t, ST / names[k])
    S = [f'figx_1111 published {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} tag {tag} in {time.time() - t0:.0f} s',
         f'script sha256 {meta["script_sha256"]}',
         *[f'sha256 {sha_file(ST / names[k])} {(ST / names[k]).stat().st_size:7d} {names[k]}' for k in names],
         f'rows {len(dist["rows"]["val"])}+{len(dist["rows"]["primary"])} variants {len(dist["variants"]["val"])}+{len(dist["variants"]["primary"])} examples {len(exa.get("cases", []))} best zero-shot {exa.get("best_zero_shot")}',
         f'consistency: {ncmp} comparisons, {nbad} flagged, largest difference kappa {wk:.4f} points {wp:.2f}; matrix vs esd_lib ' + ' '.join(f'{sp} {wl[sp]["vec_lib_full"]:.0e}/{wl[sp]["vec_lib_rep"]:.0e}' for sp in wl),
         f'counts: ' + ' '.join(f'{sp} {P[sp]["n"]["cases"]}/{P[sp]["n"]["patients"]}' for sp in P) + f' | notes {sum(len(P[sp]["notes"]) for sp in P)} flags {len(flags)}']
    (work / 'summary.txt').write_text('\n'.join(S) + '\n', encoding='utf-8')
    for s in S:
        say(s)
    return 0


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'part':
        sys.exit(part(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == 'driver':
        try:
            rc = driver(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'figx_1111')
        except Exception:
            import traceback
            traceback.print_exc(); rc = 9
        Path(sys.argv[2], 'exit_code').write_text(str(rc) + '\n'); sys.exit(rc)
    sys.exit('usage: figx_1111.py driver WORKDIR [TAG] | part SPLIT WORKDIR')
