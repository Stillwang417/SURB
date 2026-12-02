#!/usr/bin/env python3
"""posthoc_vc.py (2026-11-16): post hoc paired comparison on stored held-out outputs, CPU only, aggregates only.

    A = licensed chain + prior ("chain+CCD", beta 0.5, three repeats; the final output of Vouch)
    B = the record-blind verifier used alone (mean of the five cross-fitted glasses, least expected quadratic cost; ref_img.py)

Pre-registration: the reading rules of 2026-11-16, kept with the dispatch files and written before this file. Nothing is trained
or decoded; no file is written at all (the script only reads and prints); the registered result files are known to it only through
the expected values given on the command line.

The loading code, the decision rule of the chain, the patient bootstrap (numpy rng seed 0, 2,000 replicates, same patient
order) and the definitions of kappa, sensitivity, specificity and flips are those of the frozen scorer fig_data2_ho.py; the
verifier's category is that of ref_img.py. Self-checks, all of which must pass before any number is printed:
  check1  the verifier alone reproduces ref_img.json: number of cases, kappa to 1e-6 (sensitivity and specificity to 0.01 points:
          if only this part fails in any of the three sets, the kappa results are printed and every sensitivity and specificity of
          the comparison is withheld in all three sets: the worker passes PVC_SS=0 to the second pass);
  check2  chain + prior reproduces the registered per-repeat kappa, sensitivity, specificity and flips (33 values, 4 decimals / 2 for flips);
  check3  the bootstrap is the registered one: the 123 kappa quantiles of chain + prior and the 8 registered paired P values of
          "chain+CCD against chain" (kappa, flips, sensitivity) are reproduced to 4 decimals;
  sets    the chain and the verifier have categories for exactly the same cases.
When a check fails, only fixed words are printed (which check), never a number computed here.

Usage (environment and working directory as in ho_score_run.sh / ho_breast_score.sh):
    posthoc_vc.py SET EXPECTED_JSON MODE      SET: primary | all | breastlab      MODE: check | run
  check  the self-checks only; prints fixed words; exit 0 if they pass, 4 if not
  run    the self-checks again and, if they pass, the pre-registered numbers
The job's own lines go to the process's original stdout and start with "[pvc SET]"; they carry numbers and fixed words only: no
case id, no patient id, no path. Everything that an imported module prints is sent to stderr, which the worker keeps in its own
log folder. Exit 0: done. Exit 4: a self-check failed. Exit 3: error (class name only on the job's stream; traceback on stderr)."""
import json, os, sys, traceback
OUT = sys.stdout; sys.stdout = sys.stderr                        # imported modules cannot write into the job's stream
OUT = os.fdopen(os.dup(1), 'wt', buffering=1); os.dup2(2, 1)     # ... not even through sys.__stdout__ or file descriptor 1
from pathlib import Path
import numpy as np

SEEDS = ('s42', 's1337', 's2024'); LV = ['2', '3', '4a', '4b', '4c', '5']; REPS = 2000
CH = {'own': 'none', 'empty': 'nometa', 'swap': 'swap'}          # the three record conditions of the pre-registration
CONDS = ('none', 'nometa', 'swap'); QS = list(np.arange(0, 100.1, 2.5))
A, A0, B = 'chain+CCD', 'chain', 'verifier'
TOL_K, TOL_PTS = 1e-6, 0.01
KEYS2 = {'none': ('kappa_seed', 'sens_seed', 'spec_seed'), 'nometa': ('kappa_seed', 'sens_seed', 'spec_seed', 'flips_seed'),
         'swap': ('kappa_seed', 'sens_seed', 'spec_seed', 'flips_seed')}        # 3 x 3 + 2 x 4 x 3 = 33 registered values
N2, N3, NP = 33, 123, 8


def qwk(a, b, K=6):
    O = np.zeros((K, K)); np.add.at(O, (np.asarray(a, int), np.asarray(b, int)), 1)
    if O.sum() == 0:
        return np.nan
    W = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


def pval(dd):
    """the frozen scorer's two-sided paired bootstrap P, floor 1/REPS, not capped (ties can give values above 1)"""
    dd = dd[~np.isnan(dd)]
    if not len(dd):
        return float('nan')
    return round(float(max(2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1.0 / REPS)), 4)


def main(name, exp, mode):
    import torch
    sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
    import eyes_guard_ho as EG
    import lce_pre_ho as LP
    import esd_lib as X
    say = lambda *a: print(f'[pvc {name}]', *a, file=OUT, flush=True)
    TR = Path(os.environ.get('PVC_TRAIN', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train'))); EVAL = os.environ['HO_EVAL']
    for k in ('HO_MOTIV', 'HO_GLASSES_SPLIT', 'HO_MANIFEST'):
        os.environ[k]                                             # KeyError (exit 3) when the held-out environment is not set
    # ---- loading: as fig_data2_ho.py
    ctx = EG.Ctx(); gtr, gva = LP.load_glasses()
    va = {str(r['sample_id']): r for r in ctx.va}; ref = {i: X.parse(r['reference_report']) for i, r in va.items()}
    y = {i: EG.lab(r) for i, r in va.items()}; sids = sorted(va)
    T = [(s, ctx.tr[s]) for s in gtr if s in ctx.tr and EG.lab(ctx.tr[s]) is not None]
    st = EG.nested_scores(np.array([gtr[s]['pg'] for s, _ in T])); yt = np.array([EG.lab(r) for _, r in T])
    qhat = EG.conformal_q(st[np.arange(len(yt)), yt], 0.1)
    sets = {i: EG.guard_sets(EG.nested_scores(np.asarray(gva[i]['pg'], float)[None]), qhat, np.asarray(gva[i]['pg'], float)[None]) for i in sids if i in gva}
    Q = {}
    for s in SEEDS:
        d = TR / f'lce_{s}' / EVAL
        for p in sorted((d / 'tf_none').glob('*.pt')):
            rec = torch.load(p, weights_only=False); sid = rec['sample_id']
            if sid not in va or sid not in sets:
                continue
            for c, q in rec['q6'].items():
                if c in CH:
                    q = np.asarray(q, float); Q.setdefault(s, {}).setdefault(CH[c], {})[sid] = q / q.sum()
    prior = ctx.prior

    def chain_pred(s, c, beta):
        out = {}
        for i, q in Q[s][c].items():
            b = np.clip(np.log(np.clip(gva[i]['pg'], 1e-6, 1) / prior), -np.log(10.0), np.log(10.0)); v = q * np.exp(beta * b); v /= v.sum()
            out[i] = int(EG.decide(v[None], sets[i])[0])
        return out
    P = {}
    for m, beta in ((A0, 0.0), (A, 0.5)):
        for s in SEEDS:
            for c in Q.get(s, {}):
                P.setdefault(m, {}).setdefault(s, {})[c] = chain_pred(s, c, beta)
    # ---- the verifier alone: the decision of ref_img.py on the five-model mean; the same categories under every record
    ver = {i: int(EG.decide(np.asarray(gva[i]['pg'], float)[None])[0]) for i in sids if i in gva}
    for s in SEEDS:
        for c in CONDS:
            P.setdefault(B, {}).setdefault(s, {})[c] = ver
    # ---- the registered patient bootstrap
    pid = {i: str(va[i].get('patient_id') or i) for i in sids}; up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); boots = [[i for u in rng.choice(up, len(up)) for i in rows_of[u]] for _ in range(REPS)]
    have = lambda m, c: m in P and all(s in P[m] and c in P[m][s] for s in SEEDS)

    def k_lib(m, s, c):
        G = P[m][s][c]; ids = [i for i in G if G[i] >= 0]
        return X.metrics({i: (dict(ref[i], birads=LV[G[i]]), ref[i]) for i in ids}, ids)['kappa']

    def k_q(m, s, c, ids):
        G = P[m][s][c]; pr = [(y[i], G[i]) for i in ids if i in G and G[i] >= 0 and y[i] is not None]
        return qwk([a for a, _ in pr], [b for _, b in pr]) if pr else np.nan

    def fl(m, s, c, ids):
        G, O = P[m][s][c], P[m][s]['none']; w = [G[i] != O[i] for i in ids if i in G and i in O and G[i] >= 0 and O[i] >= 0]
        return float(np.mean(w)) if w else np.nan

    def sens(m, s, c, ids, pos=True):
        G = P[m][s][c]; w = [(G[i] >= 2) == pos for i in ids if i in G and G[i] >= 0 and y[i] is not None and (y[i] >= 2) == pos]
        return float(np.mean(w)) if w else np.nan
    if any(not have(m, c) for m in (A0, A, B) for c in CONDS):
        say('STOP: a model-condition cell is incomplete; nothing computed'); return 4
    BS, E = {}, {}
    for m in (A0, A, B):
        for c in CONDS:
            e = E[(m, c)] = {'kappa_seed': [round(k_lib(m, s, c), 4) for s in SEEDS], 'kappa_raw': [k_lib(m, s, c) for s in SEEDS]}
            pt = float(np.mean(e['kappa_seed'])); q0 = float(np.mean([k_q(m, s, c, sids) for s in SEEDS]))
            bk = np.array([np.nanmean([k_q(m, s, c, b) for s in SEEDS]) for b in boots]) + (pt - q0); BS[('kappa', m, c)] = bk
            e['kappa_q'] = [round(float(v), 4) for v in np.nanpercentile(bk, QS)]
            e['sens_seed'] = [round(sens(m, s, c, sids), 4) for s in SEEDS]; e['spec_seed'] = [round(sens(m, s, c, sids, False), 4) for s in SEEDS]
            e['sens_raw'] = [sens(m, s, c, sids) for s in SEEDS]; e['spec_raw'] = [sens(m, s, c, sids, False) for s in SEEDS]
            BS[('sens', m, c)] = np.array([np.nanmean([sens(m, s, c, b) for s in SEEDS]) for b in boots])
            BS[('spec', m, c)] = np.array([np.nanmean([sens(m, s, c, b, False) for s in SEEDS]) for b in boots])
            if c != 'none':
                e['flips_seed'] = [round(100 * fl(m, s, c, sids), 2) for s in SEEDS]
                BS[('flips', m, c)] = np.array([np.nanmean([fl(m, s, c, b) for s in SEEDS]) for b in boots])
    # ---- the self-checks, computed without printing anything
    ev = exp['ver']; n_ver = len(ver)
    kv = E[(B, 'none')]['kappa_raw'][0]; sv = 100 * E[(B, 'none')]['sens_raw'][0]; pv = 100 * E[(B, 'none')]['spec_raw'][0]
    ok_n = n_ver == ev['n']; ok_k = abs(kv - ev['kappa']) <= TOL_K
    ok_s = abs(sv - ev['sens']) <= TOL_PTS and abs(pv - ev['spec']) <= TOL_PTS
    bad2 = n2 = 0
    for c in CONDS:
        for key in KEYS2[c]:
            want = exp['chain'][c].get(key); got = E[(A, c)].get(key)
            if not isinstance(want, list) or not isinstance(got, list) or len(want) != 3 or len(got) != 3:
                bad2 += 1; continue
            n2 += 3; bad2 += sum(1 for g, w in zip(got, want) if not abs(g - w) <= 1e-9)
    ok2 = bad2 == 0 and n2 == N2
    bad3 = n3 = 0
    for c in CONDS:
        w = exp['chain'][c].get('kappa_q') or []; g = E[(A, c)]['kappa_q']; n3 += len(w)
        bad3 += sum(1 for a, b in zip(g, w) if not abs(a - b) <= 1e-9) + abs(len(g) - len(w))
    ok3q = bad3 == 0 and n3 == N3
    badp = np_ = 0
    for key, w in exp['p'].items():
        met, a, b, c = key.split('|'); np_ += 1
        if (met, a, c) not in BS or (met, b, c) not in BS:
            badp += 1; continue
        badp += not abs(pval(BS[(met, a, c)] - BS[(met, b, c)]) - w) <= 1e-9          # a NaN counts as a mismatch
    ok3p = badp == 0 and np_ == NP
    ok_set = all(set(P[m][s][c]) == set(ver) for m in (A0, A) for s in SEEDS for c in CONDS)
    gate = ok_n and ok_k and ok2 and ok3q and ok3p and ok_set
    w_ = lambda ok: 'ok' if ok else 'MISMATCH'
    if not gate or mode == 'check':
        say(f"check1 cases {w_(ok_n)}, kappa {w_(ok_k)}, sensitivity and specificity {w_(ok_s)} | check2 {w_(ok2)} | "
            f"check3 quantiles {w_(ok3q)}, P values {w_(ok3p)} | sets {w_(ok_set)}")
        if not gate:
            say('STOP: a self-check failed; no number is printed'); return 4
        say('checks passed' + ('' if ok_s else ' (sensitivity and specificity of the verifier not reproduced: they will be withheld)'))
        return 0
    # ---- all checks passed: the registered values that were reproduced, then the pre-registered comparison (A minus B)
    own_s = ok_s; ok_s = ok_s and os.environ.get('PVC_SS', '1') == '1'   # withheld in every set if one set does not reproduce them
    n_pos = sum(1 for i in ver if y[i] is not None and y[i] >= 2); n_neg = sum(1 for i in ver if y[i] is not None and y[i] < 2)
    say(f'cases {len(sids)} | patients {len(up)} | cases with the verifier {n_ver} | reference 4a or higher {n_pos}, below 4a {n_neg} | replicates {REPS}')
    say(f"check1 verifier alone vs ref_img.json: cases {n_ver} | kappa {kv:.6f} | sensitivity and specificity "
        + (f'{sv:.2f} {pv:.2f}' if ok_s else ('not reproduced, withheld' if not own_s else 'withheld, not reproduced in another set')) + ' | reproduced')
    say(f'check2 chain + prior vs the registered per-repeat kappa, sensitivity, specificity, flips: {n2} of {N2} values equal')
    say(f'check3 registered bootstrap: kappa quantiles of chain + prior {n3} of {N3} equal | paired P values of chain + prior against chain {np_} of {NP} equal')

    def diff(met, c, scale=1.0):
        dd = (BS[(met, A, c)] - BS[(met, B, c)]) * scale; dd = dd[~np.isnan(dd)]
        return float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)), min(pval(dd), 1.0)
    # points on the frozen scorer's basis (mean of the per-repeat kappas rounded to 4 decimals), the basis the bootstrap is shifted to
    kA = {c: float(np.mean(E[(A, c)]['kappa_seed'])) for c in CONDS}; kB = E[(B, 'none')]['kappa_seed'][0]
    out = []; own = None
    for c in CONDS:
        lo, hi, p = diff('kappa', c)
        out.append(f'{c} {kA[c] - kB:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.4f}')
        if c == 'none':
            own = (lo, hi)
    pts = f'points: verifier alone kappa {kB:.4f} | chain + prior kappa ' + ' '.join(f'{c} {kA[c]:.4f}' for c in CONDS)
    if ok_s:
        sA = 100 * float(np.mean(E[(A, 'none')]['sens_raw'])); pA = 100 * float(np.mean(E[(A, 'none')]['spec_raw']))
        pts += f' | sensitivity and specificity, own record: chain + prior {sA:.2f} {pA:.2f}, verifier alone {sv:.2f} {pv:.2f}'
    say(pts)
    say('kappa, chain + prior minus verifier alone (point [95% interval] two-sided P): ' + ' | '.join(out))
    if ok_s:
        lo, hi, p = diff('sens', 'none', 100.0); lo2, hi2, p2 = diff('spec', 'none', 100.0)
        say(f'listed only, own record, points: sensitivity {sA - sv:+.2f} [{lo:+.2f}, {hi:+.2f}] P {p:.4f} | specificity {pA - pv:+.2f} [{lo2:+.2f}, {hi2:+.2f}] P {p2:.4f}')
    else:
        say('listed only: sensitivity and specificity are withheld (the registered values of the verifier are not reproduced by this definition in at least one set)')
    if name in ('primary', 'breastlab'):
        lo4, hi4 = round(own[0], 4), round(own[1], 4)             # decided on the ends as printed
        where = 'contains 0' if lo4 <= 0 <= hi4 else ('lies above 0' if lo4 > 0 else 'lies below 0')
        say(f"pre-registered primary line {'P1' if name == 'primary' else 'P2'} (own record, kappa): the 95% interval {where}")
    say('finished')
    return 0


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('primary', 'all', 'breastlab') else '?'
    try:
        if name == '?' or len(sys.argv) != 4 or sys.argv[3] not in ('check', 'run'):
            print('[pvc ?] usage: posthoc_vc.py primary|all|breastlab EXPECTED_JSON check|run', file=OUT, flush=True); sys.exit(2)
        rc = main(name, json.load(open(sys.argv[2], encoding='utf-8'))[name], sys.argv[3])
    except SystemExit:
        raise
    except BaseException as e:                                    # class name only: a message could carry an id or a path
        traceback.print_exc()
        print(f'[pvc {name}] ERROR {type(e).__name__}; nothing printed', file=OUT, flush=True); rc = 3
    sys.exit(rc)
