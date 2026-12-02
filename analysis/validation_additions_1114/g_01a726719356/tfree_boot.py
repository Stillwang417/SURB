#!/usr/bin/env python3
"""tfree_boot.py [--reps 2000] [--suffix _<id6>] [--out FILE] | --selftest   (2026-11-14; CPU; validation only; aggregates only)

Analysis of the continuous readout written by tfree_val.py, as fixed in 预注册_验证集补充_20261114.md, part 2b (with its
clarification of 11-14, written before any readout existed). Arms: SM = d256evcf3, AUG = d256ev3sa (swapped-record
augmentation with the evidence line), RND = d256evcf3r (random negatives; secondary, left out when incomplete). Repeats
s42, s1337, s2024. Cells: none = own record, swap = another patient's record.

Score of a case: the log-odds of the digits 4-or-5 against 2-or-3 at the generator's own category position (tfree_val.py);
a case whose raw decode has no BI-RADS digit gets the lowest score (never called). Reference: the category of the reference
report (rb_ablate.py's rule: eyes_guard.lab; 4a or higher is positive; cases without a reference category are left out).
Written call: the category that the table's scorer reads from the decode (esd_lib.parse of generated_report, rb_ablate.lv).

  gate      share of cases (with a written category and a score) whose readout call equals the written call; the readout call is
            the decode's own rule: the most probable of the four digits is 4 or 5. Mean over the repeats, per arm and cell; the
            pre-registered minimum is 0.97. The share by the sign of the log-odds is printed beside it, and the number of cases
            that the table's scorer reads a category from but that have no score.
  matched   common specificity = the mean over SM's three repeats of its written specificity, with a decode without a category
            counted as not called (the convention of the score); every repeat of every arm takes, on its own scores, the smallest
            threshold whose specificity over all benign references reaches it; sensitivity = share of 4a+ references with a
            score above that threshold; the three repeats of an arm are averaged.
  primary   SM minus AUG in that sensitivity, own record; paired patient bootstrap (numpy default_rng(0), the replicates of
            rb_ablate.py; the common specificity and all thresholds are taken again inside each replicate); 2.5 and 97.5
            percentiles. The pre-registered reading (interval entirely above 0 / containing 0 / entirely below 0) is printed
            for the primary line only, and only when the gate is met for both arms.
  secondary (descriptive: intervals only) the same under the swap cell; with the other arm's written specificity as the common
            one; the difference in the AUC of the score; SM against RND for all of these.
Writes a JSON with every number to --out and prints the summary lines ("[tfree ..."), which carry no case or patient id."""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np

V = Path(__import__('os').environ['SURB_ROOT']); TR = V / 'reveal_esd_train'; TF = V / 'reveal_esd' / 'out' / 'tfree'
ARMS = (('SM', 'd256evcf3'), ('AUG', 'd256ev3sa'), ('RND', 'd256evcf3r')); SEEDS = ('s42', 's1337', 's2024'); CELLS = ('none', 'swap')
PRIMARY = ('SM', 'AUG'); LV = ['2', '3', '4a', '4b', '4c', '5']; GATE = 0.97


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def auc(sc, pos, neg):
    """P(score of a positive > score of a negative) + half the ties; sc: scores, pos / neg: index arrays (repeats allowed)"""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    a, b = sc[pos], np.sort(sc[neg])
    lo = np.searchsorted(b, a, 'left'); hi = np.searchsorted(b, a, 'right')
    return float((lo + 0.5 * (hi - lo)).sum() / (len(a) * len(b)))


def sens_at(sc, pos, neg, spec):
    """(sensitivity, specificity reached) at the smallest threshold whose specificity over neg is at least spec; a case is
    called when its score is above the threshold, so a case without a score (-inf) is never called"""
    if len(pos) == 0 or len(neg) == 0 or not np.isfinite(spec):
        return np.nan, np.nan
    b = np.sort(sc[neg]); k = max(int(math.ceil(spec * len(b) - 1e-9)), 1); t = b[min(k, len(b)) - 1]
    return float(np.mean(sc[pos] > t)), float(np.mean(b <= t))


def spec_all(G, neg):
    """written specificity with the score's convention: a decode without a category (-1) counts as not called"""
    return float(np.mean(G[neg] < 2)) if len(neg) else np.nan


def sens_all(G, pos):
    return float(np.mean(G[pos] >= 2)) if len(pos) else np.nan


def spec_table(G, neg):
    """rb_ablate's specificity: benign references with a parsed written category that were called below 4a"""
    g = G[neg]; g = g[g >= 0]
    return float(np.mean(g < 2)) if len(g) else np.nan


def sens_table(G, pos):
    g = G[pos]; g = g[g >= 0]
    return float(np.mean(g >= 2)) if len(g) else np.nan


def reading(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'interval undefined'
    return 'interval entirely above 0' if lo > 0 else 'interval entirely below 0' if hi < 0 else 'interval contains 0'


def analyse(y, pid, S, G, D4, reps, log=print):
    """y: reference class per case (-1 none); pid: patient per case; S[arm][seed][cell]: score array (-inf without a digit);
    G[arm][seed][cell]: written class array (-1 unparsed, as rb_ablate.lv); D4[arm][seed][cell]: readout call by the most
    probable digit (1 called, 0 not, -1 no score). Returns the result dict and prints the summary lines."""
    n = len(y); idx = np.arange(n); has = y >= 0
    up = sorted(set(pid)); rows_of = {}
    for i in range(n):
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0)
    boots = [np.array([i for u in rng.choice(up, len(up)) for i in rows_of[u]]) for _ in range(reps)]      # as rb_ablate.py
    split = lambda ids: (ids[y[ids] >= 2], ids[(y[ids] >= 0) & (y[ids] < 2)])
    out = {'n': int(n), 'with_reference': int(has.sum()), 'pos': int((y >= 2).sum()), 'neg': int(((y >= 0) & (y < 2)).sum()),
           'patients': len(up), 'reps': reps, 'gate': {}, 'level': {}, 'pairs': {}}
    log(f"[tfree] cases {n}, with a reference category {out['with_reference']} (4a+ {out['pos']}, below {out['neg']}), patients {len(up)}; "
        f"repeats {len(SEEDS)}; replicates {reps}")
    arms = [a for a, _ in ARMS if a in S]
    ok = {}
    for a in arms:
        for c in CELLS:
            ag, sg, nod, unp, wns = [], [], [], [], []
            for s in SEEDS:
                sc, g, d = S[a][s][c], G[a][s][c], D4[a][s][c]; m = (g >= 0) & (d >= 0)
                ag.append(float(np.mean((d[m] == 1) == (g[m] >= 2))) if m.any() else np.nan)
                sg.append(float(np.mean((sc[m] > 0) == (g[m] >= 2))) if m.any() else np.nan)
                nod.append(int((d < 0).sum())); unp.append(int((g < 0).sum())); wns.append(int(((g >= 0) & (d < 0)).sum()))
            e = out['gate'][f'{a}|{c}'] = {'call_agree': float(np.nanmean(ag)), 'sign_agree': float(np.nanmean(sg)), 'per_repeat': ag,
                                             'no_score': nod, 'unparsed_written': unp, 'written_without_score': wns}
            ok[a, c] = bool(e['call_agree'] >= GATE)
            log(f"[tfree gate {a} {c}] readout call = written call {e['call_agree']:.4f} (per repeat {' '.join(f'{v:.3f}' for v in ag)}; minimum {GATE}: "
                f"{'met' if ok[a, c] else 'NOT met'}) | by the sign of the log-odds {e['sign_agree']:.4f} | cases without a score {nod}, "
                f"without a written category {unp}, written but without a score {wns}")
    pos0, neg0 = split(idx)
    for a in arms:
        for c in CELLS:
            au = [auc(S[a][s][c], pos0, neg0) for s in SEEDS]
            tau = float(np.nanmean([spec_all(G[a][s][c], neg0) for s in SEEDS]))
            own = float(np.nanmean([sens_at(S[a][s][c], pos0, neg0, tau)[0] for s in SEEDS]))
            e = out['level'][f'{a}|{c}'] = {'auc': float(np.mean(au)), 'auc_per_repeat': au,
                                              'sens_table': float(np.nanmean([sens_table(G[a][s][c], pos0) for s in SEEDS])),
                                              'spec_table': float(np.nanmean([spec_table(G[a][s][c], neg0) for s in SEEDS])),
                                              'sens_all': float(np.nanmean([sens_all(G[a][s][c], pos0) for s in SEEDS])),
                                              'spec_all': tau, 'sens_at_own_spec': own}
            log(f"[tfree level {a} {c}] AUC of the score {e['auc']:.3f} | written sens {100 * e['sens_table']:.1f} spec {100 * e['spec_table']:.1f} (table's rule); "
                f"sens {100 * e['sens_all']:.1f} spec {100 * e['spec_all']:.1f} (no category = not called) | score at that spec: sens {100 * own:.1f}")

    def stat(a, b, c, ref, ids):
        """(sens_a - sens_b at the common specificity, AUC_a - AUC_b, sens_a, sens_b, common specificity); the common
        specificity is the mean over the repeats of arm ref's written specificity; means over the repeats of each arm"""
        pos, neg = split(ids)
        tau = float(np.nanmean([spec_all(G[ref][s][c], neg) for s in SEEDS]))
        sa = float(np.nanmean([sens_at(S[a][s][c], pos, neg, tau)[0] for s in SEEDS]))
        sb = float(np.nanmean([sens_at(S[b][s][c], pos, neg, tau)[0] for s in SEEDS]))
        da = float(np.nanmean([auc(S[a][s][c], pos, neg) for s in SEEDS]) - np.nanmean([auc(S[b][s][c], pos, neg) for s in SEEDS]))
        return np.array([sa - sb, da, sa, sb, tau])

    def ci(a, b, c, ref):
        pt = stat(a, b, c, ref, idx); bs = np.array([stat(a, b, c, ref, ids) for ids in boots])
        fin = int(np.isfinite(bs[:, 0]).sum())
        lo, hi = (np.nanpercentile(bs, [2.5, 97.5], axis=0) if fin else (np.full(5, np.nan), np.full(5, np.nan)))
        return {'point': pt.tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(), 'finite': fin}
    for b in [x for x in arms if x != 'SM']:
        for c in CELLS:
            for ref in ('SM', b):
                e = out['pairs'][f'SM-{b}|{c}|spec of {ref}'] = ci('SM', b, c, ref)
                pt, lo, hi = e['point'], e['lo'], e['hi']; prim = b == 'AUG' and c == 'none' and ref == 'SM'
                met = bool(ok.get(('SM', c)) and ok.get((b, c)))
                tail = (f" ({reading(lo[0], hi[0])})" if prim and met else '') + ('' if met else ' | GATE NOT MET: reported, not interpreted')
                tail += '' if e['finite'] == reps else f" | finite replicates {e['finite']} of {reps}"
                log(f"[tfree {'primary' if prim else 'secondary'} SM-{b} {c} at {ref}'s written spec {100 * pt[4]:.1f}] sens SM {100 * pt[2]:.1f} {b} {100 * pt[3]:.1f} | "
                    f"SM minus {b} {100 * pt[0]:+.1f} [{100 * lo[0]:+.1f}, {100 * hi[0]:+.1f}] pts{tail}"
                    + (f" | AUC of the score, SM minus {b} {pt[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]" if ref == 'SM' else ''))
    return out


def read_rows(f):
    """{(sample_id, cell): row}; a line that does not parse (a write cut by a kill) is skipped"""
    rows = {}
    for l in open(f, encoding='utf-8'):
        if l.strip():
            try:
                q = json.loads(l); rows[(str(q['sample_id']), q['cell'])] = q
            except Exception:
                pass
    return rows


def load(suffix='', log=print):
    sys.path.insert(0, str(V / 'reveal_esd' / 'code'))
    import eyes_guard as EG
    import esd_lib as X
    ctx = EG.Ctx(); va = {str(r['sample_id']): r for r in ctx.va}; sids = sorted(va); ix = {i: k for k, i in enumerate(sids)}
    y = np.array([-1 if EG.lab(va[i]) is None else EG.lab(va[i]) for i in sids]); pid = [str(va[i].get('patient_id') or i) for i in sids]
    S, G, D4 = {}, {}, {}
    for a, m in ARMS:
        for s in SEEDS:
            f = TF / f'tfree_{m}_{s}{suffix}.jsonl'; rows = read_rows(f) if f.exists() else {}; part = {}
            for c in CELLS:
                sc = np.full(len(sids), -np.inf); d = np.full(len(sids), -1); g = np.full(len(sids), -1); seen = 0
                for (i, cc), q in rows.items():
                    if cc != c or i not in ix:
                        continue
                    seen += 1
                    if q.get('q') is not None:
                        p = q['q']; dig = [p[0], p[1], p[2] + p[3] + p[4], p[5]]
                        sc[ix[i]] = q['s']; d[ix[i]] = int(int(np.argmax(dig)) >= 2)
                if seen < len(sids):
                    msg = f'incomplete: {f.name} has {seen} of {len(sids)} validation cases in cell {c}'
                    if a in PRIMARY:
                        raise SystemExit('[tfree] ' + msg)
                    log(f'[tfree] {a} {s} left out ({msg})'); part = None; break
                gen = {}
                for l in open(TR / f'{m}_{s}' / 'eval' / f'gen_{c}.jsonl', encoding='utf-8'):
                    if l.strip():
                        r = json.loads(l); gen[str(r['sample_id'])] = r
                for i in sids:
                    if i in gen:
                        g[ix[i]] = lv(X.parse(gen[i].get('generated_report', '')).get('birads'))
                part[c] = (sc, g, d)
            if part:
                for c, (sc, g, d) in part.items():
                    S.setdefault(a, {}).setdefault(s, {})[c] = sc; G.setdefault(a, {}).setdefault(s, {})[c] = g; D4.setdefault(a, {}).setdefault(s, {})[c] = d
    full = [a for a, _ in ARMS if a in S and all(s in S[a] for s in SEEDS)]
    for a, _ in ARMS:
        if a not in full and a not in PRIMARY:
            log(f'[tfree] arm {a} left out of the analysis: fewer than three complete repeats')
    return y, pid, {a: S[a] for a in full}, {a: G[a] for a in full}, {a: D4[a] for a in full}


def selftest():
    """synthetic check of auc / sens_at / the direction of the difference / the bootstrap plumbing: no server file is read"""
    rng = np.random.default_rng(7); n = 447; y = np.where(rng.random(n) < 0.095, 3, 1); y[:6] = -1
    pid = [f'p{i // 2}' for i in range(n)]; S, G, D4 = {}, {}, {}
    for a, sep, shift in (('SM', 3.0, 0.0), ('AUG', 3.0, -2.5), ('RND', 2.0, -0.8)):     # AUG: same ranking quality, stricter operating point
        for s in SEEDS:
            z = rng.normal(0, 1, n) + np.where(y >= 2, sep, 0.0) - 1.5 + shift
            z2 = z.copy(); z2[5:9] = -np.inf                                          # four decodes without a category
            g = np.where(np.isfinite(z2), np.where(z2 > 0, 3, 1), -1); d = np.where(np.isfinite(z2), (z2 > 0).astype(int), -1)
            for c in CELLS:
                S.setdefault(a, {}).setdefault(s, {})[c] = z2; G.setdefault(a, {}).setdefault(s, {})[c] = g; D4.setdefault(a, {}).setdefault(s, {})[c] = d
    sc = np.array([0.1, 0.4, 0.35, 0.8, 0.8, -np.inf]); pos = np.array([1, 3]); neg = np.array([0, 2, 4, 5])
    brute = np.mean([(1.0 if sc[p] > sc[q] else 0.5 if sc[p] == sc[q] else 0.0) for p in pos for q in neg])
    assert abs(auc(sc, pos, neg) - brute) < 1e-12, (auc(sc, pos, neg), brute)
    se, sp = sens_at(sc, pos, neg, 0.75); assert (se, sp) == (1.0, 0.75), (se, sp)     # benign sorted -inf, 0.1, 0.35, 0.8: t = 0.35
    se, sp = sens_at(sc, pos, neg, 1.0); assert (se, sp) == (0.0, 1.0), (se, sp)       # t = 0.8: the tied positive is not above it
    se, sp = sens_at(sc, pos, neg, 0.5); assert (se, sp) == (1.0, 0.5), (se, sp)       # t = 0.1: both positives above
    assert sens_at(np.array([-np.inf, 0.0, -np.inf]), np.array([0]), np.array([1, 2]), 0.5) == (0.0, 0.5)   # a positive without a score is never called
    assert reading(float('nan'), 1.0) == 'interval undefined' and reading(0.1, 0.2) == 'interval entirely above 0' and reading(-0.2, -0.1) == 'interval entirely below 0'
    lines = []; out = analyse(y, pid, S, G, D4, 200, log=lines.append)
    p = out['pairs']['SM-AUG|none|spec of SM']; r = out['pairs']['SM-RND|none|spec of SM']
    assert out['gate']['SM|none']['call_agree'] == 1.0 and abs(p['point'][0]) < 0.12, p['point']      # same ranking: no gap at matched spec
    assert out['level']['AUG|none']['sens_table'] < out['level']['SM|none']['sens_table'] - 0.2          # but a large written gap
    assert r['point'][0] > 0.1 and r['lo'][0] > 0 and r['point'][1] > 0.02, r['point']                 # direction: SM minus the worse-ranking RND is positive
    assert abs(p['point'][2] - out['level']['SM|none']['sens_all']) < 0.03                            # SM at its own specificity reproduces its written sensitivity
    assert all(np.isfinite(v) for k in out['pairs'] for v in out['pairs'][k]['lo'][:2])
    prim = [l for l in lines if l.startswith('[tfree primary')]; sec = [l for l in lines if l.startswith('[tfree secondary')]
    assert len(prim) == 1 and 'interval ' in prim[0] and not any('interval ' in l for l in sec), 'the reading belongs to the primary line only'
    print(f'[tfree] selftest passed: {len(lines)} summary lines; matched-spec gap SM-AUG {100 * p["point"][0]:+.1f} pts with a written gap of '
          f'{100 * (out["level"]["SM|none"]["sens_table"] - out["level"]["AUG|none"]["sens_table"]):+.1f} pts; SM-RND {100 * r["point"][0]:+.1f} pts')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--out', default='')
    ap.add_argument('--suffix', default=''); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit(0)
    y, pid, S, G, D4 = load(a.suffix)
    res = analyse(y, pid, S, G, D4, a.reps)
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
    print('[tfree] finished', flush=True)
