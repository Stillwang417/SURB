#!/usr/bin/env python3
"""tfree_boot.py [--reps 2000] [--suffix _<id6>] [--old-suffix _01a726] [--expect FILE] [--out FILE] | --selftest
(second build, 2026-11-15; CPU; validation only; aggregates only)

Analysis of the continuous readout written by tfree_val.py, as fixed in 预注册_验证集补充_20261114.md: part 2b with its
clarification (section 4) and the addition of section 5, which was written on 2026-11-15 after the result of the first build
(g_01a726719356) had been read and before any readout of the two added generators existed.

Arms. First build (files tfree_<model>_<seed><old-suffix>.jsonl; not run again): SM = d256evcf3, AUG = d256ev3sa (swapped-record
augmentation with the evidence line), RND = d256evcf3r (random negatives). Added by section 5 (files with --suffix):
LINE = d256ev3 (evidence line, no necessity term), AUGNL = d256sa (swapped-record augmentation without the evidence line;
secondary, left out when incomplete). Repeats s42, s1337, s2024. Cells: none = own record, swap = another patient's record.

Step 1 (self-check). The analysis of the first build is computed again from its three arms with the unchanged rules; with
            --expect FILE its summary lines must equal the lines of FILE (the result of 2026-11-15) one for one. If they
            differ the script stops with exit 3 and prints no number of the added arms.
Step 2. The same rules with SM against LINE (primary: sensitivity at SM's written specificity, own record; the reading fixed
            in section 5 is printed for this line only, and only when the gate is met for both arms) and SM against AUGNL.
Step 3 (listed, no reading). For each arm the fall of the AUC of the score from the own record to another patient's record,
            and each comparator's fall minus SM's (paired patient bootstrap, the replicates of steps 1 and 2).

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
  primary   SM minus the primary comparator in that sensitivity, own record; paired patient bootstrap (numpy default_rng(0), the
            replicates of rb_ablate.py; the common specificity and all thresholds are taken again inside each replicate); 2.5
            and 97.5 percentiles. The pre-registered reading (interval entirely above 0 / containing 0 / entirely below 0) is
            printed for the primary line only, and only when the gate is met for both arms.
  secondary (descriptive: intervals only) the same under the swap cell; with the other arm's written specificity as the common
            one; the difference in the AUC of the score.
Writes a JSON with every number to --out and prints the summary lines ("[tfree2 ..."), which carry no case or patient id."""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np

V = Path(__import__('os').environ['SURB_ROOT']); TR = V / 'reveal_esd_train'; TF = V / 'reveal_esd' / 'out' / 'tfree'
OLD_ARMS = (('SM', 'd256evcf3'), ('AUG', 'd256ev3sa'), ('RND', 'd256evcf3r')); NEW_ARMS = (('LINE', 'd256ev3'), ('AUGNL', 'd256sa'))
REQUIRED = ('SM', 'AUG', 'RND', 'LINE'); SEEDS = ('s42', 's1337', 's2024'); CELLS = ('none', 'swap')
LV = ['2', '3', '4a', '4b', '4c', '5']; GATE = 0.97; OLD_BUILD = '01a726719356'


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


def make_boots(pid, reps):
    """(patients, replicates): the patient bootstrap of rb_ablate.py, numpy default_rng(0); one list for every statistic"""
    up = sorted(set(pid)); rows_of = {}
    for i in range(len(pid)):
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0)
    return up, [np.array([i for u in rng.choice(up, len(up)) for i in rows_of[u]]) for _ in range(reps)]


def analyse(y, pid, S, G, D4, reps, log=print, order=('SM', 'AUG', 'RND'), primary='AUG', tag='tfree'):
    """y: reference class per case (-1 none); pid: patient per case; S[arm][seed][cell]: score array (-inf without a digit);
    G[arm][seed][cell]: written class array (-1 unparsed, as rb_ablate.lv); D4[arm][seed][cell]: readout call by the most
    probable digit (1 called, 0 not, -1 no score). Returns the result dict and prints the summary lines. With the default
    order, primary and tag the lines are those of the first build's analysis, character for character."""
    n = len(y); idx = np.arange(n); has = y >= 0
    up, boots = make_boots(pid, reps)
    split = lambda ids: (ids[y[ids] >= 2], ids[(y[ids] >= 0) & (y[ids] < 2)])
    out = {'n': int(n), 'with_reference': int(has.sum()), 'pos': int((y >= 2).sum()), 'neg': int(((y >= 0) & (y < 2)).sum()),
           'patients': len(up), 'reps': reps, 'gate': {}, 'level': {}, 'pairs': {}}
    log(f"[{tag}] cases {n}, with a reference category {out['with_reference']} (4a+ {out['pos']}, below {out['neg']}), patients {len(up)}; "
        f"repeats {len(SEEDS)}; replicates {reps}")
    arms = [a for a in order if a in S]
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
            log(f"[{tag} gate {a} {c}] readout call = written call {e['call_agree']:.4f} (per repeat {' '.join(f'{v:.3f}' for v in ag)}; minimum {GATE}: "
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
            log(f"[{tag} level {a} {c}] AUC of the score {e['auc']:.3f} | written sens {100 * e['sens_table']:.1f} spec {100 * e['spec_table']:.1f} (table's rule); "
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
                pt, lo, hi = e['point'], e['lo'], e['hi']; prim = b == primary and c == 'none' and ref == 'SM'
                met = bool(ok.get(('SM', c)) and ok.get((b, c)))
                tail = (f" ({reading(lo[0], hi[0])})" if prim and met else '') + ('' if met else ' | GATE NOT MET: reported, not interpreted')
                tail += '' if e['finite'] == reps else f" | finite replicates {e['finite']} of {reps}"
                log(f"[{tag} {'primary' if prim else 'secondary'} SM-{b} {c} at {ref}'s written spec {100 * pt[4]:.1f}] sens SM {100 * pt[2]:.1f} {b} {100 * pt[3]:.1f} | "
                    f"SM minus {b} {100 * pt[0]:+.1f} [{100 * lo[0]:+.1f}, {100 * hi[0]:+.1f}] pts{tail}"
                    + (f" | AUC of the score, SM minus {b} {pt[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]" if ref == 'SM' else ''))
    return out


def falls(y, pid, S, reps, log=print, order=('SM', 'LINE', 'AUGNL', 'AUG', 'RND'), tag='tfree2'):
    """step 3: per arm the AUC of the score under the own record, under another patient's record and its fall (own minus
    other; means over the repeats), and each comparator's fall minus SM's; intervals from the replicates of analyse()."""
    idx = np.arange(len(y)); _, boots = make_boots(pid, reps)
    split = lambda ids: (ids[y[ids] >= 2], ids[(y[ids] >= 0) & (y[ids] < 2)])

    def fall(a, ids):
        pos, neg = split(ids)
        own = float(np.nanmean([auc(S[a][s]['none'], pos, neg) for s in SEEDS])); oth = float(np.nanmean([auc(S[a][s]['swap'], pos, neg) for s in SEEDS]))
        return own - oth, own, oth
    pct = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] if np.isfinite(v).any() else [float('nan'), float('nan')]
    out = {}; bs = {}
    for a in [x for x in order if x in S]:
        pt = fall(a, idx); bs[a] = np.array([fall(a, ids)[0] for ids in boots]); lo, hi = pct(bs[a]); fin = int(np.isfinite(bs[a]).sum())
        e = out[a] = {'own': pt[1], 'other': pt[2], 'fall': pt[0], 'lo': lo, 'hi': hi, 'finite': fin}
        line = f"[{tag} fall {a}] AUC of the score {pt[1]:.3f} own record, {pt[2]:.3f} another patient's record: fall {pt[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        if a != 'SM' and 'SM' in bs:
            dlo, dhi = pct(bs[a] - bs['SM']); e['minus_SM'] = pt[0] - out['SM']['fall']; e['minus_SM_lo'] = dlo; e['minus_SM_hi'] = dhi
            line += f" | {a} minus SM {e['minus_SM']:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        log(line + ('' if fin == reps else f' | finite replicates {fin} of {reps}'))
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


def load(suffix='', old_suffix='', log=print):
    sys.path.insert(0, str(V / 'reveal_esd' / 'code'))
    import eyes_guard as EG
    import esd_lib as X
    ctx = EG.Ctx(); va = {str(r['sample_id']): r for r in ctx.va}; sids = sorted(va); ix = {i: k for k, i in enumerate(sids)}
    y = np.array([-1 if EG.lab(va[i]) is None else EG.lab(va[i]) for i in sids]); pid = [str(va[i].get('patient_id') or i) for i in sids]
    S, G, D4 = {}, {}, {}; nf = {}
    todo = [(a, m, old_suffix) for a, m in OLD_ARMS] + [(a, m, suffix) for a, m in NEW_ARMS]
    for a, m, suf in todo:
        for s in SEEDS:
            f = TF / f'tfree_{m}_{s}{suf}.jsonl'; rows = read_rows(f) if f.exists() else {}; part = {}
            for c in CELLS:
                sc = np.full(len(sids), -np.inf); d = np.full(len(sids), -1); g = np.full(len(sids), -1); seen = 0
                for (i, cc), q in rows.items():
                    if cc != c or i not in ix:
                        continue
                    seen += 1
                    if q.get('q') is not None:
                        p = q['q']; dig = [p[0], p[1], p[2] + p[3] + p[4], p[5]]
                        sc[ix[i]] = q['s']; d[ix[i]] = int(int(np.argmax(dig)) >= 2)
                        if not all(math.isfinite(float(x)) for x in list(p) + [q['s']]):
                            nf[a] = nf.get(a, 0) + 1
                if seen < len(sids):
                    msg = f'incomplete: {f.name} has {seen} of {len(sids)} validation cases in cell {c}'
                    if a in REQUIRED:
                        raise SystemExit('[tfree2] ' + msg)
                    log(f'[tfree2] {a} {s} left out ({msg})'); part = None; break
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
    full = [a for a, _, _ in todo if a in S and all(s in S[a] for s in SEEDS)]
    for a, _, _ in todo:
        if a not in full:
            if a in REQUIRED:
                raise SystemExit(f'[tfree2] arm {a}: fewer than three complete repeats')
            log(f'[tfree2] arm {a} left out of the analysis: fewer than three complete repeats')
    log('[tfree2 check] readouts with a probability or a score that is not finite, per arm (cases x cells x repeats): '
        + ', '.join(f'{a} {nf.get(a, 0)}' for a, _, _ in todo))
    for a, _ in NEW_ARMS:                       # the first build's arms stay as they were analysed on 2026-11-15
        if nf.get(a):
            if a in REQUIRED:
                raise SystemExit(f'[tfree2] arm {a}: {nf[a]} readouts are not finite; not analysed')
            log(f'[tfree2] arm {a} left out of the analysis: {nf[a]} readouts are not finite'); full = [x for x in full if x != a]
    return y, pid, {a: S[a] for a in full}, {a: G[a] for a in full}, {a: D4[a] for a in full}


def run(y, pid, S, G, D4, reps, expect='', log=print):
    """steps 1 to 3; returns (exit code, results). Step 1's lines are compared with the file expect and are not printed."""
    sub = lambda D, names: {a: D[a] for a in names if a in D}
    old = [a for a, _ in OLD_ARMS]; first = []; exp = None
    if expect:
        try:
            exp = [l.rstrip('\n') for l in open(expect, encoding='utf-8') if l.strip() and l.strip() != '[tfree] finished']
        except OSError:
            log(f'[tfree2 check] the stored result of the first build ({OLD_BUILD}) cannot be read; the added arms are not analysed')
            return 3, {}
    r1 = analyse(y, pid, sub(S, old), sub(G, old), sub(D4, old), reps, log=first.append)
    if expect:
        if exp != first:
            k = max(len(exp), len(first)); bad = sum(1 for i in range(k) if i >= len(exp) or i >= len(first) or exp[i] != first[i])
            log(f'[tfree2 check] NOT reproduced: {bad} of {k} lines of the first analysis (build {OLD_BUILD}) differ; the added arms are not analysed')
            return 3, {'first': r1}
        log(f'[tfree2 check] the first analysis (build {OLD_BUILD}, 2026-11-15) is reproduced line for line: {len(first)} lines')
    else:
        log('[tfree2 check] the first analysis was computed again but not compared (no --expect file)')
    new = ['SM'] + [a for a, _ in NEW_ARMS]
    r2 = analyse(y, pid, sub(S, new), sub(G, new), sub(D4, new), reps, log=log, order=tuple(new), primary='LINE', tag='tfree2')
    r3 = falls(y, pid, S, reps, log=log)
    return 0, {'first': r1, 'added': r2, 'falls': r3}


def selftest():
    """synthetic check of auc / sens_at / the direction of the differences / the bootstrap plumbing / the reproduction check /
    the falls: no server file is read"""
    import os, tempfile
    rng = np.random.default_rng(7); n = 447; y = np.where(rng.random(n) < 0.095, 3, 1); y[:6] = -1
    pid = [f'p{i // 2}' for i in range(n)]; S, G, D4 = {}, {}, {}
    # AUG, LINE: the ranking of SM at a stricter operating point; RND: worse ranking; AUGNL, LINE: the ranking degrades under swap
    spec = (('SM', 3.0, 0.0, 0.0), ('AUG', 3.0, -2.5, 0.0), ('RND', 2.0, -0.8, 0.0), ('LINE', 3.0, -2.5, 2.0), ('AUGNL', 1.5, -2.0, 1.0))
    for a, sep, shift, swapnoise in spec:
        for s in SEEDS:
            base = rng.normal(0, 1, n)
            for c in CELLS:
                z = base + (rng.normal(0, swapnoise, n) if c == 'swap' and swapnoise else 0.0) + np.where(y >= 2, sep, 0.0) - 1.5 + shift
                z2 = z.copy(); z2[5:9] = -np.inf                                      # four decodes without a category
                g = np.where(np.isfinite(z2), np.where(z2 > 0, 3, 1), -1); d = np.where(np.isfinite(z2), (z2 > 0).astype(int), -1)
                S.setdefault(a, {}).setdefault(s, {})[c] = z2; G.setdefault(a, {}).setdefault(s, {})[c] = g; D4.setdefault(a, {}).setdefault(s, {})[c] = d
    sc = np.array([0.1, 0.4, 0.35, 0.8, 0.8, -np.inf]); pos = np.array([1, 3]); neg = np.array([0, 2, 4, 5])
    brute = np.mean([(1.0 if sc[p] > sc[q] else 0.5 if sc[p] == sc[q] else 0.0) for p in pos for q in neg])
    assert abs(auc(sc, pos, neg) - brute) < 1e-12, (auc(sc, pos, neg), brute)
    se, sp = sens_at(sc, pos, neg, 0.75); assert (se, sp) == (1.0, 0.75), (se, sp)     # benign sorted -inf, 0.1, 0.35, 0.8: t = 0.35
    se, sp = sens_at(sc, pos, neg, 1.0); assert (se, sp) == (0.0, 1.0), (se, sp)       # t = 0.8: the tied positive is not above it
    se, sp = sens_at(sc, pos, neg, 0.5); assert (se, sp) == (1.0, 0.5), (se, sp)       # t = 0.1: both positives above
    assert sens_at(np.array([-np.inf, 0.0, -np.inf]), np.array([0]), np.array([1, 2]), 0.5) == (0.0, 0.5)   # a positive without a score is never called
    assert reading(float('nan'), 1.0) == 'interval undefined' and reading(0.1, 0.2) == 'interval entirely above 0' and reading(-0.2, -0.1) == 'interval entirely below 0'
    old = {a: S[a] for a in ('SM', 'AUG', 'RND')}; oldG = {a: G[a] for a in old}; oldD = {a: D4[a] for a in old}
    lines = []; out = analyse(y, pid, old, oldG, oldD, 200, log=lines.append)
    p = out['pairs']['SM-AUG|none|spec of SM']; r = out['pairs']['SM-RND|none|spec of SM']
    assert out['gate']['SM|none']['call_agree'] == 1.0 and abs(p['point'][0]) < 0.12, p['point']      # same ranking: no gap at matched spec
    assert out['level']['AUG|none']['sens_table'] < out['level']['SM|none']['sens_table'] - 0.2          # but a large written gap
    assert r['point'][0] > 0.1 and r['lo'][0] > 0 and r['point'][1] > 0.02, r['point']                 # direction: SM minus the worse-ranking RND is positive
    assert abs(p['point'][2] - out['level']['SM|none']['sens_all']) < 0.03                            # SM at its own specificity reproduces its written sensitivity
    assert all(np.isfinite(v) for k in out['pairs'] for v in out['pairs'][k]['lo'][:2])
    prim = [l for l in lines if l.startswith('[tfree primary')]; sec = [l for l in lines if l.startswith('[tfree secondary')]
    assert len(prim) == 1 and 'interval ' in prim[0] and not any('interval ' in l for l in sec), 'the reading belongs to the primary line only'
    assert all(l.startswith('[tfree') and not l.startswith('[tfree2') for l in lines) and len(lines) == 21, len(lines)
    # steps 1 to 3 through run(): reproduced, then one altered line, then an arm missing from the expected file's analysis
    with tempfile.TemporaryDirectory() as td:
        ok_f = os.path.join(td, 'ok.txt'); open(ok_f, 'w').write('\n'.join(lines) + '\n[tfree] finished\n\n')
        got = []; rc, res = run(y, pid, S, G, D4, 200, expect=ok_f, log=got.append)
        assert rc == 0 and got[0].startswith('[tfree2 check] the first analysis') and f'{len(lines)} lines' in got[0], got[:1]
        bad_f = os.path.join(td, 'bad.txt'); alt = list(lines); alt[9] = alt[9].replace('AUC of the score ', 'AUC of the score 9')
        open(bad_f, 'w').write('\n'.join(alt) + '\n[tfree] finished\n')
        g2 = []; rc2, _ = run(y, pid, S, G, D4, 200, expect=bad_f, log=g2.append)
        assert rc2 == 3 and len(g2) == 1 and 'NOT reproduced: 1 of' in g2[0], g2
        short_f = os.path.join(td, 'short.txt'); open(short_f, 'w').write('\n'.join(lines[:-2]) + '\n')
        g3 = []; rc3, _ = run(y, pid, S, G, D4, 200, expect=short_f, log=g3.append)
        assert rc3 == 3 and 'NOT reproduced: 2 of' in g3[0], g3
    assert all(l.startswith('[tfree2') for l in got), [l for l in got if not l.startswith('[tfree2')][:2]
    prim2 = [l for l in got if l.startswith('[tfree2 primary')]
    assert len(prim2) == 1 and 'SM-LINE none at SM' in prim2[0] and 'interval ' in prim2[0], prim2
    assert not any('interval ' in l for l in got if l.startswith('[tfree2 secondary')), 'the reading belongs to the primary line only'
    q = res['added']['pairs']['SM-LINE|none|spec of SM']; f = res['falls']
    assert abs(q['point'][0]) < 0.12 and res['added']['level']['LINE|none']['sens_table'] < res['added']['level']['SM|none']['sens_table'] - 0.2, q['point']
    assert abs(f['SM']['fall']) < 0.02 and f['LINE']['fall'] > 0.05 and f['LINE']['minus_SM_lo'] > 0, (f['SM'], f['LINE'])    # LINE's ranking degrades under swap
    assert abs(f['AUG']['minus_SM']) < 0.03 and 'minus_SM' not in f['SM'], f['AUG']
    _, bts = make_boots(pid, 200); sp = lambda ids: (ids[y[ids] >= 2], ids[(y[ids] >= 0) & (y[ids] < 2)])
    fl = lambda a, ids: float(np.mean([auc(S[a][s]['none'], *sp(ids)) for s in SEEDS]) - np.mean([auc(S[a][s]['swap'], *sp(ids)) for s in SEEDS]))
    hand = np.percentile([fl('LINE', ids) - fl('SM', ids) for ids in bts], [2.5, 97.5])            # paired: the same replicate for both arms
    assert abs(hand[0] - f['LINE']['minus_SM_lo']) < 1e-12 and abs(hand[1] - f['LINE']['minus_SM_hi']) < 1e-12, (hand, f['LINE'])
    Dg = {a: {s: dict(D4[a][s]) for s in SEEDS} for a in ('SM', 'LINE')}
    for s in SEEDS:
        v = Dg['LINE'][s]['none'].copy(); k = np.nonzero(v >= 0)[0][:60]; v[k] = 1 - v[k]; Dg['LINE'][s]['none'] = v
    g5 = []; analyse(y, pid, {a: S[a] for a in Dg}, {a: G[a] for a in Dg}, Dg, 50, log=g5.append, order=('SM', 'LINE'), primary='LINE', tag='tfree2')
    pr5 = [l for l in g5 if l.startswith('[tfree2 primary')]
    assert len(pr5) == 1 and 'GATE NOT MET' in pr5[0] and 'interval ' not in pr5[0], pr5
    g6 = []; rc6, _ = run(y, pid, S, G, D4, 50, expect='/nonexistent/first_result.txt', log=g6.append)
    assert rc6 == 3 and len(g6) == 1 and 'cannot be read' in g6[0], g6
    assert [l.split(']')[0] for l in got if ' fall ' in l.split(']')[0]] == [f'[tfree2 fall {a}' for a in ('SM', 'LINE', 'AUGNL', 'AUG', 'RND')]
    # without the secondary arm: the primary analysis and the falls of the other arms go on
    S4 = {a: S[a] for a in S if a != 'AUGNL'}; g4 = []; rc4, res4 = run(y, pid, S4, {a: G[a] for a in S4}, {a: D4[a] for a in S4}, 200, log=g4.append)
    assert rc4 == 0 and not any('AUGNL' in l for l in g4) and any(l.startswith('[tfree2 primary SM-LINE') for l in g4)
    assert res4['added']['pairs']['SM-LINE|none|spec of SM']['point'] == q['point'], 'the primary line does not depend on the secondary arm'
    print(f'[tfree2] selftest passed: {len(lines)} lines of the first analysis reproduced through the check, {len(got)} summary lines; matched-spec gap SM-LINE '
          f'{100 * q["point"][0]:+.1f} pts with a written gap of {100 * (res["added"]["level"]["SM|none"]["sens_table"] - res["added"]["level"]["LINE|none"]["sens_table"]):+.1f} pts; '
          f'fall SM {f["SM"]["fall"]:+.3f}, LINE {f["LINE"]["fall"]:+.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--out', default='')
    ap.add_argument('--suffix', default=''); ap.add_argument('--old-suffix', default='_' + OLD_BUILD[:6]); ap.add_argument('--expect', default='')
    ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit(0)
    if not a.expect:
        sys.exit('[tfree2] --expect FILE is required: the stored result of the first build, which step 1 must reproduce')
    y, pid, S, G, D4 = load(a.suffix, a.old_suffix)
    rc, res = run(y, pid, S, G, D4, a.reps, expect=a.expect, log=lambda l: print(l, flush=True))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
    if rc:
        sys.exit(rc)
    print('[tfree2] finished', flush=True)
