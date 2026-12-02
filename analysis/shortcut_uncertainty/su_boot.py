#!/usr/bin/env python3
"""su_boot.py [--reps 2000] (CPU; 11-07; validation only, aggregates only): the readouts of the shortcut-uncertainty experiment that
rb_ablate.py (the ablation-table row of each arm against SM) and eyes_stage4_boot.py (kappa and 4a+ sensitivity per record cell) do
not print. Arms: SU = d256evcf3su (necessity hinge weighted by U_B), SHUF = d256evcf3sushuf (the weights of other cases), SM =
d256evcf3; W2 = d256evcf3w2 (SM with the hinge weight doubled: the strength reference, used when all its decodes exist and skipped
otherwise); repeats s42/s1337/s2024. Case set (val.jsonl, 447), labels, patients, donor map, the flip / specificity / excess-TPR
definitions and the paired patient bootstrap (numpy default_rng(0), 2000 replicates; per-seed differences averaged over the seeds
inside each replicate) are those of rb_ablate.py, so a quantity printed by both gets the same interval. Record cells as in
eyes_stage4_boot.py: none = own record (val_none.jsonl), nometa = no record, swap = another patient's record (rb_ablate.py prints
the same cells as own / none / swap).
  top quarter  the validation cases whose U_B under SM's other three repeats (d256evcf3 s7/s99/s314, su_val.py; mean per case) is at
               or above its 75th percentile. It is fixed before any arm here is scored and is chosen by models that are not compared,
               so SM's own chance variation does not pick the cases on which SM is then compared;
  flips        share of BI-RADS changed against the own-record decode with another patient's record (swap) and with no record, on all
               cases, the top quarter and the other cases;
  excess TPR   donor share with the swapped record minus donor share with no record (rb_extra.py), all cases and the top quarter;
  spec         own record: BI-RADS 2/3 references called 2/3;
  U_B val      mean validation U_B under each arm's own adapters (su_val.py), all cases and the top quarter (mechanism readout).
Pre-stated readout (11-06 draft, item 4): flips with a swapped record on the top quarter, SU - SM, 95% interval entirely below 0;
beside it SU - SHUF (the ablation) and SHUF - SM. Case link (stated 11-07, before training): credited only if SU - SHUF on item 4
lies entirely below 0 AND the three-run means of w_mean_active (mean applied weight on active hinges, su_summary) of SU and SHUF
differ by at most 0.1 (with a note when item 4 SU - SM is not met: then there is no effect to attribute); otherwise both values
are reported and SU - W2 on item 4 is the strength reference (open when its decodes are missing). Both arms scale their
weights over the U_B of the last 256 active hinges, so w_mean_active is about 1 in both by design and the rule stays as a check.
Also the training-time U_B and hinge summaries of the six runs. Writes reveal_status/su_boot_val.json. Usage: su_boot.py [--reps N]"""
import argparse, json, re, sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X

V = Path(__import__('os').environ['SURB_ROOT']); TR = V / 'reveal_esd_train'; MOTIV = V / 'reveal_esd' / 'out' / 'motiv'
SUO = V / 'reveal_esd' / 'out' / 'su'; MAN = V / 'reveal_etsp' / 'verbal3_manifests' / 'dropout'
OUT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_status'))
ARMS = {'SU': 'd256evcf3su', 'SHUF': 'd256evcf3sushuf', 'SM': 'd256evcf3'}; OPT = {'W2': 'd256evcf3w2'}
SEEDS = ('s42', 's1337', 's2024'); SEL = ('s7', 's99', 's314')
PAIRS = (('SU', 'SM'), ('SU', 'SHUF'), ('SHUF', 'SM')); CONDS = ('none', 'nometa', 'swap'); LINK_W = 0.1
LV = ['2', '3', '4a', '4b', '4c', '5']
META_RE = re.compile('可用临床元数据：.*$', re.S)     # esd_gpu.META_RE
TRAIN_KEYS = ('events', 'u_mean', 'u_mean_q1', 'u_mean_q4', 'u_mean_active', 'u_mean_inactive', 'js_none_mean', 'js_donor_mean',
              'w_mean', 'w_sd', 'w_max', 'cap_share', 'ess_share', 'no_scale', 'no_category', 'hinge_events', 'active_share',
              'w_mean_active', 'post_active', 'w_mean_active_post')


def lv(b):
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def lab(r):
    """eyes_guard.lab: the reference BI-RADS class 0..5 (6 -> 5), None when unparsed"""
    b = str(X.parse(r['reference_report']).get('birads'))
    return None if b not in LV + ['6'] else min(LV.index(b) if b in LV else 5, 5)


def jl(p):
    p = Path(p)
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()} if p.exists() else {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=2000); a = ap.parse_args()
    warnings.filterwarnings('ignore', 'Mean of empty slice')     # quantities an arm does not have (W2 has no validation U_B) are n/a
    va = {str(r['sample_id']): r for r in (json.loads(l) for l in open(MAN / 'val.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')}
    sids = sorted(va); n = len(sids); ix = {i: k for k, i in enumerate(sids)}; y = {i: lab(va[i]) for i in sids}
    meta = lambda p: (lambda m: m.group(0) if m else '')(META_RE.search(p or ''))
    own = {}
    for i, r in jl(MOTIV / 'val_none.jsonl').items():
        own.setdefault(meta(r['prompt']), []).append(i)
    donor = {}
    for i, r in jl(MOTIV / 'val_swap.jsonl').items():
        c = [s for s in own.get(meta(r['prompt']), []) if s != i]
        if len(c) == 1:
            donor[i] = c[0]

    def classes(m, s, c):
        g = jl(TR / f'{m}_{s}' / 'eval' / f'gen_{c}.jsonl')     # -1 unparsed, -2 not decoded
        return np.array([lv(X.parse(g[i].get('generated_report', '')).get('birads')) if i in g else -2 for i in sids]) if g else None
    cls = {}
    for A, m in ARMS.items():
        for s in SEEDS:
            for c in CONDS:
                cls[A, s, c] = classes(m, s, c)
                if cls[A, s, c] is None:
                    raise SystemExit(f'{m}_{s}: gen_{c}.jsonl missing or empty')
    AR = dict(ARMS)
    for A, m in OPT.items():
        v = {(s, c): classes(m, s, c) for s in SEEDS for c in CONDS}
        if all(x is not None for x in v.values()):
            AR[A] = m; cls.update({(A, s, c): x for (s, c), x in v.items()})
        else:
            print(f"[su_boot] {m}: decodes missing ({' '.join(f'{s}:{c}' for (s, c), x in v.items() if x is None)}); the strength "
                  f"reference SU - {A} is skipped", flush=True)
    pairs = PAIRS + ((('SU', 'W2'),) if 'W2' in AR else ())

    def ub(m, s):
        q = jl(SUO / f'su_val_{m}_{s}.jsonl')
        return np.array([q[i]['u'] if i in q and q[i].get('u') is not None else np.nan for i in sids], np.float64) if q else None
    sel = [ub('d256evcf3', s) for s in SEL]
    if any(v is None for v in sel):
        raise SystemExit('su_val of d256evcf3 s7/s99/s314 missing: the top quarter cannot be fixed')
    us = np.nanmean(np.stack(sel), 0); thr = float(np.nanquantile(us, 0.75)); top = np.isfinite(us) & (us >= thr); rest = np.isfinite(us) & ~top
    allc = np.ones(n, bool); SUB = {'all': allc, 'top': top, 'rest': rest}
    yv = np.array([-1 if y[i] is None else y[i] for i in sids]); dn = np.array([ix.get(donor.get(i), -1) for i in sids])
    yd = np.where(dn >= 0, yv[np.maximum(dn, 0)], -1); dok = (dn >= 0) & (yv >= 0) & (yd >= 0) & (yd != yv)
    UV = {A: [ub(m, s) for s in SEEDS] for A, m in AR.items()}; UV = {A: v for A, v in UV.items() if all(x is not None for x in v)}

    # per (arm, seed, quantity): numerator and denominator indicators per case; a statistic is sum(w * num) / sum(w * den)
    Q = {}
    for A in AR:
        for s in SEEDS:
            o, sw, nm = cls[A, s, 'none'], cls[A, s, 'swap'], cls[A, s, 'nometa']
            for sub, msk in SUB.items():
                for c, g in (('swap', sw), ('nometa', nm)):
                    d = msk & (g >= 0) & (o >= 0); Q[A, s, f'flips_{c}_{sub}'] = ((g != o) & d, d)
            d = (yv >= 0) & (yv < 2) & (o >= 0); Q[A, s, 'spec'] = ((o < 2) & d, d)
            for sub in ('all', 'top'):
                e = dok & SUB[sub]
                Q[A, s, f'tpr_swap_{sub}'] = ((sw == yd) & e & (sw >= -1), e & (sw >= -1))     # decoded cases, unparsed ones count as misses
                Q[A, s, f'tpr_nometa_{sub}'] = ((nm == yd) & e & (nm >= -1), e & (nm >= -1))
            if A in UV:
                u = UV[A][SEEDS.index(s)]
                for sub in ('all', 'top'):
                    f = np.isfinite(u) & SUB[sub]; Q[A, s, f'uval_{sub}'] = (np.where(f, u, 0.0), f)
    KEYS = [f'flips_{c}_{sub}' for c in ('swap', 'nometa') for sub in ('all', 'top', 'rest')] + ['spec', 'excess_all', 'excess_top']
    KEYS += [f'uval_{sub}' for sub in ('all', 'top')]
    SCALE = {k: (1.0 if k.startswith('uval') else 100.0) for k in KEYS}

    def stat(A, s, k, w):
        if k.startswith('excess'):
            sub = k.split('_')[1]
            return stat(A, s, f'tpr_swap_{sub}', w) - stat(A, s, f'tpr_nometa_{sub}', w)
        if (A, s, k) not in Q:
            return np.nan
        num, den = Q[A, s, k]; dd = float(w @ den)
        return float(w @ num) / dd if dd > 0 else np.nan
    pid = {i: str(va[i].get('patient_id') or i) for i in sids}; up = sorted(set(pid.values())); rows_of = {}
    for i in sids:
        rows_of.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(0); W = []
    for _ in range(a.reps):     # the draws of rb_ablate.py: case lists by resampled patient, here as counts per case
        w = np.zeros(n)
        for u in rng.choice(up, len(up)):
            for i in rows_of[u]:
                w[ix[i]] += 1
        W.append(w)
    one = np.ones(n)
    lvl = {(A, k): float(np.nanmean([stat(A, s, k, one) for s in SEEDS])) for A in AR for k in KEYS}
    res = {'arms': AR, 'seeds': SEEDS, 'selection': {'models': [f'd256evcf3_{s}' for s in SEL], 'threshold_u': round(thr, 6),
           'top_n': int(top.sum()), 'rest_n': int(rest.sum()), 'top_patients': len({pid[i] for i, t in zip(sids, top) if t})},
           'levels': {f'{A} {k}': round(lvl[A, k] * SCALE[k], 6) for A in AR for k in KEYS}, 'diffs': {}}
    print(f"[su_boot] SU={ARMS['SU']} SHUF={ARMS['SHUF']} SM={ARMS['SM']}{' W2=' + AR['W2'] if 'W2' in AR else ''}; seeds "
          f"{','.join(SEEDS)}; reps {a.reps}; cases {n}, patients {len(up)}; top quarter {int(top.sum())} cases "
          f"({res['selection']['top_patients']} patients), U_B >= {thr:.5f} under d256evcf3 {'/'.join(SEL)}; donor cases for excess TPR "
          f"{int(dok.sum())} (top {int((dok & top).sum())})", flush=True)
    for A in AR:
        f = lambda k: f'{lvl[A, k] * SCALE[k]:.1f}' if np.isfinite(lvl[A, k]) else 'n/a'
        g = lambda k: f'{lvl[A, k]:.5f}' if np.isfinite(lvl[A, k]) else 'n/a'
        print(f"[su_boot level] {A}: spec {f('spec')} | flips swap all {f('flips_swap_all')} top {f('flips_swap_top')} rest "
              f"{f('flips_swap_rest')} | flips no record all {f('flips_nometa_all')} top {f('flips_nometa_top')} rest "
              f"{f('flips_nometa_rest')} | excess TPR all {f('excess_all')} top {f('excess_top')} | U_B val all {g('uval_all')} "
              f"top {g('uval_top')}", flush=True)
    d = res['diffs']; dp = lambda k: 5 if k.startswith('uval') else 2
    for A, B in pairs:
        for k in KEYS:
            pt = np.nanmean([stat(A, s, k, one) - stat(B, s, k, one) for s in SEEDS])
            if not np.isfinite(pt):
                continue
            bs = np.array([np.nanmean([stat(A, s, k, w) - stat(B, s, k, w) for s in SEEDS]) for w in W]); bs = bs[np.isfinite(bs)]
            lo, hi = np.percentile(bs, [2.5, 97.5]); sc = SCALE[k]
            d[f'{A}-{B} {k}'] = [round(pt * sc, 6), round(lo * sc, 6), round(hi * sc, 6), round(float(np.mean(bs < 0)), 4)]
        fmt = lambda k: (lambda v: f'{v[0]:+.{dp(k)}f} [{v[1]:+.{dp(k)}f}, {v[2]:+.{dp(k)}f}] P(<0) {v[3]:.2f}' if v else 'n/a')(d.get(f'{A}-{B} {k}'))
        print(f"[su_boot {A} - {B}] flips swap: top {fmt('flips_swap_top')}; all {fmt('flips_swap_all')}; rest {fmt('flips_swap_rest')} | "
              f"flips no record: top {fmt('flips_nometa_top')}; all {fmt('flips_nometa_all')} | excess TPR: all {fmt('excess_all')}; top "
              f"{fmt('excess_top')} | spec {fmt('spec')} | U_B val (nats): all {fmt('uval_all')}; top {fmt('uval_top')}", flush=True)
    iv = lambda v: 'n/a' if not v else f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    for A, B in (('SU', 'SM'), ('SU', 'SHUF')):
        v = d.get(f'{A}-{B} flips_swap_top')
        verdict = 'n/a' if not v else ('met (interval entirely below 0)' if v[2] < 0 else 'not met')
        print(f"[su_boot primary {A} - {B}] item 4, flips with a swapped record on the top quarter of U_B (points): {iv(v)} -> {verdict}", flush=True)
        res[f'item4 {A}-{B}'] = verdict
    if 'W2' in AR:
        v = d.get('SU-W2 flips_swap_top')
        print(f"[su_boot strength SU - W2] item 4 quantity against SM with the hinge weight doubled ({AR['W2']}), the reference when the "
              f"case link is not credited: {iv(v)} -> {'below 0' if v and v[2] < 0 else 'not below 0'}", flush=True)
    tr = {}
    for A, m in ARMS.items():
        if A == 'SM':
            continue
        for s in SEEDS:
            p = TR / f'{m}_{s}' / 'run_config.json'
            sm = json.load(open(p)).get('su_summary') if p.exists() else None
            if sm:
                tr[f'{m}_{s}'] = {k: sm.get(k) for k in TRAIN_KEYS}
                print(f'[su_boot train {m}_{s}] ' + ' '.join(f'{k} {v}' for k, v in tr[f"{m}_{s}"].items()), flush=True)
    res['training'] = tr
    wm = {A: [(tr.get(f'{ARMS[A]}_{s}') or {}).get('w_mean_active') for s in SEEDS] for A in ('SU', 'SHUF')}
    v = d.get('SU-SHUF flips_swap_top'); gap = None
    if not v or any(x is None for A in wm for x in wm[A]):
        link = 'n/a (SU - SHUF on item 4 or w_mean_active of a run missing)'
    else:
        ms = {A: float(np.mean(wm[A])) for A in wm}; gap = ms['SU'] - ms['SHUF']
        if v[2] < 0 and abs(gap) <= LINK_W:
            link = 'credited: SU - SHUF entirely below 0 at matched effective hinge strength'
            if not str(res.get('item4 SU-SM')).startswith('met'):
                link += f" (item 4 SU - SM: {res.get('item4 SU-SM')}, so there is no effect against SM to attribute)"
        elif v[2] < 0:
            link = (f'not credited to the case link alone: SU - SHUF is below 0 but the effective hinge strength differs by more than '
                    f'{LINK_W}; report both and read the strength line SU - W2'
                    + ('' if 'W2' in AR else ' (skipped: decodes of d256evcf3w2 missing, so the strength part stays open)'))
        else:
            link = 'not shown: the SU - SHUF interval is not entirely below 0'
    print(f"[su_boot case link] SU - SHUF item 4: {iv(v)}; w_mean_active (mean applied weight on active hinges) SU "
          f"{wm['SU']} SHUF {wm['SHUF']}, difference of the three-run means {'n/a' if gap is None else f'{gap:+.4f}'} (rule: at most "
          f"{LINK_W} apart) -> {link}", flush=True)
    res['case_link'] = {'su_minus_shuf_item4': v, 'w_mean_active': wm, 'difference': gap, 'rule': LINK_W, 'verdict': link}
    json.dump(res, open(OUT / 'su_boot_val.json', 'w'), indent=1)
    print('[su_boot] wrote su_boot_val.json', flush=True)


if __name__ == '__main__':
    main()
