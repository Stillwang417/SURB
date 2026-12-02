#!/bin/bash
# su_smoke_job.sh d256evcf3su s42 G (11-07, revised the same evening): the pre-run check of the shortcut-uncertainty experiment
# (patch_su.py), run by the scheduler as a job on our card G. M and SEED are fixed; they are in the command line so that the
# scheduler counts this wrapper on its card. EYES_SMOKE=N trains N samples into a scratch directory with the necessity hinge on every
# sample (p = 1, so every coin succeeds and there is one hinge event per sample). Report: reveal_status/eyes_su_1107.txt. Its last
# check line is "[su smoke] PASS", "[su smoke] HOLD: ..." or "[su smoke] FAIL: ..."; only PASS queues anything.
# FAIL (something is broken):
#   a. d256evcf3, EYES_SU unset, 24 samples: rc 0; no su / su_summary key in run_config, no su_* field in the train log, no
#      su_u.jsonl or su_act.jsonl;
#   b. d256evcf3su (EYES_SU=b), 300 samples: rc 0; run_config su mode b with 2 donors; su_summary events + no_category = 300 with no
#      non-finite value; su_act.jsonl one line per sample (seen 1..300) and hinge_events 300; su_u.jsonl one line per U_B event,
#      agreeing with su_act.jsonl; every U_B a number in [0, ln 2], some above 0; every applied weight, recomputed from the earlier
#      lines (scale from the U_B of the last 256 active hinges, weight 1 until 32 of them, own U_B), equal to the logged one; the
#      logged activity and z reproduce the train log's hinge_active and gap; the mean applied weight on active hinges after the
#      warm-up equal to su_summary's and inside [0.8, 1.25] or within 3 standard errors of 1; no weight above the cap;
#   c. d256evcf3sushuf (EYES_SU=shuf), 100 samples: as b with 100 and mode shuf, without the mean-weight band (its mean is
#      printed); every u_src is the U_B of the latest earlier active hinge, and every weight recomputed from it equals the logged one;
#   d. su_val.py on d256evcf3_s42, 24 validation cases into a scratch file: rc 0 (it exits when its no-record prompts differ from
#      val_nometa.jsonl), 24 lines, U_B in [0, ln 2] where a category exists.
# HOLD (the code runs, but the six runs should not start before a decision; spec sections 6 and 9):
#   b's median U_B below 1e-4 nats, or effective-sample share of the weights on active hinges after the warm-up below 0.3; b with
#   fewer than 30 active hinges after the warm-up, or c with no U_B event after it (the weighting would barely be exercised); b's
#   own-record category (argmax of q[0]) equals the reference category in less than the majority-category share + 0.15 (a slipped
#   read position gives chance-level agreement); b differs from SM s42 (reveal_esd_train/d256evcf3_s42/run_config.json) in n_rows,
#   n_with_negative, lr, epochs, accum, base, layout or cf_neg, or in the glasses apart from the hinge probability; pairing: the
#   drawn records of b and c (sample order, negative, donors per hinge event) not identical, or the train-log records at seen <= 8
#   (before the first optimiser step every forward pass runs on the same weights and inputs) missing in a, b or c, or apart by more
#   than SU_SMOKE_TOL (default 1e-3: loss relative to itself, gap relative to the log-probabilities it is the difference of, at
#   least one unit of the logged 4th decimal; the hinge activity may differ only at events whose |z| is that small; SU_SMOKE_TOL=0:
#   identical); setup/gpus.txt not "0 4" when queueing.
# info: lora_dropout of the deployed adapter s42; the records at seen 1-10 side by side and the largest differences at seen <= 8;
#   b against c over the warm-up (weights 1 in both: the same run there); s/sample of a, b, c; the run_config keys new since SM.
# PASS: the six training runs (d256evcf3su and d256evcf3sushuf at s42/s1337/s2024, prio 0/1/2 by seed so that a seed's two arms run
# together; EYES_SU_* knobs set for this job go into their command lines, so the runs train what was checked) and the validation U_B
# of d256evcf3 s7/s99/s314/s42/s1337/s2024 (prio 3) go into setup/jobs.tsv, and the watcher su_post.sh starts. A re-run needs a new
# job name (su_smoke_1107b, ...): sched2.sh never relaunches a name listed in setup/jobs.done.
set -u
G=$3; V=${SURB_ROOT:?}; S=$V/setup; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_su_1107.txt; T=$(date -u +%m%dT%H%M%S); TOL=${SU_SMOKE_TOL:-1e-3}
MAN=$V/reveal_etsp/verbal3_manifests/dropout; SM0=$TR/d256evcf3_s42/run_config.json
newest(){ ls -dt $TR/smoke_$1_s42_* 2>/dev/null | head -n 1; }
echo "[su smoke] start on gpu$G $(date -u +%FT%H:%MZ); numeric records compared within $TOL (0: identical), drawn records exactly; knobs: $(env | grep '^EYES_SU_' | sort | tr '\n' ' ')" >> $OUT
EYES_SMOKE=24 bash $S/eyes_job.sh d256evcf3 s42 $G > $L/su_smoke_a_$T.log 2>&1; ra=$?; A=$(newest d256evcf3)
EYES_SMOKE=300 bash $S/eyes_job.sh d256evcf3su s42 $G > $L/su_smoke_b_$T.log 2>&1; rb=$?; B=$(newest d256evcf3su)
EYES_SMOKE=100 bash $S/eyes_job.sh d256evcf3sushuf s42 $G > $L/su_smoke_c_$T.log 2>&1; rc=$?; C=$(newest d256evcf3sushuf)
SU_LIMIT=24 SU_TAG=_smoke$T bash $S/suval_job.sh d256evcf3 s42 $G > $L/su_smoke_d_$T.log 2>&1; rd=$?
D=$V/reveal_esd/out/su/su_val_d256evcf3_s42_smoke$T.jsonl
echo "[su smoke] rc a $ra b $rb c $rc d $rd | dirs $A $B $C" >> $OUT
env -u HF_TOKEN $PY -I - "$ra" "$rb" "$rc" "$rd" "${A:-}" "${B:-}" "${C:-}" "$D" "$TOL" "$MAN/train.jsonl" "$SM0" > $L/su_smoke_check_$T.log 2>&1 <<'PY'
import json, math, re, sys
from collections import Counter, deque
from pathlib import Path
import numpy as np
rcs = dict(zip('abcd', (int(x) for x in sys.argv[1:5]))); A, B, C = (Path(x) if x else None for x in sys.argv[5:8]); D = Path(sys.argv[8])
TOL = float(sys.argv[9]); TRAIN, SM0 = Path(sys.argv[10]), Path(sys.argv[11])
fails = [f'{k}: rc {v}' for k, v in rcs.items() if v != 0]; holds = []; LN2 = math.log(2) + 1e-6
num = lambda u: isinstance(u, (int, float)) and not isinstance(u, bool)
CATS = ('2', '3', '4a', '4b', '4c', '5')     # esd_eyes.SU_CATS
BIRADS_DIGIT = re.compile(r'BI-?RADS[\s:\uff1a]*([0-9])', re.I)     # esd_gpu.BIRADS_DIGIT
CONC = '\u8bca\u65ad\u7ed3\u8bba'     # esd_ef.CONC
RND = 1.0001e-4     # loss and gap are logged with 4 decimals: values this close can print one unit apart
MIN_POST = 30       # b: active hinges after the warm-up needed to read the weighting


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()] if p is not None and p.exists() else []


def cfg(p):
    try:
        return json.load(open(p / 'run_config.json'))
    except Exception:
        return {}


def refcat(t):
    """the reference category where su_case reads it: the first BI-RADS digit from the conclusion marker on (placeholder() leaves
    this text alone), with the letter after a 4; None outside the six categories"""
    m = BIRADS_DIGIT.search(t, max(t.find(CONC), 0))
    if m is None:
        return None
    if m.group(1) == '4':
        x = t[m.end(1):m.end(1) + 1].lower()
        return '4' + x if x in ('a', 'b', 'c') else None
    return m.group(1) if m.group(1) in CATS else None


def su_scale(v, clip):
    """esd_eyes.su_scale, copied: the check recomputes every applied weight from the logged U_B (logged at full precision)"""
    v = np.asarray(v, np.float64); pos = v[v > 0]
    if not len(pos) or clip * len(pos) / len(v) < 1.0 + 1e-9:
        return None
    lo, hi = math.log(1.0 / (pos.max() * len(v))), math.log(clip / pos.min())
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.minimum(math.exp(mid) * v, clip).mean() < 1.0:
            lo = mid
        else:
            hi = mid
    return math.exp(hi)


def replay(ev, s):
    """the first su_u.jsonl line whose applied weight, state or shuf source does not follow from the earlier lines, as text; None
    if all follow. The window holds the U_B of the last s['window'] lines with an active hinge; the weight is that of the own U_B
    (b) or of the U_B of the latest earlier active line (shuf), 1 while the window holds fewer than s['warm'] values. Within 1e-6
    (one wrong value in the window moves the scale by about 1 / 256), so a last-bit difference of another numpy build cannot FAIL"""
    win, prev = deque(maxlen=int(s['window'])), None; W, Cp, Bm = int(s['warm']), float(s['clip']), float(s['mix'])
    for e in ev:
        src = e.get('u') if s['mode'] == 'b' else prev
        if s['mode'] == 'shuf' and e.get('u_src') != prev:
            return f"seen {e.get('seen')}: u_src {e.get('u_src')}, the latest earlier active U_B {prev}"
        lam = su_scale(list(win), Cp) if src is not None and len(win) >= W else None
        if src is None or len(win) < W:
            w, st = 1.0, 'warm'
        elif lam is None:
            w, st = 1.0, 'none'
        else:
            w, st = (1.0 - Bm) + Bm * min(lam * src, Cp), ('cap' if lam * src >= Cp else 'ok')
        edge = lam is not None and abs(lam * src - Cp) <= 1e-6 * Cp and {st, e.get('state')} <= {'cap', 'ok'}     # at the cap, by a last bit
        if not (num(e.get('w')) and abs(e['w'] - w) <= 1e-6 * max(1.0, w)) or (e.get('state') != st and not edge):
            return f"seen {e.get('seen')}: weight {e.get('w')} ({e.get('state')}), recomputed {w} ({st})"
        if e.get('active') == 1:
            win.append(e['u']); prev = e['u']
    return None


ca, cb, cc = (cfg(p) if p else {} for p in (A, B, C)); la, lb, lc = (jl(p / 'train_log.jsonl') if p else [] for p in (A, B, C))
if not ca:
    fails.append('a: no run_config')
if 'su' in ca or 'su_summary' in ca:
    fails.append('a: su keys in run_config without EYES_SU')
if any(k.startswith('su_') for x in la for k in x):
    fails.append('a: su fields in the train log without EYES_SU')
if A is not None and any((A / f).exists() for f in ('su_u.jsonl', 'su_act.jsonl')):
    fails.append('a: su_u.jsonl or su_act.jsonl written without EYES_SU')
ACT = {}
for tag, p, c, mode, N in (('b', B, cb, 'b', 300), ('c', C, cc, 'shuf', 100)):
    s, sm = c.get('su') or {}, c.get('su_summary') or {}
    ACT[tag] = act = jl(p / 'su_act.jsonl' if p else None); ev = jl(p / 'su_u.jsonl' if p else None)
    if s.get('mode') != mode or s.get('donors') != 2 or not all(num(s.get(k)) for k in ('window', 'warm', 'clip', 'mix')):
        fails.append(f'{tag}: su config {json.dumps(s)[:160]}'); continue
    if not sm:
        fails.append(f'{tag}: no su_summary'); continue
    if (sm.get('events') or 0) + (sm.get('no_category') or 0) != N or sm.get('nonfinite'):
        fails.append(f"{tag}: events {sm.get('events')} + no category {sm.get('no_category')} != {N}, or non-finite {sm.get('nonfinite')}")
    if sm.get('hinge_events') != N or [x.get('seen') for x in act] != list(range(1, N + 1)):
        fails.append(f"{tag}: hinge events: su_summary {sm.get('hinge_events')}, su_act.jsonl {len(act)} lines; expected one per sample 1..{N} "
                     f"(at p = 1 every sample whose row has a size-matched negative has one: n_with_negative {c.get('n_with_negative')} "
                     f"of n_rows {c.get('n_rows')} in run_config)")
    if len(ev) != sm.get('events'):
        fails.append(f"{tag}: su_u.jsonl has {len(ev)} lines, the summary {sm.get('events')} events")
    bs = {x.get('seen'): x for x in act}
    if sum(num(x.get('u')) for x in act) != len(ev) or any(
            tuple(bs.get(e.get('seen'), {}).get(k) for k in ('u', 'w', 'active', 'state', 'neg')) != tuple(e.get(k) for k in ('u', 'w', 'active', 'state', 'neg'))
            for e in ev):
        fails.append(f'{tag}: su_u.jsonl and su_act.jsonl disagree on an event (U_B, weight, activity, state or negative)')
    us = [e.get('u') for e in ev]
    if not all(num(u) and 0.0 <= u <= LN2 for u in us):
        fails.append(f'{tag}: a U_B outside [0, ln 2] or not a number')
    if not any(num(u) and u > 1e-6 for u in us):
        fails.append(f'{tag}: every U_B is 0')
    if tag == 'b' and ((sm.get('u_q50') or 0.0) < 1e-4 or (sm.get('ess_share') is not None and sm['ess_share'] < 0.3)):     # no share: rule 2
        holds.append(f"b: median U_B {sm.get('u_q50')} nats, effective-sample share {sm.get('ess_share')} on active hinges after the warm-up "
                     f"(stop rule: median below 1e-4 or share below 0.3)")
    try:
        rp = replay(ev, s)
    except Exception as x_:
        rp = f'the recomputation failed ({type(x_).__name__}: {str(x_)[:80]})'
    if rp:
        fails.append(f'{tag}: an applied weight does not follow from the window of earlier active U_B ({rp})')
    w = [e.get('w') for e in ev if e.get('state') != 'warm' and num(e.get('w'))]
    if w and max(w) > float(s.get('clip') or 3) + 1e-9:
        fails.append(f'{tag}: a weight {max(w)} above the cap')
    m = ((c.get('eyes') or {}).get('cf') or [None, None])[1]; Lg = lb if tag == 'b' else lc; off = []
    if num(m) and len(act) == N and all(num(q.get('z')) and q.get('active') in (0, 1) for q in act):
        for r in Lg:     # the training loop's own hinge_active and gap: means over the last 50 hinge events (one per sample here)
            x = r.get('seen')
            if not (isinstance(x, int) and 1 <= x <= N and 'hinge_active' in r):
                continue
            seg = act[max(0, x - 50):x]; ha = round(sum(q['active'] for q in seg) / len(seg), 3); gp = sum(m - q['z'] for q in seg) / len(seg)
            if not (num(r.get('hinge_active')) and abs(r['hinge_active'] - ha) < 1e-9) or not (num(r.get('gap')) and abs(r['gap'] - gp) <= 2e-4):
                off.append(x)
        if off:
            fails.append(f'{tag}: the logged activity and z do not reproduce the train log (hinge_active, gap) at seen {off[:4]}')
    else:
        fails.append(f'{tag}: no margin in run_config eyes.cf, or su_act.jsonl incomplete: activity not compared with the train log')
    post = [e for e in ev if e.get('state') != 'warm']; pa = [e for e in post if e.get('active') == 1]; na = sum(e.get('active') == 1 for e in ev)
    wp = [e['w'] for e in pa if num(e.get('w'))]; mw = sum(wp) / len(wp) if wp else None
    se = (sum((x - mw) ** 2 for x in wp) / (len(wp) - 1) / len(wp)) ** 0.5 if len(wp) > 1 else None
    if (mw is None) != (sm.get('w_mean_active_post') is None) or (mw is not None and abs(round(mw, 4) - sm['w_mean_active_post']) > 1e-4):
        fails.append(f"{tag}: mean applied weight on active hinges after the warm-up {mw} from su_u.jsonl, {sm.get('w_mean_active_post')} in su_summary")
    if tag == 'b':
        if len(pa) < MIN_POST:
            holds.append(f"b: {len(pa)} active hinges after the warm-up ({na} active of {len(ev)}, weight 1 until {s.get('warm')} active): "
                         f"too few to read the weighting before the six runs")
        elif not 0.8 <= mw <= 1.25 and abs(mw - 1.0) > 3 * se:
            fails.append(f'b: mean applied weight on active hinges after the warm-up {mw:.3f} over {len(wp)}, outside [0.8, 1.25] '
                         f'and more than 3 standard errors ({se:.3f}) from 1')
    if tag == 'c' and not post:
        holds.append(f"c: no U_B event after the warm-up ({na} active of {len(ev)}, weight 1 until {s.get('warm')} active): the "
                     f"weights of the ablation are not exercised")
    print(f"[su smoke {tag}] {len(ev)} U_B events, {na} active; after the warm-up {len(post)} ({len(pa)} active), mean applied weight on "
          f"those {'n/a' if mw is None else f'{mw:.4f}'}{'' if se is None else f' (standard error {se:.4f})'}")
    keys = ('events', 'warm', 'no_category', 'no_scale', 'u_mean', 'u_q10', 'u_q50', 'u_q90', 'u_max', 'u_below_1e-4', 'u_mean_q1',
            'u_mean_q4', 'u_mean_active', 'u_mean_inactive', 'js_none_mean', 'js_donor_mean', 'w_mean', 'w_sd', 'w_min', 'w_max',
            'cap_share', 'ess_share_all', 'post_active', 'w_mean_active_post', 'ess_share', 'hinge_events', 'active_share', 'w_mean_active')
    print(f'[su smoke {tag}] summary ' + json.dumps({k: sm.get(k) for k in keys}))
    print(f'[su smoke {tag}] config ' + json.dumps(s, ensure_ascii=False)[:500])
ref = {}
try:
    for l in open(TRAIN, encoding='utf-8'):
        if l.strip():
            r = json.loads(l); ref[str(r.get('sample_id'))] = refcat(r.get('reference_report') or '')
except Exception as e:
    holds.append(f'b: {TRAIN.name} unreadable ({type(e).__name__}): the category read is not checked')
yp = [(ref.get(str(e.get('sample_id'))), e['q'][0]) for e in jl(B / 'su_u.jsonl' if B else None) if e.get('q') and len(e['q'][0]) == 6]
yp = [(y_, CATS[max(range(6), key=lambda k: q0[k])]) for y_, q0 in yp if y_ is not None]
if yp:
    cnt = Counter(y_ for y_, _ in yp); agree = sum(y_ == p_ for y_, p_ in yp) / len(yp); maj = max(cnt.values()) / len(yp)
    print(f'[su smoke b] category read: argmax of the own-record distribution equals the reference category in {agree:.3f} of {len(yp)} '
          f'events; majority-category share {maj:.3f} ({cnt.most_common(1)[0][0]}); per reference category '
          + ' '.join(f'{c} {sum(p_ == c for y_, p_ in yp if y_ == c)}/{cnt[c]}' for c in CATS if cnt[c]))
    if agree < maj + 0.15:
        holds.append(f'b: category read agrees in {agree:.3f}, below the majority share {maj:.3f} + 0.15 (read position or prompt?)')
elif cb:
    holds.append('b: no event with a reference category among the six: the category read is not checked')
try:
    s0 = json.load(open(SM0))
except Exception as e:
    s0 = None; holds.append(f'SM s42 run_config unreadable ({type(e).__name__}): b cannot be compared with SM')
if s0 is not None and cb:
    dk = [k for k in ('n_rows', 'n_with_negative', 'lr', 'epochs', 'accum', 'base', 'layout', 'cf_neg') if cb.get(k) != s0.get(k)]
    gl = lambda c_: dict(c_.get('eyes') or {}, cf=list((c_.get('eyes') or {}).get('cf') or [])[1:])
    if dk:
        holds.append('b differs from SM s42 in ' + '; '.join(f'{k} {cb.get(k)!r} vs {s0.get(k)!r}' for k in dk))
    if gl(cb) != gl(s0):
        holds.append(f'b differs from SM s42 in the glasses (hinge probability aside): {json.dumps(gl(cb))} vs {json.dumps(gl(s0))}')
    print(f"[su smoke info] b vs SM s42: n_rows {cb.get('n_rows')} / {s0.get('n_rows')}, n_with_negative {cb.get('n_with_negative')} / "
          f"{s0.get('n_with_negative')}; run_config keys of b that SM s42 does not have: {', '.join(sorted(k for k in cb if k not in s0)) or 'none'}")
dv = jl(D); uu = [q['u'] for q in dv if q.get('u') is not None]
if len(dv) != 24:
    fails.append(f'd: {len(dv)} lines, expected 24')
if not all(num(u) and 0.0 <= u <= LN2 for u in uu):
    fails.append('d: a U_B outside [0, ln 2]')
print(f"[su smoke d] su_val d256evcf3_s42: {len(dv)} cases, {len(uu)} with U_B, mean {sum(uu) / len(uu) if uu else float('nan'):.5f}")
try:
    ad = json.load(open((__import__('os').environ['SURB_ROOT'] + '/lexfix/interp/s42_a0.5/lora_adapter/adapter_config.json'))).get('lora_dropout')
except Exception as e:
    ad = f'unread ({type(e).__name__})'
print(f'[su smoke info] lora_dropout of the deployed adapter s42: {ad} (the U_B passes run in eval mode, so they draw no dropout)')
# pairing 1: what b and c drew (no draw depends on a weight, so the two arms must draw the same at every hinge event)
ab_, ac_ = ACT.get('b') or [], ACT.get('c') or []; kk = min(len(ab_), len(ac_))
dk_ = lambda q: (q.get('seen'), q.get('case'), q.get('neg'), q.get('donors'))
dd = next((x for x in range(kk) if dk_(ab_[x]) != dk_(ac_[x])), None)
print(f"[su smoke info] drawn records of b and c (sample order, negative, donors; every coin succeeds at p = 1) over {kk} hinge events: "
      + ('identical' if kk and dd is None else 'none to compare' if not kk else
         f'DIFFERENT from seen {dd + 1}: b {json.dumps(dk_(ab_[dd]), ensure_ascii=False)[:90]} c {json.dumps(dk_(ac_[dd]), ensure_ascii=False)[:90]}'))
if not kk or dd is not None:
    holds.append('pairing: ' + ('no hinge events of b and c to compare' if not kk else
                                f'the drawn records of b and c differ from seen {dd + 1} (sample order, negative or donors)'))
# pairing 2: the train-log records at seen <= 8 of a (EYES_SU unset; it logs no draws), b and c
at = lambda L_, x: next((q for q in L_ if q.get('seen') == x), {})
LOGS = (('a', la), ('b', lb), ('c', lc))
for x in range(1, 11):
    print(f'[su smoke info] seen {x}: ' + ' | '.join(f"{t} loss {at(L_, x).get('loss')} gap {at(L_, x).get('gap')} act {at(L_, x).get('hinge_active')}"
                                                    for t, L_ in LOGS)
          + (' (after the first optimiser step; the weights are 1 in the warm-up, so equal gradients give equal records; small '
             'differences are acceptable here)' if x > 8 else ''))
miss = [t for t, L_ in LOGS if not all(at(L_, x) for x in range(1, 9))]


def close(x, y, sc):
    """(within, |x - y|, |x - y| / sc): identical when TOL is 0, otherwise within TOL * sc or one unit of the 4th decimal"""
    if not (num(x) and num(y)):
        return x == y, 0.0, 0.0
    d = abs(x - y)
    return (d == 0.0 if TOL <= 0 else d <= max(TOL * sc, RND)), d, (d / sc if sc > 0 else (0.0 if d == 0 else math.inf))


far, flips, dmax = [], [], {'loss': [0.0, 0.0], 'gap': [0.0, 0.0]}
if not miss:
    for x in range(1, 9):
        ra = at(la, x)
        for t, L_ in LOGS[1:]:
            rt = at(L_, x); lsc = max(abs(ra.get('loss') or 0.0), abs(rt.get('loss') or 0.0))
            for f, sc in (('loss', lsc), ('gap', lsc + max(abs(ra.get('gap') or 0.0), abs(rt.get('gap') or 0.0)))):
                ok_, d, rr = close(ra.get(f), rt.get(f), sc); dmax[f] = [max(dmax[f][0], d), max(dmax[f][1], rr)]
                if not ok_:
                    far.append((x, f, t))
    ka = [at(la, x).get('hinge_active') for x in range(1, 9)]     # a's running share of active hinges: k / x, one value per count k
    ka = [round(v * x) if num(v) and abs(v * x - round(v * x)) < 0.01 * x else None for x, v in zip(range(1, 9), ka)]
    pa_ = [None if ka[k] is None or (k and ka[k - 1] is None) else ka[k] - (ka[k - 1] if k else 0) for k in range(8)]
    if any(v not in (0, 1) for v in pa_):
        miss.append('a (its hinge_active at seen <= 8 is not a running share of whole events)')
    for k in range(8 if not miss else 0):
        acts = {'a': pa_[k], 'b': ab_[k].get('active') if len(ab_) > k else None, 'c': ac_[k].get('active') if len(ac_) > k else None}
        if len(set(acts.values())) > 1:
            zs = [abs(q[k]['z']) for q in (ab_, ac_) if len(q) > k and num(q[k].get('z'))]
            ra = at(la, k + 1); zt = max(TOL * (abs(ra.get('loss') or 0.0) + abs(ra.get('gap') or 0.0)), RND) if TOL > 0 else -1.0
            flips.append((k + 1, acts, max(zs) if zs else None, bool(zs) and None not in acts.values() and max(zs) <= zt))
bad = [f for f in flips if not f[3]]; same = not miss and not far and not bad
print(f"[su smoke info] records at seen <= 8 against a (EYES_SU unset): loss max |diff| {dmax['loss'][0]:.2e} (relative {dmax['loss'][1]:.2e}); "
      f"gap max |diff| {dmax['gap'][0]:.2e} (relative to the log-probability scale {dmax['gap'][1]:.2e}); hinge activity "
      + ('identical' if not flips else 'differs at ' + ', '.join(f'seen {f[0]} (|z| {f[2]})' for f in flips))
      + f"; tolerance {TOL}{' (identical)' if TOL <= 0 else ''} -> {'within' if same else 'NOT within'}")
if not same:
    l1 = [at(L_, 1).get('loss') for _, L_ in LOGS]
    if miss:
        why = f"records at seen <= 8 missing in {','.join(miss)}"
    elif any(f[:2] == (1, 'loss') for f in far):
        why = (f'loss at seen 1 differs beyond the tolerance (a {l1[0]} b {l1[1]} c {l1[2]}); no U_B pass runs before it, so the runs '
               f'do not share their start weights, rows or sample order (or the kernels vary by more than {TOL})')
    elif far:
        why = (f'first difference beyond the tolerance at seen {far[0][0]} {far[0][1]} ({far[0][2]} vs a), loss at seen 1 within it: '
               f'the U_B passes move a random stream or carry state into the training passes')
    else:
        why = (f'the hinge activity differs at seen {bad[0][0]} ({bad[0][1]}) where |z| {bad[0][2]} is above the numeric tolerance')
    holds.append('pairing: ' + why)
eb, ec = {e['seen']: e for e in jl(B / 'su_u.jsonl' if B else None)}, {e['seen']: e for e in jl(C / 'su_u.jsonl' if C else None)}
wu = [x for x in sorted(set(eb) & set(ec)) if eb[x].get('state') == 'warm' and ec[x].get('state') == 'warm' and num(eb[x].get('u')) and num(ec[x].get('u'))]
du = max((abs(eb[x]['u'] - ec[x]['u']) / max(abs(eb[x]['u']), abs(ec[x]['u']), 1e-12) for x in wu), default=None)
print(f"[su smoke info] b against c over the warm-up (weights 1 in both, so the same run): {len(wu)} U_B events, U_B max relative "
      f"difference {'n/a' if du is None else f'{du:.2e}'}; activity identical: {all(eb[x].get('active') == ec[x].get('active') for x in wu)}")
sp = lambda L_: next((q.get('s_per_sample') for q in reversed(L_) if 's_per_sample' in q), None)
print(f'[su smoke info] s/sample at the last record: a {sp(la)} b {sp(lb)} c {sp(lc)} (hinge on every sample; a full run draws it on half)')
if fails:
    print('[su smoke] FAIL: ' + '; '.join(fails) + (' | also HOLD: ' + '; '.join(holds) if holds else ''))
else:
    print('[su smoke] HOLD: ' + '; '.join(holds) if holds else '[su smoke] PASS')
PY
cat $L/su_smoke_check_$T.log >> $OUT; res=$(tail -n 1 $L/su_smoke_check_$T.log)
if [ "$res" != "[su smoke] PASS" ]; then
  echo "[su smoke] nothing queued $(date -u +%H:%MZ). Check result: ${res:-none}. Errors in the logs: $(grep -hE 'Error|Traceback|SystemExit' $L/su_smoke_[abcd]_$T.log ${A:-/nonexistent}/train.log ${B:-/nonexistent}/train.log ${C:-/nonexistent}/train.log 2>/dev/null | tail -n 3 | cut -c1-250 | tr '\n' ' ')" >> $OUT
  exit 1
fi
gp=$(tr -cs '0-9' '\n' 2>/dev/null < $S/gpus.txt | grep . | sort -n | xargs)
[ "$gp" = "0 4" ] || { echo "[su smoke] HOLD: setup/gpus.txt reads '$gp', not '0 4'; nothing queued" >> $OUT; exit 1; }
$PY -I - >> $OUT 2>&1 <<'PY' || { echo "[su smoke] queueing failed; watcher not started $(date -u +%H:%MZ)" >> $OUT; exit 1; }
import os, shlex
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
kn = ''.join(f'{k}={shlex.quote(v)} ' for k, v in sorted(os.environ.items()) if k.startswith('EYES_SU_'))     # knobs of this check
add = [[str(k), f'eyes_{m}_{s}_1107', '26000', f'{kn}bash setup/eyes_job.sh {m} s{s} {{G}}'] for k, s in enumerate(('42', '1337', '2024'))
       for m in ('d256evcf3su', 'd256evcf3sushuf')]
add += [['3', f'suval_d256evcf3_{s}_1107', '20000', f'bash setup/suval_job.sh d256evcf3 s{s} {{G}}'] for s in ('7', '99', '314', '42', '1337', '2024')]
new = [a for a in add if a[1] not in have]; rows += new
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[su smoke] queued: ' + ' '.join(f'{a[1]}(prio {a[0]})' for a in new) + (f' | with {kn.strip()}' if kn else ''))
PY
(cd $V; exec setsid nohup bash $S/su_post.sh >> $L/su_post.log 2>&1 < /dev/null) > /dev/null 2>&1 &
echo "[su smoke] watcher su_post.sh started $(date -u +%H:%MZ)" >> $OUT
exit 0
