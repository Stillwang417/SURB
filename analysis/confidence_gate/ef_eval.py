"""Validation only. Analysis of an evidence-first (EF) model, i.e. the esd_ef.py gen/tf outputs in reveal_esd_train/eval/MODEL.

Descriptors come from the turn-1 findings, which were generated before any metadata was in context, so they are invariant by
construction. Two decision rules are scored: greedy text, and prior-corrected argmax over the findings opinions, tuned by
5-fold patient-grouped CV.

BI-RADS: the clipped in-context rule p_B(k) ∝ q_empty(k) exp(clip(log q_meta(k) - log q_empty(k), -B, B)) at the digit of the
conclusion written with an empty clinical turn; expected-ordinal decision with a CV shift.

Reported:
- accuracy vs the deployed decode, with a paired patient-clustered bootstrap;
- accuracy when the conclusion gets another patient's metadata (same findings; the reference stays the patient's own);
- a second license family, the ordinal Wasserstein ball W1(p, q_empty) <= eps (comb_w1), with its exact certificate;
- a third, the verification-gated Wasserstein license: the budget is eps_max when the metadata size agrees with the lesion box
  (gate_scores z <= the training percentile), 0 when it disagrees, and 0 or eps_max when it cannot be checked;
- BI-RADS flips under another patient's metadata and certificates: the loose one (distance to the rounding boundary > 5 tanh(B))
  and the exact one (the range of the expected ordinal over every clipped log-ratio vector in [-B, B]^6, found by a threshold
  search, stays inside one rounding cell);
- the multiplicative check: |log p_meta - log p_swap| <= 4B;
- AUROC of 1 - max q for wrong descriptor claims;
- three gate controls at the same budget: R (random gate with the verification gate's own pass rate), C (confidence gate: pass
  when max q_meta clears the quantile that gives that pass rate; CRAG-style) and O (oracle: own metadata always passes, another
  patient's never does);
- graded budgets from the same consistency score z: GG (eps_hi when z <= the training percentile pc, eps_lo up to the 90th
  percentile, 0 beyond or when unverifiable) and GC (eps_max * max(0, 1 - z / tau90), continuous).
The blank-frame cost is not computed here.
Env: EF_SWAP_RECORDS (another patient's prompts; default the motivating swap), EF_TF_DIR (default tf_val_nometa), EF_TAG
(suffix for the label and the json), so a hard-negative swap can be scored on its own teacher-forced outputs; EF_SWAP_KEY
(the q6 key read as the swapped condition, default swap; e.g. hard for licensed-chain tf files that hold several conditions).
Usage: ef_eval.py SEED MODEL"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X, esd_fuse as F, esd_dev_trained as T
from transformers import AutoTokenizer

D7 = X.D7; HI = {'4a', '4b', '4c', '5', '6'}; BB = [0.0, 1.0, 2.0, 3.0, 4.0, float('inf')]; EPS = [0.05, 0.1, 0.15, 0.25]
GATE = [(pct, em, eu) for pct in (80, 90, 95) for em in (0.1, 0.25, float('inf')) for eu in ('u0', 'umax')]
ROI_INDEX = (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/roi_crops/roi_index.jsonl')
SWAP_RECORDS = os.environ.get('EF_SWAP_RECORDS', (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv/val_swap.jsonl'))
SWAP_KEY = os.environ.get('EF_SWAP_KEY', 'swap')
CTRL = [('R', 0.1), ('C', 0.1), ('O', 0.1), ('R', 0.25), ('C', 0.25),
        ('GG', (50, 0.25, 0.1)), ('GG', (50, 0.5, 0.1)), ('GG', (25, 0.5, 0.1)), ('GC', 0.25), ('GC', 0.5)]
NLP = [('RCR', 0.0), ('CAD', -0.5), ('CAD', 0.5), ('CAD', 1.0)]   # transplanted NLP context-conflict baselines


def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def comb(q0, qm, B):
    if B == 0:
        return q0
    if not np.isfinite(B):
        return qm
    w = q0 * np.exp(np.clip(np.log(np.clip(qm, 1e-12, 1)) - np.log(np.clip(q0, 1e-12, 1)), -B, B))
    return w / w.sum(1, keepdims=True)


def comb_w1(q0, qm, eps):
    """Wasserstein license on the ordinal scale: p = q0 + t (qm - q0) with the largest t <= 1 such that W1(p, q0) <= eps.
    On a 1-D ordinal support W1 is the L1 distance between CDFs and scales linearly in t, so W1(p, q0) = min(W1(qm, q0), eps)."""
    if np.ndim(eps) == 0 and not np.isfinite(eps):
        return qm
    eps = np.asarray(eps, float); eps = eps[:, None] if eps.ndim == 1 else eps      # per-case budgets (gated license)
    w = np.abs(np.cumsum(qm, -1)[..., :-1] - np.cumsum(q0, -1)[..., :-1]).sum(-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(w > eps, eps / np.maximum(w, 1e-12), 1.0)
    return q0 + t * (qm - q0)


def gate_scores(rows, orig):
    """Image-metadata consistency for the gated license. For a frame with a lesion box (mask branch) and a metadata size a x b:
    s_size = |log(bw bh) - log(a b) - offset(frame resolution)|, the offset being the training median per resolution (pixel
    spacing), and s_ratio = |log(bw/bh) - log(a/b)|; z = s_size / sd_size + s_ratio / sd_ratio with the training sds.
    Returns the training z (own metadata) and z for each validation row under its own and under the swapped metadata
    (NaN when the frame has no lesion box or the metadata has no two-number size: unverifiable)."""
    import re
    from PIL import Image
    import esd_train as T0
    from esd_s2 import img_path
    from esd_ef import split_prompt
    roi = {}
    for line in open(ROI_INDEX, encoding='utf-8'):
        if line.strip():
            r = json.loads(line); roi[r['image_path']] = r
    size_cache = {}

    def ab(meta):
        f = dict(p.split('：', 1) for p in re.split('[；;]', meta or '') if '：' in p)
        z = [float(v) for v in re.findall(r'\d+(?:\.\d+)?', f.get('大小', ''))[:2]]
        return (z[0], z[1]) if len(z) == 2 and min(z) > 0 else None

    def geo(p):
        q = roi.get(p)
        if not q or q.get('empty') or 'box' not in q:
            return None
        x0, y0, x1, y1 = q['box']; bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            return None
        if p not in size_cache:
            size_cache[p] = Image.open(img_path(p)).size
        return np.log(bw), np.log(bh), size_cache[p]
    tr = []
    for line in open(f'{T0.MAN}/train.jsonl', encoding='utf-8'):
        if line.strip():
            r = json.loads(line); g = geo(r['image_path']); m = ab(split_prompt(r['input_prompt'])[1])
            if g and m:
                tr.append((g, m))
    d = np.array([g[0] + g[1] - np.log(m[0]) - np.log(m[1]) for g, m in tr]); res = [g[2] for g, m in tr]
    off = {}
    for key in set(res):
        ix = [i for i, r_ in enumerate(res) if r_ == key]
        if len(ix) >= 10:
            off[key] = float(np.median(d[ix]))
    glob = float(np.median(d)); offs = np.array([off.get(r_, glob) for r_ in res])
    s_size = np.abs(d - offs); s_ratio = np.array([abs((g[0] - g[1]) - (np.log(m[0]) - np.log(m[1]))) for g, m in tr])
    sd_s, sd_r = float(s_size.std()) + 1e-9, float(s_ratio.std()) + 1e-9; z_tr = s_size / sd_s + s_ratio / sd_r

    def z_of(p, meta):
        g, m = geo(p), ab(meta)
        if not g or not m:
            return np.nan
        o = off.get(g[2], glob)
        return abs(g[0] + g[1] - np.log(m[0]) - np.log(m[1]) - o) / sd_s + abs((g[0] - g[1]) - (np.log(m[0]) - np.log(m[1]))) / sd_r
    swap = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open(SWAP_RECORDS, encoding='utf-8') if l.strip()}
    z_own = np.array([z_of(orig[r['sid']]['image_path'], split_prompt(orig[r['sid']]['prompt'])[1]) for r in rows])
    z_swap = np.array([z_of(orig[r['sid']]['image_path'], split_prompt(swap[r['sid']])[1]) if r['sid'] in swap else np.nan for r in rows])
    return z_tr, z_own, z_swap


def e_range(q0, B):
    """exact [min, max] of sum_k k p(k) over p(k) ∝ q0(k) exp(r_k), r in [-B, B]^K: a ratio of linear functions over a box is
    extremal at a threshold assignment (r_k = +B above the threshold, -B below, or the reverse), so K + 1 thresholds suffice"""
    K = q0.shape[1]; k = np.arange(K); lo, hi = np.full(q0.shape[0], np.inf), np.full(q0.shape[0], -np.inf)
    for t in range(K + 1):
        for sgn in (1.0, -1.0):
            w = q0 * np.exp(np.where(k >= t, sgn * B, -sgn * B))[None]
            e = (w * k).sum(1) / w.sum(1); lo = np.minimum(lo, e); hi = np.maximum(hi, e)
    return lo, hi


def mets(P, ids):
    m = X.metrics(P, ids)
    neg = [i for i in ids if P[i][1].get('birads') in X.ORD and P[i][1]['birads'] not in HI]
    m['spec4a'] = float(np.mean([P[i][0].get('birads') not in HI for i in neg])) if neg else float('nan')
    return m


def auroc(score, wrong):
    score, wrong = np.asarray(score, float), np.asarray(wrong, bool)
    if wrong.all() or (~wrong).all():
        return float('nan')
    r = score.argsort().argsort() + 1.0
    return float((r[wrong].sum() - wrong.sum() * (wrong.sum() + 1) / 2) / (wrong.sum() * (~wrong).sum()))


def main():
    seed, model = sys.argv[1], sys.argv[2]; E = T.EV / model; tfdir = os.environ.get('EF_TF_DIR', 'tf_val_nometa')
    label = model + os.environ.get('EF_TAG', '')
    tok = AutoTokenizer.from_pretrained(os.environ.get('REVEAL_BASE', X.BASE), trust_remote_code=True, local_files_only=True)
    gen = jl(E / 'gen_val_nometa.jsonl'); orig = jl(f'{T.L}/r3/no6/{seed}/decode_val/full_test_predictions.jsonl')
    tf = {p.stem: torch.load(p, weights_only=False) for p in sorted((E / tfdir).glob('*.pt'))}
    sids = sorted(s for s in gen if s in tf and s in orig and all(c in tf[s]['q6'] for c in ('empty', 'meta', SWAP_KEY)))
    tm = X.build_token_maps(tok, [(tf[s], gen[s]['findings']) for s in sids])
    rows = []
    for s in sids:
        q, _ = X.llm_opinion(tf[s], gen[s]['findings'], tm)
        rows.append({'sid': s, 'pid': str(orig[s].get('patient_id')), 'ref': X.parse(orig[s]['reference_report']), 'q': q,
                     'text': T.fill(gen[s]['findings'] + gen[s]['conclusion0'], orig[s]['prompt'])})
    N = len(rows); ids = [r['sid'] for r in rows]; folds = F.group_folds(rows, 5)
    Pdep = {s: (X.parse(orig[s]['generated_report']), r['ref']) for s, r in zip(ids, rows)}
    Pg = {r['sid']: (X.parse(r['text']), r['ref']) for r in rows}
    Q6 = {c: np.stack([tf[s]['q6'][SWAP_KEY if c == 'swap' else c].double().numpy() for s in sids]) for c in ('empty', 'meta', 'swap')}
    QD = {}
    for s in D7:
        K = len(X.EXP_VOCAB[s]); A = np.full((N, K), 1.0 / K); ok = np.zeros(N, bool)
        for i, r in enumerate(rows):
            if r['q'].get(s) is not None:
                A[i] = F.q_to_expert(s, r['q'][s]); ok[i] = True
        QD[s] = (A, ok)
    out = {'n': N, 'deployed': mets(Pdep, ids), 'greedy': mets(Pg, ids), 'grid': {}}
    print(f"{label} n={N} deployed desc {out['deployed']['desc']:.4f} kappa {out['deployed']['kappa']:.4f} | EF greedy desc {out['greedy']['desc']:.4f} "
          f"kappa {out['greedy']['kappa']:.4f} sens {out['greedy']['sens4a']:.4f} spec {out['greedy']['spec4a']:.4f}", flush=True)
    wrong = np.concatenate([(QD[s][0].argmax(1) != np.array([F.ref_index(s, r) if F.ref_index(s, r) is not None else -1 for r in rows]))[
        QD[s][1] & (np.array([F.ref_index(s, r) is not None for r in rows]))] for s in D7])
    unc = np.concatenate([(1 - QD[s][0].max(1))[QD[s][1] & np.array([F.ref_index(s, r) is not None for r in rows])] for s in D7])
    out['auroc_wrong_desc_1-maxp'] = auroc(unc, wrong)
    Psys = {'greedy': Pg}
    z_tr, z_own, z_swap = gate_scores(rows, orig); vo, vs = ~np.isnan(z_own), ~np.isnan(z_swap)
    print(f"{label} gate: train z n={len(z_tr)}; verifiable own {vo.mean():.2f} swapped {vs.mean():.2f}; AUROC swapped-vs-own "
          f"{auroc(np.r_[z_swap[vs], z_own[vo]], np.r_[np.ones(vs.sum()), np.zeros(vo.sum())]):.3f}", flush=True)
    out['gate'] = {'n_train': int(len(z_tr)), 'verifiable_own': float(vo.mean()), 'verifiable_swap': float(vs.mean())}
    tau90 = float(np.percentile(z_tr, 90)); rate = float(np.where(vo, z_own <= tau90, False).mean())
    for kind, B in [('B', b) for b in BB] + [('W', e) for e in EPS] + [('G', g) for g in GATE] + CTRL + NLP:
        cf = comb if kind == 'B' else comb_w1; gs = ''
        if kind in ('R', 'C', 'O'):
            if kind == 'R':
                rg = np.random.default_rng(7); po, ps = rg.random(N) < rate, rg.random(N) < rate
            elif kind == 'C':
                co, cw = Q6['meta'].max(1), Q6['swap'].max(1); tc = float(np.quantile(co, 1 - rate)); po, ps = co >= tc, cw >= tc
            else:
                po, ps = np.ones(N, bool), np.zeros(N, bool)
            P = {s: QD[s][0] for s in D7}; P['birads'] = comb_w1(Q6['empty'], Q6['meta'], np.where(po, B, 0.0))
            PS = comb_w1(Q6['empty'], Q6['swap'], np.where(ps, B, 0.0)); gs = f" | own-pass {po.mean():.2f} swap-pass {ps.mean():.2f}"
        elif kind in ('GG', 'GC'):
            if kind == 'GG':
                pc, hi_, lo_ = B; tq = float(np.percentile(z_tr, pc))
                fb = lambda z, v: np.where(v, np.where(np.nan_to_num(z, nan=1e9) <= tq, hi_, np.where(np.nan_to_num(z, nan=1e9) <= tau90, lo_, 0.0)), 0.0)
            else:
                fb = lambda z, v: np.where(v, B * np.clip(1 - np.nan_to_num(z, nan=1e9) / tau90, 0, 1), 0.0)
            e_own, e_swap = fb(z_own, vo), fb(z_swap, vs)
            P = {s: QD[s][0] for s in D7}; P['birads'] = comb_w1(Q6['empty'], Q6['meta'], e_own); PS = comb_w1(Q6['empty'], Q6['swap'], e_swap)
            gs = f" | mean eps own {e_own.mean():.3f} swap {e_swap.mean():.3f}"
        elif kind == 'RCR':   # NLP baseline (Huang 2024, situated faithfulness): per case keep the more confident of the internal
            # (no-metadata) and the contextual (with-metadata) answer distributions
            ch = lambda qm: np.where((qm.max(1) >= Q6['empty'].max(1))[:, None], qm, Q6['empty'])
            P = {s: QD[s][0] for s in D7}; P['birads'] = ch(Q6['meta']); PS = ch(Q6['swap'])
            gs = f' | own takes context {np.mean(Q6["meta"].max(1) >= Q6["empty"].max(1)):.2f} swap {np.mean(Q6["swap"].max(1) >= Q6["empty"].max(1)):.2f}'
        elif kind == 'CAD':   # NLP baseline (Shi 2023 context-aware decoding; CCD in radiology): p ~ q_ctx^(1+a) q_none^(-a), fixed a
            cad = lambda qm: (lambda x: x / x.sum(1, keepdims=True))(np.exp((1 + B) * np.log(np.clip(qm, 1e-12, 1)) - B * np.log(np.clip(Q6['empty'], 1e-12, 1))))
            P = {s: QD[s][0] for s in D7}; P['birads'] = cad(Q6['meta']); PS = cad(Q6['swap'])
        elif kind == 'G':
            pct, em, eu = B; tau = float(np.percentile(z_tr, pct)); eun = 0.0 if eu == 'u0' else em
            e_own = np.where(vo, np.where(z_own <= tau, em, 0.0), eun); e_swap = np.where(vs, np.where(z_swap <= tau, em, 0.0), eun)
            P = {s: QD[s][0] for s in D7}; P['birads'] = comb_w1(Q6['empty'], Q6['meta'], e_own); PS = comb_w1(Q6['empty'], Q6['swap'], e_swap)
        else:
            P = {s: QD[s][0] for s in D7}; P['birads'] = cf(Q6['empty'], Q6['meta'], B); PS = cf(Q6['empty'], Q6['swap'], B)
        offs = [None] * N
        for k in range(5):
            tr = [i for i in range(N) if folds[i] != k]; rs = [rows[i] for i in tr]; o = {}
            for s in X.SLOTS:
                m = [j for j, r in enumerate(rs) if F.ref_index(s, r) is not None]; Ps = P[s][tr][m]; rr = [rs[j] for j in m]
                if s == 'birads':
                    o[s], _ = F.tune_offsets(Ps, rr, s, mode='mean')
                else:
                    y = [F.ref_index(s, r) for r in rr]; c = np.bincount(y, minlength=Ps.shape[1]) + 1.0
                    o[s], _ = F.tune_offsets(Ps, rr, s, mode='prior', prior=c / c.sum())
            for i in range(N):
                if folds[i] == k:
                    offs[i] = o
        sh = np.array([o['birads'] for o in offs])
        dec = lambda p: np.clip(np.floor((p * np.arange(6)).sum(1) + sh + 0.5), 0, 5).astype(int)
        Db, Ds = dec(P['birads']), dec(PS)
        lab = []
        for i, r in enumerate(rows):
            l = {'birads': X.BI[int(Db[i])]}
            for s in D7:
                if QD[s][1][i]:
                    l[s] = F.to_report(s, int((np.log(np.clip(P[s][i], 1e-9, 1)) + offs[i][s]).argmax()), r)
            lab.append(l)
        Pf = {r['sid']: (X.parse(X.rewrite(r['text'], l)), r['ref']) for r, l in zip(rows, lab)}
        m = mets(Pf, ids); key = f'{kind}{B[0]}/{B[1]}/{B[2]}' if kind in ('G', 'GG') else f'{kind}{B}'
        if kind != 'G' or B[0] == 90:
            Psys[key] = Pf
        labs = [dict(l, birads=X.BI[int(Ds[i])]) for i, l in enumerate(lab)]          # same report, BI-RADS decided under another patient's metadata
        ms = mets({r['sid']: (X.parse(X.rewrite(r['text'], l)), r['ref']) for r, l in zip(rows, labs)}, ids)
        E0 = (Q6['empty'] * np.arange(6)).sum(1) + sh
        cert = (np.min(np.abs(E0[:, None] - (np.arange(5) + 0.5)[None]), 1) > 5 * np.tanh(B)) if (kind == 'B' and np.isfinite(B)) else np.zeros(N, bool)
        if kind in ('W', 'G', 'R', 'C', 'O', 'GG', 'GC'):   # |E_p - E_q0| <= W1(p, q0) <= eps, and the bound is attainable: exact certificate
            em = B[1] if kind in ('G', 'GG') else B   # gated: any metadata that passes the gate may use the full budget
            rd = lambda e: np.clip(np.floor(e + 0.5), 0, 5)
            cert = (rd(E0 - em) == rd(E0 + em)) if np.isfinite(em) else np.zeros(N, bool); xcert = cert
        elif kind == 'B' and np.isfinite(B):
            lo, hi = e_range(Q6['empty'], B); rd = lambda e: np.clip(np.floor(e + sh + 0.5), 0, 5)
            xcert = rd(lo + 0) == rd(hi + 0)
        else:
            xcert = np.zeros(N, bool)
        flips = Db != Ds
        mult = float(np.abs(np.log(np.clip(P['birads'], 1e-12, 1)) - np.log(np.clip(PS, 1e-12, 1))).max() - 4 * B) if kind == 'B' and np.isfinite(B) and B > 0 else 0.0
        if kind == 'G':
            gs = f" | gate own-rejected {np.mean(z_own[vo] > tau):.2f} swap-rejected {np.mean(z_swap[vs] > tau):.2f}"
        out['grid'][key] = {'metrics': m, 'swap_metrics': ms, 'bi_cert': float(cert.mean()), 'bi_cert_exact': float(xcert.mean()), 'bi_swap_flip': float(flips.mean()),
                            'certified_flips': int((flips & cert).sum()), 'exact_certified_flips': int((flips & xcert).sum()),
                            'mult_minus_4B': mult}
        print(f"{label} {key:6s} desc {m['desc']:.4f} kappa {m['kappa']:.4f} sens {m['sens4a']:.4f} spec {m['spec4a']:.4f} | wrong-meta kappa {ms['kappa']:.4f} sens {ms['sens4a']:.4f} | BI cert {100 * cert.mean():.0f}% "
              f"exact {100 * xcert.mean():.0f}% swap flips {100 * flips.mean():.1f}% certflips {int((flips & cert).sum())}/{int((flips & xcert).sum())} | mult-4B {mult:+.2e}{gs}", flush=True)
    pats = sorted(set(r['pid'] for r in rows)); by = {}
    for r in rows:
        by.setdefault(r['pid'], []).append(r['sid'])
    rng = np.random.default_rng(20260729); boot = {k: {mm: [] for mm in ('desc', 'kappa', 'sens4a')} for k in Psys}
    for _ in range(2000):
        dr = rng.choice(len(pats), len(pats)); bid = [s for i in dr for s in by[pats[i]]]; d0 = X.metrics(Pdep, bid)
        for k, Pk in Psys.items():
            mk = X.metrics(Pk, bid)
            for mm in boot[k]:
                boot[k][mm].append(mk[mm] - d0[mm])
    out['diff_vs_deployed'] = {k: {mm: [float(np.nanmean(v)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for mm, v in d.items()} for k, d in boot.items()}
    for k, v in out['diff_vs_deployed'].items():
        print(f"  {label} {k:6s} vs deployed: desc {v['desc'][0]:+.4f} [{v['desc'][1]:+.4f},{v['desc'][2]:+.4f}] kappa {v['kappa'][0]:+.4f} [{v['kappa'][1]:+.4f},{v['kappa'][2]:+.4f}]", flush=True)
    print(f"{label} AUROC(1-maxp, wrong descriptor claims) {out['auroc_wrong_desc_1-maxp']:.3f}", flush=True)
    json.dump(out, open((__import__('os').environ['SURB_ROOT'] + f'/reveal_esd/out/ef_eval_{label}.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
