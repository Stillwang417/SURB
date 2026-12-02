#!/usr/bin/env python3
"""Licensed chain with image evidence (innovation 3). Validation only until the final frozen test.

The report is written in steps, and each step sees only what it is licensed to see.
  look      turn 1: the image, the glasses' evidence line (eyes.evid_line over the cross-fitted g_cfb probabilities,
            evid_gcfb.jsonl) and the instruction, no record -> findings (placeholder form, as in esd_lc.py).
  verify    not written by the generator: the frozen glasses' IGCA posterior that the record's size belongs to this image,
            pi = sigmoid(logit(1 - p_err) + log N(a; mu, sd) - log e(a)) (lce_pre.pi_of). Training rows use the fold model that
            held them out, validation rows the five-fold mean. Verdict yes iff pi >= 0.5; na when the record has no size.
  conclude  a rebuilt context: turn 1, the findings, then a turn with the licensed size and the verdict only. A size that passes
            enters as its own value, otherwise the image measurement (esd_lc.Geo). No other record field (age, side, clock
            position) ever enters the conclusion's context.
            --conc_ctx slots: the conclusion does not read the findings. Its one user turn is the image, the evidence line, the
            instruction and the licensed turn (the typed slots), so its inputs are the same machine outputs in training and at
            test (the evidence line is cross-fitted on the training rows) and the free-text handoff is gone.
Training: the d256evcf3 recipe (deployed adapter, 1 epoch, lr 5e-5, image-necessity hinge with size-quintile matched negatives)
on the chain layout. The record in the conclusion turn is the row's own (1 - p_swap - p_none), another patient's (p_swap) or
none (p_none). The hinge scores the two-turn target under a matched negative image, with that image's own evidence line, against
the true image: same findings, same licensed turn. Optional decision-level terms as esd_lc (--dec_w, --ord_w). With slots the
findings and the conclusion are two sequences; their cross-entropies and the hinge's log-probabilities are token-weighted, so
they count as they would inside one two-turn sequence.
gen: findings greedy; conclusion0 greedy under the measured size and 无法核对.
tf: the six-class BI-RADS distribution at the conclusion digit under each record condition, with that condition's verdict and
licensed size written into the conclusion turn, the conclusion prefix and the findings (esd_lc --size_text licensed), and pi. With --image_cond blank (the
blank-image records) every verdict is na: an image that shows nothing cannot check the record.
Subcommands: train | gen | tf
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lc as LC
import eyes as E
import lce_pre_ho as LP
import esd_sp as SP
from scipy.stats import gaussian_kde

T0, G, s5, X = LC.T0, LC.G, LC.s5, LC.X
EVID_FILE = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/eyes/evid_gcfb.jsonl')
DEPLOYED_ADAPTER = (__import__('os').environ['SURB_ROOT'] + '/lexfix/interp/{seed}_a0.5/lora_adapter')
CONC = LC.T_CONC['rule']
EVID, BLANK = {}, None
for _l in open(EVID_FILE, encoding='utf-8'):
    if _l.strip():
        _q = json.loads(_l); EVID[_q['img']] = _q; EVID[str(LC.img_path(_q['img']))] = _q
        if _q.get('split') == 'blank':
            BLANK = _q


import os as _os   # held-out: evidence of frames outside train/val; never overrides a development line
if _os.environ.get('HO_EVID_EXTRA'):
    for _l in open(_os.environ['HO_EVID_EXTRA'], encoding='utf-8'):
        if _l.strip():
            _q = json.loads(_l); EVID.setdefault(_q['img'], _q); EVID.setdefault(str(LC.img_path(_q['img'])), _q)


def t1_of(t1, image_path):
    """the instruction with the evidence line of the image actually shown in front"""
    q = EVID.get(image_path) or EVID.get(str(LC.img_path(image_path)))
    if q is None and BLANK is not None and Path(LC.img_path(image_path)).name == Path(LC.img_path(BLANK['img'])).name:
        q = BLANK
    if q is None:
        raise SystemExit(f'no image evidence for {image_path}')
    return E.evid_line(q) + t1


class Verifier:
    """the frozen glasses' IGCA check of the record's size (lce_pre)"""

    def __init__(self, p_err):
        self.p_err = p_err; self.tr, self.va = LP.load_glasses()
        rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
        la = [LC.meta_ab(LC.split_prompt(r['input_prompt'])[1]) for r in rows if r.get('image_path')]
        self.kde = gaussian_kde(np.array([math.log(a[0] * a[1]) for a in la if a]))

    def check(self, sid, meta, split):
        q = (self.tr if split == 'train' else self.va).get(str(sid))
        p = None if q is None else LP.pi_of(q, meta, self.kde, self.p_err)
        return ('na' if p is None else ('yes' if p >= 0.5 else 'no')), p


def negatives(rows):
    """esd_eyes.negatives (size): same quintile of recorded log area, another patient, and a different BI-RADS group or at
    least two different descriptors"""
    keys = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo'); info = []
    for r in rows:
        ab = LC.meta_ab(LC.split_prompt(r['input_prompt'])[1]); p = X.parse(r['reference_report']); b = str(p.get('birads'))
        info.append((np.log(ab[0] * ab[1]) if ab else None, [str(p.get(k)) for k in keys], 'hi' if b in ('4a', '4b', '4c', '5', '6') else b))
    la = np.array([v[0] for v in info if v[0] is not None]); edges = np.quantile(la, [0.2, 0.4, 0.6, 0.8]) if len(la) else []
    q = [-1 if v[0] is None else int(np.searchsorted(edges, v[0])) for v in info]; by = {}
    for i, b in enumerate(q):
        by.setdefault(b, []).append(i)
    neg = {}
    for i, r in enumerate(rows):
        c = [j for j in by[q[i]] if str(rows[j]['patient_id']) != str(r['patient_id'])
             and (info[j][2] != info[i][2] or sum(x != y for x, y in zip(info[j][1], info[i][1])) >= 2)]
        if c:
            neg[i] = c
    return neg


def ntok(batch):
    return int((batch['labels'][0][1:] != -100).sum())


def chain_loss2(model, proc, batch, dec_w, ord_w, digit_ids):
    """esd_lc.chain_loss split into (mean token cross-entropy, decision-level terms); the hinge compares log-probabilities"""
    o = model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
    ids, lab = batch['input_ids'][0], batch['labels'][0]; off = o.logits.shape[1] - len(ids)
    pos = torch.nonzero(lab[1:] != -100).squeeze(1)
    lp = torch.log_softmax(o.logits[0, off + pos].float(), -1)
    ce = -lp.gather(1, lab[1:][pos].unsqueeze(1)).mean(); loss = ce * 0
    if (dec_w or ord_w) and '_digit' in batch:
        j, dstar, sub = batch['_digit']
        if 0 < j < len(ids) and int(ids[j]) in [g[0] for g in digit_ids]:
            l0 = torch.log_softmax(o.logits[0, off + j - 1].float(), -1)
            if dec_w:
                loss = loss + dec_w * (-l0[ids[j]])
                if sub is not None and j + 1 < len(ids):
                    loss = loss + dec_w * (-torch.log_softmax(o.logits[0, off + j].float(), -1)[ids[j + 1]])
            if ord_w:
                q = torch.softmax(torch.stack([torch.logsumexp(l0[g], 0) for g in digit_ids]), -1)
                loss = loss + ord_w * (q * (torch.arange(4, device=q.device, dtype=q.dtype) - dstar).abs()).sum() / 3.0
    return ce, loss


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); p_cf, m_cf, w_cf = a.cf
    cfg = {'lesion': 'none', 'noevid': False, 'format': 'licensed_chain_evidence', 'mode': 'rule', 'lic_value': True, 'p_err': a.p_err,
           'evid': EVID_FILE, 'cf': a.cf, 'p_swap': a.p_swap, 'p_none': a.p_none, 'dec_w': a.dec_w, 'ord_w': a.ord_w, 'conc_ctx': a.conc_ctx}
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256)
    model = SP.load_model(None, a.seed, base_adapter=DEPLOYED_ADAPTER.format(seed=a.seed), trainable=True); model.config.use_cache = False
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(LC.img_path(r['image_path'])).exists() and LC.split_target(r['reference_report'])[0]]
    geo = LC.Geo(rows); ver = Verifier(a.p_err)
    pool = [(str(r.get('patient_id')), LC.split_prompt(r['input_prompt'])[1]) for r in rows]
    random.shuffle(rows); NEG = negatives(rows) if p_cf > 0 else {}
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'layout': cfg, 'base': str(G.BASE), 'n_rows': len(rows), 'n_with_negative': len(NEG), 'geo': geo.stats},
              open(out / 'run_config.json', 'w'), indent=1)
    print(json.dumps({'rows': len(rows), 'with_negative': len(NEG), 'geo': geo.stats}), flush=True)
    tok = proc.tokenizer; digit_ids = [[i for i in tok(d, add_special_tokens=False)['input_ids'][:1]] for d in '2345']
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time()
    agg, gap, act, gapf, gapc = [], [], [], [], []; cnt = {'yes': 0, 'no': 0, 'na': 0}
    for ep in range(a.epochs):
        for i, r in enumerate(rows):
            if a.max_steps and n >= a.max_steps:
                break
            t1, own = LC.split_prompt(r['input_prompt']); f, c = LC.split_target(r['reference_report'])
            ims = LC.images_of(r, cfg, {}); m = geo.measure(r['image_path']); u = random.random()
            if u < a.p_none:
                meta = LC.EMPTY_META
            elif u < a.p_none + a.p_swap:
                pid = str(r.get('patient_id')); j = random.randrange(len(pool))
                while pool[j][0] == pid:
                    j = random.randrange(len(pool))
                meta = pool[j][1]
            else:
                meta = own
            v, _ = ver.check(r['sample_id'], meta, 'train'); cnt[v] += 1
            lic = LC.meta_ab(meta) if v == 'yes' else m
            c2 = CONC.format(m=LC.Geo.text(lic), v=LC.VTXT[v]); t1e = t1_of(t1, r['image_path'])
            if a.conc_ctx == 'slots':   # findings and conclusion as two sequences, token-weighted as inside one
                bf = LC.build_seq(proc, ims, t1e, target=f, device=dev); bc = LC.build_seq(proc, ims, t1e + c2, target=c, device=dev, digit=True)
                nf, nc = ntok(bf), ntok(bc); wf, wc = nf / (nf + nc), nc / (nf + nc)
                cef, _ = chain_loss2(model, proc, bf, 0.0, 0.0, digit_ids); (wf * cef / a.accum).backward()
                cec, dec = chain_loss2(model, proc, bc, a.dec_w, a.ord_w, digit_ids); ((wc * cec + dec) / a.accum).backward()
                ce = wf * float(cef) + wc * float(cec); agg.append(ce + float(dec))
            else:
                ce_t, dec = chain_loss2(model, proc, LC.build_seq(proc, ims, t1e, f, c2, target=c, label_findings=True, device=dev, digit=True),
                                        a.dec_w, a.ord_w, digit_ids)
                ((ce_t + dec) / a.accum).backward(); ce = float(ce_t); agg.append(ce + float(dec))
            if i in NEG and random.random() < p_cf:
                qr = rows[random.choice(NEG[i])]; imn, t1n = LC.images_of(qr, cfg, {}), t1_of(t1, qr['image_path'])
                if a.conc_ctx == 'slots':
                    lpf = LC.token_lp(model, proc, LC.build_seq(proc, imn, t1n, target=f, device=dev)).mean()
                    lpc = LC.token_lp(model, proc, LC.build_seq(proc, imn, t1n + c2, target=c, device=dev)).mean()
                    lpn = wf * lpf + wc * lpc; gapf.append(-float(cef) - float(lpf)); gapc.append(-float(cec) - float(lpc))
                else:
                    lpn = LC.token_lp(model, proc, LC.build_seq(proc, imn, t1n, f, c2, target=c, label_findings=True, device=dev)).mean()
                h = torch.relu(m_cf - (-ce - lpn)); (w_cf * h / a.accum).backward()
                gap.append(-ce - float(lpn)); act.append(float(float(h) > 0))
            n += 1
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                rec = {'seen': n, 'step': step, 'loss': round(float(np.mean(agg[-50:])), 4), 'gap': round(float(np.mean(gap[-50:])), 4) if gap else None,
                       'hinge_active': round(float(np.mean(act[-50:])), 3) if act else None, 's_per_sample': round((time.time() - t0) / n, 3),
                       'verdicts': dict(cnt)}
                if gapf:
                    rec.update({'gap_findings': round(float(np.mean(gapf[-50:])), 4), 'gap_conclusion': round(float(np.mean(gapc[-50:])), 4)})
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    print('DONE seen', n, 'steps', step, f'{(time.time() - t0) / max(1, n):.2f}s/sample', 'verdicts', json.dumps(cnt), flush=True)


@torch.no_grad()
def cmd_gen(a):
    cfg, proc, model, geo = LC.setup_eval(a.model_dir)
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()][:a.limit or None]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        for line in out.open(encoding='utf-8'):
            try:
                done.add(str(json.loads(line)['sample_id']))
            except Exception:
                pass
    mine = [r for r in recs if str(r['sample_id']) not in done and LC.in_shard(r['sample_id'], a.shard, a.nshard)]
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with out.open('a', encoding='utf-8') as f:
        for k, r in enumerate(mine, 1):
            t1, _ = LC.split_prompt(r['prompt']); t1e = t1_of(t1, r['image_path']); ims = LC.images_of(r, cfg, {})
            find = LC.greedy(model, proc, LC.build_seq(proc, ims, t1e, device='cuda'))
            m = geo.measure(r['image_path']); c2 = CONC.format(m=LC.Geo.text(m), v=LC.VTXT['na'])
            if cfg.get('conc_ctx', 'findings') == 'slots':
                conc = LC.greedy(model, proc, LC.build_seq(proc, ims, t1e + c2, device='cuda'), 60)
            else:
                conc = LC.greedy(model, proc, LC.build_seq(proc, ims, t1e, find, c2, device='cuda'), 60)
            f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'image_path': r['image_path'],
                                'prompt': r['prompt'], 'reference_report': r.get('reference_report', ''), 'findings': find, 'conclusion0': conc,
                                'generated_report': find + conc, 'meas': LC.Geo.text(m), 'layout': cfg}, ensure_ascii=False) + '\n'); f.flush()
            if k % 20 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def q6_slots(model, proc, ims, ctx, pre, digit_ids, SUBIDS, four):
    """esd_lc.q6_digit for a conclusion whose one user turn is ctx (no findings turn)"""
    tok = proc.tokenizer; mi2 = proc.model_input_keys(LC.build_seq(proc, ims, ctx, device='cuda'))
    pid = tok(pre, add_special_tokens=False)['input_ids']
    ids2 = torch.cat([mi2['input_ids'], torch.tensor([pid + [four]], device='cuda', dtype=mi2['input_ids'].dtype)], 1)
    ex2 = {kk: v for kk, v in mi2.items() if kk not in ('input_ids', 'attention_mask')}
    o2 = model(input_ids=ids2, attention_mask=torch.ones_like(ids2), use_cache=False, return_dict=True, **ex2)
    lg2 = torch.log_softmax(o2.logits[0, -2:].float(), -1)          # [-2]: the digit position; [-1]: after "4"
    dig = torch.softmax(torch.stack([torch.logsumexp(lg2[0, i_], 0) for i_ in digit_ids]), -1)
    sub = torch.softmax(torch.stack([torch.logsumexp(lg2[1, i_], 0) for i_ in SUBIDS]), -1)
    return torch.cat([dig[:2], dig[2] * sub, dig[3:]]).cpu()


@torch.no_grad()
def cmd_tf(a):
    cfg, proc, model, geo = LC.setup_eval(a.model_dir); tok = proc.tokenizer; ver = Verifier(cfg['p_err'])
    conds = {}
    for spec in (a.conds or '').split(','):
        if '=' in spec:
            name, p = spec.split('=', 1)
            conds[name] = {str(json.loads(l)['sample_id']): LC.split_prompt(json.loads(l)['prompt'])[1] for l in open(p, encoding='utf-8') if l.strip()}
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()][:a.limit or None]
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    mine = [r for r in recs if (r.get('findings') or '').strip() and not (od / f"{r['sample_id']}.pt").exists() and LC.in_shard(r['sample_id'], a.shard, a.nshard)]
    digit_ids = [[i for i in tok(d, add_special_tokens=False)['input_ids'][:1]] for d in '2345']
    from esd_train2 import sub_token_ids
    SUBIDS = sub_token_ids(tok); four = tok('4', add_special_tokens=False)['input_ids'][0]; t0 = time.time(); nsz = [0, 0, 0, 0]
    for k, r in enumerate(mine, 1):
        sid = str(r['sample_id']); t1, own = LC.split_prompt(r['prompt']); t1e = t1_of(t1, r['image_path']); ims = LC.images_of(r, cfg, {})
        find, conc = r['findings'], r['conclusion0']
        if a.find_src == 'ref':   # step intervention: the reference findings replace the generated ones
            find = LC.split_target(r.get('reference_report', ''))[0] or find
        m = geo.measure(r['image_path']); md = G.BIRADS_DIGIT.search(conc)
        rec = {'sample_id': sid, 'q6': {}, 'lic': {}, 'pi': {}, 'verdict': {}, 'meas': LC.Geo.text(m), 'find_src': a.find_src, 'image_cond': a.image_cond}
        if md:
            pre0 = conc[:md.start(1)]
        else:   # no digit in conclusion0 (seen in smoke runs): read the digit after an explicit BI-RADS prefix
            pre0 = conc.rstrip('。\n ') + '，BI-RADS '; nsz[3] += 1
        nsz[0] += 1; nsz[1] += bool(LC.SZ.search(pre0)); nsz[2] += bool(LC.SZ.search(find))
        metas = {'own': own, 'empty': LC.EMPTY_META}
        metas.update({name: dd[sid] for name, dd in conds.items() if sid in dd})
        cache = {}
        for name, meta in metas.items():
            v, p = ver.check(sid, meta, 'val') if a.image_cond == 'own' else ('na', None)
            ab = LC.meta_ab(meta) if v == 'yes' else None
            lic = ab if ab else m; key = (LC.Geo.text(lic), v)
            if key not in cache:
                pre, fd = pre0, find
                if lic:
                    pre, fd = LC.sub_size(pre, lic), LC.sub_size(find, lic)
                c2 = CONC.format(m=key[0], v=LC.VTXT[v])
                if cfg.get('conc_ctx', 'findings') == 'slots':
                    cache[key] = q6_slots(model, proc, ims, t1e + c2, pre, digit_ids, SUBIDS, four)
                else:
                    cache[key] = LC.q6_digit(model, proc, ims, t1e, fd, c2, pre, digit_ids, SUBIDS, four)
            rec['q6'][name] = cache[key]; rec['lic'][name] = key; rec['pi'][name] = p; rec['verdict'][name] = v
        torch.save(rec, od / f'{sid}.pt')
        if k % 20 == 0:
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), f'size mentions: conclusion prefix {nsz[1]}/{nsz[0]}, findings {nsz[2]}/{nsz[0]}; no digit in conclusion0 {nsz[3]}', flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--seed', default='s42'); t.add_argument('--p_err', type=float, default=0.2)
    t.add_argument('--cf', type=float, nargs=3, default=[0.5, 0.1, 1.0], help='hinge: apply probability, margin, weight')
    t.add_argument('--p_swap', type=float, default=0.4); t.add_argument('--p_none', type=float, default=0.1)
    t.add_argument('--dec_w', type=float, default=0.0); t.add_argument('--ord_w', type=float, default=0.0)
    t.add_argument('--lr', type=float, default=5e-5); t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    t.add_argument('--conc_ctx', default='findings', choices=['findings', 'slots'], help='slots: the conclusion does not read the findings')
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    g.add_argument('--limit', type=int, default=0)
    f = sub.add_parser('tf'); f.add_argument('--model_dir', required=True); f.add_argument('--records', required=True)
    f.add_argument('--conds', default='', help='extra record conditions name=records.jsonl,...'); f.add_argument('--out_dir', required=True)
    f.add_argument('--shard', type=int, default=0); f.add_argument('--nshard', type=int, default=1); f.add_argument('--limit', type=int, default=0)
    f.add_argument('--find_src', default='gen', choices=['gen', 'ref'])
    f.add_argument('--image_cond', default='own', choices=['own', 'blank'], help='blank: the shown image cannot check the record (verdict na)')
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen, 'tf': cmd_tf}[a.cmd](a)


if __name__ == '__main__':
    main()
