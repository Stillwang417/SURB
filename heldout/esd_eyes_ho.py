#!/usr/bin/env python3
"""esd_sp (the deployed single-prompt recipe, fresh LoRA) wearing the ultrasound glasses of eyes.py. Same CLI as esd_sp:
train | gen. The glasses come from EYES_* (see eyes.py): train writes them into run_config.json and gen refuses to decode an
adapter with other glasses. With no EYES_* set this is exactly the deployed preprocessing (256-px thumbnail, frame only)."""
import argparse, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes as E
import esd_train as T0
CFG = E.cfg_from_env()
E.patch_processor(CFG, T0.s5)
import esd_sp as SP
import esd_ef
from esd_s2 import img_path
BOX = E.load_boxes(img_path)


EVID, CUR = {}, {'img': None}
if CFG.get('evid'):
    for _l in open(CFG['evid'], encoding='utf-8'):
        if _l.strip():
            _q = json.loads(_l); EVID[_q['img']] = _q; EVID[str(img_path(_q['img']))] = _q


import os as _os   # held-out: evidence of frames outside train/val; never overrides a development line
if _os.environ.get('HO_EVID_EXTRA'):
    for _l in open(_os.environ['HO_EVID_EXTRA'], encoding='utf-8'):
        if _l.strip():
            _q = json.loads(_l); EVID.setdefault(_q['img'], _q); EVID.setdefault(str(img_path(_q['img'])), _q)


def images_of(rec, cfg, roi, blank=False):
    p = T0.G.BLANK_IMG if blank else img_path(rec['image_path'])
    CUR['img'] = T0.G.BLANK_IMG if blank else rec['image_path']      # the image whose evidence build_one writes into the prompt
    b = None if blank else (BOX.get(rec['image_path']) or BOX.get(str(p)))
    return E.views_of(p, b, CFG)


SP.images_of = images_of
_build_one = SP.build_one


def build_one(proc, imgs, prompt, target=None, device=None):
    if CFG.get('evid'):
        q = EVID.get(CUR['img']) or EVID.get(str(img_path(CUR['img'])))
        if q is None:
            raise SystemExit(f'no image evidence for {CUR["img"]}')
        prompt = E.evid_line(q) + prompt
    return _build_one(proc, imgs, prompt, target, device=device)


SP.build_one = build_one


def token_lp(model, proc, batch):
    o = SP.model_fwd(model, proc, batch) if hasattr(SP, 'model_fwd') else model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
    ids, lab = batch['input_ids'][0], batch['labels'][0]; off = o.logits.shape[1] - len(ids)
    pos = torch.nonzero(lab[1:] != -100).squeeze(1)
    lp = torch.log_softmax(o.logits[0, off + pos].float(), -1)
    return lp.gather(1, lab[1:][pos].unsqueeze(1)).mean()


def negatives(rows, mode="size"):
    """metadata-matched hard negatives: same quintile of recorded log area, another patient, and a different BI-RADS group or
    at least two different descriptors. mode "random" (EYES_CFNEG=random): any other patient's image, no matching (the
    mDPO / MMed-RAG style control); its candidates are drawn at use time"""
    if mode == "random":
        return {i: None for i in range(len(rows))}
    from esd_lc import meta_ab
    from esd_ef import split_prompt
    keys = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo'); info = []
    for r in rows:
        ab = meta_ab(split_prompt(r['input_prompt'])[1]); p = T0.X.parse(r['reference_report']); b = str(p.get('birads'))
        info.append((np.log(ab[0] * ab[1]) if ab else None, [str(p.get(k)) for k in keys], 'hi' if b in ('4a', '4b', '4c', '5', '6') else b))
    la = np.array([v[0] for v in info if v[0] is not None]); edges = np.quantile(la, [0.2, 0.4, 0.6, 0.8]) if len(la) else []
    q = [-1 if v[0] is None else int(np.searchsorted(edges, v[0])) for v in info]; by = {}    # -1: no recorded size
    for i, b in enumerate(q):
        by.setdefault(b, []).append(i)
    neg = {}
    for i, r in enumerate(rows):
        c = [j for j in by[q[i]] if str(rows[j]['patient_id']) != str(r['patient_id'])
             and (info[j][2] != info[i][2] or sum(a != b for a, b in zip(info[j][1], info[i][1])) >= 2)]
        if c:
            neg[i] = c
    return neg


DEPLOYED_ADAPTER = (__import__('os').environ['SURB_ROOT'] + '/lexfix/interp/{seed}_a0.5/lora_adapter')


def swap_meta(prompt, donor):
    """the prompt with its metadata segment's content replaced by the donor prompt's (EYES_SWAPAUG)"""
    m, d = esd_ef.META_SEG.search(prompt), esd_ef.META_SEG.search(donor)
    if not m or not d:
        return prompt
    return prompt[:m.start(1)] + d.group(1) + prompt[m.end(1):]


def cmd_train_eyes(a):
    """esd_sp's training loop, plus the optional image-necessity hinge (EYES_CF) and the optional start from the deployed
    adapter (EYES_INIT=deployed); without either it is esd_sp train. EYES_SWAPAUG=p (10-22, the Words or Vision baseline): with
    probability p the training prompt carries another patient's record (random donor, same image, same target report)"""
    p_cf, m_cf, w_cf = CFG.get('cf', [0.0, 0.0, 0.0]); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); cfg = {'lesion': 'none', 'noevid': False, 'format': 'single_prompt_with_metadata'}
    proc = T0.s5.HuluMedProcessorCompat(T0.G.BASE, image_max_size=256)
    init = CFG.get('init', 'fresh')
    model = SP.load_model('fresh', a.seed) if init == 'fresh' else SP.load_model(None, a.seed, base_adapter=DEPLOYED_ADAPTER.format(seed=a.seed), trainable=True)
    model.config.use_cache = False
    if CFG.get('enc'):
        print('[eyes] glasses encoder tensors loaded:', E.wear_glasses(model, CFG['enc']), flush=True)
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
    neg_mode = os.environ.get("EYES_CFNEG", "size"); random.shuffle(rows); NEG = negatives(rows, neg_mode) if p_cf > 0 else {}
    p_sa = float(os.environ.get('EYES_SWAPAUG', '0') or 0); n_sa = 0
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'layout': cfg, 'base': str(T0.G.BASE), 'n_rows': len(rows), 'n_with_negative': len(NEG), 'cf_neg': neg_mode, 'swap_aug': p_sa}, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time(); agg, gap, act = [], [], []
    for ep in range(a.epochs):
        for i, r in enumerate(rows):
            if a.max_steps and n >= a.max_steps:
                break
            tgt = T0.placeholder(r['reference_report']); prompt = r['input_prompt']
            if p_sa > 0 and random.random() < p_sa:
                j = random.randrange(len(rows))
                while str(rows[j]['patient_id']) == str(r['patient_id']):
                    j = random.randrange(len(rows))
                prompt = swap_meta(prompt, rows[j]['input_prompt']); n_sa += prompt != r['input_prompt']
            lp = token_lp(model, proc, SP.build_one(proc, images_of(r, cfg, {}), prompt, tgt, device=dev))
            (-lp / a.accum).backward(); agg.append(-float(lp))
            if i in NEG and random.random() < p_cf:
                if NEG[i] is None:
                    j = random.randrange(len(rows))
                    while str(rows[j]['patient_id']) == str(r['patient_id']):
                        j = random.randrange(len(rows))
                    q = rows[j]
                else:
                    q = rows[random.choice(NEG[i])]
                lpn = token_lp(model, proc, SP.build_one(proc, images_of(q, cfg, {}), prompt, tgt, device=dev))
                h = torch.relu(m_cf - (lp.detach() - lpn)); (w_cf * h / a.accum).backward()
                gap.append(float(lp.detach() - lpn.detach())); act.append(float(h.detach() > 0))
            n += 1
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                rec = {'seen': n, 'step': step, 'loss': round(float(np.mean(agg[-50:])), 4), 'gap': round(float(np.mean(gap[-50:])), 4) if gap else None,
                       'hinge_active': round(float(np.mean(act[-50:])), 3) if act else None, 's_per_sample': round((time.time() - t0) / n, 3)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    print('DONE seen', n, 'steps', step, f'{(time.time() - t0) / max(1, n):.2f}s/sample', 'swapped records', n_sa, flush=True)
SP.prefix_of = lambda vl: E.prefix(vl, CFG)
_setup_eval = SP.setup_eval


def setup_eval(model_dir):
    cfg, proc, model = _setup_eval(model_dir)
    if CFG.get('enc'):
        print('[eyes] glasses encoder tensors loaded for decoding:', E.wear_glasses(model, CFG['enc']), flush=True)
    return cfg, proc, model


SP.setup_eval = setup_eval


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    assert getattr(esd_ef.s5.HuluMedProcessorCompat, '_eyes', None) == CFG, 'esd_ef builds its processor from another class'
    if cmd == 'gen':
        md = sys.argv[sys.argv.index('--model_dir') + 1]
        have = json.load(open(Path(md) / 'run_config.json')).get('eyes', E.DEPLOYED)
        if have != CFG:
            raise SystemExit(f'glasses mismatch: adapter {have} vs environment {CFG}')
    proc = T0.s5.HuluMedProcessorCompat(T0.G.BASE, image_max_size=256)
    print('[eyes]', json.dumps(CFG), '| self-test', json.dumps(E.self_test(proc)), '| boxes', len(BOX), flush=True)
    del proc
    if cmd == 'train':
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--seed', default='s42'); ap.add_argument('--lr', type=float, default=1e-4)
        ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--max_steps', type=int, default=0)
        ap.add_argument('--out_dir', required=True); cmd_train_eyes(ap.parse_args())
    else:
        SP.main()
    if cmd == 'train':
        p = Path(sys.argv[sys.argv.index('--out_dir') + 1]) / 'run_config.json'
        rc = json.load(open(p)); rc['eyes'] = CFG; json.dump(rc, open(p, 'w'), indent=1)


if __name__ == '__main__':
    main()
