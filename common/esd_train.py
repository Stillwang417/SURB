#!/usr/bin/env python3
"""Bounded-channel training (BCT) of the REVEAL-US report adapter, with the debiasing baselines in the same code.

The report model never sees the metadata: the prompt's four metadata fields read "unavailable" and the location, clock
position and size in the target report are replaced by placeholders (filled from the input metadata after decoding).
At each typed slot of the target report the model's next-token distribution over the slot's labels is its slot opinion.

  --method bct  slot loss = NLL of the Dempster combination of the model's opinion (Dirichlet 1 + lam * q) with the
                metadata expert's opinion discounted to rho (Proposition 1: the metadata moves the fused slot distribution
                by at most rho in total variation); cross-entropy on all other report tokens.
  --method poe  product of experts with the metadata expert (Clark et al. 2019); the model alone is used at test time.
  --method lmh  learned-mixin + H (Clark et al. 2019): p_model * p_meta ** g(h), g = softplus(w . h + b) on the model's
                hidden state, entropy penalty; the model alone is used at test time.
  --method ce   plain cross-entropy on the same metadata-free inputs and targets (control).

The metadata expert's opinions for training rows are the cross-fitted (out-of-fold) alphas of experts1cf.
Starts from the joint-stage adapter of the seed, one epoch over the training reports (lr 1e-5, batch 1, accumulation 8),
as the continuation stage of the deployed recipe.
"""
import argparse, json, math, random, re, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/scripts')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'))
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import stage508_eval_stage499_full_test_report as s5
from mm_uncbirads.models.backbones.lora_utils import load_hulumed_model_for_lora
from peft import PeftModel
import esd_lib as X
import esd_gpu as G

MAN = (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_manifests/dropout')
JOINT = {'s42': (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3/stage499/best_report_checkpoint'),
         's1337': (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_s1337/stage499/best_report_checkpoint'),
         's2024': (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/verbal3_s2024/stage499/best_report_checkpoint')}
EXPERTS_TRAIN = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/experts/experts_train_crossfit.npz')
BI4 = ['2', '3', '4', '5']                       # BI-RADS at the digit level for the slot loss

LOC_RE = re.compile('(左乳|右乳|双乳)')
CLOCK_RE = re.compile('X乳([0-9]{1,2})(?:\\s*点)?')
SIZE_RE = re.compile('[0-9]+(?:\\.[0-9]+)?\\s*[×xX*]\\s*[0-9]+(?:\\.[0-9]+)?(?:\\s*[×xX*]\\s*[0-9]+(?:\\.[0-9]+)?)?')


def placeholder(report):
    t = LOC_RE.sub('X乳', report)
    t = CLOCK_RE.sub('X乳X点', t)
    return SIZE_RE.sub('X×X', t)


def slot_classes(slot):
    return BI4 if slot == 'birads' else X.EXP_VOCAB[slot]


def ref_class(slot, lab):
    if lab is None:
        return None
    if slot == 'birads':
        d = lab[0] if lab and lab[0] in '23456' else None
        return None if d is None else BI4.index('5' if d == '6' else d)
    e = X.to_expert_label(slot, lab)
    cls = slot_classes(slot)
    return cls.index(e) if e in cls else None


def meta_alpha(slot, al):
    a = np.asarray(al, float)
    if slot == 'birads':                         # experts vocab [2,3,4,4a,4b,4c,5,6] -> [2,3,4,5]
        return np.array([a[0], a[1], a[2] + a[3] + a[4] + a[5], a[6] + a[7]])
    return a


def label_token_ids(tok):
    """first token id(s) of each report label at its slot boundary, in report-label space (descriptors) or digits"""
    out = {}
    for slot in X.D7:
        out[slot] = []
        for lab in X.REPORT_LABELS[slot]:
            ids = set()
            for f in X.SURFACES[slot].get(lab, [lab]):
                t = tok(f, add_special_tokens=False)['input_ids']
                if t:
                    ids.add(t[0])
            out[slot].append(sorted(ids))
    out['birads'] = [tok(d, add_special_tokens=False)['input_ids'][:1] for d in BI4]
    return out


def q_expert(slot, label_logp):
    """label log-probs (report labels, or digits) -> normalized distribution in the slot's expert space"""
    q = torch.softmax(label_logp, -1)
    if slot == 'birads':
        return q
    cls = slot_classes(slot); M = torch.zeros(len(X.REPORT_LABELS[slot]), len(cls), dtype=q.dtype, device=q.device)
    for i, lab in enumerate(X.REPORT_LABELS[slot]):
        M[i, cls.index(X.to_expert_label(slot, lab))] = 1.0
    return q @ M


def ds_two(b1, u1, b2, u2):
    C = torch.outer(b1, b2).sum() - (b1 * b2).sum()
    C = C.clamp(max=0.999)
    return (b1 * b2 + b1 * u2 + b2 * u1) / (1 - C), (u1 * u2) / (1 - C)


def slot_loss(method, slot, q, a_meta, y, a, gate=None, h=None):
    K = q.shape[0]
    if method == 'bct':
        al = 1.0 + a.lam * q; S = al.sum(); b1, u1 = (al - 1) / S, K / S
        S2 = a_meta.sum(); b2 = a.rho * (a_meta - 1) / S2; u2 = 1 - b2.sum()
        b, u = ds_two(b1, u1, b2, u2)
        p = b + u / K
        return -torch.log(p[y].clamp_min(1e-9)), None
    pm = a_meta / a_meta.sum()
    if method == 'poe':
        p = q * pm; p = p / p.sum()
        return -torch.log(p[y].clamp_min(1e-9)), None
    if method == 'lmh':
        g = torch.nn.functional.softplus(gate(h.float()))[0]
        lp = torch.log(q.clamp_min(1e-9)) + g * torch.log(pm.clamp_min(1e-9))
        p = torch.softmax(lp, -1)
        sb = torch.softmax(g * torch.log(pm.clamp_min(1e-9)), -1)
        ent = -(sb * torch.log(sb.clamp_min(1e-9))).sum()
        return -torch.log(p[y].clamp_min(1e-9)) + a.ent_w * ent, float(g)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', default='s42'); ap.add_argument('--method', default='bct', choices=['bct', 'poe', 'lmh', 'ce'])
    ap.add_argument('--rho', type=float, default=0.7); ap.add_argument('--lam', type=float, default=20.0)
    ap.add_argument('--ent_w', type=float, default=0.1)
    ap.add_argument('--out_dir', required=True); ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test: stop after this many samples')
    ap.add_argument('--check_ce', action='store_true', help='compare the hand-indexed CE with the model loss on 3 samples')
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda')
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256); tok = proc.tokenizer
    base = load_hulumed_model_for_lora(G.BASE, quantization='4bit')
    model = PeftModel.from_pretrained(base, str(Path(JOINT[a.seed]) / 'lora_adapter'), is_trainable=True)
    model.config.use_cache = False
    gate = None
    if a.method == 'lmh':
        hid = model.config.get_text_config().hidden_size if hasattr(model.config, 'get_text_config') else model.config.hidden_size
        gate = torch.nn.Linear(hid, 1).to(dev)
    LT = label_token_ids(tok)
    z = np.load(EXPERTS_TRAIN, allow_pickle=True); zs = {str(s): i for i, s in enumerate(z['sample_ids'])}
    rows = [json.loads(l) for l in open(f'{MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and (Path((__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'), r['image_path']).exists() or Path(r['image_path']).exists())]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad] + (list(gate.parameters()) if gate is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8')
    cfg = vars(a) | {'n_rows': len(rows), 'joint_adapter': JOINT[a.seed]}
    json.dump(cfg, open(out / 'run_config.json', 'w'), indent=1)
    model.train(); step = 0; t0 = time.time(); n_seen = 0; slot_found = []; agg = []
    for ep in range(a.epochs):
        for k, r in enumerate(rows):
            if a.max_steps and n_seen >= a.max_steps:
                break
            prompt = G.META_RE.sub(G.NOMETA, r['input_prompt'])
            target = placeholder(r['reference_report'])
            batch = proc.build_train_batch([r['image_path']], [prompt], [target], device=dev, max_length=768, label_mask_prompt=True)
            mi = proc.model_input_keys(batch)
            want_h = a.method == 'lmh'
            o = model(**mi, use_cache=False, output_hidden_states=want_h, return_dict=True)
            logits = o.logits[0]; L = logits.shape[0]
            labels = batch['labels'][0]; tgt_ids = labels[labels != -100].tolist(); T = len(tgt_ids)
            pos = torch.arange(L - T - 1, L - 1, device=logits.device)
            lp_all = torch.log_softmax(logits[pos].float(), -1)
            tg = torch.tensor(tgt_ids, device=logits.device)
            tok_nll = -lp_all[torch.arange(T, device=logits.device), tg]
            if a.check_ce and n_seen < 3:
                ref = model(**mi, labels=batch['labels'], use_cache=False, return_dict=True).loss
                print(f'check_ce sample {n_seen}: hand {float(tok_nll.mean()):.5f} model {float(ref):.5f}', flush=True)
            # slot boundaries in the target text
            enc = tok(target, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc['offset_mapping']; assert enc['input_ids'] == tgt_ids[:len(enc['input_ids'])], 'target tokenization mismatch'
            bnd = X.slot_bounds(target); parsed = X.parse(r['reference_report'])
            slot_terms = []; mask = torch.ones(T, dtype=torch.bool, device=logits.device); gvals = []
            for slot in X.SLOTS:
                c = bnd.get(slot)
                if c is None:
                    continue
                j = next((t for t, (s0, e0) in enumerate(offs) if s0 <= c < e0), None)
                if j is None or offs[j][0] != c:
                    continue
                y = ref_class(slot, parsed.get(slot))
                if y is None:
                    continue
                key = f'alpha__meta__{slot}'
                if a.method != 'ce' and (key not in z.files or str(r['sample_id']) not in zs):
                    continue
                slot_found.append(slot)
                if a.method == 'ce':
                    continue
                lab_lp = torch.stack([torch.logsumexp(lp_all[j, ids], 0) for ids in LT[slot]])
                q = q_expert(slot, lab_lp)
                a_meta = torch.tensor(meta_alpha(slot, z[key][zs[str(r['sample_id'])]]), dtype=q.dtype, device=q.device)
                h = o.hidden_states[-1][0, L - T - 1 + j] if want_h else None
                term, gv = slot_loss(a.method, slot, q, a_meta, y, a, gate, h)
                slot_terms.append(term); mask[j] = False
                if gv is not None:
                    gvals.append(gv)
            ce = tok_nll[mask].mean()
            loss = ce + (torch.stack(slot_terms).mean() if slot_terms else 0.0)
            (loss / a.accum).backward(); n_seen += 1
            agg.append((float(ce), float(torch.stack(slot_terms).mean()) if slot_terms else 0.0))
            if n_seen % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n_seen % 50 == 0 or (a.max_steps and n_seen <= 10):
                m = np.mean(agg[-50:], 0)
                rec = {'seen': n_seen, 'step': step, 'ce': round(float(m[0]), 4), 'slot': round(float(m[1]), 4),
                       's_per_sample': round((time.time() - t0) / n_seen, 3), 'gate_mean': round(float(np.mean(gvals)), 3) if gvals else None}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n_seen % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    if gate is not None:
        torch.save(gate.state_dict(), out / 'lmh_gate.pt')
    from collections import Counter
    print('DONE seen', n_seen, 'steps', step, 'slot terms per slot', dict(Counter(slot_found)), f'{(time.time() - t0) / max(1, n_seen):.2f}s/sample', flush=True)


if __name__ == '__main__':
    main()
