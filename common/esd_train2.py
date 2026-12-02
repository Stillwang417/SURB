#!/usr/bin/env python3
"""Stage-1 training of the REVEAL-US report adapter through the bounded channel (BCH), with debiasing baselines.

The report model never sees the metadata: the prompt's four metadata fields read "unavailable", and the location, clock
position and size in the target report are placeholders, filled from the input after decoding. At each typed slot the
model's next-token distribution over the slot's labels is its slot opinion q.
  --method bct      slot loss = NLL of the bounded-channel fusion (bch.Channel with the frozen parameters of bch_fit.py)
                    of q with the image experts and the capped metadata expert, i.e. the function the decoder uses.
                    BI-RADS: digit-level fusion at the digit token; when the reference is 4a/4b/4c, image-only fusion of
                    the sub-letter distribution at the next token.
  --method rubi     RUBi (Cadene et al. 2019) with the metadata expert as a fixed bias branch: softmax(z * sigmoid(log p_meta))
                    in training (z: the model's raw label logits); the model alone at test time.
  --method confreg  confidence regularisation (Utama et al. 2020): soft targets t_k^(1 - p_meta(y)), t from the starting
                    adapter (teacher pass before training, cached in the output folder).
  --method ce       plain cross-entropy on the same metadata-free inputs and targets (control).
Expert alphas for the training rows are the cross-fitted (out-of-fold) ones in experts_train_crossfit.npz. Starts from
the joint-stage adapter of the seed (default) or from a fresh LoRA on the base given by REVEAL_BASE (--init fresh, scale study);
one epoch over the training reports (lr 1e-5, batch 1, accumulation 8 by default).
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0          # paths, prompt/target transforms and label token ids shared with the v1 trainer
import bch

X, G, s5 = T0.X, T0.G, T0.s5
ROOT_IMG = (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads')


def sub_token_ids(tok):
    """token ids that write the BI-RADS sub-letter right after '4': 'a', 'b', 'c' alone or followed by a non-ASCII char"""
    out = {x: [] for x in 'abc'}
    for i in range(len(tok)):
        s = tok.decode([i]).strip()
        if s and s[0] in out and (len(s) == 1 or not s[1].isascii()):
            out[s[0]].append(i)
    return [out[x] for x in 'abc']


def expert_logits(slot, z_lab):
    """raw label logits (report labels) -> expert classes by logsumexp over the labels of each class"""
    cls = T0.slot_classes(slot)
    if slot == 'birads':
        return z_lab
    groups = [[i for i, lab in enumerate(X.REPORT_LABELS[slot]) if X.to_expert_label(slot, lab) == c] for c in cls]
    return torch.stack([torch.logsumexp(z_lab[g], 0) for g in groups])


def meta_mean(slot, a):
    a = torch.as_tensor(a, dtype=torch.float32)
    if slot == 'birads':
        a = bch.bi_digits(a)
    return a / a.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', default='s42'); ap.add_argument('--method', required=True, choices=['bct', 'rubi', 'confreg', 'ce'])
    ap.add_argument('--channel', default=None, help='bch_fit.py parameter file (bct)')
    ap.add_argument('--out_dir', required=True); ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test: stop after this many samples')
    ap.add_argument('--init', default='joint', choices=['joint', 'fresh'],
                    help='joint: the seed\'s joint-stage adapter; fresh: a new LoRA (r 8, alpha 16) on the base (scale study)')
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda')
    CH = bch.Channel(a.channel) if a.method == 'bct' else None
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256); tok = proc.tokenizer
    base = T0.load_hulumed_model_for_lora(G.BASE, quantization='4bit')
    if a.init == 'fresh':
        from mm_uncbirads.models.backbones.lora_utils import attach_lora
        model = attach_lora(base, r=8, alpha=16, dropout=0.05)
    else:
        model = T0.PeftModel.from_pretrained(base, str(Path(T0.JOINT[a.seed]) / 'lora_adapter'), is_trainable=True)
    model.config.use_cache = False
    LT = T0.label_token_ids(tok); SUBIDS = sub_token_ids(tok)
    z = np.load(T0.EXPERTS_TRAIN, allow_pickle=True); zs = {str(s): i for i, s in enumerate(z['sample_ids'])}
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and (Path(ROOT_IMG, r['image_path']).exists() or Path(r['image_path']).exists())]
    random.shuffle(rows)

    def alphas(slot, zi):
        A = {}
        for m in bch.EXPERTS:
            k = f'alpha__{m}__{slot}'
            if k in z.files:
                A[m] = torch.tensor(np.asarray(z[k][zi], float), dtype=torch.float32, device=dev)
        return A

    def slots_of(r):
        """(slot, token index j, class y, sub-letter index or None) for every typed slot found in the placeholder target"""
        target = T0.placeholder(r['reference_report'])
        enc = tok(target, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc['offset_mapping']; bnd = X.slot_bounds(target); parsed = X.parse(r['reference_report']); res = []
        for slot in X.SLOTS:
            c = bnd.get(slot)
            if c is None:
                continue
            j = next((t for t, (s0, e0) in enumerate(offs) if s0 <= c < e0), None)
            if j is None or offs[j][0] != c:
                continue
            y = T0.ref_class(slot, parsed.get(slot))
            if y is None:
                continue
            ysub = None
            b = parsed.get('birads') or ''
            if slot == 'birads' and b in ('4a', '4b', '4c') and j + 1 < len(enc['input_ids']) \
                    and tok.decode([enc['input_ids'][j + 1]]).strip()[:1] == b[1]:
                ysub = 'abc'.index(b[1])
            res.append((slot, j, y, ysub))
        return target, enc['input_ids'], res

    teacher = None
    if a.method == 'confreg':
        tp = out / 'teacher.pt'
        if tp.exists():
            teacher = torch.load(tp)
        else:
            teacher = {}; model.eval(); t0 = time.time()
            with torch.no_grad():
                for k, r in enumerate(rows[:a.max_steps] if a.max_steps else rows):
                    prompt = G.META_RE.sub(G.NOMETA, r['input_prompt']); target, ids, sl = slots_of(r)
                    batch = proc.build_train_batch([r['image_path']], [prompt], [target], device=dev, max_length=768, label_mask_prompt=True)
                    o = model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
                    lg = o.logits[0]; Lq = lg.shape[0]; labels = batch['labels'][0]; T = int((labels != -100).sum())
                    lp = torch.log_softmax(lg[torch.arange(Lq - T - 1, Lq - 1, device=lg.device)].float(), -1)
                    d = {}
                    for slot, j, y, ysub in sl:
                        lab_lp = torch.stack([torch.logsumexp(lp[j, ids_], 0) for ids_ in LT[slot]])
                        d[slot] = (torch.softmax(lab_lp, -1) if slot == 'birads' else T0.q_expert(slot, lab_lp)).cpu()
                    teacher[str(r['sample_id'])] = d
                    if (k + 1) % 200 == 0:
                        print(f'teacher {k + 1}/{len(rows)} {(time.time() - t0) / (k + 1):.2f}s/it', flush=True)
            if not a.max_steps:
                torch.save(teacher, tp)
            model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8')
    json.dump(vars(a) | {'n_rows': len(rows), 'base': str(G.BASE), 'joint_adapter': str(T0.JOINT[a.seed]) if a.init == 'joint' else None,
                         'channel_params': CH.P if CH else None}, open(out / 'run_config.json', 'w'), indent=1)
    model.train(); step = 0; t0 = time.time(); n_seen = 0; found = Counter(); agg = []; rho_l = []; nsub = 0
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n_seen >= a.max_steps:
                break
            prompt = G.META_RE.sub(G.NOMETA, r['input_prompt']); target, enc_ids, sl = slots_of(r)
            batch = proc.build_train_batch([r['image_path']], [prompt], [target], device=dev, max_length=768, label_mask_prompt=True)
            o = model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
            logits = o.logits[0]; L = logits.shape[0]
            labels = batch['labels'][0]; tgt_ids = labels[labels != -100].tolist(); T = len(tgt_ids)
            assert enc_ids == tgt_ids[:len(enc_ids)], 'target tokenization mismatch'
            pos = torch.arange(L - T - 1, L - 1, device=logits.device)
            lp_all = torch.log_softmax(logits[pos].float(), -1)
            tok_nll = -lp_all[torch.arange(T, device=logits.device), torch.tensor(tgt_ids, device=logits.device)]
            mask = torch.ones(T, dtype=torch.bool, device=logits.device); terms = []
            sid = str(r['sample_id']); zi = zs.get(sid)
            if a.method != 'ce' and zi is not None:
                for slot, j, y, ysub in sl:
                    lab_lp = torch.stack([torch.logsumexp(lp_all[j, ids_], 0) for ids_ in LT[slot]])
                    A = alphas(slot, zi)
                    if 'meta' not in A:
                        continue
                    found[slot] += 1
                    if a.method == 'bct':
                        if slot == 'birads':
                            q_dig = torch.softmax(lab_lp, -1)
                            if ysub is not None:
                                q_sub = torch.softmax(torch.stack([torch.logsumexp(lp_all[j + 1, ids_], 0) for ids_ in SUBIDS]), -1)
                            else:
                                q_sub = torch.full((3,), 1.0 / 3.0, device=dev)
                            fo = CH.fuse_birads(q_dig, q_sub, A)
                            term = -torch.log(fo['dig']['p'][y].clamp_min(1e-9))
                            if ysub is not None:
                                term = term - torch.log(fo['sub']['p'][ysub].clamp_min(1e-9)); mask[j + 1] = False; nsub += 1
                        else:
                            fo = CH.fuse(slot, T0.q_expert(slot, lab_lp), A)
                            term = -torch.log(fo['p'][y].clamp_min(1e-9))
                        rho_l.append(float(fo['rho']))
                    elif a.method == 'rubi':
                        zl = torch.stack([torch.logsumexp(logits[pos[j], ids_].float(), 0) for ids_ in LT[slot]])
                        ze = expert_logits(slot, zl); pm = meta_mean(slot, A['meta'].cpu()).to(dev)
                        term = -torch.log_softmax(ze * torch.sigmoid(torch.log(pm.clamp_min(1e-9))), -1)[y]
                    else:   # confreg
                        tq = teacher.get(sid, {}).get(slot)
                        if tq is None:
                            continue
                        q = torch.softmax(lab_lp, -1) if slot == 'birads' else T0.q_expert(slot, lab_lp)
                        beta = float(meta_mean(slot, A['meta'].cpu())[y])
                        s = tq.to(dev).clamp_min(1e-9) ** (1.0 - beta); s = s / s.sum()
                        term = -(s * torch.log(q.clamp_min(1e-9))).sum()
                    terms.append(term); mask[j] = False
            ce = tok_nll[mask].mean()
            loss = ce + (torch.stack(terms).mean() if terms else 0.0)
            (loss / a.accum).backward(); n_seen += 1
            agg.append((float(ce), float(torch.stack(terms).mean()) if terms else 0.0))
            if n_seen % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n_seen % 50 == 0 or (a.max_steps and n_seen <= 10):
                m = np.mean(agg[-50:], 0)
                rec = {'seen': n_seen, 'step': step, 'ce': round(float(m[0]), 4), 'slot': round(float(m[1]), 4),
                       'rho': round(float(np.mean(rho_l[-400:])), 4) if rho_l else None, 'nsub': nsub,
                       's_per_sample': round((time.time() - t0) / n_seen, 3)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n_seen % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    print('DONE seen', n_seen, 'steps', step, 'slot terms', dict(found), 'sub-letter terms', nsub,
          f'{(time.time() - t0) / max(1, n_seen):.2f}s/sample', flush=True)


if __name__ == '__main__':
    main()
