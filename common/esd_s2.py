#!/usr/bin/env python3
"""Stage 2 (moving the plug-ins into the model) for the REVEAL-US report model. Validation only until the final frozen test.

The published system's plug-ins move inside the model:
  lesion tokens     the lesion crop (mask-branch box at 1.5x or 3x context, from roi_crops) becomes a second image in the
                    model input, next to the whole key frame (both 256 px). It replaces the reader's descriptor guesses that
                    were written into the prompt as text; --noevid removes that evidence line.
  evidential head   a per-slot evidence strength lam(h) = lam0 * 2 * sigmoid(w.h/|h| + b), read from the hidden state at the slot
                    position. It starts at w = b = 0, i.e. lam0 as in stage 1. The model's slot opinion alpha = 1 + lam(h) q
                    therefore carries a learned vacuity. With --blank_p, a share of the samples is also run on blank images,
                    and lam(h_blank) is pushed towards 0; that hidden state is detached, so only the heads learn from it.
  bounded channel   the metadata enters only at the output, through the stage-1 channel (bch.Channel). Whether image
                    experts are included is set by the channel file.
  --fixar           the public Hulu-Med image processor reads a PIL image's size as (height, width) = image.size, i.e. (W, H),
                    so every non-square frame enters with the transposed aspect ratio (a 256x212 frame is fed as 210 wide x
                    252 tall). With --fixar the frames go in as arrays, whose size path is correct. Square crops are unaffected.
Subcommands:
  train  --seed --init joint|fresh --lesion none|1.5|3 --noevid --evhead --blank_p P --method bct|ce [--channel F] [--fixar] --out_dir D
  gen    greedy decode of a records file with the same input layout (no-6 ban); --blank uses blank images
  tf     teacher-forced pass over generated reports: the esd_gpu tf record, plus lam(h) per slot when the model has heads
The model folder holds lora_adapter/, run_config.json (input layout) and, with --evhead, evhead.pt.
"""
import argparse, hashlib, json, random, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import bch
from esd_train2 import sub_token_ids

X, G, s5 = T0.X, T0.G, T0.s5
ROOT_IMG = (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads')
ROI_INDEX = (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/roi_crops/roi_index.jsonl')
LESION_TAG = '病灶局部放大：'          # "lesion close-up:"
LAM0 = 20.0


FIXAR = {'on': False}


def _manual_image_inputs_fixar(self, images, _orig=s5.HuluMedProcessorCompat._manual_image_inputs):
    """the original method, except that the resized frames reach the Hulu-Med image processor as RGB arrays (see --fixar)"""
    if not FIXAR['on']:
        return _orig(self, images)
    from mm_uncbirads.models.backbones.hulumed_processor_compat import load_image
    pil = [load_image(im, image_max_size=self.image_max_size) for im in images]
    ii = self.image_processor(images=[np.asarray(p.convert('RGB')) for p in pil])
    gs = torch.as_tensor(ii['grid_sizes'], dtype=torch.long); ms = torch.as_tensor(ii['merge_sizes'], dtype=torch.long)
    return {'pixel_values': torch.as_tensor(ii['pixel_values'], dtype=torch.float32), 'grid_sizes': gs, 'merge_sizes': ms,
            'modals': ['image'] * len(pil), 'visual_lengths': (gs.prod(dim=1) // (ms ** 2)).long(),
            'resized_image_sizes': [list(p.size) for p in pil]}


s5.HuluMedProcessorCompat._manual_image_inputs = _manual_image_inputs_fixar


def img_path(p):
    q = Path(ROOT_IMG, p)
    return str(q) if q.exists() else p


def load_roi():
    m = {}
    for line in open(ROI_INDEX, encoding='utf-8'):
        if line.strip():
            r = json.loads(line)
            m[r['image_path']] = {k: v.replace('/root/reveal_etsp', (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp')) for k, v in r['crops'].items()}
    return m


def prompt_of(p, noevid):
    p = G.META_RE.sub(G.NOMETA, p)
    return G.EVID_RE.sub('', p) if noevid else p


def images_of(rec, cfg, roi, blank=False):
    if blank:
        return [G.BLANK_IMG] + ([G.BLANK_IMG] if cfg['lesion'] != 'none' else [])
    ims = [img_path(rec['image_path'])]
    if cfg['lesion'] != 'none':
        c = roi.get(rec['image_path'], {}).get(cfg['lesion'])
        ims.append(c if c and Path(c).exists() else ims[0])
    return ims


def build(proc, imgs, prompt, target=None, device=None, max_length=768):
    """manual Hulu-Med inputs with one or more images (whole frame first, then the lesion close-up), same layout for training
    and decoding"""
    tok = proc.tokenizer
    ii = proc._manual_image_inputs(imgs)
    vl = [int(v) for v in ii['visual_lengths']]
    prefix = '<image>' * vl[0] + '\n' + ''.join(LESION_TAG + '<image>' * v + '\n' for v in vl[1:])
    if target is not None:
        target_ids = tok(target + (tok.eos_token or ''), add_special_tokens=False)['input_ids']
        pre_ids = tok(proc._chat_text(prefix, add_generation_prompt=True), add_special_tokens=True)['input_ids']
        tb = min(len(target_ids), max(64, max_length // 3)); pb = max(32, max_length - tb - len(pre_ids))
        text_prompt = proc.compact_prompt(prompt, pb); target_ids = target_ids[:tb]
    else:
        text_prompt = proc.compact_prompt(prompt, 768); target_ids = []
    prompt_ids = tok(proc._chat_text(prefix + text_prompt, add_generation_prompt=True), add_special_tokens=True)['input_ids']
    ids = prompt_ids + target_ids
    batch = {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long)}
    if target is not None:
        batch['labels'] = torch.tensor([[-100] * len(prompt_ids) + target_ids])
    batch.update({k: v for k, v in ii.items() if k not in ('visual_lengths', 'resized_image_sizes')})
    return proc._move_batch(batch, device=device, dtype=None)


class Heads(torch.nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.lin = torch.nn.ModuleDict({s: torch.nn.Linear(hid, 1) for s in X.SLOTS})
        for m in self.lin.values():
            torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias)

    def forward(self, s, h):
        h = h.float(); h = h / (h.norm() + 1e-6)          # unit norm: the last hidden state is large, one Adam step saturated the gate
        return LAM0 * 2.0 * torch.sigmoid(self.lin[s](h))[0]


def slots_of(tok, target, parsed):
    enc = tok(target, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']; bnd = X.slot_bounds(target); res = []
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
        b = parsed.get('birads') or ''; ysub = None
        if slot == 'birads' and b in ('4a', '4b', '4c') and j + 1 < len(enc['input_ids']) \
                and tok.decode([enc['input_ids'][j + 1]]).strip()[:1] == b[1]:
            ysub = 'abc'.index(b[1])
        res.append((slot, j, y, ysub))
    return enc['input_ids'], res


def load_model(a_init, seed, base_adapter=None, trainable=True):
    base = T0.load_hulumed_model_for_lora(G.BASE, quantization='4bit')
    if base_adapter:
        return T0.PeftModel.from_pretrained(base, base_adapter, is_trainable=trainable)
    if a_init == 'fresh':
        from mm_uncbirads.models.backbones.lora_utils import attach_lora
        return attach_lora(base, r=8, alpha=16, dropout=0.05)
    return T0.PeftModel.from_pretrained(base, str(Path(T0.JOINT[seed]) / 'lora_adapter'), is_trainable=trainable)


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); cfg = {'lesion': a.lesion, 'noevid': a.noevid, 'evhead': a.evhead, 'fixar': a.fixar}; FIXAR['on'] = a.fixar
    CH = bch.Channel(a.channel) if a.method == 'bct' else None
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256); tok = proc.tokenizer
    model = load_model(a.init, a.seed); model.config.use_cache = False
    hid = model.config.get_text_config().hidden_size if hasattr(model.config, 'get_text_config') else model.config.hidden_size
    heads = Heads(hid).to(dev) if a.evhead else None
    LT = T0.label_token_ids(tok); SUBIDS = sub_token_ids(tok); roi = load_roi() if a.lesion != 'none' else {}
    z = np.load(T0.EXPERTS_TRAIN, allow_pickle=True); zs = {str(s): i for i, s in enumerate(z['sample_ids'])}
    keep = set(CH.P.get('experts', bch.EXPERTS)) if CH else set()
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists()]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{'params': params, 'lr': a.lr}] + ([{'params': list(heads.parameters()), 'lr': a.head_lr, 'weight_decay': 0.0}] if heads else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'layout': cfg, 'base': str(G.BASE), 'n_rows': len(rows), 'channel_params': CH.P if CH else None},
              open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8')
    model.train(); step = 0; t0 = time.time(); n = 0; agg = []; lam_log = []; blank_log = []; found = Counter()
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n >= a.max_steps:
                break
            prompt = prompt_of(r['input_prompt'], a.noevid); target = T0.placeholder(r['reference_report'])
            enc_ids, sl = slots_of(tok, target, X.parse(r['reference_report']))
            batch = build(proc, images_of(r, cfg, roi), prompt, target, device=dev)
            o = model(**proc.model_input_keys(batch), use_cache=False, output_hidden_states=bool(heads), return_dict=True)
            logits = o.logits[0]; L = logits.shape[0]
            labels = batch['labels'][0]; tgt = labels[labels != -100].tolist(); T = len(tgt)
            pos = torch.arange(L - T - 1, L - 1, device=logits.device)
            lp_all = torch.log_softmax(logits[pos].float(), -1)
            nll = -lp_all[torch.arange(T, device=logits.device), torch.tensor(tgt, device=logits.device)]
            mask = torch.ones(T, dtype=torch.bool, device=logits.device); terms = []
            zi = zs.get(str(r['sample_id']))
            if a.method == 'bct' and zi is not None and enc_ids == tgt[:len(enc_ids)]:
                for slot, j, y, ysub in sl:
                    A = {m: torch.tensor(np.asarray(z[f'alpha__{m}__{slot}'][zi], float), dtype=torch.float32, device=dev)
                         for m in bch.EXPERTS if m in keep and f'alpha__{m}__{slot}' in z.files}
                    if 'meta' not in A:
                        continue
                    lab_lp = torch.stack([torch.logsumexp(lp_all[j, ids_], 0) for ids_ in LT[slot]])
                    hq = None
                    if heads is not None:
                        lam = heads(slot, o.hidden_states[-1][0, L - T - 1 + j]); hq = (lam / LAM0).reshape(1); lam_log.append(float(lam))
                    found[slot] += 1
                    if slot == 'birads':
                        q_sub = torch.softmax(torch.stack([torch.logsumexp(lp_all[j + 1, ids_], 0) for ids_ in SUBIDS]), -1) \
                            if ysub is not None else torch.full((3,), 1.0 / 3.0, device=dev)
                        fo = CH.fuse_birads(torch.softmax(lab_lp, -1), q_sub, A, has_q=hq, has_q_sub=None)
                        term = -torch.log(fo['dig']['p'][y].clamp_min(1e-9))
                        if ysub is not None:
                            term = term - torch.log(fo['sub']['p'][ysub].clamp_min(1e-9)); mask[j + 1] = False
                    else:
                        fo = CH.fuse(slot, T0.q_expert(slot, lab_lp), A, has_q=hq)
                        term = -torch.log(fo['p'][y].clamp_min(1e-9))
                    terms.append(term); mask[j] = False
            loss = nll[mask].mean() + (torch.stack(terms).mean() if terms else 0.0)
            (loss / a.accum).backward()
            if heads is not None and a.blank_p > 0 and random.random() < a.blank_p and sl:
                bb = build(proc, images_of(r, cfg, roi, blank=True), prompt, target, device=dev)
                with torch.no_grad():
                    ob = model(**proc.model_input_keys(bb), use_cache=False, output_hidden_states=True, return_dict=True)
                    Lb = ob.logits.shape[1]; hb = ob.hidden_states[-1][0]
                pen = torch.stack([heads(s, hb[Lb - T - 1 + j].detach()) for s, j, _, _ in sl]).mean() / LAM0
                (a.blank_w * pen / a.accum).backward(); blank_log.append(float(pen))
            n += 1; agg.append((float(nll[mask].mean()), float(torch.stack(terms).mean()) if terms else 0.0))
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                m = np.mean(agg[-50:], 0)
                rec = {'seen': n, 'step': step, 'ce': round(float(m[0]), 4), 'slot': round(float(m[1]), 4),
                       'lam': round(float(np.mean(lam_log[-400:])), 3) if lam_log else None,
                       'lam_blank': round(float(np.mean(blank_log[-100:])) * LAM0, 3) if blank_log else None,
                       's_per_sample': round((time.time() - t0) / n, 3)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    if heads is not None:
        torch.save({'state': heads.state_dict(), 'hid': hid}, out / 'evhead.pt')
    print('DONE seen', n, 'steps', step, 'slot terms', dict(found), f'{(time.time() - t0) / max(1, n):.2f}s/sample', flush=True)


def in_shard(sid, k, n):
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % n == k


def setup_eval(model_dir):
    rc = json.load(open(Path(model_dir) / 'run_config.json'))
    cfg = rc['layout']; FIXAR['on'] = bool(cfg.get('fixar')); proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256)
    model = s5.load_report_model(G.BASE, str(Path(model_dir) / 'lora_adapter'))
    heads = None
    hp = Path(model_dir) / 'evhead.pt'
    if hp.exists():
        st = torch.load(hp); heads = Heads(st['hid']).to('cuda'); heads.load_state_dict(st['state']); heads.eval()
    return cfg, proc, model, heads


def cmd_gen(a):
    cfg, proc, model, _ = setup_eval(a.model_dir); tok = proc.tokenizer; roi = load_roi() if cfg['lesion'] != 'none' else {}
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        for line in out.open(encoding='utf-8'):
            try:
                rr = json.loads(line)
                if (rr.get('generated_report') or '').strip():
                    done.add(str(rr['sample_id']))
            except Exception:
                pass
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)][:a.limit or None]
    from transformers import LogitsProcessor, LogitsProcessorList
    ban = [i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '６'))]; BAN = torch.tensor(ban)

    class Ban6(LogitsProcessor):
        def __call__(self, input_ids, scores):
            for b in range(input_ids.shape[0]):
                if G.BIRADS_TAIL.search(tok.decode(input_ids[b, -8:].tolist(), skip_special_tokens=True)):
                    scores[b, BAN.to(scores.device)] = -float('inf')
            return scores
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with out.open('a', encoding='utf-8') as f, torch.no_grad():
        for k, row in enumerate(mine, 1):
            prompt = prompt_of(row['prompt'], cfg['noevid'])
            mi = proc.model_input_keys(build(proc, images_of(row, cfg, roi, blank=a.blank), prompt, None, device='cuda'))
            oids = model.generate(**mi, max_new_tokens=160, do_sample=False, num_beams=1, logits_processor=LogitsProcessorList([Ban6()]))
            gid, _ = s5.safe_extract_generated_ids(oids, mi.get('input_ids'))
            txt = proc.decode(gid.detach().cpu())[0] if gid.numel() else ''
            rec = {'sample_id': str(row['sample_id']), 'patient_id': row.get('patient_id'), 'image_path': row['image_path'],
                   'prompt': row['prompt'], 'reference_report': row.get('reference_report', ''), 'generated_report': txt.strip(),
                   'transform': 'blank_nometa' if a.blank else 'nometa', 'layout': cfg}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
            if k % 20 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


@torch.no_grad()
def cmd_tf(a):
    cfg, proc, model, heads = setup_eval(a.model_dir); tok = proc.tokenizer; roi = load_roi() if cfg['lesion'] != 'none' else {}
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    mine = [r for r in recs if (r.get('generated_report') or '').strip() and not (od / f"{r['sample_id']}.pt").exists()
            and in_shard(r['sample_id'], a.shard, a.nshard)]
    four = tok('4', add_special_tokens=False)['input_ids'][0]; K = 64; t0 = time.time()
    for k, rec in enumerate(mine, 1):
        gen = rec['generated_report']
        mi = proc.model_input_keys(build(proc, images_of(rec, cfg, roi, blank=rec.get('transform') == 'blank_nometa'),
                                         prompt_of(rec['prompt'], cfg['noevid']), None, device='cuda'))
        enc = tok(gen, add_special_tokens=False, return_offsets_mapping=True); tgt, offs = enc['input_ids'], [tuple(o) for o in enc['offset_mapping']]
        T = len(tgt); ids = torch.cat([mi['input_ids'], torch.tensor([tgt], device='cuda', dtype=mi['input_ids'].dtype)], 1)
        extra = {kk: v for kk, v in mi.items() if kk not in ('input_ids', 'attention_mask')}
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, output_hidden_states=heads is not None, return_dict=True, **extra)
        logits = o.logits[0]; L = logits.shape[0]; pos = torch.arange(L - T - 1, L - 1, device=logits.device)
        lp = torch.log_softmax(logits[pos].float(), -1); top = lp.topk(K, -1); tg = torch.tensor(tgt, device=lp.device)
        lam = {}
        if heads is not None:
            b = X.slot_bounds(gen)
            for s in X.SLOTS:
                c = b.get(s)
                if c is None:
                    continue
                j = next((t for t, (s0, e0) in enumerate(offs) if s0 <= c < e0), None)
                if j is not None:
                    lam[s] = float(heads(s, o.hidden_states[-1][0, L - T - 1 + j]))
        probe = None; m = G.BIRADS_DIGIT.search(gen)
        if m:
            c = m.start(1); j = next((t for t, (s0, e0) in enumerate(offs) if s0 <= c < e0), None)
            if j is not None:
                if tok.decode([tgt[j]]).strip().startswith('4') and j + 1 < T:
                    probe = {'j': j, 'src': 'pass', 'top_ids': top.indices[j + 1].int().cpu(), 'top_lp': top.values[j + 1].half().cpu()}
                else:
                    ids2 = torch.cat([mi['input_ids'], torch.tensor([tgt[:j] + [four]], device='cuda', dtype=ids.dtype)], 1)
                    o2 = model(input_ids=ids2, attention_mask=torch.ones_like(ids2), use_cache=False, return_dict=True, **extra)
                    t2 = torch.log_softmax(o2.logits[0, -1].float(), -1).topk(K)
                    probe = {'j': j, 'src': 'full', 'top_ids': t2.indices.int().cpu(), 'top_lp': t2.values.half().cpu()}
        torch.save({'sample_id': str(rec['sample_id']), 'tgt': torch.tensor(tgt, dtype=torch.int32), 'offs': torch.tensor(offs, dtype=torch.int32),
                    'top_ids': top.indices.int().cpu(), 'top_lp': top.values.half().cpu(),
                    'act_lp': lp[torch.arange(T, device=lp.device), tg].float().cpu(), 'birads_probe': probe, 'L': L, 'T': T,
                    'lam': lam, 'decoded_ok': tok.decode(tgt) == gen}, od / f"{rec['sample_id']}.pt")
        if k % 20 == 0:
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--seed', default='s42'); t.add_argument('--init', default='fresh', choices=['joint', 'fresh'])
    t.add_argument('--lesion', default='1.5', choices=['none', '1.5', '3']); t.add_argument('--noevid', action='store_true')
    t.add_argument('--evhead', action='store_true'); t.add_argument('--blank_p', type=float, default=0.0); t.add_argument('--blank_w', type=float, default=1.0)
    t.add_argument('--fixar', action='store_true')
    t.add_argument('--method', default='bct', choices=['bct', 'ce']); t.add_argument('--channel', default=None)
    t.add_argument('--lr', type=float, default=1e-4); t.add_argument('--head_lr', type=float, default=1e-3)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--blank', action='store_true'); g.add_argument('--limit', type=int, default=0)
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    f = sub.add_parser('tf'); f.add_argument('--model_dir', required=True); f.add_argument('--records', required=True)
    f.add_argument('--out_dir', required=True); f.add_argument('--shard', type=int, default=0); f.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen, 'tf': cmd_tf}[a.cmd](a)


if __name__ == '__main__':
    main()
