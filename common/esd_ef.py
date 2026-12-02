#!/usr/bin/env python3
"""Evidence-first report generation (EF) for REVEAL-US. Validation only until the final frozen test.

The report is a two-turn dialogue.
  turn 1  The user gives the image(s) and the instruction, with no metadata.
          The model writes the findings (descriptor claims).
          The findings are generated before any metadata enters the context, so they are invariant to the metadata by construction.
  turn 2  The user gives the clinical information (age, side, clock position, size; fields may read "unavailable").
          The model writes the conclusion "诊断结论：X乳结节,BI-RADS k类".
The side, location and size are placeholders that are filled from the metadata afterwards. The text before the BI-RADS digit
therefore never depends on the metadata.

Decoding:
  phase 1  greedy findings.
  phase 2  greedy conclusion with an empty clinical turn (c0).
  tf       BI-RADS distributions at c0's digit (+ sub-letter), teacher-forced with three clinical turns: empty, own, another
           patient's. Plus the esd_gpu-style top-K record over the findings, for the descriptor opinions.
The metadata's influence on BI-RADS is then clipped as in CIM (ef_eval.py).
Subcommands: train | gen | tf
"""
import argparse, hashlib, json, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
from esd_s2 import img_path, load_roi, images_of, load_model, LESION_TAG

X, G, s5 = T0.X, T0.G, T0.s5
META_SEG = re.compile('可用临床元数据：(.*)$', re.S)          # "可用临床元数据：..."
CONC = '诊断结论'                                                              # "诊断结论"
EMPTY_META = '年龄：未提供；位置：未提供；几点方向：未提供；大小：未提供。'
ASK = '临床信息：{}请结合影像所见和临床信息给出诊断结论。'  # "临床信息：{}请结合影像所见和临床信息给出诊断结论。"


def split_prompt(p, noevid=False):
    """(turn-1 text without the metadata segment, the metadata segment's content)"""
    m = META_SEG.search(p)
    meta = m.group(1).strip() if m else EMPTY_META
    t1 = META_SEG.sub('', p).strip()
    if noevid:
        t1 = G.EVID_RE.sub('', t1)
    return t1, meta


def split_target(report):
    """placeholder report -> (findings, conclusion) at the conclusion marker"""
    t = T0.placeholder(report)
    i = t.find(CONC)
    return (t[:i], t[i:]) if i > 0 else (None, None)


def chat(tok, msgs, gen=True):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)


def two_turn_text(tok, c1, f, c2):
    """first user turn + generation prompt + findings + second user turn + generation prompt. Uses the chat template when it
    continues the first turn verbatim, otherwise splices the second turn with the template's own turn markers (some Qwen3
    templates rewrite earlier assistant turns)."""
    p1 = chat(tok, [{'role': 'user', 'content': c1}])
    full = chat(tok, [{'role': 'user', 'content': c1}, {'role': 'assistant', 'content': f}, {'role': 'user', 'content': c2}])
    if full.startswith(p1 + f):
        return full, p1
    probe = chat(tok, [{'role': 'user', 'content': '\x01'}, {'role': 'assistant', 'content': '\x02'}, {'role': 'user', 'content': '\x03'}])
    mid = probe[probe.index('\x02') + 1: probe.index('\x03')]; end = probe[probe.index('\x03') + 1:]
    return p1 + f + mid + c2 + end, p1


def prefix_of(vl):
    return '<image>' * vl[0] + '\n' + ''.join(LESION_TAG + '<image>' * v + '\n' for v in vl[1:])


def build_two_turn(proc, imgs, t1, meta, findings=None, conclusion=None, device=None, stop_after=None):
    """Two-turn inputs. Training: findings and conclusion are given, labels cover both assistant turns.
    stop_after='turn1': only the first user turn plus the generation prompt (phase 1).
    stop_after='turn2': the first turn, the findings and the clinical turn, plus the generation prompt (phase 2 / tf)."""
    tok = proc.tokenizer
    ii = proc._manual_image_inputs(imgs); vl = [int(v) for v in ii['visual_lengths']]
    u1 = {'role': 'user', 'content': prefix_of(vl) + t1}
    if stop_after == 'turn1':
        text = chat(tok, [u1]); spans = []
    else:
        text, p1 = two_turn_text(tok, u1['content'], findings, ASK.format(meta))
        if stop_after != 'turn2':
            text = text + conclusion + (tok.eos_token or '')
        spans = [(len(p1), len(p1) + len(findings))]
        if stop_after != 'turn2':
            spans.append((len(text) - len(conclusion) - len(tok.eos_token or ''), len(text)))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']; batch = {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long)}
    if spans:
        lab = [t if any(a <= s0 < b for a, b in spans) else -100 for t, (s0, e0) in zip(ids, enc['offset_mapping'])]
        batch['labels'] = torch.tensor([lab])
    batch.update({k: v for k, v in ii.items() if k not in ('visual_lengths', 'resized_image_sizes')})
    return proc._move_batch(batch, device=device, dtype=None), text


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); cfg = {'lesion': a.lesion, 'noevid': a.noevid, 'format': 'two_turn'}
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256); tok = proc.tokenizer
    model = load_model(a.init, a.seed); model.config.use_cache = False
    roi = load_roi() if a.lesion != 'none' else {}
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists() and split_target(r['reference_report'])[0]]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'layout': cfg, 'base': str(G.BASE), 'n_rows': len(rows)}, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = 0; n = 0; t0 = time.time(); agg = []
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n >= a.max_steps:
                break
            t1, meta = split_prompt(r['input_prompt'], a.noevid)
            if a.meta_drop > 0 and random.random() < a.meta_drop:
                meta = EMPTY_META
            f, c = split_target(r['reference_report'])
            batch, _ = build_two_turn(proc, images_of(r, cfg, roi), t1, meta, f, c, device=dev)
            o = model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
            ids, lab = batch['input_ids'][0], batch['labels'][0]; off = o.logits.shape[1] - len(ids)
            pos = torch.nonzero(lab[1:] != -100).squeeze(1)              # logits at t predict token t + 1
            lp = torch.log_softmax(o.logits[0, off + pos].float(), -1)
            loss = -lp.gather(1, lab[1:][pos].unsqueeze(1)).mean()
            (loss / a.accum).backward(); n += 1; agg.append(float(loss))
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                rec = {'seen': n, 'step': step, 'loss': round(float(np.mean(agg[-50:])), 4), 's_per_sample': round((time.time() - t0) / n, 3)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    print('DONE seen', n, 'steps', step, f'{(time.time() - t0) / max(1, n):.2f}s/sample', flush=True)


def setup_eval(model_dir):
    rc = json.load(open(Path(model_dir) / 'run_config.json')); cfg = rc['layout']
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256)
    model = s5.load_report_model(G.BASE, str(Path(model_dir) / 'lora_adapter'))
    return cfg, proc, model


def greedy(model, proc, batch, max_new=160):
    tok = proc.tokenizer; mi = proc.model_input_keys(batch)
    ban = [i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '６'))]; BAN = torch.tensor(ban)
    from transformers import LogitsProcessor, LogitsProcessorList

    class Ban6(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if G.BIRADS_TAIL.search(tok.decode(input_ids[0, -8:].tolist(), skip_special_tokens=True)):
                scores[0, BAN.to(scores.device)] = -float('inf')
            return scores
    oids = model.generate(**mi, max_new_tokens=max_new, do_sample=False, num_beams=1, logits_processor=LogitsProcessorList([Ban6()]))
    gid, _ = s5.safe_extract_generated_ids(oids, mi.get('input_ids'))
    return proc.decode(gid.detach().cpu())[0].strip() if gid.numel() else ''


def in_shard(sid, k, n):
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % n == k


@torch.no_grad()
def cmd_gen(a):
    cfg, proc, model = setup_eval(a.model_dir); roi = load_roi() if cfg['lesion'] != 'none' else {}
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        for line in out.open(encoding='utf-8'):
            try:
                done.add(str(json.loads(line)['sample_id']))
            except Exception:
                pass
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with out.open('a', encoding='utf-8') as f:
        for k, r in enumerate(mine, 1):
            t1, _ = split_prompt(r['prompt'], cfg['noevid']); ims = images_of(r, cfg, roi, blank=a.blank)
            b1, _ = build_two_turn(proc, ims, t1, None, device='cuda', stop_after='turn1'); find = greedy(model, proc, b1)
            b2, _ = build_two_turn(proc, ims, t1, EMPTY_META, find, None, device='cuda', stop_after='turn2'); conc = greedy(model, proc, b2, 60)
            f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'image_path': r['image_path'],
                                'prompt': r['prompt'], 'reference_report': r.get('reference_report', ''), 'findings': find, 'conclusion0': conc,
                                'generated_report': find + conc, 'transform': 'blank_nometa' if a.blank else 'nometa', 'layout': cfg},
                               ensure_ascii=False) + '\n'); f.flush()
            if k % 20 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


@torch.no_grad()
def cmd_tf(a):
    """Per record:
    - an esd_gpu-style top-K record over the findings (turn-1 context), for the descriptor opinions;
    - the BI-RADS six-class distribution at the conclusion's digit, under the empty, own and swapped clinical turns."""
    cfg, proc, model = setup_eval(a.model_dir); tok = proc.tokenizer; roi = load_roi() if cfg['lesion'] != 'none' else {}
    swap = {str(json.loads(l)['sample_id']): json.loads(l)['prompt'] for l in open(a.swap_records, encoding='utf-8') if l.strip()} if a.swap_records else {}
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    mine = [r for r in recs if (r.get('findings') or '').strip() and not (od / f"{r['sample_id']}.pt").exists() and in_shard(r['sample_id'], a.shard, a.nshard)]
    digit_ids = [[i for i in tok(d, add_special_tokens=False)['input_ids'][:1]] for d in '2345']
    from esd_train2 import sub_token_ids
    SUBIDS = sub_token_ids(tok); four = tok('4', add_special_tokens=False)['input_ids'][0]; K = 64; t0 = time.time()
    for k, r in enumerate(mine, 1):
        t1, meta = split_prompt(r['prompt'], cfg['noevid']); ims = images_of(r, cfg, roi, blank=r.get('transform') == 'blank_nometa')
        find, conc = r['findings'], r['conclusion0']
        # findings top-K (turn 1)
        b1, _ = build_two_turn(proc, ims, t1, None, device='cuda', stop_after='turn1'); mi = proc.model_input_keys(b1)
        enc = tok(find, add_special_tokens=False, return_offsets_mapping=True); tgt, offs = enc['input_ids'], [tuple(o) for o in enc['offset_mapping']]
        T = len(tgt); ids = torch.cat([mi['input_ids'], torch.tensor([tgt], device='cuda', dtype=mi['input_ids'].dtype)], 1)
        extra = {kk: v for kk, v in mi.items() if kk not in ('input_ids', 'attention_mask')}
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True, **extra)
        lg = o.logits[0]; L = lg.shape[0]; lp = torch.log_softmax(lg[torch.arange(L - T - 1, L - 1, device=lg.device)].float(), -1); top = lp.topk(K, -1)
        rec = {'sample_id': str(r['sample_id']), 'tgt': torch.tensor(tgt, dtype=torch.int32), 'offs': torch.tensor(offs, dtype=torch.int32),
               'top_ids': top.indices.int().cpu(), 'top_lp': top.values.half().cpu(), 'birads_probe': None, 'L': L, 'T': T, 'q6': {}}
        # BI-RADS at c0's digit under each clinical turn
        m = G.BIRADS_DIGIT.search(conc)
        if m:
            pre = conc[:m.start(1)]
            for cond, mt in (('empty', EMPTY_META), ('meta', meta), ('swap', split_prompt(swap[r['sample_id']], cfg['noevid'])[1] if r['sample_id'] in swap else None)):
                if mt is None:
                    continue
                b2, _ = build_two_turn(proc, ims, t1, mt, find, None, device='cuda', stop_after='turn2'); mi2 = proc.model_input_keys(b2)
                pid = tok(pre, add_special_tokens=False)['input_ids']
                ids2 = torch.cat([mi2['input_ids'], torch.tensor([pid + [four]], device='cuda', dtype=mi2['input_ids'].dtype)], 1)
                ex2 = {kk: v for kk, v in mi2.items() if kk not in ('input_ids', 'attention_mask')}
                o2 = model(input_ids=ids2, attention_mask=torch.ones_like(ids2), use_cache=False, return_dict=True, **ex2)
                lg2 = torch.log_softmax(o2.logits[0, -2:].float(), -1)          # [-2]: the digit position; [-1]: after "4"
                dig = torch.softmax(torch.stack([torch.logsumexp(lg2[0, i_], 0) for i_ in digit_ids]), -1)
                sub = torch.softmax(torch.stack([torch.logsumexp(lg2[1, i_], 0) for i_ in SUBIDS]), -1)
                rec['q6'][cond] = torch.cat([dig[:2], dig[2] * sub, dig[3:]]).cpu()
        torch.save(rec, od / f"{r['sample_id']}.pt")
        if k % 20 == 0:
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--seed', default='s42'); t.add_argument('--init', default='joint', choices=['joint', 'fresh'])
    t.add_argument('--lesion', default='none', choices=['none', '1.5', '3']); t.add_argument('--noevid', action='store_true')
    t.add_argument('--meta_drop', type=float, default=0.1); t.add_argument('--lr', type=float, default=5e-5)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--blank', action='store_true')
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    f = sub.add_parser('tf'); f.add_argument('--model_dir', required=True); f.add_argument('--records', required=True)
    f.add_argument('--swap_records', default=None); f.add_argument('--out_dir', required=True)
    f.add_argument('--shard', type=int, default=0); f.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen, 'tf': cmd_tf}[a.cmd](a)


if __name__ == '__main__':
    main()
