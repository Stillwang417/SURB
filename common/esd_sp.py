#!/usr/bin/env python3
"""Single-prompt report generation with the clinical metadata in the prompt: the deployed recipe, re-trained as a fresh LoRA
on the base that REVEAL_BASE names (Hulu-Med-14B, or Hulu-Med-32B whose LLM is Qwen2.5). Used to replicate the context shortcut
on a fresh adapter and on another backbone. Validation only.

train  one user turn = image(s) + the record's full input prompt (metadata included); labels cover the placeholder report
       (findings and conclusion, as in the evidence-first runs).
gen    greedy report for each record of --records (the motivating test's val_none / val_swap / val_nometa prompts); the text
       is filled from the record's own prompt before parsing, so only the conclusion and the descriptors can move.
Subcommands: train | gen
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_dev_trained as T
from esd_s2 import img_path, load_roi, images_of, load_model
from esd_ef import chat, prefix_of, greedy, in_shard, setup_eval

X, G, s5 = T0.X, T0.G, T0.s5


def build_one(proc, imgs, prompt, target=None, device=None):
    tok = proc.tokenizer
    ii = proc._manual_image_inputs(imgs); vl = [int(v) for v in ii['visual_lengths']]
    p = chat(tok, [{'role': 'user', 'content': prefix_of(vl) + prompt}])
    text = p if target is None else p + target + (tok.eos_token or '')
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids = enc['input_ids']
    batch = {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long)}
    if target is not None:
        batch['labels'] = torch.tensor([[t if s0 >= len(p) else -100 for t, (s0, e0) in zip(ids, enc['offset_mapping'])]])
    batch.update({k: v for k, v in ii.items() if k not in ('visual_lengths', 'resized_image_sizes')})
    return proc._move_batch(batch, device=device, dtype=None)


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); cfg = {'lesion': 'none', 'noevid': False, 'format': 'single_prompt_with_metadata'}
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256)
    model = load_model('fresh', a.seed); model.config.use_cache = False
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'layout': cfg, 'base': str(G.BASE), 'n_rows': len(rows)}, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time(); agg = []
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n >= a.max_steps:
                break
            batch = build_one(proc, images_of(r, cfg, {}), r['input_prompt'], T0.placeholder(r['reference_report']), device=dev)
            o = model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
            ids, lab = batch['input_ids'][0], batch['labels'][0]; off = o.logits.shape[1] - len(ids)
            pos = torch.nonzero(lab[1:] != -100).squeeze(1)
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


@torch.no_grad()
def cmd_gen(a):
    cfg, proc, model = setup_eval(a.model_dir); model.eval()
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        for line in out.open(encoding='utf-8'):
            try:
                done.add(str(json.loads(line)['sample_id']))
            except Exception:
                pass
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    if a.limit:
        mine = mine[:a.limit]
    t0 = time.time()
    with out.open('a', encoding='utf-8') as f:
        for k, r in enumerate(mine, 1):
            batch = build_one(proc, images_of(r, cfg, {}), r['prompt'], device='cuda')
            text = greedy(model, proc, batch, max_new=a.max_new)
            f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'raw': text,
                                'generated_report': T.fill(text, r['prompt'])}, ensure_ascii=False) + '\n'); f.flush()
            if k % 20 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); t.add_argument('--seed', default='s42'); t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    g.add_argument('--limit', type=int, default=0); g.add_argument('--max_new', type=int, default=200)
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen}[a.cmd](a)


if __name__ == '__main__':
    main()
