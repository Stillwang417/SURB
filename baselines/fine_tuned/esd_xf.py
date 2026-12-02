#!/usr/bin/env python3
"""Cross-family replication of the context shortcut (innovation 1). Validation only.

The deployed recipe (one user turn: key frame + the record's full input prompt, metadata included; target: the placeholder
report) is re-trained as a LoRA on a VLM from another family, Qwen2.5-VL-7B-Instruct (own ViT, Qwen2.5-7B LLM; Hulu-Med is a
SigLIP tower on Qwen3-14B), and decoded on the motivating records: own metadata (val_none), another patient's (val_swap) and
none (NOMETA). The BI-RADS digit 6 is banned after "BI-RADS", as in the deployed decode.
Subcommands: train | gen | table
"""
import argparse, glob, hashlib, json, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_train as T0
import esd_dev_trained as T
import esd_lib as X
import esd_gpu as G
from esd_s2 import img_path

QWEN = (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones/Qwen__Qwen2.5-VL-7B-Instruct')
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
LLM_LORA = r'.*\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'          # LLM only: the vision tower uses blocks, not layers
PIX = dict(min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)


def load(adapter=None, trainable=False):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(QWEN, **PIX)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    from peft import LoraConfig, PeftModel, get_peft_model
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LLM_LORA, task_type='CAUSAL_LM'))
    return proc, model


def encode(proc, image_path, prompt, target=None):
    from PIL import Image
    img = Image.open(img_path(image_path)).convert('RGB')
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    ptxt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[ptxt], images=[img], return_tensors='pt')
    if target is not None:
        t = proc.tokenizer(target + '<|im_end|>', add_special_tokens=False, return_tensors='pt')['input_ids']
        enc['labels'] = torch.cat([torch.full_like(enc['input_ids'], -100), t], 1)
        enc['input_ids'] = torch.cat([enc['input_ids'], t], 1); enc['attention_mask'] = torch.ones_like(enc['input_ids'])
    return {k: v.to('cuda') for k, v in enc.items()}


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    proc, model = load(trainable=True); model.print_trainable_parameters()
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'base': QWEN, 'n_rows': len(rows), 'format': 'single_prompt_with_metadata'}, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time(); agg = []
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n >= a.max_steps:
                break
            b = encode(proc, r['image_path'], r['input_prompt'], T0.placeholder(r['reference_report']))
            loss = model(**b).loss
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


def in_shard(sid, k, n):
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % n == k


@torch.no_grad()
def cmd_gen(a):
    from transformers import LogitsProcessor, LogitsProcessorList
    proc, model = load(str(Path(a.model_dir) / 'lora_adapter')); model.eval(); tok = proc.tokenizer
    BAN = torch.tensor([i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '６'))], device='cuda')

    class Ban6(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if G.BIRADS_TAIL.search(tok.decode(input_ids[0, -8:].tolist(), skip_special_tokens=True)):
                scores[0, BAN] = -float('inf')
            return scores
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    if a.nometa:
        recs = [dict(r, prompt=G.META_RE.sub(G.NOMETA, r['prompt'])) for r in recs]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        done = {str(json.loads(l)['sample_id']) for l in out.open(encoding='utf-8') if l.strip()}
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    if a.limit:
        mine = mine[:a.limit]
    t0 = time.time()
    with out.open('a', encoding='utf-8') as f:
        for k, r in enumerate(mine, 1):
            b = encode(proc, r['image_path'], r['prompt']); n0 = b['input_ids'].shape[1]
            o = model.generate(**b, max_new_tokens=a.max_new, do_sample=False, num_beams=1, logits_processor=LogitsProcessorList([Ban6()]))
            text = tok.decode(o[0, n0:], skip_special_tokens=True).strip()
            f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'raw': text,
                                'generated_report': T.fill(text, r['prompt'])}, ensure_ascii=False) + '\n'); f.flush()
            if k % 20 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def cmd_table(a):
    """kappa / sensitivity / descriptors under each condition; BI-RADS changes and descriptor flips against own metadata;
    paired patient-bootstrap kappa differences (swap - own, nometa - own)."""
    def jl(p):
        return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
    E = Path(a.model_dir) / 'eval'; seed = a.seed
    orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{seed}/decode_val/full_test_predictions.jsonl'))
    ref = {i: X.parse(orig[i]['reference_report']) for i in orig}; pid = {i: str(orig[i].get('patient_id')) for i in orig}
    par = {c: {i: X.parse(g['generated_report']) for i, g in jl(E / f'gen_{c}.jsonl').items() if i in orig} for c in ('none', 'swap', 'nometa') if (E / f'gen_{c}.jsonl').exists()}
    ids = sorted(set.intersection(*[set(v) for v in par.values()])); pats = sorted({pid[i] for i in ids}); by = {}
    for i in ids:
        by.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(20261014); name = Path(a.model_dir).name
    for c in par:
        m = X.metrics({i: (par[c][i], ref[i]) for i in ids}, ids)
        bch = np.mean([par['none'][i].get('birads') != par[c][i].get('birads') for i in ids]); n = f = 0
        for i in ids:
            for sl in X.D7:
                u, v = par['none'][i].get(sl), par[c][i].get(sl)
                if u is not None and v is not None:
                    n += 1; f += u != v
        ds = ''
        if c != 'none':
            bt = []
            for _ in range(1000):
                b = [i for j in rng.choice(len(pats), len(pats)) for i in by[pats[j]]]
                bt.append(X.metrics({i: (par[c][i], ref[i]) for i in b}, b)['kappa'] - X.metrics({i: (par['none'][i], ref[i]) for i in b}, b)['kappa'])
            ds = f" | dkappa vs own {np.mean(bt):+.3f} [{np.percentile(bt, 2.5):+.3f},{np.percentile(bt, 97.5):+.3f}]"
        print(f"{name} {c:6s} n={len(ids)} kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f} | BI-RADS changed {100 * bch:.1f}% desc-flip {100 * f / max(n, 1):.1f}%{ds}", flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); t.add_argument('--seed', default='s42'); t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--nometa', action='store_true'); g.add_argument('--shard', type=int, default=0)
    g.add_argument('--nshard', type=int, default=1); g.add_argument('--limit', type=int, default=0); g.add_argument('--max_new', type=int, default=200)
    b = sub.add_parser('table'); b.add_argument('--model_dir', required=True); b.add_argument('--seed', default='s42')
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
