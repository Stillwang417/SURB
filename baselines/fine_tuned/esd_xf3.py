#!/usr/bin/env python3
"""Same-recipe fine-tuned baselines: esd_xf2.py with the base model taken from XF_BASE
(default Qwen3.8-27B, the 10-15 cross-family run) and batched greedy decoding. Training is unchanged: QLoRA (4-bit NF4 LLM,
vision tower and lm_head kept in bf16), one user turn = key frame + the record's full input prompt, target = the placeholder
report, LoRA r16/alpha32 on the LLM's attention and MLP. gen: left-padded batches; "BI-RADS 6" banned as in the deployed
decode; a sequence stops once its conclusion names a category; thinking switched off.
"""
import argparse, hashlib, json, os, random, re, time
from pathlib import Path
import numpy as np
import torch

BASE = os.environ.get('XF_BASE', (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones/Qwen__Qwen3.8-27B'))
CONC = re.compile(r'(\u8d85\u58f0\u63d0\u793a|\u8bca\u65ad\u7ed3\u8bba)[^\n]*?BI-?RADS\s*[0-9][abcABC]?\s*\u7c7b')
LLM_LORA = r'.*\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.[a-z_]+_proj|mlp\.(gate|up|down)_proj)$'   # LLM only (vision uses blocks)
BIRADS_TAIL = re.compile(r'BI-?RADS[\s:\uff1a]*$', re.I)
PIX = dict(min_pixels=128 * 32 * 32, max_pixels=320 * 32 * 32)


def load(adapter=None, trainable=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    try:
        proc = AutoProcessor.from_pretrained(BASE, **PIX)
    except TypeError:
        proc = AutoProcessor.from_pretrained(BASE)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=['visual', 'vision', 'lm_head', 'merger'])
    kw = dict(quantization_config=q, device_map={'': 0}, attn_implementation='sdpa')
    try:
        model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(BASE, torch_dtype=torch.bfloat16, **kw)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LLM_LORA, task_type='CAUSAL_LM'))
    return proc, model


def chat(proc, prompt):
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    try:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode(proc, image, prompt, target=None):
    from PIL import Image
    enc = proc(text=[chat(proc, prompt)], images=[Image.open(image).convert('RGB')], return_tensors='pt')
    if target is not None:
        end = getattr(proc.tokenizer, 'eos_token', None) or '<|im_end|>'
        t = proc.tokenizer(target + end, add_special_tokens=False, return_tensors='pt')['input_ids']
        enc['labels'] = torch.cat([torch.full_like(enc['input_ids'], -100), t], 1)
        enc['input_ids'] = torch.cat([enc['input_ids'], t], 1); enc['attention_mask'] = torch.ones_like(enc['input_ids'])
        if 'mm_token_type_ids' in enc:
            enc['mm_token_type_ids'] = torch.cat([enc['mm_token_type_ids'], torch.zeros_like(t)], 1)
    return {k: (v.to('cuda') if torch.is_tensor(v) else v) for k, v in enc.items()}


def cmd_train(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    proc, model = load(trainable=True); model.print_trainable_parameters(); model.config.use_cache = False
    rows = [json.loads(l) for l in open(a.train, encoding='utf-8') if l.strip()]; random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | {'base': BASE, 'n_rows': len(rows), 'format': 'single_prompt_with_metadata'}, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time(); agg = []
    for ep in range(a.epochs):
        for r in rows:
            if a.max_steps and n >= a.max_steps:
                break
            loss = model(**encode(proc, r['image'], r['prompt'], r['target'])).loss
            (loss / a.accum).backward(); n += 1; agg.append(float(loss))
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                rec = {'seen': n, 'step': step, 'loss': round(float(np.mean(agg[-50:])), 4), 's_per_sample': round((time.time() - t0) / n, 3),
                       'gpu_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    print('DONE seen', n, 'steps', step, f'{(time.time() - t0) / max(1, n):.2f}s/sample', flush=True)


def in_shard(sid, k, n):
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % n == k


@torch.no_grad()
def cmd_gen(a):
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    from PIL import Image
    proc, model = load(str(Path(a.model_dir) / 'lora_adapter')); model.eval(); tok = proc.tokenizer
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    BAN = torch.tensor([i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '\uff16'))], device='cuda')

    class Ban6(LogitsProcessor):
        def __call__(self, input_ids, scores):
            for k in range(input_ids.shape[0]):
                if BIRADS_TAIL.search(tok.decode(input_ids[k, -8:].tolist(), skip_special_tokens=True)):
                    scores[k, BAN] = -float('inf')
            return scores

    class Stop(StoppingCriteria):
        def __init__(self, n0):
            self.n0 = n0

        def __call__(self, input_ids, scores, **kw):
            return torch.tensor([bool(CONC.search(tok.decode(input_ids[k, self.n0:], skip_special_tokens=True))) for k in range(input_ids.shape[0])],
                                device=input_ids.device)

    def run(chunk):
        enc = proc(text=[chat(proc, r['prompt']) for r in chunk], images=[Image.open(r['image']).convert('RGB') for r in chunk],
                   padding=True, return_tensors='pt')
        enc = {k: (v.to('cuda') if torch.is_tensor(v) else v) for k, v in enc.items()}; n0 = enc['input_ids'].shape[1]
        o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, num_beams=1, logits_processor=LogitsProcessorList([Ban6()]),
                           stopping_criteria=StoppingCriteriaList([Stop(n0)]))
        return [tok.decode(x[n0:], skip_special_tokens=True).strip() for x in o]
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    out = Path(a.out.replace('{shard}', str(a.shard))); done = set()
    if out.exists():
        done = {str(json.loads(l)['sample_id']) for l in out.open(encoding='utf-8') if l.strip()}
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    if a.limit:
        mine = mine[:a.limit]
    t0 = time.time(); k = 0
    with out.open('a', encoding='utf-8') as f:
        for i in range(0, len(mine), a.bs):
            chunk = mine[i:i + a.bs]
            try:
                gens = run(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); gens = [run([r])[0] for r in chunk]
            for r, g in zip(chunk, gens):
                f.write(json.dumps({'sample_id': r['sample_id'], 'patient_id': r.get('patient_id'), 'prompt': r['prompt'], 'raw': g}, ensure_ascii=False) + '\n')
            f.flush(); k += len(chunk)
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); t.add_argument('--train', required=True); t.add_argument('--seed', default='s42'); t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max_steps', type=int, default=0); t.add_argument('--out_dir', required=True)
    g = sub.add_parser('gen'); g.add_argument('--model_dir', required=True); g.add_argument('--records', required=True)
    g.add_argument('--out', required=True); g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    g.add_argument('--limit', type=int, default=0); g.add_argument('--max_new', type=int, default=200); g.add_argument('--bs', type=int, default=8)
    a = ap.parse_args()
    {'train': cmd_train, 'gen': cmd_gen}[a.cmd](a)


if __name__ == '__main__':
    main()
