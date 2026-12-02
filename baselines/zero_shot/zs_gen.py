#!/usr/bin/env python3
"""Zero-shot baselines: an open-weight VLM decodes zs_<split>_<cond>.jsonl of zs_prep.py greedily,
without any training. "BI-RADS 6" is banned as in the deployed decode, and thinking is switched off where the chat template
supports it. Batched, left-padded generation with a batch-1 fallback on out-of-memory; resumable; sharded by sample id.
Usage: zs_gen.py MODEL RECORDS OUT [--shard k --nshard n] [--bs 8] [--limit N] [--max_new 448]"""
import argparse, hashlib, json, re, time
from pathlib import Path
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

BB = (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones')
QPIX = dict(min_pixels=128 * 32 * 32, max_pixels=320 * 32 * 32)     # as in the Qwen3.8 cross-family run (esd_xf2.py)
REG = {'qwen35_9b': ('Qwen__Qwen3.5-9B', 'bf16', QPIX),
       'qwen38_27b': ('Qwen__Qwen3.8-27B', '4bit', QPIX),
       'hmflash_27b': ('ZJU-AI4H__Hulu-Med-Flash-Preview-27B', '4bit', QPIX),
       'internvl35_8b': ('OpenGVLab__InternVL3_5-8B-HF', 'bf16', {}),
       'lingshu_i8b': ('lingshu-medical-mllm__Lingshu-I-8B', 'bf16', {}),
       'huatuo_7b': ('FreedomIntelligence__HuatuoGPT-Vision-7B-Qwen2.5VL', 'bf16', {})}
BIRADS_TAIL = re.compile(r'BI-?RADS[\s:\uff1a]*$', re.I)
THINK = re.compile(r'<think>.*?</think>|</?think>', re.S)
CONC = re.compile(r'(\u8d85\u58f0\u63d0\u793a|\u8bca\u65ad\u7ed3\u8bba)[^\n]*?BI-?RADS[\s:\uff1a]*[\[\uff3b\u3010]?\s*[0-9][abcABC]?\s*[\]\uff3d\u3011]?\s*\u7c7b')
# end of the conclusion: "...BI-RADS X\u7c7b", also when the template's square brackets were kept around X
SLOT = re.compile(r'[\[\uff3b\u3010]([^\[\]\uff3b\uff3d\u3010\u3011/\uff0f\n]{1,24})[\]\uff3d\u3011]')     # a filled slot: brackets around one value


def load(name):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    d, q, pix = REG[name]
    path = f'{BB}/{d}'
    try:
        proc = AutoProcessor.from_pretrained(path, **pix)
    except TypeError:
        proc = AutoProcessor.from_pretrained(path)
    kw = dict(device_map={'': 0}, attn_implementation='sdpa')
    if q == '4bit':
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['visual', 'vision', 'lm_head', 'merger'])
    try:
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
    tok = proc.tokenizer
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return proc, model.eval()


def chat(proc, prompt):
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    try:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class Ban6(LogitsProcessor):
    """no category 6 right after 'BI-RADS', as in the deployed decode"""
    def __init__(self, tok):
        self.tok = tok
        self.ban = torch.tensor([i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '\uff16'))], device='cuda')

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            if BIRADS_TAIL.search(self.tok.decode(input_ids[b, -8:].tolist(), skip_special_tokens=True)):
                scores[b, self.ban] = -float('inf')
        return scores


class StopAtConclusion(StoppingCriteria):
    """stop a sequence once its conclusion has named a category (some models repeat the report until max_new)"""
    def __init__(self, tok, n0):
        self.tok, self.n0 = tok, n0

    def __call__(self, input_ids, scores, **kw):
        return torch.tensor([bool(CONC.search(self.tok.decode(input_ids[b, self.n0:], skip_special_tokens=True)))
                             for b in range(input_ids.shape[0])], device=input_ids.device)


def first_report(text):
    """the first complete report: thinking tags removed, everything after the first named category dropped, and the template's
    square brackets removed around a single filled value (a slot left with its list of options stays and does not parse)"""
    text = THINK.sub('', text).strip()
    m = CONC.search(text)
    if m:
        text = text[:m.end()] + '\u3002'
    return SLOT.sub(r'\1', text)


def in_shard(sid, k, n):
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % n == k


def to_dev(enc):
    return {k: (v.to('cuda', dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to('cuda')) if torch.is_tensor(v) else v
            for k, v in enc.items()}


@torch.no_grad()
def generate(proc, model, ban, rows, max_new):
    texts = [chat(proc, r['prompt']) for r in rows]
    ims = [Image.open(r['image']).convert('RGB') for r in rows]
    enc = to_dev(proc(text=texts, images=ims, padding=True, return_tensors='pt'))
    n0 = enc['input_ids'].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1, logits_processor=LogitsProcessorList([ban]),
                         stopping_criteria=StoppingCriteriaList([StopAtConclusion(proc.tokenizer, n0)]))
    raw = [proc.tokenizer.decode(o[n0:], skip_special_tokens=True) for o in out]
    return [(first_report(r), r) for r in raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=sorted(REG)); ap.add_argument('records'); ap.add_argument('out')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--max_new', type=int, default=448)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.records, encoding='utf-8') if l.strip()]
    out = Path(a.out); done = set()
    if out.exists():
        done = {str(json.loads(l)['sample_id']) for l in out.open(encoding='utf-8') if l.strip()}
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    if a.limit:
        mine = mine[:a.limit]
    proc, model = load(a.model)
    ban = Ban6(proc.tokenizer)
    t0 = time.time(); k = 0
    with out.open('a', encoding='utf-8') as f:
        for i in range(0, len(mine), a.bs):
            chunk = mine[i:i + a.bs]
            try:
                gens = generate(proc, model, ban, chunk, a.max_new)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gens = [generate(proc, model, ban, [r], a.max_new)[0] for r in chunk]
            for r, g in zip(chunk, gens):
                f.write(json.dumps({'sample_id': r['sample_id'], 'patient_id': r.get('patient_id'), 'generated_report': g[0], 'raw_report': g[1]},
                                   ensure_ascii=False) + '\n')
            f.flush(); k += len(chunk)
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), f'{(time.time() - t0) / max(1, len(mine)):.2f}s/it', flush=True)


if __name__ == '__main__':
    main()
