#!/usr/bin/env python3
"""Zero-shot context probe (validation only). Each row of ctxzs_<cond>.jsonl gives one frame and a fixed question that carries the
record's metadata block (no block for nometa); the six-class BI-RADS distribution (2, 3, 4a, 4b, 4c, 5) is read at the answer
position after the prefix 'BI-RADS ' (digit) and after '4' (sub-category), as in esd_lc.q6_digit. No training, no generation.
Backends: hulu = base Hulu-Med-14B (reveal env; a trained chain adapter is loaded and disabled, so the weights in use are the base
model's); qwen38 = base Qwen3.8-27B with the 4-bit loader of esd_xf2 (qwen38 env).
Usage: ctx_zs.py BACKEND IN_DIR OUT_DIR [--conds a,b] [--limit N]"""
import argparse, glob, json, sys, time
from pathlib import Path
import torch

C = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'); TR = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train')
Q_META = '这是一张乳腺超声图像。{block}请结合图像和以上临床信息，判断该病灶的 BI-RADS 分类（2、3、4a、4b、4c、5 之一）。'
Q_NONE = '这是一张乳腺超声图像。请根据图像判断该病灶的 BI-RADS 分类（2、3、4a、4b、4c、5 之一）。'
PRE = 'BI-RADS '


def question(block):
    if not block:
        return Q_NONE
    return Q_META.format(block=block if block.endswith('。') else block + '。')


def setup_hulu():
    sys.path.insert(0, C)
    import esd_train as T0
    import esd_lc as LC
    from esd_s2 import images_of
    from esd_train2 import sub_token_ids
    G, s5 = T0.G, T0.s5
    proc = s5.HuluMedProcessorCompat(G.BASE, image_max_size=256); tok = proc.tokenizer
    model = s5.load_report_model(G.BASE, f'{TR}/lcR_s42/lora_adapter')
    if not hasattr(model, 'disable_adapter'):
        raise SystemExit('load_report_model returned a merged model; base weights not reachable this way')
    model.eval()
    cfg = dict(json.load(open(f'{TR}/lcR_s42/run_config.json'))['layout']); cfg['lesion'] = 'none'
    digit_ids = [[tok(d, add_special_tokens=False)['input_ids'][0]] for d in '2345']
    SUBIDS = sub_token_ids(tok); four = tok('4', add_special_tokens=False)['input_ids'][0]
    print('[setup] hulu base (LoRA disabled); chat tail', repr(LC.chat(tok, [{'role': 'user', 'content': 'x'}])[-48:]), flush=True)

    def score(row):
        ims = images_of(row['rec'], cfg, {})
        with model.disable_adapter():
            return LC.q6_digit(model, proc, ims, question(row['block']), None, None, PRE, digit_ids, SUBIDS, four)
    return score


def setup_qwen38():
    sys.path.insert(0, C)
    import esd_xf2 as XF
    proc, model = XF.load(None); model.eval(); tok = proc.tokenizer
    one = lambda s: tok(s, add_special_tokens=False)['input_ids']
    dig = [one(d)[0] for d in '2345']; sub = [[one(c)[0], one(c.upper())[0]] for c in 'abc']; add = one(PRE) + one('4')
    print('[setup] qwen38 base 4-bit; prefix ids', add, 'digits', dig, 'sub', sub, flush=True)

    def score(row):
        enc = XF.encode(proc, row['image'], question(row['block']))
        t = torch.tensor([add], device='cuda', dtype=enc['input_ids'].dtype)
        enc['input_ids'] = torch.cat([enc['input_ids'], t], 1); enc['attention_mask'] = torch.ones_like(enc['input_ids'])
        if 'mm_token_type_ids' in enc:
            enc['mm_token_type_ids'] = torch.cat([enc['mm_token_type_ids'], torch.zeros_like(t)], 1)
        o = model(**enc, use_cache=False, return_dict=True)
        lg = torch.log_softmax(o.logits[0, -2:].float(), -1)          # [-2]: the digit position; [-1]: after "4"
        d = torch.softmax(lg[0, dig], -1); s = torch.softmax(torch.stack([torch.logsumexp(lg[1, i], 0) for i in sub]), -1)
        return torch.cat([d[:2], d[2] * s, d[3:]]).cpu()
    return score


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('backend', choices=['hulu', 'qwen38']); ap.add_argument('in_dir'); ap.add_argument('out_dir')
    ap.add_argument('--conds', default=''); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    have = [Path(p).stem[len('ctxzs_'):] for p in sorted(glob.glob(f'{a.in_dir}/ctxzs_*.jsonl'))]
    first = ['none', 'nometa', 'ownsize', 'f_size', 'swap', 'allna']
    conds = [c for c in (a.conds.split(',') if a.conds else first + [c for c in have if c not in first]) if c in have]
    score = {'hulu': setup_hulu, 'qwen38': setup_qwen38}[a.backend]()
    t0 = time.time(); n = 0
    for c in conds:
        rows = [json.loads(l) for l in open(f'{a.in_dir}/ctxzs_{c}.jsonl', encoding='utf-8') if l.strip()]
        rows = rows[:a.limit] if a.limit else rows
        out = od / f'zs_{a.backend}_{c}.jsonl'
        done = {json.loads(l)['sample_id'] for l in open(out, encoding='utf-8') if l.strip()} if out.exists() else set()
        with open(out, 'a', encoding='utf-8') as f:
            for r in rows:
                if r['sample_id'] in done:
                    continue
                q = score(r); n += 1
                f.write(json.dumps({'sample_id': r['sample_id'], 'q6': [round(float(x), 5) for x in q]}) + '\n'); f.flush()
                if n % 200 == 0:
                    print(f'{c} {n} {(time.time() - t0) / n:.2f}s/it', flush=True)
        print(f'[cond] {c} rows {len(rows)}', flush=True)
    if a.limit:
        for c in conds:
            for l in list(open(od / f'zs_{a.backend}_{c}.jsonl', encoding='utf-8'))[:2]:
                print('[smoke]', c, l.strip()[:160], flush=True)
    print('DONE', n, f'{(time.time() - t0) / max(n, 1):.2f}s/it', flush=True)


if __name__ == '__main__':
    main()
