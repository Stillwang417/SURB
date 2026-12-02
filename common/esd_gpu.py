#!/usr/bin/env python3
"""Evidential slot decoding (ESD), GPU part. Runs in the REVEAL venv from $SURB_ROOT/mm_uncbirads.

gen  Greedy decoding of transformed copies of existing prediction records, with the deployed generate call of
     stage508 (do_sample=False, num_beams=1, max_new_tokens=160) and the no-category-6 ban of decode_shard_no6.py.
     --transform none | nometa | blank rebuilds the prompt and image exactly as the paper's audit decodes do
     (checked on the test split: both transforms reproduce all 444 audit prompts).
tf   One teacher-forced pass of the report model over prompt + generated report. Saves, for every report token, the
     top-K next-token log-probabilities, the log-probability of the actual token, the entropy and whether the argmax
     equals the actual token. For the BI-RADS category it also saves the distribution over the sub-category after "4".
     Nothing is generated. One small .pt file per record, so interrupted runs resume.

Usage:
  esd_gpu.py gen --records R.jsonl --transform blank --adapter A --out O.jsonl --shard k --nshard n
  esd_gpu.py tf  --records R.jsonl --adapter A --out_dir D --shard k --nshard n [--topk 64]
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/scripts')); sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads'))
import torch
from transformers import LogitsProcessor, LogitsProcessorList
import stage508_eval_stage499_full_test_report as s5

BASE = os.environ.get('REVEAL_BASE', (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B'))
BLANK_IMG = (__import__('os').environ['SURB_ROOT'] + '/ablation_inputs/constant_gray.jpg')
META_RE = re.compile('\u53ef\u7528\u4e34\u5e8a\u5143\u6570\u636e\uff1a.*$', re.S)
NOMETA = ('\u53ef\u7528\u4e34\u5e8a\u5143\u6570\u636e\uff1a\u5e74\u9f84\uff1a\u672a\u63d0\u4f9b\uff1b\u4f4d\u7f6e\uff1a'
          '\u672a\u63d0\u4f9b\uff1b\u51e0\u70b9\u65b9\u5411\uff1a\u672a\u63d0\u4f9b\uff1b\u5927\u5c0f\uff1a\u672a\u63d0\u4f9b\u3002')
EVID_RE = re.compile('\u5f71\u50cf\u81ea\u52a8\u8bfb\u7247\uff08[^\uff09]*\uff09\uff1a[^\u3002]*\u3002')
BLANK_EVID = ('\u5f71\u50cf\u81ea\u52a8\u8bfb\u7247\uff08\u4ec5\u4f9b\u53c2\u8003\uff09\uff1a'
              '\u672a\u68c0\u51fa\u660e\u786e\u75c5\u7076\uff0c\u63cf\u8ff0\u7b26\u65e0\u6cd5\u8bc4\u4f30\u3002')
BIRADS_TAIL = re.compile(r'BI-?RADS[\s:\uff1a]*$', re.I)
BIRADS_DIGIT = re.compile(r'BI-?RADS[\s:\uff1a]*([0-9])', re.I)


def transform(rec, kind):
    r = dict(rec)
    if kind == 'nometa':
        r['prompt'] = META_RE.sub(NOMETA, r['prompt'])
    elif kind in ('blank', 'blank_nometa'):
        assert len(EVID_RE.findall(r['prompt'])) == 1, r.get('sample_id')
        r['prompt'] = EVID_RE.sub(BLANK_EVID, r['prompt'])
        r['image_path'] = BLANK_IMG
        if kind == 'blank_nometa':
            r['prompt'] = META_RE.sub(NOMETA, r['prompt'])
    elif kind != 'none':
        raise ValueError(kind)
    return r


def in_shard(sid, shard, nshard):
    """Stable sharding by sample id, so resumed runs never hand a record to two workers."""
    return int(hashlib.md5(str(sid).encode()).hexdigest(), 16) % nshard == shard


def load_records(path):
    out = []
    for line in open(path, encoding='utf-8'):
        if line.strip():
            out.append(json.loads(line))
    return out


def setup(adapter):
    proc = s5.HuluMedProcessorCompat(BASE, image_max_size=256)
    model = s5.load_report_model(BASE, adapter)
    return proc, model


def cmd_gen(a, loaded=None):
    recs = [transform(r, a.transform) for r in load_records(a.records)]
    done = set()
    out = Path(a.out.replace('{shard}', str(a.shard)))
    if out.exists():
        for line in out.open(encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if (r.get('generated_report') or '').strip() and not r.get('generation_error'):
                done.add(str(r['sample_id']))
    mine = [r for r in recs if str(r['sample_id']) not in done and in_shard(r['sample_id'], a.shard, a.nshard)]
    print(f'gen transform={a.transform} records={len(recs)} done={len(done)} this_shard={len(mine)}', flush=True)
    if not mine:
        print('DONE 0', flush=True); return
    dev = torch.device('cuda')
    proc, model = loaded or setup(a.adapter)
    tok = proc.tokenizer
    ban = [i for i in range(len(tok)) if tok.decode([i]).strip().startswith(('6', '\uff16'))]
    BAN, BANSET = torch.tensor(ban, dtype=torch.long), set(ban)

    class BanCategory6(LogitsProcessor):
        def __init__(self):
            self.changed = False

        def __call__(self, input_ids, scores):
            for b in range(input_ids.shape[0]):
                if BIRADS_TAIL.search(tok.decode(input_ids[b, -8:].tolist(), skip_special_tokens=True)):
                    if int(scores[b].argmax()) in BANSET:
                        self.changed = True
                    scores[b, BAN.to(scores.device)] = -float('inf')
            return scores

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open('a', encoding='utf-8') as f, torch.no_grad():
        for k, row in enumerate(mine, 1):
            rec = {'sample_id': str(row['sample_id']), 'patient_id': row.get('patient_id'), 'image_path': row['image_path'],
                   'prompt': row['prompt'], 'reference_report': row.get('reference_report', ''), 'transform': a.transform}
            lp = BanCategory6()
            try:
                inputs = proc.build_generate_inputs(row['image_path'], row['prompt'], device=dev, max_prompt_tokens=768,
                                                    max_new_tokens=160)
                mi = proc.model_input_keys(inputs)
                oids = model.generate(**mi, max_new_tokens=160, do_sample=False, num_beams=1,
                                      logits_processor=LogitsProcessorList([lp]))
                gid, tr = s5.safe_extract_generated_ids(oids, mi.get('input_ids'))
                txt = proc.decode(gid.detach().cpu())[0] if gid.numel() else ''
                rec.update({'generated_report': txt.strip(), 'generation_error': None, 'extract_trace': tr})
            except Exception as e:
                rec.update({'generated_report': '', 'generation_error': s5.sanitize_error(e), 'extract_trace': {}})
            rec['no6_changed'] = lp.changed
            rec['parsed_reference_slots'] = s5.parse_report(rec['reference_report'])
            rec['parsed_generated_slots'] = s5.parse_report(rec['generated_report'])
            rec = s5.redact(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
            if k % 10 == 0:
                print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it', flush=True)
    print('DONE', len(mine), flush=True)


def token_offsets(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc.get('offset_mapping')
    if offs is None:  # slow tokenizer: rebuild offsets from cumulative decoding
        offs, prev = [], ''
        for j in range(len(ids)):
            cur = tok.decode(ids[:j + 1])
            offs.append((len(prev), len(cur))); prev = cur
    return list(ids), [tuple(o) for o in offs]


@torch.no_grad()
def cmd_tf(a, loaded=None):
    if not Path(a.records).exists():
        print(f'tf: {a.records} not present (another shard owns it)', flush=True); return
    recs = load_records(a.records)
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    mine = [r for r in recs if (r.get('generated_report') or '').strip() and not (od / f"{r['sample_id']}.pt").exists()
            and in_shard(r['sample_id'], a.shard, a.nshard)]
    print(f'tf records={len(recs)} this_shard={len(mine)} out={od}', flush=True)
    if not mine:
        print('DONE 0', flush=True); return
    dev = torch.device('cuda')
    proc, model = loaded or setup(a.adapter)
    tok = proc.tokenizer
    four = tok('4', add_special_tokens=False)['input_ids']
    assert len(four) == 1, four
    four = four[0]
    K = a.topk
    t0 = time.time(); agree_all = []
    for k, rec in enumerate(mine, 1):
        gen = rec['generated_report']
        inputs = proc.build_generate_inputs(rec['image_path'], rec['prompt'], device=dev, max_prompt_tokens=768, max_new_tokens=160)
        mi = proc.model_input_keys(inputs)
        tgt, offs = token_offsets(tok, gen)
        T = len(tgt)
        ids = torch.cat([mi['input_ids'], torch.tensor([tgt], device=dev, dtype=mi['input_ids'].dtype)], 1)
        extra = {kk: v for kk, v in mi.items() if kk not in ('input_ids', 'attention_mask')}
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, return_dict=True, **extra)
        logits = out.logits[0]
        L = logits.shape[0]                      # may be shorter than ids if visual tokens are compressed
        pos = torch.arange(L - T - 1, L - 1, device=logits.device)
        lp = torch.log_softmax(logits[pos].float(), -1)
        top = lp.topk(K, -1)
        tg = torch.tensor(tgt, device=lp.device)
        act = lp[torch.arange(T, device=lp.device), tg]
        ent = -(lp.exp() * lp).sum(-1)
        agree = (lp.argmax(-1) == tg).float()
        probe = None
        m = BIRADS_DIGIT.search(gen)
        if m:
            c = m.start(1)
            j = next((t for t, (s0, e0) in enumerate(offs) if s0 <= c < e0), None)
            if j is not None:
                if tok.decode([tgt[j]]).strip().startswith('4') and j + 1 < T:
                    probe = {'j': j, 'src': 'pass', 'top_ids': top.indices[j + 1].int().cpu(),
                             'top_lp': top.values[j + 1].half().cpu()}
                else:
                    keep = L - T + j             # cache positions before token j
                    try:
                        pkv = out.past_key_values
                        pkv.crop(keep)
                        o2 = model(input_ids=torch.tensor([[four]], device=dev), past_key_values=pkv, use_cache=True,
                                   attention_mask=torch.ones((1, keep + 1), device=dev, dtype=torch.long), return_dict=True)
                        src = 'cache'
                    except Exception as e:      # fallback: a full pass over prefix + "4"
                        ids2 = torch.cat([mi['input_ids'], torch.tensor([tgt[:j] + [four]], device=dev, dtype=ids.dtype)], 1)
                        o2 = model(input_ids=ids2, attention_mask=torch.ones_like(ids2), use_cache=False, return_dict=True, **extra)
                        src = 'full:' + type(e).__name__
                    lp2 = torch.log_softmax(o2.logits[0, -1].float(), -1)
                    t2 = lp2.topk(K)
                    probe = {'j': j, 'src': src, 'top_ids': t2.indices.int().cpu(), 'top_lp': t2.values.half().cpu()}
        torch.save({'sample_id': str(rec['sample_id']), 'tgt': torch.tensor(tgt, dtype=torch.int32),
                    'offs': torch.tensor(offs, dtype=torch.int32), 'top_ids': top.indices.int().cpu(),
                    'top_lp': top.values.half().cpu(), 'act_lp': act.float().cpu(), 'ent': ent.half().cpu(),
                    'agree': agree.bool().cpu(), 'birads_probe': probe, 'L': L, 'T': T,
                    'decoded_ok': tok.decode(tgt) == gen}, od / f"{rec['sample_id']}.pt")
        agree_all.append(float(agree.mean()))
        del out
        if k % 20 == 0:
            print(f'{k}/{len(mine)} {(time.time() - t0) / k:.2f}s/it mean argmax agreement {sum(agree_all) / len(agree_all):.4f}',
                  flush=True)
    print(f'DONE {len(mine)} mean argmax agreement {sum(agree_all) / max(1, len(agree_all)):.4f}', flush=True)


def cmd_multi(a):
    """Run a JSON list of gen/tf tasks for one adapter with a single model load. Each task is a dict with the
    arguments of the gen or tf subcommand (records, transform/out or out_dir); shard/nshard/topk come from here."""
    tasks = json.load(open(a.tasks, encoding='utf-8'))
    loaded = setup(a.adapter)
    for t in tasks:
        d = {'adapter': a.adapter, 'shard': a.shard, 'nshard': a.nshard, 'topk': a.topk, 'transform': 'none'}
        d.update(t)
        ns = argparse.Namespace(**d)
        print(f"TASK {t}", flush=True)
        (cmd_gen if t['kind'] == 'gen' else cmd_tf)(ns, loaded)
    print('MULTI DONE', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen'); g.add_argument('--records', required=True); g.add_argument('--transform', default='none')
    g.add_argument('--adapter', required=True); g.add_argument('--out', required=True)
    g.add_argument('--shard', type=int, default=0); g.add_argument('--nshard', type=int, default=1)
    t = sub.add_parser('tf'); t.add_argument('--records', required=True); t.add_argument('--adapter', required=True)
    t.add_argument('--out_dir', required=True); t.add_argument('--topk', type=int, default=64)
    t.add_argument('--shard', type=int, default=0); t.add_argument('--nshard', type=int, default=1)
    m = sub.add_parser('multi'); m.add_argument('--tasks', required=True); m.add_argument('--adapter', required=True)
    m.add_argument('--topk', type=int, default=64)
    m.add_argument('--shard', type=int, default=0); m.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    {'gen': cmd_gen, 'tf': cmd_tf, 'multi': cmd_multi}[a.cmd](a)


if __name__ == '__main__':
    main()
