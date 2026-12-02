"""Validation-only analysis of the trained (metadata-free) report models: the model alone, and ESD fusion with the
image experts and the metadata expert capped at rho_max; full image and blank frame; patient-grouped 5-fold CV.
Usage: esd_dev_trained.py MODEL [MODEL ...]   (e.g. bct_s42 ce_s42)"""
import json, re, sys, glob
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X, esd_fuse as F
from transformers import AutoTokenizer

EV = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train/eval'))
L = (__import__('os').environ['SURB_ROOT'] + '/lexfix')
CFG = {'cw': 0, 'rho_max': 0.7, 'ctx': X.D7, 'modes': {**{s: 'prior' for s in X.D7}, 'birads': 'upgrade'}}
META = re.compile('位置：([^；。]*)；几点方向：([^；。]*)；大小：([^；。]*)')


def load_jsonl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}


def fill(text, prompt):
    """put the input metadata back into a placeholder report (location, clock position, size)"""
    m = META.search(prompt or '')
    loc, clk, size = (m.group(1), m.group(2), m.group(3)) if m else ('', '', '')
    na = '未提供'
    t = text.replace('X乳', loc if loc and loc != na else 'X乳')
    t = t.replace('X点', (clk if clk.endswith('点') else clk + '点') if clk and clk != na else '')
    return t.replace('X×X', size if size and size != na else 'X×X')


def rows_for(model, tok, seed):
    O = EV / model
    gen = load_jsonl(O / 'gen_val_nometa.jsonl'); orig = load_jsonl(f'{L}/r3/no6/{seed}/decode_val/full_test_predictions.jsonl')
    tf = {Path(p).stem: torch.load(p, weights_only=False) for p in glob.glob(str(O / 'tf_val_nometa' / '*.pt'))}
    bgen = [json.loads(l) for l in open(O / 'gen_blank.jsonl', encoding='utf-8')][0]
    btf = torch.load(glob.glob(str(O / 'tf_blank' / '*.pt'))[0], weights_only=False)
    tm = X.build_token_maps(tok, [(tf[s], gen[s]['generated_report']) for s in tf if s in gen] + [(btf, bgen['generated_report'])])
    ex, _ = X.load_experts('val'); exb, _ = X.load_experts('blank'); bimg = next(iter(exb.values()))
    qb, _ = X.llm_opinion(btf, bgen['generated_report'], tm)
    rows, rows_b = [], []
    for sid, g in gen.items():
        if sid not in tf or sid not in orig or sid not in ex:
            continue
        q, _ = X.llm_opinion(tf[sid], g['generated_report'], tm)
        ref = X.parse(orig[sid]['reference_report']); pid = str(orig[sid].get('patient_id'))
        rows.append({'sid': sid, 'pid': pid, 'q': q, 'al': ex[sid], 'ref': ref, 'text': fill(g['generated_report'], orig[sid]['prompt']),
                     'vacuous_roi': False})
        alb = {s: {**{m: v for m, v in bimg.get(s, {}).items() if m != 'meta'}, 'meta': ex[sid][s]['meta']} for s in ex[sid]}
        rows_b.append({'sid': sid, 'pid': pid, 'q': qb, 'al': alb, 'ref': ref, 'text': fill(bgen['generated_report'], orig[sid]['prompt']),
                       'vacuous_roi': True})
    return rows, rows_b


def line(n, m):
    return f'{n:26s} desc {m["desc"]:.4f} kappa {m["kappa"]:.4f} sens {m["sens4a"]:.4f} | ' + ' '.join(f'{k[:4]} {v:.3f}' for k, v in m['per_slot'].items())


def main():
    tok = AutoTokenizer.from_pretrained(X.BASE, trust_remote_code=True, local_files_only=True)
    for model in sys.argv[1:]:
        seed = model.split('_')[1]
        rows, rows_b = rows_for(model, tok, seed)
        alone, _ = F.evaluate_texts(rows); alone_b, _ = F.evaluate_texts(rows_b)
        f = F.group_folds(rows, 5); lf = [None] * len(rows); lb = [None] * len(rows)
        for fo in range(5):
            tr = [r for r, g in zip(rows, f) if g != fo]; te = [i for i, g in enumerate(f) if g == fo]
            mdl, off = F.fit_and_offsets(tr, F.EXPERTS, cw_power=CFG['cw'], modes=CFG['modes'], contextual=CFG['ctx'], rho_max=CFG['rho_max'])
            a, _ = F.decide(mdl, [rows[i] for i in te], off, CFG['modes']); b, _ = F.decide(mdl, [rows_b[i] for i in te], off, CFG['modes'])
            for j, i in enumerate(te):
                lf[i], lb[i] = a[j], b[j]
        mf, _ = F.evaluate_labels(rows, lf); mb, _ = F.evaluate_labels(rows_b, lb)
        print(f'== {model}: rows {len(rows)}', flush=True)
        print(line('model alone', alone)); print(line('model alone, blank', alone_b))
        print(line('ESD (rho 0.7)', mf)); print(line('ESD, blank', mb))
        print(f'blank cost (desc points): model alone {100 * (alone["desc"] - alone_b["desc"]):.1f} | ESD {100 * (mf["desc"] - mb["desc"]):.1f}', flush=True)
        json.dump({'alone': alone, 'alone_blank': alone_b, 'esd': mf, 'esd_blank': mb}, open(EV / model / 'dev_metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
