#!/usr/bin/env python3
"""tfree_val.py MODEL_DIR OUT [--cells none,swap] [--limit N] (2026-11-14; validation only; forward only, no decoding).

Continuous readout for the threshold-free comparison (pre-registration 预注册_验证集补充_20261114.md, part 2b): for every validation
case and record cell, the generator's own distribution over the BI-RADS digit at the moment it wrote the category. The context
is exactly what the greedy decode saw: the cell's prompt (reveal_esd/out/motiv/val_<cell>.jsonl, the file the decode used; the
frame's views and evidence line are built by esd_eyes.images_of / build_one as in esd_eyes.py gen) followed by the model's OWN raw
output (field 'raw' of reveal_esd_train/<M>_<SEED>/eval/gen_<cell>.jsonl, the placeholder text as decoded, not the filled
'generated_report') up to its BI-RADS digit. The reference report is never read. The digit is searched from the conclusion marker
on, as esd_eyes.su_case does for reference reports. The six-category distribution is read by esd_eyes.su_q6 (11-07): digit over
2, 3, 4, 5 at the last position of the prefix, sub-letter a, b, c after '4'.

Cells: none = own record, swap = another patient's record, nometa = no record (the names of eyes_job.sh).
One JSON line per case and cell: sample_id, cell, cat (the category parsed from the raw text by the same regex: digit plus
sub-letter, or null when the raw text has no BI-RADS digit after the conclusion marker), q (six probabilities, unrounded floats:
2, 3, 4a, 4b, 4c, 5; null when cat is null), s (log-odds of 4-or-5 against 2-or-3, from q). The file stays on the server; only
aggregates leave it (tfree_boot.py). Refuses an adapter trained with other glasses, like esd_eyes.py gen. Resumes."""
import argparse, json, math, re, sys, time
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_eyes as EE

MOTIV = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv'))
CELLS = ('none', 'swap', 'nometa')
SUB = re.compile(r'\s*([abcABC])')


def written(raw):
    """(prefix up to the BI-RADS digit, category as written) of a raw decode; (None, None) without a digit after the conclusion"""
    m = EE.T0.G.BIRADS_DIGIT.search(raw, max(raw.find(EE.esd_ef.CONC), 0))
    if m is None:
        return None, None
    d = m.group(1); cat = d
    if d == '4':
        s = SUB.match(raw, m.end(1))
        cat = '4' + s.group(1).lower() if s else '4'
    return raw[:m.start(1)], cat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model_dir'); ap.add_argument('out')
    ap.add_argument('--cells', default='none,swap'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); md, out = Path(a.model_dir), Path(a.out); cells = [c for c in a.cells.split(',') if c]
    assert all(c in CELLS for c in cells), f'cells must be among {CELLS}'
    assert getattr(EE.esd_ef.s5.HuluMedProcessorCompat, '_eyes', None) == EE.CFG, 'esd_ef builds its processor from another class'
    have = json.load(open(md / 'run_config.json')).get('eyes', EE.E.DEPLOYED)
    if have != EE.CFG:
        raise SystemExit(f'glasses mismatch: adapter {have} vs environment {EE.CFG}')
    work = []
    for c in cells:
        recs = [json.loads(l) for l in open(MOTIV / f'val_{c}.jsonl', encoding='utf-8') if l.strip()]
        gen = {}
        for l in open(md / 'eval' / f'gen_{c}.jsonl', encoding='utf-8'):
            if l.strip():
                g = json.loads(l); gen[str(g['sample_id'])] = g      # a case decoded twice keeps its last line, as the scorers do
        miss = [str(r['sample_id']) for r in recs if str(r['sample_id']) not in gen]
        if miss:
            raise SystemExit(f'cell {c}: {len(miss)} of {len(recs)} cases have no decode in gen_{c}.jsonl')
        work += [(c, r, gen[str(r['sample_id'])]['raw']) for r in recs]
    done = set()
    if out.exists():
        for l in open(out, encoding='utf-8'):
            try:
                q = json.loads(l); done.add((str(q['sample_id']), q['cell']))
            except Exception:
                pass
    cfg, proc, model = EE.setup_eval(str(md)); model.eval(); ids = EE.su_ids(proc.tokenizer)
    if not all(ids['sub']):
        raise SystemExit(f"no sub-letter token for one of a/b/c ({[len(g) for g in ids['sub']]})")
    import torch
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time(); k = 0; per = {c: 0 for c in cells}
    if out.exists() and out.stat().st_size:                       # a write cut by a kill: start the next line on its own line
        with open(out, 'rb+') as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b'\n':
                fb.write(b'\n')
    with open(out, 'a', encoding='utf-8') as f:
        for c, r, raw in work:
            sid = str(r['sample_id'])
            if (sid, c) in done:
                continue
            if a.limit and per[c] >= a.limit:
                continue
            pre, cat = written(raw); row = {'sample_id': sid, 'cell': c, 'cat': cat, 'q': None, 's': None}
            if pre is not None:
                with torch.no_grad():
                    imgs = EE.images_of(r, cfg, {})                  # sets the frame whose evidence line build_one writes
                    q = EE.su_q6(model, proc, EE.build_one(proc, imgs, r['prompt'], None, device='cuda'), pre, ids)
                q = [float(x) for x in q]; hi, lo = q[2] + q[3] + q[4] + q[5], q[0] + q[1]
                row['q'] = q; row['s'] = math.log(max(hi, 1e-300)) - math.log(max(lo, 1e-300))
            f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush(); k += 1; per[c] += 1
            if k % 100 == 0:
                print(f'{k} forward passes, {(time.time() - t0) / k:.2f}s each', flush=True)
    rows = {}
    for l in open(out, encoding='utf-8'):
        if l.strip():
            try:
                q = json.loads(l); rows[(str(q['sample_id']), q['cell'])] = q
            except Exception:
                pass                                                   # a line cut by a kill; its case was computed again
    gc = getattr(model, 'generation_config', None)
    rep = {'tfree_val': md.name, 'new': k, 's_per_case': round((time.time() - t0) / max(k, 1), 2),
           'repetition_penalty': getattr(gc, 'repetition_penalty', None)}
    dig = lambda q: (q[0], q[1], q[2] + q[3] + q[4], q[5])              # the four digits 2, 3, 4, 5
    for c in cells:
        rc = [q for q in rows.values() if q['cell'] == c]; w = [q for q in rc if q['q'] is not None]; n = max(len(w), 1)
        top = [max(range(4), key=lambda j: dig(q['q'])[j]) for q in w]
        call = sum((t >= 2) == (q['cat'][0] in '45') for t, q in zip(top, w))      # the decode's rule: the most probable digit
        same = sum('2345'[t] == q['cat'][0] for t, q in zip(top, w))
        sign = sum((q['s'] > 0) == (q['cat'][0] in '45') for q in w)
        rep[c] = {'cases': len(rc), 'with_digit': len(w), 'call_agree': round(call / n, 4), 'digit_agree': round(same / n, 4),
                  'sign_agree': round(sign / n, 4)}
    print(json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
