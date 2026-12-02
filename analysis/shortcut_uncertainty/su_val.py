#!/usr/bin/env python3
"""su_val.py MODEL_DIR OUT [--limit N] (11-07; validation only; forward only; per-case values, aggregated by su_boot.py).
The shortcut uncertainty U_B (definition B) of every validation case under one trained adapter, computed by the same code as EYES_SU
training (esd_eyes.su_case): the six-category BI-RADS distribution at the reference report's category token, teacher forced, under
the own record, two other validation patients' records from the same quintile of recorded lesion area, and no record (the no-record
prompt of val_nometa.jsonl). The donors are drawn once from random.Random(20261107), before any model output is seen, and are the
same for every adapter. Run it with the EYES_* environment the adapter was trained with (suval_job.sh): like esd_eyes.py gen it
refuses an adapter trained with other glasses. Before the model loads, the no-record prompt that su_case builds (esd_eyes.su_prompts)
must equal the prompt of val_nometa.jsonl for every case, or it exits. One JSON line per case (sample_id, patient_id, group, donors,
u, js_none, js_donor, q: the four distributions, own record first and no record last); u is null when the reference has no BI-RADS
digit. Resumes."""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_eyes as EE
from esd_lc import meta_ab

VAL = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv/val_none.jsonl')
NOMETA_VAL = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv/val_nometa.jsonl')     # motiv_nometa.sh
SEED, DONORS = 20261107, 2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model_dir'); ap.add_argument('out'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); md, out = Path(a.model_dir), Path(a.out)
    assert getattr(EE.esd_ef.s5.HuluMedProcessorCompat, '_eyes', None) == EE.CFG, 'esd_ef builds its processor from another class'
    have = json.load(open(md / 'run_config.json')).get('eyes', EE.E.DEPLOYED)
    if have != EE.CFG:
        raise SystemExit(f'glasses mismatch: adapter {have} vs environment {EE.CFG}')
    recs = [json.loads(l) for l in open(VAL, encoding='utf-8') if l.strip()]
    nom = {str(q['sample_id']): q['prompt'] for q in (json.loads(l) for l in open(NOMETA_VAL, encoding='utf-8') if l.strip())}
    bad = [str(r['sample_id']) for r in recs if EE.su_prompts(r['prompt'], [])[-1] != nom.get(str(r['sample_id']))]
    if bad:
        raise SystemExit(f'the no-record prompt of su_case differs from val_nometa.jsonl for {len(bad)} of {len(recs)} cases, e.g. {bad[:3]}')
    print(f'[su_val] no-record prompts identical to val_nometa.jsonl for all {len(recs)} cases', flush=True)
    la, meta = [], []
    for r in recs:
        ab = meta_ab(EE.esd_ef.split_prompt(r['prompt'])[1]); la.append(float(np.log(ab[0] * ab[1])) if ab else None)
        m = EE.esd_ef.META_SEG.search(r['prompt']); meta.append(m.group(1) if m else None)
    pools, grp = EE.su_pools(la, [str(r.get('patient_id') or r['sample_id']) for r in recs], meta)
    rng = random.Random(SEED); dons = [rng.sample(pools[k], min(DONORS, len(pools[k]))) for k in range(len(recs))]   # all draws first
    done = set()
    if out.exists():
        for l in open(out, encoding='utf-8'):
            try:
                done.add(str(json.loads(l)['sample_id']))
            except Exception:
                pass
    cfg, proc, model = EE.setup_eval(str(md)); model.eval(); ids = EE.su_ids(proc.tokenizer)
    if not all(ids['sub']):
        raise SystemExit(f"no sub-letter token for one of a/b/c ({[len(g) for g in ids['sub']]})")
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time(); k = 0
    with open(out, 'a', encoding='utf-8') as f:
        for n, r in enumerate(recs):
            if str(r['sample_id']) in done:
                continue
            if a.limit and k >= a.limit:
                break
            res = EE.su_case(model, proc, r, cfg, 'cuda', [recs[j]['prompt'] for j in dons[n]], ids, key='prompt')
            q = {'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'group': grp[n],
                 'donors': [str(recs[j]['sample_id']) for j in dons[n]], 'u': None}
            if res is not None:
                u, jn, jd, qs = res
                q.update({'u': round(u, 6), 'js_none': round(jn, 6), 'js_donor': None if jd is None else round(jd, 6),
                          'q': [[round(float(x), 5) for x in v] for v in qs]})
            f.write(json.dumps(q, ensure_ascii=False) + '\n'); f.flush(); k += 1
            if k % 50 == 0:
                print(f'{k} cases, {(time.time() - t0) / k:.2f}s/case', flush=True)
    rows = [json.loads(l) for l in open(out, encoding='utf-8') if l.strip()]
    u = np.array([q['u'] for q in rows if q.get('u') is not None], np.float64)
    jn = [q['js_none'] for q in rows if q.get('u') is not None]; jd = [q['js_donor'] for q in rows if q.get('js_donor') is not None]
    print(json.dumps({'su_val': md.name, 'cases': len(rows), 'with_u': int(len(u)), 'new': k,
                      'u_mean': round(float(u.mean()), 6) if len(u) else None,
                      'u_q50': round(float(np.quantile(u, 0.5)), 6) if len(u) else None,
                      'u_q90': round(float(np.quantile(u, 0.9)), 6) if len(u) else None,
                      'js_none_mean': round(float(np.mean(jn)), 6) if jn else None,
                      'js_donor_mean': round(float(np.mean(jd)), 6) if jd else None,
                      's_per_case': round((time.time() - t0) / max(k, 1), 2)}), flush=True)


if __name__ == '__main__':
    main()
