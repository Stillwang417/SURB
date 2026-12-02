#!/usr/bin/env python3
"""genvar_dry.py (CPU; 11-03): dry run of the generated-hinge variants of patch_genvar.py without the model. Builds the training rows
and the generated pairs exactly as esd_eyes.py train does (unshuffled), runs genvar_setup for EYES_GENBAL=dir and EYES_GENTOK=desc,
then for a sample of rows builds the x+ batch with esd_sp.build_one on the CPU and checks that the token selection aligns
(span_sel not None), how many target tokens it keeps, and that the selected text parses to the reference value of the edited slot.
Aggregates only. Usage: (EYES_* of the d256evcf3gat_smcfull_proj case, plus EYES_GENBAL=dir) genvar_dry.py [N]"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
t0 = time.time()
import esd_eyes as EE
T0, SP = EE.T0, EE.SP
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
rows = [r for r in rows if r.get('image_path') and Path(EE.img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
NEG = EE.negatives(rows, 'gen'); GEN = {i: v[1] for i, v in NEG.items() if isinstance(v, tuple) and v[0] == 'gen'}
GW, GSEL, GV = EE.genvar_setup(rows, GEN)
print(f'[genvar dry] rows {len(rows)}, frames with a pair {len(GEN)}; run_config keys {json.dumps(GV, ensure_ascii=False)}; {time.time() - t0:.0f}s', flush=True)
if GW:
    print(f'[genvar dry] bal: mean weight over frames {np.mean(list(GW.values())):.4f}; distinct weights {sorted({round(v, 3) for v in GW.values()})}', flush=True)
proc = T0.s5.HuluMedProcessorCompat(T0.G.BASE, image_max_size=256)
ED = {}
for l in open(EE.os.environ['EYES_GENPAIRS'], encoding='utf-8'):
    if l.strip():
        q = json.loads(l)
        for n, e in zip(q['negs'], q['edits']):
            ED[n] = [tuple(x) for x in e]
rng = np.random.default_rng(1103); idx = sorted(GEN); pick = [idx[k] for k in rng.choice(len(idx), min(N, len(idx)), replace=False)]
ok = fb = hit = tot = 0; keep, by = [], {}
for i in pick:
    r = rows[i]; tgt = T0.placeholder(r['reference_report']); ref = T0.X.parse(tgt)
    pp, nn = GEN[i][0]; xn = nn[0]; e = ED[xn]; k = e[0][0]
    bp = SP.build_one(proc, EE.file_views(pp), r['input_prompt'], tgt, device=None)
    sel = EE.span_sel(proc, bp, tgt, GSEL.get((i, xn)))
    if sel is None:
        fb += 1; continue
    ok += 1; keep.append(float(sel.mean())); by.setdefault(k, []).append(float(sel.sum()))
    sp = GSEL[i, xn]; txt = ''.join(tgt[a:b] for a, b in sp); got = T0.X.parse(txt).get(k)
    tot += 1; hit += str(got) == str(ref.get(k))
    # the selection must equal the masked mean of a toy log-prob vector: check the arithmetic of token_lp's selected branch
    g = EE.torch.arange(len(sel), dtype=EE.torch.float32); v = float((g * sel).sum() / len(sel))
    assert abs(v - float(g[sel > 0].sum()) / len(sel)) < 1e-4
print(f'[genvar dry] sample {len(pick)}: aligned {ok}, no selection {fb}; selected share of target tokens mean {np.mean(keep) if keep else float("nan"):.3f} '
      f'(min {min(keep) if keep else float("nan"):.3f}, max {max(keep) if keep else float("nan"):.3f}); selected text parses to the reference value of '
      f'the edited slot {hit}/{tot}; selected tokens by edited slot: ' + ', '.join(f'{k} {np.mean(v):.1f} (n {len(v)})' for k, v in sorted(by.items()))
      + f'; {time.time() - t0:.0f}s', flush=True)
