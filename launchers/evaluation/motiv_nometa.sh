#!/bin/bash
# Validation only. The deployed report adapter of each seed decodes the validation records with the metadata segment replaced by
# NOMETA (esd_gpu.py): the epsilon = 0 baseline "deployed model, metadata withheld". GPU $1, 2 workers; analysis into the status unit.
set -u
G=${1:?gpu}; V=${SURB_ROOT:?}; D=$V/reveal_esd/out/motiv; PY=$V/envs/reveal/bin/python; CODE=$V/reveal_esd/code/esd_gpu.py
S=${SURB_ROOT:?}/reveal_status; L=$V/reveal_esd/logs; F=$L/job_motivnm.flag; cd $V/mm_uncbirads
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
echo "make records $(date -u +%H:%MZ)" > $F
$PY - > $L/motivnm_make.log 2>&1 <<'PY' || { echo "FAILED make $(tail -1 $L/motivnm_make.log | cut -c1-100)" > $F; exit 1; }
import json, re
src = open((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code/esd_gpu.py'), encoding='utf-8').read(); ns = {'re': re}
import ast
for line in src.splitlines():
    if line.startswith('META_RE'):
        exec(line, ns)
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'NOMETA' for t in n.targets))
NOMETA = eval(compile(ast.Expression(node.value), 'NOMETA', 'eval'), {}); assert isinstance(NOMETA, str), type(NOMETA)
print('NOMETA:', NOMETA)
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv'); n = 0
with open(f'{D}/val_nometa.jsonl', 'w', encoding='utf-8') as fh:
    for l in open(f'{D}/val_none.jsonl', encoding='utf-8'):
        if not l.strip():
            continue
        r = json.loads(l); m = ns['META_RE'].search(r['prompt']); assert m
        r['prompt'] = r['prompt'][:m.start()] + NOMETA + r['prompt'][m.end():]; fh.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('records', n)
PY
for s in ${2:-s42 s1337 s2024}; do
  AD=$V/lexfix/interp/${s}_a0.5/lora_adapter; echo "decode nometa $s gpu$G since $(date -u +%H:%MZ)" > $F
  printf '[ {"kind": "gen", "records": "%s/val_nometa.jsonl", "transform": "none", "out": "%s/gen_nometa_%s.shard{shard}.jsonl"} ]\n' "$D" "$D" "$s" > $D/tasks_nometa_$s.json
  for k in 0 1; do envr $PY $CODE multi --tasks $D/tasks_nometa_$s.json --adapter $AD --shard $k --nshard 2 > $D/log_nometa_${s}_$k.log 2>&1 & done; wait
  cat $D/gen_nometa_$s.shard*.jsonl > $D/gen_nometa_$s.jsonl
done
echo "analysis $(date -u +%H:%MZ)" > $F
env -u HF_TOKEN PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= $PY - > $D/motiv_nometa.txt 2>&1 <<'PY'
import json, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
for s in ('s42', 's1337', 's2024'):
    orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl'))
    G = {c: jl(f'{D}/gen_{c}_{s}.jsonl') for c in ('none', 'swap', 'nometa')}
    ids = sorted(i for i in orig if all(i in G[c] for c in G))
    ref = {i: X.parse(orig[i]['reference_report']) for i in ids}
    P = {c: {i: (X.parse(G[c][i]['generated_report']), ref[i]) for i in ids} for c in G}
    M = {c: X.metrics(P[c], ids) for c in P}
    ch = np.mean([P['nometa'][i][0].get('birads') != P['none'][i][0].get('birads') for i in ids])
    pid = {i: str(orig[i].get('patient_id')) for i in ids}; pats = sorted(set(pid.values())); by = {}
    for i in ids:
        by.setdefault(pid[i], []).append(i)
    rng = np.random.default_rng(20261014); dk = []
    for _ in range(1000):
        b = [i for j in rng.choice(len(pats), len(pats)) for i in by[pats[j]]]
        dk.append(X.metrics(P['nometa'], b)['kappa'] - X.metrics(P['none'], b)['kappa'])
    print(f"{s} n={len(ids)} own kappa {M['none']['kappa']:.4f} sens {M['none']['sens4a']:.4f} desc {M['none']['desc']:.4f} | NOMETA kappa {M['nometa']['kappa']:.4f} sens {M['nometa']['sens4a']:.4f} desc {M['nometa']['desc']:.4f} | swap kappa {M['swap']['kappa']:.4f} | BI-RADS changed {100 * ch:.1f}% | dkappa {np.mean(dk):+.4f} [{np.percentile(dk, 2.5):+.4f},{np.percentile(dk, 97.5):+.4f}]", flush=True)
PY
grep -vE "Warning|warn" $D/motiv_nometa.txt | tail -12 > $S/motiv_nometa.txt
echo "done motivnm $(date -u +%H:%MZ)" > $F
