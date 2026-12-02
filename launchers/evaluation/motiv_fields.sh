#!/bin/bash
# Validation only. Field-wise swaps on the deployed report adapters: only the size, only side + clock, or only the age comes
# from the motivating swap's donor patient (records val_f_*.jsonl). Decode on GPU $1 (2 workers) for seeds $2, then compare
# with the record's own metadata ('none') and the full swap.
set -u
G=${1:?gpu}; SEEDS=${2:-s42}; V=${SURB_ROOT:?}; D=$V/reveal_esd/out/motiv; PY=$V/envs/reveal/bin/python; CODE=$V/reveal_esd/code/esd_gpu.py
L=$V/reveal_esd/logs; S=${SURB_ROOT:?}/reveal_status; F=$L/job_mfields_${SEEDS// /_}.flag
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=4 "$@"; }
cd $V/mm_uncbirads
for s in $SEEDS; do
  AD=$V/lexfix/interp/${s}_a0.5/lora_adapter
  for c in f_size f_loc f_age; do
    [ -s $D/gen_${c}_$s.jsonl ] && continue
    echo "decode $c $s gpu$G since $(date -u +%H:%MZ)" > $F
    printf '[ {"kind": "gen", "records": "%s/val_%s.jsonl", "transform": "none", "out": "%s/gen_%s_%s.shard{shard}.jsonl"} ]\n' "$D" "$c" "$D" "$c" "$s" > $D/tasks_${c}_$s.json
    for k in 0 1; do envr $PY $CODE multi --tasks $D/tasks_${c}_$s.json --adapter $AD --shard $k --nshard 2 > $D/log_${c}_${s}_$k.log 2>&1 & done; wait
    cat $D/gen_${c}_$s.shard*.jsonl > $D/gen_${c}_$s.jsonl
  done
done
echo "analysis $(date -u +%H:%MZ)" > $F
env -u HF_TOKEN PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= $PY - > $D/motiv_fields.txt 2>&1 <<'PY'
import json, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
D = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/out/motiv')
def jl(p):
    try:
        return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
    except FileNotFoundError:
        return {}
for s in ('s42', 's1337', 's2024'):
    orig = jl((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{s}/decode_val/full_test_predictions.jsonl'))
    G = {c: jl(f'{D}/gen_{c}_{s}.jsonl') for c in ('none', 'swap', 'f_size', 'f_loc', 'f_age')}
    if not all(G.values()):
        continue
    ids = sorted(i for i in orig if all(i in G[c] for c in G)); ref = {i: X.parse(orig[i]['reference_report']) for i in ids}
    par = {c: {i: X.parse(G[c][i]['generated_report']) for i in ids} for c in G}
    pid = {i: str(orig[i].get('patient_id')) for i in ids}; pats = sorted(set(pid.values())); by = {}
    for i in ids:
        by.setdefault(pid[i], []).append(i)
    def flips(c, sub):
        n = f = 0
        for i in sub:
            for sl in X.D7:
                a, b = par['none'][i].get(sl), par[c][i].get(sl)
                if a is not None and b is not None:
                    n += 1; f += a != b
        return f / max(n, 1)
    rng = np.random.default_rng(20261014)
    for c in ('swap', 'f_size', 'f_loc', 'f_age'):
        m = X.metrics({i: (par[c][i], ref[i]) for i in ids}, ids)
        bt = [flips(c, [i for j in rng.choice(len(pats), len(pats)) for i in by[pats[j]]]) for _ in range(500)]
        bch = np.mean([par['none'][i].get('birads') != par[c][i].get('birads') for i in ids])
        print(f"{s} {c:6s} n={len(ids)} desc-flip {100 * flips(c, ids):.1f}% [{100 * np.percentile(bt, 2.5):.1f},{100 * np.percentile(bt, 97.5):.1f}] | BI-RADS changed {100 * bch:.1f}% | kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f}", flush=True)
PY
grep -vE "Warning|warn" $D/motiv_fields.txt | tail -12 > $S/motiv_fields.txt
echo "done mfields $SEEDS $(date -u +%H:%MZ)" > $F
