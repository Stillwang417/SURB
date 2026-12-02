#!/bin/bash
# Context-shortcut replication (validation only): esd_sp.py trains a fresh LoRA with the metadata in the prompt on BASE
# (s42, lr 1e-4, one epoch), then decodes the motivating test's own / another patient's / withheld-metadata prompts.
# Usage: sp_job.sh NAME BASE_DIR GPU [GEN_WORKERS]
set -u
NAME=$1; BASE=$2; G=$3; NW=${4:-2}; SEED=s42; M=${NAME}_$SEED; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train
C=$V/reveal_esd/code; D=$V/reveal_esd/out/motiv; O=$TR/eval/$M; S=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python; F=$L/job_$M.flag
export REVEAL_BASE=$BASE
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps OMP_NUM_THREADS=6 "$@"; }
cd $V/mm_uncbirads; mkdir -p $O; rm -rf $V/tmp/spsmoke_$M
echo "smoke $M gpu$G $(date -u +%H:%MZ)" > $F
envr $PY $C/esd_sp.py train --seed $SEED --max_steps 4 --out_dir $V/tmp/spsmoke_$M > $L/spsmoke_$M.log 2>&1
head -2 $D/val_none.jsonl > $V/tmp/spsmoke_$M.jsonl
envr $PY $C/esd_sp.py gen --model_dir $V/tmp/spsmoke_$M --records $V/tmp/spsmoke_$M.jsonl --out $V/tmp/spsmoke_$M/gen.jsonl > $L/spsmoke_${M}_gen.log 2>&1
if ! { grep -q '^DONE seen 4' $L/spsmoke_$M.log && grep -q '^DONE 2' $L/spsmoke_${M}_gen.log; }; then
  echo "FAILED smoke $M $(grep -hE 'Error' $L/spsmoke_$M.log $L/spsmoke_${M}_gen.log | tail -1 | cut -c1-120)" > $F
  { grep -hE 'Error|Traceback' $L/spsmoke_$M.log $L/spsmoke_${M}_gen.log | tail -3; } > $S/spsmoke_$M.txt; exit 1
fi
$PY -c "import json; [print(json.loads(l)['raw'][:160]) for l in open('$V/tmp/spsmoke_$M/gen.jsonl', encoding='utf-8')]" > $S/spsmoke_$M.txt 2>&1
echo "train $M gpu$G since $(date -u +%H:%MZ)" > $F
envr $PY $C/esd_sp.py train --seed $SEED --out_dir $TR/$M > $L/train_sp_$M.log 2>&1 || { echo "FAILED train $M" > $F; exit 1; }
for c in none swap nometa; do
  echo "gen $c $M gpu$G since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $C/esd_sp.py gen --model_dir $TR/$M --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl > $O/gen_$c.jsonl
done
echo "analysis $M" > $F
env -u HF_TOKEN PYTHONPATH=$V/pydeps OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= $PY - $M > $O/shortcut.txt 2>&1 <<'PY'
import json, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_lib as X
M = sys.argv[1]; O = (__import__('os').environ['SURB_ROOT'] + f'/reveal_esd_train/eval/{M}')
def jl(p):
    return {str(json.loads(l)['sample_id']): json.loads(l) for l in open(p, encoding='utf-8') if l.strip()}
orig = jl((__import__('os').environ['SURB_ROOT'] + '/lexfix/r3/no6/s42/decode_val/full_test_predictions.jsonl'))
G = {c: jl(f'{O}/gen_{c}.jsonl') for c in ('none', 'swap', 'nometa')}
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
for c in ('none', 'swap', 'nometa'):
    m = X.metrics({i: (par[c][i], ref[i]) for i in ids}, ids)
    if c == 'none':
        print(f"{M} {c:6s} n={len(ids)} kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f} | distinct reports {len(set(G[c][i]['raw'] for i in ids))}", flush=True); continue
    bt = [flips(c, [i for j in rng.choice(len(pats), len(pats)) for i in by[pats[j]]]) for _ in range(500)]
    bch = np.mean([par['none'][i].get('birads') != par[c][i].get('birads') for i in ids])
    print(f"{M} {c:6s} kappa {m['kappa']:.3f} sens4a {m['sens4a']:.3f} desc {m['desc']:.3f} | desc-flip {100 * flips(c, ids):.1f}% [{100 * np.percentile(bt, 2.5):.1f},{100 * np.percentile(bt, 97.5):.1f}] | BI-RADS changed {100 * bch:.1f}%", flush=True)
PY
grep -vE "Warning|warn" $O/shortcut.txt | tail -6 > $S/sp_$M.txt
echo "done $M $(date -u +%H:%MZ)" > $F
