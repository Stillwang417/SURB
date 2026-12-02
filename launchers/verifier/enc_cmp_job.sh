#!/bin/bash
# enc_cmp_job.sh TAG SPEC GPU: the frozen glasses configuration (flags of glasses_g_cfb0 without the fold, read from its metrics.json)
# with another vision encoder (eyes_train.py --encoder SPEC): a smoke run, then seeds 42/1337/2024 in turn on GPU, each followed by
# the external test on the BrEaST development half, then the paired comparison against the Hulu-Med glasses (enc_cmp.sh).
# Validation and public external data only; aggregates to reveal_status/eyes_enc.txt.
set -u
TAG=$1; SPEC=$2; G=$3
V=${SURB_ROOT:?}; S=$V/setup; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; E=$V/reveal_esd/out/eyes; ST=${SURB_ROOT:?}/reveal_status
PY=$V/envs/reveal/bin/python; F=$L/job_enc_$TAG.flag
FLAGS=$($PY - "$E/glasses_g_cfb0/metrics.json" "$C/eyes_train.py" <<'EOF'
import json, re, sys
a = json.load(open(sys.argv[1]))['args']; ok = set(re.findall(r"add_argument\('--([a-z_]+)'", open(sys.argv[2]).read()))
skip = {'tag', 'out', 'seed', 'fold', 'nfold', 'max_batches', 'pred_limit', 'eval_only', 'encoder'}; out = []
for k, v in a.items():
    if k in skip or k not in ok or v is None or v == '':     # empty strings are the defaults and vanish when the flags are expanded
        continue
    out += [f'--{k}', ','.join(['frame'] + list(v)) if k == 'views' else str(int(v) if isinstance(v, bool) else v)]
print(' '.join(out))
EOF
)
echo "[enc $TAG] $(date -u +%FT%TZ) start gpu$G | $SPEC | $FLAGS" >> $ST/eyes_enc.txt
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 "$@"; }
cd $V/mm_uncbirads
echo "enc $TAG smoke gpu$G since $(date -u +%H:%MZ)" > $F
if ! envr $PY $C/eyes_train.py --tag enc_${TAG}_smoke --out $E/glasses_enc_${TAG}_smoke $FLAGS --encoder $SPEC --epochs 1 --max_batches 2 --pred_limit 16 > $L/glasses_enc_${TAG}_smoke.log 2>&1; then
  echo "FAILED enc $TAG smoke" > $F
  echo "[enc $TAG] SMOKE FAILED: $(grep -E 'Error|error' $L/glasses_enc_${TAG}_smoke.log | tail -2 | cut -c1-300 | tr '\n' ' ')" >> $ST/eyes_enc.txt; exit 1
fi
echo "[enc $TAG] smoke ok: $(grep -E '^\[enc\]' $L/glasses_enc_${TAG}_smoke.log | tail -1 | cut -c1-160) | $(grep -E '^\[glasses' $L/glasses_enc_${TAG}_smoke.log | tail -1 | cut -c1-120)" >> $ST/eyes_enc.txt
for s in 42 1337 2024; do
  T=enc_${TAG}; [ $s != 42 ] && T=enc_${TAG}_s$s
  echo "enc $TAG seed $s gpu$G since $(date -u +%H:%MZ)" > $F
  if ! bash $S/eyes_glasses_job.sh $T $G $FLAGS --encoder $SPEC --seed $s; then echo "[enc $TAG] seed $s FAILED" >> $ST/eyes_enc.txt; continue; fi
  grep -E "^\[glasses $T\]" $ST/eyes_glasses.txt | tail -1 >> $ST/eyes_enc.txt
  if envr $PY $C/eyes_extern.py --part dev $E/glasses_$T > $L/extern_$T.log 2>&1; then grep -E "^\[extern glasses" $L/extern_$T.log >> $ST/eyes_enc.txt
  else echo "[extern glasses_$T] FAILED: $(grep -E 'Error' $L/extern_$T.log | tail -1 | cut -c1-200)" >> $ST/eyes_enc.txt; fi
done
echo "done enc $TAG $(date -u +%H:%MZ)" > $F
bash $S/enc_cmp.sh
