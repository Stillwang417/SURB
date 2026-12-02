#!/bin/bash
# One-time held-out scoring. Stops unless every held-out decode is complete. Then builds the primary layout
# (ho_primary.py) and runs the frozen *_ho.py scorers from mm_uncbirads on three sets: primary test (369 reports, 196 patients),
# all 444 test reports, and the BrEaST sealed half. Outputs reveal_status/heldout_<set>_<scorer>.txt and heldout_<set>_fig_data2.json.
set -u
V=${SURB_ROOT:?}; H=$V/reveal_esd/heldout; C=$V/reveal_esd/code; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/heldout_score.txt; MAN=$V/reveal_etsp/verbal3_manifests/dropout
cd $V/mm_uncbirads
echo "[ho_score] started $(date -u +%FT%TZ) in $(pwd)" > $OUT
$PY - >> $OUT 2>&1 <<'PY' || { echo "[ho_score] decodes incomplete; nothing scored" >> $OUT; exit 1; }
from pathlib import Path
H = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/heldout')); TR = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd_train'))
n = lambda p: sum(1 for l in open(p, encoding='utf-8') if l.strip()) if p.exists() else 0
want = []
T = ('none', 'nometa', 'swap', 'metaonly', 'imgswap', 'f_size', 'sc050', 'sc200', 'agep20', 'agem20'); B = ('none', 'nometa', 'swap', 'sc050', 'sc200')
for s in ('s42', 's1337', 's2024'):
    want += [(H / 'test' / f'gen_{c}_{s}.jsonl', 444) for c in T] + [(TR / f'd256evcf3_{s}' / 'eval_test' / f'gen_{c}.jsonl', 444) for c in T]
    want += [(TR / f'd256ev3sa_{s}' / 'eval_test' / f'gen_{c}.jsonl', 444) for c in T[:5]]
    want += [(TR / f'lce_{s}' / 'eval_test' / f'gen_{c}.jsonl', 444) for c in ('none', 'metaonly')]
    want += [(H / 'breast' / f'gen_{c}_{s}.jsonl', 118) for c in B] + [(TR / f'd256evcf3_{s}' / 'eval_breast' / f'gen_{c}.jsonl', 118) for c in B]
    want += [(TR / f'lce_{s}' / 'eval_breast' / f'gen_{c}.jsonl', 118) for c in ('none', 'metaonly')]
miss = [(str(p).split('reveal_us/')[1], n(p), k) for p, k in want if n(p) < k]
tf = [(s, sp, sub, len(list((TR / f'lce_{s}' / f'eval_{sp}' / sub).glob('*.pt')))) for s in ('s42', 's1337', 's2024') for sp in ('test', 'breast') for sub in ('tf_none', 'tf_metaonly')]
tmiss = [t for t in tf if t[3] < (444 if t[1] == 'test' else 118)]
print(f'[ho_score] decode files checked {len(want)}, incomplete {len(miss)} {miss[:4]}; chain tf folders incomplete {tmiss}')
raise SystemExit(1 if miss or tmiss else 0)
PY
$PY $H/ho_primary.py >> $OUT 2>&1 || { echo "[ho_score] primary layout failed; nothing scored" >> $OUT; exit 1; }
sc(){ local set=$1 mot=$2 ev=$3 gs=$4 man=$5; shift 5
  env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 HO_MOTIV=$mot HO_EVAL=$ev HO_GLASSES_SPLIT=$gs HO_MANIFEST=$man \
    HO_FIGDATA=$ST/heldout_${set}_fig_data2.json nice -n 10 $PY "$@" 2>&1 | grep -vE "Warning|warn|^ |_methods|ret = |return _"; }
for set in primary all breast; do
  case $set in
    primary) A=($H/test_primary eval_test_primary test $H/test_primary/manifest.jsonl);;
    all) A=($H/test eval_test test $MAN/test.jsonl);;
    breast) A=($H/breast eval_breast breast $H/breast/manifest.jsonl);;
  esac
  echo "[ho_score] $set started $(date -u +%H:%MZ)" >> $OUT
  sc $set "${A[@]}" $H/rb_metrics_ho.py final > $ST/heldout_${set}_rbm_final.txt
  sc $set "${A[@]}" $H/rb_metrics_ho.py argmax > $ST/heldout_${set}_rbm_argmax.txt
  sc $set "${A[@]}" $H/rb_extra_ho.py > $ST/heldout_${set}_rbx.txt
  [ $set != breast ] && sc $set "${A[@]}" $H/rb_ablate_ho.py > $ST/heldout_${set}_abl.txt
  for b in 0.5 0.25 1.0; do sc $set "${A[@]}" $H/lce_score_ho.py lce s42,s1337,s2024 fuse=$b > $ST/heldout_${set}_lce_ccd$b.txt; done
  sc $set "${A[@]}" $H/fig_data2_ho.py > $ST/heldout_${set}_fig.txt
  echo "[ho_score] $set finished $(date -u +%H:%MZ); errors: $(cat $ST/heldout_${set}_*.txt | grep -c Traceback)" >> $OUT
done
echo "[ho_score] finished $(date -u +%FT%TZ)" >> $OUT
