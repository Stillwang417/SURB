#!/bin/bash
# Pre-registration check of the held-out scoring, CPU only, validation data only. Builds reveal_esd/heldout/valmock:
# the held-out layout made of symlinks to the validation conditions, the deployed decodes, the decodes of the models the held-out run
# decodes (d256evcf3, d256ev3sa, lce: eval_valmock) and the glasses' validation probabilities (valmock_probs). Runs every original scoring
# script and its *_ho.py copy on that layout and compares the outputs. Results in reveal_status/ho_score_check.txt.
set -u
V=${SURB_ROOT:?}; H=$V/reveal_esd/heldout; C=$V/reveal_esd/code; TR=$V/reveal_esd_train; MO=$V/reveal_esd/out/motiv
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/ho_score_check.txt; K=$H/chk; M=$H/valmock; PY=$V/envs/reveal/bin/python
mkdir -p $K $M
run(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@" 2>&1 | grep -vE "Warning|warn|^ |_methods|ret = |return _"; }
runm(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 HO_MOTIV=$M HO_EVAL=eval_valmock HO_GLASSES_SPLIT=valmock HO_FIGDATA=$K/mock_fig_data2.json nice -n 10 $PY "$@" 2>&1 | grep -vE "Warning|warn|^ |_methods|ret = |return _"; }
cd $V/mm_uncbirads   # the development runs started here; image paths in the manifests are relative to it
echo "[ho_score_check] started $(date -u +%FT%TZ) in $(pwd)" > $OUT
grep -nE "val[_./'\"]|MAN" $C/eyes_guard.py | grep -vE "^\s*[0-9]+:\s*#" | head -6 | cut -c1-140 | sed 's/^/[eyes_guard val refs] /' >> $OUT
for f in $MO/val_*.jsonl; do ln -sfn $f $M/$(basename $f); done
for c in none nometa swap metaonly imgswap f_size sc050 sc200 agep20 agem20; do for s in s42 s1337 s2024; do [ -f $MO/gen_${c}_$s.jsonl ] && ln -sfn $MO/gen_${c}_$s.jsonl $M/gen_${c}_$s.jsonl; done; done
for mdl in d256evcf3 d256ev3sa lce; do for s in s42 s1337 s2024; do E=$TR/${mdl}_$s/eval; D2=$TR/${mdl}_$s/eval_valmock; mkdir -p $D2; for x in $E/*; do ln -sfn $x $D2/$(basename $x); done; done; done
for k in 0 1 2 3 4; do mkdir -p $H/glasses/g_cfb$k; ln -sfn $V/reveal_esd/out/eyes/glasses_g_cfb$k/val_probs.jsonl $H/glasses/g_cfb$k/valmock_probs.jsonl; done
echo "[ho_score_check] valmock files $(ls $M | wc -l)" >> $OUT
run $C/rb_metrics.py final > $K/orig_rbm_final.txt; runm $H/rb_metrics_ho.py final > $K/mock_rbm_final.txt
run $C/rb_metrics.py argmax > $K/orig_rbm_argmax.txt; runm $H/rb_metrics_ho.py argmax > $K/mock_rbm_argmax.txt
run $C/rb_extra.py > $K/orig_rbx.txt; runm $H/rb_extra_ho.py > $K/mock_rbx.txt
run $C/rb_ablate.py > $K/orig_abl.txt; runm $H/rb_ablate_ho.py > $K/mock_abl.txt
run $C/lce_score.py lce s42,s1337,s2024 fuse=0.5 > $K/orig_lce.txt; runm $H/lce_score_ho.py lce s42,s1337,s2024 fuse=0.5 > $K/mock_lce.txt
run $C/fig_data2.py > $K/orig_fig.txt; cp $ST/fig_data2.json $K/orig_fig_data2.json; runm $H/fig_data2_ho.py > $K/mock_fig.txt
$PY - $K >> $OUT 2>&1 <<'PY'
import json, re, sys
K = sys.argv[1]
for t in ('rbm_final', 'rbm_argmax', 'rbx', 'abl', 'lce', 'fig'):
    o = [l.rstrip('\n') for l in open(f'{K}/orig_{t}.txt', encoding='utf-8')]; m = [l.rstrip('\n') for l in open(f'{K}/mock_{t}.txt', encoding='utf-8')]
    so = set(o); hit = sum(1 for l in m if l in so); tb = [l for l in m if 'Traceback' in l or 'Error' in l]
    print(f'[cmp {t}] mock lines {len(m)}, found verbatim in the original {hit}; original lines {len(o)}; errors in mock {len(tb)} {tb[:1]}')
    miss = [l for l in m if l not in so][:2]
    if miss:
        print(f'[cmp {t}] first mock lines not in the original: {[x[:160] for x in miss]}')
try:
    a, b = json.load(open(f'{K}/orig_fig_data2.json')), json.load(open(f'{K}/mock_fig_data2.json'))
    eq = tot = 0
    for mdl, conds in b['models'].items():
        for c, e in conds.items():
            tot += 1; eq += a['models'].get(mdl, {}).get(c) == e
    pe = sum(1 for k, v in b['p'].items() if a['p'].get(k) == v)
    print(f"[cmp fig_data2.json] model-condition entries identical {eq}/{tot}; p values identical {pe}/{len(b['p'])}; mock models {sorted(b['models'])}")
except Exception as ex:
    print('[cmp fig_data2.json] failed:', repr(ex)[:200])
PY
echo "[ho_score_check] finished $(date -u +%FT%TZ)" >> $OUT
