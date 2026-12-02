#!/bin/bash
# su_post.sh (11-07, CPU only; started by su_smoke_job.sh on PASS, or by hand as in jobs.txt section 6): the analysis of the
# shortcut-uncertainty experiment, into reveal_status/eyes_su_1107.txt. Only one watcher runs at a time (flock on
# logs/su_post_1107.lock; a second one exits at once).
#   1. waits for the six runs (d256evcf3su and d256evcf3sushuf at s42/s1337/s2024: eyes_job.sh flag "done eyes ..."); a FAILED flag is
#      reported once and the wait goes on (a requeued run can still finish);
#   2. queues the validation U_B of those six adapters (suval_job.sh, prio 3) once setup/gpus.txt reads "0 4" (otherwise it reports
#      once and checks again at every poll); if the queueing itself fails it stops;
#   3. waits for the twelve validation U_B files (those six and d256evcf3 s7/s99/s314/s42/s1337/s2024 from the smoke), each with a
#      "done suval" flag and 447 lines;
#   4. scores: per run the cfgdiff against d256evcf3 of the same seed (expected: differs nothing; keys new since SM's 10-19
#      run_config: cf_bal, cf_form, cf_k, cf_tau, gen_add, noise_sched, noise_t, size_perm, su, su_summary, swap_aug);
#      eyes_stage4_boot.py of d256evcf3su against d256evcf3,d256evcf3sushuf (items 1-3 of the 11-06 draft: kappa with the own and
#      with a swapped record, 4a+ sensitivity, with every record cell) and of d256evcf3sushuf against d256evcf3; in a separate call,
#      so that the case sets of the first stay as they are, of d256evcf3su against d256evcf3w2 (the strength reference: SM with the
#      hinge weight doubled; skipped with a note if one of its decodes is missing); rb_ablate.py with RB_EXTRA_VARIANTS (the
#      ablation-table row of each arm against SM: kappa own / no record / swap / blank, sensitivity and specificity, flips, excess
#      TPR); the text metrics (BLEU-1 to 4, ROUGE-L, CIDEr, and BI-RADS F1 where the scorer stores it; n/a otherwise) and levels of
#      zs_score.py for the two new arms only, scored privately: zs_score is imported as a module
#      in its own process with OUT pointing to logs/su_1107/zs/, so the shared reveal_status/zs_score_val.json is neither written
#      nor rescored (its stored 'generator' entry is only read and printed beside the new rows), under the scorers' lock
#      logs/zs_score.lock; su_boot.py (item 4, specificity, flips on the top quarter of U_B, SU - SHUF with the case-link rule,
#      SU - W2, validation and training U_B).
# Polls every 10 min; gives up after 96 h.
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; TR=$V/reveal_esd_train; PY=$V/envs/reveal/bin/python
ST=${SURB_ROOT:?}/reveal_status; OUT=$ST/eyes_su_1107.txt; SUO=$V/reveal_esd/out/su; ZD=$L/su_1107/zs
exec 9> $L/su_post_1107.lock
flock -n 9 || { echo "[su post] another watcher holds logs/su_post_1107.lock; this one exits $(date -u +%H:%MZ)" >> $OUT; exit 0; }
MS="d256evcf3su d256evcf3sushuf"; NS="s42 s1337 s2024"; VAL="d256evcf3:s7 d256evcf3:s99 d256evcf3:s314 d256evcf3:s42 d256evcf3:s1337 d256evcf3:s2024"
for m in $MS; do for s in $NS; do VAL="$VAL $m:$s"; done; done
py(){ env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
alldone(){ for m in $MS; do for s in $NS; do grep -q "^done eyes $m $s " $L/job_eyes_${m}_$s.flag 2>/dev/null || return 1; done; done; }
valdone(){ for x in $VAL; do m=${x%%:*}; s=${x##*:}; grep -q "^done suval $m $s " $L/job_suval_${m}_$s.flag 2>/dev/null || return 1
             [ "$(grep -c . $SUO/su_val_${m}_$s.jsonl 2>/dev/null)" -ge 447 ] || return 1; done; }
grab(){ if grep -qE "$2" $1; then grep -E "$2" $1 >> $OUT; else echo "[su post] $3 FAILED: $(grep -E 'Error' $1 | tail -n 1 | cut -c1-250)" >> $OUT; fi; }
cd $V/mm_uncbirads
echo "[su post] watcher start $(date -u +%FT%H:%MZ)" >> $OUT
fl=" "; queued=""; gpw=""
for i in $(seq 1 576); do
  for x in $VAL; do
    m=${x%%:*}; s=${x##*:}
    for f in $L/job_eyes_${m}_$s.flag $L/job_suval_${m}_$s.flag; do
      [ "$m" = d256evcf3 ] && [ "$f" = $L/job_eyes_${m}_$s.flag ] && continue
      if [ -f $f ] && grep -q "^FAILED" $f; then
        case "$fl" in *" $f "*) ;; *) fl="$fl$f "; echo "[su post] $(basename $f): $(head -c 200 $f) $(date -u +%H:%MZ)" >> $OUT;; esac
      fi
    done
  done
  if [ -z "$queued" ] && alldone; then
    gp=$(tr -cs '0-9' '\n' 2>/dev/null < $V/setup/gpus.txt | grep . | sort -n | xargs)
    if [ "$gp" != "0 4" ]; then
      [ -n "$gpw" ] || echo "[su post] HOLD: the six runs are done, but setup/gpus.txt reads '$gp', not '0 4'; nothing queued, checked again every 10 min $(date -u +%H:%MZ)" >> $OUT
      gpw=1
    else
      echo "[su post] six runs done $(date -u +%FT%H:%MZ)" >> $OUT
      $PY -I - >> $OUT 2>&1 <<'PY' || { echo "[su post] queueing failed; watcher stops $(date -u +%H:%MZ)" >> $OUT; exit 1; }
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add = [['3', f'suval_{m}_{s}_1107', '20000', f'bash setup/suval_job.sh {m} s{s} {{G}}'] for m in ('d256evcf3su', 'd256evcf3sushuf')
       for s in ('42', '1337', '2024')]
new = [a for a in add if a[1] not in have]; rows += new
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[su post] queued: ' + ' '.join(f'{a[1]}(prio {a[0]})' for a in new))
PY
      queued=1
    fi
  fi
  if [ -n "$queued" ] && valdone; then
    echo "[su post] scoring $(date -u +%FT%H:%MZ)" >> $OUT
    for s in $NS; do for m in $MS; do
      echo "[su post $m $s] $(py $C/eyes_stage4_boot.py ${m}_$s d256evcf3_$s --cfgdiff 2>&1 | tail -n 1 | cut -c1-4000)" >> $OUT
    done; done
    py $C/eyes_stage4_boot.py d256evcf3su d256evcf3,d256evcf3sushuf --seeds s42,s1337,s2024 --reps 2000 > $L/su_s4boot_su.log 2>&1
    grab $L/su_s4boot_su.log '^\[s4boot' 'eyes_stage4_boot d256evcf3su'
    py $C/eyes_stage4_boot.py d256evcf3sushuf d256evcf3 --seeds s42,s1337,s2024 --reps 2000 > $L/su_s4boot_shuf.log 2>&1
    grab $L/su_s4boot_shuf.log '^\[s4boot' 'eyes_stage4_boot d256evcf3sushuf'
    w2m=""; for s in $NS; do for c in none swap nometa; do [ -s $TR/d256evcf3w2_$s/eval/gen_$c.jsonl ] || w2m="$w2m $s:$c"; done; done
    if [ -z "$w2m" ]; then
      py $C/eyes_stage4_boot.py d256evcf3su d256evcf3w2 --seeds s42,s1337,s2024 --reps 2000 > $L/su_s4boot_w2.log 2>&1
      grab $L/su_s4boot_w2.log '^\[s4boot' 'eyes_stage4_boot d256evcf3su vs d256evcf3w2'
    else
      echo "[su post] strength reference d256evcf3su vs d256evcf3w2 (eyes_stage4_boot) skipped: decodes of d256evcf3w2 missing:$w2m" >> $OUT
    fi
    export RB_EXTRA_VARIANTS="d256evcf3su d256evcf3sushuf"
    py $C/rb_ablate.py > $L/su_rb_ablate.log 2>&1
    unset RB_EXTRA_VARIANTS
    grab $L/su_rb_ablate.log '^\[abl( d256evcf3| d256evcf3su| d256evcf3sushuf)?\]' 'rb_ablate'
    mkdir -p $ZD; FL=$(command -v flock > /dev/null && echo "flock -w 7200 $L/zs_score.lock"); FLN="under logs/zs_score.lock"
    grep -qE 'zs_score[.]lock|fcntl|flock' $C/zs_score.py && { FL=""; FLN="without an outer lock (zs_score.py locks by itself)"; }
    [ -n "$FL" ] || [ "$FLN" != "under logs/zs_score.lock" ] || FLN="without a lock (no flock)"
    echo "[su post] zs_score.py imported for ft:d256evcf3su ft:d256evcf3sushuf into logs/su_1107/zs/, $FLN" >> $OUT
    (cd $C && $FL env -u HF_TOKEN CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY - "$ZD" "$ST/zs_score_val.json" > $L/su_zs_score.log 2>&1 <<'PY'
import hashlib, json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True     # importing zs_score must not write reveal_esd/code/__pycache__
C = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code')); ZD, SHARED = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = ('ft:d256evcf3su', 'ft:d256evcf3sushuf'); SEEDS = ('s42', 's1337', 's2024')
say = lambda m: print('[su zs] ' + m, flush=True)


def h16(p):
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    except OSError:
        return 'absent'


def row(m, r, note):
    f = lambda k, d=3: f'{r[k]:.{d}f}' if isinstance(r.get(k), (int, float)) else 'n/a'
    ex = r.get('excess') if isinstance(r.get('excess'), list) and len(r.get('excess')) == 3 else None
    return (f"{m} ({len(r.get('seeds') or [])} repeats; {note}) | parse {f('parse_none')} | kappa own {f('kappa_none')} none {f('kappa_nometa')} "
            f"swap {f('kappa_swap')} blank {f('kappa_metaonly')} | sens {f('sens', 1)} spec {f('spec', 1)} desc {f('desc')} | flips swap "
            f"{f('flips_swap', 1)} none {f('flips_nometa', 1)} | excess TPR " + (f'{ex[0]:+.1f} [{ex[1]:+.1f}, {ex[2]:+.1f}]' if ex else 'n/a')
            + f" | BLEU-1 {f('bleu1')} BLEU-2 {f('bleu2')} BLEU-3 {f('bleu3')} BLEU-4 {f('bleu4')} ROUGE-L {f('rougeL')} CIDEr {f('cider')} "
            f"BI-RADS F1 {f('bi_f1')}")


src = (C / 'zs_score.py').read_text(encoding='utf-8')     # the scorer must write only through OUT, in one place
need = (("    out = OUT / f'zs_score_{split}.json'", 'its output line'), ('json.dump(', 'one json.dump'), ('reveal_status', 'one reveal_status path'))
bad = [f'{w} ({src.count(x)} found)' for x, w in need if src.count(x) != 1]
if bad:
    say('not scored: zs_score.py does not hold exactly ' + ', '.join(bad) + ', so a private output cannot be guaranteed'); sys.exit(3)
sys.path[:] = [p for p in sys.path if p not in ('', '.')]; sys.path.insert(0, str(C))
import zs_score as Z
co = Z.main.__code__; miss = [x for x in ('gen_file', 'seeds_of', 'OUT') if x not in co.co_names or x in co.co_varnames]
if miss:
    say('not scored: zs_score.main() does not look up ' + ', '.join(miss) + ' as module globals at call time'); sys.exit(3)
wrong = [m for m in MODELS if tuple(Z.seeds_of(m)) != SEEDS or Z.gen_file(m, 'val', 's42', 'none') != Z.TR / f'{m[3:]}_s42' / 'eval' / 'gen_none.jsonl']
if wrong:
    say('not scored: the ft: kind of zs_score.py does not read reveal_esd_train/<arm>_<repeat>/eval for ' + ', '.join(wrong)); sys.exit(3)
ZD.mkdir(parents=True, exist_ok=True); Z.OUT = ZD; h0 = h16(SHARED)
sys.argv = [str(C / 'zs_score.py'), 'val', *MODELS]     # what the scorer sees when it runs as a script
Z.main()
h1 = h16(SHARED); mine = json.load(open(ZD / 'zs_score_val.json', encoding='utf-8')); shared = None
for t in range(3):     # read only; another scorer may be rewriting it
    try:
        shared = json.load(open(SHARED, encoding='utf-8')); break
    except Exception as e:
        err = e; time.sleep(5)
g = (shared or {}).get('generator')
say(row('generator = SM d256evcf3', g, 'stored entry of reveal_status/zs_score_val.json, read only') if isinstance(g, dict) else
    'generator: no stored entry readable in reveal_status/zs_score_val.json' + ('' if shared is not None else f' ({type(err).__name__})'))
for m in MODELS:
    say(row(m, mine[m], 'scored now from its decodes' + ('' if list(mine[m].get('seeds') or []) == list(SEEDS) else ', NOT all three repeats'))
        if isinstance(mine.get(m), dict) else f'{m}: not scored (no decodes; see logs/su_zs_score.log)')
say(f"wrote only {ZD / 'zs_score_val.json'}; reveal_status/zs_score_val.json sha256 {h0} before, {h1} after: "
    + ('unchanged' if h0 == h1 else 'CHANGED by another writer during the call'))
PY
    )
    grab $L/su_zs_score.log '^\[su zs\]' 'zs_score (private, logs/su_1107/zs)'
    py $C/su_boot.py --reps 2000 > $L/su_boot.log 2>&1
    grab $L/su_boot.log '^\[su_boot' 'su_boot'
    echo "[su post] finished $(date -u +%FT%H:%MZ)" >> $OUT
    exit 0
  fi
  sleep 600
done
echo "[su post] gave up after 96 h $(date -u +%FT%H:%MZ)" >> $OUT
