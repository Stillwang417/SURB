#!/bin/bash
# add1114_cpu.sh (2026-11-14): two validation-only additions, the CPU part. Scoring only: nothing is trained or decoded, no GPU
# is named (CUDA_VISIBLE_DEVICES empty, nice 10). Touches only its own build folder reveal_esd/code/add_1114/b_<id>/,
# reveal_esd/logs/add_1114/ and new add1114_<stamp>_* files in the status mirror (aggregate lines only: no case or patient id).
# It lives outside setup/ and is never started with "M SEED G" arguments, so setup/sched2.sh never counts it as a GPU job.
#   bash add1114_cpu.sh             checks, then starts "add1114_cpu.sh run STAMP" detached (setsid nohup) and returns at once
#   bash add1114_cpu.sh run STAMP   the worker:
#     rows  rb_ablate.py (the scorer of the ablation table) with the four corrupted-negative configs added as rows
#           (RB_EXTRA_VARIANTS when the installed rb_ablate.py reads it; otherwise a driver that extends VARIANTS in memory:
#           the file on disk is never edited). Its "[abl" lines go to add1114_<stamp>_rows.txt.
#     ss    eyes_sensspec.py (ordinal 4a+ AUC, sensitivity, specificity with paired patient bootstrap), unchanged, for the final
#           generator against the random-negative and the two swapped-record-augmentation generators. Its lines for the cells
#           none (own record), nometa (no record) and swap (another patient's record) go to add1114_<stamp>_ss.txt.
# Environment and working directory are those of setup/su_post.sh and setup/ss_job.sh (the earlier runs of both scorers).
# ADD_ROOT, ADD_MIRROR and ADD_PY exist for a local trial tree only; on the server they are unset.
set -u
V=${ADD_ROOT:-${SURB_ROOT:?}}
TAG=add_1114
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
C=$V/reveal_esd/code
L=$V/reveal_esd/logs/$TAG
M=${ADD_MIRROR:-${SURB_ROOT:?}/reveal_status}
PY=${ADD_PY:-$V/envs/reveal/bin/python}
NEG="d256evcf3blank d256evcf3cor d256evcf3bn d256evcf3bnv"
SS_CF="d256evcf3,d256evcf3r,d256ev3sa,d256sa"
SS_PR="d256evcf3:d256evcf3r,d256evcf3:d256ev3sa,d256evcf3:d256sa"
case "$D" in
  "$V/reveal_esd/code/$TAG/"b_*) ;;
  *) echo "[add1114] NOT run: $D is not an installed build folder ($V/reveal_esd/code/$TAG/b_<id>)"; exit 3 ;;
esac
B=$(basename "$D")
py(){ env -u HF_TOKEN -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE CUDA_VISIBLE_DEVICES= TMPDIR=$V/tmp HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 nice -n 10 $PY "$@"; }
put(){ t=$M/.add1114_part_$$; cp "$1" "$t" && mv "$t" "$M/$2"; }      # publish in the mirror: complete file or nothing
cmd=${1:-launch}
case "$cmd" in
launch)
  [ -x $PY ] || { echo "[add1114] NOT launched: no python at $PY"; exit 3; }
  [ -d $M ] || { echo "[add1114] NOT launched: status mirror folder missing ($M)"; exit 3; }
  for f in rb_ablate.py eyes_sensspec.py; do
    [ -f $C/$f ] || { echo "[add1114] NOT launched: $C/$f missing"; exit 3; }
  done
  mkdir -p $L $V/tmp || exit 3
  for p in $L/run_*/pid; do
    [ -f "$p" ] || continue
    d=$(dirname "$p"); [ -f "$d/exit_code" ] && continue
    if kill -0 "$(cat "$p")" 2> /dev/null; then echo "[add1114] NOT launched: $(basename "$d") is still running (pid $(cat "$p"))"; exit 4; fi
  done
  if [ "${ADD_RERUN:-0}" != 1 ]; then
    for e in $L/run_*/exit_code; do
      [ -f "$e" ] && [ "$(cat "$e")" = 0 ] && { echo "[add1114] NOT launched: $(basename "$(dirname "$e")") already finished with exit 0 (ADD_RERUN=1 starts a new run)"; exit 4; }
    done
  fi
  stamp=$(date -u +%Y%m%dT%H%M%SZ); O=$L/run_$stamp
  [ -e "$O" ] && { echo "[add1114] NOT launched: $O exists"; exit 4; }
  mkdir -p "$O" || exit 3
  echo "$B" > "$O/build"
  (cd $V; exec setsid nohup bash $D/add1114_cpu.sh run $stamp > /dev/null 2>&1 < /dev/null) > /dev/null 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do [ -s "$O/pid" ] && break; sleep 1; done
  if [ -s "$O/pid" ] && kill -0 "$(cat "$O/pid")" 2> /dev/null; then
    echo "[add1114] launched run_$stamp pid $(cat "$O/pid") build $B (CPU only, nice 10); logs reveal_esd/logs/$TAG/run_$stamp/"
  elif [ -f "$O/exit_code" ]; then
    echo "[add1114] run_$stamp ended at once with exit $(cat "$O/exit_code") (see reveal_esd/logs/$TAG/run_$stamp/)"
  else
    echo "[add1114] launch FAILED: no live worker after 10 s (reveal_esd/logs/$TAG/run_$stamp/)"; exit 3
  fi
  ;;
run)
  stamp=${2:?stamp}; O=$L/run_$stamp; S=$O/status.txt
  mkdir -p "$O" && echo $$ > "$O/pid"
  note(){ echo "[add1114] $*" >> "$S"; put "$S" add1114_${stamp}_status.txt; }
  note "started $(date -u +%FT%TZ) run_$stamp build $B (CPU only, validation only, scoring only)"
  rc=0
  if ! cd $V/mm_uncbirads; then note "cannot enter $V/mm_uncbirads"; echo 3 > "$O/exit_code"; exit 3; fi
  # ---- rows: the ablation-table scorer with the four corrupted-negative configs
  if grep -q RB_EXTRA_VARIANTS $C/rb_ablate.py; then
    how="RB_EXTRA_VARIANTS"
    RB_EXTRA_VARIANTS="$NEG" py $C/rb_ablate.py > "$O/rb_ablate.log" 2>&1; r1=$?
  else
    how="driver (VARIANTS extended in memory; rb_ablate.py on disk unchanged)"
    cat > "$O/rb_driver.py" <<'PYEOF'
import os, sys
sys.path.insert(0, os.environ['ADD_CODE'])
import rb_ablate as R
R.VARIANTS = tuple(R.VARIANTS) + tuple(v for v in os.environ['ADD_NEG'].split() if v not in R.VARIANTS)
R.main()
PYEOF
    ADD_NEG="$NEG" ADD_CODE="$C" py "$O/rb_driver.py" > "$O/rb_ablate.log" 2>&1; r1=$?
  fi
  grep -E '^\[abl' "$O/rb_ablate.log" > "$O/rows.txt"
  if [ $r1 -eq 0 ] && grep -q '^\[abl\] finished' "$O/rows.txt"; then
    put "$O/rows.txt" add1114_${stamp}_rows.txt
    note "rows done via $how: $(grep -c . "$O/rows.txt") lines $(date -u +%H:%MZ)"
  else
    rc=1; note "rows FAILED (exit $r1) via $how: $(grep -E 'Error|No such file' "$O/rb_ablate.log" | tail -n 1 | cut -c1-200)"
  fi
  # ---- ss: ordinal 4a+ AUC, the script unchanged
  py $C/eyes_sensspec.py --configs $SS_CF --pairs $SS_PR --reps 2000 > "$O/sensspec.log" 2>&1; r2=$?
  grep -E '^\[ss(boot)? [^]]*\] (none|nometa|swap) +seeds ' "$O/sensspec.log" > "$O/ss.txt"
  if [ $r2 -eq 0 ] && [ -s "$O/ss.txt" ]; then
    put "$O/ss.txt" add1114_${stamp}_ss.txt
    note "ss done: $(grep -c . "$O/ss.txt") lines kept of $(grep -c '^\[ss' "$O/sensspec.log") $(date -u +%H:%MZ)"
  else
    rc=1; note "ss FAILED (exit $r2): $(grep -E 'Error|No such file' "$O/sensspec.log" | tail -n 1 | cut -c1-200)"
  fi
  echo $rc > "$O/exit_code"
  note "exit $rc $(date -u +%FT%TZ)"
  ;;
*)
  echo "usage: bash add1114_cpu.sh            (launch)"; echo "       bash add1114_cpu.sh run STAMP  (worker)"; exit 2
  ;;
esac
