#!/bin/bash
# posthoc1116_cpu.sh (2026-11-16): ONE post hoc paired comparison on stored held-out outputs
# (reading rules written before this file): licensed chain + prior against the record-blind verifier used alone, on the primary
# test set, on all 444 test reports and on the BrEaST sealed half with the dataset's BI-RADS labels.
# Scoring only: nothing is trained or decoded, no GPU is named (CUDA_VISIBLE_DEVICES empty, nice 10).
# READS the held-out layouts, the chain's stored distributions and the glasses' stored probabilities exactly as the registered
# scorers did (environment of ho_score_run.sh and ho_breast_score.sh). WRITES only its own log folder
# reveal_esd/logs/posthoc_1116/ and new posthoc1116_<stamp>_* files in the status mirror (aggregate lines only: no case id, no
# patient id, no path). Python writes no bytecode (PYTHONDONTWRITEBYTECODE, -B). It never sets HO_FIGDATA, never runs
# ho_primary.py, ho_breast_lab.py or a registered scorer, and changes no file that exists. It lives outside setup/ and is never
# started with "M SEED G" arguments, so setup/sched2.sh never counts it as a GPU job.
#   bash posthoc1116_cpu.sh             checks, then starts "posthoc1116_cpu.sh run STAMP" detached (setsid nohup) and returns
#   bash posthoc1116_cpu.sh run STAMP   the worker, two passes over the three sets:
#     pass 1  posthoc_vc.py SET expected.json check   the self-checks only (fixed words). If one set fails, the job stops
#             here: no number of the comparison is computed, and only the status file is published. If the verifier's
#             sensitivity and specificity are not reproduced in one set, they are withheld in all three (PVC_SS=0).
#     pass 2  posthoc_vc.py SET expected.json run     the pre-registered numbers. The result file is published only if all
#             three sets end with exit 0, every line of theirs passes the filter and each has its "finished" line.
# A second launch after ANY run that was started (finished or not) needs PVC_RERUN=1: a repeat of this read has to be deliberate.
# PVC_ROOT, PVC_MIRROR and PVC_PY exist for a local trial tree only; on the server they are unset.
set -u
V=${PVC_ROOT:-${SURB_ROOT:?}}
TAG=posthoc_1116
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
C=$V/reveal_esd/code
H=$V/reveal_esd/heldout
TR=$V/reveal_esd_train
L=$V/reveal_esd/logs/$TAG
M=${PVC_MIRROR:-${SURB_ROOT:?}/reveal_status}
PY=${PVC_PY:-$V/envs/reveal/bin/python}
MAN=$V/reveal_etsp/verbal3_manifests/dropout
SETS="primary all breastlab"
case "$D" in
  "$V/reveal_esd/code/$TAG/"b_*) ;;
  *) echo "[posthoc1116] NOT run: this file is not in an installed build folder (reveal_esd/code/$TAG/b_<id>)"; exit 3 ;;
esac
B=$(basename "$D")
# the four values the registered scorers were given for a set: HO_MOTIV HO_EVAL HO_GLASSES_SPLIT HO_MANIFEST
mot_of(){ case $1 in primary) echo $H/test_primary;; all) echo $H/test;; breastlab) echo $H/breast_lab;; esac; }
ev_of(){ case $1 in primary) echo eval_test_primary;; all) echo eval_test;; breastlab) echo eval_breast_lab;; esac; }
gs_of(){ case $1 in primary|all) echo test;; breastlab) echo breast;; esac; }
man_of(){ case $1 in primary) echo $H/test_primary/manifest.jsonl;; all) echo $MAN/test.jsonl;; breastlab) echo $H/breast_lab/manifest.jsonl;; esac; }
# publish in the mirror: complete file or nothing; a failure is reported to the caller
put(){ t=$M/.posthoc1116_part_$$; if cp "$1" "$t" && mv "$t" "$M/$2"; then return 0; fi; rm -f "$t"; return 1; }
cmd=${1:-launch}
case "$cmd" in
launch)
  [ -x $PY ] || { echo "[posthoc1116] NOT launched: no python"; exit 3; }
  [ -d $M ] && [ -w $M ] || { echo "[posthoc1116] NOT launched: status mirror folder missing or not writable"; exit 3; }
  for f in $D/posthoc_vc.py $D/expected.json $H/eyes_guard_ho.py $H/lce_pre_ho.py $C/esd_lib.py; do
    [ -s $f ] || { echo "[posthoc1116] NOT launched: $(basename $f) missing"; exit 3; }
  done
  for name in $SETS; do
    [ -s "$(man_of $name)" ] || { echo "[posthoc1116] NOT launched: manifest of $name missing"; exit 3; }
    [ -s "$(mot_of $name)/val_swap.jsonl" ] || { echo "[posthoc1116] NOT launched: prompts of $name missing"; exit 3; }
    for s in s42 s1337 s2024; do
      [ -d $TR/lce_$s/$(ev_of $name)/tf_none ] || { echo "[posthoc1116] NOT launched: chain distributions of $name $s missing"; exit 3; }
    done
  done
  for k in 0 1 2 3 4; do
    for sp in test breast; do
      [ -s $H/glasses/g_cfb$k/${sp}_probs.jsonl ] || { echo "[posthoc1116] NOT launched: glasses probabilities fold $k $sp missing"; exit 3; }
    done
    [ -s $V/reveal_esd/out/eyes/glasses_g_cfb$k/trainfold_probs.jsonl ] || { echo "[posthoc1116] NOT launched: glasses training-fold probabilities fold $k missing"; exit 3; }
  done
  mkdir -p $L $V/tmp || exit 3
  for p in $L/run_*/pid; do
    [ -f "$p" ] || continue
    d=$(dirname "$p")
    if [ ! -f "$d/exit_code" ] && kill -0 "$(cat "$p")" 2> /dev/null; then
      echo "[posthoc1116] NOT launched: $(basename "$d") is still running (pid $(cat "$p"))"; exit 4
    fi
    if [ "${PVC_RERUN:-0}" != 1 ]; then      # any run that was started before, with or without an exit code
      w="no exit code"; [ -f "$d/exit_code" ] && w="exit $(cat "$d/exit_code")"
      echo "[posthoc1116] NOT launched: $(basename "$d") was started before ($w); PVC_RERUN=1 starts a new run"; exit 4
    fi
  done
  stamp=$(date -u +%Y%m%dT%H%M%SZ); O=$L/run_$stamp
  [ -e "$O" ] && { echo "[posthoc1116] NOT launched: run_$stamp exists"; exit 4; }
  mkdir -p "$O" || exit 3
  echo "$B" > "$O/build"
  (cd $V; exec setsid nohup bash $D/posthoc1116_cpu.sh run $stamp > /dev/null 2>&1 < /dev/null) > /dev/null 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do [ -s "$O/pid" ] && break; sleep 1; done
  if [ -s "$O/pid" ] && kill -0 "$(cat "$O/pid")" 2> /dev/null; then
    echo "[posthoc1116] launched run_$stamp pid $(cat "$O/pid") build $B (CPU only, nice 10); logs reveal_esd/logs/$TAG/run_$stamp/"
  elif [ -f "$O/exit_code" ]; then
    echo "[posthoc1116] run_$stamp ended at once with exit $(cat "$O/exit_code") (see reveal_esd/logs/$TAG/run_$stamp/)"
  else
    echo "[posthoc1116] launch FAILED: no live worker after 10 s (reveal_esd/logs/$TAG/run_$stamp/)"; exit 3
  fi
  ;;
run)
  stamp=${2:?stamp}
  case "$stamp" in
    [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z) ;;
    *) echo "[posthoc1116] run: not a stamp"; exit 2 ;;
  esac
  O=$L/run_$stamp; S=$O/status.txt
  [ -f "$O/build" ] || { echo "[posthoc1116] run: run_$stamp was not prepared by the launcher"; exit 2; }
  [ -e "$O/pid" ] && { echo "[posthoc1116] run: run_$stamp has been started before"; exit 2; }
  echo $$ > "$O/pid" || exit 3
  note(){ echo "[posthoc1116] $*" >> "$S"; put "$S" posthoc1116_${stamp}_status.txt; }
  fin(){ echo "$1" > "$O/exit_code.part" && mv "$O/exit_code.part" "$O/exit_code"; }
  # one call of the analysis for one set: $1 set, $2 mode (check or run); its own lines to $O/$1.$2.out, everything else to .err
  vc(){ env -u HF_TOKEN -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HO_FIGDATA PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
          TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=8 \
          PVC_SS=$ss PVC_TRAIN=$TR HO_MOTIV=$(mot_of $1) HO_EVAL=$(ev_of $1) HO_GLASSES_SPLIT=$(gs_of $1) HO_MANIFEST=$(man_of $1) \
          nice -n 10 $PY -B $D/posthoc_vc.py $1 $D/expected.json $2 > "$O/$1.$2.out" 2> "$O/$1.$2.err"; }
  # this job's own lines of one set, only if they hold nothing but letters, digits, blanks and . , : ; | + ( ) [ ] % _ -
  # and begin with one of the heads the analysis prints
  own(){ LC_ALL=C grep -a -E "^\[pvc $1\] " "$2" | LC_ALL=C grep -a -E "^[][A-Za-z0-9 .,:;|+()%_-]*$" \
           | LC_ALL=C grep -a -E "^\[pvc $1\] (cases |check1 |check2 |check3 |checks passed|points: |kappa, |listed only|pre-registered primary line |finished$)" | cut -c1-700; }
  note "started $(date -u +%FT%TZ) run_$stamp build $B (CPU only; post hoc; stored held-out outputs are read, nothing is changed; aggregate lines only)"
  if ! cd $V/mm_uncbirads; then note "cannot enter the working directory of the registered scorers"; fin 3; exit 3; fi
  # ---- pass 1: the self-checks of all three sets; nothing of the comparison is computed
  bad=""; ss=1; e1=3
  for name in $SETS; do
    vc $name check; r=$?
    w=$(own $name "$O/$name.check.out" | LC_ALL=C grep -a -c -x "\[pvc $name\] checks passed.*")
    if [ $r -eq 0 ] && [ "$w" = 1 ]; then
      if own $name "$O/$name.check.out" | LC_ALL=C grep -a -q -x "\[pvc $name\] checks passed (.*withheld)"; then
        ss=0; note "$name: self-checks passed, but the verifier's sensitivity and specificity are not reproduced $(date -u +%H:%MZ)"
      else
        note "$name: self-checks passed $(date -u +%H:%MZ)"
      fi
    elif [ $r -eq 4 ]; then
      f=""; for k in "cases" "kappa" "sensitivity and specificity" "check2" "quantiles" "P values" "sets"; do
        LC_ALL=C grep -a -q -E "^\[pvc $name\] check1 .*$k MISMATCH" "$O/$name.check.out" 2> /dev/null && f="$f [$k]"; done
      note "$name: self-checks NOT passed:${f:- no check line} $(date -u +%H:%MZ)"; bad="$bad $name"; e1=4
    else
      note "$name: ERROR (exit $r), the self-checks did not run to the end $(date -u +%H:%MZ)"; bad="$bad $name"
    fi
  done
  if [ -n "$bad" ]; then
    note "no result file: the first pass did not succeed for:$bad; the comparison was not computed"
    fin $e1; note "exit $e1 $(date -u +%FT%TZ)"; exit $e1
  fi
  [ $ss = 1 ] || note "sensitivity and specificity are withheld for all three sets (not reproduced in at least one)"
  # ---- pass 2: the pre-registered numbers
  rc=0; tot=0; : > "$O/result.txt" || rc=1
  for name in $SETS; do
    vc $name run; r=$?
    own $name "$O/$name.run.out" > "$O/$name.kept"
    kept=$(LC_ALL=C grep -a -c . "$O/$name.kept"); all=$(LC_ALL=C grep -a -c -E "^\[pvc $name\] " "$O/$name.run.out")
    done1=$(LC_ALL=C grep -a -c -x "\[pvc $name\] finished" "$O/$name.kept")
    # a complete set has nine lines (eight for the set without a reading line), each head once
    want=9; [ $name = all ] && want=8; dup=$(cut -d' ' -f3 "$O/$name.kept" | sort | uniq -d | LC_ALL=C grep -a -c .)
    if [ $r -eq 0 ] && [ "$kept" = "$all" ] && [ "$kept" = "$want" ] && [ "$dup" = 0 ] && [ "$done1" = 1 ] && cat "$O/$name.kept" >> "$O/result.txt"; then
      tot=$((tot + kept)); note "$name: done, $kept lines kept $(date -u +%H:%MZ)"
    else
      rc=1; note "$name: NOT complete (exit $r, $kept of $all lines kept, $want wanted, repeated heads $dup, finished line $done1) $(date -u +%H:%MZ)"
    fi
  done
  if [ $rc -eq 0 ] && { [ "$(LC_ALL=C grep -a -c . "$O/result.txt")" != "$tot" ] || [ "$(tail -n 1 "$O/result.txt")" != "[pvc breastlab] finished" ]; }; then
    rc=1; note "the result file is incomplete on disk"
  fi
  if [ $rc -eq 0 ]; then
    if put "$O/result.txt" posthoc1116_${stamp}_result.txt; then note "result file published"; else rc=1; note "result file could NOT be published"; fi
  else
    note "no result file: a set did not end complete"
  fi
  fin $rc
  note "exit $rc $(date -u +%FT%TZ)"
  ;;
*)
  echo "usage: bash posthoc1116_cpu.sh            (launch)"; echo "       bash posthoc1116_cpu.sh run STAMP  (worker)"; exit 2
  ;;
esac
