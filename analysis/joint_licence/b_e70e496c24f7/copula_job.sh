#!/bin/bash
# copula_job.sh (copula_1108): launcher and worker of the joint-coverage job. CPU only (CUDA_VISIBLE_DEVICES empty, nice 10),
# validation only, no new training or decoding. Touches only its own build folder reveal_esd/code/copula_1108/b_<id>/,
# reveal_esd/logs/copula_1108 and new copula_1108_<stamp>_* files in the status mirror. It lives outside setup/ and is never
# started with "M SEED G" arguments, so setup/sched2.sh (wrap(): setup/<name>_job.sh M SEED <digit>) never counts it as a GPU
# job; it is never queued there.
#   bash copula_job.sh             checks, then starts "copula_job.sh run STAMP" detached (setsid nohup) and returns at once
#   bash copula_job.sh run STAMP   the worker: selftest, then the full run into reveal_esd/logs/copula_1108/run_STAMP/
# The code folder is the folder this file sits in: each build is installed into its own content-addressed folder b_<id>
# (id = first 12 hex of sha256 over the two files' sha256), so a rebuild never meets an older file and nothing is replaced.
# Every run gets its own stamped folder and mirror names, so a failed attempt never blocks a retry and nothing is overwritten.
# A new run is refused while another is alive, and after a run (of any build) that ended with exit 0 unless COPULA_RERUN=1.
# numpy comes from $V/pydeps (COPULA_PYDEPS), as in every other job on the training server; python runs with -I -B.
# COPULA_ARGS adds arguments to the full run (the --strict-val build of the dispatch sets it to --strict-val). COPULA_ROOT,
# COPULA_MIRROR and COPULA_PY exist for a local test tree only; on the training server they are unset.
set -u
V=${COPULA_ROOT:-${SURB_ROOT:?}}
TAG=copula_1108
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
L=$V/reveal_esd/logs/$TAG
M=${COPULA_MIRROR:-${SURB_ROOT:?}/reveal_status}
PY=${COPULA_PY:-$V/envs/reveal/bin/python}
case "$D" in
  "$V/reveal_esd/code/$TAG/"b_*) ;;
  *) echo "[copula] NOT run: $D is not an installed build folder ($V/reveal_esd/code/$TAG/b_<id>)"; exit 3 ;;
esac
B=$(basename "$D")
envrun(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES= COPULA_PYDEPS=$V/pydeps TMPDIR=$V/tmp \
            OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$@"; }
cmd=${1:-launch}
case "$cmd" in
launch)
  [ -f $D/copula_chain.py ] || { echo "[copula] NOT launched: $D/copula_chain.py missing"; exit 3; }
  [ -x $PY ] || { echo "[copula] NOT launched: no python at $PY"; exit 3; }
  [ -d $M ] || { echo "[copula] NOT launched: status mirror folder missing ($M)"; exit 3; }
  mkdir -p $L $V/tmp || exit 3
  for p in $L/run_*/pid; do
    [ -f "$p" ] || continue
    d=$(dirname "$p"); [ -f "$d/exit_code" ] && continue
    if kill -0 "$(cat "$p")" 2> /dev/null; then echo "[copula] NOT launched: $(basename "$d") is still running (pid $(cat "$p"))"; exit 4; fi
  done
  if [ "${COPULA_RERUN:-0}" != 1 ]; then
    for e in $L/run_*/exit_code; do
      [ -f "$e" ] && [ "$(cat "$e")" = 0 ] && { echo "[copula] NOT launched: $(basename "$(dirname "$e")") already finished with exit 0 (COPULA_RERUN=1 starts a new run)"; exit 4; }
    done
  fi
  stamp=$(date -u +%Y%m%dT%H%M%SZ); O=$L/run_$stamp
  [ -e "$O" ] && { echo "[copula] NOT launched: $O exists"; exit 4; }
  mkdir -p "$O" || exit 3
  echo "$B" > "$O/build"
  (cd $V; exec setsid nohup bash $D/copula_job.sh run $stamp > /dev/null 2>&1 < /dev/null) > /dev/null 2>&1 &
  for i in 1 2 3 4 5 6 7 8 9 10; do [ -s "$O/pid" ] && break; sleep 1; done
  if [ -s "$O/pid" ] && kill -0 "$(cat "$O/pid")" 2> /dev/null; then
    echo "[copula] launched run_$stamp pid $(cat "$O/pid") build $B (CPU only, nice 10); log reveal_esd/logs/$TAG/run_$stamp/run.log"
  elif [ -f "$O/exit_code" ]; then
    echo "[copula] run_$stamp ended at once with exit $(cat "$O/exit_code") (see reveal_esd/logs/$TAG/run_$stamp/)"
  else
    echo "[copula] launch FAILED: no live worker after 10 s (reveal_esd/logs/$TAG/run_$stamp/)"; exit 3
  fi
  ;;
run)
  stamp=${2:?stamp}; O=$L/run_$stamp; S=$M/${TAG}_${stamp}_status.txt
  mkdir -p "$O" && echo $$ > "$O/pid"
  [ -e "$S" ] || echo "[copula] started $(date -u +%FT%TZ) pid $$ run_$stamp build $B (CPU only, validation only)" > "$S"
  cd "$O" || exit 3
  envrun $PY -I -B $D/copula_chain.py --selftest --parser-root $V > "$O/selfcheck.log" 2>&1; st=$?
  if [ $st -ne 0 ]; then
    rc=3; { cat "$O/selfcheck.log" | tail -n 3; echo "[copula] selftest failed (exit $st): full run not started"; } > "$O/run.log"
  else
    # shellcheck disable=SC2086
    envrun $PY -I -B $D/copula_chain.py --root $V --out "$O" --mirror $M --stamp $stamp ${COPULA_ARGS:-} > "$O/run.log" 2>&1; rc=$?
  fi
  echo "[copula] exit $rc $(date -u +%FT%TZ)" >> "$O/run.log"
  echo $rc > "$O/exit_code"
  { tail -n 1 "$O/selfcheck.log" | cut -c1-300
    grep -E '^\[copula\] (V0 inputs|V6|VB|C[1-5]|STOP|done)' "$O/run.log" | cut -c1-300
    echo "[copula] exit $rc $(date -u +%FT%TZ)"; } >> "$S"
  ;;
*)
  echo "usage: bash copula_job.sh            (launch)"; echo "       bash copula_job.sh run STAMP  (worker)"; exit 2
  ;;
esac
