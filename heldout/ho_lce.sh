#!/bin/bash
# Held-out licensed chain: look (gen none, metaonly) and the teacher-forced conclusion passes of lce_job.sh for
# reveal_esd_train/lce_<seed> ($1) on GPU $2, records of reveal_esd/heldout/$3 (test|breast); esd_lce_ho.py adds the held-out evidence
# lines and reads the glasses' held-out probabilities for the verifier. Writes reveal_esd_train/lce_<seed>/eval_<split>/.
set -u
SEED=${1:?seed}; G=${2:?gpu}; SPLIT=${3:-test}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; H=$V/reveal_esd/heldout; D=$H/$SPLIT
PY=$V/envs/reveal/bin/python; F=$L/job_ho_lce_${SEED}_$SPLIT.flag; MD=$TR/lce_$SEED; O=$MD/eval_$SPLIT; mkdir -p $O
[ -s $MD/lora_adapter/adapter_config.json ] || { echo "FAILED ho lce $SEED: no adapter" > $F; exit 3; }
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$H:$V/pydeps:$C OMP_NUM_THREADS=4 HO_EVID_EXTRA=$H/evid_heldout_$SPLIT.jsonl HO_GLASSES_SPLIT=$SPLIT "$@"; }
nw(){ FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); [ "${FREE:-0}" -gt 72000 ] && echo 2 || echo 1; }
cd $V/mm_uncbirads; NREC=$(grep -c . $D/val_none.jsonl)
for c in none metaonly; do
  [ -s $O/gen_$c.jsonl ] && [ "$(grep -c . $O/gen_$c.jsonl)" -ge $NREC ] && continue
  NW=$(nw); echo "gen $c ho lce $SEED $SPLIT gpu$G x$NW since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $H/esd_lce_ho.py gen --model_dir $MD --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl > $O/gen_$c.jsonl
  [ "$(grep -c . $O/gen_$c.jsonl)" -ge $NREC ] || { echo "FAILED ho lce $SEED $SPLIT gen $c" > $F; exit 1; }
done
CONDS=""; for c in swap f_size sc050 sc080 sc125 sc200 agep20 agem20; do CONDS="$CONDS,$c=$D/val_$c.jsonl"; done; CONDS=${CONDS#,}
tfrun(){ local sub=$1 rec=$2; shift 2; NW=$(nw); echo "tf $sub ho lce $SEED $SPLIT gpu$G x$NW since $(date -u +%H:%MZ)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $H/esd_lce_ho.py tf --model_dir $MD --records $rec --out_dir $O/$sub --shard $k --nshard $NW "$@" > $O/${sub}_$k.log 2>&1 & done; wait; }
tfrun tf_none $O/gen_none.jsonl --conds "$CONDS"
tfrun tf_metaonly $O/gen_metaonly.jsonl --image_cond blank
grep -qE "Traceback|Error" $O/tf_none_*.log $O/tf_metaonly_*.log 2>/dev/null && { echo "FAILED ho lce $SEED $SPLIT tf (see logs)" > $F; exit 1; }
echo "done ho_lce $SEED $SPLIT $(date -u +%H:%MZ)" > $F
