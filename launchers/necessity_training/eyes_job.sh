#!/bin/bash
# eyes_job.sh M SEED GPU: train the deployed recipe (esd_sp: fresh LoRA, 1 epoch) wearing the glasses that M names, then decode the
# motivating cells (own metadata / another patient's metadata / no metadata / own metadata + blank image / own metadata + another
# patient's image) and score them (validation only). M=sp14 decodes the existing 256-px control adapter without training.
set -u
M=$1; SEED=$2; G=$3; XA=""
# EYES_CONDS / EYES_TAG (10-21): decode extra record conditions (val_<cond>.jsonl) for an already trained adapter; never trains.
CONDS=${EYES_CONDS:-none nometa metaonly imgswap swap}; TAG=${EYES_TAG:-}
V=${SURB_ROOT:?}; TR=$V/reveal_esd_train; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; D=$V/reveal_esd/out/motiv
S=${SURB_ROOT:?}/reveal_status; PY=$V/envs/reveal/bin/python; F=$L/job_eyes_${M}_$SEED$TAG.flag
case $M in
  sp14)    EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS=";;
  e256fix) EV="EYES_MAX=256 EYES_FIXAR=1 EYES_VIEWS=";;
  e720)    EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=";;
  e720f)   EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea";;
  e720fa)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic";;
  e720fw)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,window";;
  e720facf) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0";;
  sp14cf)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0";;
  d256)    EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720)    EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS= EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720fa)  EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_INIT=deployed"; XA="--lr 5e-5";;
  d720facf) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed"; XA="--lr 5e-5";;
  d256cf)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed"; XA="--lr 5e-5";;
  d256ev)  EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_rel720.jsonl"; XA="--lr 5e-5";;
  d256evcf) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_rel720.jsonl"; XA="--lr 5e-5";;
  d256evcf2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl"; XA="--lr 5e-5";;
  d256evcf2r) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl EYES_CFNEG=random"; XA="--lr 5e-5";;
  d256evcf3) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3su) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_SU=b"; XA="--lr 5e-5";;   # 11-07 shortcut uncertainty (definition B): d256evcf3 with the size-matched hinge of each case weighted by its U_B (control: d256evcf3)
  d256evcf3sushuf) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_SU=shuf"; XA="--lr 5e-5";;   # 11-07 ablation of d256evcf3su: each active hinge gets the weight from the U_B of the previous active hinge (about the same weights and mean, no link to the case)
  d256evcf3r) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=random"; XA="--lr 5e-5";;
  d256evcf3nb) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_EVID_NOBI=1"; XA="--lr 5e-5";;
  d256evcf3w2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,2.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3m2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.2,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3w05) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,0.5 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256evcf3m005) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.05,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256ev3) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl"; XA="--lr 5e-5";;
  d256ev3sa) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_SWAPAUG=0.5"; XA="--lr 5e-5";;   # 10-22 Words or Vision baseline: evidence v3 + swapped-record augmentation, no hinge
  d256sa) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_SWAPAUG=0.5"; XA="--lr 5e-5";;   # 10-22 swapped-record augmentation alone
  sp14perm) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_SIZEPERM=perm";;   # 10-27 cause test: fresh LoRA, recorded size permuted across training prompts (control: sp14)
  d256perm) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_SIZEPERM=perm"; XA="--lr 5e-5";;   # 10-27 cause test: deployed adapter + 1 epoch, sizes permuted (control: d256)
  d256evcf3bal) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFBAL=bh"; XA="--lr 5e-5";;   # 10-27 innovation 1: hinge balanced benign vs 4a+ (control: d256evcf3)
  d256evcf3dir) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFBAL=dir"; XA="--lr 5e-5";;   # 10-27 innovation 1: hinge balanced by direction across 4a (control: d256evcf3; bal over-corrects)
  d256evcf3blank) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=blank"; XA="--lr 5e-5";;   # 10-27 innovation 1 baseline: VIGIL-style blind counterfactual (blank frame) instead of matched negatives
  d256evcf3cor) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=corrupt"; XA="--lr 5e-5";;   # 10-28 innovation 1 baseline: mDPO-style corrupted own frame (random crop keeping 1-20% of the area, own evidence line)
  d256evcf3bn) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=boxnoise EYES_NOISE_T=500"; XA="--lr 5e-5";;   # 10-30 stage 1 baseline: forward-diffusion noise (t=500 of 1000) inside the lesion box of the own frame, own evidence line
  d256evcf3bnv) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=boxnoise EYES_NOISE_T=500 EYES_NOISE_SCHED=vcd"; XA="--lr 5e-5";;   # 10-30 stage 1 baseline, weak noise: VCD sigmoid schedule at its default step 500 (sqrt(alpha_bar) 0.86); d256evcf3bn is the strong one (0.28)
  d256evcf3gen_*) GT=${M#d256evcf3gen_}; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/pairs.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/evid_gen.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 10-30 stage 4: accepted generated pairs of sample tag GT (gen_full.sh), hinge K=1 as d256evcf3; positive = generated null edit
  d256evcf3l1) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFFORM=lse EYES_CFK=1 EYES_CFTAU=0.05"; XA="--lr 5e-5";;   # 10-28 rung 4 control: smooth (logistic) hinge, one matched negative
  d256evcf3l4) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFFORM=lse EYES_CFK=4 EYES_CFTAU=0.05"; XA="--lr 5e-5";;   # 10-28 rung 4: InfoNCE / LSE form over K=4 iid matched negatives (control: l1)
  d256evcf3l1dir) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFFORM=lse EYES_CFK=1 EYES_CFTAU=0.05 EYES_CFBAL=dir"; XA="--lr 5e-5";;   # 10-28 rung 4 control with the direction weights
  d256evcf3l4dir) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFFORM=lse EYES_CFK=4 EYES_CFTAU=0.05 EYES_CFBAL=dir"; XA="--lr 5e-5";;   # 10-28 rung 4 with the direction weights (control: l1dir)
  d256evcf3gf_*) GT=${M#d256evcf3gf_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 10-31 stage 4 (agreed 10-31): d256evcf3 with the accepted generated pairs of samples_GT where they exist, the size-matched other image elsewhere
  d256evcf3ga_*) GT=${M#d256evcf3ga_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_GENADD=1 EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 11-01 stage 4 "add, not replace": d256evcf3 on every row plus the generated hinge on rows with an accepted pair of samples_GT
  d256evcf3gab_*) GT=${M#d256evcf3gab_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_GENADD=1 EYES_GENBAL=dir EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 11-03 as d256evcf3ga_, the generated hinge with up-edited and down-edited frames at the same total weight (EYES_GENBAL=dir)
  d256evcf3balgab_*) GT=${M#d256evcf3balgab_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_CFBAL=bh EYES_GENADD=1 EYES_GENBAL=dir EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 11-05 as d256evcf3gab_, plus the size-matched hinge balanced benign vs 4a+ (EYES_CFBAL=bh, as d256evcf3bal)
  d256evcf3dirgab_*) GT=${M#d256evcf3dirgab_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_CFBAL=dir EYES_GENADD=1 EYES_GENBAL=dir EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 11-05 as d256evcf3gab_, plus the size-matched hinge balanced by direction across 4a (EYES_CFBAL=dir, as d256evcf3dir)
  d256evcf3gat_*) GT=${M#d256evcf3gat_}; PF=pairs; EF=evid_gen; for sx in l30:pairs_l30:evid_gen_l30 bal15:pairs_bal15:evid_gen bal30:pairs_bal30:evid_gen_l30 proj:pairs_proj:evid_gen_sel; do IFS=: read -r s1 s2 s3 <<< "$sx"; [ "${GT%_$s1}" != "$GT" ] && { GT=${GT%_$s1}; PF=$s2; EF=$s3; }; done; EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcfb.jsonl EYES_CFNEG=gen EYES_GENFALLBACK=size EYES_GENADD=1 EYES_GENTOK=desc EYES_GENPAIRS=$V/reveal_esd/out/gen/samples_$GT/$PF.jsonl EYES_EVID_GEN=$V/reveal_esd/out/gen/samples_$GT/$EF.jsonl EYES_GENFRAC="; XA="--lr 5e-5";;   # 11-03 as d256evcf3ga_, the generated hinge on the statements the edit changes only (EYES_GENTOK=desc)
  d256ev2) EV="EYES_MAX=256 EYES_FIXAR=0 EYES_VIEWS= EYES_INIT=deployed EYES_EVID=$V/reveal_esd/out/eyes/evid_gcf.jsonl"; XA="--lr 5e-5";;
  d720facfg) EV="EYES_MAX=720 EYES_FIXAR=1 EYES_VIEWS=fovea,acoustic EYES_CF=0.5,0.1,1.0 EYES_INIT=deployed EYES_ENC=$V/reveal_esd/out/eyes/glasses_${GLASSES:-g_full_tgc}/glasses_encoder.pt"; XA="--lr 5e-5";;
  *) echo "FAILED eyes: unknown glasses $M" > $F; exit 2;;
esac
MD=$TR/${M}_$SEED; O=$MD/eval; mkdir -p $O
envr(){ env -u HUGGINGFACE_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_TOKEN CUDA_VISIBLE_DEVICES=$G TMPDIR=$V/tmp HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=4 $EV "$@"; }
cd $V/mm_uncbirads
if [ -n "${EYES_SMOKE:-}" ]; then   # 10-28: EYES_SMOKE=N trains N samples into a new scratch dir with the necessity term on every sample; no decoding, no flag
  SD=$TR/smoke_${M}_${SEED}_$(date -u +%m%dT%H%M%S); mkdir -p $SD; EV="$EV EYES_CF=1.0,0.1,1.0"
  envr $PY $C/esd_eyes.py train --seed $SEED --out_dir $SD --max_steps $EYES_SMOKE $XA > $SD/train.log 2>&1; rc=$?
  echo "[smoke $M $SEED] rc=$rc | $(grep -E '"cf_(neg|bal|k|form|tau)"' $SD/run_config.json 2>/dev/null | tr -d ' \n')"
  grep -E '^\[cfbal|^\{|^DONE|Error|error|Traceback' $SD/train.log | tail -n 9 | cut -c1-230
  exit $rc
fi
if [ ! -s $MD/lora_adapter/adapter_config.json ]; then
  [ -n "$TAG" ] && { echo "FAILED eyes $M $SEED$TAG: no trained adapter" > $F; exit 3; }
  echo "train eyes $M $SEED gpu$G since $(date -u +%H:%MZ)" > $F
  envr $PY $C/esd_eyes.py train --seed $SEED --out_dir $MD $XA > $L/train_eyes_${M}_$SEED.log 2>&1 || { echo "FAILED train eyes $M $SEED" > $F; exit 1; }
fi
for c in $CONDS; do
  [ -s $D/val_$c.jsonl ] || { echo "$(date -u +%FT%TZ) $M $SEED: missing val_$c" >> $L/eyes_cond_missing.log; continue; }
  n=$(cat $O/gen_$c.shard*.jsonl 2>/dev/null | wc -l)
  [ -s $O/gen_$c.jsonl ] && [ "$(wc -l < $O/gen_$c.jsonl)" -ge 447 ] && continue
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | head -1); NW=1; [ "${FREE:-0}" -gt 72000 ] && NW=2
  echo "gen $c eyes $M $SEED gpu$G x$NW since $(date -u +%H:%MZ) (had $n)" > $F
  for k in $(seq 0 $((NW-1))); do envr $PY $C/esd_eyes.py gen --model_dir $MD --records $D/val_$c.jsonl --out $O/gen_$c.shard{shard}.jsonl --shard $k --nshard $NW > $O/gen_${c}_$k.log 2>&1 & done; wait
  cat $O/gen_$c.shard*.jsonl > $O/gen_$c.jsonl
done
EYES_EXTRA="$([ -n "$TAG" ] && echo $CONDS)" envr $PY $C/eyes_score.py $O $M $SEED > $S/eyes_${M}_$SEED$TAG.txt 2>&1
echo "done eyes $M $SEED$TAG $(date -u +%H:%MZ)" > $F
