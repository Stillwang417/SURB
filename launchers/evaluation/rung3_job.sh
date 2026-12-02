#!/bin/bash
# rung3_job.sh M SEED GPU (10-29, rung 3 diagnostic, decode only): the evidence/pixel cells of mk_r3cells.py on an evidence-channel
# model; eyes_<M>_<SEED>_r3.txt. Needs esd_eyes.py with patch_r3 (evid_img).
M=$1; SEED=$2; G=$3; V=${SURB_ROOT:?}
EYES_CONDS="none blankmean blanknoev blankownev evswap pixswap" EYES_TAG=_r3 bash $V/setup/eyes_job.sh $M $SEED $G
