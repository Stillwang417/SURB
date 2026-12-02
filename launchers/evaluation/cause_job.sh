#!/bin/bash
# cause_job.sh M SEED GPU (10-27, modality-shortcut cause tests): eyes_job.sh M SEED GPU (trains if no adapter yet, decodes and
# scores the five motivating cells), then the size-only swap cell (val_f_size: share of categories moved, up/down, 4a+ calls) as a
# tagged extra run. Validation only.
set -u
M=$1; SEED=$2; G=$3; V=${SURB_ROOT:?}
bash $V/setup/eyes_job.sh $M $SEED $G || exit $?
EYES_CONDS="none f_size" EYES_TAG=_fsize bash $V/setup/eyes_job.sh $M $SEED $G
