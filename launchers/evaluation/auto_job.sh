#!/bin/bash
# auto_job.sh M SEED GPU (10-28, D1 follow-up): the reading-line cells for an already trained adapter: own frame + record without the
# reading line (val_noauto), blank frame + record without the reading line (val_recordonly), blank frame + reading line without the
# record (val_blanknometa); written to eyes_<M>_<SEED>_auto.txt. Asks whether a model trained with permuted sizes moved its reliance
# to the reading line (the old system's descriptor text of the own frame, kept own in every motivating cell). Validation only; never trains.
M=$1; SEED=$2; G=$3; V=${SURB_ROOT:?}
EYES_CONDS="none noauto recordonly blanknometa" EYES_TAG=_auto bash $V/setup/eyes_job.sh $M $SEED $G
