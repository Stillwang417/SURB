#!/bin/bash
# dline_job.sh GPU SEED: reading-line controls for the deployed generator on validation (10-25 plan, item 4): the record with the
# true frame but no reading line (val_noauto) and the record alone (blank frame, no reading line; val_recordonly), via motiv_cond.sh
set -u
bash ${SURB_ROOT:?}/setup/motiv_cond.sh "$1" "$2" "noauto recordonly"
