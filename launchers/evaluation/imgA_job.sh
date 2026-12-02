#!/bin/bash
# imgA_job.sh GPU SEED (10-28, definition: R^img_{X|C}): the deployed generator on val_imgswapA (another patient's frame together with
# that frame's reading line, own record), via motiv_cond.sh; validation only
set -u
bash ${SURB_ROOT:?}/setup/motiv_cond.sh "$1" "$2" "imgswapA"
