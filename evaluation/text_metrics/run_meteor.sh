#!/bin/bash
set -e
C=${SURB_ROOT:?}/reveal_esd/code; D=$C/meteor_1111
PY=${SURB_ROOT:?}/envs/reveal/bin/python
cd $D
if ! ls vendor/pycocoevalcap/meteor/meteor-1.5.jar >/dev/null 2>&1; then
  $PY -m pip install --no-deps --disable-pip-version-check --timeout 60 --target $D/vendor pycocoevalcap 2>&1 | tail -3
fi
ls -la vendor/pycocoevalcap/meteor/ vendor/pycocoevalcap/meteor/data 2>&1 | head -12
M="deployed generator ft:q35 ft:xf38 ft:hmf zs:huatuo_7b zs:hmflash_27b zs:qwen35_9b zs:internvl35_8b zs:lingshu_i8b zs:qwen38_27b"
for sp in primary val test; do CUDA_VISIBLE_DEVICES= $PY $D/meteor_1111.py $sp $M; done
echo METEOR_DONE $(date -u +%FT%TZ)
