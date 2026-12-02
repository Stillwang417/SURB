#!/bin/bash
# gen_pilot2.sh (10-30, after pilot 1: up edits not rendered at step 4000): wait for ckpt_v1/step8000.pt (size stable 60 s), then two samplers
# in parallel on 120 frames (60 down + 60 up), start fractions 0.8 and 1.0: guidance 3 on GPU 4 (tag v1q3) and guidance 7.5 on GPU 0 (tag
# v1q7); then the gates (decisions at the real-frame operating points) and gen_diag for each. Status: reveal_status/gen_*_v1q*.txt
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; CK=$V/reveal_esd/out/gen/ckpt_v1/step8000.pt; ST=${SURB_ROOT:?}/reveal_status
for i in $(seq 1 60); do [ -s $CK ] && break; sleep 120; done
[ -s $CK ] || { echo "[gen pilot2] gave up waiting for $CK $(date -u +%H:%MZ)" > $ST/gen_pilot2.txt; exit 1; }
a=0; b=1; while [ "$a" != "$b" ]; do a=$(stat -c%s $CK); sleep 60; b=$(stat -c%s $CK); done
echo "[gen pilot2] step 8000 ready $(date -u +%H:%MZ)" > $ST/gen_pilot2.txt
one(){ tag=$1; g=$2; w=$3
  bash $S/gen_job.sh sample_$tag $g $C/gen_sample.py --ckpt $CK --tag $tag --frames 120 --fracs 0.8,1.0 --w $w --steps 25 --edits 3 && \
  bash $S/gen_job.sh gates_$tag $g $C/gen_gates.py --tag $tag --rule op && \
  bash $S/gen_job.sh diag_$tag - $C/gen_diag.py --tag $tag; echo "[gen pilot2] $tag finished rc=$? $(date -u +%H:%MZ)" >> $ST/gen_pilot2.txt; }
one v1q3 4 3 & one v1q7 0 7.5 & wait
