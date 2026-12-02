#!/bin/bash
# gen_pilot5.sh (10-30): wait for ckpt_v3/step2000.pt (spatial descriptor map, size stable 60 s), then on the emptier of GPUs 0/4 the same
# 120 frames as pilots 2-4: shared-seed noise, start fraction 0.8, guidance 5 (tag v3a) and, after it, DDIM inversion (tag v3b); gates
# (rule op) and gen_diag for each. Status: reveal_status/gen_pilot5.txt and gen_{sample,gates,diag}_v3{a,b}.txt
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; CK=$V/reveal_esd/out/gen/ckpt_v3/step2000.pt; ST=${SURB_ROOT:?}/reveal_status
for i in $(seq 1 90); do [ -s $CK ] && break; sleep 120; done
[ -s $CK ] || { echo "[gen pilot5] gave up waiting for $CK $(date -u +%H:%MZ)" > $ST/gen_pilot5.txt; exit 1; }
a=0; b=1; while [ "$a" != "$b" ]; do a=$(stat -c%s $CK); sleep 60; b=$(stat -c%s $CK); done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
echo "[gen pilot5] step 2000 ready, gpu$G $(date -u +%H:%MZ)" > $ST/gen_pilot5.txt
for x in "v3a sdedit" "v3b inv"; do set -- $x
  bash $S/gen_job.sh sample_$1 $G $C/gen_sample.py --ckpt $CK --tag $1 --frames 120 --fracs 0.8 --w 5 --steps 25 --edits 3 --noise $2 && \
  bash $S/gen_job.sh gates_$1 $G $C/gen_gates.py --tag $1 --rule op && bash $S/gen_job.sh diag_$1 - $C/gen_diag.py --tag $1
  echo "[gen pilot5] $1 finished rc=$? $(date -u +%H:%MZ)" >> $ST/gen_pilot5.txt
done
