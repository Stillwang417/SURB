#!/bin/bash
# gen_pilot_v1.sh (10-30, negative generation): wait for the step-4000 EMA checkpoint of gen_train_v1 (size stable for 60 s), then on the
# emptier of GPUs 0/4: gen_sample (200 frames, 100 down + 100 up; start fractions 0.6 and 0.8; guidance 3; 25-step grid; up to 3 edits
# per frame) and gen_gates on its output. Gives up after 8 h. Status: reveal_status/gen_sample_v1p.txt, gen_gates_v1p.txt.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; CK=$V/reveal_esd/out/gen/ckpt_v1/step4000.pt; ST=${SURB_ROOT:?}/reveal_status
for i in $(seq 1 96); do [ -s $CK ] && break; sleep 300; done
[ -s $CK ] || { echo "[gen pilot v1] gave up waiting for $CK $(date -u +%H:%MZ)" > $ST/gen_pilot_v1.txt; exit 1; }
a=0; b=1; while [ "$a" != "$b" ]; do a=$(stat -c%s $CK); sleep 60; b=$(stat -c%s $CK); done
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
echo "[gen pilot v1] checkpoint ready, sampling on gpu$G $(date -u +%H:%MZ)" > $ST/gen_pilot_v1.txt
bash $S/gen_job.sh sample_v1p $G $C/gen_sample.py --ckpt $CK --tag v1p --frames 200 --fracs 0.6,0.8 --w 3 --steps 25 --edits 3 && \
bash $S/gen_job.sh gates_v1p $G $C/gen_gates.py --tag v1p --eff 0.6
echo "[gen pilot v1] finished rc=$? $(date -u +%H:%MZ)" >> $ST/gen_pilot_v1.txt
