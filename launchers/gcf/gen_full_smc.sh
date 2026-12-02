#!/bin/bash
# gen_full_smc.sh TAG CKPT LAM (10-31, negative generation): the definition-32 SMC
# sampler (gen_smc.py) on every eligible training frame with the smc_v4b settings (N 16, keep 4, frac 0.8, w 3, region c 2.0, 3 edits)
# and the multipliers LAM fixed at the smc_v4b dual-ascent result (--dual 0, so both shards share one lambda), in two shards on GPUs 0
# and 4 (each waits for >= 30 GB free), then gen_gates.py --flip 1 --no_a3 on the union, then setup/gen_full_post_TAG.sh if it exists
# (installed later, so this running script is never edited). Disk guard: below 40 GB free on the data disk our shards of this TAG are stopped.
# Status: reveal_status/gen_full_TAG.txt, gen_TAG_s0.txt, gen_TAG_s1.txt, gen_gates_TAG.txt
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; ST=${SURB_ROOT:?}/reveal_status
TAG=$1; CK=$2; LAM=$3; FS=$ST/gen_full_$TAG.txt
free_g(){ df -BG --output=avail ${SURB_ROOT:?} | tail -1 | tr -dc 0-9; }
shard(){ k=$1; g=$2
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | head -1)" -ge 30000 ]; do sleep 120; done
  bash $S/gen_job.sh ${TAG}_s$k $g $C/gen_smc.py --ckpt $CK --tag $TAG --frames 0 --particles 16 --keep 4 --dual 0 --lam0 $LAM --shard $k --nshard 2; }
guard(){ while sleep 300; do
    f=$(free_g)
    if [ "${f:-999}" -lt 40 ]; then
      echo "[gen full $TAG] disk free ${f}G < 40G: stopping our shards $(date -u +%H:%MZ)" >> $FS
      for p in $(pgrep -f "^$V/envs/reveal/bin/python $C/gen_smc[.]py .*--tag $TAG "); do kill $p; done; return
    fi; done; }
echo "[gen full $TAG] start $(date -u +%H:%MZ): ckpt $CK, lambda $LAM, disk free $(free_g)G" > $FS
guard & gp=$!
shard 0 0 & p0=$!; shard 1 4 & p1=$!; wait $p0; r0=$?; wait $p1; r1=$?
kill $gp 2>/dev/null
echo "[gen full $TAG] sampling done rc $r0/$r1 $(date -u +%H:%MZ); disk free $(free_g)G" >> $FS
[ $r0 = 0 ] && [ $r1 = 0 ] || exit 1
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
bash $S/gen_job.sh gates_$TAG $G $C/gen_gates.py --tag $TAG --flip 1 --no_a3; rc=$?
echo "[gen full $TAG] gates rc $rc $(date -u +%H:%MZ)" >> $FS
if [ $rc = 0 ] && [ -f $S/gen_full_post_$TAG.sh ]; then bash $S/gen_full_post_$TAG.sh; echo "[gen full $TAG] post rc $? $(date -u +%H:%MZ)" >> $FS; fi
echo "[gen full $TAG] finished $(date -u +%H:%MZ)" >> $FS
