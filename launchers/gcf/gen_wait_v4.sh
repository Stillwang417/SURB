#!/bin/bash
# 10-31: wait for the v4 training flag, then run the SMC pilot on v4 step 8000 and its gates on GPU 4
V=${SURB_ROOT:?}; S=$V/setup; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; O=$V/reveal_esd/out/gen
until grep -qE "^(done|FAILED) gen trainv4" $L/job_gen_trainv4.flag 2>/dev/null; do sleep 120; done
grep -q "^done gen trainv4" $L/job_gen_trainv4.flag && [ -s $O/ckpt_v4/step8000.pt ] || exit 1
bash $S/gen_job.sh smcv4 4 $C/gen_smc.py --ckpt $O/ckpt_v4/step8000.pt --tag smc_v4 --frames 120 --particles 8 --keep 2 --dual 2 --dual_frames 16 && bash $S/gen_job.sh gates_smcv4 4 $C/gen_gates.py --tag smc_v4 --flip 1 --no_a3
