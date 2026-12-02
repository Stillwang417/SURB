#!/bin/bash
# gen_v3_chain.sh (10-30): v3 smoke (train 20 steps, then sample 4 frames from that checkpoint) on GPU 4; on success queue gen_train_v3.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; O=$V/reveal_esd/out/gen; ST=${SURB_ROOT:?}/reveal_status
bash $S/gen_job.sh smoke_v3 4 $C/gen_train.py --tag v3smoke --steps 20 --bs 2 --save 20 --init $O/ckpt_v2/step3000.pt --balance 3 --p_drop 0.15 --p_uncond 0.15 --spatial 1 --lr_in 1e-4 && \
bash $S/gen_job.sh smoke_v3s 4 $C/gen_sample.py --ckpt $O/ckpt_v3smoke/step20.pt --tag v3smoke --frames 4 --fracs 0.8 --w 5 --steps 10 --edits 2 --noise sdedit
rc=$?
if [ $rc = 0 ]; then
  grep -qP "\tgen_train_v3\t" $S/jobs.tsv || printf '0\tgen_train_v3\t40000\tbash setup/gen_job.sh train_v3 {G} %s/gen_train.py --tag v3 --steps 6000 --bs 8 --save 2000 --init %s/ckpt_v2/step3000.pt --balance 3 --p_drop 0.15 --p_uncond 0.15 --spatial 1 --lr_in 1e-4\n' "$C" "$O" >> $S/jobs.tsv
  echo "[gen v3 chain] smoke passed, gen_train_v3 queued $(date -u +%H:%MZ)" > $ST/gen_v3_chain.txt
else echo "[gen v3 chain] smoke FAILED rc=$rc $(date -u +%H:%MZ)" > $ST/gen_v3_chain.txt; fi
