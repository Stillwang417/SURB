#!/bin/bash
# CPU, aggregates only. Waits up to 4 days for job_xf3_<tag>_<seed>.flag = 'done xf3 ...' for the three seeds of each tag.
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; ST=${SURB_ROOT:?}/reveal_status
FL=$(command -v flock > /dev/null && echo "flock -w 7200 $L/zs_score.lock")
left="q35 xf38 hmf"; t0=$(date +%s)
while [ -n "$left" ] && [ $(( $(date +%s) - t0 )) -lt 345600 ]; do
  nl=""
  for t in $left; do
    ok=1; for s in s42 s1337 s2024; do grep -q '^done xf3' $L/job_xf3_${t}_$s.flag 2>/dev/null || ok=0; done
    if [ $ok -eq 1 ]; then
      for sp in val test primary breast; do
        (cd $V/mm_uncbirads && $FL env -u HF_TOKEN CUDA_VISIBLE_DEVICES= PYTHONPATH=$V/pydeps:$C OMP_NUM_THREADS=8 $V/envs/reveal/bin/python $C/zs_score.py $sp ft:$t >> $L/ft_score_$t.log 2>&1)
      done
      echo "[ft_score] $(date -u +%FT%TZ) $t scored ($(grep -c '^\[score' $L/ft_score_$t.log) lines)" >> $ST/xf3_status.txt
    else nl="$nl $t"; fi
  done
  left=$(echo $nl); [ -n "$left" ] && sleep 900
done
echo "[ft_score] $(date -u +%FT%TZ) waiter ended; not scored: ${left:-none}" >> $ST/xf3_status.txt
