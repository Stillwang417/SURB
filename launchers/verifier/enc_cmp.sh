#!/bin/bash
# enc_cmp.sh: paired external comparison (BrEaST development half) of the glasses with other vision encoders against the same
# configuration with Hulu-Med's encoder (glasses_gbb, three seeds); CPU; overwrites reveal_status/eyes_enc_cmp.txt atomically
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; E=$V/reveal_esd/out/eyes; ST=${SURB_ROOT:?}/reveal_status
PY="env -u HF_TOKEN PART=dev OMP_NUM_THREADS=4 $V/envs/reveal/bin/python $C/eyes_extern_cmp.py"
grp(){ local IFS=,; echo "$*"; }
REF=$(grp $E/glasses_gbb $E/glasses_gbb_s1337 $E/glasses_gbb_s2024); RUNS=""
for t in internvit lingshu usfm usfmae sl2b sl2so sl2g; do
  [ -s $E/glasses_enc_${t}_s2024/val_probs.jsonl ] && RUNS="$RUNS $(grp $E/glasses_enc_$t $E/glasses_enc_${t}_s1337 $E/glasses_enc_${t}_s2024)"
done
[ -z "$RUNS" ] && exit 0
O=$(mktemp -p $V/tmp enc_cmp.XXXXXX)
{ echo "# encoders vs Hulu-Med glasses_gbb ($(date -u +%H:%MZ))"; $PY $REF $RUNS; } > $O 2>> $L/enc_cmp.err
mv -f $O $ST/eyes_enc_cmp.txt
