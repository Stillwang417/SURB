#!/bin/bash
# beam_cmp.sh: paired external comparison of the BeamUnit runs against the no-unit glasses and against the same-parameter local
# unit (CPU; overwrites reveal_status/eyes_beam_cmp.txt atomically)
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; L=$V/reveal_esd/logs; E=$V/reveal_esd/out/eyes; ST=${SURB_ROOT:?}/reveal_status
PY="env -u HF_TOKEN PART=dev OMP_NUM_THREADS=4 $V/envs/reveal/bin/python $C/eyes_extern_cmp.py"
grp(){ local IFS=,; echo "$*"; }
REF=$(grp $E/glasses_g_full2 $E/glasses_g_full_s1337 $E/glasses_g_full_s2024)
LOC=$(grp $E/glasses_gloc $E/glasses_gloc_s1337 $E/glasses_gloc_s2024)
BB=$(grp $E/glasses_gB $E/glasses_gB_s1337 $E/glasses_gB_s2024)
GA=$(grp $E/glasses_gA $E/glasses_gA_s1337 $E/glasses_gA_s2024)
IDN=$(grp $E/glasses_g_idn $E/glasses_g_idn_s1337 $E/glasses_g_idn_s2024)
IDP=$(grp $E/glasses_g_idnp $E/glasses_g_idnp_s1337 $E/glasses_g_idnp_s2024)
ID2=$(grp $E/glasses_g_idn2 $E/glasses_g_idn2_s1337 $E/glasses_g_idn2_s2024)
ID3=$(grp $E/glasses_g_idn3 $E/glasses_g_idn3_s1337 $E/glasses_g_idn3_s2024)
BRA=$(grp $E/glasses_g_bra $E/glasses_g_bra_s1337 $E/glasses_g_bra_s2024)
ABR=$(grp $E/glasses_gAbra $E/glasses_gAbra_s1337 $E/glasses_gAbra_s2024)
PBR=$(grp $E/glasses_gPbra $E/glasses_gPbra_s1337 $E/glasses_gPbra_s2024)
GBB=$(grp $E/glasses_gbb $E/glasses_gbb_s1337 $E/glasses_gbb_s2024)
GBP=$(grp $E/glasses_gbbP $E/glasses_gbbP_s1337 $E/glasses_gbbP_s2024)
PHY=$(grp $E/glasses_g_phys $E/glasses_g_phys_s1337 $E/glasses_g_phys_s2024)
PHF=$(grp $E/glasses_g_physfree $E/glasses_g_physfree_s1337 $E/glasses_g_physfree_s2024)
O=$(mktemp -p $V/tmp beam_cmp.XXXXXX)
{ echo "# vs no unit ($(date -u +%H:%MZ))"; $PY $REF $GBB $GBP $ABR $PBR $ID2 $ID3 $IDN $IDP $BRA $PHY $PHF $LOC $BB $E/glasses_gBup $E/glasses_gBbi $GA $E/glasses_gAB
  echo "# vs loc (same parameters, no integration)"; $PY $LOC $BB $E/glasses_gBup $E/glasses_gBbi $GA $E/glasses_gAB; } > $O 2>> $L/beam_cmp.err
mv -f $O $ST/eyes_beam_cmp.txt
