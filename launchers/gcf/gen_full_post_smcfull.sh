#!/bin/bash
# gen_full_post_smcfull.sh v2 (10-31; run by gen_full_smc.sh after the gates of the full run smcfull):
# (1) the gates again from the probs cache at the relaxed lock (gates_l30) and with keep left to
# the selection (gates_sel: --keep_flip 6 --lock 1.3); (2) gen_size.py on the +-15% and +-30% runs; gen_select.py on gates_sel (closest
# valid candidate per frame and edit, size balanced per direction) -> pairs_proj.jsonl; (3) stage 4 in setup/jobs.tsv: the
# projection set d256evcf3gf_smcfull_proj (seeds 42/1337/2024, prio 0) and the strict +-15% set d256evcf3gf_smcfull (prio 1).
set -u
V=${SURB_ROOT:?}; C=$V/reveal_esd/code; S=$V/setup; ST=${SURB_ROOT:?}/reveal_status; O=$V/reveal_esd/out/gen
TAG=smcfull; FS=$ST/gen_full_$TAG.txt
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$1==0||$1==4 {print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2)
bash $S/gen_job.sh gates_${TAG}_l30 $G $C/gen_gates.py --tag $TAG --flip 1 --no_a3 --lock 1.3 --name _l30
bash $S/gen_job.sh gates_${TAG}_sel $G $C/gen_gates.py --tag $TAG --flip 1 --keep_flip 6 --no_a3 --lock 1.3 --name _sel
bash $S/gen_job.sh size_$TAG - $C/gen_size.py --tag $TAG --names ,_l30
bash $S/gen_job.sh select_$TAG - $C/gen_select.py --tag $TAG --name _sel
np=$(cat $O/samples_$TAG/pairs_proj.jsonl 2>/dev/null | wc -l); n=$(cat $O/samples_$TAG/pairs.jsonl 2>/dev/null | wc -l)
NP=$np NS=$n $V/envs/reveal/bin/python - >> $FS 2>&1 <<'PY'
import os
p = (__import__('os').environ['SURB_ROOT'] + '/setup/jobs.tsv'); rows = [l.rstrip('\n').split('\t') for l in open(p) if l.strip()]; have = {r[1] for r in rows}
add, msg = [], []
if int(os.environ['NP']) >= 50:
    add += [['0', f'eyes_d256evcf3gf_smcfull_proj_{s}_1031', '26000', f'bash setup/eyes_job.sh d256evcf3gf_smcfull_proj s{s} {{G}}'] for s in (42, 1337, 2024)]
    msg.append(f'projection set (pairs_proj.jsonl {os.environ["NP"]} frames) x3 prio 0')
if int(os.environ['NS']) >= 50:
    add += [['1', f'eyes_d256evcf3gf_smcfull_{s}_1031', '26000', f'bash setup/eyes_job.sh d256evcf3gf_smcfull s{s} {{G}}'] for s in (42, 1337, 2024)]
    msg.append(f'strict +-15% set (pairs.jsonl {os.environ["NS"]} frames) x3 prio 1')
rows += [a for a in add if a[1] not in have]
open(p, 'w').write(''.join('\t'.join(r) + '\n' for r in rows))
print('[gen full smcfull] stage 4 queued: ' + ('; '.join(msg) if msg else 'nothing (fewer than 50 frames in both sets)'))
PY
