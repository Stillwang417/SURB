#!/bin/bash
# Gate between the zero-shot smoke and the held-out decodes. Waits until the smoke
# started after T0 has finished, then queues, for every model whose four validation reports give at least three BI-RADS
# categories, one decode chain (test, BrEaST, validation; own record, no record, a swapped record; then scoring, prio 3:
# after the same-recipe Qwen runs, before the Hulu-Med-Flash ones)
# and one blank-frame chain (prio 7). Models below that are held and listed, so no held-out split is decoded with a prompt that
# already fails on validation. Usage: zs_gate.sh T0
T0=${1:?epoch}; V=${SURB_ROOT:?}; L=$V/reveal_esd/logs; C=$V/reveal_esd/code; S=${SURB_ROOT:?}/reveal_status
F=$L/job_zs_smoke.flag; t=$(date +%s)
smoke_done(){ grep -q "^done zs smoke" $F 2>/dev/null && [ "$(stat -c %Y $F)" -gt "$T0" ]; }
until smoke_done; do
  if [ $(( $(date +%s) - t )) -gt 172800 ]; then echo "[zs_gate] $(date -u +%FT%TZ) no new smoke within 48 h; nothing queued" >> $S/zs_status.txt; exit 1; fi
  sleep 120
done
$V/envs/reveal/bin/python - "$S/zs_smoke.txt" >> $S/zs_status.txt 2>&1 <<"PY"
import re, sys, time
V = __import__("os").environ["SURB_ROOT"]; C = V + "/reveal_esd/code"; L = V + "/reveal_esd/logs"; p = V + "/setup/jobs.tsv"
ok, held = [], []
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"\[zs_smoke parse\] (\w+): rows (\d+), BI-RADS parsed (\d+)", line)
    if m:
        (ok if int(m.group(2)) == 4 and int(m.group(3)) >= 3 else held).append(m.group(1))
SC = (f"cd {V}/mm_uncbirads && $(command -v flock > /dev/null && echo flock -w 7200 {L}/zs_score.lock) env -u HF_TOKEN "
      f"CUDA_VISIBLE_DEVICES= PYTHONPATH={V}/pydeps:{C} OMP_NUM_THREADS=8 {V}/envs/reveal/bin/python {C}/zs_score.py")
score = lambda m: f"for s in val test primary breast; do {SC} $s zs:{m} >> {L}/zs_score_{m}.log 2>&1; done"
rows = [l.rstrip("\n").split("\t") for l in open(p) if l.strip()]; have = {r[1] for r in rows}; add = []
for m in ok:
    need = "26000" if m in ("qwen38_27b", "hmflash_27b") else "20000"
    a = " && ".join(f"bash setup/zs_job.sh {m} {sp} \"none nometa swap\" {{G}}" for sp in ("test", "breast", "val"))
    b = " && ".join(f"bash setup/zs_job.sh {m} {sp} metaonly {{G}}" for sp in ("test", "breast", "val"))
    add += [["3", f"zs_{m}", need, f"{a} && {score(m)}"], ["7", f"zs_{m}_blank", need, f"{b} && {score(m)}"]]
new = [r for r in add if r[1] not in have]
open(p, "a").write("".join("\t".join(r) + "\n" for r in new))
ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
print(f"[zs_gate] {ts} queued {len(new)} jobs for {ok}; held {held}")
PY
