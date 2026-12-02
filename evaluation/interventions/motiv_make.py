"""Validation only. Inputs for the motivating test: the deployed report path's validation records with (a) the metadata of a different
patient (rotation over patient groups, so no case keeps its own patient's fields), (b) age + 20 years, (c) age - 20 years (clipped to 18-95).
The image, the evidence line and everything else in the prompt are unchanged."""
import json, re, sys
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import esd_gpu
META_RE = esd_gpu.META_RE
seed, out = sys.argv[1], sys.argv[2]
recs = [json.loads(l) for l in open((__import__('os').environ['SURB_ROOT'] + f'/lexfix/r3/no6/{seed}/decode_val/full_test_predictions.jsonl'), encoding='utf-8') if l.strip()]
segs = [META_RE.search(r['prompt']) for r in recs]
assert all(segs), 'metadata segment not found'
pats = sorted({r['patient_id'] for r in recs}); k = len(pats) // 2
donor_pat = {p: pats[(i + k) % len(pats)] for i, p in enumerate(pats)}
first_of = {}
for r, m in zip(recs, segs):
    first_of.setdefault(r['patient_id'], m.group(0))
AGE = re.compile(r'(年龄[：:]\s*)(\d+)')
def age_shift(seg, d):
    return AGE.sub(lambda m: m.group(1) + str(min(95, max(18, int(m.group(2)) + d))), seg)
for name, f in [('none', lambda r, s: s), ('swap', lambda r, s: first_of[donor_pat[r['patient_id']]]),
                ('agep20', lambda r, s: age_shift(s, 20)), ('agem20', lambda r, s: age_shift(s, -20))]:
    n_changed = 0
    with open(f'{out}/val_{name}.jsonl', 'w', encoding='utf-8') as fh:
        for r, m in zip(recs, segs):
            q = dict(r); new = f(r, m.group(0)); n_changed += new != m.group(0)
            q['prompt'] = r['prompt'][:m.start()] + new + r['prompt'][m.end():]
            for k2 in ('generated_report', 'parsed_generated_slots', 'clinical_slot_comparison', 'extract_trace'):
                q.pop(k2, None)
            fh.write(json.dumps(q, ensure_ascii=False) + '\n')
    print(name, len(recs), 'records, metadata changed in', n_changed)
