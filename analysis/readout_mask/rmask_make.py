"""Validation only. Readout-mask test (innovation 1, risk 1). OCR every validation key frame and its lesion close-ups
with RapidOCR (CPU), fill every text box whose text holds a digit, a cm/mm unit or a caliper label (D1/D2/Dist/Depth) with black,
and save lossless copies (PNG data under the original file names) under rmask/frames/<rel> and rmask/crops/<rel>. Re-OCR the
copies and count images that still show "number + cm/mm". Self-test of the PIL redirect hook. Writes rmask/stats.json,
rmask/per_image.jsonl and a one-line summary into the relayed status folder. No image leaves the training server."""
import json, os, re, sys, time, subprocess
from multiprocessing import Pool
V = __import__('os').environ['SURB_ROOT']; ROOT = f'{V}/mm_uncbirads'; CROP = f'{V}/reveal_etsp/roi_crops'; OUT = f'{V}/rmask'
D = f'{V}/reveal_esd/out/motiv'; STATUS = (__import__('os').environ['SURB_ROOT'] + '/reveal_status/rmask_stats.txt')
DIG, UNIT = re.compile(r'\d'), re.compile(r'(cm|mm)', re.I)
CAL = re.compile(r'\b(D\s?\d|Dist|Depth)\b', re.I); MEAS = re.compile(r'\d+(\.\d+)?\s*(cm|mm)\b', re.I)
PAD = 2
_ocr = None
def init():
    global _ocr
    from rapidocr_onnxruntime import RapidOCR
    _ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
def ocr(p):
    res, _ = _ocr(p)
    return [(b, t) for b, t, s in (res or [])]
def job(a):
    src, dst = a
    from PIL import Image, ImageDraw
    boxes = ocr(src); im = Image.open(src).convert('RGB'); w, h = im.size; d = ImageDraw.Draw(im); nm = 0; area = 0
    before = bool(MEAS.search(' '.join(t for _, t in boxes)))
    for b, t in boxes:
        if DIG.search(t) or UNIT.search(t) or CAL.search(t):
            xs = [q[0] for q in b]; ys = [q[1] for q in b]
            x0, y0 = max(0, int(min(xs)) - PAD), max(0, int(min(ys)) - PAD); x1, y1 = min(w, int(max(xs)) + PAD + 1), min(h, int(max(ys)) + PAD + 1)
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(0, 0, 0)); nm += 1; area += (x1 - x0) * (y1 - y0)
    os.makedirs(os.path.dirname(dst), exist_ok=True); im.save(dst, format='PNG')
    after = bool(MEAS.search(' '.join(t for _, t in ocr(dst))))
    return {'src': src[len(V) + 1:], 'n_text': len(boxes), 'n_masked': nm, 'area': round(area / (w * h), 4), 'meas_before': before, 'meas_after': after}
if __name__ == '__main__':
    t0 = time.time()
    rels = sorted({json.loads(l)['image_path'] for l in open(f'{D}/val_none.jsonl', encoding='utf-8') if l.strip()})
    roi = {}
    for line in open(f'{CROP}/roi_index.jsonl', encoding='utf-8'):
        if line.strip():
            q = json.loads(line); roi[q['image_path']] = {k: v.replace('/root/reveal_etsp', f'{V}/reveal_etsp') for k, v in (q.get('crops') or {}).items()}
    jobs, kinds = [], []
    for rel in rels:
        jobs.append((os.path.join(ROOT, rel), os.path.join(OUT, 'frames', rel))); kinds.append('frame')
        for k, c in sorted(roi.get(rel, {}).items()):
            if c.startswith(CROP + '/') and os.path.exists(c):
                jobs.append((c, os.path.join(OUT, 'crops', c[len(CROP) + 1:]))); kinds.append('crop' + k)
    with Pool(16, initializer=init) as pool:
        res = pool.map(job, jobs, chunksize=4)
    with open(f'{OUT}/per_image.jsonl', 'w', encoding='utf-8') as f:
        for r, k in zip(res, kinds):
            f.write(json.dumps(dict(r, kind=k), ensure_ascii=False) + '\n')
    st = {}
    for kind in sorted(set(kinds)):
        rr = [r for r, k in zip(res, kinds) if k == kind]
        st[kind] = {'n': len(rr), 'with_text': sum(r['n_text'] > 0 for r in rr), 'with_masked': sum(r['n_masked'] > 0 for r in rr),
                    'meas_before': sum(r['meas_before'] for r in rr), 'meas_after': sum(r['meas_after'] for r in rr),
                    'mean_area': round(sum(r['area'] for r in rr) / max(1, len(rr)), 4)}
    env = dict(os.environ, RMASK_MAP=f'{ROOT}/={OUT}/frames/;{CROP}/={OUT}/crops/', PYTHONPATH=f'{V}/pydeps')
    tf = jobs[0][0]; tc = next((s for s, _ in jobs if s.startswith(CROP)), tf)
    code = f"from PIL import Image; print(Image.open({tf!r}).format, Image.open({tc!r}).format)"
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=120)
    hook = r.stdout.strip() or r.stderr.strip()[-160:]
    r0 = subprocess.run([sys.executable, '-c', code], env={k: v for k, v in env.items() if k != 'RMASK_MAP'}, capture_output=True, text=True, timeout=120)
    json.dump({'stats': st, 'hook_test': hook, 'hook_off': r0.stdout.strip(), 'secs': round(time.time() - t0)}, open(f'{OUT}/stats.json', 'w'), indent=1)
    line = ' | '.join(f"{k}: n {v['n']} masked {v['with_masked']} readout {v['meas_before']}->{v['meas_after']} area {v['mean_area']}" for k, v in st.items())
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    open(STATUS, 'w').write(f"rmask {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line} | hook on: {hook} off: {r0.stdout.strip()} | {round(time.time() - t0)} s\n")
    print(line, '| hook', hook)
