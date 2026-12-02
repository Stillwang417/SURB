#!/usr/bin/env python3
"""METEOR for the report-quality tables (2026-11-11). CPU only; reads saved decodes; writes zs_meteor_<split>.json.
METEOR 1.5 as configured by the COCO caption toolkit (-stdio -l en -norm), on the character tokens of zs_score.py
(toks: characters, numbers replaced by '#'); for Chinese characters only the exact-match module can fire.
Corpus-level score per repeat, averaged over the repeats, as the other text measures of zs_score.py.
Usage: meteor_1111.py SPLIT MODEL [MODEL ...]"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
C = (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code')
sys.path.insert(0, C)
import zs_score as Z
D = Path(C) / 'meteor_1111'
JAR = next((D / 'vendor').rglob('meteor-1.5.jar'))


class Meteor:
    def __init__(self):
        cmd = ['java', '-Dfile.encoding=UTF-8', '-Xmx2G', '-jar', str(JAR), '-', '-', '-stdio', '-l', 'en', '-norm']
        self.err = open(D / 'java_stderr.log', 'ab')
        self.p = subprocess.Popen(cmd, cwd=str(JAR.parent), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)

    def _line(self, s):
        self.p.stdin.write((s + '\n').encode('utf-8')); self.p.stdin.flush()

    def _read(self):
        out = self.p.stdout.readline().decode('utf-8').strip()
        if not out:
            raise RuntimeError('the meteor process returned nothing; see java_stderr.log')
        return out

    def corpus(self, hyps, refs):
        """hyps, refs: lists of token lists (one reference each); returns (corpus score, segment scores)"""
        stats = []
        for h, r in zip(hyps, refs):
            hs = ' '.join(h) if h else '∅'; rs = ' '.join(r) if r else '∅'
            self._line('SCORE ||| ' + rs.replace('|||', '') + ' ||| ' + hs.replace('|||', '')); stats.append(self._read())
        self._line('EVAL ||| ' + ' ||| '.join(stats))
        seg = [float(self._read()) for _ in stats]
        return float(self._read()), seg

    def close(self):
        self.p.stdin.close(); self.p.wait(); self.err.close()


def selftest(M):
    a = list('左乳外上象限见低回声结节边界清晰形态规则'); b = list('右肝内有强光团后方伴暗影未探及血流信号')
    same = M.corpus([a], [a])[0]; diff = M.corpus([b], [a])[0]; half = M.corpus([a[:10] + b[10:]], [a])[0]
    print(f'[selftest] identical {same:.4f} disjoint {diff:.4f} first half shared {half:.4f}', flush=True)
    assert same > 0.99 and diff < 1e-6 and diff < half < same, 'METEOR self-test failed (encoding?)'


def main():
    split = sys.argv[1]; models = sys.argv[2:]
    ref_rows = Z.jl(Z.REF[split] / 'val_none.jsonl'); ids = sorted(ref_rows)
    reftxt = {i: Z.toks(r['reference_report']) for i, r in ref_rows.items()}
    stored = json.load(open(Z.OUT / f'zs_score_{split}.json'))
    M = Meteor(); selftest(M); res = {}
    for m in models:
        per = []
        for s in Z.seeds_of(m):
            g = Z.jl(Z.gen_file(m, split, s, 'none'))
            if not g:
                continue
            k = [i for i in ids if i in g]
            hy = [Z.toks(g[i].get('generated_report', '')) for i in k]; rf = [reftxt[i] for i in k]
            sc, seg = M.corpus(hy, rf)
            per.append((sc, float(np.mean(seg)), Z.bleu(hy, rf)[0], len(k), sum(1 for h in hy if not h)))
        if not per:
            print(f'[meteor {split}] {m}: no decodes', flush=True); continue
        r = {'meteor': float(np.mean([p[0] for p in per])), 'meteor_segmean': float(np.mean([p[1] for p in per])),
             'bleu1_check': float(np.mean([p[2] for p in per])), 'bleu1_stored': stored.get(m, {}).get('bleu1'),
             'n': [p[3] for p in per], 'empty': [p[4] for p in per], 'per_repeat': [p[0] for p in per]}
        res[m] = r
        print(f"[meteor {split}] {m} ({len(per)}) METEOR {r['meteor']:.4f} segment mean {r['meteor_segmean']:.4f} | "
              f"BLEU-1 {r['bleu1_check']:.6f} stored {r['bleu1_stored']} | n {r['n']} empty {r['empty']}", flush=True)
    M.close()
    out = Z.OUT / f'zs_meteor_{split}.json'
    json.dump(res, open(out, 'w'), indent=1); print(f'[meteor {split}] wrote {out.name}', flush=True)


if __name__ == '__main__':
    main()
