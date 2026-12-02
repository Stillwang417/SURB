#!/usr/bin/env python3
"""Plain JSONL inputs for the zero-shot baselines, written in the reveal env so that the model envs
never import the Hulu-era helpers. For each split (val = development; test and breast = held-out, decoded once, prompts fixed on
val first) and condition (none = own record, nometa = no record, swap = another patient's record, metaonly = blank frame with the
own record), one row per record: sample and patient id, the absolute frame path, and the deployed prompt (instruction, automatic
reading line, record) followed by one output-format instruction that is the same for every model: a template of the dataset's own report
style with bracketed slots (no case content).
Usage: zs_prep.py OUT_DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
from esd_s2 import img_path

V = __import__('os').environ['SURB_ROOT']
SRC = {'val': f'{V}/reveal_esd/out/motiv', 'test': f'{V}/reveal_esd/heldout/test', 'breast': f'{V}/reveal_esd/heldout/breast'}
CONDS = ('none', 'nometa', 'swap', 'metaonly')
FMT = ('\n请直接输出一段完整的超声报告，不要输出其他内容，格式与下例相同（方括号内按图像和以上信息填写，输出时不要保留方括号）：\n'
       '[左乳/右乳][位置]可见约[长×宽] cm[回声类型]结节，边界[清/不清]，形态[规则/不规则]，方向[水平/垂直]，'
       '[未见钙化/可见钙化]，后方回声[无明显变化/增强/衰减]，[未见明显血流信号/可见血流信号]。'
       '诊断结论：[左乳/右乳][结节/囊肿],BI-RADS [2/3/4a/4b/4c/5]类。')


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for sp, d in SRC.items():
        for c in CONDS:
            src = Path(d) / f'val_{c}.jsonl'
            if not src.exists():
                print(sp, c, 'missing', flush=True)
                continue
            n = 0
            with open(out / f'zs_{sp}_{c}.jsonl', 'w', encoding='utf-8') as f:
                for l in open(src, encoding='utf-8'):
                    if l.strip():
                        r = json.loads(l)
                        f.write(json.dumps({'sample_id': str(r['sample_id']), 'patient_id': r.get('patient_id'), 'image': img_path(r['image_path']),
                                            'prompt': r['prompt'].rstrip() + FMT}, ensure_ascii=False) + '\n')
                        n += 1
            print(sp, c, n, flush=True)
    (out / 'FORMAT.txt').write_text(FMT, encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
