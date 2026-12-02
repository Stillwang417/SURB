"""ESD analysis library (CPU). LLM slot opinions from the teacher-forced passes, expert evidence, label spaces,
report rewriting and the paper's metrics (parser v2, union-label macro-F1, quadratic kappa, 4a+ sensitivity)."""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reeval_v2_new'))
import clinical_report_parser_v2 as V2
import reeval_v2 as RV

ROOT = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd'))
L = (__import__('os').environ['SURB_ROOT'] + '/lexfix')
BASE = os.environ.get('REVEAL_BASE', (__import__('os').environ['SURB_ROOT'] + '/mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B'))
SEEDS = ['s42', 's1337', 's2024']
D7 = list(RV.D7)
SLOTS = D7 + ['birads']
ORD = ['2', '3', '4a', '4b', '4c', '5', '6']
BI = ['2', '3', '4a', '4b', '4c', '5']            # categories the report path may write (6 is banned)
HI = {'4a', '4b', '4c', '5', '6'}

# report-side labels (parser v2) and the surface form written for each
ECHO_WORDS = ['\u4f4e\u56de\u58f0', '\u7b49\u56de\u58f0', '\u9ad8\u56de\u58f0', '\u6df7\u5408\u56de\u58f0', '\u65e0\u56de\u58f0',
              '\u56ca\u6027', '\u5b9e\u6027']
REPORT_LABELS = {
    'echo': ECHO_WORDS,
    'margin': ['\u6e05', '\u4e0d\u6e05'],
    'shape': ['\u89c4\u5219', '\u4e0d\u89c4\u5219'],
    'orientation': ['\u6c34\u5e73', '\u5782\u76f4'],
    'calcification': ['\u65e0', '\u6709'],
    'posterior': ['\u65e0\u660e\u663e\u53d8\u5316', '\u589e\u5f3a', '\u8870\u51cf'],
    'vascularity': ['\u65e0', '\u6709'],
    'birads': BI,
}
# text written for a label (the clause as it appears in the deployed template)
CLAUSE_TEXT = {
    'margin': {'\u6e05': '\u8fb9\u754c\u6e05', '\u4e0d\u6e05': '\u8fb9\u754c\u4e0d\u6e05'},
    'shape': {'\u89c4\u5219': '\u5f62\u6001\u89c4\u5219', '\u4e0d\u89c4\u5219': '\u5f62\u6001\u4e0d\u89c4\u5219'},
    'orientation': {'\u6c34\u5e73': '\u65b9\u5411\u6c34\u5e73', '\u5782\u76f4': '\u65b9\u5411\u5782\u76f4'},
    'calcification': {'\u65e0': '\u672a\u89c1\u9499\u5316', '\u6709': '\u53ef\u89c1\u9499\u5316'},
    'posterior': {'\u65e0\u660e\u663e\u53d8\u5316': '\u540e\u65b9\u56de\u58f0\u65e0\u660e\u663e\u53d8\u5316',
                  '\u589e\u5f3a': '\u540e\u65b9\u56de\u58f0\u589e\u5f3a', '\u8870\u51cf': '\u540e\u65b9\u56de\u58f0\u8870\u51cf'},
    'vascularity': {'\u65e0': '\u672a\u89c1\u660e\u663e\u8840\u6d41\u4fe1\u53f7', '\u6709': '\u53ef\u89c1\u8840\u6d41\u4fe1\u53f7'},
}
# expert label spaces (experts1cf vocab) and the map from report labels
EXP_VOCAB = json.load(open(ROOT / 'experts' / 'vocab.json', encoding='utf-8')) if (ROOT / 'experts' / 'vocab.json').exists() else None


def to_expert_label(slot, lab):
    if lab is None:
        return None
    if slot == 'echo':
        return lab if lab in ('\u4f4e\u56de\u58f0', '\u65e0\u56de\u58f0') else '\u5176\u4ed6\u56de\u58f0'
    if slot == 'shape':
        return '\u89c4\u5219' if lab == '\u89c4\u5219' else '\u4e0d\u89c4\u5219'
    if slot == 'vascularity':
        return '\u53ef\u89c1\u8840\u6d41\u4fe1\u53f7' if lab == '\u6709' else '\u672a\u89c1\u660e\u663e\u8840\u6d41\u4fe1\u53f7'
    return lab


def rec_path(seed, cond):
    m = {'val_full': f'{L}/r3/no6/{seed}/decode_val/full_test_predictions.jsonl',
         'test_full': f'{L}/r3/no6/{seed}/decode_full/full_test_predictions.jsonl',
         'test_blank': f'{L}/avg/{seed}/decode_blank/full_test_predictions.jsonl',
         'test_mismatch': f'{L}/avg/{seed}/decode_mismatch/full_test_predictions.jsonl',
         'test_nometa': f'{L}/avg/{seed}/decode_nometa/full_test_predictions.jsonl',
         'test_ce': f'{L}/avg/{seed}/decode_ce/full_test_predictions.jsonl',
         'breast': f'{L}/avg/{seed}/decode_breast/full_test_predictions.jsonl',
         'breast_nometa': f'{L}/avg/{seed}/decode_breast_nometa/full_test_predictions.jsonl'}
    if cond in m:
        return m[cond]
    return str(ROOT / 'recs' / f'gen_{cond}_{seed}.jsonl')     # val_nometa, val_blank, val_blank_nometa, test_blank_nometa


def load_recs(seed, cond):
    out = {}
    for line in open(rec_path(seed, cond), encoding='utf-8'):
        if line.strip():
            r = json.loads(line); out[str(r['sample_id'])] = r
    return out


# ---------------------------------------------------------------- slot boundaries in a generated report
CLAUSE = re.compile('[,\uff0c\u3002;\uff1b]')


def _clause_start(text, key):
    i = text.find(key)
    if i < 0:
        return None
    j = max((m.end() for m in CLAUSE.finditer(text, 0, i)), default=0)
    return j


def slot_bounds(text):
    """character index where each slot value starts in a templated report (None when the slot is absent)"""
    b = {}
    pos = [(text.find(w), w) for w in ECHO_WORDS if text.find(w) >= 0]
    b['echo'] = min(pos)[0] if pos else None
    for slot, key in (('margin', '\u8fb9\u754c'), ('shape', '\u5f62\u6001'), ('orientation', '\u65b9\u5411'),
                      ('posterior', '\u540e\u65b9\u56de\u58f0')):
        i = text.find(key); b[slot] = i + len(key) if i >= 0 else None
    b['calcification'] = _clause_start(text, '\u9499\u5316')
    b['vascularity'] = _clause_start(text, '\u8840\u6d41')
    m = re.search(r'BI-?RADS[\s:\uff1a]*([0-9])', text, re.I)
    b['birads'] = m.start(1) if m else None
    return b


# surface forms whose first token identifies a label at the slot boundary
SURFACES = {
    'echo': {w: [w] for w in ECHO_WORDS},
    'margin': {'\u6e05': ['\u6e05', '\u5c1a\u6e05'], '\u4e0d\u6e05': ['\u4e0d\u6e05', '\u6b20\u6e05', '\u6a21\u7cca']},
    'shape': {'\u89c4\u5219': ['\u89c4\u5219', '\u5c1a\u89c4\u5219'], '\u4e0d\u89c4\u5219': ['\u4e0d\u89c4\u5219']},
    'orientation': {'\u6c34\u5e73': ['\u6c34\u5e73', '\u5e73\u884c'], '\u5782\u76f4': ['\u5782\u76f4', '\u975e\u5e73\u884c']},
    'calcification': {'\u65e0': ['\u672a\u89c1\u9499\u5316', '\u65e0\u9499\u5316'], '\u6709': ['\u53ef\u89c1\u9499\u5316', '\u4f34\u9499\u5316', '\u5185\u89c1']},
    'posterior': {'\u65e0\u660e\u663e\u53d8\u5316': ['\u65e0\u660e\u663e\u53d8\u5316', '\u65e0\u660e\u663e\u6539\u53d8'],
                  '\u589e\u5f3a': ['\u589e\u5f3a'], '\u8870\u51cf': ['\u8870\u51cf', '\u4f34\u58f0\u5f71']},
    'vascularity': {'\u65e0': ['\u672a\u89c1\u660e\u663e\u8840\u6d41\u4fe1\u53f7', '\u672a\u63a2\u53ca'], '\u6709': ['\u53ef\u89c1\u8840\u6d41\u4fe1\u53f7', '\u5185\u53ef\u89c1']},
}


class TokenMaps:
    """token id at the slot boundary -> report label, from canonical surface forms (tokenized after the same in-token
    prefix) plus the (greedy token, parsed label) pairs observed in the decodes"""
    def __init__(self, tok):
        self.tok = tok; self.maps = defaultdict(dict); self.obs = defaultdict(Counter)

    def first_id(self, prefix, surface):
        ids = self.tok(prefix + surface, add_special_tokens=False)['input_ids']
        return ids[0] if ids else None

    def add_canonical(self, slot, prefix):
        for lab, forms in SURFACES.get(slot, {}).items():
            for f in forms:
                i = self.first_id(prefix, f)
                if i is not None:
                    self.maps[(slot, prefix)].setdefault(i, lab)

    def observe(self, slot, prefix, tok_id, lab):
        if lab is not None:
            self.obs[(slot, prefix)][(tok_id, lab)] += 1

    def finalize(self):
        for key, cnt in self.obs.items():
            by_tok = defaultdict(Counter)
            for (t, lab), n in cnt.items():
                by_tok[t][lab] += n
            for t, c in by_tok.items():
                lab, n = c.most_common(1)[0]
                if n >= 3 and n / sum(c.values()) >= 0.9:
                    self.maps[key].setdefault(t, lab)


def boundary_token(offs, c):
    """index of the report token whose character span contains c, and the in-token prefix length"""
    for j, (s0, e0) in enumerate(offs):
        if s0 <= c < e0:
            return j, c - s0
    return None, None


def llm_opinion(d, text, tm, probe_ids=None):
    """q[slot] = distribution over REPORT_LABELS[slot] from one teacher-forced pass d (esd_gpu tf output)"""
    offs = d['offs'].tolist(); top_ids = d['top_ids']; top_lp = d['top_lp'].float()
    tgt = d['tgt'].tolist(); b = slot_bounds(text); q = {}; info = {}
    for slot in D7:
        c = b.get(slot)
        if c is None:
            continue
        j, k = boundary_token(offs, c)
        if j is None:
            continue
        prefix = text[offs[j][0]:c]
        mp = tm.maps.get((slot, prefix), {})
        labs = REPORT_LABELS[slot]; mass = np.zeros(len(labs)); found = np.zeros(len(labs), bool)
        ids = top_ids[j].tolist(); lps = top_lp[j].tolist()
        for t, lp in zip(ids, lps):
            lab = mp.get(t)
            if lab is not None:
                mass[labs.index(lab)] += np.exp(lp); found[labs.index(lab)] = True
        floor = np.exp(min(lps) - 1.0)
        mass[~found] = floor
        if mass.sum() <= floor * len(labs) * 1.01:
            continue                     # no mapped token in the top-K: unknown phrasing
        q[slot] = mass / mass.sum(); info[slot] = {'j': j, 'prefix': prefix, 'greedy_tok': tgt[j]}
    c = b.get('birads')
    if c is not None:
        j, k = boundary_token(offs, c)
        if j is not None and k == 0:
            dig = {}
            for t, lp in zip(top_ids[j].tolist(), top_lp[j].float().tolist()):
                s = tm.tok.decode([t]).strip()
                if s in ('2', '3', '4', '5'):
                    dig[s] = dig.get(s, 0.0) + np.exp(lp)
            sub = {'a': 0.0, 'b': 0.0, 'c': 0.0}
            pr = d.get('birads_probe')
            if pr is not None:
                for t, lp in zip(pr['top_ids'].tolist(), pr['top_lp'].float().tolist()):
                    s = tm.tok.decode([t]).strip()
                    if s in sub:
                        sub[s] += np.exp(lp)
            ssum = sum(sub.values())
            p4 = dig.get('4', 0.0)
            vec = np.array([dig.get('2', 0.0), dig.get('3', 0.0)]
                           + [p4 * (sub[x] / ssum if ssum > 0 else 1 / 3) for x in 'abc'] + [dig.get('5', 0.0)])
            if vec.sum() > 0:
                q['birads'] = vec / vec.sum(); info['birads'] = {'j': j}
    return q, info


def build_token_maps(tok, pairs):
    """pairs: iterable of (tf record d, generated text). Registers canonical forms for every in-token prefix seen."""
    tm = TokenMaps(tok)
    for d, text in pairs:
        offs = d['offs'].tolist(); tgt = d['tgt'].tolist(); b = slot_bounds(text); parsed = V2.parse_report(text)
        for slot in D7:
            c = b.get(slot)
            if c is None:
                continue
            j, k = boundary_token(offs, c)
            if j is None:
                continue
            prefix = text[offs[j][0]:c]
            if (slot, prefix) not in tm.maps:
                tm.add_canonical(slot, prefix)
            tm.observe(slot, prefix, tgt[j], parsed.get(slot))
    tm.finalize()
    return tm


def load_tf(seed, cond):
    d = ROOT / 'out' / 'tf' / seed / cond
    return {p.stem: torch.load(p, weights_only=False) for p in sorted(d.glob('*.pt'))}


def load_experts(name):
    z = np.load(ROOT / 'experts' / f'experts_{name}.npz', allow_pickle=True)
    sids = [str(s) for s in z['sample_ids']]
    out = {sid: {} for sid in sids}
    for k in z.files:
        if k.startswith('alpha__'):
            _, e, s = k.split('__')
            for i, sid in enumerate(sids):
                out[sid].setdefault(s, {})[e] = z[k][i].astype(np.float64)
    return out, z


# ---------------------------------------------------------------- report rewriting and metrics
def rewrite(text, labels):
    """write the decided report labels into a templated report; returns the new text"""
    t = text
    if labels.get('echo'):
        pos = [(t.find(w), w) for w in ECHO_WORDS + ['\u5f3a\u56de\u58f0'] if t.find(w) >= 0]   # also strong-echo foci
        if pos:
            i, w = min(pos); t = t[:i] + labels['echo'] + t[i + len(w):]
    for slot, key in (('margin', '\u8fb9\u754c'), ('shape', '\u5f62\u6001'), ('orientation', '\u65b9\u5411'),
                      ('posterior', '\u540e\u65b9\u56de\u58f0'), ('calcification', '\u9499\u5316'), ('vascularity', '\u8840\u6d41')):
        lab = labels.get(slot)
        if lab is None:
            continue
        i = t.find(key)
        if i < 0:
            continue
        s0 = max((m.end() for m in CLAUSE.finditer(t, 0, i)), default=0)
        m = CLAUSE.search(t, i); e0 = m.start() if m else len(t)
        t = t[:s0] + CLAUSE_TEXT[slot][lab] + t[e0:]
    if labels.get('birads'):
        t = re.sub(r'(BI-?RADS[\s:\uff1a]*)([0-9][abcABC]?)', lambda m: m.group(1) + labels['birads'], t, count=1, flags=re.I)
    return t


def parse(text):
    return V2.parse_report(text or '')


def kappa(pairs):
    k = len(ORD); O = np.zeros((k, k))
    for a, b in pairs:
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]); E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (W * O).sum() / (W * E).sum() if O.sum() and (W * E).sum() else float('nan')


def metrics(P, ids):
    """P[sid] = (parsed generated, parsed reference). Paper definitions: desc7 union-label macro-F1, BI-RADS macro-F1,
    quadratic kappa, 4a+ sensitivity (reference 4a or higher called 4a or higher)."""
    f1 = {}
    for f in D7 + ['birads']:
        pr = [(P[i][1].get(f), P[i][0].get(f)) for i in ids if P[i][1].get(f)]
        if pr:
            f1[f] = RV.f1s([a for a, _ in pr], [b if b is not None else '__missing__' for _, b in pr])
    kp = [(ORD.index(P[i][1]['birads']), ORD.index(P[i][0]['birads'])) for i in ids
          if P[i][1].get('birads') in ORD and P[i][0].get('birads') in ORD]
    pos = [i for i in ids if P[i][1].get('birads') in HI]
    sens = float(np.mean([P[i][0].get('birads') in HI for i in pos])) if pos else float('nan')
    return {'desc': float(np.mean([f1[f] for f in D7 if f in f1])), 'bi_f1': f1.get('birads'), 'kappa': kappa(kp), 'sens4a': sens,
            'per_slot': {f: f1[f] for f in D7 if f in f1}}
